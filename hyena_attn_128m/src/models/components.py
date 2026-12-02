"""Shared VOS FPN necks, mask encoder/decoder, positional encodings, and pluggable DistillProjectorHead.

All 6 ~128M video-native architectures output identical multi-scale feature widths:
  - feat_4:  128 channels @ stride 1/4
  - feat_8:  256 channels @ stride 1/8
  - feat_16: 256 channels @ stride 1/16

In `SharedFPNNeck`, top-down fusion flows S4(1/32) -> F16(1/16) -> P8(1/8) -> P4(1/4) so that
100% of backbone stages (including Stage 4) receive direct gradients from multi-scale Feature-KD.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_vos import compute_other_masks, soft_aggregate_logits
from .triton_sm120_ops import (
    FusedGNGELUSequential,
    TritonDWConv2d,
    maybe_fused_groupnorm,
    maybe_fused_groupnorm_gelu,
    run_seq_fused_gn_gelu,
)


def _gn_groups(channels: int, max_groups: int = 16) -> int:
    for g in (max_groups, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm for [N, C, H, W] tensors (preserves input bf16/fp16 dtype)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        mean = x_fp32.mean(dim=1, keepdim=True)
        var = (x_fp32 - mean).pow(2).mean(dim=1, keepdim=True)
        normed = (x_fp32 - mean) * torch.rsqrt(var + self.eps)
        out = normed * self.weight.float().view(1, -1, 1, 1) + self.bias.float().view(1, -1, 1, 1)
        return out.to(dtype=orig_dtype)


class ConvNeXtBlock2D(nn.Module):
    """Lightweight ConvNeXt 2D block operating on [N, C, H, W] tensors."""

    def __init__(self, dim: int, kernel_size: int = 7, mlp_ratio: float = 2.0, layer_scale_init: float = 1e-3) -> None:
        super().__init__()
        pad = kernel_size // 2
        hidden = int(round(dim * mlp_ratio))
        self.dwconv = TritonDWConv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual.to(dtype=x.dtype) + self.gamma.to(dtype=x.dtype) * x


class ResBlock2D(nn.Module):
    """Standard 3x3 GroupNorm-GELU residual block for high-res mask decoding."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = _gn_groups(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = maybe_fused_groupnorm_gelu(self.conv1(x), self.gn1, self.act)
        h = maybe_fused_groupnorm(self.conv2(h), self.gn2)
        return self.act(x + h)


class SharedFPNNeck(nn.Module):
    """Full top-down FPN neck mapping 4-stage video pyramid features to unified VOS + KD scales.

    Inputs:
        feats = [f4 (C1, H/4), f8 (C2, H/8), f16 (C3, H/16), f32 (C4, H/32)]
    Outputs:
        (f16_out [N, 256, H/16, W/16], p8_out [N, 256, H/8, W/8], p4_out [N, 128, H/4, W/4])
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512, 1024),
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        c4, c8, c16, c32 = in_channels
        self.mem_dim = mem_dim
        self.p8_dim = p8_dim
        self.p4_dim = p4_dim

        self.lat32 = FusedGNGELUSequential(
            nn.Conv2d(c32, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
        )
        self.lat16 = FusedGNGELUSequential(
            nn.Conv2d(c16, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
        )
        self.fuse16 = FusedGNGELUSequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        self.lat8 = FusedGNGELUSequential(
            nn.Conv2d(c8, p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
        )
        self.td_16to8 = (
            nn.Identity()
            if mem_dim == p8_dim
            else nn.Conv2d(mem_dim, p8_dim, kernel_size=1, bias=False)
        )
        self.fuse8 = FusedGNGELUSequential(
            nn.Conv2d(p8_dim, p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
        )

        self.lat4 = FusedGNGELUSequential(
            nn.Conv2d(c4, p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
        )
        self.td_8to4 = nn.Conv2d(p8_dim, p4_dim, kernel_size=1, bias=False)
        self.fuse4 = FusedGNGELUSequential(
            nn.Conv2d(p4_dim, p4_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
            nn.GELU(),
        )

    def forward(
        self,
        feats: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f4, f8, f16, f32 = feats
        l32 = self.lat32(f32)
        l16 = self.lat16(f16)
        l32_up = F.interpolate(l32, size=l16.shape[-2:], mode="bilinear", align_corners=False)
        f16_out = self.fuse16(l16 + l32_up)

        l8 = self.lat8(f8)
        f16_up = F.interpolate(self.td_16to8(f16_out), size=l8.shape[-2:], mode="bilinear", align_corners=False)
        p8_out = self.fuse8(l8 + f16_up)

        l4 = self.lat4(f4)
        p8_up = F.interpolate(self.td_8to4(p8_out), size=l4.shape[-2:], mode="bilinear", align_corners=False)
        p4_out = self.fuse4(l4 + p8_up)
        return f16_out, p8_out, p4_out


class SimpleFPNNeck(nn.Module):
    """ViTDet-style SimpleFPN neck for isotropic single-scale p=16 video backbones.

    Maps single-scale `[N, in_dim, H16, W16]` features to exact multi-scale VOS + KD pyramid:
        (f16_out [N, 256, H16, W16], p8_out [N, 256, H8, W8], p4_out [N, 128, H4, W4])
    """

    def __init__(
        self,
        in_dim: int = 768,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.p8_dim = p8_dim
        self.p4_dim = p4_dim

        # 1/16 branch
        self.branch16 = FusedGNGELUSequential(
            nn.Conv2d(in_dim, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        # 1/8 branch (2x transposed conv)
        mid8 = in_dim // 2
        self.branch8 = FusedGNGELUSequential(
            nn.ConvTranspose2d(in_dim, mid8, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(mid8), mid8),
            nn.GELU(),
            nn.Conv2d(mid8, p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
            nn.Conv2d(p8_dim, p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
        )

        # 1/4 branch (4x transposed conv)
        mid4_a = in_dim // 2
        mid4_b = in_dim // 4
        self.branch4 = FusedGNGELUSequential(
            nn.ConvTranspose2d(in_dim, mid4_a, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(mid4_a), mid4_a),
            nn.GELU(),
            nn.ConvTranspose2d(mid4_a, mid4_b, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(mid4_b), mid4_b),
            nn.GELU(),
            nn.Conv2d(mid4_b, p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
            nn.GELU(),
            nn.Conv2d(p4_dim, p4_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
            nn.GELU(),
        )

    def forward(
        self,
        f16_iso: torch.Tensor,
        orig_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = orig_hw
        target_h8, target_w8 = math.ceil(h / 8), math.ceil(w / 8)
        target_h4, target_w4 = math.ceil(h / 4), math.ceil(w / 4)

        f16_out = self.branch16(f16_iso)
        p8_out = self.branch8(f16_iso)
        if p8_out.shape[-2:] != (target_h8, target_w8):
            p8_out = p8_out[..., :target_h8, :target_w8]
        p4_out = self.branch4(f16_iso)
        if p4_out.shape[-2:] != (target_h4, target_w4):
            p4_out = p4_out[..., :target_h4, :target_w4]
        return f16_out, p8_out, p4_out


class MultiTapSimpleFPNNeck(nn.Module):
    """Multi-tap deep-supervision FPN neck for isotropic single-scale p=16 video backbones.

    Consumes 4 intermediate depth taps `[t_early, t_mid_low, t_mid_high, t_deep]` (e.g., blocks
    `{3, 7, 11, 15}` of a 16-block `HHHAx4` Video ViT-5 trunk, each `[N, in_dim, H16, W16]`) and
    fuses them top-down into unified VOS + Feature-KD scales:
      - `f16_out [N, 256, H16, W16]`: fuses deep semantic taps `(t_mid_high, t_deep)`
      - `p8_out  [N, 256, H8,  W8 ]`: 2x sub-patch unfold of `t_mid_low` + top-down `f16_out`
      - `p4_out  [N, 128, H4,  W4 ]`: 4x sub-patch unfold of `t_early` + top-down `p8_out`

    Gives `P4/P8/F16` genuine hierarchical depth features + deep Feature-KD gradients across all 4
    depths with exact integer 2x sub-pixel alignment (before non-divisible cropping) and ZERO
    ConvStem overhead (also ~0.78M lighter & lower activation VRAM than single-tap `SimpleFPNNeck`).
    """

    def __init__(
        self,
        in_dim: int = 768,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.mem_dim = int(mem_dim)
        self.p8_dim = int(p8_dim)
        self.p4_dim = int(p4_dim)

        # 1/16 deep semantic fusion (blocks 11 + 15)
        self.lat15 = FusedGNGELUSequential(
            nn.Conv2d(self.in_dim, self.mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
        )
        self.lat11 = FusedGNGELUSequential(
            nn.Conv2d(self.in_dim, self.mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
        )
        self.fuse16 = FusedGNGELUSequential(
            nn.GELU(),
            nn.Conv2d(self.mem_dim, self.mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(self.mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        # 1/8 mid-depth unfold (block 7) + top-down semantic guidance from f16_out
        self.up8_t7 = FusedGNGELUSequential(
            nn.ConvTranspose2d(self.in_dim, self.p8_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
        )
        self.td_16to8 = FusedGNGELUSequential(
            nn.Conv2d(self.mem_dim, self.p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
        )
        self.fuse8 = FusedGNGELUSequential(
            nn.GELU(),
            nn.Conv2d(self.p8_dim, self.p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
            nn.GELU(),
        )

        # 1/4 early-depth unfold (block 3) + top-down guidance from p8_full
        mid4 = self.p8_dim
        self.up4_t3 = FusedGNGELUSequential(
            nn.ConvTranspose2d(self.in_dim, mid4, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(mid4), mid4),
            nn.GELU(),
            nn.ConvTranspose2d(mid4, self.p4_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(self.p4_dim), self.p4_dim),
        )
        self.td_8to4 = FusedGNGELUSequential(
            nn.Conv2d(self.p8_dim, self.p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p4_dim), self.p4_dim),
        )
        self.fuse4 = FusedGNGELUSequential(
            nn.GELU(),
            nn.Conv2d(self.p4_dim, self.p4_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p4_dim), self.p4_dim),
            nn.GELU(),
        )

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        orig_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(taps) != 4:
            raise ValueError(f"MultiTapSimpleFPNNeck expects exactly 4 depth taps, got {len(taps)}")
        t3, t7, t11, t15 = taps
        h, w = orig_hw
        target_h8, target_w8 = math.ceil(h / 8), math.ceil(w / 8)
        target_h4, target_w4 = math.ceil(h / 4), math.ceil(w / 4)

        f16_out = self.fuse16(self.lat15(t15) + self.lat11(t11))

        # Exact integer 2x upsample keeps top-down & ConvTranspose2d sub-pixel aligned on non-divisible shapes
        l8 = self.up8_t7(t7)
        f16_up = F.interpolate(
            self.td_16to8(f16_out), scale_factor=2.0, mode="bilinear", align_corners=False
        )
        p8_full = self.fuse8(l8 + f16_up)

        l4 = self.up4_t3(t3)
        p8_up = F.interpolate(
            self.td_8to4(p8_full), scale_factor=2.0, mode="bilinear", align_corners=False
        )
        p4_full = self.fuse4(l4 + p8_up)

        p8_out = p8_full[..., :target_h8, :target_w8] if p8_full.shape[-2:] != (target_h8, target_w8) else p8_full
        p4_out = p4_full[..., :target_h4, :target_w4] if p4_full.shape[-2:] != (target_h4, target_w4) else p4_full
        return f16_out, p8_out, p4_out


class HybridStemFPNNeck(nn.Module):
    """Multi-scale top-down FPN neck fusing crisp 1/4 + 1/8 early stem skips with isotropic 1/16 trunk.

    Eliminates `SimpleFPNNeck`'s p=16 boundary detail deficit on DAVIS/MOSE while staying
    parameter-lean (~2.1M vs 4.58M) and strictly compatible with non-divisible resolutions.

    Inputs:
        feats = [f4 (C4, H/4, W/4), f8 (C8, H/8, W/8), f16_iso (D_iso, H/16, W/16)]
    Outputs:
        (f16_out [N, 256, H/16, W/16], p8_out [N, 256, H/8, W/8], p4_out [N, 128, H/4, W/4])
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (96, 192, 768),
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(f"HybridStemFPNNeck requires 3 scale widths (C4, C8, D16), got {in_channels}")
        c4, c8, c16 = (int(c) for c in in_channels)
        self.mem_dim = mem_dim
        self.p8_dim = p8_dim
        self.p4_dim = p4_dim

        # 1/16 semantic trunk projection
        self.branch16 = FusedGNGELUSequential(
            nn.Conv2d(c16, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        # 1/8 skip lateral + top-down fusion
        self.lat8 = FusedGNGELUSequential(
            nn.Conv2d(c8, p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
        )
        self.td_16to8 = (
            nn.Identity()
            if mem_dim == p8_dim
            else nn.Conv2d(mem_dim, p8_dim, kernel_size=1, bias=False)
        )
        self.fuse8 = FusedGNGELUSequential(
            nn.Conv2d(p8_dim, p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
            ConvNeXtBlock2D(p8_dim, kernel_size=3, mlp_ratio=1.5),
        )

        # 1/4 skip lateral + top-down fusion (crisp fine-edge detail)
        self.lat4 = FusedGNGELUSequential(
            nn.Conv2d(c4, p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
        )
        self.td_8to4 = nn.Conv2d(p8_dim, p4_dim, kernel_size=1, bias=False)
        self.fuse4 = FusedGNGELUSequential(
            nn.Conv2d(p4_dim, p4_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
            nn.GELU(),
            ConvNeXtBlock2D(p4_dim, kernel_size=3, mlp_ratio=1.5),
        )

    def forward(
        self,
        feats: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f4, f8, f16_iso = feats
        f16_out = self.branch16(f16_iso)

        l8 = self.lat8(f8)
        f16_up = F.interpolate(self.td_16to8(f16_out), size=l8.shape[-2:], mode="bilinear", align_corners=False)
        p8_out = self.fuse8(l8 + f16_up)

        l4 = self.lat4(f4)
        p8_up = F.interpolate(self.td_8to4(p8_out), size=l4.shape[-2:], mode="bilinear", align_corners=False)
        p4_out = self.fuse4(l4 + p8_up)
        return f16_out, p8_out, p4_out


def _is_channels_last_weight(w: torch.Tensor) -> bool:
    """Detect 4D channels_last weights unambiguously, including `1x1` Conv2d weights (`C_in > 1`)."""
    if w.ndim != 4 or not w.is_contiguous(memory_format=torch.channels_last):
        return False
    if not w.is_contiguous():
        return True
    return w.shape[1] > 1 and w.stride(2) == w.shape[1] and w.stride(3) == w.shape[1]


def _conv_seq_split_kshared(
    seq: nn.Sequential,
    obj_bk: torch.Tensor,
    img_b: torch.Tensor,
    b: int,
    k: int,
    img_first: bool = False,
) -> torch.Tensor:
    """Lossless linear K-shared hoist for `seq(cat([obj_bk, img_b.expand(K)], dim=1))` (or `[img, obj]`).

    For `k == 1`, delegates directly to `seq(torch.cat(...))` (`0.00e+00` bit-identical, zero overhead).
    For `k > 1`, exploits exact linearity `Conv([A, B], [W_a, W_b]) == Conv(A, W_a) + Conv(B, W_b)` to
    run the `img_b` conv ONCE at batch `B` instead of `B*K`, eliminating `[BK, C_img, H, W]` expand/copy
    and `[BK, C_obj + C_img, H, W]` concatenation buffers with 0 extra params and 0 state_dict changes.
    """
    if obj_bk.dtype != img_b.dtype:
        common_dtype = torch.promote_types(obj_bk.dtype, img_b.dtype)
        obj_bk = obj_bk.to(dtype=common_dtype)
        img_b = img_b.to(dtype=common_dtype)
    if k == 1:
        cat_in = torch.cat([img_b, obj_bk], dim=1) if img_first else torch.cat([obj_bk, img_b], dim=1)
        return seq(cat_in)
    conv0 = seq[0]
    if not (isinstance(conv0, nn.Conv2d) and conv0.groups == 1 and conv0.padding_mode == "zeros"):
        c_img, h_in, w_in = img_b.shape[1], img_b.shape[2], img_b.shape[3]
        img_exp = img_b.unsqueeze(1).expand(b, k, c_img, h_in, w_in).reshape(b * k, c_img, h_in, w_in).contiguous()
        cat_in = torch.cat([img_exp, obj_bk], dim=1) if img_first else torch.cat([obj_bk, img_exp], dim=1)
        return seq(cat_in)

    c_obj = obj_bk.shape[1]
    c_img = img_b.shape[1]
    mem_fmt = torch.channels_last if _is_channels_last_weight(conv0.weight) else torch.contiguous_format
    if img_first:
        w_img, w_obj = conv0.weight.split((c_img, c_obj), dim=1)
    else:
        w_obj, w_img = conv0.weight.split((c_obj, c_img), dim=1)

    y_obj = F.conv2d(
        obj_bk,
        w_obj.contiguous(memory_format=mem_fmt),
        conv0.bias,
        stride=conv0.stride,
        padding=conv0.padding,
        dilation=conv0.dilation,
        groups=1,
    )
    y_img = F.conv2d(
        img_b,
        w_img.contiguous(memory_format=mem_fmt),
        None,
        stride=conv0.stride,
        padding=conv0.padding,
        dilation=conv0.dilation,
        groups=1,
    )
    c_out, h_out, w_out = y_obj.shape[1], y_obj.shape[2], y_obj.shape[3]
    x = (y_obj.reshape(b, k, c_out, h_out, w_out) + y_img.unsqueeze(1)).reshape(b * k, c_out, h_out, w_out)
    return run_seq_fused_gn_gelu(seq, x, start_idx=1)


class SharedMaskValueEncoder(nn.Module):
    """Encodes [target_mask, other_objects_mask] + F16 image features into object memory values."""

    supports_kshared_f16: bool = True

    def __init__(self, mem_dim: int = 256) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.mask_stem = FusedGNGELUSequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(32), 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(128), 128),
            nn.GELU(),
            nn.Conv2d(128, mem_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
        )
        self.fuse = FusedGNGELUSequential(
            nn.Conv2d(mem_dim * 2, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

    def forward(
        self,
        f16: torch.Tensor,
        mask: torch.Tensor,
        other_mask: torch.Tensor,
    ) -> torch.Tensor:
        bk = mask.shape[0]
        b_f = f16.shape[0]
        if b_f != bk and (b_f <= 0 or bk % b_f != 0):
            raise ValueError(f"mask batch ({bk}) must equal or be a multiple of f16 batch ({b_f})")
        k_rep = bk // b_f
        m_in = torch.cat([mask.to(f16.dtype), other_mask.to(f16.dtype)], dim=1)
        m_feat = self.mask_stem(m_in)
        if m_feat.shape[-2:] != f16.shape[-2:]:
            m_feat = F.interpolate(m_feat, size=f16.shape[-2:], mode="bilinear", align_corners=False)
        return _conv_seq_split_kshared(self.fuse, m_feat, f16, b=b_f, k=k_rep, img_first=True)


def compute_competitor_max_masks(
    masks: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
    seen_objects: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave-20 O(K) exact leave-one-out max competitor mask `other_fg_mask[k] = max_{j != k} (p_j * active_j)`.

    Strictly masked by `valid_objects & seen_objects` (immune to NaN/Inf in padded/unseen slots via `torch.where`),
    exact `0.0` when `K <= 1` or no other active object exists, `0` graph breaks under `torch.compile`.
    """
    active: Optional[torch.Tensor] = None
    if valid_objects is not None:
        active = valid_objects.to(dtype=torch.bool, device=masks.device)
    if seen_objects is not None:
        s_bool = seen_objects.to(dtype=torch.bool, device=masks.device)
        active = s_bool if active is None else (active & s_bool)

    if active is not None:
        while active.ndim < masks.ndim - 2:
            active = active.unsqueeze(1)
        m = torch.where(active.unsqueeze(-1).unsqueeze(-1), masks, torch.zeros_like(masks))
    else:
        m = masks

    k_dim = m.shape[-3]
    if k_dim <= 1:
        return torch.zeros_like(m)

    top2_vals, top2_idx = torch.topk(m, k=2, dim=-3)
    view_shape = [1] * (m.ndim - 3) + [k_dim, 1, 1]
    k_ids = torch.arange(k_dim, device=m.device, dtype=top2_idx.dtype).view(*view_shape)
    is_top1 = k_ids == top2_idx.narrow(-3, 0, 1)
    other_max = torch.where(is_top1, top2_vals.narrow(-3, 1, 1), top2_vals.narrow(-3, 0, 1))
    return other_max.clamp(0.0, 1.0)


class CompAwareMaskValueEncoder(SharedMaskValueEncoder):
    """Wave-20 Competitor-Aware `s16` Memory Value Encoder (`CompMemEnc`).

    Subclasses `SharedMaskValueEncoder` directly (`0` duplicate keys, `+17,824` params, `0B` extra state,
    original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` graph breaks).
    Consumes exact leave-one-out `other_fg_mask = max_{j != k} (p_j * active_j)` alongside `f16` appearance
    at stride-16 via a zero-initialized `comp_s16_out` projection -> **exact `0.00e+00` Step-0 warm-start**
    from Wave-15/16/17/19 checkpoints AND **exact `0.00e+00`** on `K == 1` single-object videos even after training!
    """

    supports_comp_mem: bool = True

    def __init__(self, mem_dim: int = 256, comp_f16_dim: int = 16, comp_hidden: int = 32) -> None:
        super().__init__(mem_dim=mem_dim)
        self.comp_f16_dim = int(comp_f16_dim)
        self.comp_hidden = int(comp_hidden)
        self.comp_f16_proj = nn.Conv2d(mem_dim, self.comp_f16_dim, kernel_size=1, bias=False)
        # Input channels: [comp_area_16 (1), comp_max_16 (1), self_x_comp_overlap_16 (1), f16_comp (comp_f16_dim)]
        self.comp_s16_enc = FusedGNGELUSequential(
            nn.Conv2d(3 + self.comp_f16_dim, self.comp_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.comp_hidden), self.comp_hidden),
            nn.GELU(),
        )
        self.comp_s16_out = nn.Conv2d(self.comp_hidden, mem_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.comp_s16_out.weight)
        self.comp_s16_out.weight._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        f16: torch.Tensor,
        mask: torch.Tensor,
        other_mask: torch.Tensor,
        comp_fg_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        v_base = super().forward(f16, mask, other_mask)
        if comp_fg_mask is None:
            return v_base
        h16, w16 = f16.shape[-2], f16.shape[-1]
        h_in, w_in = comp_fg_mask.shape[-2], comp_fg_mask.shape[-1]
        ph = h16 * 16 - h_in
        pw = w16 * 16 - w_in
        comp_m = comp_fg_mask.float()
        self_m = mask.float()
        if ph >= 0 and pw >= 0:
            if ph > 0 or pw > 0:
                comp_m = F.pad(comp_m, (0, pw, 0, ph))
                self_m = F.pad(self_m, (0, pw, 0, ph))
            comp_area_16 = F.avg_pool2d(comp_m, kernel_size=16, stride=16)
            comp_max_16 = F.max_pool2d(comp_m, kernel_size=16, stride=16)
            self_area_16 = F.avg_pool2d(self_m, kernel_size=16, stride=16)
        else:
            comp_area_16 = F.interpolate(comp_m, size=(h16, w16), mode="bilinear", align_corners=False)
            comp_max_16 = F.adaptive_max_pool2d(comp_m, output_size=(h16, w16))
            self_area_16 = F.interpolate(self_m, size=(h16, w16), mode="bilinear", align_corners=False)
        overlap_16 = (self_area_16 * comp_max_16).clamp(0.0, 1.0)
        comp_halo_16 = F.max_pool2d(comp_max_16, kernel_size=3, stride=1, padding=1).clamp(0.0, 1.0).to(dtype=f16.dtype)

        f16_c = self.comp_f16_proj(f16)
        b_f = f16.shape[0]
        bk = mask.shape[0]
        if b_f != bk:
            k_rep = bk // b_f
            f16_comp = (
                f16_c.unsqueeze(1) * comp_halo_16.reshape(b_f, k_rep, 1, h16, w16)
            ).reshape(bk, self.comp_f16_dim, h16, w16)
        else:
            f16_comp = f16_c * comp_halo_16
        comp_in = torch.cat(
            [
                comp_area_16.to(dtype=f16.dtype),
                comp_max_16.to(dtype=f16.dtype),
                overlap_16.to(dtype=f16.dtype),
                f16_comp,
            ],
            dim=1,
        )
        comp_feat = self.comp_s16_enc(comp_in)
        comp_delta = self.comp_s16_out(comp_feat) * comp_halo_16
        return v_base + comp_delta.to(dtype=v_base.dtype)


class SharedHighResMaskDecoder(nn.Module):
    """Shared P2/4 high-resolution mask readout decoder (identical across all 6 architectures)."""

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_fuse = FusedGNGELUSequential(
            nn.Conv2d(mem_dim * 2, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ResBlock2D(mem_dim),
        )
        self.up8_conv = FusedGNGELUSequential(
            nn.Conv2d(mem_dim + p8_dim, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(128), 128),
            nn.GELU(),
            ResBlock2D(128),
        )
        self.aux_head_8 = nn.Conv2d(128, 1, kernel_size=1)

        self.up4_conv = FusedGNGELUSequential(
            nn.Conv2d(128 + p4_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            ResBlock2D(64),
            ResBlock2D(64),
        )
        self.out_head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16)
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        # 1/16 -> 1/8
        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        # 1/8 -> 1/4
        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        logits_4 = self.out_head(x)

        logits_full = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)
        return logits_full.reshape(b, k, out_hw[0], out_hw[1]), aux8


def _safe_l2_normalize(x: torch.Tensor, dim: int, eps_sq: float = 1e-12) -> torch.Tensor:
    """Smooth, 100% NaN-proof L2 normalization (exact 0.0 backward gradient even at x == 0)."""
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True) + eps_sq)


def _masked_proto_cosine(
    emb_b_c_hw: torch.Tensor,
    w_bk_hw: torch.Tensor,
    eps_mass: float = 1e-3,
) -> torch.Tensor:
    """Compute per-object `O(HW)` cosine similarity `[B*K, 1, H, W]` against weighted prototype.

    Returns exact zeros for objects with negligible mass (`sum(w) <= eps_mass`, e.g. empty/unseen).
    """
    b, c, h, w = emb_b_c_hw.shape
    k = w_bk_hw.shape[1]
    hw = h * w
    emb_flat = emb_b_c_hw.reshape(b, c, hw).contiguous()  # [B, C, HW]
    w_flat = w_bk_hw.reshape(b, k, hw).contiguous()       # [B, K, HW]

    mass = w_flat.sum(dim=-1, keepdim=True)               # [B, K, 1]
    has_mass = mass > eps_mass
    denom = mass.clamp_min(1e-4)

    # [B, K, HW] @ [B, HW, C] -> [B, K, C] (strict FP32 under autocast; W25-AMP-1)
    with torch.amp.autocast(device_type=emb_flat.device.type, enabled=False):
        proto = torch.bmm(w_flat, emb_flat.transpose(1, 2).contiguous()) / denom
        proto = _safe_l2_normalize(proto, dim=-1)
        proto = torch.where(has_mass, proto, torch.zeros_like(proto)).contiguous()

        # [B, K, C] @ [B, C, HW] -> [B, K, HW]
        sim = torch.bmm(proto, emb_flat).reshape(b * k, 1, h, w)
    return sim


def _masked_proto_cosine_multi(
    emb_b_c_hw: torch.Tensor,
    weights_list: Sequence[torch.Tensor],
    eps_mass: float = 1e-3,
) -> Tuple[torch.Tensor, ...]:
    """Compute `_masked_proto_cosine` for multiple weight masks sharing ONE `emb_flat`/`emb_t` layout (0.00e+00 parity)."""
    b, c, h, w = emb_b_c_hw.shape
    hw = h * w
    emb_flat = emb_b_c_hw.reshape(b, c, hw).contiguous()  # [B, C, HW]
    emb_t = emb_flat.transpose(1, 2).contiguous()         # [B, HW, C]
    outs: List[torch.Tensor] = []
    # Strict FP32 under autocast (W25-AMP-1): matches `_masked_proto_cosine` with 0.00e+00 parity!
    with torch.amp.autocast(device_type=emb_flat.device.type, enabled=False):
        for w_bk_hw in weights_list:
            k = w_bk_hw.shape[1]
            w_flat = w_bk_hw.reshape(b, k, hw).contiguous()   # [B, K, HW]
            mass = w_flat.sum(dim=-1, keepdim=True)           # [B, K, 1]
            has_mass = mass > eps_mass
            denom = mass.clamp_min(1e-4)
            proto = torch.bmm(w_flat, emb_t) / denom
            proto = _safe_l2_normalize(proto, dim=-1)
            proto = torch.where(has_mass, proto, torch.zeros_like(proto)).contiguous()
            outs.append(torch.bmm(proto, emb_flat).reshape(b * k, 1, h, w))
    return tuple(outs)


class IterCorr2PassMaskDecoder(SharedHighResMaskDecoder):
    """Wave-13 2-Pass Prototype & s4/s8 Edge-Competition Mask Decoder (subclass of SharedHighResMaskDecoder).

    0 duplicate state_dict keys, automatic regional-compile fusion inside `student.mask_decoder`,
    0B extra streaming state, +0.140M params, and exact 0.00e+00 Step-0 warm-start parity from
    any `SharedHighResMaskDecoder` checkpoint thanks to zero-initialized `refine_gamma`.
    """

    accepts_competition_masks: bool = True
    PROTO_EDGE_CHANNELS: int = 11

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
    ) -> None:
        super().__init__(mem_dim=mem_dim, p8_dim=p8_dim, p4_dim=p4_dim)
        self.proto8_dim = int(proto8_dim)
        self.proto4_dim = int(proto4_dim)

        self.proto_proj_8 = nn.Sequential(
            nn.Conv2d(p8_dim, self.proto8_dim, kernel_size=1, bias=False),
            LayerNorm2d(self.proto8_dim),
        )
        self.proto_proj_4 = nn.Sequential(
            nn.Conv2d(p4_dim, self.proto4_dim, kernel_size=1, bias=False),
            LayerNorm2d(self.proto4_dim),
        )
        self.refiner_4 = FusedGNGELUSequential(
            nn.Conv2d(64 + self.PROTO_EDGE_CHANNELS, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            ResBlock2D(64),
        )
        self.refine_head = nn.Conv2d(64, 1, kernel_size=1)
        self.refine_head.weight._no_muon = True  # type: ignore[attr-defined]
        self.refine_gamma = nn.Parameter(torch.tensor(0.0))
        self.refine_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.refine_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        # --- Pass 1: Standard High-Res Decode to s4 ---
        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        # --- Pass 2: Multi-Object Edge Competition + s8/s4 O(HW) Prototype Matching ---
        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_4 = torch.softmax(agg_4, dim=1)[:, 1:]          # [B, K, H4, W4] FP32
        other_4 = compute_other_masks(probs_4, seen_obj)      # [B, K, H4, W4] FP32

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        # s4 L2-normalized appearance descriptors + FG / Global-BG / 5x5 Local-Ring-BG prototypes
        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        # s8 L2-normalized appearance descriptors + FG / Global-BG prototypes -> upsample to s4
        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)  # [BK, 11, H4, W4]

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        delta_4 = self.refine_head(ref_feat)
        logits_4 = coarse_4 + self.refine_gamma.to(dtype=coarse_4.dtype) * delta_4

        logits_full = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)
        return logits_full.reshape(b, k, out_hw[0], out_hw[1]), aux8


def _spatial_grad_mag(p: torch.Tensor) -> torch.Tensor:
    """Fast finite-difference gradient magnitude `|dx p| + |dy p|` preserving `[N, 1, H, W]`."""
    dx = F.pad((p[:, :, :, 1:] - p[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((p[:, :, 1:, :] - p[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 2.0)


class UncIterCorr2PassMaskDecoder(IterCorr2PassMaskDecoder):
    """Wave-15 Uncertainty-Gated Pass-2 + O(HW) s16->s8 Flow-Warped Prior Mask Decoder.

    Subclasses `IterCorr2PassMaskDecoder` directly (`0` duplicate keys, `+0.029M` params, `0B` state,
    original `GroupNorm` intact, `0` graph breaks, exact `0.00e+00` Step-0 warm-start from Wave-12/13/14).
    """

    accepts_competition_masks: bool = True
    accepts_flow_prior: bool = True
    UNC_FLOW_CHANNELS: int = 5  # [u_margin, grad_p, warped_prev_s4, warped_diff_4, flow_conf_s4]

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
        )
        self.unc_dim = int(unc_dim)
        self.unc_refiner_4 = FusedGNGELUSequential(
            nn.Conv2d(64 + self.UNC_FLOW_CHANNELS, self.unc_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.unc_dim), self.unc_dim),
            nn.GELU(),
            nn.Conv2d(self.unc_dim, self.unc_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.unc_dim), self.unc_dim),
            nn.GELU(),
        )
        self.unc_gate_head = nn.Conv2d(self.unc_dim, 1, kernel_size=1, bias=True)
        self.unc_delta_head = nn.Conv2d(self.unc_dim, 1, kernel_size=1, bias=True)
        self.unc_gate_head.weight._no_muon = True  # type: ignore[attr-defined]
        self.unc_delta_head.weight._no_muon = True  # type: ignore[attr-defined]

        self.unc_refine_gamma = nn.Parameter(torch.tensor(0.0))
        self.unc_refine_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.unc_refine_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)              # [B, K+1, H4, W4] FP32
        probs_4 = probs_full[:, 1:]                           # [B, K, H4, W4] FP32
        other_4 = compute_other_masks(probs_4, seen_obj)      # [B, K, H4, W4] FP32

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        # Wave-15 Top1-vs-Top2 Uncertainty Gate + O(HW) s8->s4 Flow-Warped Prior
        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False).reshape(
            b, k, out_hw[0], out_hw[1]
        )
        if return_pass1:
            return logits_full, aux8, coarse_bk4
        return logits_full, aux8


class MultiMaskUncIterCorr2PassMaskDecoder(UncIterCorr2PassMaskDecoder):
    """Wave-18 SAM-2.1 3-Mask Ambiguity Head (`M=3`: whole/primary, fine/part, context/broad).

    Subclasses `UncIterCorr2PassMaskDecoder` directly (`0` duplicate keys, `+0.037M` params, `0B` state,
    original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` graph breaks).
    `m=0` is exact parent `logits_4` (`0.00e+00` Step-0 warm-start when paired with zero-init `mm_select_gate`),
    while `m=1,2` add learned residual offsets with small asymmetric `[-0.25, +0.25]` bias init so Winner-Takes-All
    Oracle Loss specializes fine/whole/context candidates from Step 1.
    """

    supports_multimask: bool = True
    num_multimasks: int = 3

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        mm_dim: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
        )
        self.mm_dim = int(mm_dim)
        self.mm_branch_4 = FusedGNGELUSequential(
            nn.Conv2d(64 + self.unc_dim + 1, self.mm_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mm_dim), self.mm_dim),
            nn.GELU(),
            nn.Conv2d(self.mm_dim, self.mm_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mm_dim), self.mm_dim),
            nn.GELU(),
        )
        self.mm_delta_head = nn.Conv2d(self.mm_dim, 2, kernel_size=1, bias=True)
        self.mm_delta_head.weight._no_muon = True  # type: ignore[attr-defined]
        nn.init.normal_(self.mm_delta_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.mm_delta_head.bias.copy_(torch.tensor([-0.25, 0.25]))

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
        return_multimask: bool = False,
    ) -> Tuple[Any, ...]:
        if not return_multimask:
            return super().forward(
                readout=readout,
                f16=f16,
                p8=p8,
                p4=p4,
                out_hw=out_hw,
                return_aux=return_aux,
                valid_objects=valid_objects,
                seen_objects=seen_objects,
                warped_prev_s8=warped_prev_s8,
                prev_flow_conf_s8=prev_flow_conf_s8,
                return_pass1=return_pass1,
            )

        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False).reshape(
            b, k, out_hw[0], out_hw[1]
        )

        # Wave-18 SAM-2.1 M=3 candidate masks at s4: m=0 exact primary, m=1 fine/part, m=2 context/broad
        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4.dtype)
        mm_feat = self.mm_branch_4(torch.cat([x4, u_feat, norm_l4], dim=1))
        mm_deltas = self.mm_delta_head(mm_feat)  # [BK, 2, H4, W4]
        mm_logits_4 = torch.cat(
            [
                logits_4,
                logits_4 + mm_deltas[:, 0:1],
                logits_4 + mm_deltas[:, 1:2],
            ],
            dim=1,
        ).reshape(b, k, self.num_multimasks, h4, w4)

        if return_pass1:
            return logits_full, aux8, coarse_bk4, mm_logits_4
        return logits_full, aux8, mm_logits_4


class PS4xUncIterCorr2PassMaskDecoder(UncIterCorr2PassMaskDecoder):
    """Wave-19 PixelShuffle-4x (`PS4x-GN`) Edge-Aware High-Res `s4->s1` Residual Mask Decoder.

    Subclasses `UncIterCorr2PassMaskDecoder` directly (`0` duplicate keys, `+0.0334M` params, `0B` state,
    original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` graph breaks).
    Computes all sub-pixel convolutions at stride-4 (`1/16`th pixels) and unpacks crisp `4x4` edge-gated
    sub-pixel residuals via `F.pixel_shuffle(..., 4)` blended with zero-init `ps4_gamma = 0.0`
    (`exact 0.00e+00` Step-0 warm-start from Wave-15/16/17 `SPRINT` & `H-G-H-A`, odd-shape `130x214`/`480x854` safe).
    """

    supports_ps4x: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        ps4_dim: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
        )
        self.ps4_dim = int(ps4_dim)
        # Input: [x4 (64), u_feat (unc_dim), norm_l4 (1), grad_l4 (1)]
        self.ps4_proj = FusedGNGELUSequential(
            nn.Conv2d(64 + self.unc_dim + 2, self.ps4_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.ps4_dim), self.ps4_dim),
            nn.GELU(),
        )
        self.ps4_subpix = nn.Conv2d(self.ps4_dim, 16, kernel_size=3, padding=1, bias=True)
        self.ps4_edge_gate = nn.Conv2d(self.ps4_dim, 16, kernel_size=1, bias=True)
        self.ps4_edge_gate.weight._no_muon = True  # type: ignore[attr-defined]

        self.ps4_gamma = nn.Parameter(torch.tensor(0.0))
        self.ps4_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.ps4_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full_base = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)

        # Wave-19 PixelShuffle-4x (`PS4x-GN`) edge-aware sub-pixel s4->s1 residual (`ps4_gamma == 0.0` at Step 0!)
        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4.dtype)
        grad_l4 = _spatial_grad_mag(torch.sigmoid(logits_4.float())).to(dtype=x4.dtype)
        ps4_feat = self.ps4_proj(torch.cat([x4, u_feat, norm_l4, grad_l4], dim=1))
        ps4_sub = F.pixel_shuffle(self.ps4_subpix(ps4_feat), upscale_factor=4)
        ps4_gate = torch.sigmoid(F.pixel_shuffle(self.ps4_edge_gate(ps4_feat), upscale_factor=4))
        delta_ps4 = (ps4_gate * ps4_sub).to(dtype=logits_full_base.dtype)
        if delta_ps4.shape[-2:] != out_hw:
            if delta_ps4.shape[-2] >= out_hw[0] and delta_ps4.shape[-1] >= out_hw[1]:
                delta_ps4 = delta_ps4[..., : out_hw[0], : out_hw[1]]
            else:
                delta_ps4 = F.interpolate(delta_ps4, size=out_hw, mode="bilinear", align_corners=False)

        logits_full = (
            logits_full_base + self.ps4_gamma.to(dtype=logits_full_base.dtype) * delta_ps4
        ).reshape(b, k, out_hw[0], out_hw[1])

        if return_pass1:
            return logits_full, aux8, coarse_bk4
        return logits_full, aux8


class PS4xS8CorrMaskDecoder(PS4xUncIterCorr2PassMaskDecoder):
    """Wave-20 `LocalCorrS8` + `PS4x-GN` Edge-Aware High-Res Mask Decoder.

    Subclasses `PS4xUncIterCorr2PassMaskDecoder` directly (`0` duplicate keys, `+5,313` params over W19 `PS4x`,
    `0B` decoder state, original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` graph breaks).
    Fuses `O(HW x 25)` stride-8 local 4D correspondence maps `[warped_local_s8, warped_other_s8, local_margin_s8, local_conf_s8]`
    directly into stride-8 `up8_conv` features (feeding `aux_head_8`, `up4_conv`, Pass-1, Pass-2 & `PS4x-GN`) AND
    smoothly blends crisp `s8` local warped mask/conf into Pass-2 flow-prior refinement under zero-init `s8_corr_gamma = 0.0`
    (`exact 0.00e+00` Step-0 warm-start from Wave-15/16/17/19 checkpoints!).
    """

    supports_s8_corr: bool = True
    S8_CORR_CHANNELS: int = 4  # [warped_local_s8, warped_other_s8, local_margin_s8, local_conf_s8]

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        ps4_dim: int = 32,
        s8_corr_hidden: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
            ps4_dim=ps4_dim,
        )
        self.s8_corr_hidden = int(s8_corr_hidden)
        self.s8_corr_fuse = FusedGNGELUSequential(
            nn.Conv2d(self.S8_CORR_CHANNELS, self.s8_corr_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.s8_corr_hidden), self.s8_corr_hidden),
            nn.GELU(),
            nn.Conv2d(self.s8_corr_hidden, 128, kernel_size=1, bias=False),
        )
        self.s8_corr_gamma = nn.Parameter(torch.tensor(0.0))
        self.s8_corr_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.s8_corr_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
        local_corr_s8: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)

        # Wave-20 O(HW x 25) stride-8 local 4D correspondence injection (`s8_corr_gamma == 0.0` at Step 0!)
        eff_warped_prev_s8 = warped_prev_s8
        eff_prev_flow_conf_s8 = prev_flow_conf_s8
        if local_corr_s8 is not None:
            if local_corr_s8.shape[-2:] != (h8, w8):
                lc_s8 = F.interpolate(
                    local_corr_s8.float(), size=(h8, w8), mode="bilinear", align_corners=False
                ).to(dtype=x.dtype)
            else:
                lc_s8 = local_corr_s8.to(dtype=x.dtype)
            x = x + self.s8_corr_gamma.to(dtype=x.dtype) * self.s8_corr_fuse(lc_s8)

            blend = torch.tanh(self.s8_corr_gamma.float().abs() * 2.0).detach()
            lc_w = lc_s8[:, 0:1].float().clamp(0.0, 1.0)
            lc_c = lc_s8[:, 3:4].float().clamp(0.0, 1.0)
            if eff_warped_prev_s8 is not None:
                eff_warped_prev_s8 = (1.0 - blend) * eff_warped_prev_s8.float() + blend * lc_w
                if eff_prev_flow_conf_s8 is not None:
                    eff_prev_flow_conf_s8 = (1.0 - blend) * eff_prev_flow_conf_s8.float() + blend * lc_c
                else:
                    eff_prev_flow_conf_s8 = lc_c

        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if eff_warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(eff_warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if eff_prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(eff_prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full_base = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)

        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4.dtype)
        grad_l4 = _spatial_grad_mag(torch.sigmoid(logits_4.float())).to(dtype=x4.dtype)
        ps4_feat = self.ps4_proj(torch.cat([x4, u_feat, norm_l4, grad_l4], dim=1))
        ps4_sub = F.pixel_shuffle(self.ps4_subpix(ps4_feat), upscale_factor=4)
        ps4_gate = torch.sigmoid(F.pixel_shuffle(self.ps4_edge_gate(ps4_feat), upscale_factor=4))
        delta_ps4 = (ps4_gate * ps4_sub).to(dtype=logits_full_base.dtype)
        if delta_ps4.shape[-2:] != out_hw:
            if delta_ps4.shape[-2] >= out_hw[0] and delta_ps4.shape[-1] >= out_hw[1]:
                delta_ps4 = delta_ps4[..., : out_hw[0], : out_hw[1]]
            else:
                delta_ps4 = F.interpolate(delta_ps4, size=out_hw, mode="bilinear", align_corners=False)

        logits_full = (
            logits_full_base + self.ps4_gamma.to(dtype=logits_full_base.dtype) * delta_ps4
        ).reshape(b, k, out_hw[0], out_hw[1])

        if return_pass1:
            return logits_full, aux8, coarse_bk4
        return logits_full, aux8


class PS4xMS8FiLMMaskDecoder(PS4xS8CorrMaskDecoder):
    """Wave-21 Multi-Scale `s8` Correspondence (`d=1 ±16px` + `d=2 ±32px`) + Top-Down `s16->s8` Skip FiLM Decoder.

    Subclasses `PS4xS8CorrMaskDecoder` directly (`0` duplicate keys, `+30,466` params over W20 `PS4xS8Corr`,
    `0B` decoder state, original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` graph breaks):
    1. **Top-Down `s16->s8` Memory-Conditioned FiLM (`TopDownSkipFiLM`)**: predicts object-specific
       `[scale_8, shift_8]` from `s16` memory-fused features `in_fuse([readout, f16])` (cheap `1/16` spatial cost!)
       and modulates the object-agnostic `p8` skip BEFORE `up8_conv` under zero-init `film_gamma = 0.0`!
    2. **Multi-Scale `d=2 ±32px` Correspondence Branch (`ms8_d2_fuse`)**: fuses dilated `d=2` `5x5` correspondence
       maps (`local_corr_s8[:, 4:8]`) under zero-init `ms8_d2_gamma = 0.0` + confidence-aware `d=2` flow-prior
       takeover for fast MOSE/YTVOS motion & `StrideMix`.
    Guarantees **exact `0.00e+00` Step-0 warm-start** from Wave-20 `PS4xS8CorrMaskDecoder` (even with
    `s8_corr_gamma != 0` active!) AND from Wave-15/16/17/19 checkpoints!
    """

    supports_s8_corr: bool = True
    supports_ms8_corr: bool = True
    supports_td_film: bool = True
    MS8_CORR_CHANNELS: int = 8  # [d1 (4ch), d2 (4ch)]

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        ps4_dim: int = 32,
        s8_corr_hidden: int = 32,
        film_hidden: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
            ps4_dim=ps4_dim,
            s8_corr_hidden=s8_corr_hidden,
        )
        self.film_hidden = int(film_hidden)
        # 1. Top-Down s16->s8 Memory-Conditioned Skip FiLM (`+25,153` params at mem_dim=256, p8_dim=256, h=32)
        self.td_film_s16 = FusedGNGELUSequential(
            nn.Conv2d(mem_dim, self.film_hidden, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.film_hidden), self.film_hidden),
            nn.GELU(),
            nn.Conv2d(self.film_hidden, p8_dim * 2, kernel_size=1, bias=True),
        )
        self.film_gamma = nn.Parameter(torch.tensor(0.0))
        self.film_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.film_gamma._no_muon = True  # type: ignore[attr-defined]

        # 2. Dilated d=2 (±32px) stride-8 local 4D correspondence branch (`+5,313` params at h=32)
        self.ms8_d2_fuse = FusedGNGELUSequential(
            nn.Conv2d(self.S8_CORR_CHANNELS, self.s8_corr_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.s8_corr_hidden), self.s8_corr_hidden),
            nn.GELU(),
            nn.Conv2d(self.s8_corr_hidden, 128, kernel_size=1, bias=False),
        )
        self.ms8_d2_gamma = nn.Parameter(torch.tensor(0.0))
        self.ms8_d2_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.ms8_d2_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
        local_corr_s8: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x16 = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]

        # Wave-21 Top-Down s16->s8 Memory-Conditioned FiLM Modulation (`film_gamma == 0.0` at Step 0!)
        film_16 = self.td_film_s16(x16)
        film_8 = F.interpolate(film_16.float(), size=(h8, w8), mode="bilinear", align_corners=False)
        raw_scale, raw_shift = film_8.chunk(2, dim=1)
        scale_8 = torch.tanh(raw_scale).to(dtype=p8.dtype)
        shift_8 = (2.0 * torch.tanh(0.5 * raw_shift)).to(dtype=p8.dtype)
        p8_b = p8.unsqueeze(1)
        p8_delta = (
            scale_8.reshape(b, k, p8.shape[1], h8, w8) * p8_b
            + shift_8.reshape(b, k, p8.shape[1], h8, w8)
        ).reshape(bk, p8.shape[1], h8, w8)

        x = F.interpolate(x16, size=(h8, w8), mode="bilinear", align_corners=False)
        if k == 1:
            p8_mod = p8 + self.film_gamma.to(dtype=p8.dtype) * p8_delta
            x = self.up8_conv(torch.cat([x, p8_mod], dim=1))
        else:
            # Exact linear decomposition matching `_conv_seq_split_kshared(self.up8_conv, x, p8, b, k)`
            # bit-for-bit (`0.00e+00`) at Step-0 (`film_gamma == 0.0`) while avoiding `p8_exp` & `cat`!
            conv0 = self.up8_conv[0]
            if not (isinstance(conv0, nn.Conv2d) and conv0.groups == 1 and conv0.padding_mode == "zeros"):
                p8_exp = p8_b.expand(b, k, p8.shape[1], h8, w8).reshape(bk, p8.shape[1], h8, w8).contiguous()
                p8_mod = p8_exp + self.film_gamma.to(dtype=p8.dtype) * p8_delta
                x = self.up8_conv(torch.cat([x, p8_mod], dim=1))
            else:
                x_in = x
                p8_in = p8
                d_in = p8_delta
                if x_in.dtype != p8_in.dtype:
                    common_dtype = torch.promote_types(x_in.dtype, p8_in.dtype)
                    x_in = x_in.to(dtype=common_dtype)
                    p8_in = p8_in.to(dtype=common_dtype)
                    d_in = d_in.to(dtype=common_dtype)
                mem_fmt = (
                    torch.channels_last
                    if _is_channels_last_weight(conv0.weight)
                    else torch.contiguous_format
                )
                w_x, w_p8 = conv0.weight.split((x_in.shape[1], p8_in.shape[1]), dim=1)
                w_p8_c = w_p8.contiguous(memory_format=mem_fmt)
                y_x = F.conv2d(
                    x_in,
                    w_x.contiguous(memory_format=mem_fmt),
                    conv0.bias,
                    stride=conv0.stride,
                    padding=conv0.padding,
                    dilation=conv0.dilation,
                    groups=1,
                )
                y_p8 = F.conv2d(
                    p8_in,
                    w_p8_c,
                    None,
                    stride=conv0.stride,
                    padding=conv0.padding,
                    dilation=conv0.dilation,
                    groups=1,
                )
                y_delta = F.conv2d(
                    d_in,
                    w_p8_c,
                    None,
                    stride=conv0.stride,
                    padding=conv0.padding,
                    dilation=conv0.dilation,
                    groups=1,
                )
                c_out, h_out, w_out = y_x.shape[1], y_x.shape[2], y_x.shape[3]
                x = (y_x.reshape(b, k, c_out, h_out, w_out) + y_p8.unsqueeze(1)).reshape(bk, c_out, h_out, w_out)
                x = x + self.film_gamma.to(dtype=x.dtype) * y_delta
                for idx in range(1, len(self.up8_conv)):
                    x = self.up8_conv[idx](x)

        # Wave-20 d=1 (±16px) + Wave-21 d=2 (±32px) stride-8 local 4D correspondence injection
        eff_warped_prev_s8 = warped_prev_s8
        eff_prev_flow_conf_s8 = prev_flow_conf_s8
        if local_corr_s8 is not None:
            if local_corr_s8.shape[-2:] != (h8, w8):
                lc_s8 = F.interpolate(
                    local_corr_s8.float(), size=(h8, w8), mode="bilinear", align_corners=False
                ).to(dtype=x.dtype)
            else:
                lc_s8 = local_corr_s8.to(dtype=x.dtype)

            lc_d1 = lc_s8[:, 0:4]
            x = x + self.s8_corr_gamma.to(dtype=x.dtype) * self.s8_corr_fuse(lc_d1)

            blend_d1 = torch.tanh(self.s8_corr_gamma.float().abs() * 2.0).detach()
            lc1_w = lc_d1[:, 0:1].float().clamp(0.0, 1.0)
            lc1_c = lc_d1[:, 3:4].float().clamp(0.0, 1.0)
            if eff_warped_prev_s8 is not None:
                eff_warped_prev_s8 = (1.0 - blend_d1) * eff_warped_prev_s8.float() + blend_d1 * lc1_w
                if eff_prev_flow_conf_s8 is not None:
                    eff_prev_flow_conf_s8 = (1.0 - blend_d1) * eff_prev_flow_conf_s8.float() + blend_d1 * lc1_c
                else:
                    eff_prev_flow_conf_s8 = lc1_c

            if lc_s8.shape[1] >= self.MS8_CORR_CHANNELS:
                lc_d2 = lc_s8[:, 4:8]
                x = x + self.ms8_d2_gamma.to(dtype=x.dtype) * self.ms8_d2_fuse(lc_d2)
                blend_d2 = torch.tanh(self.ms8_d2_gamma.float().abs() * 2.0).detach()
                lc2_w = lc_d2[:, 0:1].float().clamp(0.0, 1.0)
                lc2_c = lc_d2[:, 3:4].float().clamp(0.0, 1.0)
                if eff_warped_prev_s8 is not None:
                    # Confidence-aware d=2 takeover: d=2 overrides where d=1 loses fast motion (exact 0.0 when gamma==0)
                    d2_adv = (lc2_c / (lc1_c + lc2_c + 1e-4)).clamp(0.0, 1.0)
                    w_d2 = blend_d2 * d2_adv
                    eff_warped_prev_s8 = (1.0 - w_d2) * eff_warped_prev_s8.float() + w_d2 * lc2_w
                    if eff_prev_flow_conf_s8 is not None:
                        eff_prev_flow_conf_s8 = (1.0 - w_d2) * eff_prev_flow_conf_s8.float() + w_d2 * lc2_c
                    else:
                        eff_prev_flow_conf_s8 = lc2_c

        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if eff_warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(eff_warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if eff_prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(eff_prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full_base = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)

        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4.dtype)
        grad_l4 = _spatial_grad_mag(torch.sigmoid(logits_4.float())).to(dtype=x4.dtype)
        ps4_feat = self.ps4_proj(torch.cat([x4, u_feat, norm_l4, grad_l4], dim=1))
        ps4_sub = F.pixel_shuffle(self.ps4_subpix(ps4_feat), upscale_factor=4)
        ps4_gate = torch.sigmoid(F.pixel_shuffle(self.ps4_edge_gate(ps4_feat), upscale_factor=4))
        delta_ps4 = (ps4_gate * ps4_sub).to(dtype=logits_full_base.dtype)
        if delta_ps4.shape[-2:] != out_hw:
            if delta_ps4.shape[-2] >= out_hw[0] and delta_ps4.shape[-1] >= out_hw[1]:
                delta_ps4 = delta_ps4[..., : out_hw[0], : out_hw[1]]
            else:
                delta_ps4 = F.interpolate(delta_ps4, size=out_hw, mode="bilinear", align_corners=False)

        logits_full = (
            logits_full_base + self.ps4_gamma.to(dtype=logits_full_base.dtype) * delta_ps4
        ).reshape(b, k, out_hw[0], out_hw[1])

        if return_pass1:
            return logits_full, aux8, coarse_bk4
        return logits_full, aux8


class PS4xMemS8MaskDecoder(PS4xS8CorrMaskDecoder):
    """Wave-22 Multi-Frame `s8` Key->Value Memory Readout + `PS4x-GN` Edge-Aware High-Res Mask Decoder.

    Subclasses `PS4xS8CorrMaskDecoder` directly (`0` duplicate keys, `+6,465` params over W20 `PS4xS8Corr`,
    `0B` decoder state, original `GroupNorm` intact — ZERO `RMSNorm2D`, `0` Muon leaks, `0` graph breaks).
    `mems8_fuse` sees ALL 8 local-correspondence channels (`t-1` W20 maps + joint multi-frame maps), so it can
    explicitly detect `t-1` vs multi-frame disagreement (occlusion / drift), gated by zero-init `mems8_gamma = 0.0`;
    the confidence-weighted multi-frame warp also takes over the Pass-2 flow prior (exact `0.0` when gamma is `0`).
    Guarantees **exact `0.00e+00` Step-0 warm-start** from Wave-20 `PS4xS8CorrMaskDecoder` (even with
    `s8_corr_gamma != 0` active!) AND from Wave-15/16/17/19 checkpoints!
    """

    supports_s8_corr: bool = True
    supports_mems8: bool = True
    MEMS8_IN_CHANNELS: int = 8  # [d1 (4ch), multi-frame (4ch)]

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        proto8_dim: int = 64,
        proto4_dim: int = 48,
        unc_dim: int = 32,
        ps4_dim: int = 32,
        s8_corr_hidden: int = 32,
        mems8_hidden: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            p8_dim=p8_dim,
            p4_dim=p4_dim,
            proto8_dim=proto8_dim,
            proto4_dim=proto4_dim,
            unc_dim=unc_dim,
            ps4_dim=ps4_dim,
            s8_corr_hidden=s8_corr_hidden,
        )
        self.mems8_hidden = int(mems8_hidden)
        self.mems8_fuse = FusedGNGELUSequential(
            nn.Conv2d(self.MEMS8_IN_CHANNELS, self.mems8_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mems8_hidden), self.mems8_hidden),
            nn.GELU(),
            nn.Conv2d(self.mems8_hidden, 128, kernel_size=1, bias=False),
        )
        self.mems8_gamma = nn.Parameter(torch.tensor(0.0))
        self.mems8_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.mems8_gamma._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        return_aux: bool = False,
        valid_objects: Optional[torch.Tensor] = None,
        seen_objects: Optional[torch.Tensor] = None,
        warped_prev_s8: Optional[torch.Tensor] = None,
        prev_flow_conf_s8: Optional[torch.Tensor] = None,
        return_pass1: bool = False,
        local_corr_s8: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
    ]:
        b, k, c16, h16, w16 = readout.shape
        bk = b * k

        r_flat = readout.reshape(bk, c16, h16, w16).contiguous()
        x = _conv_seq_split_kshared(self.in_fuse, r_flat, f16, b=b, k=k)

        h8, w8 = p8.shape[-2:]
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = _conv_seq_split_kshared(self.up8_conv, x, p8, b=b, k=k)

        # Wave-20 d=1 (t-1) + Wave-22 multi-frame stride-8 local 4D correspondence injection
        eff_warped_prev_s8 = warped_prev_s8
        eff_prev_flow_conf_s8 = prev_flow_conf_s8
        if local_corr_s8 is not None:
            if local_corr_s8.shape[-2:] != (h8, w8):
                lc_s8 = F.interpolate(
                    local_corr_s8.float(), size=(h8, w8), mode="bilinear", align_corners=False
                ).to(dtype=x.dtype)
            else:
                lc_s8 = local_corr_s8.to(dtype=x.dtype)
            x = x + self.s8_corr_gamma.to(dtype=x.dtype) * self.s8_corr_fuse(lc_s8[:, 0:4].contiguous())

            blend = torch.tanh(self.s8_corr_gamma.float().abs() * 2.0).detach()
            lc_w = lc_s8[:, 0:1].float().clamp(0.0, 1.0)
            lc_c = lc_s8[:, 3:4].float().clamp(0.0, 1.0)
            if eff_warped_prev_s8 is not None:
                eff_warped_prev_s8 = (1.0 - blend) * eff_warped_prev_s8.float() + blend * lc_w
                if eff_prev_flow_conf_s8 is not None:
                    eff_prev_flow_conf_s8 = (1.0 - blend) * eff_prev_flow_conf_s8.float() + blend * lc_c
                else:
                    eff_prev_flow_conf_s8 = lc_c

            # Wave-22 Multi-Frame s8 Key->Value Memory Readout (`mems8_gamma == 0.0` at Step 0 -> exact W20 identity!)
            if lc_s8.shape[1] >= self.MEMS8_IN_CHANNELS:
                x = x + self.mems8_gamma.to(dtype=x.dtype) * self.mems8_fuse(lc_s8[:, 0 : self.MEMS8_IN_CHANNELS].contiguous())
                blend_mf = torch.tanh(self.mems8_gamma.float().abs() * 2.0).detach()
                mf_w = lc_s8[:, 4:5].float().clamp(0.0, 1.0)
                mf_c = lc_s8[:, 7:8].float().clamp(0.0, 1.0)
                if eff_warped_prev_s8 is not None:
                    w_mf = blend_mf * mf_c
                    eff_warped_prev_s8 = (1.0 - w_mf) * eff_warped_prev_s8.float() + w_mf * mf_w
                    if eff_prev_flow_conf_s8 is not None:
                        eff_prev_flow_conf_s8 = (1.0 - w_mf) * eff_prev_flow_conf_s8.float() + w_mf * mf_c
                    else:
                        eff_prev_flow_conf_s8 = mf_c

        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        h4, w4 = p4.shape[-2:]
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x4 = _conv_seq_split_kshared(self.up4_conv, x, p4, b=b, k=k)
        coarse_4 = self.out_head(x4)  # [BK, 1, H4, W4]

        coarse_bk4 = coarse_4.reshape(b, k, h4, w4)
        if valid_objects is None:
            valid_obj = torch.ones((b, k), dtype=torch.bool, device=readout.device)
        else:
            valid_obj = valid_objects.to(dtype=torch.bool, device=readout.device)
        if seen_objects is None:
            seen_obj = valid_obj
        else:
            seen_obj = seen_objects.to(dtype=torch.bool, device=readout.device) & valid_obj

        agg_4 = soft_aggregate_logits(coarse_bk4.float(), valid_objects=valid_obj, seen_objects=seen_obj)
        probs_full = torch.softmax(agg_4, dim=1)
        probs_4 = probs_full[:, 1:]
        other_4 = compute_other_masks(probs_4, seen_obj)

        p_self_bk = probs_4.reshape(bk, 1, h4, w4)
        p_other_bk = other_4.reshape(bk, 1, h4, w4)
        ent_4 = 4.0 * p_self_bk * (1.0 - p_self_bk)
        norm_coarse = coarse_4.float().clamp(-8.0, 8.0) / 8.0

        e4 = _safe_l2_normalize(self.proto_proj_4(p4).float(), dim=1).contiguous()
        bg_pure_4 = (1.0 - probs_4 - other_4).clamp(0.0, 1.0)
        dilated_4 = F.max_pool2d(p_self_bk, kernel_size=5, stride=1, padding=2).reshape(b, k, h4, w4)
        ring_bg_4 = (dilated_4 - probs_4).clamp(0.0, 1.0) * (1.0 - other_4).clamp(0.0, 1.0)

        sim_fg_4, sim_bg_4, sim_ring_4 = _masked_proto_cosine_multi(e4, (probs_4, bg_pure_4, ring_bg_4))
        margin_4 = sim_fg_4 - sim_ring_4

        e8 = _safe_l2_normalize(self.proto_proj_8(p8).float(), dim=1).contiguous()
        probs_8 = F.interpolate(p_self_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        other_8 = F.interpolate(p_other_bk, size=(h8, w8), mode="area").reshape(b, k, h8, w8)
        bg_pure_8 = (1.0 - probs_8 - other_8).clamp(0.0, 1.0)

        sim_fg_8_raw, sim_bg_8_raw = _masked_proto_cosine_multi(e8, (probs_8, bg_pure_8))
        sim_fg_8 = F.interpolate(sim_fg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        sim_bg_8 = F.interpolate(sim_bg_8_raw, size=(h4, w4), mode="bilinear", align_corners=False)
        margin_8 = sim_fg_8 - sim_bg_8

        proto_edge = torch.cat(
            [
                sim_fg_8,
                sim_bg_8,
                margin_8,
                sim_fg_4,
                sim_bg_4,
                sim_ring_4,
                margin_4,
                p_self_bk,
                p_other_bk,
                ent_4,
                norm_coarse,
            ],
            dim=1,
        ).to(dtype=x4.dtype)

        ref_feat = self.refiner_4(torch.cat([x4, proto_edge], dim=1))
        base_delta_4 = self.refine_head(ref_feat)

        top2_vals = torch.topk(probs_full, k=2, dim=1).values
        u_margin_b = (1.0 - (top2_vals[:, 0:1] - top2_vals[:, 1:2])).clamp(0.0, 1.0)
        u_margin_bk = u_margin_b.unsqueeze(1).expand(b, k, 1, h4, w4).reshape(bk, 1, h4, w4)
        grad_p_bk = _spatial_grad_mag(p_self_bk)

        seen_bk = seen_obj.float().reshape(bk, 1, 1, 1)
        if eff_warped_prev_s8 is not None:
            warped_prev_4 = (
                F.interpolate(eff_warped_prev_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                * seen_bk
            )
            if eff_prev_flow_conf_s8 is not None:
                flow_conf_4 = (
                    F.interpolate(eff_prev_flow_conf_s8.float(), size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                    * seen_bk
                )
            else:
                flow_conf_4 = torch.ones_like(warped_prev_4) * seen_bk
            warped_diff_4 = (warped_prev_4 - p_self_bk) * flow_conf_4
        else:
            warped_prev_4 = torch.zeros_like(p_self_bk)
            flow_conf_4 = torch.zeros_like(p_self_bk)
            warped_diff_4 = torch.zeros_like(p_self_bk)

        unc_flow_in = torch.cat(
            [u_margin_bk, grad_p_bk, warped_prev_4, warped_diff_4, flow_conf_4],
            dim=1,
        ).to(dtype=x4.dtype)
        u_feat = self.unc_refiner_4(torch.cat([x4, unc_flow_in], dim=1))
        u_gate = (0.5 + u_margin_bk.to(dtype=x4.dtype)) * torch.sigmoid(self.unc_gate_head(u_feat))
        u_delta_4 = u_gate * self.unc_delta_head(u_feat)

        logits_4 = (
            coarse_4
            + self.refine_gamma.to(dtype=coarse_4.dtype) * base_delta_4
            + self.unc_refine_gamma.to(dtype=coarse_4.dtype) * u_delta_4
        )
        logits_full_base = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)

        norm_l4 = (logits_4.float().clamp(-8.0, 8.0) / 8.0).to(dtype=x4.dtype)
        grad_l4 = _spatial_grad_mag(torch.sigmoid(logits_4.float())).to(dtype=x4.dtype)
        ps4_feat = self.ps4_proj(torch.cat([x4, u_feat, norm_l4, grad_l4], dim=1))
        ps4_sub = F.pixel_shuffle(self.ps4_subpix(ps4_feat), upscale_factor=4)
        ps4_gate = torch.sigmoid(F.pixel_shuffle(self.ps4_edge_gate(ps4_feat), upscale_factor=4))
        delta_ps4 = (ps4_gate * ps4_sub).to(dtype=logits_full_base.dtype)
        if delta_ps4.shape[-2:] != out_hw:
            if delta_ps4.shape[-2] >= out_hw[0] and delta_ps4.shape[-1] >= out_hw[1]:
                delta_ps4 = delta_ps4[..., : out_hw[0], : out_hw[1]]
            else:
                delta_ps4 = F.interpolate(delta_ps4, size=out_hw, mode="bilinear", align_corners=False)

        logits_full = (
            logits_full_base + self.ps4_gamma.to(dtype=logits_full_base.dtype) * delta_ps4
        ).reshape(b, k, out_hw[0], out_hw[1])

        if return_pass1:
            return logits_full, aux8, coarse_bk4
        return logits_full, aux8


class DistillProjectorHead(nn.Module):
    """Training-only pluggable multi-scale Feature-KD projector (excluded from ~128M inference params).

    Maps student `(feat_4, feat_8, feat_16)` (either 4D `[N, C, H, W]` or 5D `[B, T, C, H, W]`)
    to teacher channel widths `(C4_t, C8_t, C16_t)` with optional automatic spatial alignment.
    """

    def __init__(
        self,
        student_dims: Tuple[int, int, int] = (128, 256, 256),
        teacher_dims: Tuple[int, int, int] = (256, 256, 256),
        use_mlp_proj: bool = True,
        mem_student_dim: Optional[int] = 256,
        mem_teacher_dim: Optional[int] = 256,
    ) -> None:
        super().__init__()
        self.student_dims = tuple(int(c) for c in student_dims)
        self.teacher_dims = tuple(int(c) for c in teacher_dims)
        self.use_mlp_proj = use_mlp_proj

        def _make_proj(c_in: int, c_out: int) -> nn.Module:
            if not use_mlp_proj:
                return nn.Sequential(
                    nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
                    LayerNorm2d(c_out),
                )
            mid = max(c_in, c_out)
            return nn.Sequential(
                nn.Conv2d(c_in, mid, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups(mid), mid),
                nn.GELU(),
                nn.Conv2d(mid, c_out, kernel_size=1, bias=True),
            )

        self.proj_4 = _make_proj(self.student_dims[0], self.teacher_dims[0])
        self.proj_8 = _make_proj(self.student_dims[1], self.teacher_dims[1])
        self.proj_16 = _make_proj(self.student_dims[2], self.teacher_dims[2])
        self.proj_mem = (
            _make_proj(int(mem_student_dim), int(mem_teacher_dim))
            if (mem_student_dim is not None and mem_teacher_dim is not None)
            else None
        )

    @staticmethod
    def _apply_scale(
        feat: torch.Tensor,
        proj: nn.Module,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        orig_prefix = feat.shape[:-3]
        c, h, w = feat.shape[-3], feat.shape[-2], feat.shape[-1]
        x = feat.reshape(-1, c, h, w)
        y = proj(x)
        if target_hw is not None and y.shape[-2:] != target_hw:
            y = F.interpolate(y, size=target_hw, mode="bilinear", align_corners=False)
        return y.reshape(*orig_prefix, y.shape[1], y.shape[2], y.shape[3])

    def forward(
        self,
        student_feats: Dict[str, torch.Tensor],
        target_hws: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        thw = target_hws or {}
        out: Dict[str, torch.Tensor] = {
            "feat_4": self._apply_scale(student_feats["feat_4"], self.proj_4, thw.get("feat_4")),
            "feat_8": self._apply_scale(student_feats["feat_8"], self.proj_8, thw.get("feat_8")),
            "feat_16": self._apply_scale(student_feats["feat_16"], self.proj_16, thw.get("feat_16")),
        }
        if self.proj_mem is not None and "mem_feat_16" in student_feats:
            out["mem_feat_16"] = self._apply_scale(
                student_feats["mem_feat_16"], self.proj_mem, thw.get("mem_feat_16")
            )
        return out


def build_2d_sincos_pos_emb(
    h: int,
    w: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Resolution-independent 2D sinusoidal positional embedding [1, H*W, dim]."""
    if dim % 4 != 0:
        raise ValueError(f"2D sincos pos emb dim must be divisible by 4, got {dim}")
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (temperature ** omega)

    y = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32) * math.pi
    x = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32) * math.pi
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return emb.unsqueeze(0).to(dtype=dtype)
