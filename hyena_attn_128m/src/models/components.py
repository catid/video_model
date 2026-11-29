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
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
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
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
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

        self.lat32 = nn.Sequential(
            nn.Conv2d(c32, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
        )
        self.lat16 = nn.Sequential(
            nn.Conv2d(c16, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
        )
        self.fuse16 = nn.Sequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        self.lat8 = nn.Sequential(
            nn.Conv2d(c8, p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
        )
        self.td_16to8 = (
            nn.Identity()
            if mem_dim == p8_dim
            else nn.Conv2d(mem_dim, p8_dim, kernel_size=1, bias=False)
        )
        self.fuse8 = nn.Sequential(
            nn.Conv2d(p8_dim, p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
        )

        self.lat4 = nn.Sequential(
            nn.Conv2d(c4, p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
        )
        self.td_8to4 = nn.Conv2d(p8_dim, p4_dim, kernel_size=1, bias=False)
        self.fuse4 = nn.Sequential(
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
        self.branch16 = nn.Sequential(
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
        self.branch8 = nn.Sequential(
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
        self.branch4 = nn.Sequential(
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
        self.lat15 = nn.Sequential(
            nn.Conv2d(self.in_dim, self.mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
        )
        self.lat11 = nn.Sequential(
            nn.Conv2d(self.in_dim, self.mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
        )
        self.fuse16 = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(self.mem_dim, self.mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.mem_dim), self.mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(self.mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        # 1/8 mid-depth unfold (block 7) + top-down semantic guidance from f16_out
        self.up8_t7 = nn.Sequential(
            nn.ConvTranspose2d(self.in_dim, self.p8_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
        )
        self.td_16to8 = nn.Sequential(
            nn.Conv2d(self.mem_dim, self.p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
        )
        self.fuse8 = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(self.p8_dim, self.p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p8_dim), self.p8_dim),
            nn.GELU(),
        )

        # 1/4 early-depth unfold (block 3) + top-down guidance from p8_full
        mid4 = self.p8_dim
        self.up4_t3 = nn.Sequential(
            nn.ConvTranspose2d(self.in_dim, mid4, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(mid4), mid4),
            nn.GELU(),
            nn.ConvTranspose2d(mid4, self.p4_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_gn_groups(self.p4_dim), self.p4_dim),
        )
        self.td_8to4 = nn.Sequential(
            nn.Conv2d(self.p8_dim, self.p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(self.p4_dim), self.p4_dim),
        )
        self.fuse4 = nn.Sequential(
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
        self.branch16 = nn.Sequential(
            nn.Conv2d(c16, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

        # 1/8 skip lateral + top-down fusion
        self.lat8 = nn.Sequential(
            nn.Conv2d(c8, p8_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
        )
        self.td_16to8 = (
            nn.Identity()
            if mem_dim == p8_dim
            else nn.Conv2d(mem_dim, p8_dim, kernel_size=1, bias=False)
        )
        self.fuse8 = nn.Sequential(
            nn.Conv2d(p8_dim, p8_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(p8_dim), p8_dim),
            nn.GELU(),
            ConvNeXtBlock2D(p8_dim, kernel_size=3, mlp_ratio=1.5),
        )

        # 1/4 skip lateral + top-down fusion (crisp fine-edge detail)
        self.lat4 = nn.Sequential(
            nn.Conv2d(c4, p4_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(p4_dim), p4_dim),
        )
        self.td_8to4 = nn.Conv2d(p8_dim, p4_dim, kernel_size=1, bias=False)
        self.fuse4 = nn.Sequential(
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


class SharedMaskValueEncoder(nn.Module):
    """Encodes [target_mask, other_objects_mask] + F16 image features into object memory values."""

    def __init__(self, mem_dim: int = 256) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.mask_stem = nn.Sequential(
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
        self.fuse = nn.Sequential(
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
        m_in = torch.cat([mask.to(f16.dtype), other_mask.to(f16.dtype)], dim=1)
        m_feat = self.mask_stem(m_in)
        if m_feat.shape[-2:] != f16.shape[-2:]:
            m_feat = F.interpolate(m_feat, size=f16.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f16, m_feat], dim=1))


class SharedHighResMaskDecoder(nn.Module):
    """Shared P2/4 high-resolution mask readout decoder (identical across all 6 architectures)."""

    def __init__(
        self,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_fuse = nn.Sequential(
            nn.Conv2d(mem_dim * 2, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ResBlock2D(mem_dim),
        )
        self.up8_conv = nn.Sequential(
            nn.Conv2d(mem_dim + p8_dim, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(128), 128),
            nn.GELU(),
            ResBlock2D(128),
        )
        self.aux_head_8 = nn.Conv2d(128, 1, kernel_size=1)

        self.up4_conv = nn.Sequential(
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
        f16_exp = f16.unsqueeze(1).expand(b, k, c16, h16, w16).reshape(bk, c16, h16, w16)
        x = self.in_fuse(torch.cat([r_flat, f16_exp], dim=1))

        # 1/16 -> 1/8
        h8, w8 = p8.shape[-2:]
        p8_exp = p8.unsqueeze(1).expand(b, k, p8.shape[1], h8, w8).reshape(bk, p8.shape[1], h8, w8)
        x = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
        x = self.up8_conv(torch.cat([x, p8_exp], dim=1))
        aux8 = self.aux_head_8(x).reshape(b, k, h8, w8) if return_aux else None

        # 1/8 -> 1/4
        h4, w4 = p4.shape[-2:]
        p4_exp = p4.unsqueeze(1).expand(b, k, p4.shape[1], h4, w4).reshape(bk, p4.shape[1], h4, w4)
        x = F.interpolate(x, size=(h4, w4), mode="bilinear", align_corners=False)
        x = self.up4_conv(torch.cat([x, p4_exp], dim=1))
        logits_4 = self.out_head(x)

        logits_full = F.interpolate(logits_4, size=out_hw, mode="bilinear", align_corners=False)
        return logits_full.reshape(b, k, out_hw[0], out_hw[1]), aux8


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
