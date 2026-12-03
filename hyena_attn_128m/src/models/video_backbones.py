"""Video-Native ~128M Hybrid Spatio-Temporal Backbones (HyenaND + Full Attention).

Implements both backbone families for the 6-architecture fixed-budget VOS search:
  1. `VideoHybridPyramidBackbone`: 4-stage hierarchical video pyramid supporting any
     per-stage block pattern of `H_st` (2D+1D-T causal HyenaND), `A_st` (Causal 3D-RoPE
     Full Attention), and `H_3d` (Native Joint 3D HyenaND). Powers architectures #1-#5:
       - `vid_hhaa_2d1d_pyr_128m`    (Stage-split HHAA: H_st S1-S2, A_st S3-S4)
       - `vid_ha_interleaved_st_128m`(1:1 (H_st, A_st) interleaved across S2-S4)
       - `vid_hhha_st_heavy_128m`    (3:1 (H_st, H_st, H_st, A_st) subquadratic-heavy)
       - `vid_hhaa_3d_native_128m`   (Native Joint 3D HyenaND S1-S2 + Causal ST Attn S3-S4)
       - `vid_hhaa_wide_shallow_128m`(Wide-shallow shape variant of HHAA video pyramid)
  2. `VideoViT5IsotropicBackbone`: Single-scale `p_t=1, p_h=16, p_w=16` isotropic Video
     ViT-5 `(H_st, A_st) x N` with 3D dual-base RoPE + 4 perfect-square register tokens.
     Powers architecture #6:
       - `vid_vit5_ha_3d_iso_128m`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from nvSubquadratic.nvsubquadratic.modules.rms_norm import RMSNorm

from .components import LayerNorm2d
from .st_blocks import (
    CausalSTAsymKVAttentionBlock,
    CausalSTAttentionBlock,
    CausalSTConvBlock,
    CausalSTGatedDeltaNetBlock,
    CausalSTHyena2D1DBlock,
    SpatialPatchMerging3D,
    build_joint_3d_hyena_block,
)


def _pad_to_multiple(x: torch.Tensor, mult: int) -> torch.Tensor:
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x


def _stage_hw(h: int, w: int, stage_idx: int) -> Tuple[int, int]:
    """Compute exact (H_s, W_s) for stage_idx in {0 (/4), 1 (/8), 2 (/16), 3 (/32)}."""
    sh, sw = math.ceil(h / 4), math.ceil(w / 4)
    for _ in range(stage_idx):
        sh, sw = math.ceil(sh / 2), math.ceil(sw / 2)
    return max(sh, 1), max(sw, 1)


@dataclass
class PyramidBackboneState:
    """Nested causal streaming state for VideoHybridPyramidBackbone (4 stages x per-block state)."""

    stage_states: List[List[Any]]


@dataclass
class IsotropicBackboneState:
    """Causal streaming state for VideoViT5IsotropicBackbone (per-block state)."""

    block_states: List[Any]


@dataclass
class ConvStemBackboneState:
    """Causal streaming state for VideoViT5ConvStemBackbone (early 1/4+1/8 stages + 1/16 isotropic blocks)."""

    stage_states: List[List[Any]]
    block_states: List[Any]


class VideoHybridPyramidBackbone(nn.Module):
    """4-stage Video-Native Hybrid HyenaND + Full Attention Pyramid Backbone.

    Inputs:
      - Clip mode:      `[B, T, 3, H, W]` -> list of 4 tensors `[B, T, C_s, H_s, W_s]`
      - Streaming mode: `[B, 3, H, W]` + `PyramidBackboneState` -> (list of 4 `[B, C_s, H_s, W_s]`, next_state)
    """

    def __init__(
        self,
        dims: Sequence[int],
        num_heads: Sequence[int],
        stage_patterns: Sequence[Sequence[str]],
        window_t: int = 8,
        fft_backend: str = "subq_ops_auto",
        use_chunked_3d_fft: bool = True,
        drop_path_rate: float = 0.15,
        grad_checkpointing: bool = False,
        ref_hw: Tuple[int, int] = (384, 640),
        ref_t: int = 8,
        mlp_ratio: float = 4.0,
        use_swiglu: bool = False,
        use_hyena_qk_norm: bool = False,
        rope_orthogonal: bool = False,
    ) -> None:
        super().__init__()
        if len(dims) != 4 or len(num_heads) != 4 or len(stage_patterns) != 4:
            raise ValueError("VideoHybridPyramidBackbone requires exactly 4 stages")

        self.dims = tuple(int(d) for d in dims)
        self.out_channels = self.dims
        self.num_heads = tuple(int(h) for h in num_heads)
        self.stage_patterns = tuple(tuple(p) for p in stage_patterns)
        self.window_t = int(window_t)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.rope_orthogonal = bool(rope_orthogonal)
        self.is_causal = all(tok != "H_3d" for pat in self.stage_patterns for tok in pat)

        # 4x4 spatial stem (per-frame Conv2d + RMSNorm(use_quack=False))
        self.stem_conv = nn.Conv2d(3, self.dims[0], kernel_size=4, stride=4)
        self.stem_norm = RMSNorm(dim=self.dims[0], eps=1e-6, use_quack=False)

        total_blocks = sum(len(pat) for pat in self.stage_patterns)
        dpr = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.stage_norms = nn.ModuleList()

        block_idx = 0
        rh0, rw0 = ref_hw
        for s_idx in range(4):
            dim = self.dims[s_idx]
            nh = self.num_heads[s_idx]
            sh, sw = _stage_hw(rh0, rw0, s_idx)
            omega_hw = max(float(max(sh, sw)) / 2.0, 4.0)
            omega_3d = max(float(max(ref_t, sh, sw)) / 2.0, 4.0)
            # Use 2x spatial KV pooling ONLY on high-res Stage 2 (1/8) global attention
            kv_stride = 2 if s_idx == 1 else 1

            blocks: List[nn.Module] = []
            for tok in self.stage_patterns[s_idx]:
                dp = dpr[block_idx]
                block_idx += 1
                if tok == "H_st":
                    blocks.append(
                        CausalSTHyena2D1DBlock(
                            dim=dim,
                            l_cache_hw=(sh, sw),
                            omega_hw=omega_hw,
                            window_t=self.window_t,
                            omega_t=4.0,
                            mlp_ratio=mlp_ratio,
                            fft_backend=fft_backend,
                            drop_path=dp,
                            allow_fused_small=True,
                            use_qk_norm=use_hyena_qk_norm,
                            use_swiglu=use_swiglu,
                        )
                    )
                elif tok == "G_st":
                    blocks.append(
                        CausalSTGatedDeltaNetBlock(
                            dim=dim,
                            num_heads=nh,
                            ref_hw=(sh, sw),
                            gate_rank=8,
                            mlp_ratio=mlp_ratio,
                            drop_path=dp,
                            use_swiglu=use_swiglu,
                            rope_orthogonal=self.rope_orthogonal,
                        )
                    )
                elif tok == "A_st":
                    blocks.append(
                        CausalSTAttentionBlock(
                            dim=dim,
                            num_heads=nh,
                            ref_thw=(ref_t, sh, sw),
                            window_t=self.window_t,
                            kv_stride=kv_stride,
                            num_registers=0,
                            mlp_ratio=mlp_ratio,
                            drop_path=dp,
                            use_swiglu=use_swiglu,
                            rope_orthogonal=self.rope_orthogonal,
                        )
                    )
                elif tok == "H_3d":
                    blocks.append(
                        build_joint_3d_hyena_block(
                            hidden_dim=dim,
                            l_cache_thw=(ref_t, sh, sw),
                            omega_0=omega_3d,
                            use_chunked_fftconv=use_chunked_3d_fft,
                            drop_path=dp,
                        )
                    )
                else:
                    raise ValueError(f"Unknown block token {tok!r} in stage {s_idx}")

            self.stages.append(nn.ModuleList(blocks))
            self.stage_norms.append(RMSNorm(dim=dim, eps=1e-6, use_quack=False))
            if s_idx < 3:
                self.downsamples.append(SpatialPatchMerging3D(dim, self.dims[s_idx + 1]))

    def _run_block_clip(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(blk, (CausalSTHyena2D1DBlock, CausalSTAttentionBlock, CausalSTGatedDeltaNetBlock)):
            out, _ = blk.forward_clip(x, regs=None)
            return out
        return blk(x)

    def forward_clip(self, frames: torch.Tensor) -> List[torch.Tensor]:
        """Encode `[B, T, 3, H, W]` -> `[f4, f8, f16, f32]` each `[B, T, C_s, H_s, W_s]`."""
        b, t, c, h, w = frames.shape
        x_bt = _pad_to_multiple(frames.reshape(b * t, c, h, w), 4)
        x_bt = self.stem_conv(x_bt).permute(0, 2, 3, 1).contiguous()  # [BT, H4, W4, C0]
        x_bt = self.stem_norm(x_bt)
        x = x_bt.reshape(b, t, x_bt.shape[1], x_bt.shape[2], x_bt.shape[3])

        outs: List[torch.Tensor] = []
        for s_idx, blocks in enumerate(self.stages):
            for blk in blocks:
                if self.grad_checkpointing and self.training:
                    x = checkpoint(self._run_block_clip, blk, x, use_reentrant=False)
                else:
                    x = self._run_block_clip(blk, x)
            feat = self.stage_norms[s_idx](x)  # [B, T, Hs, Ws, Cs]
            outs.append(feat.permute(0, 1, 4, 2, 3).contiguous())
            if s_idx < 3:
                x = self.downsamples[s_idx](x)
        return outs

    def init_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PyramidBackboneState:
        if not self.is_causal:
            raise NotImplementedError("Non-causal 3D Hyena backbone does not support T=1 streaming state")
        stage_states: List[List[Any]] = []
        for s_idx, blocks in enumerate(self.stages):
            sh, sw = _stage_hw(height, width, s_idx)
            s_list: List[Any] = []
            for blk in blocks:
                if isinstance(blk, CausalSTHyena2D1DBlock):
                    s_list.append(blk.init_state(batch_size, sh, sw, device, dtype, num_registers=0))
                elif isinstance(blk, (CausalSTAttentionBlock, CausalSTGatedDeltaNetBlock)):
                    s_list.append(blk.init_state(batch_size, sh, sw, device, dtype))
                else:
                    raise RuntimeError(f"Unexpected block type in causal backbone: {type(blk)}")
            stage_states.append(s_list)
        return PyramidBackboneState(stage_states=stage_states)

    def forward_step(
        self,
        frame: torch.Tensor,
        state: PyramidBackboneState,
    ) -> Tuple[List[torch.Tensor], PyramidBackboneState]:
        """Causal single-frame step `[B, 3, H, W]` -> (`[f4, f8, f16, f32]` each `[B, Cs, Hs, Ws]`, next_state)."""
        x = _pad_to_multiple(frame, 4)
        x = self.stem_norm(self.stem_conv(x).permute(0, 2, 3, 1).contiguous())  # [B, H4, W4, C0]

        outs: List[torch.Tensor] = []
        next_stage_states: List[List[Any]] = []
        for s_idx, blocks in enumerate(self.stages):
            next_blk_states: List[Any] = []
            for b_idx, blk in enumerate(blocks):
                blk_st = state.stage_states[s_idx][b_idx]
                x, _, next_st = blk.forward_step(x, blk_st, regs_frame=None)
                next_blk_states.append(next_st)
            next_stage_states.append(next_blk_states)
            feat = self.stage_norms[s_idx](x)  # [B, Hs, Ws, Cs]
            outs.append(feat.permute(0, 3, 1, 2).contiguous())
            if s_idx < 3:
                x = self.downsamples[s_idx](x)
        return outs, PyramidBackboneState(stage_states=next_stage_states)


class VideoViT5IsotropicBackbone(nn.Module):
    """Single-scale `p_t=1, p_h=16, p_w=16` Isotropic Video ViT-5 `(H_st, A_st) x N` Backbone.

    Features:
      - Exact alternating `[H_st, A_st]` spatio-temporal hybrid blocks at isotropic `1/16` scale.
      - Perfect-square `num_registers=4` (`2x2`) register tokens with dual-base 3D RoPE
        (`rope_base=10000`, `reg_rope_base=100`).
      - Register summary context gated back into spatial tokens via zero-init linear projection
        so all register computations receive clean gradients with zero unused DDP parameters.
      - 100% strictly causal streaming with exact `< 5e-4` FP32 clip parity!
    """

    is_causal: bool = True

    def __init__(
        self,
        dim: int = 768,
        depth: int = 14,
        num_heads: int = 12,
        num_registers: int = 4,
        window_t: int = 8,
        fft_backend: str = "subq_ops_auto",
        drop_path_rate: float = 0.15,
        grad_checkpointing: bool = False,
        ref_hw: Tuple[int, int] = (384, 640),
        ref_t: int = 8,
        block_pattern: Sequence[str] = ("H_st", "A_st"),
        mlp_ratio: float = 4.0,
        tap_indices: Optional[Sequence[int]] = None,
        rope_orthogonal: bool = False,
    ) -> None:
        super().__init__()
        pattern = tuple(str(tok) for tok in block_pattern)
        if not pattern or (depth % len(pattern) != 0):
            raise ValueError(
                f"Isotropic backbone depth={depth} must be a positive multiple of pattern length {len(pattern)} ({pattern})"
            )
        reg_side = int(round(num_registers**0.5))
        if num_registers > 0 and reg_side * reg_side != num_registers:
            raise ValueError(f"num_registers must be a perfect square (e.g. 4), got {num_registers}")

        self.dim = int(dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.num_registers = int(num_registers)
        self.window_t = int(window_t)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.block_pattern = pattern
        self.mlp_ratio = float(mlp_ratio)
        self.rope_orthogonal = bool(rope_orthogonal)

        if tap_indices is not None:
            taps = tuple(int(idx) for idx in tap_indices)
            if not taps:
                raise ValueError("tap_indices must be non-empty when provided")
            if any(idx < 0 or idx >= self.depth for idx in taps):
                raise ValueError(f"tap_indices={taps} out of valid block range [0, {self.depth - 1}]")
            if any(taps[i] >= taps[i + 1] for i in range(len(taps) - 1)):
                raise ValueError(f"tap_indices={taps} must be strictly increasing")
            if taps[-1] != self.depth - 1:
                raise ValueError(f"Final tap index must equal depth - 1 ({self.depth - 1}), got {taps}")
            self.tap_indices: Optional[Tuple[int, ...]] = taps
            self._intermediate_tap_map: Dict[int, int] = {
                blk_idx: pos for pos, blk_idx in enumerate(taps[:-1])
            }
            self.tap_norms: Optional[nn.ModuleList] = nn.ModuleList(
                [RMSNorm(dim=self.dim, eps=1e-6, use_quack=False) for _ in taps[:-1]]
            )
        else:
            self.tap_indices = None
            self._intermediate_tap_map = {}
            self.tap_norms = None

        # Single-scale 16x16 patchify stem
        self.stem_conv = nn.Conv2d(3, self.dim, kernel_size=16, stride=16)
        self.stem_norm = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        self.reg_tokens = nn.Parameter(torch.randn(1, 1, self.num_registers, self.dim) * 0.02)

        h16 = max(math.ceil(ref_hw[0] / 16), 1)
        w16 = max(math.ceil(ref_hw[1] / 16), 1)
        omega_hw = max(float(max(h16, w16)) / 2.0, 4.0)
        dpr = [drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]

        blocks: List[nn.Module] = []
        for i in range(depth):
            tok = pattern[i % len(pattern)]
            if tok == "H_st":
                blocks.append(
                    CausalSTHyena2D1DBlock(
                        dim=self.dim,
                        l_cache_hw=(h16, w16),
                        omega_hw=omega_hw,
                        window_t=self.window_t,
                        omega_t=4.0,
                        mlp_ratio=self.mlp_ratio,
                        fft_backend=fft_backend,
                        drop_path=dpr[i],
                        allow_fused_small=True,
                    )
                )
            elif tok == "A_st":
                blocks.append(
                    CausalSTAttentionBlock(
                        dim=self.dim,
                        num_heads=self.num_heads,
                        ref_thw=(ref_t, h16, w16),
                        window_t=self.window_t,
                        kv_stride=1,
                        num_registers=self.num_registers,
                        mlp_ratio=self.mlp_ratio,
                        drop_path=dpr[i],
                        rope_orthogonal=self.rope_orthogonal,
                    )
                )
            else:
                raise ValueError(f"Unsupported block token {tok!r} in VideoViT5IsotropicBackbone")
        self.blocks = nn.ModuleList(blocks)
        self.reg_to_patch = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.reg_to_patch.weight)
        self.final_norm = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)

    @staticmethod
    def _run_block_clip(blk: nn.Module, x: torch.Tensor, regs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out_x, out_r = blk.forward_clip(x, regs=regs)
        assert out_r is not None
        return out_x, out_r

    def forward_clip(self, frames: torch.Tensor) -> Any:
        """Encode `[B, T, 3, H, W]` -> `[B, T, D, H16, W16]` (or list of multi-tap tensors if `tap_indices` is set)."""
        b, t, c, h, w = frames.shape
        x_bt = _pad_to_multiple(frames.reshape(b * t, c, h, w), 16)
        x_bt = self.stem_norm(self.stem_conv(x_bt).permute(0, 2, 3, 1).contiguous())  # [BT, H16, W16, D]
        x = x_bt.reshape(b, t, x_bt.shape[1], x_bt.shape[2], self.dim)
        regs = self.reg_tokens.to(dtype=x.dtype).expand(b, t, -1, -1).contiguous()

        taps: Optional[List[torch.Tensor]] = [] if self.tap_indices is not None else None
        for idx, blk in enumerate(self.blocks):
            if self.grad_checkpointing and self.training:
                x, regs = checkpoint(self._run_block_clip, blk, x, regs, use_reentrant=False)
            else:
                x, regs = self._run_block_clip(blk, x, regs)
            if taps is not None and idx in self._intermediate_tap_map:
                assert self.tap_norms is not None
                tap_feat = self.tap_norms[self._intermediate_tap_map[idx]](x)
                taps.append(tap_feat.permute(0, 1, 4, 2, 3).contiguous())

        # Fuse per-frame register summary back into spatial tokens (strictly per-frame -> 100% causal!)
        reg_ctx = self.reg_to_patch(regs.mean(dim=2))[:, :, None, None, :]  # [B, T, 1, 1, D]
        x = self.final_norm(x + reg_ctx)
        final_feat = x.permute(0, 1, 4, 2, 3).contiguous()
        if taps is not None:
            taps.append(final_feat)
            return taps
        return final_feat

    def init_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> IsotropicBackboneState:
        h16 = max(math.ceil(height / 16), 1)
        w16 = max(math.ceil(width / 16), 1)
        block_states: List[Any] = []
        for blk in self.blocks:
            if isinstance(blk, CausalSTHyena2D1DBlock):
                block_states.append(
                    blk.init_state(batch_size, h16, w16, device, dtype, num_registers=self.num_registers)
                )
            elif isinstance(blk, CausalSTGatedDeltaNetBlock):
                block_states.append(blk.init_state(batch_size, h16, w16, device, dtype))
            elif isinstance(blk, CausalSTAttentionBlock):
                block_states.append(blk.init_state(batch_size, h16, w16, device, dtype))
            else:
                raise RuntimeError(f"Unexpected block type: {type(blk)}")
        return IsotropicBackboneState(block_states=block_states)

    def forward_step(
        self,
        frame: torch.Tensor,
        state: IsotropicBackboneState,
    ) -> Tuple[Any, IsotropicBackboneState]:
        """Causal single-frame step `[B, 3, H, W]` -> (`[B, D, H16, W16]` or list of taps, next_state)."""
        b = frame.shape[0]
        x = _pad_to_multiple(frame, 16)
        x = self.stem_norm(self.stem_conv(x).permute(0, 2, 3, 1).contiguous())  # [B, H16, W16, D]
        regs = self.reg_tokens[0].to(dtype=x.dtype).expand(b, -1, -1).contiguous()  # [B, R, D]

        taps: Optional[List[torch.Tensor]] = [] if self.tap_indices is not None else None
        next_states: List[Any] = []
        for idx, blk in enumerate(self.blocks):
            x, regs, next_st = blk.forward_step(x, state.block_states[idx], regs_frame=regs)
            assert regs is not None
            next_states.append(next_st)
            if taps is not None and idx in self._intermediate_tap_map:
                assert self.tap_norms is not None
                tap_feat = self.tap_norms[self._intermediate_tap_map[idx]](x)
                taps.append(tap_feat.permute(0, 3, 1, 2).contiguous())

        reg_ctx = self.reg_to_patch(regs.mean(dim=1))[:, None, None, :]  # [B, 1, 1, D]
        x = self.final_norm(x + reg_ctx)
        final_feat = x.permute(0, 3, 1, 2).contiguous()
        next_state = IsotropicBackboneState(block_states=next_states)
        if taps is not None:
            taps.append(final_feat)
            return taps, next_state
        return final_feat, next_state


class VideoViT5ConvStemBackbone(nn.Module):
    """Multi-Scale Early Conv/Hyena Stem (1/4 + 1/8) + Isotropic Video ViT-5 (HHHA) 1/16 Trunk.

    Eliminates `SimpleFPN`'s p=16 boundary detail deficit on DAVIS/MOSE by producing crisp
    causally-mixed `1/4` (`CausalSTConvBlock`) and `1/8` (`CausalSTHyena2D1DBlock`) high-res
    skip features directly for `HybridStemFPNNeck`, while keeping the bulk of compute inside
    a fast, low-VRAM `1/16` isotropic `ViT-5 (HHHA)` trunk (with 4 perfect-square registers).

    Optionally enables:
      - `use_resformer=True`: Value-Residual (`ResFormer`) across all `1/16` `A_st` blocks
        (0 extra streaming state, bit-exact clip == streaming parity!)
      - `film_pattern_indices`: Per-frame input-dependent FiLM SIREN filter modulation
        (`arXiv:2607.19378v3` Table 2) on selected `H_st` positions inside each pattern repeat
      - `use_hyena_qk_norm=True`: Per-channel `RMSNorm(use_quack=False)` Q-norm inside 2D Hyena

    Outputs `[f4, f8, f16_iso]` matching `_VideoFeatureEncoder(is_isotropic=False)` directly!
    """

    is_causal: bool = True

    def __init__(
        self,
        stem_dims: Tuple[int, int] = (96, 192),
        dim: int = 768,
        depth: int = 16,
        num_heads: int = 12,
        num_registers: int = 4,
        block_pattern: Sequence[str] = ("H_st", "H_st", "H_st", "A_st"),
        mlp_ratio: float = 3.1667,
        stem_mlp_ratio: float = 3.0,
        window_t: int = 8,
        fft_backend: str = "subq_ops_auto",
        drop_path_rate: float = 0.15,
        grad_checkpointing: bool = False,
        ref_hw: Tuple[int, int] = (384, 640),
        ref_t: int = 8,
        use_resformer: bool = False,
        film_pattern_indices: Sequence[int] = (),
        film_hidden_dim: int = 64,
        use_hyena_qk_norm: bool = False,
        stem_type: str = "conv",
        stage_depths: Tuple[int, int] = (1, 1),
        use_swiglu: bool = False,
        gdn_gate_rank: int = 8,
        asym_kv_stride: int = 2,
        stage8_pattern: Optional[Sequence[str]] = None,
        stage8_num_heads: Optional[int] = None,
        rope_orthogonal: bool = False,
        asym_kv_pinned_slots: int = 0,
        asym_kv_pin_min_gap: int = 4,
    ) -> None:
        super().__init__()
        pattern = tuple(str(tok) for tok in block_pattern)
        if not pattern or (depth % len(pattern) != 0):
            raise ValueError(
                f"ConvStem isotropic trunk depth={depth} must be a multiple of pattern len {len(pattern)}"
            )
        reg_side = int(round(num_registers**0.5))
        if num_registers > 0 and reg_side * reg_side != num_registers:
            raise ValueError(f"num_registers must be a perfect square (e.g. 4), got {num_registers}")
        if stem_type not in ("conv", "hyena"):
            raise ValueError(f"Unsupported stem_type={stem_type!r}; expected 'conv' or 'hyena'")
        d4, d8 = int(stage_depths[0]), int(stage_depths[1])
        s8_pat = tuple(str(tok) for tok in stage8_pattern) if stage8_pattern is not None else ("H_st",) * d8
        d8 = len(s8_pat)
        if d4 < 1 or d8 < 1:
            raise ValueError(f"stage_depths must be >= 1, got {(d4, d8)}")

        c4, c8 = int(stem_dims[0]), int(stem_dims[1])
        s8_heads = int(stage8_num_heads) if stage8_num_heads is not None else max(c8 // 64, 1)
        self.stem_dims = (c4, c8)
        self.stem_type = stem_type
        self.stage_depths = (d4, d8)
        self.stage8_pattern = s8_pat
        self.stage8_num_heads = s8_heads
        self.dim = int(dim)
        self.out_channels = (c4, c8, self.dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.num_registers = int(num_registers)
        self.window_t = int(window_t)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.use_resformer = bool(use_resformer)
        self.film_pattern_indices = tuple(int(i) for i in film_pattern_indices)
        self.rope_orthogonal = bool(rope_orthogonal)
        self.asym_kv_pinned_slots = int(asym_kv_pinned_slots)
        self.asym_kv_pin_min_gap = int(asym_kv_pin_min_gap)

        if stem_type == "hyena":
            # Clean 4x4 spatial patchify stem feeding native s4/s8 spatio-temporal HyenaND stages
            self.stem_conv: nn.Module = nn.Conv2d(3, c4, kernel_size=4, stride=4)
        else:
            # Overlapping 3x3 s=2 -> 3x3 s=2 fine-edge ConvStem (1 -> 1/2 -> 1/4)
            c2 = max(c4 // 2, 32)
            self.stem_conv = nn.Sequential(
                nn.Conv2d(3, c2, kernel_size=3, stride=2, padding=1, bias=False),
                LayerNorm2d(c2),
                nn.GELU(),
                nn.Conv2d(c2, c4, kernel_size=3, stride=2, padding=1, bias=False),
            )
        self.stem_norm = RMSNorm(dim=c4, eps=1e-6, use_quack=False)

        total_blocks = d4 + d8 + self.depth
        dpr = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        rh0, rw0 = ref_hw
        h4, w4 = _stage_hw(rh0, rw0, 0)
        h8, w8 = _stage_hw(rh0, rw0, 1)
        h16, w16 = _stage_hw(rh0, rw0, 2)
        omega_4 = max(float(max(h4, w4)) / 2.0, 4.0)
        omega_8 = max(float(max(h8, w8)) / 2.0, 4.0)
        omega_16 = max(float(max(h16, w16)) / 2.0, 4.0)

        # Early multi-scale spatio-temporal stages (`self.stages` + `self.downsamples` auto-compiled regionally!)
        stage4_list: List[nn.Module] = []
        for idx4 in range(d4):
            if stem_type == "hyena":
                stage4_list.append(
                    CausalSTHyena2D1DBlock(
                        dim=c4,
                        l_cache_hw=(h4, w4),
                        omega_hw=omega_4,
                        window_t=self.window_t,
                        omega_t=4.0,
                        mlp_ratio=stem_mlp_ratio,
                        fft_backend=fft_backend,
                        drop_path=dpr[idx4],
                        allow_fused_small=True,
                        use_qk_norm=use_hyena_qk_norm,
                        use_swiglu=use_swiglu,
                    )
                )
            else:
                stage4_list.append(
                    CausalSTConvBlock(
                        dim=c4,
                        spatial_kernel_size=7,
                        temporal_kernel_size=3,
                        mlp_ratio=stem_mlp_ratio,
                        drop_path=dpr[idx4],
                    )
                )
        stage8_list: List[nn.Module] = []
        for idx8, s8_tok in enumerate(s8_pat):
            if s8_tok == "H_st":
                stage8_list.append(
                    CausalSTHyena2D1DBlock(
                        dim=c8,
                        l_cache_hw=(h8, w8),
                        omega_hw=omega_8,
                        window_t=self.window_t,
                        omega_t=4.0,
                        mlp_ratio=stem_mlp_ratio,
                        fft_backend=fft_backend,
                        drop_path=dpr[d4 + idx8],
                        allow_fused_small=True,
                        use_qk_norm=use_hyena_qk_norm,
                        use_swiglu=use_swiglu,
                    )
                )
            elif s8_tok == "G_st":
                stage8_list.append(
                    CausalSTGatedDeltaNetBlock(
                        dim=c8,
                        num_heads=s8_heads,
                        ref_hw=(h8, w8),
                        gate_rank=int(gdn_gate_rank),
                        mlp_ratio=stem_mlp_ratio,
                        drop_path=dpr[d4 + idx8],
                        use_swiglu=use_swiglu,
                        rope_orthogonal=self.rope_orthogonal,
                    )
                )
            else:
                raise ValueError(f"Unsupported stage8 block token {s8_tok!r} in VideoViT5ConvStemBackbone")
        stage4_blocks = nn.ModuleList(stage4_list)
        stage8_blocks = nn.ModuleList(stage8_list)
        self.stages = nn.ModuleList([stage4_blocks, stage8_blocks])
        self.stage_norms = nn.ModuleList(
            [
                RMSNorm(dim=c4, eps=1e-6, use_quack=False),
                RMSNorm(dim=c8, eps=1e-6, use_quack=False),
            ]
        )
        self.downsamples = nn.ModuleList(
            [
                SpatialPatchMerging3D(c4, c8),
                SpatialPatchMerging3D(c8, self.dim),
            ]
        )

        # Isotropic 1/16 Video ViT-5 (HHHA) Trunk (`self.blocks` auto-compiled regionally!)
        self.reg_tokens = nn.Parameter(torch.randn(1, 1, self.num_registers, self.dim) * 0.02)
        blocks: List[nn.Module] = []
        self._first_attn_idx: int = -1
        for i in range(self.depth):
            pat_pos = i % len(pattern)
            tok = pattern[pat_pos]
            dp = dpr[d4 + d8 + i]
            if tok == "H_st":
                use_film_blk = pat_pos in self.film_pattern_indices
                blocks.append(
                    CausalSTHyena2D1DBlock(
                        dim=self.dim,
                        l_cache_hw=(h16, w16),
                        omega_hw=omega_16,
                        window_t=self.window_t,
                        omega_t=4.0,
                        mlp_ratio=mlp_ratio,
                        fft_backend=fft_backend,
                        drop_path=dp,
                        allow_fused_small=not use_film_blk,
                        use_film=use_film_blk,
                        film_hidden_dim=film_hidden_dim,
                        use_qk_norm=use_hyena_qk_norm,
                        num_registers_for_film=self.num_registers if use_film_blk else 0,
                        use_swiglu=use_swiglu,
                    )
                )
            elif tok == "G_st":
                blocks.append(
                    CausalSTGatedDeltaNetBlock(
                        dim=self.dim,
                        num_heads=self.num_heads,
                        ref_hw=(h16, w16),
                        gate_rank=int(gdn_gate_rank),
                        mlp_ratio=mlp_ratio,
                        drop_path=dp,
                        use_swiglu=use_swiglu,
                        rope_orthogonal=self.rope_orthogonal,
                    )
                )
            elif tok == "A_asym":
                blocks.append(
                    CausalSTAsymKVAttentionBlock(
                        dim=self.dim,
                        num_heads=self.num_heads,
                        ref_thw=(ref_t, h16, w16),
                        window_t=self.window_t,
                        kv_stride=int(asym_kv_stride),
                        num_registers=self.num_registers,
                        mlp_ratio=mlp_ratio,
                        drop_path=dp,
                        use_swiglu=use_swiglu,
                        rope_orthogonal=self.rope_orthogonal,
                        asym_kv_pinned_slots=self.asym_kv_pinned_slots,
                        asym_kv_pin_min_gap=self.asym_kv_pin_min_gap,
                    )
                )
            elif tok == "A_st":
                if self._first_attn_idx < 0:
                    self._first_attn_idx = i
                use_vres_blk = self.use_resformer and (i > self._first_attn_idx)
                blocks.append(
                    CausalSTAttentionBlock(
                        dim=self.dim,
                        num_heads=self.num_heads,
                        ref_thw=(ref_t, h16, w16),
                        window_t=self.window_t,
                        kv_stride=1,
                        num_registers=self.num_registers,
                        mlp_ratio=mlp_ratio,
                        drop_path=dp,
                        use_value_residual=use_vres_blk,
                        use_swiglu=use_swiglu,
                        rope_orthogonal=self.rope_orthogonal,
                    )
                )
            else:
                raise ValueError(f"Unsupported block token {tok!r} in VideoViT5ConvStemBackbone")

        self.blocks = nn.ModuleList(blocks)
        self.reg_to_patch = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.reg_to_patch.weight)
        self.final_norm = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)

    @staticmethod
    def _run_stage_blk_clip(blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out, _ = blk.forward_clip(x, regs=None)
        return out

    @staticmethod
    def _run_iso_blk_clip(blk: nn.Module, x: torch.Tensor, regs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out_x, out_r = blk.forward_clip(x, regs=regs)
        assert out_r is not None
        return out_x, out_r

    @staticmethod
    def _run_iso_blk_clip_v0(
        blk: nn.Module, x: torch.Tensor, regs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_x, out_r, v0 = blk.forward_clip(x, regs=regs, return_v=True)
        assert out_r is not None
        return out_x, out_r, v0

    @staticmethod
    def _run_iso_blk_clip_vres(
        blk: nn.Module, x: torch.Tensor, regs: torch.Tensor, v_res: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_x, out_r = blk.forward_clip(x, regs=regs, v_res=v_res)
        assert out_r is not None
        return out_x, out_r

    def forward_clip(self, frames: torch.Tensor) -> List[torch.Tensor]:
        """Encode `[B, T, 3, H, W]` -> `[f4, f8, f16_iso]` each `[B, T, C_s, H_s, W_s]`."""
        b, t, c, h, w = frames.shape
        x_bt = _pad_to_multiple(frames.reshape(b * t, c, h, w), 4)
        x_bt = self.stem_norm(self.stem_conv(x_bt).permute(0, 2, 3, 1).contiguous())  # [BT, H4, W4, C4]
        x = x_bt.reshape(b, t, x_bt.shape[1], x_bt.shape[2], self.stem_dims[0])

        outs: List[torch.Tensor] = []
        for s_idx, stage_blocks in enumerate(self.stages):
            for blk in stage_blocks:
                if self.grad_checkpointing and self.training:
                    x = checkpoint(self._run_stage_blk_clip, blk, x, use_reentrant=False)
                else:
                    x = self._run_stage_blk_clip(blk, x)
            feat = self.stage_norms[s_idx](x)
            outs.append(feat.permute(0, 1, 4, 2, 3).contiguous())
            x = self.downsamples[s_idx](x)

        regs = self.reg_tokens.to(dtype=x.dtype).expand(b, t, -1, -1).contiguous()
        v0: Optional[torch.Tensor] = None
        for idx, blk in enumerate(self.blocks):
            if self.use_resformer and idx == self._first_attn_idx:
                if self.grad_checkpointing and self.training:
                    x, regs, v0 = checkpoint(self._run_iso_blk_clip_v0, blk, x, regs, use_reentrant=False)
                else:
                    x, regs, v0 = self._run_iso_blk_clip_v0(blk, x, regs)
            elif self.use_resformer and isinstance(blk, CausalSTAttentionBlock) and idx > self._first_attn_idx:
                assert v0 is not None
                if self.grad_checkpointing and self.training:
                    x, regs = checkpoint(self._run_iso_blk_clip_vres, blk, x, regs, v0, use_reentrant=False)
                else:
                    x, regs = self._run_iso_blk_clip_vres(blk, x, regs, v0)
            else:
                if self.grad_checkpointing and self.training:
                    x, regs = checkpoint(self._run_iso_blk_clip, blk, x, regs, use_reentrant=False)
                else:
                    x, regs = self._run_iso_blk_clip(blk, x, regs)

        reg_ctx = self.reg_to_patch(regs.mean(dim=2))[:, :, None, None, :]
        x = self.final_norm(x + reg_ctx)
        outs.append(x.permute(0, 1, 4, 2, 3).contiguous())
        return outs

    def init_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ConvStemBackboneState:
        stage_states: List[List[Any]] = []
        for s_idx, stage_blocks in enumerate(self.stages):
            sh, sw = _stage_hw(height, width, s_idx)
            s_list: List[Any] = []
            for blk in stage_blocks:
                if isinstance(blk, CausalSTConvBlock):
                    s_list.append(blk.init_state(batch_size, sh, sw, device, dtype))
                elif isinstance(blk, CausalSTHyena2D1DBlock):
                    s_list.append(blk.init_state(batch_size, sh, sw, device, dtype, num_registers=0))
                elif isinstance(blk, CausalSTGatedDeltaNetBlock):
                    s_list.append(blk.init_state(batch_size, sh, sw, device, dtype))
                else:
                    raise RuntimeError(f"Unexpected stem block type: {type(blk)}")
            stage_states.append(s_list)

        h16, w16 = _stage_hw(height, width, 2)
        block_states: List[Any] = []
        for blk in self.blocks:
            if isinstance(blk, CausalSTHyena2D1DBlock):
                block_states.append(
                    blk.init_state(batch_size, h16, w16, device, dtype, num_registers=self.num_registers)
                )
            elif isinstance(blk, CausalSTGatedDeltaNetBlock):
                block_states.append(blk.init_state(batch_size, h16, w16, device, dtype))
            elif isinstance(blk, CausalSTAsymKVAttentionBlock):
                block_states.append(blk.init_state(batch_size, h16, w16, device, dtype))
            elif isinstance(blk, CausalSTAttentionBlock):
                block_states.append(blk.init_state(batch_size, h16, w16, device, dtype))
            else:
                raise RuntimeError(f"Unexpected isotropic block type: {type(blk)}")
        return ConvStemBackboneState(stage_states=stage_states, block_states=block_states)

    def forward_step(
        self,
        frame: torch.Tensor,
        state: ConvStemBackboneState,
    ) -> Tuple[List[torch.Tensor], ConvStemBackboneState]:
        """Causal single-frame step `[B, 3, H, W]` -> (`[f4, f8, f16_iso]`, next_state)."""
        b = frame.shape[0]
        x = _pad_to_multiple(frame, 4)
        x = self.stem_norm(self.stem_conv(x).permute(0, 2, 3, 1).contiguous())  # [B, H4, W4, C4]

        outs: List[torch.Tensor] = []
        next_stage_states: List[List[Any]] = []
        for s_idx, stage_blocks in enumerate(self.stages):
            next_s: List[Any] = []
            for b_idx, blk in enumerate(stage_blocks):
                x, _, next_st = blk.forward_step(x, state.stage_states[s_idx][b_idx], regs_frame=None)
                next_s.append(next_st)
            next_stage_states.append(next_s)
            feat = self.stage_norms[s_idx](x)
            outs.append(feat.permute(0, 3, 1, 2).contiguous())
            x = self.downsamples[s_idx](x)

        regs = self.reg_tokens[0].to(dtype=x.dtype).expand(b, -1, -1).contiguous()
        next_block_states: List[Any] = []
        v0_frame: Optional[torch.Tensor] = None
        for idx, blk in enumerate(self.blocks):
            if self.use_resformer and idx == self._first_attn_idx:
                x, regs, next_st, v0_frame = blk.forward_step(
                    x, state.block_states[idx], regs_frame=regs, return_v=True
                )
            elif self.use_resformer and isinstance(blk, CausalSTAttentionBlock) and idx > self._first_attn_idx:
                assert v0_frame is not None
                x, regs, next_st = blk.forward_step(
                    x, state.block_states[idx], regs_frame=regs, v_res=v0_frame
                )
            else:
                x, regs, next_st = blk.forward_step(x, state.block_states[idx], regs_frame=regs)
            assert regs is not None
            next_block_states.append(next_st)

        reg_ctx = self.reg_to_patch(regs.mean(dim=1))[:, None, None, :]
        x = self.final_norm(x + reg_ctx)
        outs.append(x.permute(0, 3, 1, 2).contiguous())
        return outs, ConvStemBackboneState(stage_states=next_stage_states, block_states=next_block_states)
