"""All 6 Parameter-Matched (~128M ± 2%) Video-Native HyenaND + Full Attention VOS Models.

Every model mixes across BOTH time `T` and space `(H, W)` directly inside the video backbone:
  1. `vid_hhaa_2d1d_pyr_128m`    : 4-stage video pyramid — S1-S2 2D+1D-T causal HyenaND, S3-S4 Causal 3D-RoPE Full Attn
  2. `vid_ha_interleaved_st_128m`: 1:1 (H_st, A_st) interleaved spatio-temporal pyramid across S2-S4
  3. `vid_hhha_st_heavy_128m`    : 3:1 (H_st, H_st, H_st, A_st) subquadratic-heavy spatio-temporal pyramid
  4. `vid_hhaa_3d_native_128m`   : Native Joint 3D HyenaND (CKConvND data_dim=3) S1-S2 + Causal ST Full Attn S3-S4
  5. `vid_hhaa_wide_shallow_128m`: Wide-shallow shape variant (wider channels, shallower depth) of HHAA video pyramid
  6. `vid_vit5_ha_3d_iso_128m`   : Isotropic Video ViT-5 (HA) p=16 (3D RoPE + 4 registers) + SimpleFPN

All 6 models share:
  - Identical multi-scale KD feature widths `(C4, C8, C16) = (128, 256, 256)`
  - Identical `SharedMaskValueEncoder`, `SharedHighResMaskDecoder`, and `MemoryBankAttentionPropagator`
  - Uniform forward outputs: `{logits, obj_logits, aux_logits_8, feat_4, feat_8, feat_16}`
  - Pluggable `DistillProjectorHead` (attached externally during training, excluded from ~128M inference params)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .attnres import SpatialAttnResRouter, VideoViT5AttnResBackbone
from .base_vos import BaseDistillVOS, ChunkCarryState
from .components import (
    CompAwareMaskValueEncoder,
    HybridStemFPNNeck,
    IterCorr2PassMaskDecoder,
    MultiMaskUncIterCorr2PassMaskDecoder,
    MultiTapSimpleFPNNeck,
    PS4xMemS8MaskDecoder,
    PS4xMS8FiLMMaskDecoder,
    PS4xS8CorrMaskDecoder,
    PS4xUncIterCorr2PassMaskDecoder,
    SharedFPNNeck,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    SimpleFPNNeck,
    UncIterCorr2PassMaskDecoder,
)
from .compic2 import PS4xCompIC2MaskDecoder
from .temporal_mem_attn import (
    AnchorCorrS16,
    AnchorCorrS16State,
    Corr16MemAttnState,
    DiscMFBankCorr16,
    DiscMFBankCorr16State,
    LocalCorrS8,
    LocalCorrS8State,
    MemAttnState,
    MemAttnStateV2,
    MemoryBankAttentionPropagator,
    MemoryBankAttentionPropagatorCorr16,
    MemoryBankAttentionPropagatorDiscMFCorr16,
    MemoryBankAttentionPropagatorMFCorr16,
    MemoryBankAttentionPropagatorMemQuality,
    MemoryBankAttentionPropagatorMemV3,
    MemoryBankAttentionPropagatorMemS8,
    MemoryBankAttentionPropagatorMS8Corr,
    MemoryBankAttentionPropagatorMultiMask,
    MemoryBankAttentionPropagatorObjPtr,
    MemoryBankAttentionPropagatorReIDPtr,
    MemoryBankAttentionPropagatorS8Corr,
    MemoryBankAttentionPropagatorV2,
    MemQualityHead,
    MemQualityHeadMultiMask,
    MemQualityHeadV2,
    MFBankCorr16,
    MFBankCorr16State,
    MemS8BankState,
    MultiFrameLocalCorrS8,
    MultiScaleLocalCorrS8,
    ObjPtrBankState,
    ObjPtrCrossAttnModule,
    ObjPtrMemAttnState,
    QualityRankedMemAttnState,
    S8CorrQualityMemAttnState,
)
from .video_backbones import (
    VideoHybridPyramidBackbone,
    VideoViT5ConvStemBackbone,
    VideoViT5IsotropicBackbone,
)

# Original 6 controlled baseline architectures (preserved 100% intact for backward compatibility)
DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_hhaa_2d1d_pyr_128m",
    "vid_ha_interleaved_st_128m",
    "vid_hhha_st_heavy_128m",
    "vid_hhaa_3d_native_128m",
    "vid_hhaa_wide_shallow_128m",
    "vid_vit5_ha_3d_iso_128m",
)

# Wave 6 architectural breakthroughs (~128M ± 2%, strictly causal video-native)
WAVE6_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_hhha_3d_iso_128m",
    "vid_vit5_convstem_hhha_128m",
    "vid_hhha_memv2_128m",
    "vid_vit5_resformer_hhha_128m",
)

# Wave 7 synthesis architectures (~128M ± 2%, strictly causal video-native)
WAVE7_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_hhha_memv2_128m",
    "vid_vit5_hhha_multitap_memv2_128m",
)

# Wave 11 high-leverage structural upgrades (~128M ± 2%, strictly causal video-native)
WAVE11_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_hhha_v2_rope_128m",
    "vid_vit5_s8_hhha_128m",
    "vid_vit5_hhha_wide_iso_128m",
)

# Wave 12 AnchorCorrS16 + Causal Frame-Chunk GDN2 Tri-Hybrid (~128M ± 2%, strictly causal video-native)
WAVE12_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_hhha_corr16_128m",
    "vid_vit5_s8_corr16_128m",
    "vid_hgha_trihybrid_128m",
    "vid_hgha_corr16_128m",
)

# Wave 13 ViT5-S8 Tri-Hybrid (H-G-H-A w/ Reg Readout) + IterCorr2Pass Decoder (~128M ± 2%, strictly causal)
WAVE13_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_hgha_corr16_128m",
    "vid_vit5_s8_itercorr_128m",
    "vid_vit5_s8_hgha_itercorr_128m",
)

# Wave 14 Occlusion-Protected MFBankCorr16 + Prompt-Pinned SPRINT AsymKV (~128M ± 2%, strictly causal)
WAVE14_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_mfcorr16_128m",
    "vid_vit5_s8_sprint_mfcorr16_128m",
    "vid_hgha_mfcorr16_128m",
)

# Wave 15 Test-Time Discriminative Fast-Weight DiscMFBankCorr16 + UncIterCorr2Pass (~128M ± 2%, strictly causal)
WAVE15_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_discmf_128m",
    "vid_vit5_s8_sprint_discmf_128m",
    "vid_hgha_discmf_128m",
)

# Wave 16 SAM-2.1 Long-Horizon ObjPtrBank (M=16) + Masked K-Object ObjCrossAttn (~128M ± 2%, strictly causal)
WAVE16_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_objptr_128m",
    "vid_hgha_objptr_128m",
)

# Wave 17 SAM-2.1 Learned Mask-Quality & Presence Gating (`MemQualityHead`) (~128M ± 2%, strictly causal)
WAVE17_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_memiou_128m",
    "vid_hgha_memiou_128m",
)

# Wave 18 SAM-2.1 3-Mask Ambiguity Head (`MultiMask`) + 20-Block SPRINT-Deep (`D=640, 5x H-G-A-A`) (~128M ± 2%)
WAVE18_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_multimask_128m",
    "vid_vit5_s8_sprint_deep_memiou_128m",
)

# Wave 19 Non-Negative Quality-Ranked Memory Admission (`MemQualityV2` + `QualityRankedFIFO`) + `PS4x-GN` Decoder (~128M ± 2%)
WAVE19_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_ps4_memv3_128m",
    "vid_hgha_ps4_memv3_128m",
)

# Wave 20 MOSE-Crushing `LocalCorrS8` (O(HW x 25) s8 5x5 4D Correspondence) + `CompMemEnc` (~128M ± 2%)
WAVE20_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_s8corr_128m",
    "vid_hgha_s8corr_128m",
)

# Wave 21 Multi-Scale s8 4D Corr (`d=1±16px + d=2±32px`) + TopDownSkipFiLM & Heavy High-Res s8 Backbone (~128M ± 2%)
WAVE21_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_ms8film_128m",
    "vid_vit5_s8heavy_sprint_128m",
)

# Wave 22 Multi-Frame s8 Key->Value Memory Readout (`MemS8`: last M=3 frames, age-dilated 5x5, joint softmax) (~128M ± 2%)
WAVE22_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_mems8_128m",
)

# Wave 24 Unbundled `CompMemEnc` Isolation & NoPE / Non-Decaying ReID + Hard-Distractor Pointer Slots (~128M ± 2%)
WAVE24_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_compmem_only_128m",
    "vid_vit5_s8_sprint_reidptr_128m",
)

# Wave 25 Spatial-Only Block Attention Residuals (`AttnRes`, N=4, S=4, arXiv:2603.15031) & `CompIC2` (~128M ± 2%)
WAVE25_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_attnres_128m",
    "vid_vit5_s8_sprint_compic2_128m",
)

# Wave 28 P1 Decoupled Re-Entry Wakeup over `CompIC2` (+364 params, +0B carry, 0.00e+00 Step-0 warm-start!)
WAVE28_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    "vid_vit5_s8_sprint_compic2_reentry_128m",
)

# Full registry exposed by build_distill_vos_model
SUPPORTED_DISTILL_ARCH_NAMES: Tuple[str, ...] = (
    DISTILL_ARCH_NAMES
    + WAVE6_DISTILL_ARCH_NAMES
    + WAVE7_DISTILL_ARCH_NAMES
    + WAVE11_DISTILL_ARCH_NAMES
    + WAVE12_DISTILL_ARCH_NAMES
    + WAVE13_DISTILL_ARCH_NAMES
    + WAVE14_DISTILL_ARCH_NAMES
    + WAVE15_DISTILL_ARCH_NAMES
    + WAVE16_DISTILL_ARCH_NAMES
    + WAVE17_DISTILL_ARCH_NAMES
    + WAVE18_DISTILL_ARCH_NAMES
    + WAVE19_DISTILL_ARCH_NAMES
    + WAVE20_DISTILL_ARCH_NAMES
    + WAVE21_DISTILL_ARCH_NAMES
    + WAVE22_DISTILL_ARCH_NAMES
    + WAVE24_DISTILL_ARCH_NAMES
    + WAVE25_DISTILL_ARCH_NAMES
    + WAVE28_DISTILL_ARCH_NAMES
)

# Unified multi-scale feature dims exposed by ALL models for fair Feature-KD
STUDENT_FEATURE_DIMS: Tuple[int, int, int] = (128, 256, 256)


@dataclass
class CausalVideoVOSState:
    """Combined causal streaming state: video backbone temporal state + MemAttn object memory state."""

    backbone_state: Any
    mem_state: Any


class _VideoFeatureEncoder(nn.Module):
    """Wraps backbone + FPN neck so Stage-1/feature-only callers share one clean nn.Module."""

    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        is_isotropic: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.is_isotropic = is_isotropic

    def forward_clip(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[B, T, 3, H, W]` -> `(f16_seq, p8_seq, p4_seq)` each `[B, T, C, Hs, Ws]`."""
        b, t, _, h, w = frames.shape
        if self.is_isotropic:
            iso_out = self.backbone.forward_clip(frames)
            if isinstance(iso_out, (list, tuple)):
                taps_bt = tuple(
                    f.reshape(b * t, f.shape[2], f.shape[3], f.shape[4]) for f in iso_out
                )
                f16_bt, p8_bt, p4_bt = self.neck(taps_bt, orig_hw=(h, w))
            else:
                f16_bt, p8_bt, p4_bt = self.neck(
                    iso_out.reshape(b * t, iso_out.shape[2], iso_out.shape[3], iso_out.shape[4]),
                    orig_hw=(h, w),
                )
        else:
            feats_3d = self.backbone.forward_clip(frames)  # 4 x [B, T, Cs, Hs, Ws]
            feats_bt = [f.reshape(b * t, f.shape[2], f.shape[3], f.shape[4]) for f in feats_3d]
            f16_bt, p8_bt, p4_bt = self.neck(feats_bt)

        f16_seq = f16_bt.reshape(b, t, f16_bt.shape[1], f16_bt.shape[2], f16_bt.shape[3])
        p8_seq = p8_bt.reshape(b, t, p8_bt.shape[1], p8_bt.shape[2], p8_bt.shape[3])
        p4_seq = p4_bt.reshape(b, t, p4_bt.shape[1], p4_bt.shape[2], p4_bt.shape[3])
        return f16_seq, p8_seq, p4_seq

    def forward_step(
        self,
        frame: torch.Tensor,
        backbone_state: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        """Causal single-frame encode `[B, 3, H, W]` -> `(f16, p8, p4, next_backbone_state)`."""
        h, w = frame.shape[-2], frame.shape[-1]
        if self.is_isotropic:
            iso_out, next_st = self.backbone.forward_step(frame, backbone_state)
            if isinstance(iso_out, (list, tuple)):
                f16, p8, p4 = self.neck(tuple(iso_out), orig_hw=(h, w))
            else:
                f16, p8, p4 = self.neck(iso_out, orig_hw=(h, w))
        else:
            feats_2d, next_st = self.backbone.forward_step(frame, backbone_state)
            f16, p8, p4 = self.neck(feats_2d)
        return f16, p8, p4, next_st


class CausalVideoDistillVOS(BaseDistillVOS):
    """Unified wrapper for the 5 strictly causal streaming video-native ~128M VOS models."""

    supports_streaming: bool = True
    supports_carry_state: bool = True
    student_feature_dims: Tuple[int, int, int] = STUDENT_FEATURE_DIMS

    def __init__(
        self,
        arch_name: str,
        backbone: nn.Module,
        neck: nn.Module,
        is_isotropic: bool = False,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        max_recent_frames: int = 5,
        mem_num_layers: int = 4,
        propagator_version: str = "v1",
        decoder_version: str = "v1",
        mask_encoder_version: str = "shared",
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.is_isotropic = is_isotropic
        self.propagator_version = str(propagator_version)
        self.decoder_version = str(decoder_version)
        self.mask_encoder_version = str(mask_encoder_version)
        self._last_predict_occ: Optional[torch.Tensor] = None
        self._last_predict_iou: Optional[torch.Tensor] = None
        self.backbone = backbone
        self.neck = neck
        self.feature_encoder = _VideoFeatureEncoder(backbone=backbone, neck=neck, is_isotropic=is_isotropic)
        if self.mask_encoder_version == "comp_aware":
            self.mask_encoder: SharedMaskValueEncoder = CompAwareMaskValueEncoder(mem_dim=mem_dim)
        elif self.mask_encoder_version == "shared":
            self.mask_encoder = SharedMaskValueEncoder(mem_dim=mem_dim)
        else:
            raise ValueError(f"Unknown mask_encoder_version={mask_encoder_version!r}")
        if self.decoder_version == "ps4x_mems8_unc_itercorr2":
            self.mask_decoder: SharedHighResMaskDecoder = PS4xMemS8MaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                ps4_dim=32,
                s8_corr_hidden=32,
                mems8_hidden=32,
            )
        elif self.decoder_version == "ps4x_ms8film_unc_itercorr2":
            self.mask_decoder = PS4xMS8FiLMMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                ps4_dim=32,
                s8_corr_hidden=32,
                film_hidden=32,
            )
        elif self.decoder_version in ("ps4x_compic2_unc_itercorr2", "ps4x_compic2_reentry_unc_itercorr2"):
            self.mask_decoder = PS4xCompIC2MaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                ps4_dim=32,
                s8_corr_hidden=32,
                comp_hidden=48,
                vis_hidden=32,
                use_reentry_wakeup=(self.decoder_version == "ps4x_compic2_reentry_unc_itercorr2"),
            )
        elif self.decoder_version == "ps4x_s8corr_unc_itercorr2":
            self.mask_decoder = PS4xS8CorrMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                ps4_dim=32,
                s8_corr_hidden=32,
            )
        elif self.decoder_version == "ps4x_unc_itercorr2":
            self.mask_decoder = PS4xUncIterCorr2PassMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                ps4_dim=32,
            )
        elif self.decoder_version == "multimask_unc_itercorr2":
            self.mask_decoder = MultiMaskUncIterCorr2PassMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
                mm_dim=32,
            )
        elif self.decoder_version == "unc_itercorr2":
            self.mask_decoder = UncIterCorr2PassMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
                unc_dim=32,
            )
        elif self.decoder_version == "itercorr2":
            self.mask_decoder = IterCorr2PassMaskDecoder(
                mem_dim=mem_dim,
                p8_dim=p8_dim,
                p4_dim=p4_dim,
                proto8_dim=64,
                proto4_dim=48,
            )
        elif self.decoder_version == "v1":
            self.mask_decoder = SharedHighResMaskDecoder(mem_dim=mem_dim, p8_dim=p8_dim, p4_dim=p4_dim)
        else:
            raise ValueError(f"Unknown decoder_version={decoder_version!r}")
        if self.propagator_version == "v2":
            # Multi-horizon split: 1 permanent prompt + 3 recent FIFO + 3 strided occlusion-protected long-term
            # (= 7 spatial slots, ~7.0 MB/obj bf16 @ 384x640) + 16 SAM-2 object pointers spanning 30+ frames!
            self.propagator: nn.Module = MemoryBankAttentionPropagatorV2(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=min(max(int(max_recent_frames), 1), 3),
                max_long_frames=3,
                long_term_stride=4,
                max_ptr_history=15,
                ptr_stride=2,
                num_object_slots=8,
                occ_write_thresh=0.20,
                layer_mlp_ratio=2.15,
            )
        elif self.propagator_version == "corr16":
            self.propagator = MemoryBankAttentionPropagatorCorr16(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                max_corr_tokens=2048,
            )
        elif self.propagator_version == "mfcorr16":
            self.propagator = MemoryBankAttentionPropagatorMFCorr16(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
            )
        elif self.propagator_version == "discmf16":
            self.propagator = MemoryBankAttentionPropagatorDiscMFCorr16(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
            )
        elif self.propagator_version == "objptr16":
            self.propagator = MemoryBankAttentionPropagatorObjPtr(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
            )
        elif self.propagator_version == "reidptr_s8corr_memv3_16":
            self.propagator = MemoryBankAttentionPropagatorReIDPtr(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
                p8_dim=p8_dim,
                corr_s8_dim=32,
                corr_s8_radius=2,
                reid_dim=64,
                num_reid_pos=4,
                num_reid_neg=4,
                reid_div_thresh=0.85,
                reid_out_hidden=32,
            )
        elif self.propagator_version == "mems8_memv3_16":
            self.propagator = MemoryBankAttentionPropagatorMemS8(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
                p8_dim=p8_dim,
                corr_s8_dim=32,
                corr_s8_radius=2,
                num_s8_mem_frames=3,
            )
        elif self.propagator_version == "ms8corr_memv3_16":
            self.propagator = MemoryBankAttentionPropagatorMS8Corr(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
                p8_dim=p8_dim,
                corr_s8_dim=32,
                corr_s8_radius=2,
                corr_s8_dilation2=2,
            )
        elif self.propagator_version == "s8corr_memv3_16":
            self.propagator = MemoryBankAttentionPropagatorS8Corr(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
                p8_dim=p8_dim,
                corr_s8_dim=32,
                corr_s8_radius=2,
            )
        elif self.propagator_version == "memv3_16":
            self.propagator = MemoryBankAttentionPropagatorMemV3(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
            )
        elif self.propagator_version == "multimask16":
            self.propagator = MemoryBankAttentionPropagatorMultiMask(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
            )
        elif self.propagator_version == "memiou16":
            self.propagator = MemoryBankAttentionPropagatorMemQuality(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
                corr_dim=128,
                disc_dim=64,
                max_corr_tokens=2048,
                prev_vis_conf_thresh=0.35,
                prev_vis_min_area=0.20,
                num_recent_ptrs=6,
                num_long_ptrs=10,
                long_ptr_stride=8,
                qual_write_thresh=0.35,
            )
        elif self.propagator_version == "v1":
            self.propagator = MemoryBankAttentionPropagator(
                mem_dim=mem_dim,
                num_layers=mem_num_layers,
                num_heads=8,
                max_recent_frames=max_recent_frames,
                num_object_slots=16,
            )
        else:
            raise ValueError(f"Unknown propagator_version={propagator_version!r}")

    def set_reentry_wakeup(self, enabled: bool = True) -> None:
        """Enable/disable Wave-28 P1 decoupled re-entry wakeup on `PS4xCompIC2MaskDecoder`."""
        fn = getattr(self.mask_decoder, "set_reentry_wakeup", None)
        if callable(fn):
            fn(bool(enabled))
        elif bool(enabled):
            raise NotImplementedError(
                f"{self.arch_name} decoder ({type(self.mask_decoder).__name__}) does not support reentry_wakeup"
            )

    def forward_features_only(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        squeeze_t = frames.ndim == 4
        if squeeze_t:
            frames_5d = frames.unsqueeze(1)
        else:
            frames_5d = frames
        f16_seq, p8_seq, p4_seq = self.feature_encoder.forward_clip(frames_5d)
        if squeeze_t:
            return {"feat_4": p4_seq[:, 0], "feat_8": p8_seq[:, 0], "feat_16": f16_seq[:, 0]}
        return {"feat_4": p4_seq, "feat_8": p8_seq, "feat_16": f16_seq}

    def init_streaming_state(
        self,
        batch_size: int,
        num_objects: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CausalVideoVOSState:
        bb_state = self.backbone.init_state(batch_size, height, width, device, dtype)
        h16, w16 = max(math.ceil(height / 16), 1), max(math.ceil(width / 16), 1)
        mem_state = self.propagator.init_state(batch_size, num_objects, h16, w16, device, dtype)
        return CausalVideoVOSState(backbone_state=bb_state, mem_state=mem_state)

    def streaming_step(
        self,
        frame: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        state: CausalVideoVOSState,
        valid_objects: Optional[torch.Tensor] = None,
        mem_update_stride: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, CausalVideoVOSState]:
        out_hw = (frame.shape[-2], frame.shape[-1])
        f16, p8, p4, next_bb_state = self.feature_encoder.forward_step(frame, state.backbone_state)
        logits, obj_logits, _, next_mem_state = self.propagator.step_from_features(
            f16=f16,
            p8=p8,
            p4=p4,
            out_hw=out_hw,
            prompt_mask=prompt_mask,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            state=state.mem_state,
            mask_encoder=self.mask_encoder,
            mask_decoder=self.mask_decoder,
            return_aux=False,
            mem_update_stride=mem_update_stride,
        )
        return logits, obj_logits, CausalVideoVOSState(backbone_state=next_bb_state, mem_state=next_mem_state)

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
        eval_mem_policy: Optional[str] = None,
    ) -> torch.Tensor:
        """Full-video streaming prediction; populates non-breaking `_last_predict_occ` & `_last_predict_iou` on Wave-17 models."""
        if not getattr(self.propagator, "supports_quality_aux", False):
            self._last_predict_occ = None
            self._last_predict_iou = None
            return super().predict_video(
                frames=frames,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                window_size=window_size,
                eval_mem_policy=eval_mem_policy,
            )
        with self._eval_mem_policy_scope(eval_mem_policy):
            b, t, _, h, w = frames.shape
            k = prompt_masks.shape[2]
            out_hw = (h, w)
            if frames.is_cuda and torch.is_autocast_enabled("cuda"):
                state_dtype = torch.get_autocast_dtype("cuda")
            elif (not frames.is_cuda) and torch.is_autocast_enabled("cpu"):
                state_dtype = torch.get_autocast_dtype("cpu")
            else:
                state_dtype = frames.dtype
            state = self.init_streaming_state(
                batch_size=b, num_objects=k, height=h, width=w, device=frames.device, dtype=state_dtype
            )
            logits_list = []
            iou_list = []
            occ_list = []
            for idx in range(t):
                f16, p8, p4, next_bb_state = self.feature_encoder.forward_step(frames[:, idx], state.backbone_state)
                logits_t, _, _, next_mem_state, qual_pack = self.propagator.step_from_features(
                    f16=f16,
                    p8=p8,
                    p4=p4,
                    out_hw=out_hw,
                    prompt_mask=prompt_masks[:, idx],
                    has_prompt=has_prompt[:, idx],
                    valid_objects=valid_objects,
                    state=state.mem_state,
                    mask_encoder=self.mask_encoder,
                    mask_decoder=self.mask_decoder,
                    return_aux=False,
                    return_quality=True,
                )
                state = CausalVideoVOSState(backbone_state=next_bb_state, mem_state=next_mem_state)
                logits_list.append(logits_t)
                iou_list.append(qual_pack[0].detach().float())
                occ_list.append(qual_pack[1].detach().float())
            self._last_predict_iou = torch.stack(iou_list, dim=1)
            self._last_predict_occ = torch.stack(occ_list, dim=1)
            return torch.stack(logits_list, dim=1)

    def forward_clip(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        return_mem_features: bool = False,
        mem_update_stride: int = 1,
        carry_state: Optional[ChunkCarryState] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        out_hw = (frames.shape[-2], frames.shape[-1])
        init_prop_state = (
            self._validate_carry_state(
                carry_state, frames.shape[0], has_prompt.shape[2], out_hw, device=frames.device
            )
            if carry_state is not None
            else None
        )
        f16_seq, p8_seq, p4_seq = self.feature_encoder.forward_clip(frames)
        want_coarse = bool(
            return_aux
            and getattr(self.propagator, "supports_coarse_logits", False)
            and getattr(self.mask_decoder, "accepts_flow_prior", False)
        )
        want_quality = bool(return_aux and getattr(self.propagator, "supports_quality_aux", False))
        want_multimask = bool(return_aux and getattr(self.propagator, "supports_multimask", False))
        pred_iou: Optional[torch.Tensor] = None
        pred_occ: Optional[torch.Tensor] = None
        disc_s16_feats: Optional[torch.Tensor] = None
        reentry_logits_16: Optional[torch.Tensor] = None
        multimask_logits: Optional[torch.Tensor] = None
        multimask_iou: Optional[torch.Tensor] = None
        if want_multimask:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
                return_coarse=want_coarse,
                return_quality=True,
                return_multimask=True,
            )
            logits, obj_logits, aux_logits_8, end_prop_state = prop_out[0], prop_out[1], prop_out[2], prop_out[3]
            pos = 4
            if return_mem_features:
                mem_feat_16 = prop_out[pos]
                pos += 1
            else:
                mem_feat_16 = None
            if want_coarse:
                coarse_logits = prop_out[pos]
                pos += 1
            else:
                coarse_logits = None
            qual_seq_mm = prop_out[pos]
            if len(qual_seq_mm) == 4:
                pred_iou, pred_occ, disc_s16_feats, reentry_logits_16 = qual_seq_mm
            else:
                pred_iou, pred_occ, disc_s16_feats = qual_seq_mm
            pos += 1
            multimask_logits, multimask_iou = prop_out[pos]
        elif want_quality:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
                return_coarse=want_coarse,
                return_quality=True,
            )
            if return_mem_features and want_coarse:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16, coarse_logits, qual_seq = prop_out
            elif return_mem_features:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16, qual_seq = prop_out
                coarse_logits = None
            elif want_coarse:
                logits, obj_logits, aux_logits_8, end_prop_state, coarse_logits, qual_seq = prop_out
                mem_feat_16 = None
            else:
                logits, obj_logits, aux_logits_8, end_prop_state, qual_seq = prop_out
                mem_feat_16 = None
                coarse_logits = None
            if len(qual_seq) == 4:
                pred_iou, pred_occ, disc_s16_feats, reentry_logits_16 = qual_seq
            else:
                pred_iou, pred_occ, disc_s16_feats = qual_seq
        elif want_coarse:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
                return_coarse=True,
            )
            if return_mem_features:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16, coarse_logits = prop_out
            else:
                logits, obj_logits, aux_logits_8, end_prop_state, coarse_logits = prop_out
                mem_feat_16 = None
        else:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
            )
            coarse_logits = None
            if return_mem_features:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16 = prop_out
            else:
                logits, obj_logits, aux_logits_8, end_prop_state = prop_out
                mem_feat_16 = None
        out: Dict[str, Any] = {
            "logits": logits,
            "obj_logits": obj_logits,
        }
        if aux_logits_8 is not None:
            out["aux_logits_8"] = aux_logits_8
        if coarse_logits is not None:
            out["coarse_logits"] = coarse_logits
        if pred_iou is not None:
            out["pred_iou"] = pred_iou
        if pred_occ is not None:
            out["pred_occ"] = pred_occ
        if disc_s16_feats is not None:
            out["disc_s16_feats"] = disc_s16_feats
        if reentry_logits_16 is not None:
            out["reentry_logits_16"] = reentry_logits_16
        if multimask_logits is not None:
            out["multimask_logits"] = multimask_logits
        if multimask_iou is not None:
            out["multimask_iou"] = multimask_iou
        if return_features:
            out["feat_4"] = p4_seq
            out["feat_8"] = p8_seq
            out["feat_16"] = f16_seq
        if mem_feat_16 is not None:
            out["mem_feat_16"] = mem_feat_16
        if self.training and torch.is_grad_enabled() and (carry_state is not None or return_carry):
            self._apply_tbptt_zero_anchor(out)
        if return_carry:
            out["carry_state"] = self._pack_carry_state(
                end_prop_state, frames.shape[0], has_prompt.shape[2], out_hw, carry_state, frames.shape[1]
            )
        return out


class Windowed3DVideoDistillVOS(BaseDistillVOS):
    """Wrapper for `vid_hhaa_3d_native_128m` (Joint 3D HyenaND S1-S2 + Causal ST Attn S3-S4).

    Processes arbitrary long videos via sliding `window_size=8` frame clips carrying the
    persistent `MemAttnState` across windows.
    """

    supports_streaming: bool = False
    supports_carry_state: bool = True
    student_feature_dims: Tuple[int, int, int] = STUDENT_FEATURE_DIMS

    def __init__(
        self,
        arch_name: str,
        backbone: VideoHybridPyramidBackbone,
        neck: SharedFPNNeck,
        mem_dim: int = 256,
        p8_dim: int = 256,
        p4_dim: int = 128,
        max_recent_frames: int = 5,
        mem_num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.backbone = backbone
        self.neck = neck
        self.feature_encoder = _VideoFeatureEncoder(backbone=backbone, neck=neck, is_isotropic=False)
        self.mask_encoder = SharedMaskValueEncoder(mem_dim=mem_dim)
        self.mask_decoder = SharedHighResMaskDecoder(mem_dim=mem_dim, p8_dim=p8_dim, p4_dim=p4_dim)
        self.propagator = MemoryBankAttentionPropagator(
            mem_dim=mem_dim,
            num_layers=mem_num_layers,
            num_heads=8,
            max_recent_frames=max_recent_frames,
            num_object_slots=16,
        )

    def forward_features_only(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        squeeze_t = frames.ndim == 4
        frames_5d = frames.unsqueeze(1) if squeeze_t else frames
        f16_seq, p8_seq, p4_seq = self.feature_encoder.forward_clip(frames_5d)
        if squeeze_t:
            return {"feat_4": p4_seq[:, 0], "feat_8": p8_seq[:, 0], "feat_16": f16_seq[:, 0]}
        return {"feat_4": p4_seq, "feat_8": p8_seq, "feat_16": f16_seq}

    def forward_clip(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        return_mem_features: bool = False,
        mem_update_stride: int = 1,
        carry_state: Optional[ChunkCarryState] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        out_hw = (frames.shape[-2], frames.shape[-1])
        init_prop_state = (
            self._validate_carry_state(
                carry_state, frames.shape[0], has_prompt.shape[2], out_hw, device=frames.device
            )
            if carry_state is not None
            else None
        )
        f16_seq, p8_seq, p4_seq = self.feature_encoder.forward_clip(frames)
        want_coarse = bool(
            return_aux
            and getattr(self.propagator, "supports_coarse_logits", False)
            and getattr(self.mask_decoder, "accepts_flow_prior", False)
        )
        if want_coarse:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
                return_coarse=True,
            )
            if return_mem_features:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16, coarse_logits = prop_out
            else:
                logits, obj_logits, aux_logits_8, end_prop_state, coarse_logits = prop_out
                mem_feat_16 = None
        else:
            prop_out = self.propagator.forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=self.mask_encoder,
                mask_decoder=self.mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=init_prop_state,
                return_mem_features=return_mem_features,
            )
            coarse_logits = None
            if return_mem_features:
                logits, obj_logits, aux_logits_8, end_prop_state, mem_feat_16 = prop_out
            else:
                logits, obj_logits, aux_logits_8, end_prop_state = prop_out
                mem_feat_16 = None
        out: Dict[str, Any] = {
            "logits": logits,
            "obj_logits": obj_logits,
        }
        if aux_logits_8 is not None:
            out["aux_logits_8"] = aux_logits_8
        if coarse_logits is not None:
            out["coarse_logits"] = coarse_logits
        if return_features:
            out["feat_4"] = p4_seq
            out["feat_8"] = p8_seq
            out["feat_16"] = f16_seq
        if mem_feat_16 is not None:
            out["mem_feat_16"] = mem_feat_16
        if self.training and torch.is_grad_enabled() and (carry_state is not None or return_carry):
            self._apply_tbptt_zero_anchor(out)
        if return_carry:
            out["carry_state"] = self._pack_carry_state(
                end_prop_state, frames.shape[0], has_prompt.shape[2], out_hw, carry_state, frames.shape[1]
            )
        return out

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
        eval_mem_policy: Optional[str] = None,
    ) -> torch.Tensor:
        """Sliding-window 3D clip inference carrying persistent MemAttnState across windows."""
        with self._eval_mem_policy_scope(eval_mem_policy):
            _, t, _, h, w = frames.shape
            out_hw = (h, w)
            state: Optional[MemAttnState] = None
            chunks: List[torch.Tensor] = []

            for start in range(0, t, max(window_size, 1)):
                end = min(start + window_size, t)
                f16_seq, p8_seq, p4_seq = self.feature_encoder.forward_clip(frames[:, start:end])
                logits_w, _, _, state = self.propagator.forward_clip_from_features(
                    f16_seq=f16_seq,
                    p8_seq=p8_seq,
                    p4_seq=p4_seq,
                    out_hw=out_hw,
                    prompt_masks=prompt_masks[:, start:end],
                    has_prompt=has_prompt[:, start:end],
                    valid_objects=valid_objects,
                    mask_encoder=self.mask_encoder,
                    mask_decoder=self.mask_decoder,
                    return_aux=False,
                    state=state,
                )
                chunks.append(logits_w)
            return torch.cat(chunks, dim=1)


# ---------------------------------------------------------------------------
# Exact Parameter-Matched (~128.0M ± 1%) Architectural Specifications
# ---------------------------------------------------------------------------

_PYRAMID_SPECS: Dict[str, Dict[str, Any]] = {
    # 1. Stage-Split Video Pyramid (Deep-Standard): H_st in S1-S2, A_st in S3-S4
    "vid_hhaa_2d1d_pyr_128m": {
        "dims": (128, 256, 512, 1024),
        "num_heads": (4, 8, 8, 16),
        "stage_patterns": (
            ("H_st",) * 2,
            ("H_st",) * 2,
            ("A_st",) * 18,
            ("A_st",) * 4,
        ),
    },
    # 2. 1:1 Interleaved Spatio-Temporal Pyramid: (H_st, A_st) across S2-S4
    "vid_ha_interleaved_st_128m": {
        "dims": (128, 256, 512, 1024),
        "num_heads": (4, 8, 8, 16),
        "stage_patterns": (
            ("H_st", "H_st"),
            ("H_st", "A_st"),
            ("H_st", "A_st") * 8,
            ("H_st", "A_st") * 2,
        ),
    },
    # 3. 3:1 Subquadratic-Heavy Spatio-Temporal Pyramid: (H_st, H_st, H_st, A_st) across S2-S4
    "vid_hhha_st_heavy_128m": {
        "dims": (128, 256, 512, 960),
        "num_heads": (4, 8, 8, 15),
        "stage_patterns": (
            ("H_st", "H_st"),
            ("H_st", "H_st", "H_st", "A_st"),
            ("H_st", "H_st", "H_st", "A_st") * 4,
            ("H_st", "H_st", "H_st", "A_st"),
        ),
    },
    # 4. Native Joint 3D HyenaND (CKConvND data_dim=3) in S1-S2 + Causal ST Attn in S3-S4
    "vid_hhaa_3d_native_128m": {
        "dims": (128, 256, 512, 1024),
        "num_heads": (4, 8, 8, 16),
        "stage_patterns": (
            ("H_3d",) * 2,
            ("H_3d",) * 2,
            ("A_st",) * 18,
            ("A_st",) * 4,
        ),
    },
    # 5. Wide-Shallow Video Pyramid Shape Variant (1.25x wider channels, ~1.6x shallower depth)
    "vid_hhaa_wide_shallow_128m": {
        "dims": (160, 320, 640, 1280),
        "num_heads": (5, 10, 10, 20),
        "stage_patterns": (
            ("H_st",) * 2,
            ("H_st",) * 2,
            ("A_st",) * 9,
            ("A_st",) * 3,
        ),
    },
    # 6. Wave-11 Upgraded #1 Champion: s16-shifted 3:1 HHHA pyramid + 3D RoPE + QK-Norm (Attn & Hyena) + SwiGLU
    "vid_hhha_v2_rope_128m": {
        "dims": (128, 256, 640, 768),
        "num_heads": (4, 8, 10, 12),
        "stage_patterns": (
            ("H_st", "H_st"),
            ("H_st", "H_st", "H_st", "A_st"),
            ("H_st", "H_st", "H_st", "A_st") * 4,
            ("H_st", "H_st", "H_st", "A_st"),
        ),
        "mlp_ratio": 2.125,  # SwiGLU hidden = (272, 544, 1360, 1632), fused fc1 32/64-aligned -> ~127.9M exact!
        "use_swiglu": True,
        "use_hyena_qk_norm": True,
    },
    # 7. Wave-12 Tri-Hybrid Pyramid: HyenaND (H_st) + Causal FrameChunk GDN2 (G_st) + 3D-RoPE FullAttn (A_st)
    "vid_hgha_trihybrid_128m": {
        "dims": (128, 256, 576, 896),
        "num_heads": (4, 8, 9, 14),
        "stage_patterns": (
            ("H_st", "H_st"),
            ("H_st", "G_st", "H_st", "A_st"),
            ("H_st", "G_st", "H_st", "A_st") * 4,
            ("H_st", "G_st", "H_st", "A_st"),
        ),
        "mlp_ratio": 3.75,  # hidden=(480, 960, 2160, 3360), all 16/32-aligned -> ~128.67M / ~128.78M exact!
    },
}


ORTHROPE_ARCH_ALIASES: Dict[str, str] = {
    "vid_vit5_s8_sprint_s8corr_orthrope_128m": "vid_vit5_s8_sprint_s8corr_128m",
}


def build_distill_vos_model(
    arch_name: str,
    drop_path_rate: float = 0.15,
    grad_checkpointing: bool = False,
    fft_backend: str = "subq_ops_auto",
    ref_hw: Tuple[int, int] = (384, 640),
    ref_t: int = 8,
    window_t: int = 8,
    max_recent_frames: int = 5,
    mem_num_layers: int = 4,
    use_chunked_3d_fft: bool = True,
    train_fifo_size: int = 0,
    rope_orthogonal: bool = False,
    mem_retention_policy: str = "fifo",
    mem_retention_num_key: int = 2,
    mem_retention_min_gap: int = 4,
    asym_kv_pinned_slots: int = 0,
    asym_kv_pin_min_gap: int = 4,
) -> BaseDistillVOS:
    """Construct any of the parameter-matched (~128M ± 2%) video-native VOS models."""
    orig_arch_name = arch_name
    if arch_name in ORTHROPE_ARCH_ALIASES:
        arch_name = ORTHROPE_ARCH_ALIASES[arch_name]
        rope_orthogonal = True
    elif arch_name.endswith("_orthrope_128m"):
        cand = arch_name[: -len("_orthrope_128m")] + "_128m"
        if cand in SUPPORTED_DISTILL_ARCH_NAMES:
            arch_name = cand
            rope_orthogonal = True
    rope_orthogonal = bool(rope_orthogonal)
    model = _build_distill_vos_model_impl(
        arch_name=arch_name,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fft_backend=fft_backend,
        ref_hw=ref_hw,
        ref_t=ref_t,
        window_t=window_t,
        max_recent_frames=max_recent_frames,
        mem_num_layers=mem_num_layers,
        use_chunked_3d_fft=use_chunked_3d_fft,
        rope_orthogonal=rope_orthogonal,
    )
    if rope_orthogonal and arch_name.endswith("_128m") and not orig_arch_name.endswith("_orthrope_128m"):
        model.arch_name = arch_name[: -len("_128m")] + "_orthrope_128m"
    elif orig_arch_name != arch_name:
        model.arch_name = orig_arch_name
    if int(train_fifo_size) > 0:
        model.set_train_fifo_size(int(train_fifo_size))
    _norm_ret_pol = str(mem_retention_policy or "fifo").strip().lower()
    if int(mem_retention_num_key) < 1:
        raise ValueError(f"mem_retention_num_key must be >= 1, got {mem_retention_num_key!r}")
    if int(mem_retention_min_gap) < 1:
        raise ValueError(f"mem_retention_min_gap must be >= 1, got {mem_retention_min_gap!r}")
    if int(asym_kv_pinned_slots) < 0:
        raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {asym_kv_pinned_slots!r}")
    if int(asym_kv_pin_min_gap) < 1:
        raise ValueError(f"asym_kv_pin_min_gap must be >= 1, got {asym_kv_pin_min_gap!r}")
    if _norm_ret_pol != "fifo":
        model.set_mem_retention_policy(
            policy=_norm_ret_pol,
            num_key=int(mem_retention_num_key),
            min_gap=int(mem_retention_min_gap),
        )
    if int(asym_kv_pinned_slots) > 0:
        model.set_asym_kv_pinned_slots(
            num_pinned=int(asym_kv_pinned_slots),
            min_gap=int(asym_kv_pin_min_gap),
        )
    return model


def _build_distill_vos_model_impl(
    arch_name: str,
    drop_path_rate: float = 0.15,
    grad_checkpointing: bool = False,
    fft_backend: str = "subq_ops_auto",
    ref_hw: Tuple[int, int] = (384, 640),
    ref_t: int = 8,
    window_t: int = 8,
    max_recent_frames: int = 5,
    mem_num_layers: int = 4,
    use_chunked_3d_fft: bool = True,
    rope_orthogonal: bool = False,
) -> BaseDistillVOS:
    """Internal factory for all ~128M video-native VOS architectures."""
    if arch_name not in SUPPORTED_DISTILL_ARCH_NAMES:
        raise ValueError(
            f"Unknown arch_name={arch_name!r}. Valid options: {SUPPORTED_DISTILL_ARCH_NAMES}"
        )

    if arch_name == "vid_vit5_ha_3d_iso_128m":
        backbone = VideoViT5IsotropicBackbone(
            dim=768,
            depth=14,
            num_heads=12,
            num_registers=4,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            block_pattern=("H_st", "A_st"),
            mlp_ratio=4.0,
            rope_orthogonal=rope_orthogonal,
        )
        neck = SimpleFPNNeck(in_dim=768, mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=True,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
        )

    if arch_name in ("vid_vit5_hhha_3d_iso_128m", "vid_vit5_hhha_memv2_128m", "vid_vit5_hhha_multitap_memv2_128m"):
        is_multitap = arch_name == "vid_vit5_hhha_multitap_memv2_128m"
        prop_ver = "v2" if arch_name in ("vid_vit5_hhha_memv2_128m", "vid_vit5_hhha_multitap_memv2_128m") else "v1"
        backbone = VideoViT5IsotropicBackbone(
            dim=768,
            depth=16,
            num_heads=12,
            num_registers=4,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            block_pattern=("H_st", "H_st", "H_st", "A_st"),
            mlp_ratio=3.0,  # hidden=2304 (9x256 Tensor-Core aligned) -> ~127.7M–128.5M exact!
            tap_indices=(3, 7, 11, 15) if is_multitap else None,
            rope_orthogonal=rope_orthogonal,
        )
        neck: nn.Module = (
            MultiTapSimpleFPNNeck(in_dim=768, mem_dim=256, p8_dim=256, p4_dim=128)
            if is_multitap
            else SimpleFPNNeck(in_dim=768, mem_dim=256, p8_dim=256, p4_dim=128)
        )
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=True,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
            propagator_version=prop_ver,
        )

    if arch_name == "vid_vit5_hhha_wide_iso_128m":
        backbone = VideoViT5IsotropicBackbone(
            dim=896,
            depth=12,
            num_heads=14,  # head_dim=64 -> exact (16, 24, 24) 3D RoPE split!
            num_registers=4,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            block_pattern=("H_st", "H_st", "H_st", "A_st"),
            mlp_ratio=2.857143,  # hidden=2560 (10x256 Tensor-Core aligned) -> ~127.7M exact!
            rope_orthogonal=rope_orthogonal,
        )
        neck = SimpleFPNNeck(in_dim=896, mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=True,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
        )

    if arch_name in (
        "vid_vit5_s8_hhha_128m",
        "vid_vit5_s8_corr16_128m",
        "vid_vit5_s8_itercorr_128m",
        "vid_vit5_s8_hgha_corr16_128m",
        "vid_vit5_s8_hgha_itercorr_128m",
        "vid_vit5_s8_mfcorr16_128m",
        "vid_vit5_s8_sprint_mfcorr16_128m",
        "vid_vit5_s8_discmf_128m",
        "vid_vit5_s8_sprint_discmf_128m",
        "vid_vit5_s8_sprint_objptr_128m",
        "vid_vit5_s8_sprint_memiou_128m",
        "vid_vit5_s8_sprint_multimask_128m",
        "vid_vit5_s8_sprint_deep_memiou_128m",
        "vid_vit5_s8_sprint_ps4_memv3_128m",
        "vid_vit5_s8_sprint_s8corr_128m",
        "vid_vit5_s8_sprint_ms8film_128m",
        "vid_vit5_s8heavy_sprint_128m",
        "vid_vit5_s8_sprint_mems8_128m",
        "vid_vit5_s8_sprint_compmem_only_128m",
        "vid_vit5_s8_sprint_reidptr_128m",
    ):
        is_hgha = arch_name in ("vid_vit5_s8_hgha_corr16_128m", "vid_vit5_s8_hgha_itercorr_128m")
        is_sprint_deep = arch_name == "vid_vit5_s8_sprint_deep_memiou_128m"
        is_s8heavy = arch_name == "vid_vit5_s8heavy_sprint_128m"
        is_ms8film = arch_name == "vid_vit5_s8_sprint_ms8film_128m"
        is_mems8 = arch_name == "vid_vit5_s8_sprint_mems8_128m"
        is_compmem_only = arch_name == "vid_vit5_s8_sprint_compmem_only_128m"
        is_reidptr = arch_name == "vid_vit5_s8_sprint_reidptr_128m"
        is_sprint = arch_name in (
            "vid_vit5_s8_sprint_mfcorr16_128m",
            "vid_vit5_s8_sprint_discmf_128m",
            "vid_vit5_s8_sprint_objptr_128m",
            "vid_vit5_s8_sprint_memiou_128m",
            "vid_vit5_s8_sprint_multimask_128m",
            "vid_vit5_s8_sprint_deep_memiou_128m",
            "vid_vit5_s8_sprint_ps4_memv3_128m",
            "vid_vit5_s8_sprint_s8corr_128m",
            "vid_vit5_s8_sprint_ms8film_128m",
            "vid_vit5_s8heavy_sprint_128m",
            "vid_vit5_s8_sprint_mems8_128m",
            "vid_vit5_s8_sprint_compmem_only_128m",
            "vid_vit5_s8_sprint_reidptr_128m",
        )
        is_s8corr = arch_name in ("vid_vit5_s8_sprint_s8corr_128m", "vid_vit5_s8heavy_sprint_128m")
        is_ps4_memv3 = arch_name in ("vid_vit5_s8_sprint_ps4_memv3_128m", "vid_vit5_s8_sprint_compmem_only_128m")
        is_multimask = arch_name == "vid_vit5_s8_sprint_multimask_128m"
        is_memiou = arch_name in ("vid_vit5_s8_sprint_memiou_128m", "vid_vit5_s8_sprint_deep_memiou_128m")
        is_objptr = arch_name == "vid_vit5_s8_sprint_objptr_128m"
        is_discmf = arch_name in ("vid_vit5_s8_discmf_128m", "vid_vit5_s8_sprint_discmf_128m")
        is_mfcorr = arch_name in ("vid_vit5_s8_mfcorr16_128m", "vid_vit5_s8_sprint_mfcorr16_128m")
        is_itercorr = arch_name in (
            "vid_vit5_s8_itercorr_128m",
            "vid_vit5_s8_hgha_itercorr_128m",
            "vid_vit5_s8_mfcorr16_128m",
            "vid_vit5_s8_sprint_mfcorr16_128m",
        )
        if arch_name == "vid_vit5_s8_hhha_128m":
            prop_ver = "v1"
        elif is_reidptr:
            prop_ver = "reidptr_s8corr_memv3_16"
        elif is_mems8:
            prop_ver = "mems8_memv3_16"
        elif is_ms8film:
            prop_ver = "ms8corr_memv3_16"
        elif is_s8corr:
            prop_ver = "s8corr_memv3_16"
        elif is_ps4_memv3:
            prop_ver = "memv3_16"
        elif is_multimask:
            prop_ver = "multimask16"
        elif is_memiou:
            prop_ver = "memiou16"
        elif is_objptr:
            prop_ver = "objptr16"
        elif is_discmf:
            prop_ver = "discmf16"
        elif is_mfcorr:
            prop_ver = "mfcorr16"
        else:
            prop_ver = "corr16"
        if is_mems8:
            dec_ver = "ps4x_mems8_unc_itercorr2"
        elif is_ms8film:
            dec_ver = "ps4x_ms8film_unc_itercorr2"
        elif is_s8corr or is_reidptr:
            dec_ver = "ps4x_s8corr_unc_itercorr2"
        elif is_ps4_memv3:
            dec_ver = "ps4x_unc_itercorr2"
        elif is_multimask:
            dec_ver = "multimask_unc_itercorr2"
        elif is_memiou or is_objptr or is_discmf:
            dec_ver = "unc_itercorr2"
        elif is_itercorr:
            dec_ver = "itercorr2"
        else:
            dec_ver = "v1"
        enc_ver = "comp_aware" if (is_s8corr or is_ms8film or is_mems8 or is_compmem_only or is_reidptr) else "shared"
        if is_sprint_deep:
            # Wave-18 SPRINT-Deep 20-Block (5x H-G-A-A, D=640, heads=10, hidden=2816=11x256) -> 129.021M exact!
            block_pattern: Tuple[str, ...] = ("H_st", "G_st", "A_asym", "A_asym")
            mlp_ratio = 4.4
            trunk_dim, trunk_depth, trunk_heads = 640, 20, 10
        elif is_s8heavy:
            # Wave-21 S8-Heavy SPRINT: shifts +6.71M into s8 (3x H_st + 1x G_st @ c8=384, heads=6) from s16 MLP (hidden=2400) -> 128.58M exact!
            block_pattern = ("H_st", "G_st", "A_asym", "A_asym")
            mlp_ratio = 3.125
            trunk_dim, trunk_depth, trunk_heads = 768, 16, 12
        elif is_sprint:
            # Wave-14..21 SPRINT 2H:2G:4A (Prompt-Pinned AsymKV stride=2): hidden=2688 (42x64) -> 128.02M..128.99M exact!
            block_pattern = ("H_st", "G_st", "A_asym", "A_asym")
            mlp_ratio = 3.5
            trunk_dim, trunk_depth, trunk_heads = 768, 16, 12
        elif is_hgha:
            # HGHA: hidden=2496 (39x64) -> 128.11M / 128.25M exact!
            block_pattern = ("H_st", "G_st", "H_st", "A_st")
            mlp_ratio = 3.25
            trunk_dim, trunk_depth, trunk_heads = 768, 16, 12
        else:
            # HHHA: hidden=2304 (9x256) -> 128.14M / 128.25M / 128.39M / 128.45M exact!
            block_pattern = ("H_st", "H_st", "H_st", "A_st")
            mlp_ratio = 3.0
            trunk_dim, trunk_depth, trunk_heads = 768, 16, 12
        stem_dims_cfg = (128, 384) if is_s8heavy else (128, 256)
        stage_depths_cfg = (2, 4) if is_s8heavy else (2, 2)
        stage8_pat_cfg = ("H_st", "H_st", "H_st", "G_st") if is_s8heavy else None
        stage8_heads_cfg = 6 if is_s8heavy else None
        backbone = VideoViT5ConvStemBackbone(
            stem_dims=stem_dims_cfg,
            dim=trunk_dim,
            depth=trunk_depth,
            num_heads=trunk_heads,
            num_registers=4,
            block_pattern=block_pattern,
            mlp_ratio=mlp_ratio,
            stem_mlp_ratio=4.0,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            stem_type="hyena",
            stage_depths=stage_depths_cfg,
            gdn_gate_rank=8,
            asym_kv_stride=2,
            stage8_pattern=stage8_pat_cfg,
            stage8_num_heads=stage8_heads_cfg,
            rope_orthogonal=rope_orthogonal,
        )
        neck = HybridStemFPNNeck(
            in_channels=(stem_dims_cfg[0], stem_dims_cfg[1], trunk_dim), mem_dim=256, p8_dim=256, p4_dim=128
        )
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=False,  # native s4/s8 HyenaND skips + s16 ViT-5 HHHA/HGHA/SPRINT -> HybridStemFPNNeck
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
            propagator_version=prop_ver,
            decoder_version=dec_ver,
            mask_encoder_version=enc_ver,
        )

    if arch_name == "vid_vit5_s8_sprint_attnres_128m":
        # Wave-25 Arch #44: Spatial-Only Block AttnRes (N=4, S=4) across 16-block D=768 SPRINT trunk (+12,288 params, +0B state)
        # Forward rope_orthogonal when P1 (wave25_rope_corr_fix) is stacked; safe standalone without P1.
        _extra_bb_kw: Dict[str, Any] = (
            {"rope_orthogonal": locals()["rope_orthogonal"]} if "rope_orthogonal" in locals() else {}
        )
        backbone = VideoViT5AttnResBackbone(
            stem_dims=(128, 256),
            dim=768,
            depth=16,
            num_heads=12,
            num_registers=4,
            block_pattern=("H_st", "G_st", "A_asym", "A_asym"),
            mlp_ratio=3.5,
            stem_mlp_ratio=4.0,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            stem_type="hyena",
            stage_depths=(2, 2),
            gdn_gate_rank=8,
            asym_kv_stride=2,
            attnres_num_blocks=4,
            **_extra_bb_kw,
        )
        neck = HybridStemFPNNeck(in_channels=(128, 256, 768), mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=False,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
            propagator_version="s8corr_memv3_16",
            decoder_version="ps4x_s8corr_unc_itercorr2",
            mask_encoder_version="comp_aware",
        )

    if arch_name in ("vid_vit5_s8_sprint_compic2_128m", "vid_vit5_s8_sprint_compic2_reentry_128m"):
        # Wave-25 Arch #45: `CompIC2` over `s8corr` (+58,614 params -> ~129.02M, +0 B carry state, 0.00e+00 Step-0!)
        # Wave-28 P1: `compic2_reentry` adds +364 zero-init re-entry wakeup params (+0 B carry, 0.00e+00 Step-0!)
        # Forward rope_orthogonal when P1 (wave25_rope_corr_fix) is stacked; safe standalone without P1.
        _extra_bb_kw: Dict[str, Any] = (
            {"rope_orthogonal": locals()["rope_orthogonal"]} if "rope_orthogonal" in locals() else {}
        )
        backbone = VideoViT5ConvStemBackbone(
            stem_dims=(128, 256),
            dim=768,
            depth=16,
            num_heads=12,
            num_registers=4,
            block_pattern=("H_st", "G_st", "A_asym", "A_asym"),
            mlp_ratio=3.5,
            stem_mlp_ratio=4.0,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            stem_type="hyena",
            stage_depths=(2, 2),
            gdn_gate_rank=8,
            asym_kv_stride=2,
            **_extra_bb_kw,
        )
        neck = HybridStemFPNNeck(in_channels=(128, 256, 768), mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=False,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
            propagator_version="s8corr_memv3_16",
            decoder_version=(
                "ps4x_compic2_reentry_unc_itercorr2"
                if arch_name == "vid_vit5_s8_sprint_compic2_reentry_128m"
                else "ps4x_compic2_unc_itercorr2"
            ),
            mask_encoder_version="comp_aware",
        )

    if arch_name in ("vid_vit5_convstem_hhha_128m", "vid_vit5_resformer_hhha_128m"):
        is_resformer = arch_name == "vid_vit5_resformer_hhha_128m"
        backbone = VideoViT5ConvStemBackbone(
            stem_dims=(96, 192),
            dim=768,
            depth=16,
            num_heads=12,
            num_registers=4,
            block_pattern=("H_st", "H_st", "H_st", "A_st"),
            mlp_ratio=3.083334,  # hidden=2368 (37x64) -> ~127.8M–128.0M exact!
            stem_mlp_ratio=3.0,
            window_t=window_t,
            fft_backend=fft_backend,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            use_resformer=is_resformer,
            film_pattern_indices=(2,) if is_resformer else (),
            film_hidden_dim=64,
            use_hyena_qk_norm=is_resformer,
            rope_orthogonal=rope_orthogonal,
        )
        neck = HybridStemFPNNeck(in_channels=(96, 192, 768), mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=False,  # returns [f4, f8, f16_iso] directly into HybridStemFPNNeck
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
        )

    if arch_name in (
        "vid_hhha_memv2_128m",
        "vid_hhha_corr16_128m",
        "vid_hgha_corr16_128m",
        "vid_hgha_mfcorr16_128m",
        "vid_hgha_discmf_128m",
        "vid_hgha_objptr_128m",
        "vid_hgha_memiou_128m",
        "vid_hgha_ps4_memv3_128m",
        "vid_hgha_s8corr_128m",
    ):
        spec_key = (
            "vid_hgha_trihybrid_128m"
            if arch_name in (
                "vid_hgha_corr16_128m",
                "vid_hgha_mfcorr16_128m",
                "vid_hgha_discmf_128m",
                "vid_hgha_objptr_128m",
                "vid_hgha_memiou_128m",
                "vid_hgha_ps4_memv3_128m",
                "vid_hgha_s8corr_128m",
            )
            else "vid_hhha_st_heavy_128m"
        )
        if arch_name == "vid_hhha_memv2_128m":
            prop_ver = "v2"
        elif arch_name == "vid_hgha_s8corr_128m":
            prop_ver = "s8corr_memv3_16"
        elif arch_name == "vid_hgha_ps4_memv3_128m":
            prop_ver = "memv3_16"
        elif arch_name == "vid_hgha_memiou_128m":
            prop_ver = "memiou16"
        elif arch_name == "vid_hgha_objptr_128m":
            prop_ver = "objptr16"
        elif arch_name == "vid_hgha_discmf_128m":
            prop_ver = "discmf16"
        elif arch_name == "vid_hgha_mfcorr16_128m":
            prop_ver = "mfcorr16"
        else:
            prop_ver = "corr16"
        if arch_name == "vid_hgha_s8corr_128m":
            dec_ver = "ps4x_s8corr_unc_itercorr2"
        elif arch_name == "vid_hgha_ps4_memv3_128m":
            dec_ver = "ps4x_unc_itercorr2"
        elif arch_name in ("vid_hgha_discmf_128m", "vid_hgha_objptr_128m", "vid_hgha_memiou_128m"):
            dec_ver = "unc_itercorr2"
        elif arch_name == "vid_hgha_mfcorr16_128m":
            dec_ver = "itercorr2"
        else:
            dec_ver = "v1"
        enc_ver = "comp_aware" if arch_name == "vid_hgha_s8corr_128m" else "shared"
        spec = _PYRAMID_SPECS[spec_key]
        backbone = VideoHybridPyramidBackbone(
            dims=spec["dims"],
            num_heads=spec["num_heads"],
            stage_patterns=spec["stage_patterns"],
            window_t=window_t,
            fft_backend=fft_backend,
            use_chunked_3d_fft=use_chunked_3d_fft,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            ref_hw=ref_hw,
            ref_t=ref_t,
            mlp_ratio=float(spec.get("mlp_ratio", 4.0)),
            use_swiglu=bool(spec.get("use_swiglu", False)),
            use_hyena_qk_norm=bool(spec.get("use_hyena_qk_norm", False)),
            rope_orthogonal=rope_orthogonal,
        )
        neck = SharedFPNNeck(in_channels=spec["dims"], mem_dim=256, p8_dim=256, p4_dim=128)
        return CausalVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            is_isotropic=False,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
            propagator_version=prop_ver,
            decoder_version=dec_ver,
            mask_encoder_version=enc_ver,
        )

    spec = _PYRAMID_SPECS[arch_name]
    backbone = VideoHybridPyramidBackbone(
        dims=spec["dims"],
        num_heads=spec["num_heads"],
        stage_patterns=spec["stage_patterns"],
        window_t=window_t,
        fft_backend=fft_backend,
        use_chunked_3d_fft=use_chunked_3d_fft,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        ref_hw=ref_hw,
        ref_t=ref_t,
        mlp_ratio=float(spec.get("mlp_ratio", 4.0)),
        use_swiglu=bool(spec.get("use_swiglu", False)),
        use_hyena_qk_norm=bool(spec.get("use_hyena_qk_norm", False)),
        rope_orthogonal=rope_orthogonal,
    )
    neck = SharedFPNNeck(in_channels=spec["dims"], mem_dim=256, p8_dim=256, p4_dim=128)
    if arch_name == "vid_hhaa_3d_native_128m":
        return Windowed3DVideoDistillVOS(
            arch_name=arch_name,
            backbone=backbone,
            neck=neck,
            mem_dim=256,
            p8_dim=256,
            p4_dim=128,
            max_recent_frames=max_recent_frames,
            mem_num_layers=mem_num_layers,
        )
    return CausalVideoDistillVOS(
        arch_name=arch_name,
        backbone=backbone,
        neck=neck,
        is_isotropic=False,
        mem_dim=256,
        p8_dim=256,
        p4_dim=128,
        max_recent_frames=max_recent_frames,
        mem_num_layers=mem_num_layers,
    )
