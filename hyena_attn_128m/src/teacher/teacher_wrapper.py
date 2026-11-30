"""Frozen open-world video segmentation teacher wrapper for VOS distillation.

Wraps Meta's `facebook/sam2.1-hiera-large` (`224.45M` params, `transformers.Sam2VideoModel`)
with a clean, vectorized, multi-clip/multi-object batched PyTorch video propagation engine:
  - Frozen `eval()` + `torch.no_grad()` + `bf16` (safe with student autograd & `torch.compile`)
  - Exact multi-scale dense backbone features at strides `1/4, 1/8, 1/16`:
      `feat_4`, `feat_8`, `feat_16` -> `[B, T, 256, H/s, W/s]` (`(C4, C8, C16) = (256, 256, 256)`)
  - True causal video memory propagation across `t = 0 .. T-1` conditioned strictly on
    prompt frames (`has_prompt[b, t, k] & valid_obj[b, k]`) — mathematically zero GT leakage
    on non-prompt frames and strict cross-clip batch independence.
  - Emits BOTH temporal memory-conditioned `1/16` features (`mem_feat_16` `[B, T, K, 256, H16, W16]`,
    `scene_mem_feat_16` `[B, T, 256, H16, W16]`) AND video-propagated per-object mask logits
    (`mask_logits` `[B, T, K, H, W]`, `mask_logits_4` `[B, T, K, H4, W4]`, Bayes-aggregated
    `logits` `[B, T, K+1, H, W]`, and `object_score_logits` `[B, T, K]`).
  - Fixes a Blackwell (`sm_120`, `cu132`) cuBLAS `CUBLAS_STATUS_INTERNAL_ERROR` triggered by
    HF `Sam2VideoTwoWayTransformer.forward` passing non-contiguous 4D BF16 `[M, 1, HW, C]`
    tensors to `nn.Linear` when batching `M >= 3` objects.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Sam2VideoModel
from transformers.models.sam2_video.modeling_sam2_video import NO_OBJ_SCORE, get_1d_sine_pe

from src.security import is_hf_offline_enforced, resolve_pinned_hf_revision

DEFAULT_TEACHER_REPO = "facebook/sam2.1-hiera-large"
TEACHER_FEATURE_DIMS: Tuple[int, int, int] = (256, 256, 256)  # (C4, C8, C16)
NEG_INF_LOGIT = -1e4


def soft_aggregate_logits(
    obj_logits: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
    seen_objects: Optional[torch.Tensor] = None,
    neg_fill: float = NEG_INF_LOGIT,
) -> torch.Tensor:
    """Exact log-space Bayes soft-aggregation: `[..., K, H, W] -> [..., K+1, H, W]`.

    Matches `/home/catid/edge_video/src/models/base_vos.py:soft_aggregate_logits`:
    background channel 0 is `0.0`, foreground channels `1..K` are per-object log-odds
    (masked to finite `neg_fill` for invalid/unseen object slots).
    """
    masked = obj_logits
    active: Optional[torch.Tensor] = None

    if valid_objects is not None:
        v = valid_objects.to(dtype=torch.bool, device=obj_logits.device)
        while v.ndim < obj_logits.ndim - 2:
            v = v.unsqueeze(1)
        active = v

    if seen_objects is not None:
        s = seen_objects.to(dtype=torch.bool, device=obj_logits.device)
        while s.ndim < obj_logits.ndim - 2:
            s = s.unsqueeze(1)
        active = s if active is None else (active & s)

    if active is not None:
        masked = torch.where(active.unsqueeze(-1).unsqueeze(-1), masked, torch.full_like(masked, neg_fill))

    bg_zeros = torch.zeros_like(masked[..., :1, :, :])
    return torch.cat([bg_zeros, masked], dim=-3)


def _validate_teacher_hw(teacher_hw: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if teacher_hw is None:
        return None
    if len(teacher_hw) != 2:
        raise ValueError(f"teacher_hw must be a 2-tuple (H, W) or None, got {teacher_hw!r}")
    ht, wt = int(teacher_hw[0]), int(teacher_hw[1])
    if ht < 64 or wt < 64 or (ht % 32) != 0 or (wt % 32) != 0:
        raise ValueError(
            f"SAM 2.1 Hiera-Large requires teacher_hw=(H, W) with H, W >= 64 and divisible by 32 "
            f"(due to stage-0 8x8 window_embed tiling at stride 4), got {(ht, wt)}"
        )
    return (ht, wt)


def _resolve_default_feat_sizes(h: int, w: int) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    return (
        (max(h // 4, 1), max(w // 4, 1)),
        (max(h // 8, 1), max(w // 8, 1)),
        (max(h // 16, 1), max(w // 16, 1)),
    )


def _resize_4d(x: torch.Tensor, size_hw: Tuple[int, int], antialias: bool = False) -> torch.Tensor:
    if (x.shape[-2], x.shape[-1]) == size_hw:
        return x
    out = F.interpolate(
        x.float(),
        size=size_hw,
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    )
    return out.to(dtype=x.dtype)


class _VisionNeckNoPE(nn.Module):
    """Exact SAM 2.1 VisionNeck FPN computation without inline BF16 sine-PE generation.

    Decoupling the constant sine positional encoding (computed once in FP32 and cached)
    avoids a Triton/TorchInductor BF16 `libdevice.isinf(bfloat16)` compilation error in
    `Sam2SinePositionEmbedding.build_sine_position_embedding` under `torch.compile`.
    """

    def __init__(self, neck: nn.Module, num_feature_levels: int) -> None:
        super().__init__()
        self.convs = neck.convs
        self.fpn_top_down_levels = tuple(neck.fpn_top_down_levels)
        self.num_feature_levels = int(num_feature_levels)

    def forward(
        self, intermediate_hidden_states: Tuple[torch.Tensor, ...]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fpn_hidden_states: List[torch.Tensor] = []
        n = len(self.convs) - 1
        prev_features: Optional[torch.Tensor] = None
        for i in range(n, -1, -1):
            lateral = intermediate_hidden_states[i].permute(0, 3, 1, 2)
            conv = self.convs[n - i]
            lateral = conv(lateral.to(conv.weight.dtype))
            if i not in self.fpn_top_down_levels or i == n:
                prev_features = lateral
            else:
                assert prev_features is not None
                top_down = F.interpolate(
                    prev_features.to(dtype=torch.float32),
                    scale_factor=2.0,
                    mode="nearest",
                ).to(lateral.dtype)
                prev_features = lateral + top_down
            fpn_hidden_states.append(prev_features)

        selected = fpn_hidden_states[-self.num_feature_levels :][::-1]
        return selected[0], selected[1], selected[2]


class _VisionFPNRunner(nn.Module):
    """Compilable thin wrapper around SAM 2.1 vision backbone + FPN neck + s0/s1 projections."""

    def __init__(self, sam2_model: Sam2VideoModel) -> None:
        super().__init__()
        self.backbone = sam2_model.vision_encoder.backbone
        self.neck_no_pe = _VisionNeckNoPE(
            sam2_model.vision_encoder.neck, sam2_model.vision_encoder.num_feature_levels
        )
        self.conv_s0 = sam2_model.mask_decoder.conv_s0
        self.conv_s1 = sam2_model.mask_decoder.conv_s1

    def forward(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        backbone_out = self.backbone(pixel_values)
        fpn_4, fpn_8, fpn_16 = self.neck_no_pe(backbone_out.intermediate_hidden_states)
        s0 = self.conv_s0(fpn_4)
        s1 = self.conv_s1(fpn_8)
        return fpn_4, fpn_8, fpn_16, s0, s1


class _VisionFeaturesOnlyRunner(nn.Module):
    """Compilable thin wrapper returning only `(fpn_4, fpn_8, fpn_16)` for feature-only mode."""

    def __init__(self, sam2_model: Sam2VideoModel) -> None:
        super().__init__()
        self.backbone = sam2_model.vision_encoder.backbone
        self.neck_no_pe = _VisionNeckNoPE(
            sam2_model.vision_encoder.neck, sam2_model.vision_encoder.num_feature_levels
        )

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        backbone_out = self.backbone(pixel_values)
        return self.neck_no_pe(backbone_out.intermediate_hidden_states)


class _VisionFeaturesWithS8Runner(nn.Module):
    """Compilable thin wrapper returning `(fpn_4, fpn_8, fpn_16, s1)` with zero extra backbone FLOPs.

    `s1 = conv_s1(fpn_8)` is SAM 2.1's 64-channel 1/8 high-res mask-decoder projection (`1x1` conv).
    """

    def __init__(self, sam2_model: Sam2VideoModel) -> None:
        super().__init__()
        self.backbone = sam2_model.vision_encoder.backbone
        self.neck_no_pe = _VisionNeckNoPE(
            sam2_model.vision_encoder.neck, sam2_model.vision_encoder.num_feature_levels
        )
        self.conv_s1 = sam2_model.mask_decoder.conv_s1

    def forward(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        backbone_out = self.backbone(pixel_values)
        fpn_4, fpn_8, fpn_16 = self.neck_no_pe(backbone_out.intermediate_hidden_states)
        s1 = self.conv_s1(fpn_8)
        return fpn_4, fpn_8, fpn_16, s1


class _MemoryEncoderNoPE(nn.Module):
    """Compilable SAM 2.1 MemoryEncoder without inline BF16 sine-PE generation."""

    def __init__(self, memory_encoder: nn.Module) -> None:
        super().__init__()
        self.mask_downsampler = memory_encoder.mask_downsampler
        self.feature_projection = memory_encoder.feature_projection
        self.memory_fuser = memory_encoder.memory_fuser
        self.projection = memory_encoder.projection

    def forward(self, vision_features: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        masks = self.mask_downsampler(masks)
        vision_features = self.feature_projection(vision_features) + masks
        vision_features = self.memory_fuser(vision_features)
        return self.projection(vision_features)


class Sam2VideoTeacher(nn.Module):
    """Frozen `facebook/sam2.1-hiera-large` open-world video segmentation teacher.

    Input contract matches `/home/catid/edge_video/src/data/vos_dataset.py`:
      - `images`: `[B, T, 3, H, W]` ImageNet-normalized (`mean=(0.485,0.456,0.406)`,
        `std=(0.229,0.224,0.225)` — identical to `Sam2VideoVideoProcessor`).
      - `prompt_masks`: `[B, T, K, H, W]` float binary masks `{0, 1}`.
      - `has_prompt`: `[B, T, K]` bool indicating prompt frames.
      - `valid_obj`: `[B, K]` bool indicating valid (non-padded) object slots.

    Output contract:
      - `feat_4`: `[B, T, 256, H4, W4]` — Hiera-Large FPN `1/4` dense features
      - `feat_8`: `[B, T, 256, H8, W8]` — Hiera-Large FPN `1/8` dense features
      - `feat_16`: `[B, T, 256, H16, W16]` — Hiera-Large FPN `1/16` dense features (fused `1/32+1/16`)
      - `mem_feat_16`: `[B, T, K, 256, H16, W16]` — SAM 2.1 temporal memory-conditioned `1/16` features
      - `scene_mem_feat_16`: `[B, T, 256, H16, W16]` — mean of active `mem_feat_16` over seen objects
        (falls back to `feat_16` where no object is seen)
      - `mask_logits_4`: `[B, T, K, H4, W4]` — per-object video-propagated logits at `1/4` res
      - `mask_logits`: `[B, T, K, H, W]` — per-object video-propagated logits at input `(H, W)`
      - `logits`: `[B, T, K+1, H, W]` — Bayes soft-aggregated `[bg=0, obj_1, ..., obj_K]` logits
      - `object_score_logits`: `[B, T, K]` — SAM 2.1 object visibility/occlusion score logits
      - `seen_objects`: `[B, T, K]` bool — True on and after an object's prompt frame
      - `supervise_objects`: `[B, T, K]` bool — `seen_objects & (~has_prompt)` (strict non-prompt mask)
    """

    feature_dims: Tuple[int, int, int] = TEACHER_FEATURE_DIMS
    mem_feature_dim: int = 256
    s8_feature_dim: int = 64

    def __init__(
        self,
        model_id: str = DEFAULT_TEACHER_REPO,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        teacher_hw: Optional[Tuple[int, int]] = (1024, 1024),
        non_overlap_masks: bool = True,
        logit_clamp: Optional[float] = 30.0,
        vision_chunk_size: int = 32,
        compile_mode: Optional[str] = None,
        compile_full_video_modules: bool = False,
        local_files_only: bool = True,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        use_safetensors: bool = True,
        use_streaming_ptr_scale: bool = False,
        return_high_res_s8: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id)
        self.teacher_device = torch.device(device)
        self.teacher_dtype = dtype
        self.teacher_hw = _validate_teacher_hw(teacher_hw)
        self.non_overlap_masks = bool(non_overlap_masks)
        self.logit_clamp = float(logit_clamp) if logit_clamp is not None else None
        self.vision_chunk_size = max(int(vision_chunk_size), 1)
        self.compile_mode = compile_mode
        self.compile_full_video_modules = bool(compile_full_video_modules)
        self.use_streaming_ptr_scale = bool(use_streaming_ptr_scale)
        self.return_high_res_s8 = bool(return_high_res_s8)

        resolved_revision = resolve_pinned_hf_revision(self.model_id, revision=revision)
        self.revision = resolved_revision
        eff_local_only = bool(local_files_only or is_hf_offline_enforced())

        load_kwargs: Dict[str, Any] = {
            "dtype": dtype,
            "local_files_only": eff_local_only,
            "trust_remote_code": False,
            "use_safetensors": bool(use_safetensors),
        }
        if resolved_revision is not None:
            load_kwargs["revision"] = resolved_revision
        if cache_dir is not None:
            # Handle callers passing HF_HOME (which stores repos in `<HF_HOME>/hub/models--*`)
            # as well as direct HF_HUB_CACHE directories containing `models--*`.
            cpath = Path(cache_dir)
            if (cpath / "hub").is_dir() and not any(cpath.glob("models--*")):
                cpath = cpath / "hub"
            load_kwargs["cache_dir"] = str(cpath)

        try:
            self.model = Sam2VideoModel.from_pretrained(self.model_id, **load_kwargs)
        except TypeError:
            # Backward-compatibility with transformers versions expecting torch_dtype
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self.model = Sam2VideoModel.from_pretrained(self.model_id, **load_kwargs)

        self.model.to(device=self.teacher_device, dtype=self.teacher_dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.hidden_dim: int = int(self.model.hidden_dim)
        self.mem_dim: int = int(self.model.mem_dim)
        self.s8_feature_dim: int = int(self.model.mask_decoder.conv_s1.out_channels)
        self.num_maskmem: int = int(self.model.num_maskmem)
        self.max_object_pointers: int = int(self.model.config.max_object_pointers_in_encoder)
        self._multimask_for_tracking: bool = bool(
            self.model.config.multimask_output_in_sam
            and self.model.config.multimask_output_for_tracking
            and (self.model.config.multimask_min_pt_num <= 0 <= self.model.config.multimask_max_pt_num)
        )

        # Cached spatial positional embeddings & axial RoPE tables keyed by (fh, fw, device, dtype)
        self._img_pe_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}
        self._rope_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._fpn_pos16_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}
        self._mem_pos_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

        # Vision & memory runners (eager by default; optionally compiled via torch.compile)
        self._vision_fpn_runner: nn.Module = _VisionFPNRunner(self.model)
        self._vision_feat_only_runner: nn.Module = _VisionFeaturesOnlyRunner(self.model)
        self._vision_feat_with_s8_runner: nn.Module = _VisionFeaturesWithS8Runner(self.model)
        self._memory_encoder_fn: Any = _MemoryEncoderNoPE(self.model.memory_encoder)

        if compile_mode is not None:
            self.compile_teacher(mode=compile_mode, compile_video_modules=compile_full_video_modules)

    def train(self, mode: bool = True) -> "Sam2VideoTeacher":
        """Keep the frozen teacher permanently in eval() mode even if parent module calls .train()."""
        super().train(False)
        self.model.eval()
        return self

    def _apply(self, fn):
        ret = super()._apply(fn)
        if hasattr(self, "model") and hasattr(self.model, "no_memory_embedding"):
            self.teacher_device = self.model.no_memory_embedding.device
            self.teacher_dtype = self.model.no_memory_embedding.dtype
        return ret

    def compile_teacher(
        self,
        mode: str = "default",
        *,
        compile_video_modules: bool = False,
        dynamic: bool = False,
    ) -> None:
        """Compile the frozen vision encoder (and optionally memory encoder) with `torch.compile`.

        Compiling `vision_encoder` eliminates dead-code matmul/softmax kernels in transformers 5.24
        `Sam2MultiScaleAttention` and fuses LayerNorm/GELU/window ops with zero recompiles on
        fixed-shape training clips `[B, T, 3, H, W]`.
        """
        self.compile_mode = mode
        self._vision_fpn_runner = torch.compile(
            _VisionFPNRunner(self.model), mode=mode, dynamic=dynamic
        )
        self._vision_feat_only_runner = torch.compile(
            _VisionFeaturesOnlyRunner(self.model), mode=mode, dynamic=dynamic
        )
        self._vision_feat_with_s8_runner = torch.compile(
            _VisionFeaturesWithS8Runner(self.model), mode=mode, dynamic=dynamic
        )
        if compile_video_modules:
            self._memory_encoder_fn = torch.compile(
                _MemoryEncoderNoPE(self.model.memory_encoder), mode=mode, dynamic=True
            )

    def _resolve_teacher_hw(self, h: int, w: int) -> Tuple[int, int]:
        if self.teacher_hw is not None:
            return self.teacher_hw
        if (h % 32) != 0 or (w % 32) != 0 or h < 64 or w < 64:
            raise ValueError(
                f"teacher_hw=None requires input (H, W) >= 64 and divisible by 32, got {(h, w)}. "
                "Set an explicit teacher_hw (e.g., (1024, 1024) or (512, 512)) for arbitrary input sizes."
            )
        return (h, w)

    def _effective_vision_chunk_size(self, ht: int, wt: int) -> int:
        """Cap vision frame chunk size so stage-0/1 windowed SDPA batch stays strictly <= 65,535.

        Hiera-Large stage 0 (stride 4, window 8) and stage 1 (stride 8, window 4) each create
        `(ht // 32) * (wt // 32)` windows per frame (1,024 at 1024x1024). Launching >= 65,536
        window batches in one SDPA kernel exceeds CUDA `gridDim` (65,535) and raises
        `cudaErrorInvalidValue`. Capping total windows <= 32,768 (32 frames at 1024x1024)
        prevents overflow while keeping GPU utilization saturated and VRAM bounded.
        """
        windows_per_frame = max((ht // 32) * (wt // 32), 1)
        safe_max = max(1, 32768 // windows_per_frame)
        return min(self.vision_chunk_size, safe_max)

    def _get_image_wide_pos_emb(
        self, feat_hw: Tuple[int, int], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (feat_hw[0], feat_hw[1], str(device), dtype)
        cached = self._img_pe_cache.get(key)
        if cached is not None:
            return cached
        fh, fw = feat_hw
        grid = torch.ones((fh, fw), device=device, dtype=dtype)
        y_embed = (grid.cumsum(dim=0) - 0.5) / float(fh)
        x_embed = (grid.cumsum(dim=1) - 0.5) / float(fw)
        pe = self.model.shared_image_embedding(torch.stack([x_embed, y_embed], dim=-1))
        pe = pe.permute(2, 0, 1).unsqueeze(0).contiguous().to(dtype=dtype)
        self._img_pe_cache[key] = pe
        return pe

    def _get_rope_cos_sin(
        self, feat_hw: Tuple[int, int], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (feat_hw[0], feat_hw[1], str(device))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        fh, fw = feat_hw
        hpos, wpos = torch.meshgrid(
            torch.arange(fh, device=device), torch.arange(fw, device=device), indexing="ij"
        )
        pos_ids = torch.stack([wpos.flatten(), hpos.flatten()], dim=-1)
        dummy = torch.empty((1,), device=device, dtype=torch.float32)
        cos, sin = self.model.memory_attention.rotary_emb(dummy, pos_ids)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _get_fpn_pos16_flat(
        self, feat_hw: Tuple[int, int], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Cached `[HW, 1, 256]` FPN level-2 sine PE computed in FP32 and cast to `dtype`."""
        key = (feat_hw[0], feat_hw[1], str(device), dtype)
        cached = self._fpn_pos16_cache.get(key)
        if cached is not None:
            return cached
        fh, fw = feat_hw
        pe = self.model.vision_encoder.neck.position_encoding(
            torch.Size([1, self.hidden_dim, fh, fw]), device, torch.float32
        ).to(dtype=dtype)
        pe_flat = pe.flatten(2).permute(2, 0, 1).contiguous()  # [HW, 1, 256]
        self._fpn_pos16_cache[key] = pe_flat
        return pe_flat

    def _get_mem_pos_flat(
        self, feat_hw: Tuple[int, int], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Cached `[HW, 1, 64]` MemoryEncoder sine PE computed in FP32 and cast to `dtype`."""
        key = (feat_hw[0], feat_hw[1], str(device), dtype)
        cached = self._mem_pos_cache.get(key)
        if cached is not None:
            return cached
        fh, fw = feat_hw
        pe = self.model.memory_encoder.position_encoding(
            torch.Size([1, self.mem_dim, fh, fw]), device, torch.float32
        ).to(dtype=dtype)
        pe_flat = pe.flatten(2).permute(2, 0, 1).contiguous()  # [HW, 1, 64]
        self._mem_pos_cache[key] = pe_flat
        return pe_flat

    def _run_memory_attention_batched(
        self,
        curr_feat: torch.Tensor,
        curr_pos: torch.Tensor,
        memory: torch.Tensor,
        mem_pos: torch.Tensor,
        num_obj_ptr_tokens: int,
        feat_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Run SAM 2.1 4-layer 2D-RoPE MemoryAttention in contiguous batched layout.

        Args:
            curr_feat: `[HW, M, 256]`
            curr_pos: `[HW, M, 256]`
            memory: `[L_mem, M, 64]`
            mem_pos: `[L_mem, M, 64]`
            num_obj_ptr_tokens: Number of trailing object pointer tokens excluded from 2D RoPE.
            feat_hw: `(fh, fw)` = `(H_t // 16, W_t // 16)`.

        Returns:
            Memory-conditioned `1/16` features `[M, 256, fh, fw]`.
        """
        ma = self.model.memory_attention
        output = (curr_feat + 0.1 * curr_pos).transpose(0, 1).contiguous()  # [M, HW, 256]
        mem_b = memory.transpose(0, 1).contiguous().unsqueeze(1)            # [M, 1, L_mem, 64]
        mem_pos_b = mem_pos.transpose(0, 1).contiguous().unsqueeze(1)
        rope_pe = self._get_rope_cos_sin(feat_hw, output.device)

        for layer in ma.layers:
            output = layer(
                queries=output.unsqueeze(1) if output.ndim == 3 else output,
                keys=mem_b,
                key_point_embedding=mem_pos_b,
                rope_position_embeddings=rope_pe,
                num_k_exclude_rope=num_obj_ptr_tokens,
            )
        normed = ma.layer_norm(output)
        return (
            normed.squeeze(1)
            .transpose(1, 2)
            .contiguous()
            .reshape(-1, self.hidden_dim, feat_hw[0], feat_hw[1])
        )

    def _run_mask_decoder_batched(
        self,
        pix_feat: torch.Tensor,
        high_res_feats: Tuple[torch.Tensor, torch.Tensor],
        *,
        input_masks: Optional[torch.Tensor] = None,
        multimask_output: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run SAM 2.1 PromptEncoder + TwoWayMaskDecoder in contiguous Blackwell-safe layout.

        Args:
            pix_feat: `[M, 256, fh, fw]`
            high_res_feats: `(s0 [M, 32, 4*fh, 4*fw], s1 [M, 64, 2*fh, 2*fw])`
            input_masks: Optional downsampled prompt masks `[M, 1, 4*fh, 4*fw]`
            multimask_output: Whether to predict 3 masks and select highest IoU (SAM 2.1 default).

        Returns:
            Tuple of:
              - `low_res_masks`: `[M, 1, 4*fh, 4*fw]` (with exact SAM 2.1 `NO_OBJ_SCORE` occlusion gating)
              - `obj_ptr`: `[M, 256]` (occlusion-gated object pointer)
              - `object_score_logits`: `[M, 1]`
        """
        m_size, c_dim, fh, fw = pix_feat.shape
        dev = pix_feat.device
        dt = pix_feat.dtype

        img_pe = self._get_image_wide_pos_emb((fh, fw), dev, dt).expand(m_size, -1, -1, -1).contiguous()
        input_points = torch.zeros((m_size, 1, 1, 2), dtype=dt, device=dev)
        input_labels = -torch.ones((m_size, 1, 1), dtype=torch.int32, device=dev)
        sparse_emb = self.model.prompt_encoder._embed_points(input_points, input_labels, pad=True)

        if input_masks is not None:
            mask_sz = (fh * 4, fw * 4)
            if input_masks.shape[-2:] != mask_sz:
                input_masks = _resize_4d(input_masks, mask_sz, antialias=True)
            dense_emb = self.model.prompt_encoder.mask_embed(input_masks)
        else:
            dense_emb = self.model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                m_size, -1, fh, fw
            )

        # Explicit `.contiguous()` on `[M, 1, HW, C]` avoids Blackwell cuBLAS strided-batched
        # BF16 CUBLAS_STATUS_INTERNAL_ERROR when M >= 3!
        md = self.model.mask_decoder
        output_tokens = torch.cat(
            [md.obj_score_token.weight, md.iou_token.weight, md.mask_tokens.weight], dim=0
        )
        output_tokens = output_tokens.repeat(m_size, 1, 1, 1)
        tokens = torch.cat((output_tokens, sparse_emb), dim=2).to(md.iou_token.weight.dtype)

        img_emb = (pix_feat + dense_emb).flatten(2).transpose(1, 2).contiguous().unsqueeze(1)
        img_pe_flat = img_pe.flatten(2).transpose(1, 2).contiguous().unsqueeze(1)

        queries = tokens
        keys = img_emb
        for layer in md.transformer.layers:
            queries, keys, _ = layer(
                queries=queries,
                keys=keys,
                query_point_embedding=tokens,
                key_point_embedding=img_pe_flat,
                attention_similarity=None,
            )
        attn_out, _ = md.transformer.final_attn_token_to_image(
            query=queries + tokens, key=keys + img_pe_flat, value=keys
        )
        point_embeddings = md.transformer.layer_norm_final_attn(queries + attn_out)
        image_embeddings = keys

        iou_token_out = point_embeddings[:, :, 1, :]
        mask_tokens_out = point_embeddings[:, :, 2 : (2 + md.num_mask_tokens), :]

        image_embeddings = image_embeddings.transpose(2, 3).contiguous().view(m_size, c_dim, fh, fw)
        feat_s0, feat_s1 = high_res_feats
        upscaled = md.upscale_conv1(image_embeddings) + feat_s1
        upscaled = md.activation(md.upscale_layer_norm(upscaled))
        upscaled = md.activation(md.upscale_conv2(upscaled) + feat_s0)

        hyper_in = torch.stack(
            [md.output_hypernetworks_mlps[i](mask_tokens_out[:, :, i, :]) for i in range(md.num_mask_tokens)],
            dim=2,
        )
        _, uc, uh, uw = upscaled.shape
        low_res_multimasks = (hyper_in @ upscaled.view(m_size, 1, uc, uh * uw)).view(m_size, 1, -1, uh, uw)

        iou_pred = md.iou_prediction_head(iou_token_out)
        object_score_logits = md.pred_obj_score_head(point_embeddings[:, :, 0, :])

        if multimask_output:
            mask_slice = slice(1, None)
            low_res_multimasks = low_res_multimasks[:, :, mask_slice, :, :]
            iou_pred = iou_pred[:, :, mask_slice]
        elif md.dynamic_multimask_via_stability:
            mask_slice = slice(0, 1)
            low_res_multimasks, iou_pred = md._dynamic_multimask_via_stability(low_res_multimasks, iou_pred)
        else:
            mask_slice = slice(0, 1)
            low_res_multimasks = low_res_multimasks[:, :, mask_slice, :, :]
            iou_pred = iou_pred[:, :, mask_slice]
        sam_output_tokens = mask_tokens_out[:, :, mask_slice]

        is_obj_appearing = object_score_logits > 0  # [M, 1, 1]
        low_res_multimasks = torch.where(
            is_obj_appearing[:, :, :, None, None], low_res_multimasks, NO_OBJ_SCORE
        )
        if multimask_output:
            best_iou_inds = torch.argmax(iou_pred[:, 0], dim=-1)
            b_idx = torch.arange(m_size, device=dev)
            low_res_masks = low_res_multimasks[b_idx, 0, best_iou_inds].unsqueeze(1)
            sam_token = sam_output_tokens[b_idx, 0, best_iou_inds]
        else:
            low_res_masks = low_res_multimasks[:, 0, 0:1]
            sam_token = sam_output_tokens[:, 0, 0]

        obj_ptr = self.model.object_pointer_proj(sam_token)
        lam = is_obj_appearing[:, 0].to(obj_ptr.dtype)
        obj_ptr = lam * obj_ptr + (1.0 - lam) * self.model.no_object_pointer
        return low_res_masks, obj_ptr, object_score_logits[:, 0]

    def _encode_memory_batched(
        self,
        f16_bchw: torch.Tensor,
        high_res_masks: torch.Tensor,
        obj_score_logits: torch.Tensor,
        is_prompt_bool: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `[M, 256, fh, fw]` visual features + `[M, 1, H_t, W_t]` masks into memory."""
        mask_for_mem = torch.where(
            is_prompt_bool[:, None, None, None],
            (high_res_masks > 0).to(high_res_masks.dtype),
            torch.sigmoid(high_res_masks),
        )
        mask_for_mem = (
            mask_for_mem * self.model.config.sigmoid_scale_for_mem_enc
            + self.model.config.sigmoid_bias_for_mem_enc
        )
        mem_feat = self._memory_encoder_fn(f16_bchw, mask_for_mem)
        if self.model.occlusion_spatial_embedding_parameter is not None:
            is_app = (obj_score_logits > 0).to(dtype=mem_feat.dtype)
            occ = self.model.occlusion_spatial_embedding_parameter[:, :, None, None].to(dtype=mem_feat.dtype)
            mem_feat = mem_feat + (1.0 - is_app[:, :, None, None]) * occ
        fh, fw = mem_feat.shape[-2], mem_feat.shape[-1]
        m_size = mem_feat.shape[0]
        mem_feat = mem_feat.to(dtype=high_res_masks.dtype).flatten(2).permute(2, 0, 1).contiguous()
        mem_pos = self._get_mem_pos_flat((fh, fw), mem_feat.device, high_res_masks.dtype).expand(-1, m_size, -1)
        return mem_feat, mem_pos

    @torch.no_grad()
    def extract_features(
        self,
        images: torch.Tensor,
        *,
        target_feat_sizes: Optional[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = None,
        return_high_res_s8: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Batched image-encoder multi-scale feature extraction (`[B*T]` frames in one shot).

        Args:
            images: `[B, T, 3, H, W]` (or `[N, 3, H, W]`) ImageNet-normalized tensor.
            target_feat_sizes: Optional exact `((H4, W4), (H8, W8), (H16, W16))` sizes.
            return_high_res_s8: If True (or `self.return_high_res_s8` is True), also emit
                `"high_res_s8"` (`conv_s1(fpn_8)`, `[B, T, 64, H8, W8]`) with zero extra
                vision backbone FLOPs. Defaults to `None` (uses `self.return_high_res_s8`,
                which defaults to `False` for 100% backward-compatible dict keys).

        Returns:
            Dict `{feat_4, feat_8, feat_16}` (plus optional `high_res_s8`) with shapes
            `[B, T, C, Hs, Ws]` (or `[N, C, Hs, Ws]` if 4D input was given).
        """
        is_4d = images.ndim == 4
        if is_4d:
            images_5d = images.unsqueeze(1)
        elif images.ndim == 5:
            images_5d = images
        else:
            raise ValueError(f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W] images, got shape {tuple(images.shape)}")

        b, t, c, h, w = images_5d.shape
        if c != 3:
            raise ValueError(f"Expected 3 RGB channels, got {c}")
        ht, wt = self._resolve_teacher_hw(h, w)
        sz4, sz8, sz16 = target_feat_sizes or _resolve_default_feat_sizes(h, w)
        emit_s8 = self.return_high_res_s8 if return_high_res_s8 is None else bool(return_high_res_s8)

        x_all = images_5d.reshape(b * t, 3, h, w)
        f4_chunks: List[torch.Tensor] = []
        f8_chunks: List[torch.Tensor] = []
        f16_chunks: List[torch.Tensor] = []
        s8_chunks: List[torch.Tensor] = []
        chunk_sz = self._effective_vision_chunk_size(ht, wt)

        for start in range(0, b * t, chunk_sz):
            x_c = x_all[start : start + chunk_sz].to(
                device=self.teacher_device, dtype=self.teacher_dtype, non_blocking=True
            )
            if (h, w) != (ht, wt):
                x_c = _resize_4d(x_c, (ht, wt), antialias=False)
            if emit_s8:
                fpn_4, fpn_8, fpn_16, s1 = self._vision_feat_with_s8_runner(x_c)
                s8_chunks.append(_resize_4d(s1, sz8))
            else:
                fpn_4, fpn_8, fpn_16 = self._vision_feat_only_runner(x_c)
            f4_chunks.append(_resize_4d(fpn_4, sz4))
            f8_chunks.append(_resize_4d(fpn_8, sz8))
            f16_chunks.append(_resize_4d(fpn_16, sz16))

        feat_4 = torch.cat(f4_chunks, dim=0)
        feat_8 = torch.cat(f8_chunks, dim=0)
        feat_16 = torch.cat(f16_chunks, dim=0)

        if not is_4d:
            feat_4 = feat_4.view(b, t, self.hidden_dim, sz4[0], sz4[1])
            feat_8 = feat_8.view(b, t, self.hidden_dim, sz8[0], sz8[1])
            feat_16 = feat_16.view(b, t, self.hidden_dim, sz16[0], sz16[1])

        out: Dict[str, torch.Tensor] = {"feat_4": feat_4, "feat_8": feat_8, "feat_16": feat_16}
        if emit_s8:
            high_res_s8 = torch.cat(s8_chunks, dim=0)
            if not is_4d:
                high_res_s8 = high_res_s8.view(b, t, self.s8_feature_dim, sz8[0], sz8[1])
            out["high_res_s8"] = high_res_s8
        return out

    forward_features_only = extract_features

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_obj: Optional[torch.Tensor] = None,
        *,
        return_features: bool = True,
        return_full_res_logits: bool = True,
        return_mem_features: bool = True,
        target_feat_sizes: Optional[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = None,
        valid_objects: Optional[torch.Tensor] = None,
        return_high_res_s8: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run full open-world video segmentation propagation + multi-scale feature extraction.

        Guarantees:
          - Strict causal propagation conditioned ONLY on frames where `has_prompt[b, t, k] & valid_obj[b, k]`
            is True (non-prompt entries in `prompt_masks` are NEVER read -> zero GT leakage!).
          - Strict batch independence across `b in 0..B-1` (non-overlap suppression is strictly per-clip!).
          - Zero GPU->CPU sync stalls inside the temporal rollout loop.
        """
        if valid_obj is not None and valid_objects is not None:
            raise ValueError("Pass only one of `valid_obj` or `valid_objects`, not both.")
        valid_mask = valid_obj if valid_obj is not None else valid_objects

        if images.ndim != 5:
            raise ValueError(f"images must have shape [B, T, 3, H, W], got {tuple(images.shape)}")
        b, t, c, h, w = images.shape
        if c != 3:
            raise ValueError(f"images must have 3 RGB channels, got {c}")
        if prompt_masks.ndim != 5 or prompt_masks.shape[:2] != (b, t) or prompt_masks.shape[3:] != (h, w):
            raise ValueError(
                f"prompt_masks must have shape [B, T, K, H, W] matching images {(b, t, h, w)}, "
                f"got {tuple(prompt_masks.shape)}"
            )
        k = int(prompt_masks.shape[2])
        if has_prompt.shape != (b, t, k):
            raise ValueError(f"has_prompt must have shape {(b, t, k)}, got {tuple(has_prompt.shape)}")

        dev = self.teacher_device
        dt = self.teacher_dtype
        ht, wt = self._resolve_teacher_hw(h, w)
        fh, fw = ht // 16, wt // 16
        sz4, sz8, sz16 = target_feat_sizes or _resolve_default_feat_sizes(h, w)

        if valid_mask is None:
            valid_t = torch.ones((b, k), dtype=torch.bool, device=dev)
        else:
            if valid_mask.shape != (b, k):
                raise ValueError(f"valid_obj must have shape {(b, k)}, got {tuple(valid_mask.shape)}")
            valid_t = valid_mask.to(device=dev, dtype=torch.bool)

        has_prompt_t = has_prompt.to(device=dev, dtype=torch.bool) & valid_t[:, None, :]

        # Single upfront CPU transfer of tiny boolean control masks -> zero GPU->CPU syncs in loop!
        has_prompt_np = has_prompt_t.detach().cpu().numpy()  # [B, T, K]
        valid_np = valid_t.detach().cpu().numpy()            # [B, K]

        # 1. Batched Vision Encoder over all B*T frames (chunked to bound VRAM on long eval videos)
        x_all = images.reshape(b * t, 3, h, w)
        s0_chunks: List[torch.Tensor] = []
        s1_chunks: List[torch.Tensor] = []
        f16_chunks: List[torch.Tensor] = []
        out_f4_chunks: List[torch.Tensor] = []
        out_f8_chunks: List[torch.Tensor] = []
        out_f16_chunks: List[torch.Tensor] = []
        chunk_sz = self._effective_vision_chunk_size(ht, wt)

        for start in range(0, b * t, chunk_sz):
            x_c = x_all[start : start + chunk_sz].to(device=dev, dtype=dt, non_blocking=True)
            if (h, w) != (ht, wt):
                x_c = _resize_4d(x_c, (ht, wt), antialias=False)
            fpn_4, fpn_8, fpn_16, s0, s1 = self._vision_fpn_runner(x_c)
            s0_chunks.append(s0)
            s1_chunks.append(s1)
            f16_chunks.append(fpn_16)
            if return_features:
                out_f4_chunks.append(_resize_4d(fpn_4, sz4))
                out_f8_chunks.append(_resize_4d(fpn_8, sz8))
                out_f16_chunks.append(_resize_4d(fpn_16, sz16))

        s0_bt = torch.cat(s0_chunks, dim=0).view(b, t, -1, ht // 4, wt // 4)
        s1_bt = torch.cat(s1_chunks, dim=0).view(b, t, -1, ht // 8, wt // 8)
        f16_bt = torch.cat(f16_chunks, dim=0).view(b, t, self.hidden_dim, fh, fw)
        pos16_flat_1 = self._get_fpn_pos16_flat((fh, fw), dev, dt)  # [HW, 1, 256]

        # 2. Vectorized Causal Video Memory Propagation across N = B * K tracks
        n_tracks = b * k
        cond_mem: List[Dict[int, Dict[str, torch.Tensor]]] = [{} for _ in range(n_tracks)]
        non_cond_mem: List[Dict[int, Dict[str, torch.Tensor]]] = [{} for _ in range(n_tracks)]
        ever_prompted = [False] * n_tracks

        out_low_res = torch.full((b, t, k, ht // 4, wt // 4), NEG_INF_LOGIT, device=dev, dtype=dt)
        out_obj_scores = torch.full((b, t, k), -10.0, device=dev, dtype=dt)
        out_mem_feat_16 = (
            torch.zeros((b, t, k, self.hidden_dim, fh, fw), device=dev, dtype=dt)
            if return_mem_features
            else None
        )

        max_ptr = self.max_object_pointers if self.use_streaming_ptr_scale else min(t, self.max_object_pointers)
        max_td = float(max(max_ptr - 1, 1))
        num_ptr_splits = self.hidden_dim // self.mem_dim
        tpos_enc = self.model.memory_temporal_positional_encoding  # [num_maskmem, 1, 1, mem_dim]
        no_mem_emb_bchw = self.model.no_memory_embedding.view(1, self.hidden_dim, 1, 1)

        for t_idx in range(t):
            f16_t = f16_bt[:, t_idx]  # [B, 256, fh, fw]
            s0_t = s0_bt[:, t_idx]
            s1_t = s1_bt[:, t_idx]

            prompt_tracks: List[Tuple[int, int, int]] = []  # (n, b_i, k_i)
            track_tracks: List[Tuple[int, int, int]] = []
            for b_i in range(b):
                for k_i in range(k):
                    if not valid_np[b_i, k_i]:
                        continue
                    n_i = b_i * k + k_i
                    if has_prompt_np[b_i, t_idx, k_i]:
                        prompt_tracks.append((n_i, b_i, k_i))
                    elif ever_prompted[n_i]:
                        track_tracks.append((n_i, b_i, k_i))

            # Lists for single batched memory_encoder pass at end of frame t_idx
            mem_meta: List[Tuple[int, int, int, bool]] = []  # (n_i, b_i, k_i, is_cond)
            mem_hr_masks: List[torch.Tensor] = []
            mem_scores: List[torch.Tensor] = []

            # Branch A: Prompt / conditioning tracks on frame t_idx
            if prompt_tracks:
                m_p = len(prompt_tracks)
                b_idx_p = torch.tensor([x[1] for x in prompt_tracks], device=dev, dtype=torch.long)
                # Gather ONLY prompt masks for tracks with has_prompt == True!
                pm_list = [
                    prompt_masks[b_i, t_idx, k_i].to(device=dev, dtype=dt, non_blocking=True)
                    for (_, b_i, k_i) in prompt_tracks
                ]
                pm_b = torch.stack(pm_list, dim=0).unsqueeze(1)  # [M_p, 1, H, W]
                if (h, w) != (ht, wt):
                    pm_b = _resize_4d(pm_b, (ht, wt), antialias=True)

                hr_m = pm_b * 20.0 - 10.0
                lr_m = _resize_4d(hr_m, (ht // 4, wt // 4), antialias=True)

                f16_p = f16_t.index_select(0, b_idx_p).contiguous()
                s0_p = s0_t.index_select(0, b_idx_p).contiguous()
                s1_p = s1_t.index_select(0, b_idx_p).contiguous()

                _, obj_ptr, _ = self._run_mask_decoder_batched(
                    f16_p,
                    (s0_p, s1_p),
                    input_masks=self.model.mask_downsample(pm_b),
                    multimask_output=True,
                )
                is_app = (pm_b.flatten(1).float() > 0.0).any(dim=1, keepdim=True)
                lam = is_app.to(obj_ptr.dtype)
                obj_score = 20.0 * lam - 10.0
                obj_ptr = lam * obj_ptr + (1.0 - lam) * self.model.no_object_pointer

                if out_mem_feat_16 is not None:
                    cond_feat_p = f16_p + no_mem_emb_bchw

                for idx_i, (n_i, b_i, k_i) in enumerate(prompt_tracks):
                    out_low_res[b_i, t_idx, k_i] = lr_m[idx_i, 0]
                    out_obj_scores[b_i, t_idx, k_i] = obj_score[idx_i, 0]
                    if out_mem_feat_16 is not None:
                        out_mem_feat_16[b_i, t_idx, k_i] = cond_feat_p[idx_i]
                    ever_prompted[n_i] = True
                    cond_mem[n_i][t_idx] = {"object_pointer": obj_ptr[idx_i : idx_i + 1]}
                    mem_meta.append((n_i, b_i, k_i, True))
                    mem_hr_masks.append(hr_m[idx_i : idx_i + 1])
                    mem_scores.append(obj_score[idx_i : idx_i + 1])

            # Branch B: Causal temporal propagation on tracked non-prompt tracks
            if track_tracks:
                # Group by (num_spatial_memories, num_object_pointers) for exact zero-padding batching
                groups: Dict[Tuple[int, int], List[Tuple[int, int, int, List[torch.Tensor], List[torch.Tensor], List[int], List[torch.Tensor]]]] = {}
                for n_i, b_i, k_i in track_tracks:
                    mems: List[torch.Tensor] = []
                    mpos: List[torch.Tensor] = []
                    # Select closest conditioning frames (all when max_cond_frame_num == -1)
                    cond_dict = cond_mem[n_i]
                    for c_out in cond_dict.values():
                        mems.append(c_out["maskmem_features"])
                        mpos.append(c_out["maskmem_pos_enc"] + tpos_enc[-1])
                    for r_off in range(self.num_maskmem - 1, 0, -1):
                        prev_t = t_idx - r_off
                        prev_out = non_cond_mem[n_i].get(prev_t)
                        if prev_out is not None and "maskmem_features" in prev_out:
                            mems.append(prev_out["maskmem_features"])
                            mpos.append(prev_out["maskmem_pos_enc"] + tpos_enc[r_off - 1])

                    t_offs: List[int] = []
                    ptrs: List[torch.Tensor] = []
                    for ct, c_out in cond_dict.items():
                        if ct <= t_idx:
                            t_offs.append(t_idx - ct)
                            ptrs.append(c_out["object_pointer"])
                    for d_off in range(1, max_ptr):
                        ref_t = t_idx - d_off
                        if ref_t < 0:
                            break
                        nc = non_cond_mem[n_i].get(ref_t)
                        if nc is not None:
                            t_offs.append(d_off)
                            ptrs.append(nc["object_pointer"])

                    gkey = (len(mems), len(ptrs))
                    groups.setdefault(gkey, []).append((n_i, b_i, k_i, mems, mpos, t_offs, ptrs))

                for (_n_m, n_p), items in groups.items():
                    m_g = len(items)
                    b_idx_g = torch.tensor([it[1] for it in items], device=dev, dtype=torch.long)
                    f16_g = f16_t.index_select(0, b_idx_g)
                    s0_g = s0_t.index_select(0, b_idx_g).contiguous()
                    s1_g = s1_t.index_select(0, b_idx_g).contiguous()

                    curr_f_flat = f16_g.flatten(2).permute(2, 0, 1).contiguous()
                    curr_p_flat = pos16_flat_1.expand(-1, m_g, -1)

                    sp_mem = torch.cat([torch.cat(it[3], dim=0) for it in items], dim=1)  # [n_m*HW, M_g, 64]
                    sp_pos = torch.cat([torch.cat(it[4], dim=0) for it in items], dim=1)

                    num_ptr_tokens = 0
                    if n_p > 0:
                        # Vectorized temporal PE for all M_g tracks at once
                        t_offs_mat = torch.tensor(
                            [it[5] for it in items], device=dev, dtype=torch.float32
                        ) / max_td  # [M_g, n_p]
                        sine_pe = get_1d_sine_pe(t_offs_mat.reshape(-1), dim=self.hidden_dim).to(dt)
                        proj_pe = self.model.temporal_positional_encoding_projection_layer(sine_pe)
                        # [M_g, n_p, mem_dim] -> [n_p, M_g, mem_dim] -> repeat_interleave(num_ptr_splits)
                        ptr_pos = proj_pe.view(m_g, n_p, self.mem_dim).transpose(0, 1).contiguous()
                        ptr_pos = ptr_pos.repeat_interleave(num_ptr_splits, dim=0)

                        # Stack pointers: [n_p, M_g, 256] -> [n_p * num_ptr_splits, M_g, 64]
                        p_all = torch.stack(
                            [torch.cat(it[6], dim=0) for it in items], dim=1
                        )  # [n_p, M_g, 256]
                        ptr_mem = (
                            p_all.reshape(n_p, m_g, num_ptr_splits, self.mem_dim)
                            .permute(0, 2, 1, 3)
                            .flatten(0, 1)
                            .contiguous()
                        )
                        comb_mem = torch.cat([sp_mem, ptr_mem], dim=0).to(dt)
                        comb_pos = torch.cat([sp_pos, ptr_pos], dim=0).to(dt)
                        num_ptr_tokens = ptr_mem.shape[0]
                    else:
                        comb_mem = sp_mem.to(dt)
                        comb_pos = sp_pos.to(dt)

                    pix_mem = self._run_memory_attention_batched(
                        curr_f_flat, curr_p_flat, comb_mem, comb_pos, num_ptr_tokens, (fh, fw)
                    )
                    lr_m, obj_ptr, obj_score = self._run_mask_decoder_batched(
                        pix_mem,
                        (s0_g, s1_g),
                        input_masks=None,
                        multimask_output=self._multimask_for_tracking,
                    )
                    hr_m = _resize_4d(lr_m, (ht, wt), antialias=False)

                    for idx_i, it in enumerate(items):
                        n_i, b_i, k_i = it[0], it[1], it[2]
                        out_low_res[b_i, t_idx, k_i] = lr_m[idx_i, 0]
                        out_obj_scores[b_i, t_idx, k_i] = obj_score[idx_i, 0]
                        if out_mem_feat_16 is not None:
                            out_mem_feat_16[b_i, t_idx, k_i] = pix_mem[idx_i]
                        non_cond_mem[n_i][t_idx] = {"object_pointer": obj_ptr[idx_i : idx_i + 1]}
                        mem_meta.append((n_i, b_i, k_i, False))
                        mem_hr_masks.append(hr_m[idx_i : idx_i + 1])
                        mem_scores.append(obj_score[idx_i : idx_i + 1])

            # Step 2c: Batched memory encoding for t < T - 1 (skip on final frame!)
            if t_idx < t - 1 and mem_meta:
                hr_cat = torch.cat(mem_hr_masks, dim=0)  # [M_tot, 1, Ht, Wt]
                if self.non_overlap_masks and len(mem_meta) > 1:
                    # CRITICAL: Apply non-overlap strictly PER CLIP b_i (zero cross-batch leakage!)
                    by_clip: Dict[int, List[int]] = {}
                    for m_idx, (_, b_i, _, _) in enumerate(mem_meta):
                        by_clip.setdefault(b_i, []).append(m_idx)
                    for b_i, idxs in by_clip.items():
                        if len(idxs) <= 1:
                            continue
                        idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
                        sub = hr_cat.index_select(0, idx_t)  # [K_b, 1, Ht, Wt]
                        max_scores, max_idx = sub.max(dim=0, keepdim=True)
                        grid_k = torch.arange(len(idxs), device=dev).view(-1, 1, 1, 1)
                        keep_mask = (grid_k == max_idx) | (max_scores <= 0.0)
                        sub_suppressed = torch.where(keep_mask, sub, sub.clamp(max=-10.0))
                        hr_cat.index_copy_(0, idx_t, sub_suppressed)

                sc_cat = torch.cat(mem_scores, dim=0)
                pr_flag = torch.tensor([m[3] for m in mem_meta], device=dev, dtype=torch.bool)
                b_idx_m = torch.tensor([m[1] for m in mem_meta], device=dev, dtype=torch.long)
                f16_m = f16_t.index_select(0, b_idx_m).contiguous()

                mf_b, mp_b = self._encode_memory_batched(f16_m, hr_cat, sc_cat, pr_flag)
                for m_idx, (n_i, _, _, is_c) in enumerate(mem_meta):
                    store = cond_mem[n_i] if is_c else non_cond_mem[n_i]
                    store[t_idx]["maskmem_features"] = mf_b[:, m_idx : m_idx + 1]
                    store[t_idx]["maskmem_pos_enc"] = mp_b[:, m_idx : m_idx + 1]

                # Evict spatial memories older than num_maskmem to bound VRAM on long videos
                evict_t = t_idx - self.num_maskmem
                if evict_t >= 0:
                    for n_i in range(n_tracks):
                        if evict_t in non_cond_mem[n_i]:
                            non_cond_mem[n_i][evict_t].pop("maskmem_features", None)
                            non_cond_mem[n_i][evict_t].pop("maskmem_pos_enc", None)

        # 3. Assemble aligned student-resolution outputs
        seen_objects = (has_prompt_t.to(dtype=torch.int64).cumsum(dim=1) > 0) & valid_t[:, None, :]
        supervise_objects = seen_objects & (~has_prompt_t)

        # Clamp finite mask logits cleanly on seen slots (turns NO_OBJ_SCORE=-1024 -> -logit_clamp)
        # while keeping unseen/invalid slots at NEG_INF_LOGIT for Bayes soft-aggregation.
        if self.logit_clamp is not None:
            clamped_lr = out_low_res.clamp(-self.logit_clamp, self.logit_clamp)
            out_low_res_clean = torch.where(
                seen_objects[..., None, None],
                clamped_lr,
                torch.full_like(clamped_lr, NEG_INF_LOGIT),
            )
        else:
            out_low_res_clean = out_low_res

        mask_logits_4 = _resize_4d(out_low_res_clean.reshape(b * t * k, 1, ht // 4, wt // 4), sz4).view(
            b, t, k, sz4[0], sz4[1]
        )

        result: Dict[str, torch.Tensor] = {
            "mask_logits_4": mask_logits_4,
            "object_score_logits": out_obj_scores,
            "seen_objects": seen_objects,
            "supervise_objects": supervise_objects,
        }

        if return_full_res_logits:
            mask_logits = _resize_4d(out_low_res_clean.reshape(b * t * k, 1, ht // 4, wt // 4), (h, w)).view(
                b, t, k, h, w
            )
            agg_logits = soft_aggregate_logits(
                mask_logits, valid_objects=valid_t, seen_objects=seen_objects, neg_fill=NEG_INF_LOGIT
            )
            result["mask_logits"] = mask_logits
            result["logits"] = agg_logits

        if return_features:
            feat_4 = torch.cat(out_f4_chunks, dim=0).view(b, t, self.hidden_dim, sz4[0], sz4[1])
            feat_8 = torch.cat(out_f8_chunks, dim=0).view(b, t, self.hidden_dim, sz8[0], sz8[1])
            feat_16 = torch.cat(out_f16_chunks, dim=0).view(b, t, self.hidden_dim, sz16[0], sz16[1])
            result["feat_4"] = feat_4
            result["feat_8"] = feat_8
            result["feat_16"] = feat_16
            emit_s8 = self.return_high_res_s8 if return_high_res_s8 is None else bool(return_high_res_s8)
            if emit_s8:
                s8_aligned = _resize_4d(
                    s1_bt.reshape(b * t, self.s8_feature_dim, ht // 8, wt // 8), sz8
                ).view(b, t, self.s8_feature_dim, sz8[0], sz8[1])
                result["high_res_s8"] = s8_aligned

        if out_mem_feat_16 is not None:
            mem_feat_aligned = _resize_4d(
                out_mem_feat_16.reshape(b * t * k, self.hidden_dim, fh, fw), sz16
            ).view(b, t, k, self.hidden_dim, sz16[0], sz16[1])
            result["mem_feat_16"] = mem_feat_aligned

            # Scene-level temporal memory feature: average over active seen objects, fallback to feat_16
            seen_w = seen_objects.to(dtype=mem_feat_aligned.dtype)[:, :, :, None, None, None]  # [B,T,K,1,1,1]
            seen_cnt = seen_w.sum(dim=2)  # [B, T, 1, 1, 1]
            mem_avg = (mem_feat_aligned * seen_w).sum(dim=2) / seen_cnt.clamp_min(1.0)
            fallback_f16 = (
                result["feat_16"]
                if "feat_16" in result
                else _resize_4d(f16_bt.reshape(b * t, self.hidden_dim, fh, fw), sz16).view(
                    b, t, self.hidden_dim, sz16[0], sz16[1]
                )
            )
            result["scene_mem_feat_16"] = torch.where(seen_cnt > 0.5, mem_avg, fallback_f16)

        return result

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,  # unused; full causal video memory propagation across entire T
    ) -> torch.Tensor:
        """Full-video evaluator API matching `/home/catid/edge_video/src/eval_vos.py`.

        Returns multi-class Bayes logits `[B, T, K+1, H, W]`.
        """
        del window_size
        out = self.forward(
            images=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_obj=valid_objects,
            return_features=False,
            return_full_res_logits=True,
            return_mem_features=False,
        )
        return out["logits"]


def build_teacher(
    model_id: str = DEFAULT_TEACHER_REPO,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    teacher_hw: Optional[Tuple[int, int]] = (1024, 1024),
    non_overlap_masks: bool = True,
    logit_clamp: Optional[float] = 30.0,
    vision_chunk_size: int = 32,
    compile_mode: Optional[str] = None,
    compile_full_video_modules: bool = False,
    local_files_only: Optional[bool] = None,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    use_safetensors: bool = True,
    return_high_res_s8: bool = False,
) -> Sam2VideoTeacher:
    """Factory helper for constructing a frozen `Sam2VideoTeacher`."""
    if local_files_only is None:
        local_files_only = True
    return Sam2VideoTeacher(
        model_id=model_id,
        device=device,
        dtype=dtype,
        teacher_hw=teacher_hw,
        non_overlap_masks=non_overlap_masks,
        logit_clamp=logit_clamp,
        vision_chunk_size=vision_chunk_size,
        compile_mode=compile_mode,
        compile_full_video_modules=compile_full_video_modules,
        local_files_only=bool(local_files_only),
        cache_dir=cache_dir,
        revision=revision,
        use_safetensors=use_safetensors,
        return_high_res_s8=return_high_res_s8,
    )
