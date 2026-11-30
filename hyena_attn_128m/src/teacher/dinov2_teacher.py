"""Frozen DINOv2-with-Registers dense semantic feature teacher for dual-teacher VOS distillation.

Wraps Meta's public non-gated `facebook/dinov2-with-registers-large` (`304.37M` params,
`hidden_size=1024`, `patch_size=14`, `4` register tokens) to provide dense semantic object
correspondence features at stride `1/16` (`feat_16`) alongside SAM 2.1's crisp boundary FPN
features (`feat_4`, `feat_8`, `feat_16`):
  - Frozen `eval()` + `@torch.no_grad()` (non-inference tensors safe for student autograd &
    `torch.compile`) + `bf16` + optional `torch.compile(mode="default")`.
  - Exact ImageNet normalization parity (`mean=(0.485,0.456,0.406)`, `std=(0.229,0.224,0.225)`)
    with `VOSTrainClipDataset` and `Sam2VideoTeacher` (zero re-normalization overhead).
  - Exact 16:10 aspect-ratio patch grids matching `384x640` training clips:
      * `teacher_hw=(336, 560)` -> `24x40` patches = exact 1:1 grid match to student `feat_16`
        (`22.65 ms/clip`, `1.08 GB` VRAM at `B=4, T=8` on Blackwell).
      * `teacher_hw=(392, 644)` -> `28x46` patches bilinearly aligned to student `feat_16`
        (`31.86 ms/clip`, `1.33 GB` VRAM at `B=4, T=8` on Blackwell).
  - Mathematically zero GT mask leakage, zero future-frame leakage, and strict per-frame &
    per-clip batch independence.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from src.security import is_hf_offline_enforced, resolve_pinned_hf_revision

DEFAULT_DINOV2_REPO = "facebook/dinov2-with-registers-large"
DEFAULT_DINOV2_HW: Tuple[int, int] = (336, 560)  # 24x40 patches (exact 1:1 match to 384x640 @ 1/16)


def _resize_4d(x: torch.Tensor, size_hw: Tuple[int, int]) -> torch.Tensor:
    if (x.shape[-2], x.shape[-1]) == size_hw:
        return x
    out = F.interpolate(
        x.float(),
        size=size_hw,
        mode="bilinear",
        align_corners=False,
    )
    return out.to(dtype=x.dtype)


def _validate_dinov2_hw(
    teacher_hw: Optional[Tuple[int, int]],
    patch_size: int,
) -> Optional[Tuple[int, int]]:
    if teacher_hw is None:
        return None
    if len(teacher_hw) != 2:
        raise ValueError(f"teacher_hw must be a 2-tuple (H, W) or None, got {teacher_hw!r}")
    ht, wt = int(teacher_hw[0]), int(teacher_hw[1])
    if ht < patch_size or wt < patch_size or (ht % patch_size) != 0 or (wt % patch_size) != 0:
        raise ValueError(
            f"DinoV2Teacher requires teacher_hw=(H, W) >= {patch_size} and divisible by "
            f"patch_size={patch_size}, got {(ht, wt)}"
        )
    return (ht, wt)


class _DinoV2PatchRunner(nn.Module):
    """Compilable thin wrapper returning dense `[N, C, Ph, Pw]` patch features without CLS/registers."""

    def __init__(self, backbone: nn.Module, num_prefix_tokens: int, patch_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.patch_size = int(patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n, _, ht, wt = pixel_values.shape
        ph = ht // self.patch_size
        pw = wt // self.patch_size
        hidden = self.backbone(pixel_values=pixel_values).last_hidden_state
        patch_tokens = hidden[:, self.num_prefix_tokens :, :]
        return patch_tokens.reshape(n, ph, pw, -1).permute(0, 3, 1, 2).contiguous()


class DinoV2Teacher(nn.Module):
    """Frozen DINOv2 (with or without registers) dense `1/16` semantic feature teacher."""

    def __init__(
        self,
        model_id: str = DEFAULT_DINOV2_REPO,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        teacher_hw: Optional[Tuple[int, int]] = DEFAULT_DINOV2_HW,
        vision_chunk_size: int = 32,
        compile_mode: Optional[str] = None,
        local_files_only: bool = True,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        use_safetensors: bool = True,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id)
        self.teacher_device = torch.device(device)
        self.teacher_dtype = dtype
        self.vision_chunk_size = max(int(vision_chunk_size), 1)
        self.compile_mode = compile_mode

        resolved_revision = resolve_pinned_hf_revision(self.model_id, revision=revision)
        self.revision = resolved_revision
        load_kwargs: Dict[str, Any] = {
            "dtype": dtype,
            "local_files_only": bool(local_files_only or is_hf_offline_enforced()),
            "trust_remote_code": False,
            "use_safetensors": bool(use_safetensors),
        }
        if resolved_revision is not None:
            load_kwargs["revision"] = resolved_revision
        if cache_dir is not None:
            cpath = Path(cache_dir)
            if (cpath / "hub").is_dir() and not any(cpath.glob("models--*")):
                cpath = cpath / "hub"
            load_kwargs["cache_dir"] = str(cpath)

        try:
            self.model = AutoModel.from_pretrained(self.model_id, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self.model = AutoModel.from_pretrained(self.model_id, **load_kwargs)

        self.model.to(device=self.teacher_device, dtype=self.teacher_dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self.hidden_dim: int = int(cfg.hidden_size)
        self.patch_size: int = int(getattr(cfg, "patch_size", 14))
        self.num_register_tokens: int = int(getattr(cfg, "num_register_tokens", 0))
        self.num_prefix_tokens: int = 1 + self.num_register_tokens
        self.teacher_hw: Optional[Tuple[int, int]] = _validate_dinov2_hw(teacher_hw, self.patch_size)
        self.feature_dims: Dict[str, int] = {"feat_16": self.hidden_dim}

        self._patch_runner: nn.Module = _DinoV2PatchRunner(
            self.model, self.num_prefix_tokens, self.patch_size
        )
        if compile_mode is not None:
            self.compile_teacher(mode=compile_mode)

    def train(self, mode: bool = True) -> "DinoV2Teacher":
        """Keep the frozen DINOv2 teacher permanently in eval() mode."""
        super().train(False)
        self.model.eval()
        return self

    def _apply(self, fn):
        ret = super()._apply(fn)
        if hasattr(self, "model"):
            p0 = next(self.model.parameters(), None)
            if p0 is not None:
                self.teacher_device = p0.device
                self.teacher_dtype = p0.dtype
        return ret

    def compile_teacher(self, mode: str = "default", *, dynamic: bool = False) -> None:
        self.compile_mode = mode
        self._patch_runner = torch.compile(
            _DinoV2PatchRunner(self.model, self.num_prefix_tokens, self.patch_size),
            mode=mode,
            dynamic=dynamic,
        )

    def _resolve_teacher_hw(self, h: int, w: int) -> Tuple[int, int]:
        if self.teacher_hw is not None:
            return self.teacher_hw
        ps = self.patch_size
        ht = max(ps, int(round(h / ps)) * ps)
        wt = max(ps, int(round(w / ps)) * ps)
        return (ht, wt)

    @torch.no_grad()
    def extract_features(
        self,
        images: torch.Tensor,
        *,
        target_feat_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract dense stride-1/16 semantic features `[B, T, C, H16, W16]` (or 4D `[N, C, H16, W16]`).

        Strictly frame-independent and clip-independent (zero GT or future-frame leakage).
        """
        is_4d = images.ndim == 4
        if is_4d:
            images_5d = images.unsqueeze(1)
        elif images.ndim == 5:
            images_5d = images
        else:
            raise ValueError(
                f"Expected 4D [N,3,H,W] or 5D [B,T,3,H,W] images, got shape {tuple(images.shape)}"
            )

        b, t, c, h, w = images_5d.shape
        if c != 3:
            raise ValueError(f"Expected 3 RGB channels, got {c}")

        ht, wt = self._resolve_teacher_hw(h, w)
        out_hw = target_feat_size or (max(h // 16, 1), max(w // 16, 1))

        x_all = images_5d.reshape(b * t, 3, h, w)
        chunks: List[torch.Tensor] = []
        for start in range(0, b * t, self.vision_chunk_size):
            x_c = x_all[start : start + self.vision_chunk_size].to(
                device=self.teacher_device,
                dtype=self.teacher_dtype,
                non_blocking=True,
            )
            if (h, w) != (ht, wt):
                x_c = _resize_4d(x_c, (ht, wt))
            f_map = self._patch_runner(x_c)
            if (f_map.shape[-2], f_map.shape[-1]) != out_hw:
                f_map = _resize_4d(f_map, out_hw)
            chunks.append(f_map)

        feat_16 = torch.cat(chunks, dim=0)
        if not is_4d:
            feat_16 = feat_16.view(b, t, self.hidden_dim, out_hw[0], out_hw[1])
        return {"feat_16": feat_16}

    forward_features_only = extract_features

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        *,
        target_feat_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.extract_features(images, target_feat_size=target_feat_size)


def build_dinov2_teacher(
    model_id: str = DEFAULT_DINOV2_REPO,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    teacher_hw: Optional[Tuple[int, int]] = DEFAULT_DINOV2_HW,
    vision_chunk_size: int = 32,
    compile_mode: Optional[str] = None,
    local_files_only: bool = True,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    use_safetensors: bool = True,
) -> DinoV2Teacher:
    """Factory helper matching `build_teacher` conventions in `src.teacher`."""
    return DinoV2Teacher(
        model_id=model_id,
        device=device,
        dtype=dtype,
        teacher_hw=teacher_hw,
        vision_chunk_size=vision_chunk_size,
        compile_mode=compile_mode,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        revision=revision,
        use_safetensors=use_safetensors,
    )
