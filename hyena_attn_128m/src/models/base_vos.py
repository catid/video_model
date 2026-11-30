"""Base interface, multi-object Bayes soft-aggregation, and streaming state utilities for Distill VOS."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

NEG_INF_LOGIT = -1e4


def soft_aggregate_logits(
    obj_logits: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
    seen_objects: Optional[torch.Tensor] = None,
    neg_fill: float = NEG_INF_LOGIT,
) -> torch.Tensor:
    """Exact log-space Bayes soft-aggregation for multi-object VOS.

    Given per-object independent foreground log-odds l_k = log(p_k / (1 - p_k)),
    returns multi-class logits [0, l_1, ..., l_K] with exact K=1 binary sigmoid
    equivalence and exact invariance to padded/unseen object slots.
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
        active_spatial = active.unsqueeze(-1).unsqueeze(-1)
        masked = torch.where(active_spatial, masked, torch.full_like(masked, neg_fill))

    bg_zeros = torch.zeros_like(masked[..., :1, :, :])
    return torch.cat([bg_zeros, masked], dim=-3)


def compute_other_masks(
    masks: torch.Tensor,
    valid_objects: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute union/sum of all OTHER objects' masks per object slot."""
    if valid_objects is not None:
        v = valid_objects.to(dtype=masks.dtype, device=masks.device)
        while v.ndim < masks.ndim - 2:
            v = v.unsqueeze(1)
        m = masks * v.unsqueeze(-1).unsqueeze(-1)
    else:
        m = masks

    if m.shape[-3] <= 1:
        return torch.zeros_like(m)

    total = m.sum(dim=-3, keepdim=True)
    return (total - m).clamp(0.0, 1.0)


def tensor_tree_nbytes(obj: Any) -> int:
    """Recursively measure GPU/CPU byte footprint of a streaming state structure."""
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensor_tree_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_tree_nbytes(v) for v in obj)
    if hasattr(obj, "__dict__"):
        return sum(tensor_tree_nbytes(v) for v in vars(obj).values())
    return 0


class BaseDistillVOS(nn.Module):
    """Uniform interface for all 6 ~128M video-native HyenaND + Full Attention VOS models."""

    supports_streaming: bool = True
    arch_name: str = "base"
    student_feature_dims: Tuple[int, int, int] = (128, 256, 256)

    def forward_features_only(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract multi-scale spatio-temporal video features `{feat_4, feat_8, feat_16}`.

        Accepts 5D video clips `[B, T, 3, H, W]` (returning `[B, T, C_s, H_s, W_s]`)
        or 4D `[N, 3, H, W]` (treated as `T=1`, returning `[N, C_s, H_s, W_s]`).
        """
        raise NotImplementedError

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
    ) -> Dict[str, torch.Tensor]:
        """Process a video clip [B, T, 3, H, W] and return logits, obj_logits, aux, and features."""
        raise NotImplementedError

    def forward(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        return_features: bool = True,
        return_mem_features: bool = False,
        mem_update_stride: int = 1,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_clip(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=return_aux,
            return_features=return_features,
            return_mem_features=return_mem_features,
            mem_update_stride=mem_update_stride,
        )

    def init_streaming_state(
        self,
        batch_size: int,
        num_objects: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Any:
        raise NotImplementedError(f"{self.arch_name} does not support causal frame-by-frame streaming")

    def streaming_step(
        self,
        frame: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        state: Any,
        valid_objects: Optional[torch.Tensor] = None,
        mem_update_stride: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """Process a single frame [B, 3, H, W] causally and return (logits, obj_logits, next_state)."""
        raise NotImplementedError(f"{self.arch_name} does not support causal frame-by-frame streaming")

    def enable_static_filter_cache(self) -> None:
        """Enable static SIREN+Mask FFT filter caching across all Hyena/CKConvND layers (eval mode only)."""
        for mod in self.modules():
            fn = getattr(mod, "enable_static_filter_cache", None)
            if fn is not None and mod is not self:
                fn()

    def disable_static_filter_cache(self) -> None:
        """Disable and clear static FFT filter caches across all Hyena/CKConvND layers."""
        for mod in self.modules():
            fn = getattr(mod, "disable_static_filter_cache", None)
            if fn is not None and mod is not self:
                fn()

    def clear_static_filter_cache(self) -> None:
        """Clear cached FFT filters without changing the enabled flag."""
        for mod in self.modules():
            fn = getattr(mod, "clear_static_filter_cache", None)
            if fn is not None and mod is not self:
                fn()

    def train(self, mode: bool = True) -> "BaseDistillVOS":
        if mode:
            self.clear_static_filter_cache()
        return super().train(mode)

    def set_train_fifo_size(self, train_fifo_size: int) -> None:
        """Optionally cap visible spatial FIFO slots during `self.training` (`0` = disabled/legacy)."""
        prop = getattr(self, "propagator", None)
        if prop is not None and hasattr(prop, "train_fifo_size"):
            prop.train_fifo_size = max(int(train_fifo_size), 0)

    @torch.no_grad()
    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor] = None,
        window_size: int = 8,
    ) -> torch.Tensor:
        """Predict full-video multi-class logits [B, T, K+1, H, W] for arbitrary video length T."""
        b, t, _, h, w = frames.shape
        k = prompt_masks.shape[2]
        if self.supports_streaming:
            state_dtype = (
                torch.get_autocast_dtype("cuda")
                if (frames.is_cuda and torch.is_autocast_enabled("cuda"))
                else frames.dtype
            )
            state = self.init_streaming_state(
                batch_size=b,
                num_objects=k,
                height=h,
                width=w,
                device=frames.device,
                dtype=state_dtype,
            )
            logits_list = []
            for idx in range(t):
                logits_t, _, state = self.streaming_step(
                    frame=frames[:, idx],
                    prompt_mask=prompt_masks[:, idx],
                    has_prompt=has_prompt[:, idx],
                    state=state,
                    valid_objects=valid_objects,
                )
                logits_list.append(logits_t)
            return torch.stack(logits_list, dim=1)
        return self.forward_clip(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=False,
            return_features=False,
        )["logits"]
