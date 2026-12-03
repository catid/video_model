"""Base interface, multi-object Bayes soft-aggregation, and streaming state utilities for Distill VOS."""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch
import torch.nn as nn

from .mem_policy import (
    DEFAULT_EVAL_MEM_MIN_GAP,
    DEFAULT_MEM_RETENTION_NUM_KEY,
    normalize_eval_mem_min_gap,
    normalize_eval_mem_policy,
    normalize_mem_retention_num_key,
)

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


def detach_state_tree(obj: Any) -> Any:
    """Recursively detach every tensor leaf in a nested dataclass/tuple/list/dict state tree."""
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return obj.__class__(**{f.name: detach_state_tree(getattr(obj, f.name)) for f in dataclasses.fields(obj)})
    if isinstance(obj, tuple):
        return tuple(detach_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [detach_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: detach_state_tree(v) for k, v in obj.items()}
    return obj


def move_state_tree_device(obj: Any, device: Union[torch.device, str]) -> Any:
    """Recursively move every tensor leaf in a state tree to `device`, preserving exact per-tensor dtypes."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return obj.__class__(
            **{f.name: move_state_tree_device(getattr(obj, f.name), device) for f in dataclasses.fields(obj)}
        )
    if isinstance(obj, tuple):
        return tuple(move_state_tree_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [move_state_tree_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: move_state_tree_device(v, device) for k, v in obj.items()}
    return obj


def _first_tensor_device(obj: Any) -> Optional[torch.device]:
    if isinstance(obj, torch.Tensor):
        return obj.device
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            dev = _first_tensor_device(getattr(obj, f.name))
            if dev is not None:
                return dev
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            dev = _first_tensor_device(x)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for v in obj.values():
            dev = _first_tensor_device(v)
            if dev is not None:
                return dev
    return None


@dataclass
class ChunkCarryState:
    """Fixed-shape, strictly detached propagator state carried across truncated-BPTT chunks (`T=8+8`, `8+8+8`).

    Semantics (`carry_mode="memory_only"`):
      - Carries the complete causal propagator state (`mem_state` [prompt + FIFO + `has_seen` + step], `corr_state`
        [anchor/prev/prev_vis/`prev_prob_s8`/DiscMF fast weights], `ptr_state` [`ObjPtrBank`], `fifo_qual`
        [`QualityRankedFIFO`], and `s8_state` [`LocalCorrS8State` / `MemS8BankState` `mems8` ring]).
      - Backbone temporal mixers (`HyenaND`, `G_st`, `A_asym`) run per chunk on identical `(B, T_chunk, ...)` shapes
        so all regionally-compiled backbone/neck/encoder/decoder modules keep exact single-signature graphs (`0` extra
        compile breaks/recompiles).
      - All carried tensor leaves are strictly detached (`requires_grad=False`, `grad_fn=None`) before returning from
        `forward_clip(..., return_carry=True)` so DDP autograd hooks never retain cross-chunk graphs.
    """

    prop_state: Any
    batch_size: int
    num_objects: int
    out_hw: Tuple[int, int]
    arch_name: str
    frame_offset: int
    carry_mode: str = "memory_only"

    def detach(self) -> "ChunkCarryState":
        """Return a shallow-rebuilt `ChunkCarryState` with every carried tensor leaf strictly detached."""
        return ChunkCarryState(
            prop_state=detach_state_tree(self.prop_state),
            batch_size=self.batch_size,
            num_objects=self.num_objects,
            out_hw=self.out_hw,
            arch_name=self.arch_name,
            frame_offset=self.frame_offset,
            carry_mode=self.carry_mode,
        )

    def to(self, device: Union[torch.device, str]) -> "ChunkCarryState":
        """Move every carried tensor leaf to `device` while preserving exact per-tensor dtypes."""
        return ChunkCarryState(
            prop_state=move_state_tree_device(self.prop_state, device),
            batch_size=self.batch_size,
            num_objects=self.num_objects,
            out_hw=self.out_hw,
            arch_name=self.arch_name,
            frame_offset=self.frame_offset,
            carry_mode=self.carry_mode,
        )

    def nbytes(self) -> int:
        """Total byte footprint of all carried tensor leaves (for O(1) memory-drift checks)."""
        return tensor_tree_nbytes(self.prop_state)


class BaseDistillVOS(nn.Module):
    """Uniform interface for all ~128M video-native HyenaND + Full Attention VOS models."""

    supports_streaming: bool = True
    supports_carry_state: bool = False
    arch_name: str = "base"
    student_feature_dims: Tuple[int, int, int] = (128, 256, 256)

    def _validate_carry_state(
        self,
        carry_state: ChunkCarryState,
        batch_size: int,
        num_objects: int,
        out_hw: Tuple[int, int],
        device: Optional[torch.device] = None,
    ) -> Any:
        """Validate `ChunkCarryState` contract & return its strictly detached propagator state."""
        if not isinstance(carry_state, ChunkCarryState):
            raise TypeError(f"carry_state must be a ChunkCarryState or None, got {type(carry_state).__name__}")
        if carry_state.carry_mode != "memory_only":
            raise ValueError(f"Unsupported carry_mode={carry_state.carry_mode!r}; expected 'memory_only'")
        if carry_state.arch_name != self.arch_name:
            raise ValueError(
                f"carry_state arch mismatch: carry has {carry_state.arch_name!r}, model is {self.arch_name!r}"
            )
        if (carry_state.batch_size, carry_state.num_objects, carry_state.out_hw) != (
            batch_size,
            num_objects,
            out_hw,
        ):
            raise ValueError(
                f"carry_state shape mismatch: carry has (B={carry_state.batch_size}, K={carry_state.num_objects}, "
                f"HW={carry_state.out_hw}), got (B={batch_size}, K={num_objects}, HW={out_hw})"
            )
        if device is not None:
            st_dev = _first_tensor_device(carry_state.prop_state)
            if st_dev is not None and st_dev != device:
                raise ValueError(f"carry_state device mismatch: carry is on {st_dev}, frames on {device}")
        return detach_state_tree(carry_state.prop_state)

    def _pack_carry_state(
        self,
        prop_state: Any,
        batch_size: int,
        num_objects: int,
        out_hw: Tuple[int, int],
        prev_carry: Optional[ChunkCarryState],
        chunk_t: int,
    ) -> ChunkCarryState:
        """Wrap and strictly detach the end-of-chunk propagator state into a `ChunkCarryState`."""
        prev_offset = prev_carry.frame_offset if prev_carry is not None else 0
        return ChunkCarryState(
            prop_state=detach_state_tree(prop_state),
            batch_size=int(batch_size),
            num_objects=int(num_objects),
            out_hw=(int(out_hw[0]), int(out_hw[1])),
            arch_name=self.arch_name,
            frame_offset=int(prev_offset) + int(chunk_t),
            carry_mode="memory_only",
        )

    def _apply_tbptt_zero_anchor(self, out: Dict[str, Any]) -> None:
        """Fix W23-CARBON-2: O(1) `[0]`-element zero-anchor ensuring 0 unused DDP params on any TBPTT chunk.

        On pre-entry chunks (`first_t >= tbptt_chunk_len`, no prompted/seen objects yet) or strided final chunks
        (`mem_update_stride >= tbptt_chunk_len`), conditional memory-write/quality/aux branches may not connect to
        `loss`. Attaching an exact `+0.0` scalar anchor over `out` aux tensors and conditional memory/encoder/decoder
        parameters onto both `out["logits"]` and `out["obj_logits"]` guarantees `0` unused parameters for
        `DDP(find_unused_parameters=False)` with exact `0.00e+00` numerical effect.
        """
        logits = out["logits"]
        obj_logits = out["obj_logits"]
        z = logits.new_zeros((), dtype=torch.float32)
        for key in (
            "logits",
            "obj_logits",
            "aux_logits_8",
            "coarse_logits",
            "pred_iou",
            "pred_occ",
            "disc_s16_feats",
            "reentry_logits_16",
            "multimask_logits",
            "multimask_iou",
            "mem_feat_16",
        ):
            t = out.get(key)
            if isinstance(t, torch.Tensor) and t.requires_grad and t.numel() > 0:
                z = z + t.reshape(-1)[0].float() * 0.0
        seen_ptrs = set()
        for sub in (
            getattr(self, "mask_encoder", None),
            getattr(self, "propagator", None),
            getattr(self, "mask_decoder", None),
        ):
            if sub is not None:
                for p in sub.parameters():
                    pid = id(p)
                    if pid not in seen_ptrs and p.requires_grad and p.numel() > 0:
                        seen_ptrs.add(pid)
                        z = z + p.reshape(-1)[0].float() * 0.0
        out["logits"] = logits + z.to(dtype=logits.dtype)
        out["obj_logits"] = obj_logits + z.to(dtype=obj_logits.dtype)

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
        carry_state: Optional[ChunkCarryState] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        """Process a video clip [B, T, 3, H, W] and return logits, obj_logits, aux, features, and optional carry."""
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
        carry_state: Optional[ChunkCarryState] = None,
        return_carry: bool = False,
    ) -> Dict[str, Any]:
        return self.forward_clip(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            return_aux=return_aux,
            return_features=return_features,
            return_mem_features=return_mem_features,
            mem_update_stride=mem_update_stride,
            carry_state=carry_state,
            return_carry=return_carry,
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
        tfs = max(int(train_fifo_size), 0)
        prop = getattr(self, "propagator", None)
        if prop is not None and hasattr(prop, "train_fifo_size"):
            m_rec = int(getattr(prop, "max_recent_frames", 0) or 0)
            if (
                str(getattr(prop, "mem_retention_policy", "fifo")) == "two_timescale"
                and 0 < tfs < m_rec
            ):
                raise ValueError(
                    f"train_fifo_size={tfs} (< max_recent_frames={m_rec}) is incompatible with "
                    f"mem_retention_policy='two_timescale' (would mask out leftmost pinned keyframe slots); "
                    f"set train_fifo_size=0"
                )
            prop.train_fifo_size = tfs

    @property
    def eval_mem_policy(self) -> str:
        """Current opt-in eval-only FIFO eviction policy (`'fifo'` default = exact `0.00e+00` legacy)."""
        prop = getattr(self, "propagator", None)
        return str(getattr(prop, "eval_mem_policy", "fifo"))

    def set_eval_mem_policy(
        self,
        eval_mem_policy: str = "fifo",
        min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP,
    ) -> None:
        """Set opt-in eval-only FIFO eviction policy (`'fifo'|'spread'|'quality'|'recent_fifo'|'two_timescale'`)."""
        pol = normalize_eval_mem_policy(eval_mem_policy)
        gap = normalize_eval_mem_min_gap(min_gap)
        prop = getattr(self, "propagator", None)
        if prop is not None and hasattr(prop, "set_eval_mem_policy"):
            prop.set_eval_mem_policy(pol, min_gap=gap)
        elif pol != "fifo":
            raise NotImplementedError(
                f"{self.arch_name} propagator ({type(prop).__name__}) does not support eval_mem_policy={pol!r}"
            )

    @property
    def mem_retention_policy(self) -> str:
        """Current unified train+infer memory-bank retention policy (`'fifo'` default = legacy)."""
        prop = getattr(self, "propagator", None)
        return str(getattr(prop, "mem_retention_policy", "fifo"))

    def set_mem_retention_policy(
        self,
        policy: str = "fifo",
        num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY,
        min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP,
    ) -> None:
        """Set unified train+infer memory-bank retention policy (e.g. Wave-28 `'two_timescale'`)."""
        pol = normalize_eval_mem_policy(policy)
        nk = normalize_mem_retention_num_key(num_key)
        gap = normalize_eval_mem_min_gap(min_gap)
        prop = getattr(self, "propagator", None)
        if prop is not None and hasattr(prop, "set_mem_retention_policy"):
            prop.set_mem_retention_policy(pol, num_key=nk, min_gap=gap)
        elif pol != "fifo":
            raise NotImplementedError(
                f"{self.arch_name} propagator ({type(prop).__name__}) does not support mem_retention_policy={pol!r}"
            )

    def set_asym_kv_pinned_slots(
        self,
        num_pinned: int = 0,
        min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP,
    ) -> int:
        """Configure Wave-28 P2 Anchor-Pinned 2-Timescale AsymKV on all `A_asym` backbone blocks."""
        np_int = int(num_pinned)
        mg_int = normalize_eval_mem_min_gap(min_gap)
        if np_int < 0:
            raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {num_pinned!r}")
        n_updated = 0
        for mod in self.modules():
            fn = getattr(mod, "set_asym_kv_pinned_slots", None)
            if callable(fn) and mod is not self:
                fn(np_int, min_gap=mg_int)
                n_updated += 1
        bb = getattr(self, "backbone", None)
        if bb is not None and hasattr(bb, "asym_kv_pinned_slots"):
            bb.asym_kv_pinned_slots = np_int
            bb.asym_kv_pin_min_gap = mg_int
        if np_int > 0 and n_updated == 0:
            raise NotImplementedError(
                f"{self.arch_name} has no CausalSTAsymKVAttentionBlock layers to configure asym_kv_pinned_slots={np_int}"
            )
        return n_updated

    @contextmanager
    def _eval_mem_policy_scope(self, eval_mem_policy: Optional[str]) -> Iterator[None]:
        if eval_mem_policy is None:
            yield
            return
        prop = getattr(self, "propagator", None)
        prev_pol = str(getattr(prop, "eval_mem_policy", "fifo"))
        prev_gap = int(getattr(prop, "eval_mem_min_gap", DEFAULT_EVAL_MEM_MIN_GAP))
        prev_explicit = bool(getattr(prop, "_eval_mem_policy_explicit", False))
        self.set_eval_mem_policy(eval_mem_policy, min_gap=prev_gap)
        try:
            yield
        finally:
            if prop is not None and hasattr(prop, "set_eval_mem_policy"):
                try:
                    prop.set_eval_mem_policy(prev_pol, min_gap=prev_gap, explicit=prev_explicit)
                except TypeError:
                    prop.set_eval_mem_policy(prev_pol, min_gap=prev_gap)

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
        """Predict full-video multi-class logits [B, T, K+1, H, W] for arbitrary video length T."""
        with self._eval_mem_policy_scope(eval_mem_policy):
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
