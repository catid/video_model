"""Compact SAM-2/Cutie-Style Memory Bank Attention Temporal Propagator for Distill VOS.

Key properties:
  - Fixed-capacity memory bank: Slot 0 = permanent per-object first-appearance prompt frame
    (supporting mid-video YTVOS-19 object entry) + FIFO ring buffer of `M_recent=5` recent frames.
  - Identical `step_from_features` executed in clip and streaming modes -> exact streaming parity.
  - True bf16 state (`6.09 MB/obj` @ `384x640`), zero `use_quack`, zero prompt target leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_vos import compute_other_masks, soft_aggregate_logits
from .mem_policy import (
    DEFAULT_EVAL_MEM_MIN_GAP,
    DEFAULT_MEM_RETENTION_NUM_KEY,
    apply_eval_mem_policy_to_state,
    has_env_eval_mem_policy,
    normalize_eval_mem_min_gap,
    normalize_eval_mem_policy,
    normalize_mem_retention_num_key,
    parse_env_eval_mem_min_gap,
    parse_env_eval_mem_policy,
)
from .components import (
    ConvNeXtBlock2D,
    LayerNorm2d,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    _gn_groups,
    _safe_l2_normalize,
    build_2d_sincos_pos_emb,
    compute_competitor_max_masks,
)
from .sdpa_utils import (
    bool_key_mask_to_additive_bias,
    bool_mask_to_additive_bias,
    maybe_enable_blackwell_cudnn_sdpa,
    resolve_sdpa_dtype,
)
from .triton_sm120_ops import (
    get_local_corr_in_bounds,
    is_triton_local_corr_enabled,
    triton_local_corr4d,
    triton_local_mask_warp,
)


@dataclass
class MemAttnState:
    """Compact fixed-capacity streaming state for Memory Bank Attention VOS."""

    prompt_k: torch.Tensor    # [B, K, N, D]
    prompt_v: torch.Tensor    # [B, K, N, D]
    fifo_k: torch.Tensor      # [B, K, M_recent, N, D]
    fifo_v: torch.Tensor      # [B, K, M_recent, N, D]
    fifo_valid: torch.Tensor  # [B, K, M_recent] bool
    has_seen: torch.Tensor    # [B, K] bool
    sensory: torch.Tensor     # [B, K, D, H16, W16]
    step_idx: int = 0
    fifo_step: Optional[torch.Tensor] = None    # [B, K, M_recent] int32 (opt-in eval_mem_policy != "fifo" only)
    prompt_step: Optional[torch.Tensor] = None  # [B, K] int32 (opt-in eval_mem_policy != "fifo" only)
    fifo_qual: Optional[torch.Tensor] = None    # [B, K, M_recent] float32 (opt-in non-MemV3 quality tracking only)


class ConvGRUCell2D(nn.Module):
    """Compact 2D ConvGRU sensory state update (XMem-style short-term spatial continuity)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gates = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1)
        self.cand = nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        xh = torch.cat([x, h], dim=1)
        zr = torch.sigmoid(self.gates(xh))
        z, r = zr.chunk(2, dim=1)
        cand = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * cand


class MemoryCrossAttentionLayer(nn.Module):
    """Flash/SDPA cross-attention reading from compact memory bank + ConvNeXt FFN."""

    def __init__(self, dim: int = 256, num_heads: int = 8, mlp_ratio: float = 2.5) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.spatial_mix = ConvNeXtBlock2D(dim, kernel_size=5, mlp_ratio=1.5)
        self.ls1 = nn.Parameter(torch.full((dim,), 1e-2))
        self.ls2 = nn.Parameter(torch.full((dim,), 1e-2))

    def _apply(self, fn: Any, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self.q_proj.weight.is_cuda:
            maybe_enable_blackwell_cudnn_sdpa(self.q_proj.weight.device)
        return res

    def forward(
        self,
        q_tokens: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        hw: Tuple[int, int],
    ) -> torch.Tensor:
        bk, n, d = q_tokens.shape
        m_n = mem_k.shape[1]
        nh, hd = self.num_heads, self.head_dim

        q = self.q_proj(self.norm_q(q_tokens)).reshape(bk, n, nh, hd).transpose(1, 2)
        k = self.k_proj(self.norm_kv(mem_k)).reshape(bk, m_n, nh, hd).transpose(1, 2)
        v = self.v_proj(mem_v).reshape(bk, m_n, nh, hd).transpose(1, 2)

        if attn_mask is not None and attn_mask.dtype != torch.bool and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = self.out_proj(attn.transpose(1, 2).reshape(bk, n, d))
        x = q_tokens + attn * self.ls1

        x_2d = x.transpose(1, 2).reshape(bk, d, hw[0], hw[1])
        x_2d = self.spatial_mix(x_2d)
        x = x_2d.reshape(bk, d, n).transpose(1, 2)
        x = x + self.ffn(self.norm_ffn(x)) * self.ls2
        return x


class ObjectSummaryCrossAttentionBlock(nn.Module):
    """Cutie-style object-level summary queries refining dense pixel readout."""

    def __init__(self, dim: int = 256, num_slots: int = 16, num_heads: int = 8) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.obj_queries = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_x = nn.LayerNorm(dim)
        self.q_to_x_q = nn.Linear(dim, dim, bias=False)
        self.q_to_x_k = nn.Linear(dim, dim, bias=False)
        self.q_to_x_v = nn.Linear(dim, dim, bias=False)
        self.q_to_x_o = nn.Linear(dim, dim, bias=False)

        self.norm_s = nn.LayerNorm(dim)
        self.x_to_s_q = nn.Linear(dim, dim, bias=False)
        self.x_to_s_k = nn.Linear(dim, dim, bias=False)
        self.x_to_s_v = nn.Linear(dim, dim, bias=False)
        self.x_to_s_o = nn.Linear(dim, dim, bias=False)
        self.ls = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bk, n, d = x.shape
        nh, hd = self.num_heads, self.head_dim

        q1 = (
            self.q_to_x_q(self.norm_q(self.obj_queries))
            .reshape(1, self.num_slots, nh, hd)
            .transpose(1, 2)
            .expand(bk, nh, self.num_slots, hd)
            .contiguous()
        )
        xn = self.norm_x(x)
        k1 = self.q_to_x_k(xn).reshape(bk, n, nh, hd).transpose(1, 2)
        v1 = self.q_to_x_v(xn).reshape(bk, n, nh, hd).transpose(1, 2)
        slots = self.obj_queries + self.q_to_x_o(
            F.scaled_dot_product_attention(q1, k1, v1).transpose(1, 2).reshape(bk, self.num_slots, d)
        )

        sn = self.norm_s(slots)
        q2 = self.x_to_s_q(xn).reshape(bk, n, nh, hd).transpose(1, 2)
        k2 = self.x_to_s_k(sn).reshape(bk, self.num_slots, nh, hd).transpose(1, 2)
        v2 = self.x_to_s_v(sn).reshape(bk, self.num_slots, nh, hd).transpose(1, 2)
        delta = self.x_to_s_o(F.scaled_dot_product_attention(q2, k2, v2).transpose(1, 2).reshape(bk, n, d))
        return x + delta * self.ls


class MemoryBankAttentionPropagator(nn.Module):
    """SAM-2/Cutie-style Memory Bank Attention temporal propagator (~11.1M params)."""

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.num_layers = num_layers
        self.max_recent_frames = max_recent_frames
        self.max_total_slots = 1 + max_recent_frames
        self.train_fifo_size: int = 0
        self.eval_mem_policy: str = parse_env_eval_mem_policy()
        self.eval_mem_min_gap: int = parse_env_eval_mem_min_gap()
        self._eval_mem_policy_explicit: bool = has_env_eval_mem_policy()
        self.mem_retention_policy: str = "fifo"
        self.mem_retention_num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY
        self.mem_retention_min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP

        self.key_enc = nn.Sequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=1),
        )
        self.query_enc = nn.Sequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=1),
        )
        self.slot_time_emb = nn.Parameter(torch.randn(1, self.max_total_slots, 1, mem_dim) * 0.02)

        self.layers = nn.ModuleList(
            [MemoryCrossAttentionLayer(dim=mem_dim, num_heads=num_heads, mlp_ratio=2.5) for _ in range(num_layers)]
        )
        self.obj_summary = ObjectSummaryCrossAttentionBlock(
            dim=mem_dim, num_slots=num_object_slots, num_heads=num_heads
        )
        self.sensory_gru = ConvGRUCell2D(dim=mem_dim)
        self.sensory_fuse = nn.Sequential(
            nn.Conv2d(mem_dim * 2, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

    def set_eval_mem_policy(self, policy: str = "fifo", min_gap: int = 4, *, explicit: bool = True) -> None:
        """Configure opt-in eval-only FIFO eviction (`'fifo'` default = 0.00e+00 legacy, `'spread'`, `'quality'`, `'recent_fifo'`, `'two_timescale'`)."""
        self.eval_mem_policy = normalize_eval_mem_policy(policy)
        self.eval_mem_min_gap = normalize_eval_mem_min_gap(min_gap)
        self._eval_mem_policy_explicit = bool(explicit)

    def set_mem_retention_policy(
        self,
        policy: str = "fifo",
        num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY,
        min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP,
    ) -> None:
        """Configure unified train+infer memory-bank retention policy (`'fifo'` legacy or Wave-28 `'two_timescale'`)."""
        pol = normalize_eval_mem_policy(policy)
        nk = normalize_mem_retention_num_key(num_key)
        gap = normalize_eval_mem_min_gap(min_gap)
        if pol == "two_timescale" and 0 < int(self.train_fifo_size) < int(self.max_recent_frames):
            raise ValueError(
                f"train_fifo_size={self.train_fifo_size} (< max_recent_frames={self.max_recent_frames}) "
                f"is incompatible with mem_retention_policy='two_timescale' (would mask out leftmost pinned "
                f"keyframe slots); set train_fifo_size=0"
            )
        self.mem_retention_policy = pol
        self.mem_retention_num_key = nk
        self.mem_retention_min_gap = gap

    def _active_mem_policy(self) -> Tuple[str, int, int]:
        """Resolve `(policy, num_key, min_gap)` honoring explicit eval override (incl. explicit `'fifo'`) over unified policy."""
        if (not self.training) and (self._eval_mem_policy_explicit or self.eval_mem_policy != "fifo"):
            return self.eval_mem_policy, self.mem_retention_num_key, self.eval_mem_min_gap
        return self.mem_retention_policy, self.mem_retention_num_key, self.mem_retention_min_gap

    def _maybe_apply_eval_mem_policy(
        self,
        prev_state: Any,
        next_state: Any,
        hp_mask: torch.Tensor,
        wrote_mask: Optional[torch.Tensor],
        probs: Optional[torch.Tensor] = None,
        q_cur: Optional[torch.Tensor] = None,
    ) -> Any:
        active_pol, active_num_key, active_min_gap = self._active_mem_policy()
        if active_pol == "fifo":
            return next_state
        return apply_eval_mem_policy_to_state(
            policy=active_pol,
            min_gap=active_min_gap,
            num_key=active_num_key,
            prev_state=prev_state,
            next_state=next_state,
            hp_mask=hp_mask,
            wrote_mask=wrote_mask,
            probs=probs,
            q_cur=q_cur,
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MemAttnState:
        n = h16 * w16
        d = self.mem_dim
        m = self.max_recent_frames
        active_pol, _, _ = self._active_mem_policy()
        use_eval_pol = active_pol != "fifo"
        fifo_step = (
            torch.full((batch_size, num_objects, m), -1, device=device, dtype=torch.int32)
            if use_eval_pol
            else None
        )
        prompt_step = (
            torch.zeros((batch_size, num_objects), device=device, dtype=torch.int32)
            if use_eval_pol
            else None
        )
        init_fifo_qual = (
            torch.full((batch_size, num_objects, m), -1.0, device=device, dtype=torch.float32)
            if (
                use_eval_pol
                and (
                    active_pol in ("quality", "two_timescale")
                    or (active_pol == "spread" and getattr(self, "supports_quality_aux", False))
                )
                and not getattr(self, "supports_quality_ranked_fifo", False)
            )
            else None
        )
        return MemAttnState(
            prompt_k=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            prompt_v=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            fifo_k=torch.zeros((batch_size, num_objects, m, n, d), device=device, dtype=dtype),
            fifo_v=torch.zeros((batch_size, num_objects, m, n, d), device=device, dtype=dtype),
            fifo_valid=torch.zeros((batch_size, num_objects, m), device=device, dtype=torch.bool),
            has_seen=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
            sensory=torch.zeros((batch_size, num_objects, d, h16, w16), device=device, dtype=dtype),
            step_idx=0,
            fifo_step=fifo_step,
            prompt_step=prompt_step,
            fifo_qual=init_fifo_qual,
        )

    def _effective_fifo_valid(self, fifo_valid: torch.Tensor) -> torch.Tensor:
        """Optionally mask oldest FIFO slots strictly during `self.training` (`0` = disabled/legacy)."""
        if self.training and 0 < self.train_fifo_size < self.max_recent_frames:
            if self.mem_retention_policy == "two_timescale":
                raise ValueError(
                    f"train_fifo_size={self.train_fifo_size} (< max_recent_frames={self.max_recent_frames}) "
                    f"is incompatible with mem_retention_policy='two_timescale'; set train_fifo_size=0"
                )
            n_drop = self.max_recent_frames - self.train_fifo_size
            return torch.cat([torch.zeros_like(fifo_valid[:, :, :n_drop]), fifo_valid[:, :, n_drop:]], dim=2)
        return fifo_valid

    def _run_mem_cross_attn(
        self,
        q_bk: torch.Tensor,
        prompt_k: torch.Tensor,
        prompt_v: torch.Tensor,
        fifo_k: torch.Tensor,
        fifo_v: torch.Tensor,
        has_seen: torch.Tensor,
        fifo_valid: torch.Tensor,
        hw: Tuple[int, int],
        st_dtype: torch.dtype,
        max_active_fifo_hint: Optional[int] = None,
    ) -> torch.Tensor:
        """Lossless active-slot sliced MemCrossAttn with mask-free `m_keep==0` path & shared additive bias."""
        if q_bk.is_cuda and not torch.compiler.is_compiling():
            maybe_enable_blackwell_cudnn_sdpa(q_bk.device)
        bk, n, d = q_bk.shape
        m_rec = self.max_recent_frames
        m_keep = m_rec if max_active_fifo_hint is None else max(0, min(int(max_active_fifo_hint), m_rec))
        if self.training and 0 < self.train_fifo_size < m_rec:
            if self.mem_retention_policy == "two_timescale":
                raise ValueError(
                    f"train_fifo_size={self.train_fifo_size} (< max_recent_frames={m_rec}) "
                    f"is incompatible with mem_retention_policy='two_timescale'; set train_fifo_size=0"
                )
            m_keep = min(m_keep, int(self.train_fifo_size))

        if m_keep == 0:
            # Guaranteed 0 valid FIFO slots -> only permanent prompt slot 0 is active,
            # and `safe_valid[:, :, 0] == True` identically -> 100% mask-free SDPA (6x fewer keys)!
            mem_k_flat = prompt_k.reshape(bk, n, d)
            mem_v_flat = (prompt_v + self.slot_time_emb[:, 0:1, :, :].to(dtype=st_dtype)).reshape(bk, n, d)
            attn_bias: Optional[torch.Tensor] = None
        else:
            m_start = m_rec - m_keep
            fifo_k_act = fifo_k if m_start == 0 else fifo_k[:, :, m_start:]
            fifo_v_act = fifo_v if m_start == 0 else fifo_v[:, :, m_start:]
            fifo_valid_act = fifo_valid if m_start == 0 else fifo_valid[:, :, m_start:]

            mem_k = torch.cat([prompt_k.unsqueeze(2), fifo_k_act], dim=2)
            mem_v = torch.cat([prompt_v.unsqueeze(2), fifo_v_act], dim=2)
            time_emb = self.slot_time_emb.to(dtype=st_dtype)
            if m_start > 0:
                time_emb = torch.cat([time_emb[:, :1], time_emb[:, 1 + m_start :]], dim=1)
            mem_v = mem_v + time_emb.unsqueeze(0)

            slot_valid = torch.cat([has_seen.unsqueeze(2), fifo_valid_act], dim=2)
            any_valid = slot_valid.any(dim=2, keepdim=True)
            safe_valid = slot_valid.clone()
            safe_valid[:, :, 0] = safe_valid[:, :, 0] | (~any_valid[:, :, 0])

            m_slots = 1 + m_keep
            mem_k_flat = mem_k.reshape(bk, m_slots * n, d)
            mem_v_flat = mem_v.reshape(bk, m_slots * n, d)
            first_w = self.layers[0].q_proj.weight if len(self.layers) > 0 else None
            sdpa_dtype = resolve_sdpa_dtype(q_bk, first_w)
            attn_bias = bool_key_mask_to_additive_bias(
                safe_valid.reshape(bk, m_slots),
                repeat_per_slot=n,
                dtype=sdpa_dtype,
            )

        x = q_bk
        for layer in self.layers:
            x = layer(x, mem_k_flat, mem_v_flat, attn_mask=attn_bias, hw=hw)
        return x

    def _compute_clip_hints(
        self,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        has_seen_init: torch.Tensor,
        fifo_valid_init: torch.Tensor,
        state_was_none: bool,
        init_step_idx: int,
        mem_update_stride: int,
    ) -> Tuple[List[bool], List[bool], List[Optional[int]]]:
        """Single-transfer CPU clip hints `(any_prompt, any_non_prompt, fifo_bounds)` with exact TBPTT invariance."""
        t = has_prompt.shape[1]
        m_rec = self.max_recent_frames
        stride = max(int(mem_update_stride), 1)

        def _step_bound(step_i: int) -> int:
            if step_i <= 1:
                return 0
            n_w = (step_i - 1) if stride <= 1 else ((step_i - 1) // stride)
            return min(n_w, m_rec)

        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            bounds: List[Optional[int]] = [
                _step_bound(init_step_idx + i) if state_was_none else None for i in range(t)
            ]
            return [True] * t, [True] * t, bounds

        if valid_objects is not None:
            hp_valid = has_prompt.to(dtype=torch.bool) & valid_objects.to(dtype=torch.bool).unsqueeze(1)
        else:
            hp_valid = has_prompt.to(dtype=torch.bool)
        seen_prefix = (hp_valid.to(torch.int32).cumsum(dim=1) > 0) | has_seen_init[:, None, :]
        non_p_all = seen_prefix & (~hp_valid)
        hp_any = hp_valid.any(dim=(0, 2))
        np_any = non_p_all.any(dim=(0, 2))

        if state_was_none:
            flags = torch.cat([hp_any, np_any], dim=0).cpu().tolist()
            any_p = [bool(v) for v in flags[:t]]
            any_np = [bool(v) for v in flags[t:]]
            cur_b = 0
        else:
            fifo_any = fifo_valid_init.any(dim=(0, 1))
            flags = torch.cat([hp_any, np_any, fifo_any], dim=0).cpu().tolist()
            any_p = [bool(v) for v in flags[:t]]
            any_np = [bool(v) for v in flags[t : 2 * t]]
            fifo_flags = flags[2 * t :]
            cur_b = 0
            for s_i, is_v in enumerate(fifo_flags):
                if is_v:
                    cur_b = m_rec - s_i
                    break
        bounds = []
        for i in range(t):
            bounds.append(cur_b)
            step_i = init_step_idx + i
            if any_np[i] and (stride <= 1 or step_i % stride == 0):
                cur_b = min(cur_b + 1, m_rec)
        return any_p, any_np, bounds

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: MemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (f16.is_cuda and torch.is_autocast_enabled("cuda"))
            else f16.dtype
        )
        f16 = f16.to(dtype=st_dtype)

        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d)

        prompt_k = state.prompt_k.to(dtype=st_dtype)
        prompt_v = state.prompt_v.to(dtype=st_dtype)
        fifo_k = state.fifo_k.to(dtype=st_dtype)
        fifo_v = state.fifo_v.to(dtype=st_dtype)
        sensory_cur = state.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=state.has_seen,
            fifo_valid=state.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype)

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_prompt_2d = mask_encoder(
                f16_bk,
                p_m.reshape(bk, 1, out_hw[0], out_hw[1]),
                p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt_2d, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt_2d, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt_2d = None
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        obj_logits, aux_obj_8 = mask_decoder(
            readout=readout,
            f16=f16,
            p8=p8,
            p4=p4,
            out_hw=out_hw,
            return_aux=return_aux,
        )

        new_seen = state.has_seen | hp_mask
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )

        # Update permanent prompt slot
        if v_prompt_2d is not None:
            v_prompt_tok = v_prompt_2d.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v

        # Update FIFO ring buffer for non-prompt seen objects
        do_fifo_write = (mem_update_stride <= 1) or (state.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        if do_fifo_write and has_non_prompt:
            probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred_2d = mask_encoder(
                f16_bk,
                probs.reshape(bk, 1, out_hw[0], out_hw[1]),
                pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_tok = v_pred_2d.reshape(b, k, d, n).transpose(-2, -1)

            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [state.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)

            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, state.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = state.fifo_valid

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = MemAttnState(
            prompt_k=next_prompt_k.to(dtype=st_dtype),
            prompt_v=next_prompt_v.to(dtype=st_dtype),
            fifo_k=next_fifo_k.to(dtype=st_dtype),
            fifo_v=next_fifo_v.to(dtype=st_dtype),
            fifo_valid=next_fifo_valid,
            has_seen=new_seen,
            sensory=next_sensory.to(dtype=st_dtype),
            step_idx=state.step_idx + 1,
        )
        if self._active_mem_policy()[0] != "fifo":
            _wrote = non_prompt_seen if (do_fifo_write and has_non_prompt) else None
            _probs = probs if (do_fifo_write and has_non_prompt) else None
            next_state = self._maybe_apply_eval_mem_policy(state, next_state, hp_mask, _wrote, _probs)
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        return logits, obj_logits, aux_logits_8, next_state

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[MemAttnState] = None,
        return_mem_features: bool = False,
    ) -> Tuple[Any, ...]:
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        state_was_none = state is None
        if state is None:
            st_dtype = (
                torch.get_autocast_dtype("cuda")
                if (f16_seq.is_cuda and torch.is_autocast_enabled("cuda"))
                else f16_seq.dtype
            )
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        # Zero GPU->CPU syncs / 0 graph breaks under torch.compile & ONNX export (masked via torch.where);
        # in eager mode, compute all prompt / non-prompt / active-FIFO hints with a single vectorized transfer.
        any_prompt_per_t, any_non_prompt_per_t, fifo_bounds = self._compute_clip_hints(
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            has_seen_init=state.has_seen,
            fifo_valid_init=state.fifo_valid,
            state_was_none=state_was_none,
            init_step_idx=state.step_idx,
            mem_update_stride=mem_update_stride,
        )

        logits_list: List[torch.Tensor] = []
        obj_list: List[torch.Tensor] = []
        aux_list: List[torch.Tensor] = []
        mem_list: List[torch.Tensor] = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
                max_active_fifo_hint=fifo_bounds[idx],
            )
            if return_mem_features:
                logits_t, obj_t, aux_t, state, readout_t = step_out
                mem_list.append(readout_t)
            else:
                logits_t, obj_t, aux_t, state = step_out
            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        if return_mem_features:
            mem_seq = torch.stack(mem_list, dim=1)  # [B, T, K, 256, H16, W16]
            return logits_seq, obj_seq, aux_seq, state, mem_seq
        return logits_seq, obj_seq, aux_seq, state


# ---------------------------------------------------------------------------
# MemAttn-v2: Multi-Horizon Memory + SAM-2 Object Pointers + Occlusion Gating
# ---------------------------------------------------------------------------


@dataclass
class MemAttnStateV2:
    """Fixed-capacity multi-horizon streaming state for MemAttn-v2 (<= 12 MB/obj bf16 @ 384x640)."""

    prompt_k: torch.Tensor        # [B, K, N, D]
    prompt_v: torch.Tensor        # [B, K, N, D]
    fifo_k: torch.Tensor          # [B, K, M_recent, N, D]
    fifo_v: torch.Tensor          # [B, K, M_recent, N, D]
    fifo_valid: torch.Tensor      # [B, K, M_recent] bool
    long_k: torch.Tensor          # [B, K, M_long, N, D]
    long_v: torch.Tensor          # [B, K, M_long, N, D]
    long_valid: torch.Tensor      # [B, K, M_long] bool
    prompt_ptr: torch.Tensor      # [B, K, 1, D]
    hist_ptr: torch.Tensor        # [B, K, M_ptr_hist, D]
    hist_ptr_valid: torch.Tensor  # [B, K, M_ptr_hist] bool
    obj_slots: torch.Tensor       # [B, K, S, D]
    has_seen: torch.Tensor        # [B, K] bool
    sensory: torch.Tensor         # [B, K, D, H16, W16]
    step_idx: int = 0


class BidirectionalObjectQueryBlock(nn.Module):
    """Cutie/SAM-2-style persistent bidirectional object-query <-> dense-pixel + pointer refinement."""

    def __init__(self, dim: int = 256, num_slots: int = 8, num_heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Object queries cross-attend to [dense pixels, object pointer bank]
        self.norm_q1 = nn.LayerNorm(dim)
        self.norm_kv1 = nn.LayerNorm(dim)
        self.q_to_x_q = nn.Linear(dim, dim, bias=False)
        self.q_to_x_k = nn.Linear(dim, dim, bias=False)
        self.q_to_x_v = nn.Linear(dim, dim, bias=False)
        self.q_to_x_o = nn.Linear(dim, dim, bias=False)
        self.ls_q2x = nn.Parameter(torch.full((dim,), 1e-2))

        # 2. Object query self-attention + compact FFN
        self.norm_self = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_o = nn.Linear(dim, dim, bias=False)
        self.ls_self = nn.Parameter(torch.full((dim,), 1e-2))

        self.norm_sffn = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.slot_ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.ls_sffn = nn.Parameter(torch.full((dim,), 1e-2))

        # 3. Dense pixels cross-attend back to refined object queries
        self.norm_x2 = nn.LayerNorm(dim)
        self.norm_s2 = nn.LayerNorm(dim)
        self.x_to_s_q = nn.Linear(dim, dim, bias=False)
        self.x_to_s_k = nn.Linear(dim, dim, bias=False)
        self.x_to_s_v = nn.Linear(dim, dim, bias=False)
        self.x_to_s_o = nn.Linear(dim, dim, bias=False)
        self.ls_x2s = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(
        self,
        x: torch.Tensor,
        slots: torch.Tensor,
        ptr_k: torch.Tensor,
        ptr_v: torch.Tensor,
        ptr_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bidirectional refine `(x [BK, N, D], slots [BK, S, D])` using pointer bank `[BK, M_ptr, D]`."""
        bk, n, d = x.shape
        s = slots.shape[1]
        m_ptr = ptr_k.shape[1]
        nh, hd = self.num_heads, self.head_dim

        # Step 1: Slots <- [Pixels, Pointers]
        kv_k_in = self.norm_kv1(torch.cat([x, ptr_k], dim=1))
        kv_v_in = torch.cat([x, ptr_v], dim=1)
        q1 = self.q_to_x_q(self.norm_q1(slots)).reshape(bk, s, nh, hd).transpose(1, 2)
        k1 = self.q_to_x_k(kv_k_in).reshape(bk, n + m_ptr, nh, hd).transpose(1, 2)
        v1 = self.q_to_x_v(kv_v_in).reshape(bk, n + m_ptr, nh, hd).transpose(1, 2)

        pix_ok = torch.ones((bk, n), dtype=torch.bool, device=x.device)
        q2x_mask = bool_mask_to_additive_bias(
            torch.cat([pix_ok, ptr_valid], dim=1).reshape(bk, 1, 1, n + m_ptr),
            dtype=q1.dtype,
        )
        s_delta = self.q_to_x_o(
            F.scaled_dot_product_attention(q1, k1, v1, attn_mask=q2x_mask).transpose(1, 2).reshape(bk, s, d)
        )
        slots = slots + s_delta * self.ls_q2x

        # Step 2: Slots Self-Attention + FFN
        qkv_s = self.self_qkv(self.norm_self(slots)).reshape(bk, s, 3, nh, hd)
        qs, ks, vs = qkv_s.unbind(dim=2)
        s_self = self.self_o(
            F.scaled_dot_product_attention(qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2))
            .transpose(1, 2)
            .reshape(bk, s, d)
        )
        slots = slots + s_self * self.ls_self
        slots = slots + self.slot_ffn(self.norm_sffn(slots)) * self.ls_sffn

        # Step 3: Pixels <- Refined Slots
        q2 = self.x_to_s_q(self.norm_x2(x)).reshape(bk, n, nh, hd).transpose(1, 2)
        sn = self.norm_s2(slots)
        k2 = self.x_to_s_k(sn).reshape(bk, s, nh, hd).transpose(1, 2)
        v2 = self.x_to_s_v(sn).reshape(bk, s, nh, hd).transpose(1, 2)
        x_delta = self.x_to_s_o(F.scaled_dot_product_attention(q2, k2, v2).transpose(1, 2).reshape(bk, n, d))
        x = x + x_delta * self.ls_x2s
        return x, slots


class MemoryBankAttentionPropagatorV2(nn.Module):
    """MemAttn-v2: Multi-Horizon Persistent Memory + SAM-2 Object Pointers + Occlusion Gating (~9.6M params).

    Directly targets MOSE hard-occlusion recovery while guaranteeing:
      - Strictly causal streaming with exact `< 5e-4` FP32 clip parity
      - True `bf16` state (`~8.4 MB/obj` @ `384x640`, well under `<= 12 MB/obj`)
      - 0 graph breaks under `torch._dynamo.explain` & `torch.compile(fullgraph=True)`
      - 0 unused parameters even on short `T=3` training clips
      - Drop-in compatibility with `_apply_regional_compile` (`key_enc`, `query_enc`, `sensory_gru`, `sensory_fuse`).
    """

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 4,
        max_long_frames: int = 3,
        long_term_stride: int = 4,
        max_ptr_history: int = 15,
        ptr_stride: int = 2,
        num_object_slots: int = 8,
        occ_write_thresh: float = 0.20,
        layer_mlp_ratio: float = 2.15,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.num_layers = int(num_layers)
        self.max_recent_frames = max(int(max_recent_frames), 1)
        self.train_fifo_size: int = 0
        _env_pol = parse_env_eval_mem_policy()
        if _env_pol != "fifo":
            raise NotImplementedError(
                f"{type(self).__name__} does not support DISTILL_VOS_EVAL_MEM_POLICY={_env_pol!r}"
            )
        self.max_long_frames = max(int(max_long_frames), 1)
        self.long_term_stride = max(int(long_term_stride), 1)
        self.max_ptr_history = max(int(max_ptr_history), 1)
        self.ptr_stride = max(int(ptr_stride), 1)
        self.num_object_slots = int(num_object_slots)
        self.occ_write_thresh = float(occ_write_thresh)

        self.max_spatial_slots = 1 + self.max_recent_frames + self.max_long_frames
        self.max_total_ptrs = 1 + self.max_ptr_history

        self.key_enc = nn.Sequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=1),
        )
        self.query_enc = nn.Sequential(
            nn.Conv2d(mem_dim, mem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            nn.Conv2d(mem_dim, mem_dim, kernel_size=1),
        )

        # Multi-horizon spatial slot embeddings [prompt, recent_fifo..., long_term...]
        self.slot_time_emb = nn.Parameter(torch.randn(1, self.max_spatial_slots, 1, mem_dim) * 0.02)

        # SAM-2 Object Pointer projection + bank K/V projections + temporal embeddings
        self.ptr_proj = nn.Sequential(
            nn.LayerNorm(mem_dim),
            nn.Linear(mem_dim, mem_dim),
            nn.GELU(),
            nn.Linear(mem_dim, mem_dim),
        )
        self.ptr_k_proj = nn.Linear(mem_dim, mem_dim, bias=False)
        self.ptr_v_proj = nn.Linear(mem_dim, mem_dim, bias=False)
        self.ptr_time_emb = nn.Parameter(torch.randn(1, self.max_total_ptrs, mem_dim) * 0.02)
        self.no_obj_ptr = nn.Parameter(torch.randn(1, 1, 1, mem_dim) * 0.02)
        self.occ_null_val = nn.Parameter(torch.zeros(1, 1, 1, mem_dim))

        # Persistent object-slot init + occlusion/confidence gate head
        self.obj_queries_init = nn.Parameter(torch.randn(1, 1, self.num_object_slots, mem_dim) * 0.02)
        self.occ_head = nn.Sequential(
            nn.LayerNorm(mem_dim * 2),
            nn.Linear(mem_dim * 2, mem_dim // 2),
            nn.GELU(),
            nn.Linear(mem_dim // 2, 1),
        )
        # Initialize occlusion gate bias slightly positive (~0.73) for smooth early training
        nn.init.constant_(self.occ_head[-1].bias, 1.0)

        self.layers = nn.ModuleList(
            [
                MemoryCrossAttentionLayer(dim=mem_dim, num_heads=num_heads, mlp_ratio=layer_mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.bidir_obj_attn = BidirectionalObjectQueryBlock(
            dim=mem_dim, num_slots=self.num_object_slots, num_heads=num_heads, mlp_ratio=2.0
        )
        self.sensory_gru = ConvGRUCell2D(dim=mem_dim)
        self.sensory_fuse = nn.Sequential(
            nn.Conv2d(mem_dim * 2, mem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mem_dim), mem_dim),
            nn.GELU(),
            ConvNeXtBlock2D(mem_dim, kernel_size=5, mlp_ratio=2.0),
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MemAttnStateV2:
        n = h16 * w16
        d = self.mem_dim
        return MemAttnStateV2(
            prompt_k=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            prompt_v=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            fifo_k=torch.zeros((batch_size, num_objects, self.max_recent_frames, n, d), device=device, dtype=dtype),
            fifo_v=torch.zeros((batch_size, num_objects, self.max_recent_frames, n, d), device=device, dtype=dtype),
            fifo_valid=torch.zeros((batch_size, num_objects, self.max_recent_frames), device=device, dtype=torch.bool),
            long_k=torch.zeros((batch_size, num_objects, self.max_long_frames, n, d), device=device, dtype=dtype),
            long_v=torch.zeros((batch_size, num_objects, self.max_long_frames, n, d), device=device, dtype=dtype),
            long_valid=torch.zeros((batch_size, num_objects, self.max_long_frames), device=device, dtype=torch.bool),
            prompt_ptr=torch.zeros((batch_size, num_objects, 1, d), device=device, dtype=dtype),
            hist_ptr=torch.zeros((batch_size, num_objects, self.max_ptr_history, d), device=device, dtype=dtype),
            hist_ptr_valid=torch.zeros(
                (batch_size, num_objects, self.max_ptr_history), device=device, dtype=torch.bool
            ),
            obj_slots=torch.zeros((batch_size, num_objects, self.num_object_slots, d), device=device, dtype=dtype),
            has_seen=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
            sensory=torch.zeros((batch_size, num_objects, d, h16, w16), device=device, dtype=dtype),
            step_idx=0,
        )

    def _effective_fifo_valid(self, fifo_valid: torch.Tensor) -> torch.Tensor:
        """Optionally mask oldest FIFO slots strictly during `self.training` (`0` = disabled/legacy)."""
        if self.training and 0 < self.train_fifo_size < self.max_recent_frames:
            n_drop = self.max_recent_frames - self.train_fifo_size
            return torch.cat([torch.zeros_like(fifo_valid[:, :, :n_drop]), fifo_valid[:, :, n_drop:]], dim=2)
        return fifo_valid

    def _extract_obj_pointer(
        self,
        v_2d_bk: torch.Tensor,
        mask_16_bk: torch.Tensor,
        b: int,
        k: int,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Mask-weighted foreground pooling -> compact `[B, K, 1, D]` SAM-2 object pointer."""
        m_f32 = mask_16_bk.float()
        w_sum = m_f32.sum(dim=(-2, -1)).clamp_min(1e-4)  # [BK, 1]
        fg_vec = (v_2d_bk.float() * m_f32).sum(dim=(-2, -1)) / w_sum  # [BK, D]
        ptr = self.ptr_proj(fg_vec.to(dtype=st_dtype)).to(dtype=st_dtype)
        return ptr.reshape(b, k, 1, self.mem_dim)

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: MemAttnStateV2,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (f16.is_cuda and torch.is_autocast_enabled("cuda"))
            else f16.dtype
        )
        f16 = f16.to(dtype=st_dtype)

        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d)

        prompt_k = state.prompt_k.to(dtype=st_dtype)
        prompt_v = state.prompt_v.to(dtype=st_dtype)
        fifo_k = state.fifo_k.to(dtype=st_dtype)
        fifo_v = state.fifo_v.to(dtype=st_dtype)
        long_k = state.long_k.to(dtype=st_dtype)
        long_v = state.long_v.to(dtype=st_dtype)
        prompt_ptr = state.prompt_ptr.to(dtype=st_dtype)
        hist_ptr = state.hist_ptr.to(dtype=st_dtype)
        sensory_cur = state.sensory.to(dtype=st_dtype)

        # 1. Multi-horizon spatial memory bank [Prompt (1), Recent FIFO (4), Long-Term Persistent (3)]
        sp_k = torch.cat([prompt_k.unsqueeze(2), fifo_k, long_k], dim=2)
        sp_v = torch.cat([prompt_v.unsqueeze(2), fifo_v, long_v], dim=2)
        sp_v = sp_v + self.slot_time_emb.to(dtype=st_dtype).unsqueeze(0)
        sp_valid = torch.cat(
            [state.has_seen.unsqueeze(2), self._effective_fifo_valid(state.fifo_valid), state.long_valid], dim=2
        )

        # 2. SAM-2 compact object pointer bank [Prompt Ptr (1), Long-Horizon History Ptrs (15)]
        ptr_bank = torch.cat([prompt_ptr, hist_ptr], dim=2)  # [B, K, M_ptr, D]
        ptr_k = self.ptr_k_proj(ptr_bank).to(dtype=st_dtype)
        ptr_v = (self.ptr_v_proj(ptr_bank) + self.ptr_time_emb.to(dtype=st_dtype).unsqueeze(0)).to(dtype=st_dtype)
        ptr_valid = torch.cat([state.has_seen.unsqueeze(2), state.hist_ptr_valid], dim=2)  # [B, K, M_ptr]

        # Guard unseen objects so SDPA softmax never receives an all-False mask (prevents NaN)
        any_valid = sp_valid.any(dim=2, keepdim=True)
        safe_sp_valid = sp_valid.clone()
        safe_sp_valid[:, :, 0] = safe_sp_valid[:, :, 0] | (~any_valid[:, :, 0])
        safe_ptr_valid = ptr_valid.clone()
        safe_ptr_valid[:, :, 0] = safe_ptr_valid[:, :, 0] | (~any_valid[:, :, 0])

        m_sp = self.max_spatial_slots
        m_ptr = self.max_total_ptrs
        ptr_k_bk = ptr_k.reshape(bk, m_ptr, d)
        ptr_v_bk = ptr_v.reshape(bk, m_ptr, d)
        mem_k_flat = torch.cat([sp_k.reshape(bk, m_sp * n, d), ptr_k_bk], dim=1)
        mem_v_flat = torch.cat([sp_v.reshape(bk, m_sp * n, d), ptr_v_bk], dim=1)

        sp_mask_flat = safe_sp_valid.reshape(bk, m_sp, 1).expand(bk, m_sp, n).reshape(bk, m_sp * n)
        ptr_mask_flat = safe_ptr_valid.reshape(bk, m_ptr)
        first_w = self.layers[0].q_proj.weight if len(self.layers) > 0 else None
        attn_mask = bool_mask_to_additive_bias(
            torch.cat([sp_mask_flat, ptr_mask_flat], dim=1).reshape(bk, 1, 1, m_sp * n + m_ptr),
            dtype=resolve_sdpa_dtype(q_bk, first_w),
        )

        # 3. Multi-layer Memory Cross-Attention (attends simultaneously to multi-horizon spatial + pointers!)
        if q_bk.is_cuda and not torch.compiler.is_compiling():
            maybe_enable_blackwell_cudnn_sdpa(q_bk.device)
        x = q_bk
        for layer in self.layers:
            x = layer(x, mem_k_flat, mem_v_flat, attn_mask=attn_mask, hw=(h16, w16))

        # 4. Persistent Bidirectional Object-Query Cross-Attention
        init_slots = self.obj_queries_init.to(dtype=st_dtype).expand(b, k, self.num_object_slots, d)
        cur_slots = torch.where(state.has_seen[:, :, None, None], state.obj_slots.to(dtype=st_dtype), init_slots)
        x, refined_slots_bk = self.bidir_obj_attn(
            x=x,
            slots=cur_slots.reshape(bk, self.num_object_slots, d),
            ptr_k=ptr_k_bk,
            ptr_v=ptr_v_bk,
            ptr_valid=ptr_mask_flat,
        )
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype)

        # 5. Differentiable Occlusion / Confidence Gate
        feat_mean = readout_2d.float().mean(dim=(-2, -1)).to(dtype=st_dtype)  # [BK, D]
        slot_mean = refined_slots_bk.float().mean(dim=1).to(dtype=st_dtype)   # [BK, D]
        occ_logit = self.occ_head(torch.cat([feat_mean, slot_mean], dim=-1))  # [BK, 1]
        occ_gate = torch.sigmoid(occ_logit.float()).to(dtype=st_dtype).reshape(b, k, 1)

        # Occlusion-gated sensory ConvGRU (freezes sensory state smoothly during occlusion)
        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        gru_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        gru_alpha = (0.2 + 0.8 * occ_gate).reshape(bk, 1, 1, 1)
        sensory_cand = (sensory_prev + gru_alpha * (gru_cand - sensory_prev)).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        refined_slots = refined_slots_bk.reshape(b, k, self.num_object_slots, d).to(dtype=st_dtype)
        slot_alpha = (0.2 + 0.8 * occ_gate)[:, :, :, None]
        slots_cand = (cur_slots + slot_alpha * (refined_slots - cur_slots)).to(dtype=st_dtype)

        # 6. Prompt Injection (Zero GT target leakage; 0 graph breaks under compile)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt_bk = mask_encoder(
                f16_bk,
                p_m_bk,
                p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype)
            v_prompt_2d = v_prompt_bk.reshape(b, k, d, h16, w16)
            pm_16 = F.interpolate(p_m_bk, size=(h16, w16), mode="bilinear", align_corners=False)
            prompt_ptr_cand = self._extract_obj_pointer(v_prompt_bk, pm_16, b, k, st_dtype)
            prompt_slots_cand = (init_slots + prompt_ptr_cand).to(dtype=st_dtype)

            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt_2d, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt_2d, sensory_cand.reshape(b, k, d, h16, w16))
            slots_after_prompt = torch.where(hp_mask[:, :, None, None], prompt_slots_cand, slots_cand)
        else:
            v_prompt_2d = None
            prompt_ptr_cand = None
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)
            slots_after_prompt = slots_cand

        # 7. High-Res Mask Decoding + Multi-Object Bayes Soft-Aggregation
        obj_logits, aux_obj_8 = mask_decoder(
            readout=readout,
            f16=f16,
            p8=p8,
            p4=p4,
            out_hw=out_hw,
            return_aux=return_aux,
        )
        new_seen = state.has_seen | hp_mask
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )

        # 8. Update Permanent Prompt Slot & Permanent Prompt Pointer
        if v_prompt_2d is not None and prompt_ptr_cand is not None:
            v_prompt_tok = v_prompt_2d.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_prompt_ptr = torch.where(hp_tok, prompt_ptr_cand, prompt_ptr)
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_prompt_ptr = prompt_ptr

        # 9. Multi-Horizon Memory + Object Pointer Bank Updates (Non-Prompt Seen Objects)
        eff_stride = max(int(mem_update_stride), 1)
        do_fifo_write = (eff_stride <= 1) or (state.step_idx % eff_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        if do_fifo_write and has_non_prompt:
            write_tick = state.step_idx // eff_stride
            probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
            v_pred_bk = mask_encoder(
                f16_bk,
                probs_bk,
                pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype)
            v_pred_tok_raw = v_pred_bk.reshape(b, k, d, n).transpose(-2, -1)

            # Differentiable occlusion-confidence value modulation
            conf_scale = (0.25 + 0.75 * occ_gate)[:, :, :, None]  # [B, K, 1, 1]
            inv_conf = (1.0 - occ_gate)[:, :, :, None]
            v_pred_tok = (v_pred_tok_raw * conf_scale + inv_conf * self.occ_null_val.to(dtype=st_dtype)).to(
                dtype=st_dtype
            )

            # A. Short-term recent FIFO (always tracks smooth motion, confidence-modulated)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [state.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)

            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, state.fifo_valid)

            # Visibility check for occlusion-protected long-term & pointer banks (pure GPU ops, 0 graph breaks!)
            probs_16 = F.interpolate(probs_bk, size=(h16, w16), mode="bilinear", align_corners=False)
            fg_peak = probs_16.reshape(b, k, n).amax(dim=-1)  # [B, K]

            # B. Long-term strided persistent spatial memory (cadence: write_tick % long_stride == 1)
            do_long_cadence = (self.long_term_stride <= 1) or (write_tick % self.long_term_stride == 1)
            if do_long_cadence:
                is_vis_long = (fg_peak >= self.occ_write_thresh) | (~state.long_valid.any(dim=-1))
                long_upd_mask = non_prompt_seen & is_vis_long
                if self.max_long_frames > 1:
                    pushed_lk = torch.cat([long_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                    pushed_lv = torch.cat([long_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                    pushed_lval = torch.cat(
                        [state.long_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                        dim=2,
                    )
                else:
                    pushed_lk = k_bk.unsqueeze(2)
                    pushed_lv = v_pred_tok.unsqueeze(2)
                    pushed_lval = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
                next_long_k = torch.where(long_upd_mask[:, :, None, None, None], pushed_lk, long_k)
                next_long_v = torch.where(long_upd_mask[:, :, None, None, None], pushed_lv, long_v)
                next_long_valid = torch.where(long_upd_mask[:, :, None], pushed_lval, state.long_valid)
            else:
                next_long_k = long_k
                next_long_v = long_v
                next_long_valid = state.long_valid

            # C. SAM-2 long-horizon object pointer bank (cadence: write_tick % ptr_stride == 1)
            do_ptr_cadence = (self.ptr_stride <= 1) or (write_tick % self.ptr_stride == 1)
            if do_ptr_cadence:
                pred_ptr_raw = self._extract_obj_pointer(v_pred_bk, probs_16, b, k, st_dtype)
                pred_ptr = (pred_ptr_raw * conf_scale + inv_conf * self.no_obj_ptr.to(dtype=st_dtype)).to(
                    dtype=st_dtype
                )
                is_vis_ptr = (fg_peak >= self.occ_write_thresh) | (~state.hist_ptr_valid.any(dim=-1))
                ptr_upd_mask = non_prompt_seen & is_vis_ptr
                if self.max_ptr_history > 1:
                    pushed_ptr = torch.cat([hist_ptr[:, :, 1:], pred_ptr], dim=2)
                    pushed_pval = torch.cat(
                        [state.hist_ptr_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                        dim=2,
                    )
                else:
                    pushed_ptr = pred_ptr
                    pushed_pval = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
                next_hist_ptr = torch.where(ptr_upd_mask[:, :, None, None], pushed_ptr, hist_ptr)
                next_hist_ptr_valid = torch.where(ptr_upd_mask[:, :, None], pushed_pval, state.hist_ptr_valid)
            else:
                next_hist_ptr = hist_ptr
                next_hist_ptr_valid = state.hist_ptr_valid
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = state.fifo_valid
            next_long_k = long_k
            next_long_v = long_v
            next_long_valid = state.long_valid
            next_hist_ptr = hist_ptr
            next_hist_ptr_valid = state.hist_ptr_valid

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)
        next_obj_slots = torch.where(new_seen[:, :, None, None], slots_after_prompt, state.obj_slots.to(dtype=st_dtype))

        next_state = MemAttnStateV2(
            prompt_k=next_prompt_k.to(dtype=st_dtype),
            prompt_v=next_prompt_v.to(dtype=st_dtype),
            fifo_k=next_fifo_k.to(dtype=st_dtype),
            fifo_v=next_fifo_v.to(dtype=st_dtype),
            fifo_valid=next_fifo_valid,
            long_k=next_long_k.to(dtype=st_dtype),
            long_v=next_long_v.to(dtype=st_dtype),
            long_valid=next_long_valid,
            prompt_ptr=next_prompt_ptr.to(dtype=st_dtype),
            hist_ptr=next_hist_ptr.to(dtype=st_dtype),
            hist_ptr_valid=next_hist_ptr_valid,
            obj_slots=next_obj_slots.to(dtype=st_dtype),
            has_seen=new_seen,
            sensory=next_sensory.to(dtype=st_dtype),
            step_idx=state.step_idx + 1,
        )
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        return logits, obj_logits, aux_logits_8, next_state

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[MemAttnStateV2] = None,
        return_mem_features: bool = False,
    ) -> Tuple[Any, ...]:
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        if state is None:
            st_dtype = (
                torch.get_autocast_dtype("cuda")
                if (f16_seq.is_cuda and torch.is_autocast_enabled("cuda"))
                else f16_seq.dtype
            )
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            any_prompt_per_t = [True] * t
            any_non_prompt_per_t = [True] * t
        else:
            if valid_objects is not None:
                hp_valid = has_prompt.to(dtype=torch.bool) & valid_objects.to(dtype=torch.bool).unsqueeze(1)
            else:
                hp_valid = has_prompt.to(dtype=torch.bool)
            seen_prefix = (hp_valid.to(torch.int32).cumsum(dim=1) > 0) | state.has_seen[:, None, :]
            non_p_all = seen_prefix & (~hp_valid)
            flags_cpu = (
                torch.stack([hp_valid.any(dim=(0, 2)), non_p_all.any(dim=(0, 2))], dim=0)
                .cpu()
                .tolist()
            )
            any_prompt_per_t = [bool(v) for v in flags_cpu[0]]
            any_non_prompt_per_t = [bool(v) for v in flags_cpu[1]]

        logits_list: List[torch.Tensor] = []
        obj_list: List[torch.Tensor] = []
        aux_list: List[torch.Tensor] = []
        mem_list: List[torch.Tensor] = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
            )
            if return_mem_features:
                logits_t, obj_t, aux_t, state, readout_t = step_out
                mem_list.append(readout_t)
            else:
                logits_t, obj_t, aux_t, state = step_out
            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        if return_mem_features:
            mem_seq = torch.stack(mem_list, dim=1)  # [B, T, K, 256, H16, W16]
            return logits_seq, obj_seq, aux_seq, state, mem_seq
        return logits_seq, obj_seq, aux_seq, state


# ---------------------------------------------------------------------------
# Wave-12 Explicit s16 Frame-to-Anchor + Frame-to-Prev Correspondence (AnchorCorrS16)
# ---------------------------------------------------------------------------


def _dual_area_max_mask(mask_bk: torch.Tensor, h_out: int, w_out: int) -> torch.Tensor:
    """Downsample `[N_bk, 1, H, W]` binary/prob mask to `[N_bk, 2, h_out, w_out]` = `[area, max]`.

    Preserves 1-pixel tiny objects (e.g. MOSE/FRED) via the max-pool channel alongside smooth area.
    """
    m = mask_bk.float()
    area = F.interpolate(m, size=(h_out, w_out), mode="area")
    max_p = F.adaptive_max_pool2d(m, output_size=(h_out, w_out))
    return torch.cat([area, max_p], dim=1)


def _make_norm_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Normalized 2D coordinates `[-1, 1]` of shape `[1, h*w, 2]` in FP32 (torch.compile safe)."""
    ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(1, h * w, 2)


@dataclass
class AnchorCorrS16State:
    """Strictly causal bounded `O(1)` streaming state for AnchorCorrS16."""

    anchor_phi: torch.Tensor   # [B, K, N, C_corr] unit-L2 normalized anchor descriptors
    anchor_mask: torch.Tensor  # [B, K, N, 2] dual [area, max] anchor prompt masks
    prev_phi: torch.Tensor     # [B, N, C_corr] shared object-agnostic previous-frame descriptor
    prev_mask: torch.Tensor    # [B, K, N, 2] previous-frame dual [area, max] object masks
    has_prev: torch.Tensor     # [B, K] bool (True once object was seen on a prior frame)


@dataclass
class Corr16MemAttnState:
    """Combined streaming state: MemAttnState + AnchorCorrS16State."""

    mem_state: MemAttnState
    corr_state: AnchorCorrS16State


class AnchorCorrS16(nn.Module):
    """Explicit s16 Frame-to-Anchor + Frame-to-Prev Dual-Softmax Correspondence with Dustbin.

    Produces 17 crisp geometric correspondence channels per object at `1/16`:
      - Anchor (9ch): `p_warp (2), u_flow (2), fg_bg_margin (1), s_fg_max (1), s_bg_max (1),
                       p_dust (1), p_cycle (1)`
      - Prev   (8ch): `p_warp (2), u_flow (2), fg_bg_margin (1), s_fg_max (1),
                       p_dust (1), p_cycle (1)`
    """

    CORR_CHANNELS: int = 17

    def __init__(
        self,
        mem_dim: int = 256,
        corr_dim: int = 128,
        max_full_tokens: int = 2048,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.corr_dim = int(corr_dim)
        self.max_full_tokens = int(max_full_tokens)

        self.corr_proj = nn.Sequential(
            nn.Conv2d(self.mem_dim, self.corr_dim, kernel_size=1, bias=False),
            LayerNorm2d(self.corr_dim),
        )
        # Learnable temperature + dustbin sinks (strictly AdamW, no WD, no Muon)
        self.logit_scale_anc = nn.Parameter(torch.tensor(math.log(14.0)))
        self.dustbin_cos_anc = nn.Parameter(torch.tensor(0.35))
        self.logit_scale_prev = nn.Parameter(torch.tensor(math.log(14.0)))
        self.dustbin_cos_prev = nn.Parameter(torch.tensor(0.35))

        # Query-conditioning + readout-refinement fusion heads
        self.corr_q_fuse = nn.Sequential(
            nn.Conv2d(self.CORR_CHANNELS, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            nn.Conv2d(64, self.mem_dim, kernel_size=1, bias=False),
        )
        self.corr_out_fuse = nn.Sequential(
            nn.Conv2d(self.CORR_CHANNELS, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(128), 128),
            nn.GELU(),
            nn.Conv2d(128, self.mem_dim, kernel_size=1, bias=False),
        )
        self.corr_q_gamma = nn.Parameter(torch.tensor(0.1))
        self.corr_out_gamma = nn.Parameter(torch.tensor(0.1))

        for p in (
            self.logit_scale_anc,
            self.dustbin_cos_anc,
            self.logit_scale_prev,
            self.dustbin_cos_prev,
            self.corr_q_gamma,
            self.corr_out_gamma,
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def _effective_hw(self, h16: int, w16: int) -> Tuple[int, int]:
        """Cap correspondence grid to `<= max_full_tokens` (`1080p` safety; exact s16 for `<= 480p`)."""
        hc, wc = h16, w16
        while hc * wc > self.max_full_tokens and (hc > 2 or wc > 2):
            hc = max((hc + 1) // 2, 1)
            wc = max((wc + 1) // 2, 1)
        return hc, wc

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AnchorCorrS16State:
        hc, wc = self._effective_hw(h16, w16)
        nc = hc * wc
        return AnchorCorrS16State(
            anchor_phi=torch.zeros((batch_size, num_objects, nc, self.corr_dim), device=device, dtype=dtype),
            anchor_mask=torch.zeros((batch_size, num_objects, nc, 2), device=device, dtype=dtype),
            prev_phi=torch.zeros((batch_size, nc, self.corr_dim), device=device, dtype=dtype),
            prev_mask=torch.zeros((batch_size, num_objects, nc, 2), device=device, dtype=dtype),
            has_prev=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
        )

    def encode_phi(self, f16: torch.Tensor, st_dtype: torch.dtype) -> Tuple[torch.Tensor, int, int]:
        """Compute L2-normalized correspondence descriptors `[B, N_c, C_corr]` at effective grid `(hc, wc)`."""
        b, _, h16, w16 = f16.shape
        hc, wc = self._effective_hw(h16, w16)
        feat = self.corr_proj(f16)
        if (hc, wc) != (h16, w16):
            feat = F.interpolate(feat, size=(hc, wc), mode="bilinear", align_corners=False)
        phi = feat.reshape(b, self.corr_dim, hc * wc).transpose(1, 2)  # [B, N_c, C_corr]
        phi = F.normalize(phi.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=st_dtype)
        return phi, hc, wc

    def compute_correspondence_maps(
        self,
        phi_cur: torch.Tensor,       # [B, N_c, C_corr]
        state: AnchorCorrS16State,
        has_seen: torch.Tensor,      # [B, K] bool
        hc: int,
        wc: int,
        h16: int,
        w16: int,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute `[B*K, 17, H16, W16]` strictly-causal Anchor + Prev correspondence maps."""
        b, nc, c_corr = phi_cur.shape
        k = has_seen.shape[1]
        bk = b * k
        coords = _make_norm_coords(hc, wc, phi_cur.device)  # [1, N_c, 2] FP32

        # --- Branch A: Frame-to-Anchor (per-object permanent prompt anchor) ---
        phi_cur_bk = phi_cur.unsqueeze(1).expand(b, k, nc, c_corr).reshape(bk, nc, c_corr).float().contiguous()
        anc_phi_bk_t = state.anchor_phi.to(dtype=st_dtype).reshape(bk, nc, c_corr).float().transpose(1, 2).contiguous()
        anc_mask_bk = state.anchor_mask.float().reshape(bk, nc, 2).contiguous()  # [BK, N_c, 2]

        # Stability (D1): true FP32 cosine scores (autocast would silently round `bmm` to bf16 before x logit_scale)
        with torch.amp.autocast(device_type=phi_cur_bk.device.type, enabled=False):
            cos_anc = torch.bmm(phi_cur_bk, anc_phi_bk_t)  # [BK, N_c, N_c] FP32
        scale_anc = self.logit_scale_anc.float().exp().clamp(max=50.0)
        sim_anc = cos_anc * scale_anc
        z_dust_anc = self.dustbin_cos_anc.float().clamp(-0.5, 0.95) * scale_anc
        dust_col_a = z_dust_anc.view(1, 1, 1).expand(bk, nc, 1)

        attn_ext_a = torch.softmax(torch.cat([sim_anc, dust_col_a], dim=-1), dim=-1)
        attn_a = attn_ext_a[..., :nc].contiguous()  # [BK, N_c, N_c] FP32
        p_dust_a = attn_ext_a[..., nc:]             # [BK, N_c, 1]

        # Stability (W25-AMP-2): keep FP32 mask warp & optical flow out of bf16 autocast
        coords_bk = coords.expand(bk, nc, 2).contiguous()
        with torch.amp.autocast(device_type=attn_a.device.type, enabled=False):
            p_warp_a = torch.bmm(attn_a, anc_mask_bk)  # [BK, N_c, 2]
            # Exact dustbin-weighted displacement E[y - x] (division-free: -> 0 smoothly as p_dust -> 1)
            u_flow_a = torch.bmm(attn_a, coords_bk) - (1.0 - p_dust_a) * coords_bk  # [BK, N_c, 2]

        # Exact FG-vs-BG margin (safe on 1px / empty / full masks)
        fg_a = (anc_mask_bk[..., 1] > 0.05).unsqueeze(1)  # [BK, 1, N_c]
        bg_a = ~fg_a
        has_fg_a = fg_a.any(dim=-1, keepdim=True)         # [BK, 1, 1]
        has_bg_a = bg_a.any(dim=-1, keepdim=True)
        z_one = cos_anc.new_zeros((bk, nc, 1))
        s_fg_a = torch.where(has_fg_a, cos_anc.masked_fill(~fg_a, -2.0).amax(dim=-1, keepdim=True), z_one)
        s_bg_a = torch.where(has_bg_a, cos_anc.masked_fill(~bg_a, -2.0).amax(dim=-1, keepdim=True), z_one)
        margin_a = torch.where(has_fg_a & has_bg_a, s_fg_a - s_bg_a, z_one)

        a_rev_a = torch.softmax(sim_anc, dim=-2)
        p_cycle_a = (attn_a * a_rev_a).sum(dim=-1, keepdim=True)  # [BK, N_c, 1]

        anc_feats = torch.cat(
            [p_warp_a, u_flow_a, margin_a, s_fg_a, s_bg_a, p_dust_a, p_cycle_a], dim=-1
        )  # [BK, N_c, 9]
        seen_bk = has_seen.reshape(bk, 1, 1)
        anc_feats = torch.where(seen_bk, anc_feats, torch.zeros_like(anc_feats))

        # --- Branch B: Frame-to-Prev (O(1) in K shared descriptor similarity) ---
        phi_cur_f = phi_cur.float().contiguous()
        prev_phi_t = state.prev_phi.to(dtype=st_dtype).float().transpose(1, 2).contiguous()  # [B, C_corr, N_c]
        # Stability (D1): true FP32 cosine scores under autocast
        with torch.amp.autocast(device_type=phi_cur_f.device.type, enabled=False):
            cos_prev_b = torch.bmm(phi_cur_f, prev_phi_t)  # [B, N_c, N_c] FP32
        scale_prev = self.logit_scale_prev.float().exp().clamp(max=50.0)
        sim_prev_b = cos_prev_b * scale_prev
        z_dust_prev = self.dustbin_cos_prev.float().clamp(-0.5, 0.95) * scale_prev
        dust_col_p = z_dust_prev.view(1, 1, 1).expand(b, nc, 1)

        attn_ext_p = torch.softmax(torch.cat([sim_prev_b, dust_col_p], dim=-1), dim=-1)
        attn_p_b = attn_ext_p[..., :nc].contiguous()  # [B, N_c, N_c]
        p_dust_p_b = attn_ext_p[..., nc:]             # [B, N_c, 1]
        a_rev_p_b = torch.softmax(sim_prev_b, dim=-2)
        p_cycle_p_b = (attn_p_b * a_rev_p_b).sum(dim=-1, keepdim=True)  # [B, N_c, 1]

        coords_b = coords.expand(b, nc, 2).contiguous()
        prev_mask_b = state.prev_mask.float().contiguous()  # [B, K, N_c, 2]
        with torch.amp.autocast(device_type=attn_p_b.device.type, enabled=False):
            u_flow_p_b = torch.bmm(attn_p_b, coords_b) - (1.0 - p_dust_p_b) * coords_b  # [B, N_c, 2]
            p_warp_p = torch.einsum("bij,bkjc->bkic", attn_p_b, prev_mask_b).reshape(bk, nc, 2)

        cos_prev_bk = cos_prev_b.unsqueeze(1).expand(b, k, nc, nc).reshape(bk, nc, nc)
        fg_p = (prev_mask_b[..., 1].reshape(bk, nc) > 0.05).unsqueeze(1)  # [BK, 1, N_c]
        bg_p = ~fg_p
        has_fg_p = fg_p.any(dim=-1, keepdim=True)
        has_bg_p = bg_p.any(dim=-1, keepdim=True)
        s_fg_p = torch.where(has_fg_p, cos_prev_bk.masked_fill(~fg_p, -2.0).amax(dim=-1, keepdim=True), z_one)
        s_bg_p = torch.where(has_bg_p, cos_prev_bk.masked_fill(~bg_p, -2.0).amax(dim=-1, keepdim=True), z_one)
        margin_p = torch.where(has_fg_p & has_bg_p, s_fg_p - s_bg_p, z_one)

        u_flow_p = u_flow_p_b.unsqueeze(1).expand(b, k, nc, 2).reshape(bk, nc, 2)
        p_dust_p = p_dust_p_b.unsqueeze(1).expand(b, k, nc, 1).reshape(bk, nc, 1)
        p_cycle_p = p_cycle_p_b.unsqueeze(1).expand(b, k, nc, 1).reshape(bk, nc, 1)

        prev_feats = torch.cat(
            [p_warp_p, u_flow_p, margin_p, s_fg_p, p_dust_p, p_cycle_p], dim=-1
        )  # [BK, N_c, 8]
        prev_ok_bk = state.has_prev.reshape(bk, 1, 1)
        prev_feats = torch.where(prev_ok_bk, prev_feats, torch.zeros_like(prev_feats))

        corr_2d = (
            torch.cat([anc_feats, prev_feats], dim=-1)
            .transpose(1, 2)
            .reshape(bk, self.CORR_CHANNELS, hc, wc)
            .to(dtype=st_dtype)
        )
        if (hc, wc) != (h16, w16):
            corr_2d = F.interpolate(corr_2d, size=(h16, w16), mode="bilinear", align_corners=False)
        return corr_2d

    def fuse_query_and_readout(self, corr_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project `[BK, 17, H16, W16]` -> `(q_delta [BK, H16*W16, D], out_delta [BK, D, H16, W16])`."""
        bk, _, h16, w16 = corr_2d.shape
        q_2d = self.corr_q_fuse(corr_2d) * self.corr_q_gamma.to(dtype=corr_2d.dtype)
        q_tok = q_2d.reshape(bk, self.mem_dim, h16 * w16).transpose(1, 2)
        out_2d = self.corr_out_fuse(corr_2d) * self.corr_out_gamma.to(dtype=corr_2d.dtype)
        return q_tok, out_2d


class MemoryBankAttentionPropagatorCorr16(MemoryBankAttentionPropagator):
    """Drop-in MemoryBankAttentionPropagator subclass augmented with explicit `AnchorCorrS16`.

    Inherits `key_enc`, `query_enc`, `layers`, `obj_summary`, `sensory_gru`, `sensory_fuse`, and
    `slot_time_emb` directly (0 duplicate `state_dict` keys, 100% `_apply_regional_compile` parity,
    warm-start compatible with `vid_hhha_st_heavy_128m` via `strict=False`), 0 graph breaks,
    `<5e-4` FP32 streaming parity, and `<= 7 MB/obj` `bf16` state.
    """

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        max_corr_tokens: int = 2048,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
        )
        self.corr16 = AnchorCorrS16(
            mem_dim=mem_dim,
            corr_dim=corr_dim,
            max_full_tokens=max_corr_tokens,
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Corr16MemAttnState:
        return Corr16MemAttnState(
            mem_state=super().init_state(batch_size, num_objects, h16, w16, device, dtype),
            corr_state=self.corr16.init_state(batch_size, num_objects, h16, w16, device, dtype),
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: Corr16MemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (f16.is_cuda and torch.is_autocast_enabled("cuda"))
            else f16.dtype
        )
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state

        # 1. Explicit s16 Frame-to-Anchor + Frame-to-Prev Correspondence
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur,
            state=c_st,
            has_seen=m_st.has_seen,
            hc=hc,
            wc=wc,
            h16=h16,
            w16=w16,
            st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_query_and_readout(corr_2d)

        # 2. Standard MemAttn readout conditioned on AnchorCorrS16 query & readout deltas
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk,
                p_m_bk,
                p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc)
                .reshape(b, k, 2, nc)
                .transpose(-2, -1)
                .to(dtype=st_dtype)
            )
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 4. High-Res Mask Decoding + Multi-Object Bayes Soft-Aggregation
        new_seen = m_st.has_seen | hp_mask
        if getattr(mask_decoder, "accepts_competition_masks", False):
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout,
                f16=f16,
                p8=p8,
                p4=p4,
                out_hw=out_hw,
                return_aux=return_aux,
                valid_objects=valid_objects,
                seen_objects=new_seen,
            )
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout,
                f16=f16,
                p8=p8,
                p4=p4,
                out_hw=out_hw,
                return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )

        # 5. Update Permanent Prompt Slots & Permanent Anchor Correspondence State
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)

            phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        # 6. Update FIFO Memory & Previous-Frame Correspondence Mask
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc)
            .reshape(b, k, 2, nc)
            .transpose(-2, -1)
            .to(dtype=st_dtype)
        )
        if prompt_dual is not None:
            cur_dual = torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
        else:
            cur_dual = pred_dual
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk,
                probs_bk,
                pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_tok = v_pred.reshape(b, k, d, n).transpose(-2, -1)

            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)

            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = Corr16MemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=AnchorCorrS16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
            ),
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state, next_state, hp_mask, non_prompt_seen if (do_fifo_write and has_non_prompt) else None, probs
            )
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        return logits, obj_logits, aux_logits_8, next_state

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[Corr16MemAttnState] = None,
        return_mem_features: bool = False,
    ) -> Tuple[Any, ...]:
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        state_was_none = state is None
        if state is None:
            st_dtype = (
                torch.get_autocast_dtype("cuda")
                if (f16_seq.is_cuda and torch.is_autocast_enabled("cuda"))
                else f16_seq.dtype
            )
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        any_prompt_per_t, any_non_prompt_per_t, fifo_bounds = self._compute_clip_hints(
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            has_seen_init=state.mem_state.has_seen,
            fifo_valid_init=state.mem_state.fifo_valid,
            state_was_none=state_was_none,
            init_step_idx=state.mem_state.step_idx,
            mem_update_stride=mem_update_stride,
        )

        logits_list: List[torch.Tensor] = []
        obj_list: List[torch.Tensor] = []
        aux_list: List[torch.Tensor] = []
        mem_list: List[torch.Tensor] = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
                max_active_fifo_hint=fifo_bounds[idx],
            )
            if return_mem_features:
                logits_t, obj_t, aux_t, state, readout_t = step_out
                mem_list.append(readout_t)
            else:
                logits_t, obj_t, aux_t, state = step_out
            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        if return_mem_features:
            mem_seq = torch.stack(mem_list, dim=1)
            return logits_seq, obj_seq, aux_seq, state, mem_seq
        return logits_seq, obj_seq, aux_seq, state


# ---------------------------------------------------------------------------
# Wave-14: MFBankCorr16 (t_anchor + t_prev + Occlusion-Frozen t_prev_vis + 7x7 Local4DCorr)
# ---------------------------------------------------------------------------


@dataclass
class MFBankCorr16State(AnchorCorrS16State):
    """Streaming state for `MFBankCorr16` (`t_anchor` + `t_prev` + occlusion-frozen `t_prev_vis`)."""

    prev_vis_phi: torch.Tensor   # [B, K, N_c, C_corr] in streaming dtype
    prev_vis_mask: torch.Tensor  # [B, K, N_c, 2] in streaming dtype
    has_prev_vis: torch.Tensor   # [B, K] bool
    prev_vis_age: torch.Tensor   # [B, K] int32


class MFBankCorr16(AnchorCorrS16):
    """Wave-14 Multi-Frame Bank + 7x7 Local 4D Correspondence at s16 (subclasses AnchorCorrS16).

    Adds 25 zero-gated channels (`10ch t_prev_vis` + `15ch 7x7 Local4DCorr`) on top of the exact
    17ch `AnchorCorrS16` path -> 0 duplicate keys, +0.062M params, +0.24 MB/obj bf16 state
    (6.81 MB/obj total), and exact `0.00e+00` Step-0 warm-start from any Wave-12/13 corr16 ckpt!
    """

    LOCAL_RADIUS: int = 3
    LOCAL_K: int = 7
    LOCAL_NUM_OFFSETS: int = 49
    LOCAL_EMB_DIM: int = 8
    MF_EXTRA_CHANNELS: int = 25

    def __init__(
        self,
        mem_dim: int = 256,
        corr_dim: int = 128,
        max_full_tokens: int = 2048,
    ) -> None:
        super().__init__(mem_dim=mem_dim, corr_dim=corr_dim, max_full_tokens=max_full_tokens)

        self.logit_scale_vis = nn.Parameter(torch.tensor(math.log(12.0)))
        self.dustbin_cos_vis = nn.Parameter(torch.tensor(0.20))
        self.logit_scale_loc = nn.Parameter(torch.tensor(math.log(12.0)))
        for p in (self.logit_scale_vis, self.dustbin_cos_vis, self.logit_scale_loc):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

        self.local_4d_proj = nn.Conv2d(self.LOCAL_NUM_OFFSETS, self.LOCAL_EMB_DIM, kernel_size=1, bias=False)
        self.local_4d_proj.weight._no_muon = True  # type: ignore[attr-defined]

        r = self.LOCAL_RADIUS
        dys = torch.arange(-r, r + 1, dtype=torch.float32) / float(r)
        dxs = torch.arange(-r, r + 1, dtype=torch.float32) / float(r)
        gy, gx = torch.meshgrid(dys, dxs, indexing="ij")
        self.register_buffer("_loc_offsets", torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=0), persistent=False)

        self.mf_q_proj = nn.Sequential(
            nn.Conv2d(self.MF_EXTRA_CHANNELS, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            nn.Conv2d(64, mem_dim, kernel_size=1, bias=False),
        )
        self.mf_out_proj = nn.Sequential(
            nn.Conv2d(self.MF_EXTRA_CHANNELS, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(64), 64),
            nn.GELU(),
            nn.Conv2d(64, mem_dim, kernel_size=1, bias=False),
        )
        self.mf_q_gamma = nn.Parameter(torch.tensor(0.0))
        self.mf_out_gamma = nn.Parameter(torch.tensor(0.0))
        for p in (self.mf_q_gamma, self.mf_out_gamma):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MFBankCorr16State:
        hc, wc = self._effective_hw(h16, w16)
        nc = hc * wc
        return MFBankCorr16State(
            anchor_phi=torch.zeros((batch_size, num_objects, nc, self.corr_dim), device=device, dtype=dtype),
            anchor_mask=torch.zeros((batch_size, num_objects, nc, 2), device=device, dtype=dtype),
            prev_phi=torch.zeros((batch_size, nc, self.corr_dim), device=device, dtype=dtype),
            prev_mask=torch.zeros((batch_size, num_objects, nc, 2), device=device, dtype=dtype),
            has_prev=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
            prev_vis_phi=torch.zeros((batch_size, num_objects, nc, self.corr_dim), device=device, dtype=dtype),
            prev_vis_mask=torch.zeros((batch_size, num_objects, nc, 2), device=device, dtype=dtype),
            has_prev_vis=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
            prev_vis_age=torch.zeros((batch_size, num_objects), device=device, dtype=torch.int32),
        )

    def _compute_local_4d_volume(
        self,
        phi_cur_2d: torch.Tensor,
        prev_phi_2d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, hc, wc = phi_cur_2d.shape
        r = self.LOCAL_RADIUS
        if is_triton_local_corr_enabled() and phi_cur_2d.is_cuda:
            sims = triton_local_corr4d(phi_cur_2d, prev_phi_2d, radius=r, dilation=1)
            valids = get_local_corr_in_bounds(hc, wc, radius=r, dilation=1, device=phi_cur_2d.device)
            return sims, valids
        k_sz = self.LOCAL_K
        prev_pad = F.pad(prev_phi_2d, (r, r, r, r))
        ones_pad = F.pad(torch.ones((1, 1, hc, wc), device=phi_cur_2d.device, dtype=torch.float32), (r, r, r, r))
        sims_l: List[torch.Tensor] = []
        valids_l: List[torch.Tensor] = []
        for dy in range(k_sz):
            for dx in range(k_sz):
                sims_l.append((phi_cur_2d * prev_pad[:, :, dy : dy + hc, dx : dx + wc]).sum(dim=1))
                valids_l.append(ones_pad[:, 0, dy : dy + hc, dx : dx + wc] > 0.5)
        return torch.stack(sims_l, dim=1).contiguous(), torch.stack(valids_l, dim=1).contiguous()

    def compute_mf_extra_maps(
        self,
        phi_cur: torch.Tensor,
        state: MFBankCorr16State,
        hc: int,
        wc: int,
        h16: int,
        w16: int,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        b, nc, c_corr = phi_cur.shape
        k = state.has_prev_vis.shape[1]
        bk = b * k
        coords = _make_norm_coords(hc, wc, phi_cur.device)
        z_one = phi_cur.new_zeros((bk, nc, 1), dtype=torch.float32)

        # Branch C: Occlusion-Frozen `t_prev_vis` (10ch)
        phi_cur_bk = phi_cur.unsqueeze(1).expand(b, k, nc, c_corr).reshape(bk, nc, c_corr).float().contiguous()
        vis_phi_bk_t = (
            state.prev_vis_phi.to(dtype=st_dtype).reshape(bk, nc, c_corr).float().transpose(1, 2).contiguous()
        )
        vis_mask_bk = state.prev_vis_mask.float().reshape(bk, nc, 2).contiguous()

        # Stability (D1): true FP32 cosine scores under autocast
        with torch.amp.autocast(device_type=phi_cur_bk.device.type, enabled=False):
            cos_vis = torch.bmm(phi_cur_bk, vis_phi_bk_t)  # FP32
        scale_vis = self.logit_scale_vis.float().exp().clamp(max=50.0)
        sim_vis = cos_vis * scale_vis
        z_dust_vis = self.dustbin_cos_vis.float().clamp(-0.5, 0.95) * scale_vis
        dust_col_v = z_dust_vis.view(1, 1, 1).expand(bk, nc, 1)

        attn_ext_v = torch.softmax(torch.cat([sim_vis, dust_col_v], dim=-1), dim=-1)
        attn_v = attn_ext_v[..., :nc].contiguous()
        p_dust_v = attn_ext_v[..., nc:]

        # Stability (W25-AMP-3): keep FP32 prev_vis warp & flow out of bf16 autocast
        coords_bk = coords.expand(bk, nc, 2).contiguous()
        with torch.amp.autocast(device_type=attn_v.device.type, enabled=False):
            p_warp_v = torch.bmm(attn_v, vis_mask_bk)
            u_flow_v = torch.bmm(attn_v, coords_bk) - (1.0 - p_dust_v) * coords_bk

        fg_v = (vis_mask_bk[..., 1] > 0.05).unsqueeze(1)
        bg_v = ~fg_v
        has_fg_v = fg_v.any(dim=-1, keepdim=True)
        has_bg_v = bg_v.any(dim=-1, keepdim=True)
        s_fg_v = torch.where(has_fg_v, cos_vis.masked_fill(~fg_v, -2.0).amax(dim=-1, keepdim=True), z_one)
        s_bg_v = torch.where(has_bg_v, cos_vis.masked_fill(~bg_v, -2.0).amax(dim=-1, keepdim=True), z_one)
        margin_v = torch.where(has_fg_v & has_bg_v, s_fg_v - s_bg_v, z_one)

        a_rev_v = torch.softmax(sim_vis, dim=-2)
        p_cycle_v = (attn_v * a_rev_v).sum(dim=-1, keepdim=True)

        recency = torch.exp(-state.prev_vis_age.float().clamp_min(0.0) / 8.0).reshape(bk, 1, 1).expand(bk, nc, 1)
        vis_feats = torch.cat(
            [p_warp_v, u_flow_v, margin_v, s_fg_v, s_bg_v, p_dust_v, p_cycle_v, recency], dim=-1
        )
        vis_feats = torch.where(state.has_prev_vis.reshape(bk, 1, 1), vis_feats, torch.zeros_like(vis_feats))
        vis_2d = vis_feats.transpose(1, 2).reshape(bk, 10, hc, wc)

        # Branch D: 7x7 (r=3) Local 4D Correlation (15ch, border-masked!)
        phi_cur_2d = phi_cur.float().transpose(1, 2).reshape(b, c_corr, hc, wc).contiguous()
        prev_phi_2d = state.prev_phi.to(dtype=st_dtype).float().transpose(1, 2).reshape(b, c_corr, hc, wc).contiguous()
        c_loc, valid_nb = self._compute_local_4d_volume(phi_cur_2d, prev_phi_2d)

        scale_loc = self.logit_scale_loc.float().exp().clamp(max=50.0)
        attn_loc = torch.softmax(c_loc.masked_fill(~valid_nb, -1e4) * scale_loc, dim=1)

        offsets_b = self._loc_offsets.to(device=phi_cur.device, dtype=torch.float32).unsqueeze(0).expand(b, 2, 49).contiguous()
        with torch.amp.autocast(device_type=offsets_b.device.type, enabled=False):
            loc_flow_b = torch.bmm(offsets_b, attn_loc.reshape(b, 49, nc).contiguous()).reshape(b, 2, hc, wc)
        loc_peak_b = c_loc.masked_fill(~valid_nb, -2.0).amax(dim=1, keepdim=True)
        loc_emb_b = self.local_4d_proj(c_loc.masked_fill(~valid_nb, 0.0).to(dtype=st_dtype).contiguous()).float()

        prev_mask_2d = (
            state.prev_mask.float().reshape(bk, nc, 2).transpose(1, 2).reshape(bk, 2, hc, wc).contiguous()
        )
        r = self.LOCAL_RADIUS
        pm_unf = F.unfold(F.pad(prev_mask_2d, (r, r, r, r)), kernel_size=self.LOCAL_K).reshape(
            bk, 2, self.LOCAL_NUM_OFFSETS, hc, wc
        )
        attn_loc_bk = attn_loc.unsqueeze(1).expand(b, k, self.LOCAL_NUM_OFFSETS, hc, wc).reshape(
            bk, self.LOCAL_NUM_OFFSETS, hc, wc
        )
        loc_warp = (attn_loc_bk.unsqueeze(1) * pm_unf).sum(dim=2)

        c_loc_bk = c_loc.unsqueeze(1).expand(b, k, self.LOCAL_NUM_OFFSETS, hc, wc).reshape(
            bk, self.LOCAL_NUM_OFFSETS, hc, wc
        )
        fg_loc = (pm_unf[:, 1] > 0.05) & valid_nb
        bg_loc = (~(pm_unf[:, 1] > 0.05)) & valid_nb
        has_fg_l = fg_loc.any(dim=1, keepdim=True)
        has_bg_l = bg_loc.any(dim=1, keepdim=True)
        z_sp = phi_cur.new_zeros((bk, 1, hc, wc), dtype=torch.float32)
        loc_s_fg = torch.where(has_fg_l, c_loc_bk.masked_fill(~fg_loc, -2.0).amax(dim=1, keepdim=True), z_sp)
        loc_s_bg = torch.where(has_bg_l, c_loc_bk.masked_fill(~bg_loc, -2.0).amax(dim=1, keepdim=True), z_sp)
        loc_margin = torch.where(has_fg_l & has_bg_l, loc_s_fg - loc_s_bg, z_sp)

        loc_flow = loc_flow_b.unsqueeze(1).expand(b, k, 2, hc, wc).reshape(bk, 2, hc, wc)
        loc_peak = loc_peak_b.unsqueeze(1).expand(b, k, 1, hc, wc).reshape(bk, 1, hc, wc)
        loc_emb = loc_emb_b.unsqueeze(1).expand(b, k, self.LOCAL_EMB_DIM, hc, wc).reshape(bk, self.LOCAL_EMB_DIM, hc, wc)

        loc_2d = torch.cat([loc_warp, loc_flow, loc_peak, loc_s_fg, loc_margin, loc_emb], dim=1)
        loc_2d = torch.where(state.has_prev.reshape(bk, 1, 1, 1), loc_2d, torch.zeros_like(loc_2d))

        extra_2d = torch.cat([vis_2d, loc_2d], dim=1).to(dtype=st_dtype)
        if (hc, wc) != (h16, w16):
            extra_2d = F.interpolate(extra_2d, size=(h16, w16), mode="bilinear", align_corners=False)
        return extra_2d.contiguous()

    def fuse_mf_query_and_readout(
        self,
        corr_2d: torch.Tensor,
        extra_2d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_tok, out_2d = self.fuse_query_and_readout(corr_2d)
        bk, _, h16, w16 = extra_2d.shape
        mf_q = self.mf_q_proj(extra_2d).to(dtype=q_tok.dtype)
        mf_q_tok = (mf_q * self.mf_q_gamma.to(dtype=q_tok.dtype)).reshape(bk, self.mem_dim, h16 * w16).transpose(1, 2)
        mf_out = self.mf_out_proj(extra_2d).to(dtype=out_2d.dtype) * self.mf_out_gamma.to(dtype=out_2d.dtype)
        return (q_tok + mf_q_tok).contiguous(), (out_2d + mf_out).contiguous()


class MemoryBankAttentionPropagatorMFCorr16(MemoryBankAttentionPropagatorCorr16):
    """`MemoryBankAttentionPropagatorCorr16` upgraded with `MFBankCorr16` (`t_anchor + t_prev + t_prev_vis + 7x7 Local4D`)."""

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            max_corr_tokens=max_corr_tokens,
        )
        self.corr16: MFBankCorr16 = MFBankCorr16(
            mem_dim=mem_dim,
            corr_dim=corr_dim,
            max_full_tokens=max_corr_tokens,
        )
        self.prev_vis_conf_thresh = float(prev_vis_conf_thresh)
        self.prev_vis_min_area = float(prev_vis_min_area)

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: Corr16MemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        assert isinstance(c_st, MFBankCorr16State)

        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_mf_query_and_readout(corr_2d, extra_2d)

        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        new_seen = m_st.has_seen | hp_mask
        if getattr(mask_decoder, "accepts_competition_masks", False):
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
            )
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )

        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        # Branchless occlusion-frozen `t_prev_vis` bank update
        max_p = pred_dual[..., 1].float().amax(dim=-1)
        if (hc, wc) == (h16, w16):
            area_s16 = pred_dual[..., 0].float().sum(dim=-1)
        else:
            area_s16 = probs_bk.float().sum(dim=(-2, -1)).reshape(b, k) * (1.0 / 256.0)
        is_conf_vis = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_tok = v_pred.reshape(b, k, d, n).transpose(-2, -1)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = Corr16MemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=MFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
            ),
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state, next_state, hp_mask, non_prompt_seen if (do_fifo_write and has_non_prompt) else None, probs
            )
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        return logits, obj_logits, aux_logits_8, next_state

# ---------------------------------------------------------------------------
# Wave-15: Test-Time Discriminative Fast-Weight DiscMFBankCorr16 + s8 Flow Warp
# ---------------------------------------------------------------------------


@dataclass
class DiscMFBankCorr16State(MFBankCorr16State):
    """Streaming state for `DiscMFBankCorr16`: adds compact O(D_p) fast weights + s8 previous prob."""

    disc_w: torch.Tensor         # [B, K, D_p] current unit-norm fast-weight vector in st_dtype
    disc_b: torch.Tensor         # [B, K, 1] current fast-weight bias in st_dtype
    disc_w0: torch.Tensor        # [B, K, D_p] frozen t=0 ETTT anchor weight in st_dtype
    disc_b0: torch.Tensor        # [B, K, 1] frozen t=0 ETTT anchor bias in st_dtype
    disc_cov_diag: torch.Tensor  # [B, K, D_p] diagonal Ridge-LDA inverse variance preconditioner
    prev_prob_s8: torch.Tensor   # [B, K, 2*H16, 2*W16] previous frame s8 probability map in st_dtype


def _warp_prev_mask_s8(
    prev_prob_s8: torch.Tensor,  # [B, K, H8_st, W8_st]
    corr_2d: torch.Tensor,       # [B*K, 17, H16, W16]
    has_prev: torch.Tensor,      # [B, K] bool
    h8: int,
    w8: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(HW) upsample s16 object-agnostic backward flow (`corr_2d[:, 11:13]`) & warp `prev_prob_s8` to `(h8, w8)`."""
    b, k, _, _ = prev_prob_s8.shape
    bk = b * k
    h16, w16 = corr_2d.shape[-2], corr_2d.shape[-1]

    # Recover shared object-agnostic backward flow & dustbin averaged across seen objects (safe if obj 0 is unseen!)
    corr_bk = corr_2d.reshape(b, k, 17, h16, w16).float()
    hp_f = has_prev.float().view(b, k, 1, 1, 1)
    hp_den = hp_f.sum(dim=1).clamp_min(1.0)  # [B, 1, 1, 1]
    flow_prev_16 = (corr_bk[:, :, 11:13] * hp_f).sum(dim=1) / hp_den  # [B, 2, H16, W16] = [dy, dx]
    p_dust_16 = (corr_bk[:, :, 15:16] * hp_f).sum(dim=1) / hp_den     # [B, 1, H16, W16]

    flow_s8 = F.interpolate(flow_prev_16, size=(h8, w8), mode="bilinear", align_corners=True)
    conf_s8 = (1.0 - F.interpolate(p_dust_16, size=(h8, w8), mode="bilinear", align_corners=True)).clamp(0.0, 1.0)

    # Exact align_corners=True interval-ratio rescale: 1 s16 cell = (h8 / h16) s8 pixels
    scale_y = (float(max(h16 - 1, 1)) / float(max(h16, 1))) * (float(max(h8, 1)) / float(max(h8 - 1, 1)))
    scale_x = (float(max(w16 - 1, 1)) / float(max(w16, 1))) * (float(max(w8, 1)) / float(max(w8 - 1, 1)))

    ys = torch.linspace(-1.0, 1.0, steps=h8, device=prev_prob_s8.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, steps=w8, device=prev_prob_s8.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    # F.grid_sample expects (x, y) in dim=-1; flow_s8[:, 0] = dy, flow_s8[:, 1] = dx
    grid_x = (xx.unsqueeze(0) + flow_s8[:, 1] * scale_x).clamp(-1.5, 1.5)
    grid_y = (yy.unsqueeze(0) + flow_s8[:, 0] * scale_y).clamp(-1.5, 1.5)
    grid = torch.stack([grid_x, grid_y], dim=-1).contiguous()  # [B, h8, w8, 2]

    # Warp ALL K objects simultaneously in one single kernel launch (K treated as channels)
    warped = F.grid_sample(
        prev_prob_s8.float().contiguous(),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )  # [B, K, h8, w8]

    hp_spatial = has_prev.float().view(b, k, 1, 1)
    warped_bk = (warped * hp_spatial).reshape(bk, 1, h8, w8).contiguous()
    conf_bk = (conf_s8.expand(b, k, h8, w8) * hp_spatial).reshape(bk, 1, h8, w8).contiguous()
    return warped_bk, conf_bk


def _masked_mean_var_fp32(w_norm: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stability (D4): FP32 two-pass weighted mean & centered variance, immune to autocast downcasts.

    `w_norm: [B, K, N]` (rows sum to 1 or 0), `z: [B, N, D]` -> `(mu, var)` each `[B, K, D]` in FP32 with
    `var = sum_n w_n (z_n - mu)^2 >= 0` computed AFTER centering (no `E[z^2] - mu^2` cancellation).
    """
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        w_f = w_norm.float().contiguous()
        z_f = z.float().contiguous()
        mu = torch.bmm(w_f, z_f)                                         # [B, K, D]
        centered_sq = (z_f.unsqueeze(1) - mu.unsqueeze(2)).square()       # [B, K, N, D]
        var = (w_f.unsqueeze(-1) * centered_sq).sum(dim=2).clamp_min(0.0)  # [B, K, D]
    return mu, var


class DiscMFBankCorr16(MFBankCorr16):
    """Wave-15 `MFBankCorr16` + Closed-Form Ridge-LDA & MIRAS-Yaad Huber/ETTT Fast-Weight Matcher."""

    DISC_CHANNELS: int = 6  # [s_cur_tanh, s_anc_tanh, margin_cur_tanh, margin_anc_tanh, p_disc, agree_disc]

    def __init__(
        self,
        mem_dim: int = 256,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_full_tokens: int = 2048,
    ) -> None:
        super().__init__(mem_dim=mem_dim, corr_dim=corr_dim, max_full_tokens=max_full_tokens)
        self.disc_dim = int(disc_dim)

        self.disc_proj = nn.Sequential(
            nn.Conv2d(mem_dim, self.disc_dim, kernel_size=1, bias=False),
            LayerNorm2d(self.disc_dim),
        )
        # Learnable fast-weight hyperparameters (ALL strictly AdamW, wd=0.0, no Muon!)
        self.disc_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # exp -> ~10.0
        self.disc_ridge_raw = nn.Parameter(torch.tensor(-2.0))              # (softplus + 0.02)/D_p -> ~0.0023 @ D_p=64
        self.disc_eta_raw = nn.Parameter(torch.tensor(-1.4))                # sigmoid * 0.5 -> ~0.10
        self.disc_el_raw = nn.Parameter(torch.tensor(-1.4))                 # sigmoid * 0.5 -> ~0.10
        self.disc_huber_raw = nn.Parameter(torch.tensor(0.0))               # softplus + 0.1 -> ~0.79
        self.disc_q_gamma = nn.Parameter(torch.tensor(0.0))
        self.disc_out_gamma = nn.Parameter(torch.tensor(0.0))
        for p in (
            self.disc_logit_scale,
            self.disc_ridge_raw,
            self.disc_eta_raw,
            self.disc_el_raw,
            self.disc_huber_raw,
            self.disc_q_gamma,
            self.disc_out_gamma,
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

        # Strictly original GroupNorm (NEVER RMSNorm2D!)
        self.disc_q_proj = nn.Sequential(
            nn.Conv2d(self.DISC_CHANNELS, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(32), 32),
            nn.GELU(),
            nn.Conv2d(32, mem_dim, kernel_size=1, bias=False),
        )
        self.disc_out_proj = nn.Sequential(
            nn.Conv2d(self.DISC_CHANNELS, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(32), 32),
            nn.GELU(),
            nn.Conv2d(32, mem_dim, kernel_size=1, bias=False),
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> DiscMFBankCorr16State:
        base = super().init_state(batch_size, num_objects, h16, w16, device, dtype)
        return DiscMFBankCorr16State(
            anchor_phi=base.anchor_phi,
            anchor_mask=base.anchor_mask,
            prev_phi=base.prev_phi,
            prev_mask=base.prev_mask,
            has_prev=base.has_prev,
            prev_vis_phi=base.prev_vis_phi,
            prev_vis_mask=base.prev_vis_mask,
            has_prev_vis=base.has_prev_vis,
            prev_vis_age=base.prev_vis_age,
            disc_w=torch.zeros((batch_size, num_objects, self.disc_dim), device=device, dtype=dtype),
            disc_b=torch.zeros((batch_size, num_objects, 1), device=device, dtype=dtype),
            disc_w0=torch.zeros((batch_size, num_objects, self.disc_dim), device=device, dtype=dtype),
            disc_b0=torch.zeros((batch_size, num_objects, 1), device=device, dtype=dtype),
            disc_cov_diag=torch.ones((batch_size, num_objects, self.disc_dim), device=device, dtype=dtype),
            prev_prob_s8=torch.zeros((batch_size, num_objects, max(h16 * 2, 1), max(w16 * 2, 1)), device=device, dtype=dtype),
        )

    def encode_disc_z(self, f16: torch.Tensor, hc: int, wc: int, st_dtype: torch.dtype) -> torch.Tensor:
        """Encode `[B, D, H16, W16]` -> unit-L2 `[B, hc*wc, disc_dim]` in `st_dtype`."""
        b, _, h16, w16 = f16.shape
        z = self.disc_proj(f16)
        if (hc, wc) != (h16, w16):
            z = F.interpolate(z, size=(hc, wc), mode="bilinear", align_corners=False)
        z_tok = z.reshape(b, self.disc_dim, hc * wc).transpose(1, 2)
        return _safe_l2_normalize(z_tok.float(), dim=-1).to(dtype=st_dtype).contiguous()

    def encode_disc_z_with_map(
        self, f16: torch.Tensor, hc: int, wc: int, st_dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, D, H16, W16]` -> `(z_cur [B, hc*wc, disc_dim], disc_map [B, disc_dim, H16, W16])` (both unit-L2)."""
        b, _, h16, w16 = f16.shape
        z_raw = self.disc_proj(f16)
        disc_map = _safe_l2_normalize(z_raw.float(), dim=1).to(dtype=st_dtype).contiguous()
        if (hc, wc) != (h16, w16):
            z_cap = F.interpolate(z_raw, size=(hc, wc), mode="bilinear", align_corners=False)
            z_tok = z_cap.reshape(b, self.disc_dim, hc * wc).transpose(1, 2)
            z_cur = _safe_l2_normalize(z_tok.float(), dim=-1).to(dtype=st_dtype).contiguous()
        else:
            z_cur = disc_map.reshape(b, self.disc_dim, h16 * w16).transpose(1, 2).contiguous()
        return z_cur, disc_map

    @staticmethod
    def _leave_one_out_margin(scores: torch.Tensor, has_vis: torch.Tensor) -> torch.Tensor:
        """Compute O(K) `scores - max_{j != k, vis} scores_j` with exact padded/unseen invariance."""
        b, k, nc = scores.shape
        if k <= 1:
            return scores
        s_masked = torch.where(has_vis.unsqueeze(-1), scores, torch.full_like(scores, -1e4))
        top2_v, top2_i = torch.topk(s_masked, k=2, dim=1)  # [B, 2, N_c]
        obj_idx = torch.arange(k, device=scores.device).view(1, k, 1)
        other_max = torch.where(obj_idx == top2_i[:, 0:1], top2_v[:, 1:2], top2_v[:, 0:1])
        seen_cnt = has_vis.to(dtype=torch.int32).sum(dim=1, keepdim=True)  # [B, 1]
        has_other = ((seen_cnt - has_vis.to(dtype=torch.int32)) > 0).unsqueeze(-1)  # [B, K, 1]
        other_max = torch.where(has_other, other_max, torch.zeros_like(other_max))
        return scores - other_max

    def compute_disc_maps(
        self,
        z_cur: torch.Tensor,          # [B, N_c, D_p]
        state: DiscMFBankCorr16State,
        hc: int,
        wc: int,
        h16: int,
        w16: int,
        st_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal read from fast-weight discriminator -> `(disc_2d [BK, 6, H16, W16], p_disc [B, K, N_c])`."""
        b, nc, dp = z_cur.shape
        k = state.has_prev_vis.shape[1]
        bk = b * k

        z_t = z_cur.float().transpose(1, 2).contiguous()  # [B, D_p, N_c]
        w_cur = state.disc_w.float().contiguous()         # [B, K, D_p]
        b_cur = state.disc_b.float()                      # [B, K, 1]
        w0 = state.disc_w0.float().contiguous()           # [B, K, D_p]
        b0 = state.disc_b0.float()                        # [B, K, 1]

        scale = self.disc_logit_scale.float().exp().clamp(1.0, 25.0)
        # Stability (W22-STAB-1): true FP32 fast-weight discriminator scoring under bf16 autocast
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            s_cur = scale * (torch.bmm(w_cur, z_t) + b_cur)   # [B, K, N_c] FP32
            s_anc = scale * (torch.bmm(w0, z_t) + b0)         # [B, K, N_c] FP32

        has_vis = state.has_prev_vis
        m_cur = self._leave_one_out_margin(s_cur, has_vis)
        m_anc = self._leave_one_out_margin(s_anc, has_vis)

        p_cur = torch.sigmoid(s_cur)
        p_anc = torch.sigmoid(s_anc)
        agree = p_cur * p_anc

        vis_f = has_vis.float().unsqueeze(-1)  # [B, K, 1]
        disc_tok = torch.stack(
            [
                torch.tanh(s_cur * 0.25),
                torch.tanh(s_anc * 0.25),
                torch.tanh(m_cur * 0.25),
                torch.tanh(m_anc * 0.25),
                p_cur,
                agree,
            ],
            dim=2,
        ) * vis_f.unsqueeze(2)  # [B, K, 6, N_c]

        disc_2d = disc_tok.reshape(bk, self.DISC_CHANNELS, hc, wc).to(dtype=st_dtype).contiguous()
        if (hc, wc) != (h16, w16):
            disc_2d = F.interpolate(disc_2d, size=(h16, w16), mode="bilinear", align_corners=False)
        if torch.is_grad_enabled():
            # Guarantee 0 unused DDP parameters even on 1-frame, all-prompt, or all-prompt-dropped clips
            # when `run_imprint` or `run_online` is gated off (exact +0.0 numerical effect).
            zero_anchor = 0.0 * (
                self.disc_ridge_raw
                + self.disc_huber_raw
                + self.disc_eta_raw
                + self.disc_el_raw
            )
            disc_2d = disc_2d + zero_anchor.to(dtype=disc_2d.dtype)
        p_disc_out = (p_cur * vis_f).detach()  # detached hard-negative miner signal for next-step update
        return disc_2d, p_disc_out

    def fuse_disc_query_and_readout(
        self,
        corr_2d: torch.Tensor,
        extra_2d: torch.Tensor,
        disc_2d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Wave-14 `MFBankCorr16` fusion + zero-gated `DiscMFBankCorr16` residual."""
        q_tok, out_2d = super().fuse_mf_query_and_readout(corr_2d, extra_2d)
        bk, _, h16, w16 = disc_2d.shape
        dq_2d = self.disc_q_proj(disc_2d) * self.disc_q_gamma.to(dtype=disc_2d.dtype)
        dq_tok = dq_2d.reshape(bk, self.mem_dim, h16 * w16).transpose(1, 2)
        dout_2d = self.disc_out_proj(disc_2d) * self.disc_out_gamma.to(dtype=disc_2d.dtype)
        return q_tok + dq_tok, out_2d + dout_2d

    def update_fast_weights(
        self,
        z_cur: torch.Tensor,          # [B, N_c, D_p]
        cur_dual: torch.Tensor,       # [B, K, N_c, 2]
        p_disc_prev: torch.Tensor,    # [B, K, N_c] detached FP32
        hp_mask: torch.Tensor,        # [B, K] bool
        is_conf_vis: torch.Tensor,    # [B, K] bool
        new_seen: torch.Tensor,       # [B, K] bool
        hc: int,
        wc: int,
        state: DiscMFBankCorr16State,
        st_dtype: torch.dtype,
        run_imprint: bool = True,
        run_online: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Closed-form `t=0` Ridge-LDA + 2-step Huber imprint (`run_imprint`) + `t >= 1` Huber/ETTT step (`run_online`)."""
        if (not run_imprint) and (not run_online):
            return (
                state.disc_w.to(dtype=st_dtype),
                state.disc_b.to(dtype=st_dtype),
                state.disc_w0.to(dtype=st_dtype),
                state.disc_b0.to(dtype=st_dtype),
                state.disc_cov_diag.to(dtype=st_dtype),
            )

        b, k, nc, _ = cur_dual.shape
        z_f = z_cur.float().contiguous()          # [B, N_c, D_p]
        z_t = z_f.transpose(1, 2).contiguous()    # [B, D_p, N_c]
        m_fg = cur_dual[..., 0].float().clamp(0.0, 1.0).contiguous()  # [B, K, N_c]

        # Build hard negative BG weights: 2.0*other_seen + 1.5*local_5x5_ring + 0.5*global_bg + 1.5*hard_FP
        m_fg_2d = m_fg.reshape(b, k, hc, wc)
        other_2d = compute_other_masks(m_fg_2d, new_seen).reshape(b, k, nc)
        dilated = F.max_pool2d(m_fg_2d.reshape(b * k, 1, hc, wc), kernel_size=5, stride=1, padding=2).reshape(b, k, nc)
        ring_bg = (dilated - m_fg).clamp(0.0, 1.0) * (1.0 - other_2d).clamp(0.0, 1.0)
        global_bg = (1.0 - m_fg - other_2d).clamp(0.0, 1.0)
        hard_fp = (1.0 - m_fg).clamp(0.0, 1.0) * p_disc_prev.float().clamp(0.0, 1.0)
        w_bg = (2.0 * other_2d + 1.5 * ring_bg + 0.5 * global_bg + 1.5 * hard_fp).clamp_min(0.0).contiguous()

        fg_mass = m_fg.sum(dim=-1, keepdim=True)  # [B, K, 1]
        bg_mass = w_bg.sum(dim=-1, keepdim=True)  # [B, K, 1]
        has_both = ((fg_mass > 1e-4) & (bg_mass > 1e-4)).squeeze(-1)  # [B, K] bool

        y_t = 2.0 * m_fg - 1.0  # +1 FG, -1 BG
        delta = F.softplus(self.disc_huber_raw.float()) + 0.1
        scale_in = self.disc_logit_scale.float().exp().clamp(1.0, 25.0)

        # --- Path 1: Closed-form Diagonal Ridge-LDA + 2-Step Damped Hard-Negative Huber Imprint (Prompt Frames ONLY!) ---
        if run_imprint:
            m_fg_norm = (m_fg / fg_mass.clamp_min(1e-4)).contiguous()
            w_bg_norm = (w_bg / bg_mass.clamp_min(1e-4)).contiguous()

            # Stability (D4): FP32 two-pass centered weighted mean/variance (no `E[z^2] - mu^2` bf16 cancellation)
            mu_fg, var_fg = _masked_mean_var_fp32(m_fg_norm, z_f)                 # [B, K, D_p] each
            mu_bg, var_bg = _masked_mean_var_fp32(w_bg_norm, z_f)                 # [B, K, D_p] each

            ridge = (F.softplus(self.disc_ridge_raw.float()) + 0.02) / float(self.disc_dim)
            var_pool = 0.5 * (var_fg + var_bg) + ridge
            inv_var_raw = 1.0 / var_pool
            inv_var_0 = (inv_var_raw / inv_var_raw.mean(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.1, 10.0)

            w0_cand = _safe_l2_normalize((mu_fg - mu_bg) * inv_var_0, dim=-1)
            b0_cand = (-0.5 * ((mu_fg + mu_bg) * w0_cand).sum(dim=-1, keepdim=True)).clamp(-2.0, 2.0)

            # Stability (W22-STAB-1): true FP32 Huber imprint `bmm`s under bf16 autocast
            with torch.amp.autocast(device_type=z_f.device.type, enabled=False):
                for _ in range(2):
                    dots0 = torch.bmm(w0_cand.contiguous(), z_t)
                    p0 = scale_in * (dots0 + b0_cand)
                    h_fg = m_fg * torch.sigmoid(-p0 + 1.0)
                    h_bg = w_bg * torch.sigmoid(p0 + 1.0).square()
                    pi0_fg = h_fg / h_fg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                    pi0_bg = h_bg / h_bg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                    r0 = torch.tanh(p0 * 0.5) - y_t
                    g0 = (r0 / torch.hypot(r0, delta).clamp_min(1e-6)) * delta
                    wg0 = ((0.5 * pi0_fg + 0.5 * pi0_bg) * g0).contiguous()
                    gw0 = torch.bmm(wg0, z_f) * inv_var_0
                    gw0_step = gw0 * torch.rsqrt(gw0.square().sum(dim=-1, keepdim=True) + 0.0625)
                    w0_cand = _safe_l2_normalize(w0_cand - 0.60 * gw0_step, dim=-1)
                    dots_new = torch.bmm(w0_cand.contiguous(), z_t)
                    s_fg = (m_fg_norm * dots_new).sum(dim=-1, keepdim=True)
                    s_hbg = (pi0_bg * dots_new).sum(dim=-1, keepdim=True)
                    b0_cand = (-0.5 * (s_fg + s_hbg)).clamp(-2.0, 2.0)

            imp_3d = (hp_mask & has_both).unsqueeze(-1)
            next_w0 = torch.where(imp_3d, w0_cand, state.disc_w0.float())
            next_b0 = torch.where(imp_3d, b0_cand, state.disc_b0.float())
            next_cov = torch.where(imp_3d, inv_var_0, state.disc_cov_diag.float())
        else:
            imp_3d = None
            w0_cand = None
            b0_cand = None
            next_w0 = state.disc_w0.float()
            next_b0 = state.disc_b0.float()
            next_cov = state.disc_cov_diag.float()

        # --- Path 2: Online MIRAS-Yaad Hard-Negative Huber + ETTT Anchor-Elastic step (`run_online`) ---
        w_cur = state.disc_w.float().contiguous()
        b_cur = state.disc_b.float()
        if run_online:
            # Stability (W22-STAB-1): true FP32 online Huber/ETTT fast-weight `bmm`s under bf16 autocast
            with torch.amp.autocast(device_type=z_f.device.type, enabled=False):
                pred_t = scale_in * (torch.bmm(w_cur, z_t) + b_cur)  # [B, K, N_c]
                resid = torch.tanh(pred_t * 0.5) - y_t
                g_huber = (resid / torch.hypot(resid, delta).clamp_min(1e-6)) * delta

                oh_fg = m_fg * torch.sigmoid(-pred_t + 1.0)
                oh_bg = w_bg * torch.sigmoid(pred_t + 1.0).square()
                pi_t = (
                    0.5 * oh_fg / oh_fg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                    + 0.5 * oh_bg / oh_bg.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                )
                wg = (pi_t * g_huber).contiguous()
                grad_w_raw = torch.bmm(wg, z_f) * state.disc_cov_diag.float()
                grad_w = grad_w_raw * torch.rsqrt(grad_w_raw.square().sum(dim=-1, keepdim=True) + 0.0625)
                grad_b = wg.sum(dim=-1, keepdim=True)

                eta = 0.5 * torch.sigmoid(self.disc_eta_raw.float())
                lam_el = 0.5 * torch.sigmoid(self.disc_el_raw.float())

                w_tilde = w_cur - eta * grad_w - lam_el * (w_cur - state.disc_w0.float())
                w_step = _safe_l2_normalize(w_tilde, dim=-1)
                b_step = (b_cur - eta * grad_b - lam_el * (b_cur - state.disc_b0.float())).clamp(-2.0, 2.0)

                vis_3d = (is_conf_vis & has_both).unsqueeze(-1)
                w_after_vis = torch.where(vis_3d, w_step, w_cur)
                b_after_vis = torch.where(vis_3d, b_step, b_cur)
        else:
            w_after_vis = w_cur
            b_after_vis = b_cur

        if imp_3d is not None and w0_cand is not None and b0_cand is not None:
            next_w = torch.where(imp_3d, w0_cand, w_after_vis)
            next_b = torch.where(imp_3d, b0_cand, b_after_vis)
        else:
            next_w = w_after_vis
            next_b = b_after_vis

        return (
            next_w.to(dtype=st_dtype),
            next_b.to(dtype=st_dtype),
            next_w0.to(dtype=st_dtype),
            next_b0.to(dtype=st_dtype),
            next_cov.to(dtype=st_dtype),
        )


class MemoryBankAttentionPropagatorDiscMFCorr16(MemoryBankAttentionPropagatorMFCorr16):
    """Wave-15 Propagator: `DiscMFBankCorr16` + O(HW) `s16->s8` flow-warped prior to `UncIterCorr2Pass`."""

    supports_coarse_logits: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
        )
        self.corr16: DiscMFBankCorr16 = DiscMFBankCorr16(
            mem_dim=mem_dim,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_full_tokens=max_corr_tokens,
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: Corr16MemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        assert isinstance(c_st, DiscMFBankCorr16State)

        # 1. Wave-12 AnchorCorr + Wave-14 MFBankCorr16 + Wave-15 OnlineDiscriminativeMatcher
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur = self.corr16.encode_disc_z(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 2. MemAttn Readout + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + High-Res Mask Decode
        new_seen = m_st.has_seen | hp_mask
        h8, w8 = p8.shape[-2], p8.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        if getattr(mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8,
                corr_2d=corr_2d,
                has_prev=c_st.has_prev,
                h8=h8,
                w8=w8,
            )
            dec_out = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                return_pass1=return_coarse,
            )
            if return_coarse:
                obj_logits, aux_obj_8, coarse_obj_4 = dec_out
            else:
                obj_logits, aux_obj_8 = dec_out
        elif getattr(mask_decoder, "accepts_competition_masks", False):
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
            )
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Update Permanent Anchor, FIFO, Occlusion-Frozen `t_prev_vis`, s8 prev_prob & Disc Fast Weights
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        # Fixed (2*h16, 2*w16) s8 mask state -> exact 0B state drift on ALL resolutions (even odd 130x214!)
        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        # Branchless occlusion-frozen `t_prev_vis` bank + Huber/ETTT fast-weight update
        max_p = pred_dual[..., 1].float().amax(dim=-1)
        if (hc, wc) == (h16, w16):
            area_s16 = pred_dual[..., 0].float().sum(dim=-1)
        else:
            area_s16 = probs_bk.float().sum(dim=(-2, -1)).reshape(b, k) * (1.0 / 256.0)
        is_conf_vis = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_tok = v_pred.reshape(b, k, d, n).transpose(-2, -1)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = Corr16MemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state, next_state, hp_mask, non_prompt_seen if (do_fifo_write and has_non_prompt) else None, probs
            )
        if return_readout and return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        if return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4
        return logits, obj_logits, aux_logits_8, next_state

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[Corr16MemAttnState] = None,
        return_mem_features: bool = False,
        return_coarse: bool = False,
    ) -> Tuple[Any, ...]:
        if not return_coarse:
            return super().forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=state,
                return_mem_features=return_mem_features,
            )
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        state_was_none = state is None
        if state is None:
            if f16_seq.is_cuda and torch.is_autocast_enabled("cuda"):
                st_dtype = torch.get_autocast_dtype("cuda")
            elif (not f16_seq.is_cuda) and torch.is_autocast_enabled("cpu"):
                st_dtype = torch.get_autocast_dtype("cpu")
            else:
                st_dtype = f16_seq.dtype
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        any_prompt_per_t, any_non_prompt_per_t, fifo_bounds = self._compute_clip_hints(
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            has_seen_init=state.mem_state.has_seen,
            fifo_valid_init=state.mem_state.fifo_valid,
            state_was_none=state_was_none,
            init_step_idx=state.mem_state.step_idx,
            mem_update_stride=mem_update_stride,
        )

        logits_list = []
        obj_list = []
        aux_list = []
        mem_list = []
        coarse_list = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
                return_coarse=True,
                max_active_fifo_hint=fifo_bounds[idx],
            )
            if return_mem_features:
                logits_t, obj_t, aux_t, state, readout_t, coarse_t = step_out
                mem_list.append(readout_t)
            else:
                logits_t, obj_t, aux_t, state, coarse_t = step_out
            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)
            if coarse_t is not None:
                coarse_list.append(coarse_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        coarse_seq = torch.stack(coarse_list, dim=1) if coarse_list else None
        if return_mem_features:
            mem_seq = torch.stack(mem_list, dim=1)
            return logits_seq, obj_seq, aux_seq, state, mem_seq, coarse_seq
        return logits_seq, obj_seq, aux_seq, state, coarse_seq


# ---------------------------------------------------------------------------
# Wave-16 SAM-2.1 Long-Horizon Object-Pointer Bank (`ObjPtrBank`) +
# Masked K-Object Cross-Instance Negotiation (`ObjCrossAttn`)
# ---------------------------------------------------------------------------


@dataclass
class ObjPtrBankState:
    """Strictly causal bounded `O(1)` long-horizon SAM-2.1 Object-Pointer Bank state (`< 0.01 MB/obj` in bf16)."""

    prompt_ptr: torch.Tensor         # [B, K, 1, D] permanent t=0 / re-prompt object pointer
    hist_ptr: torch.Tensor           # [B, K, M, D] M=16 (6 recent stride-1 + 10 long stride-8)
    prompt_centroid: torch.Tensor    # [B, K, 1, 2] normalized (y, x) centroid in [-1, 1]
    hist_centroid: torch.Tensor      # [B, K, M, 2] normalized (y, x) centroids per historical slot
    last_vis_centroid: torch.Tensor  # [B, K, 2] occlusion-frozen latest confident-visible centroid
    hist_valid: torch.Tensor         # [B, K, M] bool
    vis_write_count: torch.Tensor    # [B, K] int32 confident-visible write counter for long-horizon cadence


@dataclass
class ObjPtrMemAttnState:
    """Combined Wave-16 streaming state: MemAttnState + DiscMFBankCorr16State + ObjPtrBankState."""

    mem_state: MemAttnState
    corr_state: DiscMFBankCorr16State
    ptr_state: ObjPtrBankState


class ObjPtrCrossAttnModule(nn.Module):
    """SAM-2.1 Long-Horizon Temporal Object-Pointer Bank (`M=16`) + Masked `K`-Object Cross-Instance Attention.

    Directly targets MOSE long occlusions (`100+` frames) and crowded lookalike multi-instance ID switches:
      1. Hierarchical `M=16` (`6` recent stride-1 + `10` long stride-8) + permanent `t=0` `prompt_ptr` bank
         (`8,796 B/obj = 0.0084 MB/obj << 0.02 MB/obj` in bf16, 100% resolution-independent, `0B` drift at `T=500`,
         strictly occlusion-frozen when `~is_conf_vis`).
      2. Spatial-to-Pointer cross-attention (`spatial_ptr_attn`) over `[no_obj_ptr, prompt_ptr, hist_ptr_0..15]`
         with learned temporal embeddings + spatial centroid positional encoding (`ptr_spatial_gamma = 0.0`).
      3. Masked `K`-object cross-instance self-attention + FFN (`ObjCrossAttn`) with exact zero-leakage
         `(active_i & active_j) | eye_k` masking + spatially-competitive `O(NK)` leave-one-out prototype affinity
         and FiLM/additive broadcast back into `readout` (`obj_cross_gamma = 0.0`).
      4. Exact `0.00e+00` Step-0 warm-start from Wave-14 `mfcorr16` & Wave-15 `discmf`, `0` graph breaks,
         strict Blackwell `.contiguous()` before every `bmm`/`matmul`/`>=4D linear`/`SDPA`, and `0` unused params.
    """

    def __init__(
        self,
        mem_dim: int = 256,
        num_heads: int = 8,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        ptr_bottleneck: int = 128,
        ptr_attn_dim: int = 128,
        cross_mlp_ratio: float = 1.0,
        inst_sim_dim: int = 64,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.mem_dim // self.num_heads
        if self.head_dim * self.num_heads != self.mem_dim:
            raise ValueError(f"mem_dim={mem_dim} must be divisible by num_heads={num_heads}")
        self.ptr_attn_dim = int(ptr_attn_dim)
        self.ptr_attn_heads = max(self.ptr_attn_dim // self.head_dim, 1)
        if self.ptr_attn_heads * self.head_dim != self.ptr_attn_dim:
            raise ValueError(f"ptr_attn_dim={ptr_attn_dim} must be divisible by head_dim={self.head_dim}")
        self.num_recent_ptrs = max(int(num_recent_ptrs), 1)
        self.num_long_ptrs = max(int(num_long_ptrs), 1)
        self.max_ptr_history = self.num_recent_ptrs + self.num_long_ptrs
        self.num_ptr_slots = 1 + self.max_ptr_history  # prompt + recent + long
        self.long_ptr_stride = max(int(long_ptr_stride), 1)
        self.inst_sim_dim = int(inst_sim_dim)

        # Shared pointer extractor (used on BOTH stored 256d pointers AND current saliency-pooled queries!)
        self.ptr_extract = nn.Sequential(
            nn.LayerNorm(self.mem_dim),
            nn.Linear(self.mem_dim, int(ptr_bottleneck)),
            nn.GELU(),
            nn.Linear(int(ptr_bottleneck), self.mem_dim),
        )
        self.ptr_pos_enc = nn.Linear(2, self.mem_dim)
        self.ptr_pos_enc.weight._no_muon = True  # type: ignore[attr-defined]

        self.ptr_time_emb = nn.Parameter(torch.randn(1, 1, self.num_ptr_slots, self.mem_dim) * 0.02)
        self.no_obj_ptr = nn.Parameter(torch.randn(1, 1, 1, self.mem_dim) * 0.02)

        # Compact Spatial-to-Pointer cross-attention ([BK, N, D] -> [BK, 1 + num_ptr_slots, D] in ptr_attn_dim=128)
        self.ptr_q_norm = nn.LayerNorm(self.mem_dim)
        self.ptr_kv_norm = nn.LayerNorm(self.mem_dim)
        self.ptr_q_proj = nn.Linear(self.mem_dim, self.ptr_attn_dim, bias=False)
        self.ptr_kv_proj = nn.Linear(self.mem_dim, self.ptr_attn_dim * 2, bias=False)
        self.ptr_out_proj = nn.Linear(self.ptr_attn_dim, self.mem_dim, bias=False)

        # Masked K-Object Cross-Instance Attention (`ObjCrossAttn`)
        self.cur_sal_proj = nn.Linear(self.mem_dim, 1)
        self.cur_sal_proj.weight._no_muon = True  # type: ignore[attr-defined]
        self.cross_norm1 = nn.LayerNorm(self.mem_dim)
        self.cross_qkv = nn.Linear(self.mem_dim, self.mem_dim * 3, bias=False)
        self.cross_out = nn.Linear(self.mem_dim, self.mem_dim, bias=False)
        self.cross_norm2 = nn.LayerNorm(self.mem_dim)
        cross_hidden = max(int(round(self.mem_dim * float(cross_mlp_ratio))), 64)
        self.cross_fc1 = nn.Linear(self.mem_dim, cross_hidden)
        self.cross_fc2 = nn.Linear(cross_hidden, self.mem_dim)

        # Spatially-competitive cross-instance affinity + compact bottleneck FiLM/additive broadcast
        self.inst_q_proj = nn.Linear(self.mem_dim, self.inst_sim_dim, bias=False)
        self.pix_k_proj = nn.Linear(self.mem_dim, self.inst_sim_dim, bias=False)
        self.cross_film = nn.Linear(self.mem_dim, self.mem_dim)
        self.cross_add = nn.Linear(self.mem_dim, self.mem_dim)
        self.cross_margin_proj = nn.Linear(3, self.mem_dim)
        self.cross_margin_proj.weight._no_muon = True  # type: ignore[attr-defined]

        # Zero-init residual gates + logit scale (strictly AdamW, wd=0.0, _no_muon=True)
        self.ptr_spatial_gamma = nn.Parameter(torch.tensor(0.0))
        self.obj_cross_gamma = nn.Parameter(torch.tensor(0.0))
        self.inst_logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))

        for p in (
            self.ptr_time_emb,
            self.no_obj_ptr,
            self.ptr_spatial_gamma,
            self.obj_cross_gamma,
            self.inst_logit_scale,
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ObjPtrBankState:
        return ObjPtrBankState(
            prompt_ptr=torch.zeros((batch_size, num_objects, 1, self.mem_dim), device=device, dtype=dtype),
            hist_ptr=torch.zeros(
                (batch_size, num_objects, self.max_ptr_history, self.mem_dim), device=device, dtype=dtype
            ),
            prompt_centroid=torch.zeros((batch_size, num_objects, 1, 2), device=device, dtype=dtype),
            hist_centroid=torch.zeros((batch_size, num_objects, self.max_ptr_history, 2), device=device, dtype=dtype),
            last_vis_centroid=torch.zeros((batch_size, num_objects, 2), device=device, dtype=dtype),
            hist_valid=torch.zeros((batch_size, num_objects, self.max_ptr_history), device=device, dtype=torch.bool),
            vis_write_count=torch.zeros((batch_size, num_objects), device=device, dtype=torch.int32),
        )

    @staticmethod
    def _mask_centroid(mask_2d: torch.Tensor, st_dtype: torch.dtype) -> torch.Tensor:
        """Compute normalized `[-1, 1]` `(y, x)` centroid `[B, K, 2]` from `[B, K, H, W]` mask (strictly contiguous)."""
        b, k, hm, wm = mask_2d.shape
        nm = hm * wm
        w = mask_2d.float().clamp(0.0, 1.0).reshape(b, k, nm)
        w_sum = w.sum(dim=-1, keepdim=True)
        has_mass = (w_sum > 1e-4).to(dtype=torch.float32)
        w_norm = (w / w_sum.clamp_min(1e-4)).contiguous()  # [B, K, Nm]
        coords = _make_norm_coords(hm, wm, mask_2d.device).expand(b, nm, 2).contiguous()  # [B, Nm, 2]
        with torch.amp.autocast(device_type=w_norm.device.type, enabled=False):
            cent = (torch.bmm(w_norm, coords) * has_mass).clamp(-1.0, 1.0)
        return cent.to(dtype=st_dtype)

    def extract_pointer_and_centroid(
        self,
        feat_2d: torch.Tensor,   # [B, K, D, H16, W16]
        mask_s16: torch.Tensor,  # [B, K, H16, W16]
        st_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mask-weighted foreground pooling -> `(ptr [B, K, D], centroid [B, K, 2])`."""
        b, k, d, h16, w16 = feat_2d.shape
        n = h16 * w16
        w = mask_s16.float().clamp(0.0, 1.0).reshape(b, k, n)
        w_sum = w.sum(dim=-1, keepdim=True)
        has_mass = (w_sum > 1e-4).to(dtype=torch.float32)
        w_norm = (w / w_sum.clamp_min(1e-4)).contiguous()  # [B, K, N]

        # [B, K, N] -> [BK, 1, N] bmm [BK, N, D] -> [BK, 1, D] (strictly contiguous FP32 under autocast; W25-AMP-4)
        feat_tok = feat_2d.float().reshape(b * k, d, n).transpose(1, 2).contiguous()
        with torch.amp.autocast(device_type=feat_tok.device.type, enabled=False):
            fg_vec = (torch.bmm(w_norm.reshape(b * k, 1, n).contiguous(), feat_tok).squeeze(1)).reshape(b, k, d)
        fg_vec = fg_vec * has_mass
        ptr = self.ptr_extract(fg_vec.reshape(b * k, d).to(dtype=st_dtype)).reshape(b, k, d).to(dtype=st_dtype)

        coords = _make_norm_coords(h16, w16, feat_2d.device).expand(b, n, 2).contiguous()
        with torch.amp.autocast(device_type=w_norm.device.type, enabled=False):
            cent = (torch.bmm(w_norm, coords) * has_mass).clamp(-1.0, 1.0).to(dtype=st_dtype)
        return ptr, cent

    @staticmethod
    def _leave_one_out_other_max(sim_all: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Exact `O(K)` max similarity among OTHER active objects (`j != k`); exact `0.0` when `<= 1` active."""
        b, k, n = sim_all.shape
        if k <= 1:
            return torch.zeros_like(sim_all)
        act_3d = active.unsqueeze(-1)  # [B, K, 1]
        masked = sim_all.masked_fill(~act_3d, -1e4)
        top2_vals, top2_idx = torch.topk(masked, k=2, dim=1)  # [B, 2, N]
        k_ids = torch.arange(k, device=sim_all.device, dtype=top2_idx.dtype).view(1, k, 1)
        is_top1 = k_ids == top2_idx[:, 0:1, :]
        other_max = torch.where(is_top1, top2_vals[:, 1:2, :].expand(b, k, n), top2_vals[:, 0:1, :].expand(b, k, n))
        has_other = (active.sum(dim=1, keepdim=True) > 1).unsqueeze(-1)  # [B, 1, 1]
        return torch.where(has_other & act_3d, other_max, torch.zeros_like(sim_all))

    def read_and_negotiate(
        self,
        readout: torch.Tensor,              # [B, K, D, H16, W16]
        f16: torch.Tensor,                  # [B, D, H16, W16]
        ptr_state: ObjPtrBankState,
        has_seen_prev: torch.Tensor,        # [B, K] bool (strictly t <= cur-1)
        active_objects: torch.Tensor,       # [B, K] bool (valid_objects & new_seen)
        cur_prompt_centroid: torch.Tensor,  # [B, K, 2]
        hp_mask: torch.Tensor,              # [B, K] bool
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply long-horizon spatial pointer cross-attn + masked `K`-object cross-instance negotiation."""
        b, k, d, h16, w16 = readout.shape
        bk = b * k
        n = h16 * w16
        h = self.num_heads
        hd = self.head_dim
        s_total = 1 + self.num_ptr_slots  # no_obj_ptr + prompt + M hist = 18

        # 1. Assemble [BK, 18, D] pointer key/value bank (strictly causal t <= cur-1)
        ptrs_raw = torch.cat(
            [ptr_state.prompt_ptr.to(dtype=st_dtype), ptr_state.hist_ptr.to(dtype=st_dtype)], dim=2
        )  # [B, K, 17, D]
        cents_raw = torch.cat(
            [ptr_state.prompt_centroid.to(dtype=st_dtype), ptr_state.hist_centroid.to(dtype=st_dtype)], dim=2
        )  # [B, K, 17, 2]
        cent_emb = self.ptr_pos_enc(
            cents_raw.reshape(bk * self.num_ptr_slots, 2).contiguous()
        ).reshape(b, k, self.num_ptr_slots, d).to(dtype=st_dtype)
        ptrs_emb = ptrs_raw + self.ptr_time_emb.to(dtype=st_dtype) + cent_emb
        no_obj = self.no_obj_ptr.to(dtype=st_dtype).expand(b, k, 1, d)
        ptr_tokens = torch.cat([no_obj, ptrs_emb], dim=2).reshape(bk, s_total, d).contiguous()

        ptr_valid = torch.cat(
            [
                torch.ones((b, k, 1), dtype=torch.bool, device=readout.device),
                has_seen_prev.unsqueeze(2),
                ptr_state.hist_valid,
            ],
            dim=2,
        )  # [B, K, 18]

        # 2. Spatial-to-Pointer Cross-Attention (`[BK, N, D]` attends to 18 compact temporal pointers)
        hp_n = self.ptr_attn_heads
        r_tok = readout.reshape(bk, d, n).transpose(1, 2).contiguous()  # [BK, N, D]
        q_sp = (
            self.ptr_q_proj(self.ptr_q_norm(r_tok).reshape(bk * n, d))
            .reshape(bk, n, hp_n, hd)
            .transpose(1, 2)
            .contiguous()
        )
        kv_p = self.ptr_kv_proj(
            self.ptr_kv_norm(ptr_tokens).reshape(bk * s_total, d)
        ).reshape(bk, s_total, 2, hp_n, hd)
        k_p = kv_p[:, :, 0].transpose(1, 2).contiguous()
        v_p = kv_p[:, :, 1].transpose(1, 2).contiguous()

        ptr_attn_mask = bool_key_mask_to_additive_bias(
            ptr_valid.reshape(bk, s_total),
            repeat_per_slot=1,
            dtype=q_sp.dtype,
        )
        sp_attn = F.scaled_dot_product_attention(q_sp, k_p, v_p, attn_mask=ptr_attn_mask)
        sp_flat = sp_attn.transpose(1, 2).contiguous().reshape(bk * n, self.ptr_attn_dim)
        sp_out = (
            self.ptr_out_proj(sp_flat)
            .reshape(b, k, n, d)
            .transpose(-2, -1)
            .reshape(b, k, d, h16, w16)
            .to(dtype=st_dtype)
        )
        sp_out = sp_out * has_seen_prev.to(dtype=st_dtype)[:, :, None, None, None]
        readout_p = readout + self.ptr_spatial_gamma.to(dtype=st_dtype) * sp_out

        # 3. Masked K-Object Cross-Instance Attention (`ObjCrossAttn`)
        rp_tok = readout_p.reshape(bk, d, n).transpose(1, 2).contiguous()  # [BK, N, D]
        sal_logits = self.cur_sal_proj(rp_tok.reshape(bk * n, d)).reshape(bk, n).float()
        sal_w = torch.softmax(sal_logits, dim=-1).unsqueeze(1).contiguous()  # [BK, 1, N]
        # Stability (W22-STAB-1): true FP32 salience pooling under bf16 autocast
        with torch.amp.autocast(device_type=sal_w.device.type, enabled=False):
            cur_pool = torch.bmm(sal_w, rp_tok.float().contiguous()).squeeze(1)  # [BK, D] FP32
        cur_tok = self.ptr_extract(cur_pool.to(dtype=st_dtype)).reshape(b, k, d).to(dtype=st_dtype)

        last_c = torch.where(
            hp_mask.unsqueeze(-1),
            cur_prompt_centroid.to(dtype=st_dtype),
            ptr_state.last_vis_centroid.to(dtype=st_dtype),
        )  # [B, K, 2]
        last_c_emb = self.ptr_pos_enc(last_c.reshape(bk, 2).contiguous()).reshape(b, k, d).to(dtype=st_dtype)
        hist_w = torch.cat([has_seen_prev.unsqueeze(2), ptr_state.hist_valid], dim=2).float()  # [B, K, 17]
        hist_mean = (
            (ptrs_raw.float() * hist_w.unsqueeze(-1)).sum(dim=2) / hist_w.sum(dim=2, keepdim=True).clamp_min(1.0)
        ).to(dtype=st_dtype)

        act_f = active_objects.to(dtype=st_dtype).unsqueeze(-1)  # [B, K, 1]
        inst_in = (cur_tok + hist_mean + last_c_emb) * act_f  # [B, K, D]

        qkv_c = self.cross_qkv(self.cross_norm1(inst_in).reshape(bk, d)).reshape(b, k, 3, h, hd)
        qc = qkv_c[:, :, 0].transpose(1, 2).contiguous()
        kc = qkv_c[:, :, 1].transpose(1, 2).contiguous()
        vc = qkv_c[:, :, 2].transpose(1, 2).contiguous()
        if k == 1:
            cross_mask: Optional[torch.Tensor] = None
        else:
            # Strict zero-leakage K-object mask: active i attends ONLY to active j; inactive i attends ONLY to self
            eye_k = torch.eye(k, dtype=torch.bool, device=readout.device).unsqueeze(0)  # [1, K, K]
            cross_mask = bool_mask_to_additive_bias(
                ((active_objects[:, :, None] & active_objects[:, None, :]) | eye_k).unsqueeze(1),
                dtype=qc.dtype,
            )
        c_attn = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=cross_mask)
        inst_mid = inst_in + self.cross_out(c_attn.transpose(1, 2).contiguous().reshape(bk, d)).reshape(b, k, d)
        ffn_h = F.gelu(self.cross_fc1(self.cross_norm2(inst_mid).reshape(bk, d)))
        inst_out = (inst_mid + self.cross_fc2(ffn_h).reshape(b, k, d)).to(dtype=st_dtype) * act_f

        # 4. Spatially-Competitive Leave-One-Out Affinity + FiLM/Additive Broadcast Back to Spatial Readout
        f16_tok = f16.reshape(b, d, n).transpose(1, 2).contiguous()  # [B, N, D]
        pix_k = _safe_l2_normalize(
            self.pix_k_proj(f16_tok.reshape(b * n, d)).reshape(b, n, self.inst_sim_dim).float(), dim=-1
        ).contiguous()  # [B, N, D_sim]
        inst_q = _safe_l2_normalize(
            self.inst_q_proj(inst_out.reshape(bk, d)).reshape(b, k, self.inst_sim_dim).float(), dim=-1
        ).contiguous()  # [B, K, D_sim]

        scale = self.inst_logit_scale.float().exp().clamp(1.0, 25.0)
        # Stability (W22-STAB-1): true FP32 instance-pixel cosine scores before `* scale` under bf16 autocast
        with torch.amp.autocast(device_type=inst_q.device.type, enabled=False):
            sim_all = scale * torch.bmm(inst_q, pix_k.transpose(1, 2).contiguous())  # [B, K, N] FP32
        sim_other = self._leave_one_out_other_max(sim_all, active_objects)
        sim_margin = sim_all - sim_other
        margin_feats = torch.stack(
            [
                torch.tanh(sim_all * 0.25),
                torch.tanh(sim_other * 0.25),
                torch.tanh(sim_margin * 0.25),
            ],
            dim=-1,
        ).to(dtype=st_dtype)  # [B, K, N, 3]
        margin_res = (
            self.cross_margin_proj(margin_feats.reshape(bk * n, 3).contiguous())
            .reshape(b, k, n, d)
            .transpose(-2, -1)
            .reshape(b, k, d, h16, w16)
            .to(dtype=st_dtype)
        )

        inst_flat = inst_out.reshape(bk, d).contiguous()
        film = torch.tanh(self.cross_film(inst_flat)).reshape(b, k, d, 1, 1).to(dtype=st_dtype)
        add = self.cross_add(inst_flat).reshape(b, k, d, 1, 1).to(dtype=st_dtype)
        cross_res = (readout_p * film + add + margin_res) * active_objects.to(dtype=st_dtype)[:, :, None, None, None]

        return (readout_p + self.obj_cross_gamma.to(dtype=st_dtype) * cross_res).to(dtype=st_dtype)

    def update_ptr_state(
        self,
        ptr_state: ObjPtrBankState,
        feat_2d_prompt: Optional[torch.Tensor],   # [B, K, D, H16, W16] or None
        prompt_mask_s16: Optional[torch.Tensor],  # [B, K, H16, W16] or None
        feat_2d_pred: torch.Tensor,               # [B, K, D, H16, W16]
        pred_mask_s16: torch.Tensor,              # [B, K, H16, W16]
        hp_mask: torch.Tensor,                    # [B, K] bool
        is_conf_vis: torch.Tensor,                # [B, K] bool
        st_dtype: torch.dtype,
        run_online: bool = True,
    ) -> ObjPtrBankState:
        """Causal occlusion-frozen update of permanent `prompt_ptr` + `M=16` (`6` recent + `10` long-strided) bank."""
        b, k = hp_mask.shape
        device = hp_mask.device

        # A. Permanent Prompt Pointer update (`hp_mask`)
        if feat_2d_prompt is not None and prompt_mask_s16 is not None:
            p_ptr, p_cent = self.extract_pointer_and_centroid(feat_2d_prompt, prompt_mask_s16, st_dtype)
            hp_4d = hp_mask[:, :, None, None]
            next_prompt_ptr = torch.where(hp_4d, p_ptr.unsqueeze(2), ptr_state.prompt_ptr.to(dtype=st_dtype))
            next_prompt_cent = torch.where(hp_4d, p_cent.unsqueeze(2), ptr_state.prompt_centroid.to(dtype=st_dtype))
            last_cent_after_p = torch.where(hp_mask.unsqueeze(-1), p_cent, ptr_state.last_vis_centroid.to(dtype=st_dtype))
            count_after_p = torch.where(hp_mask, torch.zeros_like(ptr_state.vis_write_count), ptr_state.vis_write_count)
        else:
            next_prompt_ptr = ptr_state.prompt_ptr.to(dtype=st_dtype)
            next_prompt_cent = ptr_state.prompt_centroid.to(dtype=st_dtype)
            last_cent_after_p = ptr_state.last_vis_centroid.to(dtype=st_dtype)
            count_after_p = ptr_state.vis_write_count

        # B. Occlusion-Protected Hierarchical Historical Bank Update (`is_conf_vis`)
        hist_ptr_cur = ptr_state.hist_ptr.to(dtype=st_dtype)
        hist_cent_cur = ptr_state.hist_centroid.to(dtype=st_dtype)
        hist_val_cur = ptr_state.hist_valid

        if run_online:
            o_ptr, o_cent = self.extract_pointer_and_centroid(feat_2d_pred, pred_mask_s16, st_dtype)
            r_n = self.num_recent_ptrs
            l_n = self.num_long_ptrs

            rec_ptr = hist_ptr_cur[:, :, :r_n]
            rec_cent = hist_cent_cur[:, :, :r_n]
            rec_val = hist_val_cur[:, :, :r_n]
            if r_n > 1:
                push_r_ptr = torch.cat([rec_ptr[:, :, 1:], o_ptr.unsqueeze(2)], dim=2)
                push_r_cent = torch.cat([rec_cent[:, :, 1:], o_cent.unsqueeze(2)], dim=2)
                push_r_val = torch.cat(
                    [rec_val[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=device)], dim=2
                )
            else:
                push_r_ptr = o_ptr.unsqueeze(2)
                push_r_cent = o_cent.unsqueeze(2)
                push_r_val = torch.ones((b, k, 1), dtype=torch.bool, device=device)

            vis_4d = is_conf_vis[:, :, None, None]
            vis_3d = is_conf_vis[:, :, None]
            next_rec_ptr = torch.where(vis_4d, push_r_ptr, rec_ptr)
            next_rec_cent = torch.where(vis_4d, push_r_cent, rec_cent)
            next_rec_val = torch.where(vis_3d, push_r_val, rec_val)

            # Long-horizon strided tier (`vis_write_count % long_ptr_stride == 0` -> fires on first visible frame too!)
            do_long = is_conf_vis & ((count_after_p % self.long_ptr_stride) == 0)
            lng_ptr = hist_ptr_cur[:, :, r_n:]
            lng_cent = hist_cent_cur[:, :, r_n:]
            lng_val = hist_val_cur[:, :, r_n:]
            if l_n > 1:
                push_l_ptr = torch.cat([lng_ptr[:, :, 1:], o_ptr.unsqueeze(2)], dim=2)
                push_l_cent = torch.cat([lng_cent[:, :, 1:], o_cent.unsqueeze(2)], dim=2)
                push_l_val = torch.cat(
                    [lng_val[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=device)], dim=2
                )
            else:
                push_l_ptr = o_ptr.unsqueeze(2)
                push_l_cent = o_cent.unsqueeze(2)
                push_l_val = torch.ones((b, k, 1), dtype=torch.bool, device=device)

            lng_4d = do_long[:, :, None, None]
            lng_3d = do_long[:, :, None]
            next_lng_ptr = torch.where(lng_4d, push_l_ptr, lng_ptr)
            next_lng_cent = torch.where(lng_4d, push_l_cent, lng_cent)
            next_lng_val = torch.where(lng_3d, push_l_val, lng_val)

            next_hist_ptr = torch.cat([next_rec_ptr, next_lng_ptr], dim=2)
            next_hist_cent = torch.cat([next_rec_cent, next_lng_cent], dim=2)
            next_hist_val = torch.cat([next_rec_val, next_lng_val], dim=2)
            next_last_cent = torch.where(is_conf_vis.unsqueeze(-1), o_cent, last_cent_after_p)
            next_vis_count = torch.where(is_conf_vis, (count_after_p + 1).clamp_max(1_000_000), count_after_p)
        else:
            next_hist_ptr = hist_ptr_cur
            next_hist_cent = hist_cent_cur
            next_hist_val = hist_val_cur
            next_last_cent = last_cent_after_p
            next_vis_count = count_after_p

        return ObjPtrBankState(
            prompt_ptr=next_prompt_ptr.to(dtype=st_dtype),
            hist_ptr=next_hist_ptr.to(dtype=st_dtype),
            prompt_centroid=next_prompt_cent.to(dtype=st_dtype),
            hist_centroid=next_hist_cent.to(dtype=st_dtype),
            last_vis_centroid=next_last_cent.to(dtype=st_dtype),
            hist_valid=next_hist_val,
            vis_write_count=next_vis_count,
        )


class MemoryBankAttentionPropagatorObjPtr(MemoryBankAttentionPropagatorDiscMFCorr16):
    """Wave-16 Propagator: Wave-15 `DiscMFBankCorr16` + SAM-2.1 `ObjPtrBank (M=16)` + Masked `ObjCrossAttn`."""

    supports_coarse_logits: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
        )
        self.obj_ptr = ObjPtrCrossAttnModule(
            mem_dim=mem_dim,
            num_heads=num_heads,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            ptr_bottleneck=128,
            ptr_attn_dim=max(mem_dim // 2, 64),
            cross_mlp_ratio=1.0,
            inst_sim_dim=64,
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ObjPtrMemAttnState:
        base = super().init_state(batch_size, num_objects, h16, w16, device, dtype)
        assert isinstance(base.corr_state, DiscMFBankCorr16State)
        return ObjPtrMemAttnState(
            mem_state=base.mem_state,
            corr_state=base.corr_state,
            ptr_state=self.obj_ptr.init_state(batch_size, num_objects, device, dtype),
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: ObjPtrMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        p_st = state.ptr_state
        assert isinstance(c_st, DiscMFBankCorr16State)
        assert isinstance(p_st, ObjPtrBankState)

        # 1. Wave-12 AnchorCorr + Wave-14 MFBankCorr16 + Wave-15 DiscMFBankCorr16
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur = self.corr16.encode_disc_z(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 2. MemAttn Readout + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            prompt_mask_s16 = F.interpolate(
                p_m_bk.float(), size=(h16, w16), mode="area"
            ).reshape(b, k, h16, w16)
            cur_prompt_centroid = ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Wave-16 Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object Cross-Instance Negotiation
        new_seen = m_st.has_seen | hp_mask
        active_objects = valid_objects & new_seen
        readout = self.obj_ptr.read_and_negotiate(
            readout=readout,
            f16=f16,
            ptr_state=p_st,
            has_seen_prev=m_st.has_seen & valid_objects,
            active_objects=active_objects,
            cur_prompt_centroid=cur_prompt_centroid,
            hp_mask=hp_mask,
            st_dtype=st_dtype,
        )

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + High-Res Mask Decode
        h8, w8 = p8.shape[-2], p8.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        if getattr(mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8,
                corr_2d=corr_2d,
                has_prev=c_st.has_prev,
                h8=h8,
                w8=w8,
            )
            dec_out = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                return_pass1=return_coarse,
            )
            if return_coarse:
                obj_logits, aux_obj_8, coarse_obj_4 = dec_out
            else:
                obj_logits, aux_obj_8 = dec_out
        elif getattr(mask_decoder, "accepts_competition_masks", False):
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
            )
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Update Permanent Anchor, FIFO, Occlusion-Frozen `t_prev_vis`, s8 prev_prob, Disc Fast Weights & ObjPtrBank
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        max_p = pred_dual[..., 1].float().amax(dim=-1)
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))
        is_conf_vis = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        v_pred: Optional[torch.Tensor] = None
        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_tok = v_pred.reshape(b, k, d, n).transpose(-2, -1)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            upd_tok = non_prompt_seen[:, :, None, None, None]
            upd_v = non_prompt_seen[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        # Update Wave-16 ObjPtrBank (reuse v_pred when computed, else readout; strictly occlusion-frozen!)
        next_ptr_state = self.obj_ptr.update_ptr_state(
            ptr_state=p_st,
            feat_2d_prompt=v_prompt,
            prompt_mask_s16=prompt_mask_s16,
            feat_2d_pred=v_pred if v_pred is not None else readout,
            pred_mask_s16=pred_mask_s16,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            st_dtype=st_dtype,
            run_online=has_non_prompt,
        )

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = ObjPtrMemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
            ptr_state=next_ptr_state,
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state, next_state, hp_mask, non_prompt_seen if (do_fifo_write and has_non_prompt) else None, probs
            )
        if return_readout and return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        if return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4
        return logits, obj_logits, aux_logits_8, next_state



# ---------------------------------------------------------------------------
# Wave-17 SAM-2.1 Learned Mask-Quality & Presence Gating (`MemQualityHead`)
# ---------------------------------------------------------------------------


class MemQualityHead(nn.Module):
    """SAM-2.1-Style Learned Mask-Quality (`pred_iou`) & Visibility/Presence (`pred_occ`) Memory Write Gate.

    Extracts mask-weighted foreground features (`256d`) + 14 geometric/correspondence/discriminative/anchor-drift
    quality cues (`[ptr_cos, ptr_l2, max_p, mean_p_fg, log_area, frac_high, ent_fg, grad_fg, anc_fg_cos,
    anc_dust, prev_dust, disc_prob, disc_margin, disc_agree]`) and predicts:
      - `pred_iou [B, K]` in `[0, 1]` (`torch.sigmoid(raw_iou)`), supervised via SmoothL1 vs exact frame IoU
      - `pred_occ [B, K]` raw visibility/presence logit (`sigmoid(pred_occ) = P(visible)`), SAM-2.1 convention
    Gates `FIFO`, `ObjPtrBank`, `t_prev_vis`, and `DiscMF` writes via zero-init `mem_qual_gate = 0.0`
    (`+0.044M` params, `0B` extra state, exact `0.00e+00` Step-0 warm-start from Wave-15/16, `0` graph breaks).
    """

    NUM_SCALAR_CUES: int = 14

    def __init__(
        self,
        mem_dim: int = 256,
        hidden_dim: int = 128,
        bottleneck_dim: int = 64,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.in_dim = self.mem_dim + self.NUM_SCALAR_CUES
        self.qual_write_thresh = float(qual_write_thresh)

        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(bottleneck_dim))
        self.iou_head = nn.Linear(int(bottleneck_dim), 1)
        self.occ_head = nn.Linear(int(bottleneck_dim), 1)
        self.iou_head.weight._no_muon = True  # type: ignore[attr-defined]
        self.occ_head.weight._no_muon = True  # type: ignore[attr-defined]
        nn.init.constant_(self.iou_head.bias, 0.0)
        nn.init.constant_(self.occ_head.bias, 1.0)  # ~0.73 visible prior

        # Zero-init memory quality gate (d(tanh(x))/dx|_0 == 1.0 -> active Step-1 grad + exact 0.00e+00 Step-0 warm-start!)
        self.mem_qual_gate = nn.Parameter(torch.tensor(0.0))
        self.mem_qual_gate._no_weight_decay = True  # type: ignore[attr-defined]
        self.mem_qual_gate._no_muon = True  # type: ignore[attr-defined]

    def _extract_hidden(
        self,
        readout: torch.Tensor,          # [B, K, D, H16, W16]
        probs_s16: torch.Tensor,        # [B, K, H16, W16] in [0, 1]
        max_p_s16: torch.Tensor,        # [B, K]
        area_s16: torch.Tensor,         # [B, K]
        corr_2d: torch.Tensor,          # [BK, 17, H16, W16]
        disc_2d: torch.Tensor,          # [BK, 6, H16, W16]
        prompt_ptr: torch.Tensor,       # [B, K, 1, D]
        has_seen_prev: torch.Tensor,    # [B, K] bool
        active_objects: torch.Tensor,   # [B, K] bool (valid_objects & new_seen)
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Extract shared `[BK, bottleneck_dim]` mask-quality hidden features with exact padded/unseen invariance."""
        b, k, d, h16, w16 = readout.shape
        bk = b * k
        n = h16 * w16

        w = probs_s16.float().clamp(0.0, 1.0).reshape(b, k, n)
        w_sum = w.sum(dim=-1, keepdim=True)  # [B, K, 1]
        has_m = (w_sum > 1e-4).to(dtype=torch.float32)  # [B, K, 1]
        w_norm = (w / w_sum.clamp_min(1e-4)).contiguous()  # [B, K, N]

        # Strictly contiguous FP32 bmm for mask-weighted foreground feature pooling (W25-AMP-5)
        r_tok = readout.float().reshape(bk, d, n).transpose(1, 2).contiguous()  # [BK, N, D]
        with torch.amp.autocast(device_type=r_tok.device.type, enabled=False):
            fg_vec = (
                torch.bmm(w_norm.reshape(bk, 1, n).contiguous(), r_tok).squeeze(1).reshape(b, k, d) * has_m
            )  # [B, K, D] FP32

        # Appearance consistency vs permanent t=0 GT anchor pointer
        seen_prev_f = has_seen_prev.to(dtype=torch.float32)
        fg_u = _safe_l2_normalize(fg_vec, dim=-1)
        anc_u = _safe_l2_normalize(prompt_ptr.squeeze(2).float(), dim=-1)
        ptr_cos = (fg_u * anc_u).sum(dim=-1) * seen_prev_f * has_m.squeeze(-1)
        ptr_l2 = (fg_u - anc_u).square().sum(dim=-1).clamp_min(1e-8).sqrt() * seen_prev_f * has_m.squeeze(-1)

        # Mask confidence, support, entropy & boundary sharpness cues
        max_p_c = max_p_s16.float().clamp(0.0, 1.0)
        mean_p_fg = ((w * w).sum(dim=-1) / w_sum.squeeze(-1).clamp_min(1e-4)) * has_m.squeeze(-1)
        log_area = torch.log1p(area_s16.float().clamp_min(0.0)) / 6.0
        frac_high = (w > 0.5).to(dtype=torch.float32).mean(dim=-1)
        ent_fg = ((4.0 * w * (1.0 - w)) * w_norm).sum(dim=-1) * has_m.squeeze(-1)

        p2d = probs_s16.float().clamp(0.0, 1.0)
        dx = F.pad((p2d[:, :, :, 1:] - p2d[:, :, :, :-1]).abs(), (0, 1, 0, 0)) if w16 > 1 else torch.zeros_like(p2d)
        dy = F.pad((p2d[:, :, 1:, :] - p2d[:, :, :-1, :]).abs(), (0, 0, 0, 1)) if h16 > 1 else torch.zeros_like(p2d)
        grad_fg = ((dx + dy).clamp(0.0, 2.0).reshape(b, k, n) * w_norm).sum(dim=-1) * has_m.squeeze(-1)

        # Correspondence & Discriminative distractor-switch cues pooled inside predicted mask
        corr_bk = corr_2d.float().reshape(b, k, corr_2d.shape[1], n)
        disc_bk = disc_2d.float().reshape(b, k, disc_2d.shape[1], n)
        anc_fg_cos = (corr_bk[:, :, 5] * w_norm).sum(dim=-1) * has_m.squeeze(-1)
        anc_dust = (corr_bk[:, :, 7] * w_norm).sum(dim=-1) * has_m.squeeze(-1)
        prev_dust = (corr_bk[:, :, 15] * w_norm).sum(dim=-1) * has_m.squeeze(-1)
        disc_prob = (disc_bk[:, :, 4] * w_norm).sum(dim=-1) * has_m.squeeze(-1)
        disc_margin = (disc_bk[:, :, 2] * w_norm).sum(dim=-1) * has_m.squeeze(-1)
        disc_agree = (disc_bk[:, :, 5] * w_norm).sum(dim=-1) * has_m.squeeze(-1)

        cues = torch.stack(
            [
                ptr_cos,
                ptr_l2,
                max_p_c,
                mean_p_fg,
                log_area,
                frac_high,
                ent_fg,
                grad_fg,
                anc_fg_cos,
                anc_dust,
                prev_dust,
                disc_prob,
                disc_margin,
                disc_agree,
            ],
            dim=-1,
        )  # [B, K, 14] FP32

        act_f = active_objects.to(dtype=torch.float32).unsqueeze(-1)  # [B, K, 1]
        feat_in = (torch.cat([fg_vec, cues], dim=-1) * act_f).reshape(bk, self.in_dim).to(dtype=st_dtype).contiguous()
        h = F.gelu(self.fc1(self.norm(feat_in)))
        return F.gelu(self.fc2(h))

    def forward(
        self,
        readout: torch.Tensor,          # [B, K, D, H16, W16]
        probs_s16: torch.Tensor,        # [B, K, H16, W16] in [0, 1]
        max_p_s16: torch.Tensor,        # [B, K]
        area_s16: torch.Tensor,         # [B, K]
        corr_2d: torch.Tensor,          # [BK, 17, H16, W16]
        disc_2d: torch.Tensor,          # [BK, 6, H16, W16]
        prompt_ptr: torch.Tensor,       # [B, K, 1, D]
        has_seen_prev: torch.Tensor,    # [B, K] bool
        active_objects: torch.Tensor,   # [B, K] bool (valid_objects & new_seen)
        st_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict `(pred_iou [B, K] in [0, 1], pred_occ [B, K] visibility logit)` with exact padded/unseen invariance."""
        b, k = readout.shape[:2]
        h = self._extract_hidden(
            readout=readout,
            probs_s16=probs_s16,
            max_p_s16=max_p_s16,
            area_s16=area_s16,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=prompt_ptr,
            has_seen_prev=has_seen_prev,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )
        raw_iou = self.iou_head(h).reshape(b, k).float()
        raw_occ = self.occ_head(h).reshape(b, k).float()

        pred_iou = (torch.sigmoid(raw_iou) * active_objects.to(dtype=torch.float32)).to(dtype=st_dtype)
        pred_occ = torch.where(active_objects, raw_occ, torch.full_like(raw_occ, -10.0)).to(dtype=st_dtype)
        return pred_iou, pred_occ

    def compute_write_modulation(
        self,
        pred_iou: torch.Tensor,        # [B, K] in [0, 1]
        pred_occ: torch.Tensor,        # [B, K] visibility logit
        is_conf_vis_base: torch.Tensor,  # [B, K] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(write_scale [B, K] FP32, is_conf_vis_gated [B, K] bool, qual_ok [B, K] bool)` with exact Step-0 identity."""
        q_score = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
        gate_s = torch.tanh(self.mem_qual_gate.float())
        # Step 0 (`mem_qual_gate == 0.0`): write_scale == 1.0 & eff_thresh == 0.0 -> exact 0.00e+00 warm-start!
        # Hard blocking only engages when `gate_s > 0` so negative warmup swings never falsely block clean writes.
        write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)
        eff_thresh = (self.qual_write_thresh * gate_s.clamp_min(0.0)).detach()
        qual_ok = q_score.detach() >= eff_thresh
        is_conf_vis_gated = is_conf_vis_base & qual_ok
        return write_scale, is_conf_vis_gated, qual_ok


class MemoryBankAttentionPropagatorMemQuality(MemoryBankAttentionPropagatorObjPtr):
    """Wave-17 Propagator: Wave-16 `ObjPtr + ObjCrossAttn + DiscMF` + SAM-2.1 Learned `MemQualityHead`."""

    supports_coarse_logits: bool = True
    supports_quality_aux: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
        )
        self.mem_quality = MemQualityHead(
            mem_dim=mem_dim,
            hidden_dim=128,
            bottleneck_dim=64,
            qual_write_thresh=qual_write_thresh,
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: ObjPtrMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        p_st = state.ptr_state
        assert isinstance(c_st, DiscMFBankCorr16State)
        assert isinstance(p_st, ObjPtrBankState)

        # 1. Wave-12 AnchorCorr + Wave-14 MFBankCorr16 + Wave-15 DiscMFBankCorr16 (+ unit-L2 disc_s16_feats)
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur, disc_s16_map = self.corr16.encode_disc_z_with_map(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 2. MemAttn Readout + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            prompt_mask_s16 = F.interpolate(
                p_m_bk.float(), size=(h16, w16), mode="area"
            ).reshape(b, k, h16, w16)
            cur_prompt_centroid = ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Wave-16 Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object Cross-Instance Negotiation
        new_seen = m_st.has_seen | hp_mask
        active_objects = valid_objects & new_seen
        has_seen_prev_valid = m_st.has_seen & valid_objects
        readout = self.obj_ptr.read_and_negotiate(
            readout=readout,
            f16=f16,
            ptr_state=p_st,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            cur_prompt_centroid=cur_prompt_centroid,
            hp_mask=hp_mask,
            st_dtype=st_dtype,
        )

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + High-Res Mask Decode
        h8, w8 = p8.shape[-2], p8.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        if getattr(mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8,
                corr_2d=corr_2d,
                has_prev=c_st.has_prev,
                h8=h8,
                w8=w8,
            )
            dec_out = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                return_pass1=return_coarse,
            )
            if return_coarse:
                obj_logits, aux_obj_8, coarse_obj_4 = dec_out
            else:
                obj_logits, aux_obj_8 = dec_out
        elif getattr(mask_decoder, "accepts_competition_masks", False):
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
            )
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Wave-17 SAM-2.1 Learned Mask-Quality & Presence Gating (`pred_iou`, `pred_occ`)
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)

        max_p = pred_dual[..., 1].float().amax(dim=-1)
        # 128M-P1-05: native stride-16 visibility area (unaffected by max_corr_tokens cap at high res)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))
        pred_iou, pred_occ = self.mem_quality(
            readout=readout,
            probs_s16=pred_mask_s16,
            max_p_s16=max_p,
            area_s16=area_s16,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=p_st.prompt_ptr,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )
        is_conf_vis_base = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        write_scale, is_conf_vis, qual_ok = self.mem_quality.compute_write_modulation(
            pred_iou=pred_iou,
            pred_occ=pred_occ,
            is_conf_vis_base=is_conf_vis_base,
        )
        if torch.is_grad_enabled():
            # Guarantee 0 unused DDP params even on T=1, all-prompt clips, or iou/occ loss weight == 0.0 (exact +0.0 value!)
            qual_zero_anchor = 0.0 * (
                pred_iou.float().sum() + pred_occ.float().sum() + self.mem_quality.mem_qual_gate.float()
            )
            logits = logits + qual_zero_anchor.to(dtype=logits.dtype)

        # 6. Update Permanent Anchor, Quality-Gated FIFO, `t_prev_vis`, s8 prev_prob, DiscMF & ObjPtrBank
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        v_pred_gated: Optional[torch.Tensor] = None
        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            # Soft quality modulation (`write_scale == 1.0` exact at Step 0!) + SAM-2.1 FIFO admission gating
            v_pred_gated = (v_pred * write_scale.to(dtype=st_dtype)[:, :, None, None, None]).to(dtype=st_dtype)
            v_pred_tok = v_pred_gated.reshape(b, k, d, n).transpose(-2, -1)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            fifo_write_mask = non_prompt_seen & qual_ok
            upd_tok = fifo_write_mask[:, :, None, None, None]
            upd_v = fifo_write_mask[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        next_ptr_state = self.obj_ptr.update_ptr_state(
            ptr_state=p_st,
            feat_2d_prompt=v_prompt,
            prompt_mask_s16=prompt_mask_s16,
            feat_2d_pred=v_pred_gated if v_pred_gated is not None else readout,
            pred_mask_s16=pred_mask_s16,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            st_dtype=st_dtype,
            run_online=has_non_prompt,
        )

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = ObjPtrMemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
            ptr_state=next_ptr_state,
        )
        if self._active_mem_policy()[0] != "fifo":
            q_eval = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
            next_state = self._maybe_apply_eval_mem_policy(
                state,
                next_state,
                hp_mask,
                (non_prompt_seen & qual_ok) if (do_fifo_write and has_non_prompt) else None,
                probs,
                q_eval,
            )
        if return_quality:
            qual_pack = (pred_iou, pred_occ, disc_s16_map)
            if return_readout and return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4, qual_pack
            if return_readout:
                return logits, obj_logits, aux_logits_8, next_state, readout, qual_pack
            if return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4, qual_pack
            return logits, obj_logits, aux_logits_8, next_state, qual_pack
        if return_readout and return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        if return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4
        return logits, obj_logits, aux_logits_8, next_state

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[ObjPtrMemAttnState] = None,
        return_mem_features: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
    ) -> Tuple[Any, ...]:
        if not return_quality:
            return super().forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=state,
                return_mem_features=return_mem_features,
                return_coarse=return_coarse,
            )
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        state_was_none = state is None
        if state is None:
            if f16_seq.is_cuda and torch.is_autocast_enabled("cuda"):
                st_dtype = torch.get_autocast_dtype("cuda")
            elif (not f16_seq.is_cuda) and torch.is_autocast_enabled("cpu"):
                st_dtype = torch.get_autocast_dtype("cpu")
            else:
                st_dtype = f16_seq.dtype
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        any_prompt_per_t, any_non_prompt_per_t, fifo_bounds = self._compute_clip_hints(
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            has_seen_init=state.mem_state.has_seen,
            fifo_valid_init=state.mem_state.fifo_valid,
            state_was_none=state_was_none,
            init_step_idx=state.mem_state.step_idx,
            mem_update_stride=mem_update_stride,
        )

        logits_list = []
        obj_list = []
        aux_list = []
        mem_list = []
        coarse_list = []
        iou_list = []
        occ_list = []
        disc_feat_list = []
        reentry_list = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
                return_coarse=return_coarse,
                return_quality=True,
                max_active_fifo_hint=fifo_bounds[idx],
            )
            if return_mem_features and return_coarse:
                logits_t, obj_t, aux_t, state, readout_t, coarse_t, qual_pack = step_out
                mem_list.append(readout_t)
            elif return_mem_features:
                logits_t, obj_t, aux_t, state, readout_t, qual_pack = step_out
                mem_list.append(readout_t)
                coarse_t = None
            elif return_coarse:
                logits_t, obj_t, aux_t, state, coarse_t, qual_pack = step_out
            else:
                logits_t, obj_t, aux_t, state, qual_pack = step_out
                coarse_t = None
            if len(qual_pack) == 4:
                iou_t, occ_t, disc_f_t, reentry_t = qual_pack
                if reentry_t is not None:
                    reentry_list.append(reentry_t)
            else:
                iou_t, occ_t, disc_f_t = qual_pack
            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)
            if coarse_t is not None:
                coarse_list.append(coarse_t)
            iou_list.append(iou_t)
            occ_list.append(occ_t)
            disc_feat_list.append(disc_f_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        coarse_seq = torch.stack(coarse_list, dim=1) if coarse_list else None
        if reentry_list:
            qual_seq = (
                torch.stack(iou_list, dim=1),
                torch.stack(occ_list, dim=1),
                torch.stack(disc_feat_list, dim=1),
                torch.stack(reentry_list, dim=1),
            )
        else:
            qual_seq = (
                torch.stack(iou_list, dim=1),
                torch.stack(occ_list, dim=1),
                torch.stack(disc_feat_list, dim=1),
            )
        if return_mem_features and return_coarse:
            return logits_seq, obj_seq, aux_seq, state, torch.stack(mem_list, dim=1), coarse_seq, qual_seq
        if return_mem_features:
            return logits_seq, obj_seq, aux_seq, state, torch.stack(mem_list, dim=1), qual_seq
        if return_coarse:
            return logits_seq, obj_seq, aux_seq, state, coarse_seq, qual_seq
        return logits_seq, obj_seq, aux_seq, state, qual_seq



# ---------------------------------------------------------------------------
# Wave-18 SAM-2.1 3-Mask Ambiguity Head + Learned IoU Selection (`MemQualityHeadMultiMask`)
# ---------------------------------------------------------------------------


class MemQualityHeadMultiMask(MemQualityHead):
    """Wave-18 Multi-Mask IoU Scorer + Zero-Init Candidate Selection Gate (`+194` params, `0B` state).

    Subclasses `MemQualityHead` directly (`0` duplicate keys -> exact `0.00e+00` Step-0 warm-start from
    Wave-17 `vid_vit5_s8_sprint_memiou_128m` even with active `mem_qual_gate`!).
    Reuses the shared `norm -> fc1 -> fc2 -> iou_head` trunk for `m=1,2` candidates plus compact
    per-candidate embedding `mm_cand_emb [2, bottleneck_dim]` and residual `mm_iou_delta`, gated by
    zero-init `mm_select_gate = 0.0` (`wd=0.0`, `_no_muon=True`).
    """

    def __init__(
        self,
        mem_dim: int = 256,
        hidden_dim: int = 128,
        bottleneck_dim: int = 64,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            qual_write_thresh=qual_write_thresh,
        )
        self.mm_cand_emb = nn.Parameter(torch.randn(2, int(bottleneck_dim)) * 0.02)
        self.mm_cand_emb._no_weight_decay = True  # type: ignore[attr-defined]
        self.mm_cand_emb._no_muon = True  # type: ignore[attr-defined]

        self.mm_iou_delta = nn.Linear(int(bottleneck_dim), 1)
        self.mm_iou_delta.weight._no_muon = True  # type: ignore[attr-defined]
        nn.init.normal_(self.mm_iou_delta.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.mm_iou_delta.bias, 0.0)

        self.mm_select_gate = nn.Parameter(torch.tensor(0.0))
        self.mm_select_gate._no_weight_decay = True  # type: ignore[attr-defined]
        self.mm_select_gate._no_muon = True  # type: ignore[attr-defined]

    def score_candidate_iou(
        self,
        cand_idx: int,                  # 0 for m=1 (fine/part), 1 for m=2 (context/broad)
        readout: torch.Tensor,          # [B, K, D, H16, W16]
        probs_s16: torch.Tensor,        # [B, K, H16, W16] in [0, 1]
        max_p_s16: torch.Tensor,        # [B, K]
        area_s16: torch.Tensor,         # [B, K]
        corr_2d: torch.Tensor,          # [BK, 17, H16, W16]
        disc_2d: torch.Tensor,          # [BK, 6, H16, W16]
        prompt_ptr: torch.Tensor,       # [B, K, 1, D]
        has_seen_prev: torch.Tensor,    # [B, K] bool
        active_objects: torch.Tensor,   # [B, K] bool
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Score candidate mask `m = cand_idx + 1` -> `pred_iou_m [B, K]` in `[0, 1]`."""
        b, k = readout.shape[:2]
        h = self._extract_hidden(
            readout=readout,
            probs_s16=probs_s16,
            max_p_s16=max_p_s16,
            area_s16=area_s16,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=prompt_ptr,
            has_seen_prev=has_seen_prev,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )
        h_c = h + self.mm_cand_emb[int(cand_idx)].to(dtype=h.dtype).unsqueeze(0)
        raw_iou = (self.iou_head(h_c) + self.mm_iou_delta(h_c)).reshape(b, k).float()
        return (torch.sigmoid(raw_iou) * active_objects.to(dtype=torch.float32)).to(dtype=st_dtype)


class MemoryBankAttentionPropagatorMultiMask(MemoryBankAttentionPropagatorMemQuality):
    """Wave-18 Propagator: Wave-17 `MemQuality + ObjPtr + ObjCrossAttn + DiscMF` + SAM-2.1 3-Mask Selection."""

    supports_coarse_logits: bool = True
    supports_quality_aux: bool = True
    supports_multimask: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
        )
        self.mem_quality: MemQualityHeadMultiMask = MemQualityHeadMultiMask(
            mem_dim=mem_dim,
            hidden_dim=128,
            bottleneck_dim=64,
            qual_write_thresh=qual_write_thresh,
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: ObjPtrMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        return_multimask: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        p_st = state.ptr_state
        assert isinstance(c_st, DiscMFBankCorr16State)
        assert isinstance(p_st, ObjPtrBankState)

        # 1. Wave-12..15 AnchorCorr + MFBankCorr16 + DiscMFBankCorr16 (+ unit-L2 disc_s16_feats)
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur, disc_s16_map = self.corr16.encode_disc_z_with_map(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 2. MemAttn Readout (honoring opt-in Short-Train-FIFO) + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt = mask_encoder(
                f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            prompt_mask_s16 = F.interpolate(
                p_m_bk.float(), size=(h16, w16), mode="area"
            ).reshape(b, k, h16, w16)
            cur_prompt_centroid = ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Wave-16 Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object ObjCrossAttn
        new_seen = m_st.has_seen | hp_mask
        active_objects = valid_objects & new_seen
        has_seen_prev_valid = m_st.has_seen & valid_objects
        readout = self.obj_ptr.read_and_negotiate(
            readout=readout,
            f16=f16,
            ptr_state=p_st,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            cur_prompt_centroid=cur_prompt_centroid,
            hp_mask=hp_mask,
            st_dtype=st_dtype,
        )

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + Wave-18 M=3 Multi-Mask Decode
        h8, w8 = p8.shape[-2], p8.shape[-1]
        h4, w4 = p4.shape[-2], p4.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
            prev_prob_s8=c_st.prev_prob_s8,
            corr_2d=corr_2d,
            has_prev=c_st.has_prev,
            h8=h8,
            w8=w8,
        )
        dec_out = mask_decoder(
            readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
            return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
            warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
            return_pass1=return_coarse, return_multimask=True,
        )
        if return_coarse:
            obj_logits_0, aux_obj_8, coarse_obj_4, mm_logits_4 = dec_out
        else:
            obj_logits_0, aux_obj_8, mm_logits_4 = dec_out

        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Wave-18 SAM-2.1 3-Mask IoU Scoring (`multimask_iou [B, K, 3]`) + Zero-Init Candidate Selection
        logits_0 = soft_aggregate_logits(obj_logits_0, valid_objects=valid_objects, seen_objects=new_seen)
        probs_0 = torch.softmax(logits_0.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_0_bk = probs_0.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual_0 = (
            _dual_area_max_mask(probs_0_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        if (hc, wc) == (h16, w16):
            pred_mask_0_s16 = pred_dual_0[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_0_s16 = F.interpolate(probs_0_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)
        max_p_0 = pred_dual_0[..., 1].float().amax(dim=-1)
        area_0 = pred_mask_0_s16.float().sum(dim=(-2, -1))

        # m=0 uses EXACT parent MemQualityHead -> 0.00e+00 warm-start from trained Wave-17 `sprint_memiou`!
        pred_iou_0, pred_occ = self.mem_quality(
            readout=readout,
            probs_s16=pred_mask_0_s16,
            max_p_s16=max_p_0,
            area_s16=area_0,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=p_st.prompt_ptr,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )

        # Score m=1 (fine/part) & m=2 (context/broad) at s4 -> s16
        cand_ious: List[torch.Tensor] = [pred_iou_0]
        for cand_m in (1, 2):
            agg_m4 = soft_aggregate_logits(
                mm_logits_4[:, :, cand_m].float(), valid_objects=valid_objects, seen_objects=new_seen
            )
            probs_m4 = torch.softmax(agg_m4, dim=1)[:, 1:]  # [B, K, H4, W4] FP32
            probs_m4_bk = probs_m4.reshape(bk, 1, h4, w4)
            dual_m = _dual_area_max_mask(probs_m4_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1)
            if (hc, wc) == (h16, w16):
                probs_m_s16 = dual_m[..., 0].reshape(b, k, h16, w16)
            else:
                probs_m_s16 = F.interpolate(probs_m4_bk, size=(h16, w16), mode="area").reshape(b, k, h16, w16)
            max_p_m = dual_m[..., 1].float().amax(dim=-1)
            area_m = probs_m_s16.float().sum(dim=(-2, -1))
            cand_ious.append(
                self.mem_quality.score_candidate_iou(
                    cand_idx=cand_m - 1,
                    readout=readout,
                    probs_s16=probs_m_s16,
                    max_p_s16=max_p_m,
                    area_s16=area_m,
                    corr_2d=corr_2d,
                    disc_2d=disc_2d,
                    prompt_ptr=p_st.prompt_ptr,
                    has_seen_prev=has_seen_prev_valid,
                    active_objects=active_objects,
                    st_dtype=st_dtype,
                )
            )
        multimask_iou = torch.stack(cand_ious, dim=-1)  # [B, K, 3] in [0, 1]

        # Train: smooth sharp softmax(10 * iou) across all 3 candidates (0 dead grads even if oracle_w=0);
        # Eval / streaming inference: exact SAM-2.1 `argmax_m multimask_iou` selection!
        if self.training:
            sel_w = F.softmax(multimask_iou.float() * 10.0, dim=-1)  # [B, K, 3]
        else:
            best_idx = multimask_iou.float().argmax(dim=-1)          # [B, K]
            sel_w = F.one_hot(best_idx, num_classes=3).to(dtype=torch.float32)

        cand_4 = (mm_logits_4.float() * sel_w[:, :, :, None, None]).sum(dim=2)  # [B, K, H4, W4]
        cand_full = F.interpolate(
            cand_4.reshape(bk, 1, h4, w4), size=out_hw, mode="bilinear", align_corners=False
        ).reshape(b, k, out_hw[0], out_hw[1])

        gate_mm = torch.tanh(self.mem_quality.mm_select_gate.float())
        obj_logits = (obj_logits_0.float() + gate_mm * (cand_full - obj_logits_0.float())).to(dtype=obj_logits_0.dtype)
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)

        sel_iou = (multimask_iou.float() * sel_w).sum(dim=-1)
        pred_iou = (pred_iou_0.float() + gate_mm * (sel_iou - pred_iou_0.float())).clamp(0.0, 1.0).to(dtype=st_dtype)

        # Winning selected mask feeds all 4 memory banks (exact `probs_0` when `mm_select_gate == 0.0`!)
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)
        max_p = pred_dual[..., 1].float().amax(dim=-1)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))

        is_conf_vis_base = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        write_scale, is_conf_vis, qual_ok = self.mem_quality.compute_write_modulation(
            pred_iou=pred_iou,
            pred_occ=pred_occ,
            is_conf_vis_base=is_conf_vis_base,
        )
        if torch.is_grad_enabled():
            qual_zero_anchor = 0.0 * (
                pred_iou.float().sum()
                + pred_occ.float().sum()
                + multimask_iou.float().sum()
                + mm_logits_4.float().sum()
                + self.mem_quality.mem_qual_gate.float()
                + self.mem_quality.mm_select_gate.float()
            )
            logits = logits + qual_zero_anchor.to(dtype=logits.dtype)

        # 6. Update Permanent Anchor, Quality-Gated FIFO, `t_prev_vis`, s8 prev_prob, DiscMF & ObjPtrBank
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        v_pred_gated: Optional[torch.Tensor] = None
        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            v_pred = mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_gated = (v_pred * write_scale.to(dtype=st_dtype)[:, :, None, None, None]).to(dtype=st_dtype)
            v_pred_tok = v_pred_gated.reshape(b, k, d, n).transpose(-2, -1)
            if self.max_recent_frames > 1:
                pushed_k = torch.cat([fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [m_st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)],
                    dim=2,
                )
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            fifo_write_mask = non_prompt_seen & qual_ok
            upd_tok = fifo_write_mask[:, :, None, None, None]
            upd_v = fifo_write_mask[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid

        next_ptr_state = self.obj_ptr.update_ptr_state(
            ptr_state=p_st,
            feat_2d_prompt=v_prompt,
            prompt_mask_s16=prompt_mask_s16,
            feat_2d_pred=v_pred_gated if v_pred_gated is not None else readout,
            pred_mask_s16=pred_mask_s16,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            st_dtype=st_dtype,
            run_online=has_non_prompt,
        )

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = ObjPtrMemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
            ptr_state=next_ptr_state,
        )
        if self._active_mem_policy()[0] != "fifo":
            q_eval = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
            next_state = self._maybe_apply_eval_mem_policy(
                state,
                next_state,
                hp_mask,
                (non_prompt_seen & qual_ok) if (do_fifo_write and has_non_prompt) else None,
                probs,
                q_eval,
            )
        extras: List[Any] = []
        if return_readout:
            extras.append(readout)
        if return_coarse:
            extras.append(coarse_logits_4)
        if return_quality:
            extras.append((pred_iou, pred_occ, disc_s16_map))
        if return_multimask:
            extras.append((mm_logits_4, multimask_iou))
        return (logits, obj_logits, aux_logits_8, next_state, *extras)

    def forward_clip_from_features(
        self,
        f16_seq: torch.Tensor,
        p8_seq: torch.Tensor,
        p4_seq: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = True,
        mem_update_stride: int = 1,
        state: Optional[ObjPtrMemAttnState] = None,
        return_mem_features: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        return_multimask: bool = False,
    ) -> Tuple[Any, ...]:
        if not return_multimask:
            return super().forward_clip_from_features(
                f16_seq=f16_seq,
                p8_seq=p8_seq,
                p4_seq=p4_seq,
                out_hw=out_hw,
                prompt_masks=prompt_masks,
                has_prompt=has_prompt,
                valid_objects=valid_objects,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                state=state,
                return_mem_features=return_mem_features,
                return_coarse=return_coarse,
                return_quality=return_quality,
            )
        b, t, _, h16, w16 = f16_seq.shape
        k = has_prompt.shape[2]
        state_was_none = state is None
        if state is None:
            if f16_seq.is_cuda and torch.is_autocast_enabled("cuda"):
                st_dtype = torch.get_autocast_dtype("cuda")
            elif (not f16_seq.is_cuda) and torch.is_autocast_enabled("cpu"):
                st_dtype = torch.get_autocast_dtype("cpu")
            else:
                st_dtype = f16_seq.dtype
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        any_prompt_per_t, any_non_prompt_per_t, fifo_bounds = self._compute_clip_hints(
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            has_seen_init=state.mem_state.has_seen,
            fifo_valid_init=state.mem_state.fifo_valid,
            state_was_none=state_was_none,
            init_step_idx=state.mem_state.step_idx,
            mem_update_stride=mem_update_stride,
        )

        logits_list = []
        obj_list = []
        aux_list = []
        mem_list = []
        coarse_list = []
        iou_list = []
        occ_list = []
        disc_feat_list = []
        mm_logits_list = []
        mm_iou_list = []
        for idx in range(t):
            step_out = self.step_from_features(
                f16=f16_seq[:, idx],
                p8=p8_seq[:, idx],
                p4=p4_seq[:, idx],
                out_hw=out_hw,
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                valid_objects=valid_objects,
                state=state,
                mask_encoder=mask_encoder,
                mask_decoder=mask_decoder,
                return_aux=return_aux,
                mem_update_stride=mem_update_stride,
                has_any_prompt_hint=any_prompt_per_t[idx],
                has_any_non_prompt_seen_hint=any_non_prompt_per_t[idx],
                return_readout=return_mem_features,
                return_coarse=return_coarse,
                return_quality=return_quality,
                return_multimask=True,
                max_active_fifo_hint=fifo_bounds[idx],
            )
            logits_t, obj_t, aux_t, state = step_out[0], step_out[1], step_out[2], step_out[3]
            pos = 4
            if return_mem_features:
                mem_list.append(step_out[pos])
                pos += 1
            if return_coarse:
                coarse_t = step_out[pos]
                pos += 1
                if coarse_t is not None:
                    coarse_list.append(coarse_t)
            if return_quality:
                iou_t, occ_t, disc_f_t = step_out[pos]
                pos += 1
                iou_list.append(iou_t)
                occ_list.append(occ_t)
                disc_feat_list.append(disc_f_t)
            mm_l_t, mm_i_t = step_out[pos]
            mm_logits_list.append(mm_l_t)
            mm_iou_list.append(mm_i_t)

            logits_list.append(logits_t)
            obj_list.append(obj_t)
            if aux_t is not None:
                aux_list.append(aux_t)

        logits_seq = torch.stack(logits_list, dim=1)
        obj_seq = torch.stack(obj_list, dim=1)
        aux_seq = torch.stack(aux_list, dim=1) if aux_list else None
        out_extras: List[Any] = []
        if return_mem_features:
            out_extras.append(torch.stack(mem_list, dim=1))
        if return_coarse:
            out_extras.append(torch.stack(coarse_list, dim=1) if coarse_list else None)
        if return_quality:
            out_extras.append(
                (
                    torch.stack(iou_list, dim=1),
                    torch.stack(occ_list, dim=1),
                    torch.stack(disc_feat_list, dim=1),
                )
            )
        out_extras.append((torch.stack(mm_logits_list, dim=1), torch.stack(mm_iou_list, dim=1)))
        return (logits_seq, obj_seq, aux_seq, state, *out_extras)



# ---------------------------------------------------------------------------
# Wave-19 Non-Negative Quality-Ranked Memory Admission (`MemQualityHeadV2` + `QualityRankedFIFO`)
# ---------------------------------------------------------------------------


@dataclass
class QualityRankedMemAttnState:
    """Wave-19 causal streaming state: Wave-16/17 `ObjPtrMemAttnState` + `[B, K, M_recent]` slot quality scores (`+10 B/obj`)."""

    mem_state: MemAttnState
    corr_state: DiscMFBankCorr16State
    ptr_state: ObjPtrBankState
    fifo_qual: torch.Tensor  # [B, K, M_recent] in st_dtype (-1.0 for empty slots)


class MemQualityHeadV2(MemQualityHead):
    """Wave-19 Non-Negative Quality Admission Gate (`0` extra params, `0` duplicate keys -> exact Wave-17 ckpt compat!).

    Fixes Round-17 negative `mem_qual_gate` sign-drift (`#495/#498`) with:
      1. Strictly non-negative `gate_pos in [0, 1]` (`exact 0.0` at `theta <= 0` so negative warmup swings can
         NEVER invert write weights or falsely block clean frames!) paired with a leaky straight-through backward
         slope (`1.0` at `theta >= 0`, `0.25` at `theta < 0`) so Step-1 grad is `1.0` and any negative swing can
         always recover cleanly back above `0.0` once `pred_iou`/`pred_occ` calibrate!
      2. Pure monotone attenuation (`write_scale = (1.0 - gate_pos * (1.0 - q_score)).clamp_min(0.2)`, fix `M-QUAL-1`)
         so noisy predicted FIFO values NEVER amplify above clean GT prompt values (`1.0x`), while low-quality /
         occluded frames are attenuated and hard-blocked across all 4 memory banks (`QualityRankedFIFO`, `ObjPtrBank`,
         `t_prev_vis`, `DiscMF`). Deliberately omits an upper clamp at `1.0` so PyTorch's subgradient at `gate_pos == 0`
         stays non-zero, letting `mem_qual_gate` open cleanly positive instead of trapping negative!
    """

    def compute_write_modulation_v2(
        self,
        pred_iou: torch.Tensor,          # [B, K] in [0, 1]
        pred_occ: torch.Tensor,          # [B, K] visibility logit
        is_conf_vis_base: torch.Tensor,  # [B, K] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(write_scale, is_conf_vis_gated, qual_ok, q_score, gate_pos)` with exact Step-0 identity."""
        q_score = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
        gate_raw = torch.tanh(self.mem_qual_gate.float())
        gate_st = torch.where(gate_raw >= 0.0, gate_raw, 0.25 * gate_raw)
        gate_pos = gate_raw.clamp_min(0.0).detach() + (gate_st - gate_st.detach())
        # Stability (M-QUAL-1): pure monotone attenuation in [0.2, 1.0] (NO upper clamp at 1.0 -> non-zero grad at 0!)
        # Exact write_scale == 1.0 & eff_thresh == 0.0 when gate_pos == 0.0 -> 0.00e+00 Step-0 warm-start!
        write_scale = (1.0 - gate_pos * (1.0 - q_score)).clamp_min(0.2)
        eff_thresh = self.qual_write_thresh * gate_pos.detach()
        qual_ok = q_score.detach() >= eff_thresh
        is_conf_vis_gated = is_conf_vis_base & qual_ok
        return write_scale, is_conf_vis_gated, qual_ok, q_score, gate_pos


class MemoryBankAttentionPropagatorMemV3(MemoryBankAttentionPropagatorMemQuality):
    """Wave-19 Propagator: `MemQualityHeadV2` (non-negative gate) + Branchless `QualityRankedFIFO` Eviction.

    Always preserves permanent `t=0` prompt + immediate `t-1` frame + top-`pred_iou * sigmoid(pred_occ)`
    historical spatial memory frames (evicting the lowest-quality historical slot instead of blindly evicting
    the oldest slot), with exact `0.00e+00` Step-0 warm-start from Wave-15/16/17 (`+10 B/obj` state, `0B` drift at `T=500`).
    """

    supports_coarse_logits: bool = True
    supports_quality_aux: bool = True
    supports_quality_ranked_fifo: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
        )
        self.mem_quality: MemQualityHeadV2 = MemQualityHeadV2(
            mem_dim=mem_dim,
            hidden_dim=128,
            bottleneck_dim=64,
            qual_write_thresh=qual_write_thresh,
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> QualityRankedMemAttnState:
        base = super().init_state(batch_size, num_objects, h16, w16, device, dtype)
        return QualityRankedMemAttnState(
            mem_state=base.mem_state,
            corr_state=base.corr_state,
            ptr_state=base.ptr_state,
            fifo_qual=torch.full(
                (batch_size, num_objects, self.max_recent_frames), -1.0, device=device, dtype=dtype
            ),
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: QualityRankedMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        p_st = state.ptr_state
        assert isinstance(c_st, DiscMFBankCorr16State)
        assert isinstance(p_st, ObjPtrBankState)

        # 1. Wave-12..15 AnchorCorr + MFBankCorr16 + DiscMFBankCorr16 (+ unit-L2 disc_s16_feats)
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur, disc_s16_map = self.corr16.encode_disc_z_with_map(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 2. MemAttn Readout (honoring opt-in Short-Train-FIFO) + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, hp_mask)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            if getattr(mask_encoder, "supports_comp_mem", False):
                p_comp_fg = compute_competitor_max_masks(p_m, valid_objects=valid_objects, seen_objects=hp_mask)
                v_prompt = mask_encoder(
                    f16_bk,
                    p_m_bk,
                    p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                    comp_fg_mask=p_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            else:
                v_prompt = mask_encoder(
                    f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            prompt_mask_s16 = F.interpolate(
                p_m_bk.float(), size=(h16, w16), mode="area"
            ).reshape(b, k, h16, w16)
            cur_prompt_centroid = ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Wave-16 Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object ObjCrossAttn
        new_seen = m_st.has_seen | hp_mask
        active_objects = valid_objects & new_seen
        has_seen_prev_valid = m_st.has_seen & valid_objects
        readout = self.obj_ptr.read_and_negotiate(
            readout=readout,
            f16=f16,
            ptr_state=p_st,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            cur_prompt_centroid=cur_prompt_centroid,
            hp_mask=hp_mask,
            st_dtype=st_dtype,
        )

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + High-Res PS4x-GN Mask Decode
        h8, w8 = p8.shape[-2], p8.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        if getattr(mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8,
                corr_2d=corr_2d,
                has_prev=c_st.has_prev,
                h8=h8,
                w8=w8,
            )
            dec_out = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                return_pass1=return_coarse,
            )
            if return_coarse:
                obj_logits, aux_obj_8, coarse_obj_4 = dec_out
            else:
                obj_logits, aux_obj_8 = dec_out
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Wave-19 Non-Negative `MemQualityHeadV2` (`pred_iou`, `pred_occ`, `gate_pos >= 0`)
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)

        max_p = pred_dual[..., 1].float().amax(dim=-1)
        # 128M-P1-05: native stride-16 visibility area (unaffected by max_corr_tokens cap at high res)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))
        pred_iou, pred_occ = self.mem_quality(
            readout=readout,
            probs_s16=pred_mask_s16,
            max_p_s16=max_p,
            area_s16=area_s16,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=p_st.prompt_ptr,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )
        is_conf_vis_base = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        write_scale, is_conf_vis, qual_ok, q_score, gate_pos = self.mem_quality.compute_write_modulation_v2(
            pred_iou=pred_iou,
            pred_occ=pred_occ,
            is_conf_vis_base=is_conf_vis_base,
        )
        if torch.is_grad_enabled():
            qual_zero_anchor = 0.0 * (
                pred_iou.float().sum() + pred_occ.float().sum() + self.mem_quality.mem_qual_gate.float()
            )
            logits = logits + qual_zero_anchor.to(dtype=logits.dtype)

        # 6. Update Permanent Anchor, `QualityRankedFIFO`, `t_prev_vis`, s8 prev_prob, DiscMF & ObjPtrBank
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        fifo_qual_cur = state.fifo_qual.to(dtype=st_dtype)
        v_pred_gated: Optional[torch.Tensor] = None
        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            if getattr(mask_encoder, "supports_comp_mem", False):
                pred_comp_fg = compute_competitor_max_masks(probs, valid_objects=valid_objects, seen_objects=new_seen)
                v_pred = mask_encoder(
                    f16_bk,
                    probs_bk,
                    pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                    comp_fg_mask=pred_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            else:
                v_pred = mask_encoder(
                    f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_gated = (v_pred * write_scale.to(dtype=st_dtype)[:, :, None, None, None]).to(dtype=st_dtype)
            v_pred_tok = v_pred_gated.reshape(b, k, d, n).transpose(-2, -1)

            if self.max_recent_frames > 1:
                m_rec = self.max_recent_frames
                # Branchless order-preserving Quality-Ranked Eviction:
                # - Keeps `t=0` prompt (permanent) + incoming frame at slot `M-1` (`t-1` immediate on next step)
                # - Drops the 1 lowest-quality historical slot (exact slot `0` FIFO when `gate_pos == 0.0`!)
                recency = (
                    torch.arange(m_rec, device=f16.device, dtype=torch.float32) * (1e-3 / float(m_rec))
                ).view(1, 1, m_rec)
                valid_score = gate_pos.detach() * fifo_qual_cur.float().clamp(0.0, 1.0) + recency
                slot_scores = torch.where(m_st.fifo_valid, valid_score, -2.0 + recency)
                evict_idx = slot_scores.argmin(dim=2)  # [B, K] in [0, m_rec - 1]
                r_grid = torch.arange(m_rec - 1, device=f16.device, dtype=torch.long).view(1, 1, m_rec - 1)
                keep_idx = r_grid + (r_grid >= evict_idx.unsqueeze(-1)).to(dtype=torch.long)
                kept_k = torch.gather(fifo_k, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_v = torch.gather(fifo_v, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_valid = torch.gather(m_st.fifo_valid, 2, keep_idx)
                kept_qual = torch.gather(fifo_qual_cur, 2, keep_idx)
                pushed_k = torch.cat([kept_k, k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([kept_v, v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [kept_valid, torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2
                )
                pushed_qual = torch.cat([kept_qual, q_score.detach().to(dtype=st_dtype).unsqueeze(2)], dim=2)
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
                pushed_qual = q_score.detach().to(dtype=st_dtype).unsqueeze(2)

            fifo_write_mask = non_prompt_seen & qual_ok
            upd_tok = fifo_write_mask[:, :, None, None, None]
            upd_v = fifo_write_mask[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
            next_fifo_qual = torch.where(upd_v, pushed_qual, fifo_qual_cur)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid
            next_fifo_qual = fifo_qual_cur

        next_ptr_state = self.obj_ptr.update_ptr_state(
            ptr_state=p_st,
            feat_2d_prompt=v_prompt,
            prompt_mask_s16=prompt_mask_s16,
            feat_2d_pred=v_pred_gated if v_pred_gated is not None else readout,
            pred_mask_s16=pred_mask_s16,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            st_dtype=st_dtype,
            run_online=has_non_prompt,
        )

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)

        next_state = QualityRankedMemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
            ptr_state=next_ptr_state,
            fifo_qual=next_fifo_qual.to(dtype=st_dtype),
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state,
                next_state,
                hp_mask,
                (non_prompt_seen & qual_ok) if (do_fifo_write and has_non_prompt) else None,
                probs,
                q_score,
            )
        if return_quality:
            qual_pack = (pred_iou, pred_occ, disc_s16_map)
            if return_readout and return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4, qual_pack
            if return_readout:
                return logits, obj_logits, aux_logits_8, next_state, readout, qual_pack
            if return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4, qual_pack
            return logits, obj_logits, aux_logits_8, next_state, qual_pack
        if return_readout and return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        if return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4
        return logits, obj_logits, aux_logits_8, next_state


# ---------------------------------------------------------------------------
# Wave-20 MOSE-Crushing `LocalCorrS8` (O(HW x 25) s8 5x5 4D Correspondence) + `CompMemEnc`
# ---------------------------------------------------------------------------


@dataclass
class LocalCorrS8State:
    """Bounded O(1) shared object-agnostic stride-8 previous-frame descriptor state (`0.23 MB` @ 384p, `0B`/extra obj)."""

    prev_phi_s8: torch.Tensor  # [B, C_s8, 2*H16, 2*W16] unit-L2 normalized s8 descriptors in st_dtype
    has_prev_s8: torch.Tensor  # [B] bool


@dataclass
class S8CorrQualityMemAttnState:
    """Wave-20 causal streaming state: Wave-19 `QualityRankedMemAttnState` + shared `LocalCorrS8State`."""

    mem_state: MemAttnState
    corr_state: DiscMFBankCorr16State
    ptr_state: ObjPtrBankState
    fifo_qual: torch.Tensor  # [B, K, M_recent] in st_dtype
    s8_state: LocalCorrS8State


class LocalCorrS8(nn.Module):
    """Wave-20 `O(HW x 25)` High-Res Stride-8 Local `5x5` (`r=2`) 4D Correspondence Matcher.

    Gives tiny `16x16`–`32x32` MOSE objects `4x` higher token resolution than `s16` for crisp frame-to-frame
    mask warping, competitor tracking, and local FG/BG cosine margin (`+8,258` params, `0.23 MB` shared state
    independent of `K`, ZERO quadratic `s8` attention, ZERO `bmm`/6D temp spikes, `0` graph breaks).
    """

    OUT_CHANNELS: int = 4  # [warped_local_s8, warped_other_s8, local_margin_s8, local_conf_s8]

    def __init__(self, p8_dim: int = 256, corr_s8_dim: int = 32, radius: int = 2) -> None:
        super().__init__()
        self.p8_dim = int(p8_dim)
        self.corr_s8_dim = int(corr_s8_dim)
        self.radius = int(radius)
        self.win_size = 2 * self.radius + 1

        self.phi_proj = nn.Sequential(
            nn.Conv2d(self.p8_dim, self.corr_s8_dim, kernel_size=1, bias=False),
            LayerNorm2d(self.corr_s8_dim),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.log_temp._no_weight_decay = True  # type: ignore[attr-defined]
        self.log_temp._no_muon = True  # type: ignore[attr-defined]
        self.dustbin_logit = nn.Parameter(torch.tensor(1.0))
        self.dustbin_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.dustbin_logit._no_muon = True  # type: ignore[attr-defined]

    def init_state(
        self,
        batch_size: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> LocalCorrS8State:
        return LocalCorrS8State(
            prev_phi_s8=torch.zeros(
                (batch_size, self.corr_s8_dim, max(2 * h16, 1), max(2 * w16, 1)),
                device=device,
                dtype=dtype,
            ),
            has_prev_s8=torch.zeros((batch_size,), device=device, dtype=torch.bool),
        )

    def encode_phi_s8(self, p8: torch.Tensor) -> torch.Tensor:
        """Return unit-L2 normalized stride-8 descriptors `[B, C_s8, H8, W8]` in FP32."""
        return _safe_l2_normalize(self.phi_proj(p8).float(), dim=1)

    def pack_next_state(
        self,
        phi_cur_s8: torch.Tensor,  # [B, C_s8, H8, W8] FP32
        state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> LocalCorrS8State:
        b, _, h8, w8 = phi_cur_s8.shape
        h8_st, w8_st = state.prev_phi_s8.shape[-2], state.prev_phi_s8.shape[-1]
        phi_st = phi_cur_s8.to(dtype=st_dtype)
        if (h8, w8) == (h8_st, w8_st):
            next_phi = phi_st
        elif h8 <= h8_st and w8 <= w8_st:
            next_phi = F.pad(phi_st, (0, w8_st - w8, 0, h8_st - h8))
        else:
            next_phi = F.interpolate(
                phi_cur_s8.float(), size=(h8_st, w8_st), mode="bilinear", align_corners=False
            ).to(dtype=st_dtype)
        return LocalCorrS8State(
            prev_phi_s8=next_phi.contiguous(),
            has_prev_s8=torch.ones((b,), device=phi_cur_s8.device, dtype=torch.bool),
        )

    def _prepare_s8_inputs(
        self,
        phi_cur_s8: torch.Tensor,      # [B, C_s8, H8, W8] FP32
        prev_prob_s8: torch.Tensor,    # [B, K, H8_st, W8_st]
        has_prev: torch.Tensor,        # [B, K] bool
        valid_objects: torch.Tensor,   # [B, K] bool
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h8, w8 = phi_cur_s8.shape
        k = has_prev.shape[1]

        # 1. Exact 1-to-1 align prev_phi_s8 to (h8, w8) (zero blur on 480x854 / 130x214!)
        p_st = s8_state.prev_phi_s8
        if p_st.shape[-2:] == (h8, w8):
            phi_prev_st = p_st.to(dtype=st_dtype)
        elif p_st.shape[-2] >= h8 and p_st.shape[-1] >= w8:
            phi_prev_st = p_st[..., :h8, :w8].to(dtype=st_dtype)
        else:
            phi_prev_st = F.interpolate(
                p_st.float(), size=(h8, w8), mode="bilinear", align_corners=False
            ).to(dtype=st_dtype)

        # 2. Align & mask prev_prob_s8 + compute exact O(K) leave-one-out competitor mask at s8
        if prev_prob_s8.shape[-2:] != (h8, w8):
            prev_m = F.interpolate(
                prev_prob_s8.float(), size=(h8, w8), mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)
        else:
            prev_m = prev_prob_s8.float().clamp(0.0, 1.0)

        has_prev_valid = has_prev & valid_objects & s8_state.has_prev_s8.unsqueeze(1)
        hp_mask_4d = has_prev_valid.view(b, k, 1, 1)
        prev_m_valid = torch.where(hp_mask_4d, prev_m, torch.zeros_like(prev_m))
        prev_o_valid = compute_competitor_max_masks(
            prev_m_valid, valid_objects=valid_objects, seen_objects=has_prev_valid
        )
        mo_cat = torch.cat([prev_m_valid, prev_o_valid], dim=1)  # [B, 2*K, H8, W8]
        hp_f = has_prev_valid.float().view(b, k, 1, 1)
        return phi_cur_s8.to(dtype=st_dtype), phi_prev_st, mo_cat, hp_f

    def _compute_scale_maps(
        self,
        phi_cur_st: torch.Tensor,   # [B, C_s8, H8, W8]
        phi_prev_st: torch.Tensor,  # [B, C_s8, H8, W8]
        mo_cat: torch.Tensor,       # [B, 2*K, H8, W8] FP32
        hp_f: torch.Tensor,         # [B, K, 1, 1] FP32
        dilation: int,
        log_temp: torch.Tensor,
        dustbin_logit: torch.Tensor,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vectorized O(HW x 25) single-scale local 5x5 4D correspondence (`[B*K, 4, H8, W8]`)."""
        b, c_s8, h8, w8 = phi_cur_st.shape
        k = hp_f.shape[1]
        ws = self.win_size
        pad = self.radius * int(dilation)
        p25 = ws * ws
        hw = h8 * w8

        use_triton_lc = is_triton_local_corr_enabled() and phi_cur_st.is_cuda
        if use_triton_lc:
            sim_25 = triton_local_corr4d(
                phi_cur_st, phi_prev_st, radius=self.radius, dilation=int(dilation)
            ).clamp(-1.5, 1.5)
            in_bounds = get_local_corr_in_bounds(
                h8, w8, radius=self.radius, dilation=int(dilation), device=phi_cur_st.device
            )
        else:
            phi_prev_cols = F.unfold(
                phi_prev_st, kernel_size=ws, dilation=int(dilation), padding=pad
            ).reshape(b, c_s8, p25, hw)
            sim_25 = (
                (phi_cur_st.reshape(b, c_s8, 1, hw) * phi_prev_cols)
                .sum(dim=1, dtype=torch.float32)
                .reshape(b, p25, h8, w8)
                .clamp(-1.5, 1.5)
            )
            in_bounds = (
                F.unfold(
                    torch.ones((1, 1, h8, w8), device=phi_cur_st.device, dtype=torch.float32),
                    kernel_size=ws,
                    dilation=int(dilation),
                    padding=pad,
                ).reshape(1, p25, h8, w8)
                > 0.5
            )

        inv_temp = log_temp.float().clamp(-2.0, 4.0).exp()
        logits_25 = torch.where(in_bounds, sim_25 * inv_temp, torch.full_like(sim_25, -1e4))
        dust = dustbin_logit.float().clamp(-6.0, 6.0).view(1, 1, 1, 1).expand(b, 1, h8, w8)
        attn_26 = torch.softmax(torch.cat([logits_25, dust], dim=1), dim=1)  # [B, 26, H8, W8]
        attn_25 = attn_26[:, :p25]                                           # [B, 25, H8, W8]
        local_conf = (1.0 - attn_26[:, p25 : p25 + 1]).clamp(0.0, 1.0)       # [B, 1, H8, W8]

        attn_sim = attn_25 * sim_25                                        # [B, 25, H8, W8]
        tot_sim_num = attn_sim.sum(dim=1, keepdim=True)                    # [B, 1, H8, W8] shared across K!
        if use_triton_lc:
            ro, fg_sim_num = triton_local_mask_warp(
                attn_25, attn_sim, mo_cat, radius=self.radius, dilation=int(dilation)
            )
            warped_local = ro[:, :k]                                       # [B, K, H8, W8]
            warped_other = ro[:, k:]                                       # [B, K, H8, W8]
        else:
            mo_win = F.unfold(
                mo_cat, kernel_size=ws, dilation=int(dilation), padding=pad
            ).reshape(b, 2 * k, p25, h8, w8)
            m_win = mo_win[:, :k]

            ro = (attn_25.unsqueeze(1) * mo_win).sum(dim=2)                # [B, 2*K, H8, W8] fused self + other!
            warped_local = ro[:, :k]                                       # [B, K, H8, W8]
            warped_other = ro[:, k:]                                       # [B, K, H8, W8]
            fg_sim_num = (attn_sim.unsqueeze(1) * m_win).sum(dim=2)        # [B, K, H8, W8]
        bg_sim_num = tot_sim_num - fg_sim_num                              # exact sum(a * s * (1 - m))!

        sum_fg = warped_local.clamp(0.0, 1.0)
        sum_bg = (local_conf - sum_fg).clamp_min(0.0)
        sim_fg = torch.where(sum_fg > 1e-3, fg_sim_num / sum_fg.clamp_min(1e-3), torch.zeros_like(sum_fg))
        sim_bg = torch.where(sum_bg > 1e-3, bg_sim_num / sum_bg.clamp_min(1e-3), torch.zeros_like(sum_bg))
        local_margin = (sim_fg - sim_bg).clamp(-2.0, 2.0)

        out_bk4 = torch.stack(
            [
                sum_fg * hp_f,
                warped_other.clamp(0.0, 1.0) * hp_f,
                local_margin * hp_f,
                local_conf.expand(b, k, h8, w8) * hp_f,
            ],
            dim=2,
        ).reshape(b * k, 4, h8, w8)
        return out_bk4.to(dtype=st_dtype).contiguous()

    def compute_local_maps(
        self,
        phi_cur_s8: torch.Tensor,      # [B, C_s8, H8, W8] FP32
        prev_prob_s8: torch.Tensor,    # [B, K, H8_st, W8_st]
        has_prev: torch.Tensor,        # [B, K] bool
        valid_objects: torch.Tensor,   # [B, K] bool
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `[B*K, 4, H8, W8]` in `st_dtype`: `[warped_local, warped_other, local_margin, local_conf]`."""
        phi_cur_st, phi_prev_st, mo_cat, hp_f = self._prepare_s8_inputs(
            phi_cur_s8, prev_prob_s8, has_prev, valid_objects, s8_state, st_dtype
        )
        return self._compute_scale_maps(
            phi_cur_st=phi_cur_st,
            phi_prev_st=phi_prev_st,
            mo_cat=mo_cat,
            hp_f=hp_f,
            dilation=1,
            log_temp=self.log_temp,
            dustbin_logit=self.dustbin_logit,
            st_dtype=st_dtype,
        )


class MemoryBankAttentionPropagatorS8Corr(MemoryBankAttentionPropagatorMemV3):
    """Wave-20 MOSE-Crushing Propagator: `LocalCorrS8` (`O(HW x 25)`) + `CompMemEnc` + `MemQualityV2` + `QualityRankedFIFO`.

    Subclasses `MemoryBankAttentionPropagatorMemV3` directly (`0` duplicate keys -> exact `0.00e+00` Step-0
    warm-start from Wave-15/16/17/19 checkpoints, `+8,258` propagator params, `+0.23 MB` shared `s8` state
    with `0B` per extra object, `0B` drift at `T=500`, `0` graph breaks).
    """

    supports_coarse_logits: bool = True
    supports_quality_aux: bool = True
    supports_quality_ranked_fifo: bool = True
    supports_s8_corr: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        corr_s8_radius: int = 2,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
        )
        self.local_corr_s8 = LocalCorrS8(p8_dim=p8_dim, corr_s8_dim=corr_s8_dim, radius=corr_s8_radius)

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> S8CorrQualityMemAttnState:
        base = super().init_state(batch_size, num_objects, h16, w16, device, dtype)
        return S8CorrQualityMemAttnState(
            mem_state=base.mem_state,
            corr_state=base.corr_state,
            ptr_state=base.ptr_state,
            fifo_qual=base.fifo_qual,
            s8_state=self.local_corr_s8.init_state(batch_size, h16, w16, device, dtype),
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: S8CorrQualityMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        b, d, h16, w16 = f16.shape
        k = has_prompt.shape[1]
        bk = b * k
        n = h16 * w16

        if valid_objects is None:
            valid_objects = torch.ones((b, k), dtype=torch.bool, device=f16.device)
        else:
            valid_objects = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_objects

        if f16.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not f16.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = f16.dtype
        f16 = f16.to(dtype=st_dtype)
        m_st = state.mem_state
        c_st = state.corr_state
        p_st = state.ptr_state
        s8_st = state.s8_state
        assert isinstance(c_st, DiscMFBankCorr16State)
        assert isinstance(p_st, ObjPtrBankState)
        assert isinstance(s8_st, LocalCorrS8State)

        # 1. Wave-12..15 AnchorCorr + MFBankCorr16 + DiscMFBankCorr16 (+ unit-L2 disc_s16_feats)
        phi_cur, hc, wc = self.corr16.encode_phi(f16, st_dtype)
        nc = hc * wc
        corr_2d = self.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = self.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur, disc_s16_map = self.corr16.encode_disc_z_with_map(f16, hc, wc, st_dtype)
        disc_2d, p_disc_prev = self.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = self.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        # 1b. Wave-20 O(HW x 25) Stride-8 Local 5x5 4D Correspondence
        phi_cur_s8 = self.local_corr_s8.encode_phi_s8(p8)
        local_corr_s8 = self.local_corr_s8.compute_local_maps(
            phi_cur_s8=phi_cur_s8,
            prev_prob_s8=c_st.prev_prob_s8,
            has_prev=c_st.has_prev,
            valid_objects=valid_objects,
            s8_state=s8_st,
            st_dtype=st_dtype,
        )

        # 2. MemAttn Readout (honoring opt-in Short-Train-FIFO) + Sensory GRU
        pos2d = build_2d_sincos_pos_emb(h16, w16, d, f16.device, st_dtype)
        k_frame = self.key_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = self.query_enc(f16).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d

        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        prompt_k = m_st.prompt_k.to(dtype=st_dtype)
        prompt_v = m_st.prompt_v.to(dtype=st_dtype)
        fifo_k = m_st.fifo_k.to(dtype=st_dtype)
        fifo_v = m_st.fifo_v.to(dtype=st_dtype)
        sensory_cur = m_st.sensory.to(dtype=st_dtype)

        x = self._run_mem_cross_attn(
            q_bk=q_bk,
            prompt_k=prompt_k,
            prompt_v=prompt_v,
            fifo_k=fifo_k,
            fifo_v=fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        x = self.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d

        sensory_prev = sensory_cur.reshape(bk, d, h16, w16)
        sensory_cand = self.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = self.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Prompt Injection + Wave-20 Competitor-Aware Memory Encoding (0 graph breaks)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_any_prompt = True
        elif prompt_mask is None:
            has_any_prompt = False
        elif has_any_prompt_hint is not None:
            has_any_prompt = has_any_prompt_hint
        else:
            has_any_prompt = bool(hp_mask.any().item())

        if prompt_mask is not None and has_any_prompt:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = compute_other_masks(p_m, hp_mask)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            if getattr(mask_encoder, "supports_comp_mem", False):
                p_comp_fg = compute_competitor_max_masks(p_m, valid_objects=valid_objects, seen_objects=hp_mask)
                v_prompt = mask_encoder(
                    f16_bk,
                    p_m_bk,
                    p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                    comp_fg_mask=p_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            else:
                v_prompt = mask_encoder(
                    f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1])
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = (
                _dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            )
            prompt_mask_s16 = F.interpolate(
                p_m_bk.float(), size=(h16, w16), mode="area"
            ).reshape(b, k, h16, w16)
            cur_prompt_centroid = ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            hp_spatial = hp_mask[:, :, None, None, None]
            readout = torch.where(hp_spatial, v_prompt, readout)
            sensory_after_prompt = torch.where(hp_spatial, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_prompt = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Wave-16 Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object ObjCrossAttn
        new_seen = m_st.has_seen | hp_mask
        active_objects = valid_objects & new_seen
        has_seen_prev_valid = m_st.has_seen & valid_objects
        if getattr(self.obj_ptr, "supports_reid_slots", False):
            reid_z_pix: Optional[torch.Tensor] = self.obj_ptr._encode_reid_pix(f16)
            readout = self.obj_ptr.read_and_negotiate(
                readout=readout,
                f16=f16,
                ptr_state=p_st,
                has_seen_prev=has_seen_prev_valid,
                active_objects=active_objects,
                cur_prompt_centroid=cur_prompt_centroid,
                hp_mask=hp_mask,
                st_dtype=st_dtype,
                z_pix=reid_z_pix,
            )
        else:
            reid_z_pix = None
            readout = self.obj_ptr.read_and_negotiate(
                readout=readout,
                f16=f16,
                ptr_state=p_st,
                has_seen_prev=has_seen_prev_valid,
                active_objects=active_objects,
                cur_prompt_centroid=cur_prompt_centroid,
                hp_mask=hp_mask,
                st_dtype=st_dtype,
            )

        # 4. O(HW) s16 -> s8 Flow-Warped Prior + Wave-20 `LocalCorrS8` + `PS4x-GN` Mask Decode
        h8, w8 = p8.shape[-2], p8.shape[-1]
        coarse_obj_4: Optional[torch.Tensor] = None
        reentry_logits_16: Optional[torch.Tensor] = None
        if getattr(mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = _warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8,
                corr_2d=corr_2d,
                has_prev=c_st.has_prev,
                h8=h8,
                w8=w8,
            )
            want_reentry_aux = False
            if getattr(mask_decoder, "supports_comp_ic2", False):
                want_reentry_aux = bool(
                    self.training
                    and return_quality
                    and getattr(mask_decoder, "supports_reentry_wakeup", False)
                    and getattr(mask_decoder, "use_reentry_wakeup", False)
                )
                _comp_extra_kw = (
                    {
                        "extra_2d": extra_2d,
                        "prev_vis_age": c_st.prev_vis_age,
                        "return_reentry_aux": want_reentry_aux,
                    }
                    if getattr(mask_decoder, "supports_reentry_wakeup", False)
                    else {}
                )
                dec_out = mask_decoder(
                    readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                    return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=return_coarse, local_corr_s8=local_corr_s8,
                    corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=p_st.prompt_ptr,
                    has_seen_prev=has_seen_prev_valid & (~hp_mask),
                    **_comp_extra_kw,
                )
            elif getattr(mask_decoder, "supports_s8_corr", False):
                dec_out = mask_decoder(
                    readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                    return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=return_coarse, local_corr_s8=local_corr_s8,
                )
            else:
                dec_out = mask_decoder(
                    readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw,
                    return_aux=return_aux, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=return_coarse,
                )
            if want_reentry_aux:
                if return_coarse:
                    obj_logits, aux_obj_8, coarse_obj_4, reentry_logits_16 = dec_out
                else:
                    obj_logits, aux_obj_8, reentry_logits_16 = dec_out
            elif return_coarse:
                obj_logits, aux_obj_8, coarse_obj_4 = dec_out
            else:
                obj_logits, aux_obj_8 = dec_out
        else:
            obj_logits, aux_obj_8 = mask_decoder(
                readout=readout, f16=f16, p8=p8, p4=p4, out_hw=out_hw, return_aux=return_aux,
            )
        logits = soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)
        aux_logits_8 = (
            soft_aggregate_logits(aux_obj_8, valid_objects=valid_objects, seen_objects=new_seen)
            if aux_obj_8 is not None
            else None
        )
        coarse_logits_4 = (
            soft_aggregate_logits(coarse_obj_4, valid_objects=valid_objects, seen_objects=new_seen)
            if coarse_obj_4 is not None
            else None
        )

        # 5. Wave-19 Non-Negative `MemQualityHeadV2` (`pred_iou`, `pred_occ`, `gate_pos >= 0`)
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = (
            _dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        )
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)

        max_p = pred_dual[..., 1].float().amax(dim=-1)
        # 128M-P1-05: native stride-16 visibility area (unaffected by max_corr_tokens cap at high res)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))
        pred_iou, pred_occ = self.mem_quality(
            readout=readout,
            probs_s16=pred_mask_s16,
            max_p_s16=max_p,
            area_s16=area_s16,
            corr_2d=corr_2d,
            disc_2d=disc_2d,
            prompt_ptr=p_st.prompt_ptr,
            has_seen_prev=has_seen_prev_valid,
            active_objects=active_objects,
            st_dtype=st_dtype,
        )
        is_conf_vis_base = (
            new_seen
            & (~hp_mask)
            & (max_p >= self.prev_vis_conf_thresh)
            & (area_s16 >= self.prev_vis_min_area)
        )
        write_scale, is_conf_vis, qual_ok, q_score, gate_pos = self.mem_quality.compute_write_modulation_v2(
            pred_iou=pred_iou,
            pred_occ=pred_occ,
            is_conf_vis_base=is_conf_vis_base,
        )
        if torch.is_grad_enabled():
            qual_zero_anchor = 0.0 * (
                pred_iou.float().sum()
                + pred_occ.float().sum()
                + self.mem_quality.mem_qual_gate.float()
                + phi_cur_s8.float().sum()
                + self.local_corr_s8.log_temp.float()
                + self.local_corr_s8.dustbin_logit.float()
            )
            logits = logits + qual_zero_anchor.to(dtype=logits.dtype)

        # 6. Update Permanent Anchor, `QualityRankedFIFO` (with `CompMemEnc`), `t_prev_vis`, s8 prev_prob/phi, DiscMF & ObjPtrBank
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, self.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_mask[:, :, None, None]
            next_prompt_k = torch.where(hp_tok, k_bk, prompt_k)
            next_prompt_v = torch.where(hp_tok, v_prompt_tok, prompt_v)
            next_anchor_phi = torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi.to(dtype=st_dtype))
            next_anchor_mask = torch.where(hp_tok, prompt_dual, c_st.anchor_mask.to(dtype=st_dtype))
        else:
            next_prompt_k = prompt_k
            next_prompt_v = prompt_v
            next_anchor_phi = c_st.anchor_phi.to(dtype=st_dtype)
            next_anchor_mask = c_st.anchor_mask.to(dtype=st_dtype)

        cur_dual = (
            torch.where(hp_mask[:, :, None, None], prompt_dual, pred_dual)
            if prompt_dual is not None
            else pred_dual
        )
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask.to(dtype=st_dtype))

        h8_st, w8_st = c_st.prev_prob_s8.shape[-2], c_st.prev_prob_s8.shape[-1]
        cur_full_mask = (
            torch.where(hp_mask[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if (prompt_mask is not None and has_any_prompt)
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]),
            size=(h8_st, w8_st),
            mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8.to(dtype=st_dtype))

        do_vis_upd = hp_mask | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi.to(dtype=st_dtype))
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask.to(dtype=st_dtype))
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        do_fifo_write = (mem_update_stride <= 1) or (m_st.step_idx % mem_update_stride == 0)
        non_prompt_seen = new_seen & (~hp_mask)
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            has_non_prompt = True
        elif has_any_non_prompt_seen_hint is not None:
            has_non_prompt = has_any_non_prompt_seen_hint
        else:
            has_non_prompt = bool(non_prompt_seen.any().item())

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = self.corr16.update_fast_weights(
            z_cur=z_cur,
            cur_dual=cur_dual,
            p_disc_prev=p_disc_prev,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            new_seen=new_seen,
            hc=hc,
            wc=wc,
            state=c_st,
            st_dtype=st_dtype,
            run_imprint=(prompt_mask is not None and has_any_prompt),
            run_online=has_non_prompt,
        )

        fifo_qual_cur = state.fifo_qual.to(dtype=st_dtype)
        v_pred_gated: Optional[torch.Tensor] = None
        if do_fifo_write and has_non_prompt:
            pred_other = compute_other_masks(probs, valid_objects)
            f16_bk = (
                f16
                if getattr(mask_encoder, "supports_kshared_f16", False)
                else f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            if getattr(mask_encoder, "supports_comp_mem", False):
                pred_comp_fg = compute_competitor_max_masks(probs, valid_objects=valid_objects, seen_objects=new_seen)
                v_pred = mask_encoder(
                    f16_bk,
                    probs_bk,
                    pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                    comp_fg_mask=pred_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            else:
                v_pred = mask_encoder(
                    f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            v_pred_gated = (v_pred * write_scale.to(dtype=st_dtype)[:, :, None, None, None]).to(dtype=st_dtype)
            v_pred_tok = v_pred_gated.reshape(b, k, d, n).transpose(-2, -1)

            if self.max_recent_frames > 1:
                m_rec = self.max_recent_frames
                recency = (
                    torch.arange(m_rec, device=f16.device, dtype=torch.float32) * (1e-3 / float(m_rec))
                ).view(1, 1, m_rec)
                valid_score = gate_pos.detach() * fifo_qual_cur.float().clamp(0.0, 1.0) + recency
                slot_scores = torch.where(m_st.fifo_valid, valid_score, -2.0 + recency)
                evict_idx = slot_scores.argmin(dim=2)
                r_grid = torch.arange(m_rec - 1, device=f16.device, dtype=torch.long).view(1, 1, m_rec - 1)
                keep_idx = r_grid + (r_grid >= evict_idx.unsqueeze(-1)).to(dtype=torch.long)
                kept_k = torch.gather(fifo_k, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_v = torch.gather(fifo_v, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_valid = torch.gather(m_st.fifo_valid, 2, keep_idx)
                kept_qual = torch.gather(fifo_qual_cur, 2, keep_idx)
                pushed_k = torch.cat([kept_k, k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([kept_v, v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat(
                    [kept_valid, torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2
                )
                pushed_qual = torch.cat([kept_qual, q_score.detach().to(dtype=st_dtype).unsqueeze(2)], dim=2)
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
                pushed_qual = q_score.detach().to(dtype=st_dtype).unsqueeze(2)

            fifo_write_mask = non_prompt_seen & qual_ok
            upd_tok = fifo_write_mask[:, :, None, None, None]
            upd_v = fifo_write_mask[:, :, None]
            next_fifo_k = torch.where(upd_tok, pushed_k, fifo_k)
            next_fifo_v = torch.where(upd_tok, pushed_v, fifo_v)
            next_fifo_valid = torch.where(upd_v, pushed_valid, m_st.fifo_valid)
            next_fifo_qual = torch.where(upd_v, pushed_qual, fifo_qual_cur)
        else:
            next_fifo_k = fifo_k
            next_fifo_v = fifo_v
            next_fifo_valid = m_st.fifo_valid
            next_fifo_qual = fifo_qual_cur

        if getattr(self.obj_ptr, "supports_reid_slots", False):
            next_ptr_state = self.obj_ptr.update_ptr_state(
                ptr_state=p_st,
                feat_2d_prompt=v_prompt,
                prompt_mask_s16=prompt_mask_s16,
                feat_2d_pred=v_pred_gated if v_pred_gated is not None else readout,
                pred_mask_s16=pred_mask_s16,
                hp_mask=hp_mask,
                is_conf_vis=is_conf_vis,
                st_dtype=st_dtype,
                run_online=has_non_prompt,
                f16=f16,
                new_seen=active_objects,
                q_score=q_score,
                z_pix=reid_z_pix,
            )
        else:
            next_ptr_state = self.obj_ptr.update_ptr_state(
                ptr_state=p_st,
                feat_2d_prompt=v_prompt,
                prompt_mask_s16=prompt_mask_s16,
                feat_2d_pred=v_pred_gated if v_pred_gated is not None else readout,
                pred_mask_s16=pred_mask_s16,
                hp_mask=hp_mask,
                is_conf_vis=is_conf_vis,
                st_dtype=st_dtype,
                run_online=has_non_prompt,
            )

        next_sensory = torch.where(new_seen[:, :, None, None, None], sensory_after_prompt, sensory_cur)
        next_s8_state = self.local_corr_s8.pack_next_state(phi_cur_s8=phi_cur_s8, state=s8_st, st_dtype=st_dtype)

        next_state = S8CorrQualityMemAttnState(
            mem_state=MemAttnState(
                prompt_k=next_prompt_k.to(dtype=st_dtype),
                prompt_v=next_prompt_v.to(dtype=st_dtype),
                fifo_k=next_fifo_k.to(dtype=st_dtype),
                fifo_v=next_fifo_v.to(dtype=st_dtype),
                fifo_valid=next_fifo_valid,
                has_seen=new_seen,
                sensory=next_sensory.to(dtype=st_dtype),
                step_idx=m_st.step_idx + 1,
            ),
            corr_state=DiscMFBankCorr16State(
                anchor_phi=next_anchor_phi.to(dtype=st_dtype),
                anchor_mask=next_anchor_mask.to(dtype=st_dtype),
                prev_phi=phi_cur.to(dtype=st_dtype),
                prev_mask=next_prev_mask.to(dtype=st_dtype),
                has_prev=new_seen,
                prev_vis_phi=next_prev_vis_phi.to(dtype=st_dtype),
                prev_vis_mask=next_prev_vis_mask.to(dtype=st_dtype),
                has_prev_vis=next_has_prev_vis,
                prev_vis_age=next_prev_vis_age,
                disc_w=next_disc_w,
                disc_b=next_disc_b,
                disc_w0=next_disc_w0,
                disc_b0=next_disc_b0,
                disc_cov_diag=next_disc_cov,
                prev_prob_s8=next_prev_prob_s8,
            ),
            ptr_state=next_ptr_state,
            fifo_qual=next_fifo_qual.to(dtype=st_dtype),
            s8_state=next_s8_state,
        )
        if self._active_mem_policy()[0] != "fifo":
            next_state = self._maybe_apply_eval_mem_policy(
                state,
                next_state,
                hp_mask,
                (non_prompt_seen & qual_ok) if (do_fifo_write and has_non_prompt) else None,
                probs,
                q_score,
            )
        if return_quality:
            qual_pack = (
                (pred_iou, pred_occ, disc_s16_map, reentry_logits_16)
                if reentry_logits_16 is not None
                else (pred_iou, pred_occ, disc_s16_map)
            )
            if return_readout and return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4, qual_pack
            if return_readout:
                return logits, obj_logits, aux_logits_8, next_state, readout, qual_pack
            if return_coarse:
                return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4, qual_pack
            return logits, obj_logits, aux_logits_8, next_state, qual_pack
        if return_readout and return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, readout, coarse_logits_4
        if return_readout:
            return logits, obj_logits, aux_logits_8, next_state, readout
        if return_coarse:
            return logits, obj_logits, aux_logits_8, next_state, coarse_logits_4
        return logits, obj_logits, aux_logits_8, next_state



# ---------------------------------------------------------------------------
# Wave-21 Multi-Scale Stride-8 4D Correspondence (`d=1 ±16px` + `d=2 ±32px`)
# ---------------------------------------------------------------------------


class MultiScaleLocalCorrS8(LocalCorrS8):
    """Wave-21 Multi-Scale `O(HW x 25)` Stride-8 Local 4D Correspondence (`d=1 ±16px` + `d=2 ±32px`).

    Subclasses `LocalCorrS8` directly (`+2` scalar params: `d2_log_temp`, `d2_dustbin_logit`; **`0B` extra state**,
    `0` Python loops, `0` `bmm`, `0` graph breaks). Channels `0:4` are **bit-for-bit identical** to Wave-20
    `LocalCorrS8` (`d=1`), while channels `4:8` add a dilated `d=2` `5x5` (`±32px`) scale capturing fast MOSE/YTVOS
    motion and `--temporal-stride-mix` frame skips!
    """

    OUT_CHANNELS: int = 8  # [w_d1, o_d1, m_d1, c_d1, w_d2, o_d2, m_d2, c_d2]

    def __init__(
        self,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        radius: int = 2,
        dilation2: int = 2,
    ) -> None:
        super().__init__(p8_dim=p8_dim, corr_s8_dim=corr_s8_dim, radius=radius)
        self.dilation2 = int(dilation2)
        self.d2_log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.d2_log_temp._no_weight_decay = True  # type: ignore[attr-defined]
        self.d2_log_temp._no_muon = True  # type: ignore[attr-defined]
        self.d2_dustbin_logit = nn.Parameter(torch.tensor(1.0))
        self.d2_dustbin_logit._no_weight_decay = True  # type: ignore[attr-defined]
        self.d2_dustbin_logit._no_muon = True  # type: ignore[attr-defined]

    def compute_local_maps(
        self,
        phi_cur_s8: torch.Tensor,      # [B, C_s8, H8, W8] FP32
        prev_prob_s8: torch.Tensor,    # [B, K, H8_st, W8_st]
        has_prev: torch.Tensor,        # [B, K] bool
        valid_objects: torch.Tensor,   # [B, K] bool
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `[B*K, 8, H8, W8]` in `st_dtype`: `cat([d1_maps (4ch), d2_maps (4ch)], dim=1)`."""
        phi_cur_st, phi_prev_st, mo_cat, hp_f = self._prepare_s8_inputs(
            phi_cur_s8, prev_prob_s8, has_prev, valid_objects, s8_state, st_dtype
        )
        out_d1 = self._compute_scale_maps(
            phi_cur_st=phi_cur_st,
            phi_prev_st=phi_prev_st,
            mo_cat=mo_cat,
            hp_f=hp_f,
            dilation=1,
            log_temp=self.log_temp,
            dustbin_logit=self.dustbin_logit,
            st_dtype=st_dtype,
        )
        out_d2 = self._compute_scale_maps(
            phi_cur_st=phi_cur_st,
            phi_prev_st=phi_prev_st,
            mo_cat=mo_cat,
            hp_f=hp_f,
            dilation=self.dilation2,
            log_temp=self.d2_log_temp,
            dustbin_logit=self.d2_dustbin_logit,
            st_dtype=st_dtype,
        )
        return torch.cat([out_d1, out_d2], dim=1).contiguous()


class MemoryBankAttentionPropagatorMS8Corr(MemoryBankAttentionPropagatorS8Corr):
    """Wave-21 Multi-Scale `s8` Correspondence Propagator (`MultiScaleLocalCorrS8` + `CompMemEnc` + `MemQualityV2`).

    Subclasses `MemoryBankAttentionPropagatorS8Corr` directly with ZERO duplicated `step_from_features` logic,
    `+2` propagator params over Wave-20, `0B` extra streaming state (`0.23 MB` shared `s8` state, `+0B`/extra obj),
    exact `0.00e+00` Step-0 warm-start from Wave-15/16/17/19/20 checkpoints, and `0` graph breaks!
    """

    supports_ms8_corr: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        corr_s8_radius: int = 2,
        corr_s8_dilation2: int = 2,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
            p8_dim=p8_dim,
            corr_s8_dim=corr_s8_dim,
            corr_s8_radius=corr_s8_radius,
        )
        self.local_corr_s8 = MultiScaleLocalCorrS8(
            p8_dim=p8_dim,
            corr_s8_dim=corr_s8_dim,
            radius=corr_s8_radius,
            dilation2=corr_s8_dilation2,
        )



# ---------------------------------------------------------------------------
# Wave-22 Multi-Frame Stride-8 Key->Value Memory Readout (`MemS8`)
# ---------------------------------------------------------------------------


@dataclass
class MemS8BankState(LocalCorrS8State):
    """Wave-22 shared `s8` state + `(M - 1)`-slot older-frame ring bank (fixed shapes -> exact `0B` drift).

    Slot `i` of the bank holds frame `t - (M - i)` (index `0` = oldest), while frame `t - 1` keeps living in the
    inherited `prev_phi_s8` (and the propagator's `corr_state.prev_prob_s8`) so NOTHING is stored twice.
    """

    phi_bank: torch.Tensor        # [B, M-1, C_s8, H8_st, W8_st] unit-L2 s8 descriptors (shared across objects)
    slot_valid: torch.Tensor      # [B, M-1] bool
    prob_bank: torch.Tensor       # [B, K, M-1, H8p, W8p] per-object s8 mask probabilities
    obj_valid_bank: torch.Tensor  # [B, K, M-1] bool (object had a mask by that frame)
    qual_bank: torch.Tensor       # [B, K, M-1] detached per-object frame quality in [0, 1]
    prev_qual: torch.Tensor       # [B, K] detached quality of the `t - 1` frame held in `prev_*`


class MultiFrameLocalCorrS8(LocalCorrS8):
    """Wave-22 Multi-Frame `s8` Key->Value Memory Readout (STM / SAM-2-style, local age-dilated windows).

    Subclasses `LocalCorrS8` directly (shared `phi_proj` keys -> `0` new conv params, `+2*M + 2` scalars).
    Channels `0:4` are produced by the inherited Wave-20 code path (**bit-for-bit identical** to `LocalCorrS8`),
    while channels `4:8` add a joint readout over the last `M` frames:
      - frame `t - a` is matched with a `5x5` window at dilation `a` (`±16a px` at stride 8 -> fast motion),
      - ONE joint softmax over all `M x 25` candidates + dustbin (per-age temperature & bias), so when `t - 1`
        is occluded / wrong the attention mass moves to `t - 2` / `t - 3` automatically,
      - per-object slot validity & quality weights `w_{k,a} = valid * q^gamma` applied by exact per-object
        renormalisation (`sum_a w_{k,a} * A_a + D`), mathematically identical to a per-object masked softmax
        while the attention itself is computed ONCE and shared across all `K` objects.
    """

    OUT_CHANNELS: int = 8  # [w_d1, o_d1, m_d1, c_d1, mf_warp, mf_other, mf_margin, mf_conf]
    MF_CHANNELS: int = 4

    def __init__(
        self,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        radius: int = 2,
        num_mem_frames: int = 3,
    ) -> None:
        super().__init__(p8_dim=p8_dim, corr_s8_dim=corr_s8_dim, radius=radius)
        self.num_mem_frames = max(int(num_mem_frames), 1)
        m = self.num_mem_frames
        self.mf_log_temp = nn.Parameter(torch.full((m,), math.log(1.0 / 0.07)))
        self.mf_age_bias = nn.Parameter(-0.5 * torch.arange(m, dtype=torch.float32))
        self.mf_dustbin_logit = nn.Parameter(torch.tensor(1.0))
        self.mf_qual_gamma = nn.Parameter(torch.tensor(0.5))
        for p in (self.mf_log_temp, self.mf_age_bias, self.mf_dustbin_logit, self.mf_qual_gamma):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    # ----------------------------------------------------------------- state
    def init_bank_state(
        self,
        base_state: LocalCorrS8State,
        prev_prob_template: torch.Tensor,  # [B, K, H8p, W8p] (propagator `corr_state.prev_prob_s8`)
        dtype: torch.dtype,
    ) -> MemS8BankState:
        b, c, h8s, w8s = base_state.prev_phi_s8.shape
        k, h8p, w8p = prev_prob_template.shape[1], prev_prob_template.shape[-2], prev_prob_template.shape[-1]
        nb = self.num_mem_frames - 1
        dev = base_state.prev_phi_s8.device
        return MemS8BankState(
            prev_phi_s8=base_state.prev_phi_s8,
            has_prev_s8=base_state.has_prev_s8,
            phi_bank=torch.zeros((b, nb, c, h8s, w8s), device=dev, dtype=dtype),
            slot_valid=torch.zeros((b, nb), device=dev, dtype=torch.bool),
            prob_bank=torch.zeros((b, k, nb, h8p, w8p), device=dev, dtype=dtype),
            obj_valid_bank=torch.zeros((b, k, nb), device=dev, dtype=torch.bool),
            qual_bank=torch.zeros((b, k, nb), device=dev, dtype=dtype),
            prev_qual=torch.zeros((b, k), device=dev, dtype=dtype),
        )

    def push_bank(
        self,
        old_state: MemS8BankState,
        next_base: LocalCorrS8State,
        old_prev_prob_s8: torch.Tensor,  # [B, K, H8p, W8p] masks of frame `t - 1` (state at step-t start)
        old_has_prev: torch.Tensor,      # [B, K] bool
        q_cur: torch.Tensor,             # [B, K] detached quality of frame `t`
        st_dtype: torch.dtype,
    ) -> MemS8BankState:
        """Shift frame `t - 1` (old `prev_*`) into the ring; frame `t` becomes the new `prev_*` (fixed shapes)."""
        new_phi = old_state.prev_phi_s8.to(dtype=st_dtype).unsqueeze(1)
        new_slot_valid = old_state.has_prev_s8.unsqueeze(1)
        new_prob = old_prev_prob_s8.to(dtype=st_dtype).unsqueeze(2)
        new_obj_valid = (old_has_prev.to(dtype=torch.bool) & old_state.has_prev_s8.unsqueeze(1)).unsqueeze(2)
        new_q = old_state.prev_qual.to(dtype=st_dtype).unsqueeze(2)
        if self.num_mem_frames > 1:
            phi_bank = torch.cat([old_state.phi_bank[:, 1:].to(dtype=st_dtype), new_phi], dim=1)
            slot_valid = torch.cat([old_state.slot_valid[:, 1:], new_slot_valid], dim=1)
            prob_bank = torch.cat([old_state.prob_bank[:, :, 1:].to(dtype=st_dtype), new_prob], dim=2)
            obj_valid_bank = torch.cat([old_state.obj_valid_bank[:, :, 1:], new_obj_valid], dim=2)
            qual_bank = torch.cat([old_state.qual_bank[:, :, 1:].to(dtype=st_dtype), new_q], dim=2)
        else:
            phi_bank = old_state.phi_bank
            slot_valid = old_state.slot_valid
            prob_bank = old_state.prob_bank
            obj_valid_bank = old_state.obj_valid_bank
            qual_bank = old_state.qual_bank
        return MemS8BankState(
            prev_phi_s8=next_base.prev_phi_s8,
            has_prev_s8=next_base.has_prev_s8,
            phi_bank=phi_bank.contiguous(),
            slot_valid=slot_valid,
            prob_bank=prob_bank.contiguous(),
            obj_valid_bank=obj_valid_bank,
            qual_bank=qual_bank.contiguous(),
            prev_qual=q_cur.to(dtype=st_dtype),
        )

    # --------------------------------------------------------------- readout
    def _mf_slot_sim(
        self,
        phi_cur_st: torch.Tensor,  # [B, C, H8, W8]
        phi_mem_st: torch.Tensor,  # [B, C, H8, W8]
        dilation: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c_s8, h8, w8 = phi_cur_st.shape
        ws = self.win_size
        dil = int(dilation)
        pad = self.radius * dil
        p25 = ws * ws
        hw = h8 * w8
        cols = F.unfold(phi_mem_st, kernel_size=ws, dilation=dil, padding=pad).reshape(b, c_s8, p25, hw)
        sim = (
            (phi_cur_st.reshape(b, c_s8, 1, hw) * cols)
            .sum(dim=1, dtype=torch.float32)
            .reshape(b, p25, h8, w8)
            .clamp(-1.5, 1.5)
        )
        in_bounds = (
            F.unfold(
                torch.ones((1, 1, h8, w8), device=phi_cur_st.device, dtype=torch.float32),
                kernel_size=ws,
                dilation=dil,
                padding=pad,
            ).reshape(1, p25, h8, w8)
            > 0.5
        )
        return sim, in_bounds

    def _slot_weight(self, hp_f: torch.Tensor, q: Optional[torch.Tensor]) -> torch.Tensor:
        """`w_{k,a} = valid * q^gamma` as `[B, K, 1, 1]` FP32 (exact `0.0` for invalid / padded objects)."""
        b, k = hp_f.shape[0], hp_f.shape[1]
        valid = hp_f.reshape(b, k) > 0.5
        if q is None:
            qw = torch.ones((b, k), device=hp_f.device, dtype=torch.float32)
        else:
            gamma = self.mf_qual_gamma.float().clamp(0.0, 4.0)
            qw = torch.exp(gamma * torch.log(q.float().clamp(1e-3, 1.0)))
        return torch.where(valid, qw, torch.zeros_like(qw)).view(b, k, 1, 1)

    def _mask_win(self, mo_cat: torch.Tensor, dilation: int) -> torch.Tensor:
        """Unfold `[B, 2K, H8, W8]` masks into `[B, 2K, 25, H8, W8]` windows at the given dilation."""
        b, k2, h8, w8 = mo_cat.shape
        dil = int(dilation)
        return F.unfold(mo_cat, kernel_size=self.win_size, dilation=dil, padding=self.radius * dil).reshape(
            b, k2, self.win_size * self.win_size, h8, w8
        )

    def _d1_maps_from_shared(
        self,
        sim_25: torch.Tensor,     # [B, 25, H8, W8] FP32 (t-1, dilation 1)
        in_bounds: torch.Tensor,  # [1, 25, H8, W8] bool
        mo_win: torch.Tensor,     # [B, 2K, 25, H8, W8] FP32
        hp_f: torch.Tensor,       # [B, K, 1, 1] FP32
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact tail of Wave-20 `LocalCorrS8._compute_scale_maps(dilation=1)` on SHARED `t-1` sim / mask windows.

        Bit-for-bit identical to the Wave-20 channels (verified by test) while letting the multi-frame readout
        reuse the `t-1` descriptor unfold, cosine cost volume and mask unfold instead of recomputing them.
        """
        b, p25, h8, w8 = sim_25.shape
        k = hp_f.shape[1]
        inv_temp = self.log_temp.float().clamp(-2.0, 4.0).exp()
        logits_25 = torch.where(in_bounds, sim_25 * inv_temp, torch.full_like(sim_25, -1e4))
        dust = self.dustbin_logit.float().clamp(-6.0, 6.0).view(1, 1, 1, 1).expand(b, 1, h8, w8)
        attn_26 = torch.softmax(torch.cat([logits_25, dust], dim=1), dim=1)  # [B, 26, H8, W8]
        attn_25 = attn_26[:, :p25]                                           # [B, 25, H8, W8]
        local_conf = (1.0 - attn_26[:, p25 : p25 + 1]).clamp(0.0, 1.0)       # [B, 1, H8, W8]

        m_win = mo_win[:, :k]
        o_win = mo_win[:, k:]
        attn_sim = attn_25 * sim_25                                        # [B, 25, H8, W8]
        tot_sim_num = attn_sim.sum(dim=1, keepdim=True)                    # [B, 1, H8, W8] shared across K!
        a_e = attn_25.unsqueeze(1)                                         # [B, 1, 25, H8, W8]
        warped_local = (a_e * m_win).sum(dim=2)                            # [B, K, H8, W8]
        warped_other = (a_e * o_win).sum(dim=2)                            # [B, K, H8, W8]
        fg_sim_num = (attn_sim.unsqueeze(1) * m_win).sum(dim=2)            # [B, K, H8, W8]
        bg_sim_num = tot_sim_num - fg_sim_num                              # exact sum(a * s * (1 - m))!

        sum_fg = warped_local.clamp(0.0, 1.0)
        sum_bg = (local_conf - sum_fg).clamp_min(0.0)
        sim_fg = torch.where(sum_fg > 1e-3, fg_sim_num / sum_fg.clamp_min(1e-3), torch.zeros_like(sum_fg))
        sim_bg = torch.where(sum_bg > 1e-3, bg_sim_num / sum_bg.clamp_min(1e-3), torch.zeros_like(sum_bg))
        local_margin = (sim_fg - sim_bg).clamp(-2.0, 2.0)

        out_bk4 = torch.stack(
            [
                sum_fg * hp_f,
                warped_other.clamp(0.0, 1.0) * hp_f,
                local_margin * hp_f,
                local_conf.expand(b, k, h8, w8) * hp_f,
            ],
            dim=2,
        ).reshape(b * k, 4, h8, w8)
        return out_bk4.to(dtype=st_dtype).contiguous()

    def _multiframe_maps(
        self,
        phi_cur_s8: torch.Tensor,   # [B, C_s8, H8, W8] FP32
        phi_cur_st: torch.Tensor,   # [B, C_s8, H8, W8] st_dtype
        sim_t1: torch.Tensor,       # [B, 25, H8, W8] FP32 shared t-1 cost volume
        inb_t1: torch.Tensor,       # [1, 25, H8, W8] bool
        mo_win_t1: torch.Tensor,    # [B, 2K, 25, H8, W8] FP32 shared t-1 mask windows
        hp_t1: torch.Tensor,        # [B, K, 1, 1] FP32
        valid_objects: torch.Tensor,
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Joint multi-frame readout -> `[B*K, 4, H8, W8]`: `[mf_warp, mf_other, mf_margin, mf_conf]`."""
        b, _, h8, w8 = phi_cur_s8.shape
        k = hp_t1.shape[1]

        # Slots: (age, sim, in_bounds, mask windows, weight, validity). `t-1` reuses the SHARED W20 tensors.
        slots: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [
            (1, sim_t1, inb_t1, mo_win_t1, self._slot_weight(hp_t1, getattr(s8_state, "prev_qual", None)), hp_t1)
        ]
        if isinstance(s8_state, MemS8BankState):
            n_bank = s8_state.phi_bank.shape[1]
            for i in range(n_bank):
                age = n_bank + 1 - i
                tmp_state = LocalCorrS8State(prev_phi_s8=s8_state.phi_bank[:, i], has_prev_s8=s8_state.slot_valid[:, i])
                _, phi_mem_st, mo_i, hp_i = self._prepare_s8_inputs(
                    phi_cur_s8,
                    s8_state.prob_bank[:, :, i],
                    s8_state.obj_valid_bank[:, :, i],
                    valid_objects,
                    tmp_state,
                    st_dtype,
                )
                sim_i, inb_i = self._mf_slot_sim(phi_cur_st, phi_mem_st, age)
                slots.append(
                    (age, sim_i, inb_i, self._mask_win(mo_i, age), self._slot_weight(hp_i, s8_state.qual_bank[:, :, i]), hp_i)
                )

        # Fix W22-ARCH-1 / CARBON-3: O(1)-in-K per-slot softmax + logsumexp -> exact per-object log-space (S+1)-way
        # softmax with dustbin. Algebraically identical to a per-object masked (S*25+1)-way softmax with zero
        # underflow at any inv_temp (up to exp(4.0)=54.6+) and zero extra unfold/similarity cost!
        slot_logits_bk: List[torch.Tensor] = []
        r_list: List[torch.Tensor] = []
        o_list: List[torch.Tensor] = []
        fs_list: List[torch.Tensor] = []
        tot_sim_list: List[torch.Tensor] = []
        any_valid = torch.zeros((b, k, 1, 1), device=phi_cur_s8.device, dtype=torch.float32)

        for age, sim_s, inb_s, mo_win, w_s, hp_s in slots:
            a_idx = min(age, self.num_mem_frames) - 1
            inv_temp = self.mf_log_temp[a_idx].float().clamp(-2.0, 4.0).exp()
            logits_s = torch.where(
                inb_s, sim_s * inv_temp + self.mf_age_bias[a_idx].float(), torch.full_like(sim_s, -1e9)
            )
            p_s = torch.softmax(logits_s, dim=1)                                # [B, 25, H8, W8] FP32
            lse_s = torch.logsumexp(logits_s, dim=1, keepdim=True)              # [B, 1, H8, W8] FP32
            p_sim_s = p_s * sim_s                                               # [B, 25, H8, W8] FP32
            tot_sim_list.append(p_sim_s.sum(dim=1, keepdim=True))               # [B, 1, H8, W8]
            ro_s = (p_s.unsqueeze(1) * mo_win).sum(dim=2)                       # [B, 2K, H8, W8] self | competitor
            r_list.append(ro_s[:, :k])
            o_list.append(ro_s[:, k:])
            fs_list.append((p_sim_s.unsqueeze(1) * mo_win[:, :k]).sum(dim=2))   # [B, K, H8, W8]
            slot_lse = lse_s + torch.log(w_s.clamp_min(1e-20))                  # [B, K, H8, W8]
            slot_logits_bk.append(torch.where(w_s > 0.0, slot_lse, torch.full_like(slot_lse, -1e9)))
            any_valid = torch.maximum(any_valid, hp_s.float())

        dust_bk = self.mf_dustbin_logit.float().clamp(-6.0, 6.0).view(1, 1, 1, 1).expand(b, k, h8, w8)
        alpha = torch.softmax(torch.stack(slot_logits_bk + [dust_bk], dim=2), dim=2)  # [B, K, S+1, H8, W8]
        a_slots = alpha[:, :, : len(slots)]                                     # [B, K, S, H8, W8]
        mf_warp = (a_slots * torch.stack(r_list, dim=2)).sum(dim=2).clamp(0.0, 1.0)
        mf_other = (a_slots * torch.stack(o_list, dim=2)).sum(dim=2).clamp(0.0, 1.0)
        mf_conf = a_slots.sum(dim=2).clamp(0.0, 1.0)
        fg_sim_num = (a_slots * torch.stack(fs_list, dim=2)).sum(dim=2)
        tot_sim_num = (a_slots * torch.stack(tot_sim_list, dim=2)).sum(dim=2)   # broadcasts [B, 1, S, H8, W8]
        bg_sim_num = tot_sim_num - fg_sim_num
        sum_fg = mf_warp
        sum_bg = (mf_conf - sum_fg).clamp_min(0.0)
        sim_fg = torch.where(sum_fg > 1e-3, fg_sim_num / sum_fg.clamp_min(1e-3), torch.zeros_like(sum_fg))
        sim_bg = torch.where(sum_bg > 1e-3, bg_sim_num / sum_bg.clamp_min(1e-3), torch.zeros_like(sum_bg))
        mf_margin = (sim_fg - sim_bg).clamp(-2.0, 2.0)

        out_bk4 = torch.stack(
            [mf_warp * any_valid, mf_other * any_valid, mf_margin * any_valid, mf_conf * any_valid],
            dim=2,
        ).reshape(b * k, self.MF_CHANNELS, h8, w8)
        return out_bk4.to(dtype=st_dtype).contiguous()

    def _shared_t1(
        self,
        phi_cur_s8: torch.Tensor,
        prev_prob_s8: torch.Tensor,
        has_prev: torch.Tensor,
        valid_objects: torch.Tensor,
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the `t-1` pieces ONCE: `(phi_cur_st, sim_25, in_bounds, mask windows, hp_f)` (W20 alignment)."""
        phi_cur_st, phi_prev_st, mo_prev, hp_prev = self._prepare_s8_inputs(
            phi_cur_s8, prev_prob_s8, has_prev, valid_objects, s8_state, st_dtype
        )
        sim_t1, inb_t1 = self._mf_slot_sim(phi_cur_st, phi_prev_st, 1)
        return phi_cur_st, sim_t1, inb_t1, self._mask_win(mo_prev, 1), hp_prev

    def compute_multiframe_maps(
        self,
        phi_cur_s8: torch.Tensor,      # [B, C_s8, H8, W8] FP32
        prev_prob_s8: torch.Tensor,    # [B, K, H8p, W8p]
        has_prev: torch.Tensor,        # [B, K] bool
        valid_objects: torch.Tensor,   # [B, K] bool
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `[B*K, 4, H8, W8]`: `[mf_warp, mf_other, mf_margin, mf_conf]` over the last `M` frames."""
        phi_cur_st, sim_t1, inb_t1, mo_win_t1, hp_t1 = self._shared_t1(
            phi_cur_s8, prev_prob_s8, has_prev, valid_objects, s8_state, st_dtype
        )
        return self._multiframe_maps(
            phi_cur_s8, phi_cur_st, sim_t1, inb_t1, mo_win_t1, hp_t1, valid_objects, s8_state, st_dtype
        )

    def compute_local_maps(
        self,
        phi_cur_s8: torch.Tensor,      # [B, C_s8, H8, W8] FP32
        prev_prob_s8: torch.Tensor,    # [B, K, H8_st, W8_st]
        has_prev: torch.Tensor,        # [B, K] bool
        valid_objects: torch.Tensor,   # [B, K] bool
        s8_state: LocalCorrS8State,
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return `[B*K, 8, H8, W8]` in `st_dtype`: `cat([W20 d1 maps (4ch), multi-frame maps (4ch)], dim=1)`.

        The `t-1` descriptor unfold, cosine cost volume and mask unfold are computed ONCE and shared by the
        bit-exact Wave-20 channels `0:4` and the joint multi-frame readout (channels `4:8`).
        """
        phi_cur_st, sim_t1, inb_t1, mo_win_t1, hp_t1 = self._shared_t1(
            phi_cur_s8, prev_prob_s8, has_prev, valid_objects, s8_state, st_dtype
        )
        out_d1 = self._d1_maps_from_shared(sim_t1, inb_t1, mo_win_t1, hp_t1, st_dtype)
        out_mf = self._multiframe_maps(
            phi_cur_s8, phi_cur_st, sim_t1, inb_t1, mo_win_t1, hp_t1, valid_objects, s8_state, st_dtype
        )
        return torch.cat([out_d1, out_mf], dim=1).contiguous()


class MemoryBankAttentionPropagatorMemS8(MemoryBankAttentionPropagatorS8Corr):
    """Wave-22 Propagator: Wave-20 `S8Corr` + Multi-Frame `s8` Key->Value Memory Readout (`MultiFrameLocalCorrS8`).

    Subclasses `MemoryBankAttentionPropagatorS8Corr` directly with ZERO duplicated `step_from_features` logic:
    the Wave-20 step runs unchanged (reading the bank through `MultiFrameLocalCorrS8.compute_local_maps`) and the
    ring bank is shifted afterwards (`+0.47 MiB` shared + `+0.015 MiB/obj` bf16 state @ `384x640`, `0B` drift).
    Exact `0.00e+00` Step-0 warm-start from Wave-15/16/17/19/20 checkpoints (`mems8_gamma == 0.0` in the decoder).
    """

    supports_mems8: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        corr_s8_radius: int = 2,
        num_s8_mem_frames: int = 3,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
            p8_dim=p8_dim,
            corr_s8_dim=corr_s8_dim,
            corr_s8_radius=corr_s8_radius,
        )
        self.local_corr_s8 = MultiFrameLocalCorrS8(
            p8_dim=p8_dim,
            corr_s8_dim=corr_s8_dim,
            radius=corr_s8_radius,
            num_mem_frames=num_s8_mem_frames,
        )

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> S8CorrQualityMemAttnState:
        base = super().init_state(batch_size, num_objects, h16, w16, device, dtype)
        return S8CorrQualityMemAttnState(
            mem_state=base.mem_state,
            corr_state=base.corr_state,
            ptr_state=base.ptr_state,
            fifo_qual=base.fifo_qual,
            s8_state=self.local_corr_s8.init_bank_state(base.s8_state, base.corr_state.prev_prob_s8, dtype),
        )

    def step_from_features(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: Tuple[int, int],
        prompt_mask: Optional[torch.Tensor],
        has_prompt: torch.Tensor,
        valid_objects: Optional[torch.Tensor],
        state: S8CorrQualityMemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
        return_coarse: bool = False,
        return_quality: bool = False,
        max_active_fifo_hint: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        old_s8 = state.s8_state
        assert isinstance(old_s8, MemS8BankState)
        out = super().step_from_features(
            f16=f16,
            p8=p8,
            p4=p4,
            out_hw=out_hw,
            prompt_mask=prompt_mask,
            has_prompt=has_prompt,
            valid_objects=valid_objects,
            state=state,
            mask_encoder=mask_encoder,
            mask_decoder=mask_decoder,
            return_aux=return_aux,
            mem_update_stride=mem_update_stride,
            has_any_prompt_hint=has_any_prompt_hint,
            has_any_non_prompt_seen_hint=has_any_non_prompt_seen_hint,
            return_readout=return_readout,
            return_coarse=return_coarse,
            return_quality=True,
            max_active_fifo_hint=max_active_fifo_hint,
        )
        base_next = out[3]
        pred_iou, pred_occ = out[-1][0], out[-1][1]

        if valid_objects is None:
            valid_b = torch.ones(has_prompt.shape, dtype=torch.bool, device=f16.device)
        else:
            valid_b = valid_objects.to(dtype=torch.bool, device=f16.device)
        hp_mask = has_prompt.to(dtype=torch.bool, device=f16.device) & valid_b
        q_cur = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
        q_cur = torch.where(hp_mask, torch.ones_like(q_cur), q_cur).detach()

        st_dtype = base_next.s8_state.prev_phi_s8.dtype
        new_s8 = self.local_corr_s8.push_bank(
            old_state=old_s8,
            next_base=base_next.s8_state,
            old_prev_prob_s8=state.corr_state.prev_prob_s8,
            old_has_prev=state.corr_state.has_prev,
            q_cur=q_cur,
            st_dtype=st_dtype,
        )
        next_state = S8CorrQualityMemAttnState(
            mem_state=base_next.mem_state,
            corr_state=base_next.corr_state,
            ptr_state=base_next.ptr_state,
            fifo_qual=base_next.fifo_qual,
            s8_state=new_s8,
        )

        logits = out[0]
        if torch.is_grad_enabled():
            lc = self.local_corr_s8
            mf_zero_anchor = 0.0 * (
                lc.mf_log_temp.float().sum()
                + lc.mf_age_bias.float().sum()
                + lc.mf_dustbin_logit.float()
                + lc.mf_qual_gamma.float()
            )
            logits = logits + mf_zero_anchor.to(dtype=logits.dtype)

        res = list(out)
        res[0] = logits
        res[3] = next_state
        if not return_quality:
            res = res[:-1]
        return tuple(res)


# ---------------------------------------------------------------------------
# Wave-24 NoPE / Non-Decaying ReID Pointer Slots + Hard-Distractor Negative Slot Memory
# ---------------------------------------------------------------------------


@dataclass
class ReIDObjPtrBankState(ObjPtrBankState):
    """Wave-24 persistent NoPE positive & hard-distractor negative prototype bank (`+1,032 B/obj` in bf16).

    Subclasses `ObjPtrBankState` directly so `S8CorrQualityMemAttnState` and Wave-23 `ChunkCarryState`
    (`detach_state_tree`, `move_state_tree_device`, `tensor_tree_nbytes`) carry all slots with `0B` drift at `T=500`.
    """

    reid_pos_ptr: torch.Tensor    # [B, K, M_pos, D_reid] unit-L2 in st_dtype (slot 0 permanently pinned prompt)
    reid_pos_valid: torch.Tensor  # [B, K, M_pos] bool
    reid_neg_ptr: torch.Tensor    # [B, K, M_neg, D_reid] unit-L2 in st_dtype (slot 0 permanently pinned prompt distractor)
    reid_neg_valid: torch.Tensor  # [B, K, M_neg] bool


class ReIDObjPtrCrossAttnModule(ObjPtrCrossAttnModule):
    """Wave-24 Extension of `ObjPtrCrossAttnModule`: NoPE / Non-Decaying ReID + Hard-Distractor Prototype Slots.

    Directly targets 100-500 frame long-video reappearance & unannotated lookalike distractor swaps (MOSE / SA-V / LVOS):
      1. **Strictly NoPE / RoPE-free / Centroid-free / Time-PE-free appearance space (`D_reid = 64`)**: zero
         `ptr_time_emb`, zero `ptr_pos_enc(centroid)`, zero temporal phase decay regardless of video length or
         post-occlusion screen teleportation.
      2. **Non-Evicting Positive Prototype Bank (`M_pos = 4`)**: Slot `0` permanently pins the `t=0` prompt prototype
         (never overwritten/decayed); Slots `1..3` use branchless diversity admission (`cos < 0.85` fills empty slots,
         then quality-weighted EMA merges into the closest non-prompt cluster without touching Slot `0`).
      3. **Hard-Distractor Negative Prototype Bank (`M_neg = 4`)**: Mines hard background/lookalike negatives from
         `(1 - m_fg) * (2*other_fg + 0.5*ring_bg + 2*relu(pos_cos - 0.35))` — active on BOTH `K>1` annotated
         competitors AND `K=1` unannotated lookalikes!
      4. **FP32 Cosine Scores (`autocast(enabled=False)`) + Exact `0.00e+00` Step-0 Warm-Start**: Zero-init
         `reid_gamma = 0.0` (`wd=0.0, _no_muon=True`), `7` strictly additive parameter tensors (`+25,026` params),
         exact `0.00e+00` Step-0 parity vs `s8corr`/`ps4_memv3`/`memiou`/`objptr`/`discmf`, `0` graph breaks.
    """

    supports_reid_slots: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_heads: int = 8,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        ptr_bottleneck: int = 128,
        ptr_attn_dim: int = 128,
        cross_mlp_ratio: float = 1.0,
        inst_sim_dim: int = 64,
        reid_dim: int = 64,
        num_reid_pos: int = 4,
        num_reid_neg: int = 4,
        reid_div_thresh: float = 0.85,
        reid_out_hidden: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_heads=num_heads,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            ptr_bottleneck=ptr_bottleneck,
            ptr_attn_dim=ptr_attn_dim,
            cross_mlp_ratio=cross_mlp_ratio,
            inst_sim_dim=inst_sim_dim,
        )
        self.reid_dim = int(reid_dim)
        self.num_reid_pos = max(int(num_reid_pos), 2)
        self.num_reid_neg = max(int(num_reid_neg), 2)
        self.reid_div_thresh = float(reid_div_thresh)

        self.reid_proj = nn.Linear(self.mem_dim, self.reid_dim, bias=False)
        self.reid_out_proj = nn.Sequential(
            nn.Linear(5, int(reid_out_hidden)),
            nn.GELU(),
            nn.Linear(int(reid_out_hidden), self.mem_dim),
        )
        self.reid_out_proj[0].weight._no_muon = True  # type: ignore[attr-defined]

        self.reid_gamma = nn.Parameter(torch.tensor(0.0))
        self.reid_logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        for p in (self.reid_gamma, self.reid_logit_scale):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]

    def init_state(
        self,
        batch_size: int,
        num_objects: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ReIDObjPtrBankState:
        base = super().init_state(batch_size, num_objects, device, dtype)
        return ReIDObjPtrBankState(
            prompt_ptr=base.prompt_ptr,
            hist_ptr=base.hist_ptr,
            prompt_centroid=base.prompt_centroid,
            hist_centroid=base.hist_centroid,
            last_vis_centroid=base.last_vis_centroid,
            hist_valid=base.hist_valid,
            vis_write_count=base.vis_write_count,
            reid_pos_ptr=torch.zeros(
                (batch_size, num_objects, self.num_reid_pos, self.reid_dim), device=device, dtype=dtype
            ),
            reid_pos_valid=torch.zeros((batch_size, num_objects, self.num_reid_pos), device=device, dtype=torch.bool),
            reid_neg_ptr=torch.zeros(
                (batch_size, num_objects, self.num_reid_neg, self.reid_dim), device=device, dtype=dtype
            ),
            reid_neg_valid=torch.zeros((batch_size, num_objects, self.num_reid_neg), device=device, dtype=torch.bool),
        )

    def _encode_reid_pix(self, f16: torch.Tensor) -> torch.Tensor:
        """O(1)-in-K NoPE unit-L2 appearance projection of `f16 [B, D, H16, W16]` -> `[B, N, D_reid]` FP32."""
        b, d, h16, w16 = f16.shape
        n = h16 * w16
        f16_tok = f16.reshape(b, d, n).transpose(1, 2).contiguous()
        return _safe_l2_normalize(
            self.reid_proj(f16_tok.reshape(b * n, d)).reshape(b, n, self.reid_dim).float(), dim=-1
        ).contiguous()

    @staticmethod
    def _extract_masked_proto(z_pix: torch.Tensor, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """FP32 weighted prototype pooling `weights [B, K, N]` x `z_pix [B, N, D_r]` -> `(unit_proto, has_mass)`."""
        w_f = weights.float().clamp_min(0.0)
        mass = w_f.sum(dim=-1, keepdim=True)  # [B, K, 1]
        has_mass = (mass > 1e-4).squeeze(-1)  # [B, K] bool
        w_norm = (w_f / mass.clamp_min(1e-4)).contiguous()
        with torch.amp.autocast(device_type=z_pix.device.type, enabled=False):
            proto_raw = torch.bmm(w_norm, z_pix.float().contiguous())  # [B, K, D_r] FP32
        proto = _safe_l2_normalize(proto_raw, dim=-1) * has_mass.float().unsqueeze(-1)
        return proto, has_mass

    def _update_nope_bank(
        self,
        bank_ptr: torch.Tensor,    # [B, K, M, D_r]
        bank_valid: torch.Tensor,  # [B, K, M] bool
        cur_proto: torch.Tensor,   # [B, K, D_r] FP32 unit-L2
        can_write: torch.Tensor,   # [B, K] bool
        alpha_merge: torch.Tensor, # [B, K] FP32 in (0, 1)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Branchless non-evicting diversity admission + closest-slot EMA merge; Slot 0 is PERMANENTLY PINNED."""
        bank_f = bank_ptr.float()
        m_dyn = bank_f.shape[2] - 1
        sims = (bank_f * cur_proto.unsqueeze(2)).sum(dim=-1)  # [B, K, M] FP32
        sims_valid = sims.masked_fill(~bank_valid, -2.0)
        max_sim = sims_valid.amax(dim=-1)  # [B, K]

        dyn_ptr = bank_f[:, :, 1:]        # [B, K, M-1, D_r]
        dyn_valid = bank_valid[:, :, 1:]  # [B, K, M-1]
        has_empty = (~dyn_valid).any(dim=-1)
        has_any_dyn = dyn_valid.any(dim=-1)
        first_empty = (~dyn_valid).to(torch.int64).argmax(dim=-1)  # [B, K] in [0, M-2]
        # W24-CARBON-2: seed Slot 1 on first confident visible frame (~has_any_dyn) so smooth
        # pre-occlusion drift (cos >= 0.85) is tracked without touching Slot 0; Slots 2..3 remain
        # strictly diversity-gated (max_sim < reid_div_thresh).
        do_fill = can_write & has_empty & ((~has_any_dyn) | (max_sim < self.reid_div_thresh))

        best_dyn = sims_valid[:, :, 1:].argmax(dim=-1)  # [B, K] in [0, M-2]
        do_merge = can_write & (~do_fill) & has_any_dyn

        fill_oh = F.one_hot(first_empty, num_classes=m_dyn).to(dtype=torch.bool) & do_fill.unsqueeze(-1)
        merge_oh = F.one_hot(best_dyn, num_classes=m_dyn).to(dtype=torch.bool) & do_merge.unsqueeze(-1)

        eff_alpha = torch.where(
            max_sim < self.reid_div_thresh, (2.0 * alpha_merge).clamp_max(0.35), alpha_merge
        ).unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]
        cur_exp = cur_proto.unsqueeze(2).expand_as(dyn_ptr)
        merged_dyn = _safe_l2_normalize((1.0 - eff_alpha) * dyn_ptr + eff_alpha * cur_exp, dim=-1)

        next_dyn = torch.where(fill_oh.unsqueeze(-1), cur_exp, dyn_ptr)
        next_dyn = torch.where(merge_oh.unsqueeze(-1), merged_dyn, next_dyn)
        next_dyn_valid = dyn_valid | fill_oh

        next_bank = torch.cat([bank_f[:, :, :1], next_dyn], dim=2)
        next_valid = torch.cat([bank_valid[:, :, :1], next_dyn_valid], dim=2)
        return next_bank, next_valid

    def read_and_negotiate(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        ptr_state: ObjPtrBankState,
        has_seen_prev: torch.Tensor,
        active_objects: torch.Tensor,
        cur_prompt_centroid: torch.Tensor,
        hp_mask: torch.Tensor,
        st_dtype: torch.dtype,
        z_pix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_out = super().read_and_negotiate(
            readout=readout,
            f16=f16,
            ptr_state=ptr_state,
            has_seen_prev=has_seen_prev,
            active_objects=active_objects,
            cur_prompt_centroid=cur_prompt_centroid,
            hp_mask=hp_mask,
            st_dtype=st_dtype,
        )
        assert isinstance(ptr_state, ReIDObjPtrBankState)
        b, k, d, h16, w16 = readout.shape
        bk = b * k
        n = h16 * w16
        m_pos = self.num_reid_pos
        m_neg = self.num_reid_neg
        d_r = self.reid_dim

        z_pix = self._encode_reid_pix(f16) if z_pix is None else z_pix  # [B, N, D_r] FP32
        z_pix_t = z_pix.transpose(1, 2).contiguous()  # [B, D_r, N] FP32
        pn_flat = torch.cat(
            [
                ptr_state.reid_pos_ptr.float().reshape(b, k * m_pos, d_r),
                ptr_state.reid_neg_ptr.float().reshape(b, k * m_neg, d_r),
            ],
            dim=1,
        ).contiguous()

        # Strictly FP32 cosine similarities under bf16 autocast (1 shared bmm reading z_pix_t ONCE!)
        with torch.amp.autocast(device_type=z_pix.device.type, enabled=False):
            pn_cos = torch.bmm(pn_flat, z_pix_t)  # [B, K*(M_pos+M_neg), N] FP32
        pos_cos_raw, neg_cos_raw = pn_cos.split((k * m_pos, k * m_neg), dim=1)
        pos_cos = pos_cos_raw.reshape(b, k, m_pos, n)  # [B, K, M_pos, N] FP32
        neg_cos = neg_cos_raw.reshape(b, k, m_neg, n)  # [B, K, M_neg, N] FP32

        pos_v = ptr_state.reid_pos_valid
        neg_v = ptr_state.reid_neg_valid
        has_pos = pos_v.any(dim=2).unsqueeze(-1)  # [B, K, 1]
        has_neg = neg_v.any(dim=2).unsqueeze(-1)  # [B, K, 1]

        zeros_bkn = torch.zeros((b, k, n), device=readout.device, dtype=torch.float32)
        pos_prompt_sim = torch.where(pos_v[:, :, 0:1], pos_cos[:, :, 0], zeros_bkn)
        pos_bank_max = torch.where(has_pos, pos_cos.masked_fill(~pos_v.unsqueeze(-1), -2.0).amax(dim=2), zeros_bkn)
        neg_bank_max = torch.where(has_neg, neg_cos.masked_fill(~neg_v.unsqueeze(-1), -2.0).amax(dim=2), zeros_bkn)
        reid_margin = pos_bank_max - neg_bank_max

        pos_active = active_objects & has_pos.squeeze(-1)
        other_pos = self._leave_one_out_other_max(pos_bank_max, pos_active)
        has_other = (pos_active.sum(dim=1, keepdim=True) > 1).unsqueeze(-1)
        reid_loo_margin = torch.where(has_other & pos_active.unsqueeze(-1), pos_bank_max - other_pos, zeros_bkn)

        scale = self.reid_logit_scale.float().exp().clamp(1.0, 25.0)
        seen_act = has_seen_prev & active_objects
        seen_f = seen_act.float().unsqueeze(-1)  # [B, K, 1]
        reid_feats = torch.stack(
            [
                torch.tanh(pos_prompt_sim * scale * 0.25),
                torch.tanh(pos_bank_max * scale * 0.25),
                torch.tanh(neg_bank_max * scale * 0.25),
                torch.tanh(reid_margin * scale * 0.25),
                torch.tanh(reid_loo_margin * scale * 0.25),
            ],
            dim=-1,
        ) * seen_f.unsqueeze(-1)  # [B, K, N, 5]

        reid_res = (
            self.reid_out_proj(reid_feats.to(dtype=st_dtype).reshape(bk * n, 5).contiguous())
            .reshape(b, k, n, d)
            .transpose(-2, -1)
            .reshape(b, k, d, h16, w16)
            .to(dtype=st_dtype)
        )
        reid_res = reid_res * seen_act.to(dtype=st_dtype)[:, :, None, None, None]
        out = (base_out + self.reid_gamma.to(dtype=st_dtype) * reid_res).to(dtype=st_dtype)
        if torch.is_grad_enabled():
            reid_zero = (
                z_pix.reshape(-1)[0] * 0.0
                + self.reid_gamma.float() * 0.0
                + self.reid_logit_scale.float() * 0.0
            )
            for p in self.reid_out_proj.parameters():
                if p.requires_grad:
                    reid_zero = reid_zero + p.reshape(-1)[0].float() * 0.0
            out = out + reid_zero.to(dtype=out.dtype)
        return out

    def update_ptr_state(
        self,
        ptr_state: ObjPtrBankState,
        feat_2d_prompt: Optional[torch.Tensor],
        prompt_mask_s16: Optional[torch.Tensor],
        feat_2d_pred: torch.Tensor,
        pred_mask_s16: torch.Tensor,
        hp_mask: torch.Tensor,
        is_conf_vis: torch.Tensor,
        st_dtype: torch.dtype,
        run_online: bool = True,
        f16: Optional[torch.Tensor] = None,
        new_seen: Optional[torch.Tensor] = None,
        q_score: Optional[torch.Tensor] = None,
        z_pix: Optional[torch.Tensor] = None,
    ) -> ReIDObjPtrBankState:
        base_next = super().update_ptr_state(
            ptr_state=ptr_state,
            feat_2d_prompt=feat_2d_prompt,
            prompt_mask_s16=prompt_mask_s16,
            feat_2d_pred=feat_2d_pred,
            pred_mask_s16=pred_mask_s16,
            hp_mask=hp_mask,
            is_conf_vis=is_conf_vis,
            st_dtype=st_dtype,
            run_online=run_online,
        )
        assert isinstance(ptr_state, ReIDObjPtrBankState)
        if f16 is None and z_pix is None:
            return ReIDObjPtrBankState(
                prompt_ptr=base_next.prompt_ptr,
                hist_ptr=base_next.hist_ptr,
                prompt_centroid=base_next.prompt_centroid,
                hist_centroid=base_next.hist_centroid,
                last_vis_centroid=base_next.last_vis_centroid,
                hist_valid=base_next.hist_valid,
                vis_write_count=base_next.vis_write_count,
                reid_pos_ptr=ptr_state.reid_pos_ptr.to(dtype=st_dtype),
                reid_pos_valid=ptr_state.reid_pos_valid,
                reid_neg_ptr=ptr_state.reid_neg_ptr.to(dtype=st_dtype),
                reid_neg_valid=ptr_state.reid_neg_valid,
            )

        b, k = hp_mask.shape
        h16, w16 = pred_mask_s16.shape[-2], pred_mask_s16.shape[-1]
        n = h16 * w16
        m_pos = self.num_reid_pos
        d_r = self.reid_dim
        device = pred_mask_s16.device
        seen_for_other = new_seen if new_seen is not None else (hp_mask | is_conf_vis)

        if z_pix is None:
            assert f16 is not None
            z_pix = self._encode_reid_pix(f16)  # [B, N, D_r] FP32
        z_pix_det_t = z_pix.detach().transpose(1, 2).contiguous()  # [B, D_r, N]

        pos_cur = ptr_state.reid_pos_ptr.float()
        pos_val_cur = ptr_state.reid_pos_valid
        neg_cur = ptr_state.reid_neg_ptr.float()
        neg_val_cur = ptr_state.reid_neg_valid

        # A. Permanently pinned Slot 0 prompt prototype + prompt-frame hard distractor (`hp_mask`)
        cur_fg_2d: Optional[torch.Tensor] = None
        if prompt_mask_s16 is not None:
            m_p_2d = prompt_mask_s16.float().clamp(0.0, 1.0)
            m_p = m_p_2d.reshape(b, k, n)
            p_pos, p_pos_ok = self._extract_masked_proto(z_pix, m_p)
            pin_pos = hp_mask & p_pos_ok
            pos_slot0 = torch.where(pin_pos[:, :, None, None], p_pos.unsqueeze(2), pos_cur[:, :, :1])
            pos_val0 = torch.where(pin_pos.unsqueeze(-1), torch.ones((b, k, 1), dtype=torch.bool, device=device), pos_val_cur[:, :, :1])
            pos_after_p = torch.cat([pos_slot0, pos_cur[:, :, 1:]], dim=2)
            pos_val_after_p = torch.cat([pos_val0, pos_val_cur[:, :, 1:]], dim=2)

            # W24-CARBON-1: combine prompt masks (hp=True) with already-tracked pred masks (hp=False)
            # so mid-video entering objects capture live competitors in Slot 0 with 0 unprompted prompt_mask leak!
            cur_fg_2d = torch.where(
                hp_mask[:, :, None, None],
                m_p_2d,
                pred_mask_s16.detach().float().clamp(0.0, 1.0),
            )
            other_p = compute_other_masks(cur_fg_2d, seen_for_other).reshape(b, k, n)
            dil_p = F.max_pool2d(m_p_2d.reshape(b * k, 1, h16, w16), kernel_size=5, stride=1, padding=2).reshape(b, k, n)
            ring_p = (dil_p - m_p).clamp(0.0, 1.0) * (1.0 - other_p).clamp(0.0, 1.0)
            with torch.amp.autocast(device_type=z_pix.device.type, enabled=False):
                sim_to_p = torch.bmm(p_pos.detach().contiguous(), z_pix_det_t)  # [B, K, N] FP32
            w_neg_p = (
                (1.0 - m_p).clamp(0.0, 1.0) * (2.0 * other_p + 0.5 * ring_p + 2.0 * F.relu(sim_to_p - 0.35))
            ).clamp_min(0.0)
            p_neg, p_neg_ok = self._extract_masked_proto(z_pix, w_neg_p)
            pin_neg = hp_mask & p_neg_ok
            neg_slot0 = torch.where(pin_neg[:, :, None, None], p_neg.unsqueeze(2), neg_cur[:, :, :1])
            neg_val0 = torch.where(pin_neg.unsqueeze(-1), torch.ones((b, k, 1), dtype=torch.bool, device=device), neg_val_cur[:, :, :1])
            neg_after_p = torch.cat([neg_slot0, neg_cur[:, :, 1:]], dim=2)
            neg_val_after_p = torch.cat([neg_val0, neg_val_cur[:, :, 1:]], dim=2)
        else:
            pos_after_p, pos_val_after_p = pos_cur, pos_val_cur
            neg_after_p, neg_val_after_p = neg_cur, neg_val_cur

        # B. Online occlusion-frozen diversity admission + conservative EMA merge into dynamic slots `1..M-1`
        if run_online:
            q_f = (
                q_score.detach().float().clamp(0.0, 1.0)
                if q_score is not None
                else torch.ones((b, k), device=device, dtype=torch.float32)
            )
            alpha = (0.10 * q_f).clamp(0.02, 0.15)
            m_o_2d = pred_mask_s16.float().clamp(0.0, 1.0)
            m_o = m_o_2d.reshape(b, k, n)

            o_pos, o_pos_ok = self._extract_masked_proto(z_pix, m_o)
            next_pos, next_pos_val = self._update_nope_bank(
                pos_after_p, pos_val_after_p, o_pos, is_conf_vis & o_pos_ok, alpha
            )

            other_o = compute_other_masks(cur_fg_2d if cur_fg_2d is not None else m_o_2d, seen_for_other).reshape(b, k, n)
            dil_o = F.max_pool2d(m_o_2d.reshape(b * k, 1, h16, w16), kernel_size=5, stride=1, padding=2).reshape(b, k, n)
            ring_o = (dil_o - m_o).clamp(0.0, 1.0) * (1.0 - other_o).clamp(0.0, 1.0)
            with torch.amp.autocast(device_type=z_pix.device.type, enabled=False):
                pos_cos_o = torch.bmm(
                    pos_after_p.detach().reshape(b, k * m_pos, d_r).contiguous(), z_pix_det_t
                ).reshape(b, k, m_pos, n)
            has_pos_o = pos_val_after_p.any(dim=2).unsqueeze(-1)
            pos_max_o = torch.where(
                has_pos_o,
                pos_cos_o.masked_fill(~pos_val_after_p.unsqueeze(-1), -2.0).amax(dim=2),
                torch.zeros((b, k, n), device=device, dtype=torch.float32),
            )
            w_neg_o = (
                (1.0 - m_o).clamp(0.0, 1.0) * (2.0 * other_o + 0.5 * ring_o + 2.0 * F.relu(pos_max_o - 0.35))
            ).clamp_min(0.0)
            o_neg, o_neg_ok = self._extract_masked_proto(z_pix, w_neg_o)
            next_neg, next_neg_val = self._update_nope_bank(
                neg_after_p, neg_val_after_p, o_neg, is_conf_vis & o_neg_ok, alpha
            )
        else:
            next_pos, next_pos_val = pos_after_p, pos_val_after_p
            next_neg, next_neg_val = neg_after_p, neg_val_after_p

        return ReIDObjPtrBankState(
            prompt_ptr=base_next.prompt_ptr,
            hist_ptr=base_next.hist_ptr,
            prompt_centroid=base_next.prompt_centroid,
            hist_centroid=base_next.hist_centroid,
            last_vis_centroid=base_next.last_vis_centroid,
            hist_valid=base_next.hist_valid,
            vis_write_count=base_next.vis_write_count,
            reid_pos_ptr=next_pos.to(dtype=st_dtype),
            reid_pos_valid=next_pos_val,
            reid_neg_ptr=next_neg.to(dtype=st_dtype),
            reid_neg_valid=next_neg_val,
        )


class MemoryBankAttentionPropagatorReIDPtr(MemoryBankAttentionPropagatorS8Corr):
    """Wave-24 Propagator: Wave-20 `S8Corr` + NoPE / Non-Decaying ReID & Hard-Distractor Prototype Slots.

    Subclasses `MemoryBankAttentionPropagatorS8Corr` directly with ZERO duplicated `step_from_features` logic,
    swapping `self.obj_ptr` for `ReIDObjPtrCrossAttnModule` (`+25,026` params, `+1,032 B/obj` bf16 state,
    exact `0.00e+00` Step-0 warm-start from `s8corr` / `ps4_memv3` / `memiou` / `objptr` / `discmf`).
    """

    supports_reid_slots: bool = True

    def __init__(
        self,
        mem_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_recent_frames: int = 5,
        num_object_slots: int = 16,
        corr_dim: int = 128,
        disc_dim: int = 64,
        max_corr_tokens: int = 2048,
        prev_vis_conf_thresh: float = 0.35,
        prev_vis_min_area: float = 0.20,
        num_recent_ptrs: int = 6,
        num_long_ptrs: int = 10,
        long_ptr_stride: int = 8,
        qual_write_thresh: float = 0.35,
        p8_dim: int = 256,
        corr_s8_dim: int = 32,
        corr_s8_radius: int = 2,
        reid_dim: int = 64,
        num_reid_pos: int = 4,
        num_reid_neg: int = 4,
        reid_div_thresh: float = 0.85,
        reid_out_hidden: int = 32,
    ) -> None:
        super().__init__(
            mem_dim=mem_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_recent_frames=max_recent_frames,
            num_object_slots=num_object_slots,
            corr_dim=corr_dim,
            disc_dim=disc_dim,
            max_corr_tokens=max_corr_tokens,
            prev_vis_conf_thresh=prev_vis_conf_thresh,
            prev_vis_min_area=prev_vis_min_area,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            qual_write_thresh=qual_write_thresh,
            p8_dim=p8_dim,
            corr_s8_dim=corr_s8_dim,
            corr_s8_radius=corr_s8_radius,
        )
        self.obj_ptr = ReIDObjPtrCrossAttnModule(
            mem_dim=mem_dim,
            num_heads=num_heads,
            num_recent_ptrs=num_recent_ptrs,
            num_long_ptrs=num_long_ptrs,
            long_ptr_stride=long_ptr_stride,
            reid_dim=reid_dim,
            num_reid_pos=num_reid_pos,
            num_reid_neg=num_reid_neg,
            reid_div_thresh=reid_div_thresh,
            reid_out_hidden=reid_out_hidden,
        )
