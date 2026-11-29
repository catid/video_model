"""Compact SAM-2/Cutie-Style Memory Bank Attention Temporal Propagator for Distill VOS.

Key properties:
  - Fixed-capacity memory bank: Slot 0 = permanent per-object first-appearance prompt frame
    (supporting mid-video YTVOS-19 object entry) + FIFO ring buffer of `M_recent=5` recent frames.
  - Identical `step_from_features` executed in clip and streaming modes -> exact streaming parity.
  - True bf16 state (`6.09 MB/obj` @ `384x640`), zero `use_quack`, zero prompt target leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_vos import compute_other_masks, soft_aggregate_logits
from .components import (
    ConvNeXtBlock2D,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    _gn_groups,
    build_2d_sincos_pos_emb,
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

        q_init = self.obj_queries.expand(bk, -1, -1)
        xn = self.norm_x(x)
        q1 = self.q_to_x_q(self.norm_q(q_init)).reshape(bk, self.num_slots, nh, hd).transpose(1, 2)
        k1 = self.q_to_x_k(xn).reshape(bk, n, nh, hd).transpose(1, 2)
        v1 = self.q_to_x_v(xn).reshape(bk, n, nh, hd).transpose(1, 2)
        slots = q_init + self.q_to_x_o(F.scaled_dot_product_attention(q1, k1, v1).transpose(1, 2).reshape(bk, self.num_slots, d))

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
        return MemAttnState(
            prompt_k=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            prompt_v=torch.zeros((batch_size, num_objects, n, d), device=device, dtype=dtype),
            fifo_k=torch.zeros((batch_size, num_objects, m, n, d), device=device, dtype=dtype),
            fifo_v=torch.zeros((batch_size, num_objects, m, n, d), device=device, dtype=dtype),
            fifo_valid=torch.zeros((batch_size, num_objects, m), device=device, dtype=torch.bool),
            has_seen=torch.zeros((batch_size, num_objects), device=device, dtype=torch.bool),
            sensory=torch.zeros((batch_size, num_objects, d, h16, w16), device=device, dtype=dtype),
            step_idx=0,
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
        state: MemAttnState,
        mask_encoder: SharedMaskValueEncoder,
        mask_decoder: SharedHighResMaskDecoder,
        return_aux: bool = False,
        mem_update_stride: int = 1,
        has_any_prompt_hint: Optional[bool] = None,
        has_any_non_prompt_seen_hint: Optional[bool] = None,
        return_readout: bool = False,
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

        mem_k = torch.cat([prompt_k.unsqueeze(2), fifo_k], dim=2)
        mem_v = torch.cat([prompt_v.unsqueeze(2), fifo_v], dim=2)
        mem_v = mem_v + self.slot_time_emb.to(dtype=st_dtype).unsqueeze(0)
        mem_valid = torch.cat([state.has_seen.unsqueeze(2), state.fifo_valid], dim=2)

        any_valid = mem_valid.any(dim=2, keepdim=True)
        safe_valid = mem_valid.clone()
        safe_valid[:, :, 0] = safe_valid[:, :, 0] | (~any_valid[:, :, 0])

        m_tot = self.max_total_slots
        mem_k_flat = mem_k.reshape(bk, m_tot * n, d)
        mem_v_flat = mem_v.reshape(bk, m_tot * n, d)
        attn_mask = (
            safe_valid.reshape(bk, m_tot, 1)
            .expand(bk, m_tot, n)
            .reshape(bk, 1, 1, m_tot * n)
        )

        x = q_bk
        for layer in self.layers:
            x = layer(x, mem_k_flat, mem_v_flat, attn_mask=attn_mask, hw=(h16, w16))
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
            f16_bk = f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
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
            f16_bk = f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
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
        if state is None:
            st_dtype = (
                torch.get_autocast_dtype("cuda")
                if (f16_seq.is_cuda and torch.is_autocast_enabled("cuda"))
                else f16_seq.dtype
            )
            state = self.init_state(b, k, h16, w16, f16_seq.device, st_dtype)

        # Zero GPU->CPU syncs / 0 graph breaks under torch.compile & ONNX export (masked via torch.where);
        # in eager mode, compute all prompt / non-prompt hints with a single vectorized transfer.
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
        q2x_mask = torch.cat([pix_ok, ptr_valid], dim=1).reshape(bk, 1, 1, n + m_ptr)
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
        sp_valid = torch.cat([state.has_seen.unsqueeze(2), state.fifo_valid, state.long_valid], dim=2)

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
        attn_mask = torch.cat([sp_mask_flat, ptr_mask_flat], dim=1).reshape(bk, 1, 1, m_sp * n + m_ptr)

        # 3. Multi-layer Memory Cross-Attention (attends simultaneously to multi-horizon spatial + pointers!)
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
            f16_bk = f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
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
            f16_bk = f16.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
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
