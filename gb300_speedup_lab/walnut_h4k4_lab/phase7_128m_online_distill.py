#!/usr/bin/env python3
"""Task G6 (Phase 7): 128M real-time online student + zero-sync 400M H4-K4 -> 128M online distillation.

Deliverable (a) — `Phase7OnlineStreamer` (subclass of `StatefulVOSStreamer`, zero edits to the base file):
  1. **W28-P2 `two_timescale` KV memory bank** (`TwoTimescaleKVBank` per `FlashAttention3D` block):
     standalone port of `origin/main:hyena_attn_128m/src/models/mem_policy.py::compute_eval_mem_evict_idx`
     (`fifo | recent_fifo | spread | quality | two_timescale`, float64 scoring, identical tie scales) on a
     preallocated fixed-capacity token buffer `[B, L0 + (M + 1) * L, H_kv, D]`:
       - `[0, L0)` permanently pinned full-res `t = 0` slot,
       - `M = k_mem - 2` physical dynamic slots + `1` scratch slot for the current frame.
     Logical (right-aligned chronological) metadata `step / valid / qual / phys` is updated branchlessly with
     `gather` (exactly `apply_eval_mem_policy`'s keep-index push); K/V bytes never move except ONE slot copy
     (`scratch -> evicted physical slot`, `scatter_`) once the bank is full. During the fill phase the current
     frame is written straight into its final physical slot, so attention reads ONE contiguous prefix view
     (`0` `torch.cat` of the bank).  Per-sample (`B > 1`) independent eviction, `0` host syncs.
  2. **Query/Mask K=2 refiner** (`model.qm_refiner`, mounted by `patch_walnut_h4k4_query_mask_k2`) run on the
     last trunk tap with the causal `online_state` `[B, Q, D_q]` carried tick-to-tick (seeded at `t = 0`).
  3. **`06c0111` cached-`kf` cleanroom CUDA 2D FFT** (`nvsubq_build_eval_kf` once at reset +
     `nvsubq_eval_fftconv2d_btchw` per tick) replacing the per-tick `rfft2/irfft2` pair in `HyenaND3D` steps
     (exact fallback to the base FP32 torch FFT on CPU / FP32 / FiLM `bk > 1` / ineligible tiles).
  4. Causal frame quality `compute_fg_conf_quality(sigmoid(mask_logits))` (optionally `x sigmoid(occ)` +
     prompt-area guard) as a device tensor: the steady-state `step()` performs `0` `.item()` / host syncs.

Deliverable (c) — `Phase7DistillHarness`:
  frozen 400M H4-K4 teacher (`eval()`, `requires_grad_(False)`, `torch.no_grad()`), 128M causal student
  (+QM K=2) under `DDP(static_graph=True)`, loss = `VOSLossQ4Gen20D` GT (+QM coarse aux) +
  temperature-scaled Bernoulli KL on mask / occ / pass-1 s4 logits + cosine feature distillation of the
  final trunk tap (decoder input `taps[-1]`) through a learned `D_s -> D_t` projection.  The KD head is a
  `torch.compile(fullgraph=True)` region; the student uses the production `apply_regional_compile(fullgraph=True)`.
  The harness-owned step (teacher fwd + student fwd + GT/KD loss + bwd + zclip) issues `0` host syncs.
  The teacher is the (bidirectional) 400M training model, i.e. a *privileged* teacher that sees the whole clip;
  only the student must be causal (it is: `causal_temporal=True`, streamed by `Phase7OnlineStreamer`).

Zero edits to `b300_400m_scratch/`, `hyena_attn_128m/` or `stateful_streaming_128m.py`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (
    StatefulStreamConfig,
    StatefulVOSStreamer,
    _ALFState,
    _GDN2BlockState,
    _HyenaBlockState,
    _StreamerState,
    _apply_norm_and_3d_rope,
    _tensor_nbytes,
    build_3d_rope_cos_sin,
)

# =============================================================================
# 1. Standalone W28-P2 eviction policies (exact port of `mem_policy.compute_eval_mem_evict_idx`)
# =============================================================================

KV_POLICIES: tuple[str, ...] = ("fifo", "recent_fifo", "spread", "quality", "two_timescale")


def compute_fg_conf_quality(probs: torch.Tensor) -> torch.Tensor:
    """Zero-sync FP32 causal foreground confidence `mean(p | p >= 0.5)` (`0.0` if area `< 4 px`) over `(-2, -1)`."""
    p_f = probs.detach().float()
    fg_f = (p_f >= 0.5).float()
    fg_cnt = fg_f.sum(dim=(-2, -1))
    fg_sum = (p_f * fg_f).sum(dim=(-2, -1))
    q = torch.where(fg_cnt >= 4.0, fg_sum / fg_cnt.clamp_min(1.0), torch.zeros_like(fg_cnt))
    return q.clamp(0.0, 1.0)


def compute_kv_evict_idx(
    *,
    policy: str,
    fifo_valid: torch.Tensor,        # [B, K, M] bool (right-aligned chronological)
    fifo_step: torch.Tensor,         # [B, K, M] int32
    prompt_step: torch.Tensor,       # [B, K] int32
    cur_step: int | torch.Tensor,    # host int, or a 1-element device int tensor (CUDA-graph safe)
    fifo_qual: torch.Tensor | None = None,  # [B, K, M]
    min_gap: int = 4,
    num_key: int = 2,
) -> torch.Tensor:
    """Branchless per-`(B, K)` eviction slot in `[0, M-1]` (leftmost empty, then stale pre-reprompt, then policy)."""
    pol = str(policy).strip().lower()
    if pol not in KV_POLICIES:
        raise ValueError(f"Unsupported KV policy {policy!r}; expected one of {KV_POLICIES}")
    b, k, m_rec = fifo_valid.shape
    dev = fifo_valid.device
    recency = (torch.arange(m_rec, device=dev, dtype=torch.float64) * (1e-9 / float(max(m_rec, 1)))).view(1, 1, m_rec)
    if pol in ("fifo", "recent_fifo"):
        return torch.where(fifo_valid, recency, -1e9 + recency).argmin(dim=2)

    if isinstance(cur_step, torch.Tensor):
        cur_t = cur_step.reshape(1, 1, 1).to(dtype=torch.int32).expand(b, k, 1)
    else:
        cur_t = torch.full((b, k, 1), int(cur_step), device=dev, dtype=torch.int32)
    prev_t = torch.cat([prompt_step.unsqueeze(2), fifo_step[:, :, :-1]], dim=2)
    next_t = torch.cat([fifo_step[:, :, 1:], cur_t], dim=2)
    span = (next_t - prev_t).clamp_min(0).to(dtype=torch.float64)
    if fifo_qual is not None:
        q_slot = fifo_qual.detach().to(dtype=torch.float64).clamp(0.0, 1.0)
    else:
        q_slot = torch.zeros((b, k, m_rec), device=dev, dtype=torch.float64)

    if pol == "spread":
        valid_score = span + 1e-2 * q_slot + recency
    elif pol == "quality":
        gap_thr = float(2 * max(int(min_gap), 1))
        crowded = (span < gap_thr).to(dtype=torch.float64)
        span_tie = 1e-5 * (span.clamp_max(10000.0) / 10000.0)
        valid_score = q_slot - 2.0 * crowded + span_tie + recency
    else:  # two_timescale (Wave-28 P2 anchor-pinned 2-timescale retention)
        if m_rec <= 1:
            valid_score = recency.expand(b, k, m_rec)
        else:
            m_key = min(max(int(num_key), 1), m_rec - 1)
            eff_gap = max(int(min_gap), 1)
            pin_steps = fifo_step[:, :, :m_key]
            pin_quals = q_slot[:, :, :m_key]
            cand_step = fifo_step[:, :, m_key]
            cand_qual = q_slot[:, :, m_key]
            gaps = (cand_step.unsqueeze(2) - pin_steps).clamp_min(0)
            min_gap_found, closest_idx = gaps.min(dim=2)
            is_crowded = min_gap_found < eff_gap
            closest_qual = pin_quals.gather(2, closest_idx.unsqueeze(2)).squeeze(2)
            prom_crowded = cand_qual > closest_qual + 1e-12
            age_pin = gaps.to(dtype=torch.float64)
            eff_pin_qual = pin_quals - 0.05 * (1.0 - torch.exp(-age_pin / 32.0))
            worst_idx = (eff_pin_qual + recency[:, :, :m_key]).argmin(dim=2)
            worst_eff_qual = eff_pin_qual.gather(2, worst_idx.unsqueeze(2)).squeeze(2)
            prom_spaced = cand_qual > worst_eff_qual + 1e-12
            cand_idx_t = torch.full((b, k), m_key, device=dev, dtype=torch.long)
            target_pin = torch.where(is_crowded, closest_idx, worst_idx)
            do_promote = torch.where(is_crowded, prom_crowded, prom_spaced)
            chosen = torch.where(do_promote, target_pin, cand_idx_t)
            valid_score = torch.ones((b, k, m_rec), device=dev, dtype=torch.float64) + recency
            valid_score = valid_score.scatter(
                2, chosen.unsqueeze(2), torch.zeros((b, k, 1), device=dev, dtype=torch.float64)
            )

    is_stale = fifo_valid & (fifo_step <= prompt_step.unsqueeze(2))
    slot_scores = torch.where(fifo_valid, torch.where(is_stale, -1e6 + recency, valid_score), -1e9 + recency)
    return slot_scores.argmin(dim=2)


# =============================================================================
# 2. Fixed-capacity zero-sync KV bank for one `FlashAttention3D` block
# =============================================================================


@dataclass
class TwoTimescaleKVBank:
    """Preallocated `[B, L0 + (M + 1) * L, H_kv, D]` K/V token buffer + right-aligned logical metadata."""

    cap_dyn: int = 0                                    # M = k_mem - 2 dynamic slots
    pinned_prefix: tuple[torch.Tensor, torch.Tensor] | None = None
    t0_k: torch.Tensor | None = None                    # staged t=0 K/V until the buffer is allocated (t=1)
    t0_v: torch.Tensor | None = None
    buf_k: torch.Tensor | None = None                   # [B, L0 + (M+1)*L, H_kv, D]
    buf_v: torch.Tensor | None = None
    phys: torch.Tensor | None = None                    # [B, M] int64 logical -> physical slot
    step: torch.Tensor | None = None                    # [B, M] int32 (-1 = empty)
    valid: torch.Tensor | None = None                   # [B, M] bool
    qual: torch.Tensor | None = None                    # [B, M] fp32
    prompt_step: torch.Tensor | None = None             # [B] int32 (0: t=0 prompt, no reprompts)
    L0: int = 0
    L: int = 0
    n_valid: int = 0                                    # host-known #filled dynamic slots (deterministic)
    has_t0: bool = False
    pending: bool = False
    cur_slot: int = 0
    _cur_kv: Any = field(default=None, repr=False, compare=False)
    """Transient (staged -> commit within ONE tick) refs to the current projection K/V; not persistent state."""
    def total_len(self) -> int:
        return self.L0 + (self.n_valid + 1) * self.L

    def stored_slots(self) -> int:
        return (1 if self.has_t0 else 0) + self.n_valid

    def _alloc(self, k_t: torch.Tensor, v_t: torch.Tensor) -> None:
        assert self.t0_k is not None and self.t0_v is not None
        B, L, Hkv, D = (int(s) for s in k_t.shape)
        L0 = int(self.t0_k.shape[1])
        M = int(self.cap_dyn)
        tot = L0 + (M + 1) * L
        dev = k_t.device
        self.buf_k = torch.zeros((B, tot, Hkv, D), device=dev, dtype=k_t.dtype)
        self.buf_v = torch.zeros((B, tot, Hkv, int(v_t.shape[-1])), device=dev, dtype=v_t.dtype)
        self.buf_k[:, :L0].copy_(self.t0_k)
        self.buf_v[:, :L0].copy_(self.t0_v)
        self.t0_k = None
        self.t0_v = None
        self.L0, self.L = L0, L
        self.phys = torch.arange(M, device=dev, dtype=torch.long).view(1, M).expand(B, M).contiguous()
        self.step = torch.full((B, M), -1, device=dev, dtype=torch.int32)
        self.valid = torch.zeros((B, M), device=dev, dtype=torch.bool)
        self.qual = torch.full((B, M), -1.0, device=dev, dtype=torch.float32)
        self.prompt_step = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.n_valid = 0

    def stage_current(self, k_t: torch.Tensor, v_t: torch.Tensor, *, step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage the current frame's K/V and return the contiguous attended `(k_all, v_all)` views."""
        if step_idx == 0 or not self.has_t0:
            self.t0_k, self.t0_v = k_t.detach(), v_t.detach()
            self.has_t0 = True                           # t=0 is ALWAYS pinned (unconditional commit)
            self.pending = False
            k_all, v_all = k_t, v_t
        else:
            if self.buf_k is None:
                self._alloc(k_t, v_t)
            assert self.buf_k is not None and self.buf_v is not None
            if int(k_t.shape[1]) != self.L or int(k_t.shape[0]) != int(self.buf_k.shape[0]):
                raise ValueError(f"KV slot shape {tuple(k_t.shape)} != bank slot (B={self.buf_k.shape[0]}, L={self.L})")
            cur = min(self.n_valid, self.cap_dyn)
            off = self.L0 + cur * self.L
            self.buf_k[:, off : off + self.L].copy_(k_t)
            self.buf_v[:, off : off + self.L].copy_(v_t)
            self.cur_slot = cur
            self.pending = True
            self._cur_kv = (k_t.detach(), v_t.detach()) if cur == self.cap_dyn else None
            end = off + self.L
            k_all, v_all = self.buf_k[:, :end], self.buf_v[:, :end]
        if self.pinned_prefix is not None:
            k_all = torch.cat([self.pinned_prefix[0], k_all], dim=1)
            v_all = torch.cat([self.pinned_prefix[1], v_all], dim=1)
        return k_all, v_all

    def commit(
        self,
        q_new: torch.Tensor,             # [B] fp32 causal quality of the current frame
        *,
        cur_step: int | torch.Tensor,
        policy: str,
        min_gap: int,
        num_key: int,
        validate: bool = False,
    ) -> None:
        """Push the staged current frame into the bounded bank (branchless eviction, `0` host syncs)."""
        self.apply_commit(
            self.plan_commit(q_new, cur_step=cur_step, policy=policy, min_gap=min_gap, num_key=num_key), validate=validate
        )

    def plan_commit(
        self,
        q_new: torch.Tensor,
        *,
        cur_step: int | torch.Tensor,
        policy: str,
        min_gap: int,
        num_key: int,
    ) -> dict[str, Any] | None:
        """Evaluate the eviction policy + next logical metadata WITHOUT touching K/V.

        Every `FlashAttention3D` block sees the same frames and the same `q_t`, so all banks of one streamer carry
        identical metadata: one plan per tick is applied to every bank (`apply_commit`), avoiding `n_A`-fold
        re-evaluation of the ~40 tiny policy kernels.
        """
        if not self.pending:
            return None
        M = int(self.cap_dyn)
        if M == 0:
            return {"M": 0}
        assert self.phys is not None and self.step is not None and self.valid is not None and self.qual is not None
        B = int(self.phys.shape[0])
        dev = self.phys.device
        if M > 1:
            evict = compute_kv_evict_idx(
                policy=policy,
                fifo_valid=self.valid.unsqueeze(1),
                fifo_step=self.step.unsqueeze(1),
                prompt_step=self.prompt_step.unsqueeze(1),
                cur_step=cur_step,
                fifo_qual=self.qual.unsqueeze(1),
                min_gap=min_gap,
                num_key=num_key,
            )[:, 0]
        else:
            evict = torch.zeros((B,), device=dev, dtype=torch.long)
        p = self.phys.gather(1, evict.unsqueeze(1))   # [B, 1] freed physical slot
        r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
        keep = r + (r >= evict.unsqueeze(1)).to(dtype=torch.long)
        if isinstance(cur_step, torch.Tensor):
            cur_col = cur_step.reshape(1, 1).to(dtype=torch.int32).expand(B, 1)
        else:
            cur_col = torch.full((B, 1), int(cur_step), device=dev, dtype=torch.int32)
        return {
            "M": M,
            "n_valid": self.n_valid,
            "cur_slot": self.cur_slot,
            "p": p,
            "phys": torch.cat([self.phys.gather(1, keep), p], dim=1),
            "step": torch.cat([self.step.gather(1, keep), cur_col], dim=1),
            "valid": torch.cat([self.valid.gather(1, keep), torch.ones((B, 1), device=dev, dtype=torch.bool)], dim=1),
            "qual": torch.cat([self.qual.gather(1, keep), q_new.detach().float().view(B, 1).clamp(0.0, 1.0)], dim=1),
        }

    def apply_commit(self, plan: dict[str, Any] | None, *, validate: bool = False) -> None:
        """Apply a (possibly shared) commit plan: ONE slot scatter when full + metadata swap (`0` host syncs)."""
        if not self.pending:
            return
        self.pending = False
        cur_k, cur_v = self._cur_kv if self._cur_kv is not None else (None, None)
        self._cur_kv = None
        assert plan is not None
        M = int(self.cap_dyn)
        if M == 0:
            return
        if plan["M"] != M or plan["n_valid"] != self.n_valid or plan["cur_slot"] != self.cur_slot:
            raise RuntimeError("shared KV commit plan does not match this bank's host-side slot state")
        assert self.buf_k is not None and self.buf_v is not None
        B = int(self.buf_k.shape[0])
        p = plan["p"]
        if self.cur_slot == M:
            # Bank full: copy the staged current frame (scratch slot `M`) into the evicted physical slot `p < M`.
            # Source = the original projection tensors (distinct storage -> no self-aliasing scatter).
            assert cur_k is not None and cur_v is not None
            for buf, src in ((self.buf_k, cur_k), (self.buf_v, cur_v)):
                n_tok = int(buf.shape[2]) * int(buf.shape[3]) * self.L
                slots = buf[:, self.L0 :].view(B, M + 1, n_tok)
                slots.scatter_(1, p.unsqueeze(2).expand(B, 1, n_tok), src.reshape(B, 1, n_tok).to(dtype=buf.dtype))
        elif validate:
            # Fill phase invariant: leftmost-empty logical slot always maps to physical `n_valid` (test-only sync).
            if not bool((p == self.cur_slot).all()):
                raise AssertionError(f"fill-phase invariant broken: phys={p.flatten().tolist()} cur={self.cur_slot}")
        self.phys, self.step, self.valid, self.qual = plan["phys"], plan["step"], plan["valid"], plan["qual"]
        self.n_valid = min(self.n_valid + 1, M)


# =============================================================================
# 3. Phase-7 single-frame mixer steps
# =============================================================================


def _phase7_fa3d_step(
    mixer: Any,
    x_t: torch.Tensor,                  # [B, 1, Hp, Wp, C_in]
    bank: TwoTimescaleKVBank,
    *,
    step_idx: int,
    asym_kv_mode: str,
    v0_resid_t: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_v_t: bool = False,
    prefix_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`stateful_streaming_128m._fa3d_step` with K/V assembled from a fixed `TwoTimescaleKVBank` buffer."""
    B, _one, Hp, Wp, C_in = x_t.shape
    HW = Hp * Wp
    device = x_t.device
    t_rope = step_idx if mixer.temporal_rope else 0

    if step_idx == 0 and prefix_tokens is not None and prefix_tokens.shape[1] > 0:
        R = int(prefix_tokens.shape[1])
        kp = mixer.wk(prefix_tokens).view(B, R, mixer.n_kv_heads, mixer.head_dim)
        vp = mixer.wv(prefix_tokens).view(B, R, mixer.n_kv_heads, mixer.head_dim)
        if mixer.use_qk_norm and mixer.k_norm_w is not None:
            kp = _apply_norm_and_3d_rope(kp, mixer.k_norm_w, None, None, mixer.rms_norm_eps, False)
        bank.pinned_prefix = (kp.detach(), vp.detach())

    x_q_flat = x_t.reshape(B, HW, C_in)
    q = mixer.wq(x_q_flat).view(B, HW, mixer.n_heads, mixer.head_dim)
    q_cos = q_sin = None
    if mixer.use_3d_rope:
        q_cos, q_sin = mixer._get_rope((1, Hp, Wp), device, t_offset=t_rope)
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, q_cos, q_sin, mixer.rms_norm_eps, False)
    elif mixer.use_qk_norm:
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, False)

    pool_kv = (
        step_idx > 0
        and asym_kv_mode == "pool_t_gt_0"
        and mixer.asym_kv_pool
        and mixer.asym_kv_stride > 1
        and min(Hp, Wp) >= mixer.asym_kv_min_hw
    )
    if pool_kv:
        s = int(mixer.asym_kv_stride)
        x_4d = x_t[:, 0].permute(0, 3, 1, 2).contiguous()
        pooled = F.avg_pool2d(x_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
        H_k, W_k = int(pooled.shape[-2]), int(pooled.shape[-1])
        x_kv_flat = pooled.permute(0, 2, 3, 1).reshape(B, H_k * W_k, C_in).contiguous()
        L_kv_t = H_k * W_k
        if mixer.use_3d_rope:
            eff_ref_hw = mixer._rope_ref_hw if getattr(mixer, "_fov_norm_rope", False) else None
            with torch.inference_mode(False), torch.no_grad():
                k_cos, k_sin = build_3d_rope_cos_sin(
                    (1, H_k, W_k),
                    mixer.head_dim,
                    rope_dims=mixer.rope_dims,
                    rope_mode=mixer.rope_mode,
                    rope_theta=mixer.rope_theta,
                    temporal_theta=mixer.temporal_theta,
                    temporal_rope=mixer.temporal_rope,
                    t_offset=t_rope,
                    ref_hw=eff_ref_hw,
                    spatial_stride=float(s),
                    spatial_offset=0.5 * (s - 1),
                    spatial_full_hw=(Hp, Wp),
                    device=device,
                )
        else:
            k_cos = k_sin = None
    else:
        x_kv_flat = x_q_flat
        L_kv_t = HW
        k_cos, k_sin = q_cos, q_sin

    k_t = mixer.wk(x_kv_flat).view(B, L_kv_t, mixer.n_kv_heads, mixer.head_dim)
    v_t = mixer.wv(x_kv_flat).view(B, L_kv_t, mixer.n_kv_heads, mixer.head_dim)
    if mixer.use_3d_rope and k_cos is not None and k_sin is not None:
        k_t = _apply_norm_and_3d_rope(k_t, mixer.k_norm_w, k_cos, k_sin, mixer.rms_norm_eps, False)
    elif mixer.use_qk_norm:
        k_t = _apply_norm_and_3d_rope(k_t, mixer.k_norm_w, None, None, mixer.rms_norm_eps, False)

    if v0_resid_t is not None:
        v0_eff = v0_resid_t
        if v0_eff.shape[1] != v_t.shape[1] and pool_kv and v0_eff.shape[1] == HW:
            s = int(mixer.asym_kv_stride)
            v0_4d = v0_eff.reshape(B, Hp, Wp, mixer.n_kv_heads * mixer.head_dim).permute(0, 3, 1, 2).contiguous()
            v0_p = F.avg_pool2d(v0_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
            v0_eff = v0_p.permute(0, 2, 3, 1).reshape(B, L_kv_t, mixer.n_kv_heads, mixer.head_dim).contiguous()
        v_t = mixer._apply_v0_resid(v_t, v0_eff, v_resid_lambda)
    v_ret = v_t if return_v_t else None

    k_all, v_all = bank.stage_current(k_t, v_t, step_idx=step_idx)
    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k_all.transpose(1, 2),
        v_all.transpose(1, 2),
        attn_mask=None,
        is_causal=False,
        enable_gqa=mixer.enable_gqa,
    )
    out = mixer._run_out_proj(attn_out, B, HW)
    out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
    return out.view(B, 1, Hp, Wp, out_dim), v_ret


@dataclass
class _Phase7HyenaState(_HyenaBlockState):
    kf_nvsubq: tuple[Any, ...] | None = None            # (kf, shortcut_f32, fft_size, bk, c_k) cached at reset
    nvsubq_on: bool = False


_NVSUBQ_MOD: Any = None


def _nvsubq() -> Any:
    global _NVSUBQ_MOD
    if _NVSUBQ_MOD is None:
        from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as m

        _NVSUBQ_MOD = m
    return _NVSUBQ_MOD


def nvsubq_streaming_tile(mixer: Any, H: int, W: int, B: int, z_dtype: torch.dtype, device: torch.device) -> int | None:
    """Owned CUDA 2D FFT tile for a `T = 1` streaming tick (structural eligibility; explicit G6 opt-in)."""
    if device.type != "cuda" or z_dtype not in (torch.bfloat16, torch.float16):
        return None
    if getattr(mixer, "film_mode", "none") != "none" or mixer.spatial_temporal_mode == "3d":
        return None
    if not bool(getattr(mixer, "allow_reduced_precision", True)):
        return None
    nv = _nvsubq()
    return nv.nvsubq_fft2d_eligible(
        H, W, 2 * H - 1, 2 * W - 1, H - 1, W - 1, B, 1, z_dtype, device,
        channels=int(mixer.d_model), bk=1, allow_reduced_precision=True, is_eval_cached=False,
    )


def _phase7_mf_bank_step(
    mf: Any,
    x_mid_t: torch.Tensor,              # [B, 1, Hp, Wp, d_in]
    phi_mid_n_t: torch.Tensor,          # [B, 1, Hp, Wp, C]
    prompt_mask: torch.Tensor | None,
    occ_stats_in_t: torch.Tensor | None,
    state: Any,
    *,
    step_idx: int,
    recent_cap: int,
    step_t: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], Any]:
    """`stateful_streaming_128m._mf_bank_step` with the `if better.any():` host-sync gate removed.

    `step_t` (1-element device int64 == `step_idx`): the pinned-t=0 candidate's growing lag penalty
    `0.08*min(lag,6) + 1e-4*lag + 0.10` is computed on device in FP64 (bit-identical to the host-float formula after
    the same FP32 cast), so a CUDA-graph replay never bakes a stale `step_idx`. Ring entries keep host lags: once
    the ring is full their lags relative to `t` are constant.

    The gated block is a set of `torch.where(better, new, old)` updates, which are exact no-ops when `better` is
    all-False, so running them unconditionally is bit-identical and removes the only per-tick host sync.
    """
    B, _one, Hp, Wp, _ = x_mid_t.shape
    N = Hp * Wp
    c_mf = mf.c_mf
    dtype = ss._autocast_compute_dtype(x_mid_t)
    mid_mask_logits = mf.mid_mask_head(x_mid_t).squeeze(-1)
    p_mid_raw = torch.sigmoid(mid_mask_logits.float())
    if step_idx == 0 or state is None:
        assert prompt_mask is not None
        m0_2ch = ss._dual_area_max_prompt(prompt_mask, Hp, Wp).float()
        state = ss._MFBankState(m0_area=m0_2ch[:, 0], m0_max=m0_2ch[:, 1])
        p_mid = state.m0_area.unsqueeze(1)
        p_mid_max = state.m0_max.unsqueeze(1)
    else:
        p_mid = p_mid_raw
        p_mid_max = p_mid_raw
    phi_slice = phi_mid_n_t[..., :c_mf]
    phi_mf_f = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).reshape(B, 1, N, c_mf)
    phi_mf_d = phi_mf_f.to(dtype=dtype)
    gap_phi = phi_mf_f.mean(dim=2) if mf.use_ptr_dist_bank else phi_mf_d.mean(dim=2, dtype=torch.float32)
    if occ_stats_in_t is not None:
        os_in = occ_stats_in_t.float()
        if os_in.shape[-1] > mf.occ_stats_in_dim:
            os_in = os_in[..., : mf.occ_stats_in_dim]
        elif os_in.shape[-1] < mf.occ_stats_in_dim:
            os_in = F.pad(os_in, (0, mf.occ_stats_in_dim - os_in.shape[-1]))
    else:
        os_in = gap_phi.new_zeros((B, 1, mf.occ_stats_in_dim))
    conf_logits = mf.mid_occ_head(torch.cat([gap_phi, os_in], dim=-1).to(dtype=x_mid_t.dtype)).squeeze(-1)
    conf_raw = torch.sigmoid(conf_logits.float())
    conf = torch.ones_like(conf_raw) if step_idx == 0 else conf_raw
    m_mem_cur = torch.stack([p_mid.detach().reshape(B, N), p_mid_max.detach().reshape(B, N)], dim=-1)
    phi_cur_bnc = phi_mf_d[:, 0]
    conf_cur_b = conf[:, 0]
    if step_idx == 0 or state.t0_entry is None or state.best_phi is None:
        k_prev = phi_cur_bnc
        m_prev = m_mem_cur * conf_cur_b.square().view(B, 1, 1)
        k_best = phi_cur_bnc
        m_best = m_mem_cur * conf_cur_b.square().view(B, 1, 1)
    else:
        assert state.best_m is not None and state.best_conf is not None
        cands: list[Any] = []
        seen_steps: set[int] = set()
        for ent in [state.t0_entry, *state.recent_ring]:
            if ent.step_idx not in seen_steps:
                seen_steps.add(ent.step_idx)
                cands.append(ent)
        cand_scores: list[torch.Tensor] = []
        for ent in cands:
            if step_t is not None and ent.step_idx == 0:
                lag_t = (step_t.to(dtype=torch.float64) - 1.0).clamp_min(0.0)
                pen_t = 0.08 * lag_t.clamp_max(6.0) + 1e-4 * lag_t + 0.10
                cand_scores.append(ent.conf.detach() - pen_t.to(dtype=torch.float32))
                continue
            lag = float(max(0, step_idx - 1 - ent.step_idx))
            pen = 0.08 * min(lag, 6.0) + 1e-4 * lag + (0.10 if ent.step_idx == 0 else 0.0)
            cand_scores.append(ent.conf.detach() - pen)
        score_mat = torch.stack(cand_scores, dim=1)
        best_c_idx = score_mat.argmax(dim=1)
        cand_phi = torch.stack([e.phi_mf for e in cands], dim=1)
        cand_m = torch.stack([e.m_mem for e in cands], dim=1)
        cand_c = torch.stack([e.conf for e in cands], dim=1)
        b_ar = torch.arange(B, device=x_mid_t.device)
        k_prev = cand_phi[b_ar, best_c_idx]
        w_prev = cand_c[b_ar, best_c_idx].square().view(B, 1, 1)
        m_prev = cand_m[b_ar, best_c_idx] * w_prev
        k_best = state.best_phi
        w_best = state.best_conf.square().view(B, 1, 1)
        m_best = state.best_m * w_best
    k_bank = torch.cat([k_prev, k_best], dim=1)
    m_bank = torch.cat([m_prev, m_best], dim=1)
    q_b = phi_cur_bnc
    scale_f = mf.logit_scale.float().exp().clamp(max=50.0)
    z_dust_f = mf.dustbin_cos.float().clamp(-0.5, 0.95) * scale_f
    cos_sim = torch.bmm(q_b, k_bank.transpose(1, 2))
    scale = scale_f.to(dtype=dtype)
    z_dust = z_dust_f.to(dtype=dtype)
    dust_col = z_dust.view(1, 1, 1).expand(B, N, 1)
    attn_ext = torch.softmax(torch.cat([cos_sim * scale, dust_col], dim=-1), dim=-1)
    attn = attn_ext[..., : 2 * N]
    p_dust_mf = attn_ext[..., 2 * N :]
    p_warp_mf = torch.bmm(attn, m_bank.to(dtype=dtype))
    f_warp_mf = torch.bmm(attn, k_bank)
    fg_b = (m_bank[..., 1] > 0.05).unsqueeze(1)
    has_fg = fg_b.any(dim=-1, keepdim=True)
    has_bg = (~fg_b).any(dim=-1, keepdim=True)
    neg_two = cos_sim.new_full((), -2.0)
    z_one = cos_sim.new_zeros((B, N, 1))
    s_fg = torch.where(has_fg, torch.where(fg_b, cos_sim, neg_two).amax(dim=-1, keepdim=True), z_one)
    s_bg = torch.where(has_bg, torch.where(fg_b, neg_two, cos_sim).amax(dim=-1, keepdim=True), z_one)
    margin = torch.where(has_fg & has_bg, s_fg - s_bg, z_one)
    p_mid_ch = p_mid_raw.reshape(B, N, 1).to(dtype=dtype)
    dense_mf = torch.cat([p_warp_mf, f_warp_mf, margin, s_fg, p_dust_mf, p_mid_ch], dim=-1).view(B, 1, Hp, Wp, c_mf + 6)
    if mf.use_ptr_dist_bank:
        raise NotImplementedError("SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True) is not enabled in SlimB+IC2")
    cur_entry = ss._MFFrameEntry(
        step_idx=int(step_idx), phi_mf=phi_cur_bnc.detach(), m_mem=m_mem_cur.detach(), conf=conf_cur_b.detach()
    )
    score_cur = conf_cur_b.detach() - (0.05 if step_idx == 0 else 0.0)
    if step_idx == 0 or state.t0_entry is None:
        state.t0_entry = cur_entry
        state.best_phi = cur_entry.phi_mf.clone()
        state.best_m = cur_entry.m_mem.clone()
        state.best_conf = cur_entry.conf.clone()
        state.best_score = score_cur.clone()
        state.recent_ring = []
    else:
        assert state.best_score is not None and state.best_phi is not None
        assert state.best_m is not None and state.best_conf is not None
        better = score_cur > state.best_score       # strict `>`: argmax tie-break toward earlier frames
        b3 = better.view(B, 1, 1)                    # branchless (no `.any()` host sync)
        state.best_phi = torch.where(b3, cur_entry.phi_mf, state.best_phi)
        state.best_m = torch.where(b3, cur_entry.m_mem, state.best_m)
        state.best_conf = torch.where(better, cur_entry.conf, state.best_conf)
        state.best_score = torch.where(better, score_cur, state.best_score)
        cap_non_t0 = max(0, int(recent_cap) - 1)
        if cap_non_t0 > 0:
            state.recent_ring.append(cur_entry)
            if len(state.recent_ring) > cap_non_t0:
                state.recent_ring = state.recent_ring[-cap_non_t0:]
    fg_bg_margin_map = dense_mf[..., c_mf + 2]
    return {
        "dense": dense_mf,
        "mid_mask_logits": mid_mask_logits.unsqueeze(2),
        "p_mid": p_mid,
        "conf": conf,
        "conf_logits": conf_logits,
        "fg_bg_margin": fg_bg_margin_map,
    }, state


def _phase7_mid_trunk_step(
    mid: Any,
    x_t: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    occ_stats_in_t: torch.Tensor,
    state: Any,
    *,
    step_idx: int,
    mf_recent_cap: int,
    step_t: torch.Tensor | None = None,
) -> dict[str, Any]:
    """`stateful_streaming_128m._mid_trunk_step` routed through the zero-sync `_phase7_mf_bank_step`."""
    B, _one, Hp, Wp, D = x_t.shape
    N = Hp * Wp
    x_norm = mid.mid_q_norm(x_t)
    phi_mid = mid.mid_to_corr(x_norm)
    phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)
    if step_idx == 0 or state.phi0_mid is None or state.m0_2ch_mid is None:
        assert prompt_mask is not None
        dtype = ss._autocast_compute_dtype(phi_mid_n)
        state.phi0_mid = phi_mid_n.to(dtype=dtype).reshape(B, 1, N, mid.c_mid).detach()
        state.m0_2ch_mid = ss._dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dtype).detach()
    cv = ss._anchor_cv_v2_step(mid.anchor_cv_mid, phi_mid_n, state.phi0_mid, state.m0_2ch_mid)
    feats: list[torch.Tensor] = [cv["dense"]]
    if mid.adj_corr_mid is not None:
        phi_prev = phi_mid_n if (step_idx == 0 or state.phi_prev_mid is None) else state.phi_prev_mid
        e_adj, adj_aux = ss._adj_corr_step(mid.adj_corr_mid, phi_prev, phi_mid_n)
        state.phi_prev_mid = phi_mid_n.detach()
        feats.extend([e_adj, adj_aux])
    mid_mask_logits = p_mid = conf = occ_logit_mid = fg_bg_margin = None
    if mid.mf_bank is not None:
        mf_out, state.mf_state = _phase7_mf_bank_step(
            mid.mf_bank, x_norm, phi_mid_n, prompt_mask, occ_stats_in_t, state.mf_state,
            step_idx=step_idx, recent_cap=mf_recent_cap, step_t=step_t,
        )
        feats.append(mf_out["dense"])
        mid_mask_logits = mf_out["mid_mask_logits"]
        p_mid = mf_out["p_mid"]
        conf = mf_out["conf"]
        occ_logit_mid = mf_out.get("conf_logits")
        fg_bg_margin = mf_out.get("fg_bg_margin")
    if p_mid is None:
        if step_idx == 0:
            assert prompt_mask is not None
            p_mid = ss._dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float().unsqueeze(1)
        else:
            p_mid = cv["p_warp"][..., 0].float()
    if conf is None:
        pw_max = cv["p_warp"][..., 1].float().amax(dim=(-2, -1)).clamp(0.0, 1.0)
        conf = torch.ones_like(pw_max) if step_idx == 0 else pw_max
    log_g = None
    if mid.motion_gate is not None:
        mot_feats, log_g, state.motion_state = ss._motion_gate_step(mid.motion_gate, p_mid, conf, state.motion_state, step_idx=step_idx)
        feats.append(mot_feats)
    mid_normed = mid.mid_out_norm(torch.cat(feats, dim=-1))
    delta_x = torch.tanh(mid.gamma_mid.to(dtype=x_t.dtype)) * mid.mid_proj_back(mid_normed)
    return {
        "delta_x": delta_x,
        "u_flow": cv["u_flow"],
        "occ_stats": cv["occ_stats"],
        "mid_mask_logits": mid_mask_logits,
        "log_g": log_g,
        "conf": conf,
        "occ_logit_mid": occ_logit_mid,
        "dist_margin": fg_bg_margin,
    }


def _phase7_hyena_step(
    mixer: Any,
    x_t: torch.Tensor,                  # [B, 1, Hp, Wp, C_in]
    state: _Phase7HyenaState,
    *,
    step_idx: int,
    max_hist: int,
    prompt_mask: torch.Tensor | None = None,
    use_nvsubq: bool = True,
) -> torch.Tensor:
    """`stateful_streaming_128m._hyena_step` + cached-`kf` owned CUDA 2D FFT on the spatial long conv."""
    if mixer.spatial_temporal_mode == "3d":
        return ss._hyena_step(mixer, x_t, state, step_idx=step_idx, max_hist=max_hist, prompt_mask=prompt_mask)
    B, _one, H, W, _C_in = x_t.shape
    C = mixer.d_model

    if step_idx == 0:
        state.cond_t0 = None if mixer.film_mode == "none" else mixer._resolve_conditioning(x_t, None, prompt_mask, None)
    cond = state.cond_t0

    q_proj = mixer.wq(x_t)
    k_proj = mixer.wk(x_t)
    v_proj = mixer.wv(x_t)
    if mixer.short_conv_mode == "none":
        q = q_proj.movedim(-1, 1).contiguous()
        k = k_proj.movedim(-1, 1).contiguous()
        v = v_proj.movedim(-1, 1).contiguous()
        qkv_dtype = q.dtype
    else:
        qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()
        if mixer.short_conv_mode == "spatial_2d":
            qkv = mixer.short_conv(qkv)
        elif mixer.short_conv_mode == "separable":
            s_cur = mixer.short_conv(qkv)
            kt_s = int(mixer.short_conv_t.kernel_size[0])
            if kt_s > 1:
                if state.short_hist is None:
                    state.short_hist = torch.zeros((B, 3 * C, kt_s - 1, H, W), device=s_cur.device, dtype=s_cur.dtype)
                win = torch.cat([state.short_hist, s_cur], dim=2)
                qkv = mixer.short_conv_t(win)
                state.short_hist = win[:, :, 1:].contiguous()
            else:
                qkv = mixer.short_conv_t(s_cur)
        elif mixer.short_conv_mode == "3d":
            kt_s = int(mixer.short_conv.kernel_size[0])
            if kt_s > 1:
                if state.short_hist is None:
                    state.short_hist = torch.zeros((B, 3 * C, kt_s - 1, H, W), device=qkv.device, dtype=qkv.dtype)
                win = torch.cat([state.short_hist, qkv], dim=2)
                qkv = mixer.short_conv(win)
                state.short_hist = win[:, :, 1:].contiguous()
            else:
                qkv = mixer.short_conv(qkv)
        else:
            raise ValueError(f"Unsupported short_conv_mode={mixer.short_conv_mode!r}")
        q, k, v = qkv.chunk(3, dim=1)
        qkv_dtype = qkv.dtype

    q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
    z_t = mixer._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), mixer.in_norm_w, mixer.rms_norm_eps).to(qkv_dtype)

    L_h = max(1, int(max_hist))
    if state.kern_t_exp is None:
        kern_blh, coords = mixer.kernel_gen((1, H, W), conditioning=cond, use_triton=False)
        kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=False).squeeze(2)  # [Bk, C_k, KH, KW]
        tile = nvsubq_streaming_tile(mixer, H, W, B, z_t.dtype, z_t.device) if use_nvsubq else None
        if tile is not None and int(kern_hw.shape[0]) == 1:
            state.kf_nvsubq = _nvsubq().nvsubq_build_eval_kf(
                kern_hw.contiguous(), mixer.shortcut, H - 1, W - 1, int(tile), z_t.dtype
            )
            state.nvsubq_on = True
            state.kern_hw_fft = None
        else:
            state.kern_hw_fft = torch.fft.rfft2(kern_hw.float(), s=(2 * H, 2 * W), dim=(2, 3)).contiguous()
            state.nvsubq_on = False
        kern_t = mixer.temporal_kernel(L_h, conditioning=cond, causal=True, out_dtype=torch.float32)
        if mixer.kernel_group_size > 1:
            kern_t = kern_t.repeat_interleave(mixer.kernel_group_size, dim=1)
        state.kern_t_exp = kern_t.contiguous()

    if state.nvsubq_on:
        assert state.kf_nvsubq is not None
        h_hw_t = _nvsubq().nvsubq_eval_fftconv2d_btchw(z_t.reshape(B, 1, C, H, W), state.kf_nvsubq)
        h_hw_t = h_hw_t.reshape(B, C, 1, H, W).to(z_t.dtype)
    else:
        fft_hw = (2 * H, 2 * W)
        fk = state.kern_hw_fft
        assert fk is not None
        if mixer.kernel_group_size > 1:
            fk = fk.repeat_interleave(mixer.kernel_group_size, dim=1)
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            fx = torch.fft.rfft2(z_t.float(), s=fft_hw, dim=(3, 4))
            h_full = torch.fft.irfft2(fx * fk.unsqueeze(2), s=fft_hw, dim=(3, 4))
            h_hw_t = (
                h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                + mixer.shortcut.float().view(1, C, 1, 1, 1) * z_t.float()
            ).to(z_t.dtype)

    if state.h_ring is None or L_h == 1:
        state.h_ring = h_hw_t
    else:
        state.h_ring = torch.cat([h_hw_t, state.h_ring[:, :, : L_h - 1]], dim=2).contiguous()
    cur_len = int(state.h_ring.shape[2])
    k_t_cur = state.kern_t_exp[:, :, :cur_len]
    with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
        h_conv_t = (state.h_ring.float() * k_t_cur[:, :, :, None, None]).sum(dim=2, keepdim=True)
        h_tot_t = (h_conv_t + mixer.temporal_kernel.shortcut_t.float().view(1, C, 1, 1, 1) * h_hw_t.float()).to(z_t.dtype)

    y_cf = mixer._rmsnorm_cf_pytorch(torch.sigmoid(v.float()) * h_tot_t.float(), mixer.out_norm_w, mixer.rms_norm_eps).to(z_t.dtype)
    y_blh = y_cf.movedim(1, -1).contiguous()
    return mixer.wo(y_blh) if mixer.wo is not None else y_blh


# =============================================================================
# 4. `Phase7OnlineStreamer`
# =============================================================================


@dataclass(frozen=True)
class Phase7StreamConfig(StatefulStreamConfig):
    """`StatefulStreamConfig` + Phase-7 bank / QM / FFT switches (base `eviction_policy` is unused)."""

    eviction_policy: Literal["fifo", "quality", "recent2"] = "fifo"
    kv_policy: Literal["two_timescale", "fifo", "recent_fifo", "quality", "spread"] = "two_timescale"
    num_key: int = 2
    """W28-P2 pinned keyframe slots `[0 .. num_key-1]` of the `M = k_mem - 2` dynamic bank."""
    quality_mode: Literal["fg_conf", "occ_fg_conf"] = "fg_conf"
    use_qm: bool = True
    """Run `model.qm_refiner` (K=2) on the last tap with the causal `online_state` carry (if mounted)."""
    qm_loop_k: int | None = None
    compile_qm: bool = False
    """`torch.compile(fullgraph=True)` the QM refiner call (T=1 static shapes; 2 graphs: t=0 seed / carried state)."""
    use_nvsubq_fft: bool = True
    validate_bank: bool = False
    """Test-only: assert the fill-phase physical-slot invariant (issues a host sync)."""
    cuda_graph: bool = False
    """Per-tick CUDA graph: after `graph_warmup` eager ticks (all rings / KV banks full -> every shape static) ONE
    tick is captured with all state in static buffers (in-graph copy-back) and every later `step()` is a single
    `graph.replay()`. Requires CUDA; outputs are cloned out of the graph pool. Capture happens under the caller's
    autocast / dtype context, which must stay the same for the life of the stream."""
    graph_warmup: int | None = None
    """Eager ticks before capture (default `max(k_mem, hyena_history, mf_recent_cap) + 2`)."""


@dataclass
class _Phase7StreamerState(_StreamerState):
    kv_banks: dict[int, TwoTimescaleKVBank] = field(default_factory=dict)
    qm_state: torch.Tensor | None = None                # [B, Q, D_q] causal online QM state
    qm_prompt: torch.Tensor | None = None               # [B, 1, H, W] fp32 (only read at t=0 seeding)
    prompt_area_t: torch.Tensor | None = None           # [B] fp32 input-res prompt area (device)
    last_q: torch.Tensor | None = None                  # [B] fp32 last committed frame quality
    step_t: torch.Tensor | None = None                  # [1] int64 device tick counter (== step_idx; graph-safe)


def phase7_frame_quality(
    mask_logits: torch.Tensor,           # [B, 1, 1, H, W]
    occ_logits: torch.Tensor | None,     # [B, 1, 1]
    *,
    mode: str = "fg_conf",
    prompt_area: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync `[B]` causal quality (`fg_conf` = mem_policy; `occ_fg_conf` = eval_vos_streaming semantics)."""
    B = int(mask_logits.shape[0])
    probs = torch.sigmoid(mask_logits.detach().float().reshape(B, mask_logits.shape[-2], mask_logits.shape[-1]))
    q = compute_fg_conf_quality(probs)
    if mode == "occ_fg_conf":
        if occ_logits is not None:
            q = q * torch.sigmoid(occ_logits.detach().float().reshape(B, -1)[:, 0].clamp(-40.0, 40.0))
        if prompt_area is not None:
            area = (probs >= 0.5).float().sum(dim=(-2, -1))
            bad = (prompt_area > 0) & ((area < 0.25 * prompt_area) | (area > 4.0 * prompt_area))
            q = torch.where(bad, torch.zeros_like(q), q)
    elif mode != "fg_conf":
        raise ValueError(f"Unsupported quality_mode {mode!r}")
    return q


def _state_leaf_paths(obj: Any, prefix: tuple = ()) -> list[tuple]:
    """Ordered paths to every tensor leaf reachable through dataclass fields / dict values / list items.

    Tuples (e.g. the cached-kf bundle, pinned prefix K/V) are treated as immutable constants and skipped."""
    out: list[tuple] = []
    if isinstance(obj, torch.Tensor):
        out.append(prefix)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            out.extend(_state_leaf_paths(getattr(obj, f.name), prefix + (("a", f.name),)))
    elif isinstance(obj, dict):
        for k in obj:
            out.extend(_state_leaf_paths(obj[k], prefix + (("k", k),)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_state_leaf_paths(v, prefix + (("i", i),)))
    return out


def _path_parent(root: Any, path: tuple) -> Any:
    obj = root
    for kind, key in path[:-1]:
        obj = getattr(obj, key) if kind == "a" else obj[key]
    return obj


def _path_get(root: Any, path: tuple) -> Any:
    kind, key = path[-1]
    par = _path_parent(root, path)
    return getattr(par, key) if kind == "a" else par[key]


def _path_set(root: Any, path: tuple, value: Any) -> None:
    kind, key = path[-1]
    par = _path_parent(root, path)
    if kind == "a":
        setattr(par, key, value)
    else:
        par[key] = value


def _state_tuple_ids(obj: Any, out: list[int] | None = None) -> list[int]:
    out = [] if out is None else out
    if isinstance(obj, tuple):
        out.append(id(obj))
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _state_tuple_ids(getattr(obj, f.name), out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _state_tuple_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _state_tuple_ids(v, out)
    return out


class Phase7OnlineStreamer(StatefulVOSStreamer):
    """O(1) 128M online streamer: two-timescale KV bank + QM K=2 online state + cached-kf CUDA FFT, 0 syncs."""

    def __init__(self, model: nn.Module, cfg: Phase7StreamConfig | None = None) -> None:
        cfg = cfg if cfg is not None else Phase7StreamConfig()
        if not isinstance(cfg, Phase7StreamConfig):
            raise TypeError("Phase7OnlineStreamer requires a Phase7StreamConfig")
        if cfg.kv_policy not in KV_POLICIES:
            raise ValueError(f"kv_policy must be one of {KV_POLICIES}, got {cfg.kv_policy!r}")
        if int(cfg.num_key) < 1:
            raise ValueError(f"num_key must be >= 1, got {cfg.num_key}")
        super().__init__(model, cfg)
        self.cfg: Phase7StreamConfig = cfg
        self._graph: Any = None
        self._graph_stream: Any = None
        self._graph_in: Any = None
        self._graph_out: dict[str, torch.Tensor] = {}
        qm = getattr(self.model, "qm_refiner", None)
        self._qm = qm if (cfg.use_qm and isinstance(qm, nn.Module)) else None
        self._qm_fn: Any = self._qm
        if self._qm is not None and cfg.compile_qm:
            from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import QM_INDUCTOR_OPTIONS

            self._qm_fn = torch.compile(self._qm, fullgraph=True, dynamic=False, options=dict(QM_INDUCTOR_OPTIONS))

    @property
    def cap_dyn(self) -> int:
        return max(0, int(self.cfg.k_mem) - 2)

    @torch.inference_mode()
    def _run_single_tick(
        self,
        frame_5d: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        state: _StreamerState,
        *,
        step_idx: int,
        frame_idx: int,
    ) -> dict[str, Any]:
        assert isinstance(state, _Phase7StreamerState)
        m = self.model
        alf = self._get_alf()
        B, _one, _C3, H, W = frame_5d.shape
        f_s2, f_s4, x_init, cv_in, prefix_t0 = self._encode_pre_trunk_single(frame_5d, prompt_mask, state, step_idx=step_idx)
        Hp, Wp, C_dim = int(x_init.shape[2]), int(x_init.shape[3]), int(x_init.shape[4])
        N_sp = Hp * Wp
        u_flow_s16 = cv_in["u_flow"]
        occ_stats_in = cv_in["occ_stats"]
        occ_stats_mid = mid_vis_gate = mid_occ_logit = mid_dist_margin = None

        x_sp = x_init.reshape(B, 1, N_sp, C_dim)
        alf_prev = state.alf_state if (alf is not None and step_idx > 0) else None
        if alf_prev is not None and alf_prev.dx_embed is not None:
            x_sp = x_sp + alf_prev.dx_embed.to(dtype=x_sp.dtype)

        taps: list[torch.Tensor] = []
        tap_set = set(m.tap_indices)
        n_blocks = len(m.blocks)
        v0_t: torch.Tensor | None = None
        slots_t: list[torch.Tensor] = []
        hyena_hist = self.cfg.eff_hyena_history
        mf_cap = self.cfg.eff_mf_recent_cap
        cap_dyn = self.cap_dyn

        for b_idx, blk in enumerate(m.blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            need_v0 = bool(m.use_value_resid and (b_idx == m.first_a_idx))
            if alf is not None and alf_prev is not None:
                h_mix_sp = alf.mix_single_frame_sublayer(2 * b_idx, x_sp, alf_prev.pv, alf_prev.ps, norm_weight=None)
            else:
                h_mix_sp = x_sp
            h_mix_5d = orig_blk.norm1(h_mix_sp.reshape(B, 1, Hp, Wp, C_dim))

            if blk_kind == "H":
                h_st = state.hyena_states.setdefault(b_idx, _Phase7HyenaState())
                f_mix_5d = _phase7_hyena_step(
                    orig_blk.mixer, h_mix_5d, h_st, step_idx=step_idx, max_hist=hyena_hist,
                    prompt_mask=prompt_mask, use_nvsubq=bool(self.cfg.use_nvsubq_fft),
                )
            elif blk_kind == "G":
                g_st = state.gdn2_states.setdefault(b_idx, _GDN2BlockState())
                pass_vis = mid_vis_gate if getattr(orig_blk, "_gdn2_accepts_vis", False) else None
                pass_occ = mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None
                pref_arg = orig_blk.norm1(prefix_t0) if (step_idx == 0 and prefix_t0 is not None) else None
                f_mix_5d = ss._gdn2_step(
                    orig_blk.mixer, h_mix_5d, g_st, step_idx=step_idx, occ_logit=pass_occ,
                    frame_vis=pass_vis, prefix_tokens=pref_arg,
                )
            elif blk_kind == "A":
                bank = state.kv_banks.setdefault(b_idx, TwoTimescaleKVBank(cap_dyn=cap_dyn))
                use_v0_here = bool(orig_blk.use_value_resid and v0_t is not None)
                pref_arg = orig_blk.norm1(prefix_t0) if (step_idx == 0 and prefix_t0 is not None) else None
                f_mix_5d, v_cap = _phase7_fa3d_step(
                    orig_blk.mixer, h_mix_5d, bank, step_idx=step_idx, asym_kv_mode=self.cfg.asym_kv_mode,
                    v0_resid_t=(v0_t if use_v0_here else None),
                    v_resid_lambda=(orig_blk.v_resid_logit if use_v0_here else None),
                    return_v_t=need_v0, prefix_tokens=pref_arg,
                )
                if need_v0 and v_cap is not None:
                    v0_t = v_cap
            else:
                raise NotImplementedError(f"Unsupported block kind {blk_kind!r} in Phase7OnlineStreamer")

            f_mix = f_mix_5d.reshape(B, 1, N_sp, C_dim)
            x_sp = x_sp + f_mix
            if alf is not None:
                slots_t.append(f_mix)
            raw_n2_eps = getattr(orig_blk.norm2, "eps", 1e-6)
            norm2_eps_f = 1e-6 if raw_n2_eps is None else float(raw_n2_eps)
            if alf is not None and alf_prev is not None:
                h_mlp_norm = alf.mix_single_frame_sublayer(
                    2 * b_idx + 1, x_sp, alf_prev.pv, alf_prev.ps, norm_weight=orig_blk.norm2.weight, norm_eps=norm2_eps_f
                )
            else:
                h_mlp_norm = orig_blk.norm2(x_sp)
            f_mlp = orig_blk.forward_mlp_delta_normed(h_mlp_norm.reshape(B, N_sp, C_dim)).reshape(B, 1, N_sp, C_dim)
            x_sp = x_sp + f_mlp
            if alf is not None:
                slots_t.append(f_mlp)

            if b_idx == m.mid_requery_idx and m.mid_corr_block is not None:
                x_5d = x_sp.reshape(B, 1, Hp, Wp, C_dim)
                mid_out = _phase7_mid_trunk_step(
                    m.mid_corr_block, x_5d, prompt_mask, occ_stats_in, state.mid_state,
                    step_idx=step_idx, mf_recent_cap=mf_cap, step_t=state.step_t,
                )
                x_5d = x_5d + mid_out["delta_x"]
                u_flow_s16 = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_vis_gate = mid_out.get("conf")
                mid_occ_logit = mid_out.get("occ_logit_mid")
                mid_dist_margin = mid_out.get("dist_margin")
                x_sp = x_5d.reshape(B, 1, N_sp, C_dim)
            if b_idx in tap_set:
                x_tap_5d = x_sp.reshape(B, 1, Hp, Wp, C_dim)
                taps.append(m.norm_f(x_tap_5d) if b_idx == n_blocks - 1 else x_tap_5d)

        if alf is not None:
            pv_next, ps_next, dx_next = alf.prepare_single_frame_state(slots_t, x_sp)
            state.alf_state = _ALFState(
                pv=pv_next.detach() if pv_next is not None else None,
                ps=ps_next.detach() if ps_next is not None else None,
                dx_embed=dx_next.detach() if dx_next is not None else None,
            )

        # Query/Mask K=2 refiner with causal `online_state` carry (seeded from the t=0 prompt)
        qm_coarse: torch.Tensor | None = None
        if self._qm is not None:
            qm_res = self._qm_fn(
                taps[-1], state.qm_prompt, online_state=state.qm_state, loop_k=self.cfg.qm_loop_k
            )
            taps[-1] = qm_res[0]
            qm_coarse = qm_res[1]
            state.qm_state = qm_res[2].detach().clone()  # clone: safe even if the QM region is CUDA-graphed

        occ_stats = torch.cat([occ_stats_in, occ_stats_mid], dim=-1) if occ_stats_mid is not None else occ_stats_in
        dec_out = ss._decoder_step(
            m.decoder, taps, f_s2, f_s4, (H, W), prompt_mask=prompt_mask, frame_rgb_t=frame_5d,
            u_flow_s16_t=u_flow_s16, occ_stats_t=occ_stats, mid_dist_margin_t=mid_dist_margin,
            dec_state=state.dec_state, step_idx=step_idx, ic2_dyn_decay=self.cfg.ic2_dyn_decay,
        )
        if qm_coarse is not None:
            dec_out["qm_coarse_logits"] = qm_coarse

        q_t = phase7_frame_quality(
            dec_out["mask_logits"], dec_out.get("occ_logits"), mode=self.cfg.quality_mode, prompt_area=state.prompt_area_t
        )
        if step_idx == 0:
            q_t = torch.ones_like(q_t)
        banks = list(state.kv_banks.values())
        if banks:
            plan = banks[0].plan_commit(
                q_t, cur_step=(state.step_t if state.step_t is not None else step_idx),
                policy=self.cfg.kv_policy, min_gap=int(self.cfg.mem_min_gap),
                num_key=int(self.cfg.num_key),
            )
            for bank in banks:  # identical metadata in every A block -> one shared plan per tick
                bank.apply_commit(plan, validate=bool(self.cfg.validate_bank))
        state.last_q = q_t
        first_bank = state.kv_banks.get(m.first_a_idx)
        state.step_idx = step_idx + 1
        if state.step_t is not None:
            state.step_t.add_(1)                          # in-place: captured by the per-tick CUDA graph
        dec_out["info"] = {
            "step_idx": int(step_idx),
            "frame_idx": int(frame_idx),
            "q_score": q_t,                                   # [B] device tensor (no host sync)
            "kv_slots_stored": (first_bank.stored_slots() if first_bank is not None else 0),
            "mem_steps": (first_bank.step if first_bank is not None else None),  # [B, M] device tensor
            "window_len": min(self.cfg.k_mem, step_idx + 1),
        }
        return dec_out

    @torch.inference_mode()
    def reset(self, prompt_frame: torch.Tensor, prompt_mask: torch.Tensor, *, prompt_frame_idx: int = 0) -> dict[str, Any]:
        """Reset ALL state and encode `t = 0` once (`0` host syncs; B > 1 has per-sample eviction)."""
        self.clear()
        frame_5d = self._normalize_frame_shape(prompt_frame)
        B, _one, _C3, H, W = frame_5d.shape
        pm_4d = self._normalize_prompt_shape(prompt_mask, B).to(device=frame_5d.device, dtype=torch.float32)
        p = int(self.model.config.patch_size)
        self._state = _Phase7StreamerState(
            batch_size=B, img_hw=(H, W), grid_hw=(H // p, W // p), prompt_area_in=0, step_idx=0,
            qm_prompt=pm_4d, prompt_area_t=(pm_4d[:, 0] > 0.5).float().sum(dim=(-2, -1)),
            step_t=torch.zeros((1,), device=frame_5d.device, dtype=torch.int64),
        )
        self._graph = None
        return self._run_single_tick(frame_5d, pm_4d, self._state, step_idx=0, frame_idx=int(prompt_frame_idx))

    @torch.inference_mode()
    def run_clip(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, T = int(frames.shape[0]), int(frames.shape[1])
        outs = [self.reset(frames[:, 0], prompt_mask, prompt_frame_idx=0)]
        for t in range(1, T):
            outs.append(self.step(frames[:, t], frame_idx=t))
        res = {
            "mask_logits": torch.cat([o["mask_logits"] for o in outs], dim=1),
            "occ_logits": torch.cat([o["occ_logits"] for o in outs], dim=1),
            "q_score": torch.stack([o["info"]["q_score"] for o in outs], dim=1),
        }
        if all("qm_coarse_logits" in o for o in outs):
            res["qm_coarse_logits"] = torch.cat([o["qm_coarse_logits"] for o in outs], dim=1)
        return res

    # ------------------------------------------------------------------------------------------------------------
    # Per-tick CUDA graph
    # ------------------------------------------------------------------------------------------------------------

    def clear(self) -> None:
        super().clear()
        self._graph = None
        self._graph_in = None                             # release the old graph's private pool immediately
        self._graph_out = {}

    @property
    def graph_warmup_ticks(self) -> int:
        if self.cfg.graph_warmup is not None:
            return max(2, int(self.cfg.graph_warmup))
        return max(int(self.cfg.k_mem), self.cfg.eff_hyena_history, self.cfg.eff_mf_recent_cap) + 2

    @property
    def graph_active(self) -> bool:
        return self._graph is not None

    @torch.inference_mode()
    def step(self, frame_t: torch.Tensor, *, frame_idx: int | None = None) -> dict[str, Any]:
        if self._state is None:
            raise RuntimeError("Phase7OnlineStreamer.reset(prompt_frame, prompt_mask) must be called before step()")
        frame_5d = self._normalize_frame_shape(frame_t)
        B, _one, _C3, H, W = frame_5d.shape
        if B != self._state.batch_size or (H, W) != self._state.img_hw:
            raise ValueError(f"Frame shape {(B, H, W)} != initialized {(self._state.batch_size, *self._state.img_hw)}")
        cur_step = self._state.step_idx
        f_idx = cur_step if frame_idx is None else int(frame_idx)
        if self._graph is not None and not (self.cfg.cuda_graph and frame_5d.is_cuda):
            # after capture the host-side mirrors (MF ring step ints, bank flags) are frozen at the capture tick
            raise RuntimeError("no eager ticks after CUDA-graph capture on the same stream; call reset() first")
        if not (self.cfg.cuda_graph and frame_5d.is_cuda):
            return self._run_single_tick(frame_5d, None, self._state, step_idx=cur_step, frame_idx=f_idx)
        warm = self.graph_warmup_ticks
        if self._graph is None:
            if cur_step < warm - 2:
                return self._run_single_tick(frame_5d, None, self._state, step_idx=cur_step, frame_idx=f_idx)
            if self._graph_stream is None:
                self._graph_stream = torch.cuda.Stream(device=frame_5d.device)
            gs = self._graph_stream
            gs.wait_stream(torch.cuda.current_stream(frame_5d.device))
            if cur_step < warm:
                # last 2 eager warm-up ticks run on the capture stream (lazy cuBLAS/cuDNN/cuFFT stream state)
                with torch.cuda.stream(gs):
                    out = self._run_single_tick(frame_5d, None, self._state, step_idx=cur_step, frame_idx=f_idx)
                torch.cuda.current_stream(frame_5d.device).wait_stream(gs)
                return out
            return self._graph_capture_and_run(frame_5d, f_idx)
        return self._graph_replay(frame_5d, f_idx)

    def _graph_capture_and_run(self, frame_5d: torch.Tensor, f_idx: int) -> dict[str, Any]:
        st = self._state
        assert st is not None
        if self._get_alf() is not None:
            raise NotImplementedError("cuda_graph=True is not supported with an active ALF slot carry")
        for blk in self.model.blocks:
            ob = getattr(blk, "_orig_mod", blk)
            if getattr(ob, "kind", "H") == "A" and bool(getattr(ob.mixer, "temporal_rope", False)):
                raise NotImplementedError("cuda_graph=True needs temporal_rope=False FA3D (host t_offset RoPE tables)")
        self._assert_steady_state_for_capture(st)
        paths = _state_leaf_paths(st)
        # 1. Move every state tensor into a fresh static buffer (dedupe shared tensors, e.g. the shared bank plan).
        statics: dict[int, torch.Tensor] = {}
        path_static: list[torch.Tensor] = []
        for pth in paths:
            t = _path_get(st, pth)
            if id(t) not in statics:
                statics[id(t)] = t.clone()
            path_static.append(statics[id(t)])
        for pth, sbuf in zip(paths, path_static):
            _path_set(st, pth, sbuf)
        tuples_before = _state_tuple_ids(st)
        static_ptrs = {sb.untyped_storage().data_ptr() for sb in path_static}
        static_in = frame_5d.clone()
        step_idx = int(st.step_idx)
        g = torch.cuda.CUDAGraph()
        gs = self._graph_stream
        gs.wait_stream(torch.cuda.current_stream(frame_5d.device))
        with torch.cuda.graph(g, stream=gs):
            out = self._run_single_tick(static_in, None, st, step_idx=step_idx, frame_idx=f_idx)
            paths_after = _state_leaf_paths(st)
            if paths_after != paths:
                raise RuntimeError("streamer state structure changed during the captured tick (not graph-safe)")
            # 2. In-graph copy-back: new state tensors -> static buffers (alias-safe: clone sources living in statics)
            pending: list[tuple[tuple, torch.Tensor, torch.Tensor]] = []
            done: set[int] = set()
            for pth, sbuf in zip(paths, path_static):
                nv = _path_get(st, pth)
                if nv is sbuf:
                    continue
                if not isinstance(nv, torch.Tensor) or nv.shape != sbuf.shape or nv.dtype != sbuf.dtype:
                    raise RuntimeError(f"state leaf {pth} changed shape/dtype/type inside the captured tick")
                if nv.untyped_storage().data_ptr() in static_ptrs:
                    nv = nv.clone()
                pending.append((pth, sbuf, nv))
            for pth, sbuf, nv in pending:
                if id(sbuf) not in done:
                    sbuf.copy_(nv)
                    done.add(id(sbuf))
            gout = {k: out[k] for k in ("mask_logits", "occ_logits", "qm_coarse_logits") if isinstance(out.get(k), torch.Tensor)}
            gout["q_score"] = out["info"]["q_score"]
        for pth, sbuf, _nv in pending:
            _path_set(st, pth, sbuf)
        if _state_tuple_ids(st) != tuples_before:
            raise RuntimeError("an immutable tuple in the streamer state was replaced inside the captured tick")
        torch.cuda.current_stream(frame_5d.device).wait_stream(gs)
        self._graph = g
        self._graph_in = static_in
        self._graph_out = gout
        g.replay()                                        # executes THIS tick (capture only recorded it)
        return self._graph_result(f_idx, step_idx)

    def _assert_steady_state_for_capture(self, st: Any) -> None:
        """Every ring / bank must be FULL (all host-baked slot indices & lengths constant for all future ticks)."""
        bad: list[str] = []
        for b_idx, bank in st.kv_banks.items():
            if bank.cap_dyn > 0 and not (bank.n_valid == bank.cap_dyn and bank.buf_k is not None):
                bad.append(f"kv_bank[{b_idx}] n_valid={bank.n_valid}/{bank.cap_dyn}")
        L_h = self.cfg.eff_hyena_history
        for b_idx, hs in st.hyena_states.items():
            ring = hs.h_ring if hs.h_ring is not None else hs.z_ring
            if ring is None or int(ring.shape[2]) != L_h:
                bad.append(f"hyena[{b_idx}] ring_len={None if ring is None else int(ring.shape[2])}/{L_h}")
        mf = getattr(st.mid_state, "mf_state", None)
        if mf is not None:
            need = max(0, self.cfg.eff_mf_recent_cap - 1)
            if len(mf.recent_ring) != need or any(int(e.step_idx) == 0 for e in mf.recent_ring):
                bad.append(f"mf recent_ring len={len(mf.recent_ring)}/{need}")
        if bad:
            raise RuntimeError(f"CUDA-graph capture before steady state (raise graph_warmup): {bad}")

    def _graph_replay(self, frame_5d: torch.Tensor, f_idx: int) -> dict[str, Any]:
        st = self._state
        assert st is not None and self._graph is not None
        step_idx = int(st.step_idx)
        self._graph_in.copy_(frame_5d)
        self._graph.replay()
        st.step_idx = step_idx + 1
        return self._graph_result(f_idx, step_idx)

    def _graph_result(self, f_idx: int, step_idx: int) -> dict[str, Any]:
        st = self._state
        assert st is not None
        res: dict[str, Any] = {k: v.clone() for k, v in self._graph_out.items() if k != "q_score"}
        first_bank = st.kv_banks.get(self.model.first_a_idx)
        res["info"] = {
            "step_idx": int(step_idx),
            "frame_idx": int(f_idx),
            "q_score": self._graph_out["q_score"].clone(),
            "kv_slots_stored": (first_bank.stored_slots() if first_bank is not None else 0),
            "mem_steps": (first_bank.step.clone() if first_bank is not None and first_bank.step is not None else None),
            "window_len": min(self.cfg.k_mem, step_idx + 1),
            "cuda_graph": True,
        }
        return res

    def state_breakdown(self) -> dict[str, int]:
        base = super().state_breakdown()
        st = self._state
        if st is None or not isinstance(st, _Phase7StreamerState):
            base.update({"qm": 0})
            return base
        b_kv = _tensor_nbytes(st.kv_banks)
        b_qm = _tensor_nbytes((st.qm_state, st.qm_prompt, st.prompt_area_t, st.last_q))
        base["fa3d_kv"] = int(base["fa3d_kv"]) + b_kv
        base["qm"] = b_qm
        base["total_bytes"] = int(base["total_bytes"]) + b_kv + b_qm
        return base


# =============================================================================
# 5. Student / teacher builders
# =============================================================================


def build_phase7_student_128m(
    device: torch.device | str = "cuda",
    *,
    img_size: int = 512,
    t_len: int = 8,
    with_qm: bool = True,
    qm_overrides: dict[str, Any] | None = None,
    extra_model_kwargs: dict[str, Any] | None = None,
    sm103_stack: str = "none",
    **builder_kwargs: Any,
) -> nn.Module:
    """Real Walnut `SlimB+IC2-128M` (`2H:2G:4A`, `causal_temporal=True`) + optional QM K=2 online refiner."""
    from gb300_speedup_lab.alf_128m.alf_module import build_slimb_ic2_128m
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
        make_walnut_h4k4_qm_k2_config,
        patch_walnut_h4k4_query_mask_k2,
    )

    stack = str(sm103_stack)
    if stack not in ("none", "bf16", "mxfp8", "nvfp4"):
        raise ValueError(f"sm103_stack must be none|bf16|mxfp8|nvfp4, got {stack!r}")
    emk = dict(extra_model_kwargs or {})
    if stack in ("mxfp8", "nvfp4"):
        emk.setdefault("use_fp8_sdpa", True)
    model = build_slimb_ic2_128m(
        img_size=img_size, t_len=t_len, causal_temporal=True, device=device,
        extra_model_kwargs=emk or None, **builder_kwargs,
    )
    if stack != "none":
        # Production 128M training stack (`bench_alf_power_sm103.apply_full_sm103_stack`): channels_last convs,
        # MXFP8/NVFP4 trunk (optional), sm103 loss/corr pack, Gluon GDN2 WY, fused resid/memset. Conv-head compile
        # is left to the harness (`apply_regional_compile(fullgraph=True)`).
        from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import apply_full_sm103_stack

        apply_full_sm103_stack(model, precision=stack, use_sm103_pack=True, use_compile_conv_heads=False)
    if with_qm:
        patch_walnut_h4k4_query_mask_k2(
            model, make_walnut_h4k4_qm_k2_config(**(qm_overrides or {})), iter1_aux=True, strict_pattern=False
        )
    return model


def build_phase7_teacher_400m_h4k4(device: torch.device | str = "cuda", *, img_size: int = 512, t_len: int = 8) -> nn.Module:
    """400M-active H4-K4 (`HHAAHHAA`, `corrgdn2_2h2g4a_..._gmoe_a_2048_l8`) teacher."""
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import WalnutH4K4Config, build_walnut_h4k4_model

    return build_walnut_h4k4_model(
        WalnutH4K4Config(img_size=img_size, t_len=t_len), device=torch.device(device),
        extra_kwargs={"layer_pattern": tuple("HHAAHHAA")},
    )


# =============================================================================
# 6. Zero-sync 400M -> 128M online distillation
# =============================================================================


@dataclass
class Phase7DistillConfig:
    kd_temperature: float = 2.0
    w_gt: float = 1.0
    w_kd_mask: float = 0.5
    w_kd_occ: float = 0.1
    w_kd_s4: float = 0.1
    w_feat: float = 0.25
    compile_kd: bool = True
    amp_dtype: torch.dtype = torch.bfloat16


class _FeatTap:
    """Decoder forward-PRE hook storing the final trunk tap `taps[-1]` (`[B, T, Hp, Wp, D]`).

    `CorrHyena4DV3` trunk paths (dense / SPRINT / AttnRes) do not all call the `norm_f` module (some fuse its
    weight into `readout_taps`), but EVERY path hands `taps` to the real `decoder` module (also under the G3 QM
    decoder bridge, where `taps[-1]` is the QM-refined top feature), so the decoder input is the robust tap.
    """

    _phase7_observer = True   # pure observer: safe to re-fire after a CUDA-graph replay (`_Phase7GraphedTeacher`)

    def __init__(self) -> None:
        self.value: torch.Tensor | None = None

    def __call__(self, _mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        taps = args[0] if args else kwargs["taps"]
        self.value = taps[-1]

    def install(self, model: nn.Module) -> Any:
        return _raw_corr(model).decoder.register_forward_pre_hook(self, with_kwargs=True)

    def pop(self) -> torch.Tensor:
        v = self.value
        self.value = None
        if v is None:
            raise RuntimeError("decoder feature tap is empty (did the forward skip the decoder?)")
        return v


def _raw_corr(model: nn.Module) -> nn.Module:
    m = model
    for _ in range(8):
        nxt = m._modules.get("module") if "module" in m._modules else m._modules.get("_orig_mod")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


# -------------------------------------------------------------------------------------------------------------
# G7: fast frozen-teacher inference stack (profiled by @teacher-fwd-opt, scratch `tmp_g7_teacher/fast_teacher.py`)
#   8x8x512 400M H4-K4 teacher fwd (no_grad, bf16 autocast): 99.9 ms -> 70.6 ms lossless (BF16; output diff at the
#   compiled-vs-eager noise floor) / 63.7 ms with `fp8=True` (MXFP8 trunk + shared-FFN; mask cos .9987). The
#   whole-forward CUDA graph removes ~65 ms of host enqueue (GPU-bound step => same GPU ms, no host stalls).
# -------------------------------------------------------------------------------------------------------------


def _clone_tree(obj: Any) -> Any:
    """Recursively clone tensors out of a CUDA-graph pool (dict / list / tuple containers)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):   # namedtuple
        return type(obj)(*(_clone_tree(v) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone_tree(v) for v in obj)
    return obj


class _Phase7GraphedTeacher(nn.Module):
    """Replays ONE CUDA graph of the frozen teacher forward per (shape, dtype, autocast) key.

    - `self.module` is the real model, so `_raw_corr(wrapper)` (and `_FeatTap.install`) resolve to the real decoder.
    - The decoder forward-pre-hooks never fire on replay, so after `replay()` we re-fire them with the captured
      (static, graph-pool) `taps` list; the last tap is cloned so a held `feat` survives the next replay.
    - Eager fallback whenever grad is enabled / non-CUDA input (never captures autograd state).
    - Only OBSERVER pre-hooks (`_phase7_observer = True`, e.g. `_FeatTap`) are re-fired; an arg-rewriting decoder
      bridge (G3 QM) on the teacher is rejected at construction.
    - The graphs bake parameter STORAGE: capture after the final teacher weights are in place (in-place
      `load_state_dict` is fine); call `clear_graphs()` after re-wrapping / `.to()` / re-precasting weights.
    """

    def __init__(self, model: nn.Module, n_warmup: int = 3) -> None:
        super().__init__()
        if getattr(model, "_g3_qm_installed", False) or "decoder" in model.__dict__:
            raise ValueError("_Phase7GraphedTeacher: teacher has a decoder bridge (e.g. G3 QM); re-fired taps would be wrong")
        self.module = model
        self.n_warmup = int(n_warmup)
        self._graphs: dict[tuple, tuple] = {}
        self._cap_taps: list[Any] | None = None
        self._own_hook = model.decoder.register_forward_pre_hook(self._grab_taps, with_kwargs=True)

    def _grab_taps(self, _m: nn.Module, args: tuple, kwargs: dict) -> None:
        self._cap_taps = list(args[0] if args else kwargs["taps"])

    def _fire_decoder_pre_hooks(self, taps: list) -> None:
        dec = self.module.decoder
        for hid, hook in list(dec._forward_pre_hooks.items()):
            if hook == self._grab_taps or not getattr(hook, "_phase7_observer", False):
                continue
            if hid in dec._forward_pre_hooks_with_kwargs:
                hook(dec, (taps,), {})
            else:
                hook(dec, (taps,))

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, return_aux: bool = False, **kw: Any) -> Any:
        if torch.is_grad_enabled() or (not frames.is_cuda) or return_aux or kw:
            return self.module(frames, prompt_mask, return_aux=return_aux, **kw)
        ac = torch.is_autocast_enabled("cuda")
        key = (tuple(frames.shape), frames.dtype, tuple(prompt_mask.shape), prompt_mask.dtype, frames.device,
               ac, torch.get_autocast_dtype("cuda") if ac else None, torch.is_inference_mode_enabled())
        ent = self._graphs.get(key)
        if ent is None:
            s_f, s_p = frames.clone(), prompt_mask.clone()
            side = torch.cuda.Stream(device=frames.device)
            side.wait_stream(torch.cuda.current_stream(frames.device))
            with torch.cuda.stream(side):
                for _ in range(self.n_warmup):   # Triton autotune / eval filter caches / lazy inits, outside capture
                    self.module(s_f, s_p, return_aux=False)
            torch.cuda.current_stream(frames.device).wait_stream(side)
            torch.cuda.synchronize(frames.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                out = self.module(s_f, s_p, return_aux=False)
            ent = (g, s_f, s_p, out, self._cap_taps)
            self._graphs[key] = ent
        g, s_f, s_p, out, taps = ent
        s_f.copy_(frames)
        s_p.copy_(prompt_mask)
        g.replay()
        if taps is not None:
            self._fire_decoder_pre_hooks([*taps[:-1], taps[-1].clone()])
        return _clone_tree(out)

    def clear_graphs(self) -> None:
        self._graphs.clear()


def prepare_fast_teacher(teacher: nn.Module, *, fp8: bool = False, cuda_graph: bool = True) -> nn.Module:
    """Frozen-teacher inference stack (eval + no_grad + bf16 autocast). Returns the module to hand to
    `Phase7FrozenTeacher`. MUTATES `teacher` IN PLACE (stack patches, router z-loss off, compile): pass a dedicated
    teacher instance only, never one that is also trained or evaluated elsewhere. `fp8=False` keeps every GEMM in BF16 (output == compiled-vs-eager noise level)."""
    import dataclasses

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab.fp8_nvfp4_grouped_mm_sm103 import (
        ScaledGroupedMoEConfig, patch_gmoe_scaled_grouped_mm)
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig, apply_walnut_h4k4_dense_trunk_stack)
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    raw = teacher
    raw.requires_grad_(False)
    raw.eval()
    # 1. channels_last convs + lossless stem/decoder/corr/Hyena bundles (#1340, S16-S19, 5b, Gluon v2) [+ MXFP8 trunk].
    #    NVFP4 MLP/QKV, FA3D FP8 SDPA and Gluon-Opt2 h_pre are training-gated (`.training`) -> off in eval anyway.
    apply_walnut_h4k4_dense_trunk_stack(raw, H4K4DenseTrunkStackConfig(
        enable_mxfp8_trunk=fp8, enable_wave13_tma_mxfp8=fp8,
        enable_nvfp4_mlp_dense=False, enable_nvfp4_qkv=False, enable_fa3d_fp8_sdpa=False, enable_gluon_opt2_hpre=False,
        enable_regional_compile=False, enable_vos_loss_gen9_v2=False, enable_opt_wave6=False))
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256, grad_dtype="e4m3fn", fp8_eval=True)
    for m in list(raw.modules()):
        if fp8 and isinstance(m, FP8Linear):
            m.fp8_cfg = dataclasses.replace(m.fp8_cfg, fp8_eval=True)    # FP8Linear falls back to BF16 in eval otherwise
        if isinstance(m, VideoGroupedMoE):
            m.router_z_loss_coef = 0.0                                   # aux-only (teacher drops aux): skip the LSE
            if fp8:                                                      # shared SwiGLU FFN -> MXFP8 (proj/merge stay BF16)
                for attr in ("fc1", "fc2"):
                    lin = getattr(m.shared, attr)
                    if isinstance(lin, nn.Linear) and not isinstance(lin, FP8Linear):
                        setattr(m.shared, attr, FP8Linear.from_linear(lin, fp8_cfg))
    # 2. Routed experts: BF16 2-CTA `F.grouped_mm` path (bit-identical to the Triton grouped default, faster).
    patch_gmoe_scaled_grouped_mm(raw, ScaledGroupedMoEConfig(recipe="bf16", fp8_eval=True))
    # 3. Regional compile (stem / decoder / corr / mid_corr) + compile each GMoE FFN (fuses shared SwiGLU/glue).
    apply_regional_compile(raw, None, mode="default", dynamic=False, fullgraph=True,
                           compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    for blk in raw.blocks:
        if isinstance(blk.mlp, VideoGroupedMoE):
            blk.mlp.compile(mode="default", dynamic=False, fullgraph=False)
    # 4. One CUDA graph for the whole forward (host enqueue ~65 ms -> ~0.1 ms).
    return _Phase7GraphedTeacher(raw) if cuda_graph else raw


class Phase7FrozenTeacher(nn.Module):
    """Frozen teacher: `eval()` forever, `requires_grad_(False)`, `torch.no_grad()` forward + final-tap features."""

    def __init__(self, teacher: nn.Module) -> None:
        super().__init__()
        self.teacher = teacher
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self._tap = _FeatTap()
        self._hook = self._tap.install(teacher)

    def train(self, mode: bool = True) -> "Phase7FrozenTeacher":  # teacher never leaves eval
        super().train(False)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.teacher(frames, prompt_mask, return_aux=False)
        res = {
            "mask_logits": out["mask_logits"].detach(),
            "occ_logits": out["occ_logits"].detach(),
            "feat": self._tap.pop().detach(),
        }
        if isinstance(out.get("pass1_mask_logits_s4"), torch.Tensor):
            res["pass1_mask_logits_s4"] = out["pass1_mask_logits_s4"].detach()
        return res


class Phase7DistillStudent(nn.Module):
    """DDP unit: 128M student + `D_s -> D_t` feature projection (`out["phase7_feat"]`).

    `detach_outputs`: returned tensors whose graph the loss never back-propagates into. With the Walnut criterion
    the uncertainty loss is OFF (`VOSLossQ4Gen20D._enable_unc == False`), so `unc_head` gets `grad=None` even in
    eager; but DDP's static-graph first iteration marks every param reachable from an OUTPUT as "used", so a
    returned-but-unused graph makes the reducer wait forever ("Expected to have finished reduction in the prior
    iteration"). Detaching the returned view is then numerically identical and lets DDP classify `unc_head` as
    unused. `build_phase7_distill_harness` passes `()` when `_enable_unc` is True (unc_head keeps training).
    NOTE: `_enable_unc` is latched at harness build time; if a recipe enables the uncertainty loss LATER
    (`set_unc_weight(...)` / per-call `unc_weight > 0`), rebuild the harness (or pass `detach_outputs=()`).
    """

    def __init__(self, student: nn.Module, d_teacher: int, *, detach_outputs: Sequence[str] = ("unc_logits",)) -> None:
        super().__init__()
        self.student = student
        raw = _raw_corr(student)
        d_s = int(raw.config.d_model)
        self.feat_proj = nn.Linear(d_s, int(d_teacher), bias=False, device=next(student.parameters()).device)
        nn.init.normal_(self.feat_proj.weight, std=d_s ** -0.5)
        self.detach_outputs = tuple(detach_outputs)
        self._tap = _FeatTap()
        self._hook = self._tap.install(student)

    def forward(
        self, frames: torch.Tensor, prompt_mask: torch.Tensor, qm_prompt_ignore: torch.Tensor | None = None
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"return_aux": True}
        if qm_prompt_ignore is not None:  # G10: unknown_void prompt pixels never seed QM queries
            kw["qm_prompt_ignore"] = qm_prompt_ignore
        out = dict(self.student(frames, prompt_mask, **kw))
        for k in self.detach_outputs:
            if isinstance(out.get(k), torch.Tensor):
                out[k] = out[k].detach()
        out["phase7_feat"] = self.feat_proj(self._tap.pop())
        return out


def _bern_kl(z_s: torch.Tensor, z_t: torch.Tensor, inv_tau: torch.Tensor) -> torch.Tensor:
    """`tau^2 * mean KL(Bern(sigmoid(z_t / tau)) || Bern(sigmoid(z_s / tau)))` (FP32, 0 at `z_s == z_t`)."""
    zs = z_s.float() * inv_tau
    zt = z_t.float() * inv_tau
    pt = torch.sigmoid(zt)
    # BCEwl(z, p) = softplus(z) - p*z  =>  KL = softplus(zs) - softplus(zt) - pt*(zs - zt)   (exact, fewer ops/regs)
    kl = F.softplus(zs) - F.softplus(zt) - pt * (zs - zt)
    return kl.mean() / (inv_tau * inv_tau)


def phase7_kd_terms(
    s_mask: torch.Tensor,
    t_mask: torch.Tensor,
    s_occ: torch.Tensor,
    t_occ: torch.Tensor,
    s_s4: torch.Tensor,
    t_s4: torch.Tensor,
    s_feat: torch.Tensor,                # [B, T, Hp, Wp, D_t] projected student
    t_feat: torch.Tensor,                # [B, T, Hp', Wp', D_t] teacher
    w: torch.Tensor,                     # [5] fp32 (w_kd_mask, w_kd_occ, w_kd_s4, w_feat, 1/tau) 0-D-buffer style
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor KD head (fullgraph-compilable): returns `(weighted_sum, terms[4])`."""
    inv_tau = w[4]
    kd_mask = _bern_kl(s_mask, t_mask, inv_tau)
    kd_occ = _bern_kl(s_occ, t_occ, inv_tau)
    kd_s4 = _bern_kl(s_s4, t_s4, inv_tau)
    sf = s_feat.float()
    tf = t_feat.float()
    if sf.shape[2:4] != tf.shape[2:4]:
        B, T, Hs, Ws, D = sf.shape
        tf = F.interpolate(
            tf.reshape(B * T, tf.shape[2], tf.shape[3], D).permute(0, 3, 1, 2), size=(Hs, Ws),
            mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1).reshape(B, T, Hs, Ws, D)
    feat = 1.0 - F.cosine_similarity(sf, tf, dim=-1, eps=1e-6).mean()
    terms = torch.stack([kd_mask, kd_occ, kd_s4, feat])
    return (terms * w[:4]).sum(), terms.detach()


def _bern_kl_frames(z_s: torch.Tensor, z_t: torch.Tensor, inv_tau: torch.Tensor, fv: torch.Tensor) -> torch.Tensor:
    """`_bern_kl` averaged over VALID frames only (`fv [B, T]` in {0, 1}); void frames are removed with `where`."""
    zs = z_s.float() * inv_tau
    zt = z_t.float() * inv_tau
    m = (fv.reshape(fv.shape[0], fv.shape[1], *([1] * (zs.dim() - 2))) > 0.5).expand_as(zs)
    zs = torch.where(m, zs, torch.zeros_like(zs))
    zt = torch.where(m, zt, torch.zeros_like(zt))
    pt = torch.sigmoid(zt)
    kl = torch.where(m, F.softplus(zs) - F.softplus(zt) - pt * (zs - zt), torch.zeros_like(zs))
    return kl.sum() / m.float().sum().clamp_min(1.0) / (inv_tau * inv_tau)


def _kd_valid_mask(z: torch.Tensor, fv_b: torch.Tensor, ign_v: torch.Tensor | None) -> torch.Tensor:
    """Bool validity of every element of a `[B, T, ...]` KD tensor: valid frame AND (for spatial tensors) no void
    pixel in the element's footprint (`ign_v [B, T, H, W]` bool, max-pooled to the tensor's grid)."""
    B, T = int(z.shape[0]), int(z.shape[1])
    m = fv_b.reshape(B, T, *([1] * (z.dim() - 2)))
    if ign_v is not None and z.dim() >= 4 and int(z.shape[-1]) > 1 and int(z.shape[-2]) > 1:
        Hz, Wz = int(z.shape[-2]), int(z.shape[-1])
        iv = ign_v
        if tuple(iv.shape[-2:]) != (Hz, Wz):
            iv = F.adaptive_max_pool2d(iv.float().reshape(B * T, 1, iv.shape[-2], iv.shape[-1]), (Hz, Wz)).reshape(B, T, Hz, Wz) > 0.5
        m = m & ~iv.reshape(B, T, *([1] * (z.dim() - 4)), Hz, Wz)
    return m.expand_as(z)


def _kd_kl_parts(z_s: torch.Tensor, z_t: torch.Tensor, inv_tau: torch.Tensor, m: torch.Tensor,
                 lane_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sum_b w_b sum_valid KL, sum_b w_b n_valid_b)` with void / non-finite elements removed via `where`."""
    zs = z_s.float() * inv_tau
    zt = z_t.float() * inv_tau
    m = m & torch.isfinite(zs) & torch.isfinite(zt)
    zs = torch.where(m, zs, torch.zeros_like(zs))
    zt = torch.where(m, zt, torch.zeros_like(zt))
    pt = torch.sigmoid(zt)
    kl = torch.where(m, F.softplus(zs) - F.softplus(zt) - pt * (zs - zt), torch.zeros_like(zs))
    B = int(zs.shape[0])
    num = (lane_w * kl.reshape(B, -1).sum(dim=1)).sum()
    den = (lane_w * m.reshape(B, -1).float().sum(dim=1)).sum()
    return num, den


def phase7_kd_terms_masked_parts(
    s_mask: torch.Tensor,
    t_mask: torch.Tensor,
    s_occ: torch.Tensor,
    t_occ: torch.Tensor,
    s_s4: torch.Tensor,
    t_s4: torch.Tensor,
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
    w: torch.Tensor,
    frame_valid: torch.Tensor | None,           # [B, T] (1 = known frame, 0 / NaN = unknown_void frame) or None
    ignore_pixel_mask: torch.Tensor | None = None,   # [B, T, H, W] (or [B, T, 1, H, W]); > 0.5 or non-finite = void
    sample_weights: torch.Tensor | None = None,      # [B] (negative / non-finite -> 0)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor (fullgraph-compilable) LOCAL `(nums[4], dens[4])` of the masked KD terms (mask, occ, s4 Bernoulli
    KL at tau and the feature cosine): `num_k = sum_b w_b sum_{valid elems} term`, `den_k = sum_b w_b n_valid_b`.
    Validity = valid frame AND no void pixel in the element's footprint AND finite student / teacher values."""
    inv_tau = w[4]
    B, T = int(s_mask.shape[0]), int(s_mask.shape[1])
    if frame_valid is None:
        fv_b = torch.ones((B, T), dtype=torch.bool, device=s_mask.device)
    else:
        fv = frame_valid.to(device=s_mask.device, dtype=torch.float32).reshape(B, T)
        fv_b = torch.isfinite(fv) & (fv > 0.5)
    ign_v = None
    if ignore_pixel_mask is not None:
        ig = ignore_pixel_mask.to(device=s_mask.device).float()
        bad = (~torch.isfinite(ig)) | (ig > 0.5)                     # NaN-safe: a NaN ignore entry is void
        if bad.dim() == 5:
            bad = bad.any(dim=2)
        ign_v = bad.reshape(B, T, bad.shape[-2], bad.shape[-1])
    if sample_weights is None:
        lane_w = torch.ones((B,), dtype=torch.float32, device=s_mask.device)
    else:
        sw = sample_weights.to(device=s_mask.device, dtype=torch.float32).reshape(B)
        lane_w = torch.where(torch.isfinite(sw), sw, torch.zeros_like(sw)).clamp_min(0.0)
    nums, dens = [], []
    for zs, zt in ((s_mask, t_mask), (s_occ, t_occ), (s_s4, t_s4)):
        n_, d_ = _kd_kl_parts(zs, zt, inv_tau, _kd_valid_mask(zs, fv_b, ign_v), lane_w)
        nums.append(n_ / (inv_tau * inv_tau))
        dens.append(d_)
    sf = s_feat.float()
    tf = t_feat.float()
    if sf.shape[2:4] != tf.shape[2:4]:
        Bf, Tf, Hs, Ws, D = sf.shape
        tf = F.interpolate(
            tf.reshape(Bf * Tf, tf.shape[2], tf.shape[3], D).permute(0, 3, 1, 2), size=(Hs, Ws),
            mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1).reshape(Bf, Tf, Hs, Ws, D)
    mf = _kd_valid_mask(sf[..., 0].unsqueeze(2), fv_b, ign_v).squeeze(2)          # [B, T, Hs, Ws]
    mf = mf & torch.isfinite(sf).all(dim=-1) & torch.isfinite(tf).all(dim=-1)
    cos = F.cosine_similarity(torch.where(mf.unsqueeze(-1), sf, torch.ones_like(sf)),
                              torch.where(mf.unsqueeze(-1), tf, torch.ones_like(tf)), dim=-1, eps=1e-6)
    nums.append((lane_w * torch.where(mf, 1.0 - cos, torch.zeros_like(cos)).reshape(B, -1).sum(dim=1)).sum())
    dens.append((lane_w * mf.reshape(B, -1).float().sum(dim=1)).sum())
    return torch.stack(nums), torch.stack(dens).detach()


def phase7_kd_global_denoms(dens: torch.Tensor, *, sync_ddp_denoms: bool = True, ddp_group: Any = None,
                            ddp_denoms_override: torch.Tensor | None = None,
                            ddp_world_size_override: int = 0) -> torch.Tensor:
    """Per-rank effective denominators `D_global / world_size` (ONE detached `all_reduce(SUM)` under DDP with
    world_size > 1 and grad mode; identity otherwise), so DDP's gradient averaging yields the exact global-batch mean
    -- uneven valid counts across ranks give the same result as one rank holding the concatenated batch."""
    # The `>= 1` clamp is applied to the GLOBAL denominator BEFORE the `/ world_size` (bug-hunter #2655): clamping
    # after the division would scale the DDP gradient by D/ws whenever 0 < D_global < world_size.
    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        d = ddp_denoms_override.detach().to(device=dens.device, dtype=torch.float32)
        return d.clamp_min(1.0) / float(ddp_world_size_override)
    if (sync_ddp_denoms and torch.is_grad_enabled() and torch.distributed.is_available()
            and torch.distributed.is_initialized()):
        ws = torch.distributed.get_world_size(ddp_group)
        if ws > 1:
            d = dens.detach().clone()
            torch.distributed.all_reduce(d, op=torch.distributed.ReduceOp.SUM, group=ddp_group)
            return d.clamp_min(1.0) / float(ws)
    return dens.clamp_min(1.0)


def phase7_kd_finalize(nums: torch.Tensor, dens_eff: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`dens_eff` from `phase7_kd_global_denoms` (already clamped to `>= 1` globally, then divided by world size)."""
    terms = nums / dens_eff
    return (terms * w[:4]).sum(), terms.detach()


def phase7_kd_terms_masked(
    s_mask: torch.Tensor,
    t_mask: torch.Tensor,
    s_occ: torch.Tensor,
    t_occ: torch.Tensor,
    s_s4: torch.Tensor,
    t_s4: torch.Tensor,
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
    w: torch.Tensor,
    frame_valid: torch.Tensor | None,    # [B, T] (1 = labelled / known frame, 0 = unknown_void frame)
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    *,
    sync_ddp_denoms: bool = True,
    ddp_group: Any = None,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`phase7_kd_terms` restricted to valid elements with batch-GLOBAL (DDP-synced) denominators (G17).

    G10 unknown_void isolation (void frames / lanes contribute 0 to every KD numerator AND denominator; an all-void
    batch gives exactly 0) + G17: void pixels (`ignore_pixel_mask`, NaN-safe), per-lane `sample_weights` (clamped
    >= 0), non-finite student / teacher elements removed with `where`, and DDP-global denominators (one detached
    all_reduce under grad mode, like `compute_qm_mask_loss_isolated`; every rank must call it in training steps).
    For a fused training step compile `phase7_kd_terms_masked_parts` and call the two helpers outside the graph."""
    nums, dens = phase7_kd_terms_masked_parts(s_mask, t_mask, s_occ, t_occ, s_s4, t_s4, s_feat, t_feat, w, frame_valid,
                                              ignore_pixel_mask, sample_weights)
    dens_eff = phase7_kd_global_denoms(dens, sync_ddp_denoms=sync_ddp_denoms, ddp_group=ddp_group,
                                       ddp_denoms_override=ddp_denoms_override,
                                       ddp_world_size_override=ddp_world_size_override)
    return phase7_kd_finalize(nums, dens_eff, w)


def sanitize_void_masks(
    targets: torch.Tensor,
    ignore_pixel_mask: torch.Tensor | None,
    valid_frame_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """G17 NaN-safe unknown_void canonicalisation (pure tensor ops, 0 host syncs) for the masked training path.

    Returns `(ignore_pixel_mask [B,T,H,W] fp32 in {0,1}, valid_frame_mask [B,T] fp32 in {0,1} | None,
    sample_weights [B] fp32 >= 0 | None, targets with every void label zeroed)`:
      * a pixel is void iff its ignore entry is non-finite or `> 0.5`, OR its target is non-finite / `> 1.5`
        (`void_255`) / `< -0.5` (negative ignore labels) on any channel -- `NaN > 0.5` is False, so the raw
        comparison used to treat NaN-marked pixels as valid;
      * a frame is valid iff its `valid_frame_mask` entry is finite and `> 0.5` (`NaN <= 0.5` is False too);
      * non-finite / negative sample weights become 0.
    The ignore mask is always materialised here (target-derived void pixels need it even when only a frame mask or
    weights were given), so every downstream loss sees one consistent void set."""
    B, T = int(targets.shape[0]), int(targets.shape[1])
    H, W = int(targets.shape[-2]), int(targets.shape[-1])
    tg = targets.float()
    tvoid = (~torch.isfinite(tg)) | (tg > 1.5) | (tg < -0.5)
    tvoid_px = tvoid.reshape(B, T, -1, H, W).any(dim=2)
    if ignore_pixel_mask is not None:
        ig = ignore_pixel_mask.to(device=targets.device).float()
        bad = (~torch.isfinite(ig)) | (ig > 0.5)
        if bad.dim() == 5:
            bad = bad.any(dim=2)
        ign_px = bad.reshape(B, T, H, W) | tvoid_px
    else:
        ign_px = tvoid_px
    vf_ok = None
    if valid_frame_mask is not None:
        vf = valid_frame_mask.to(device=targets.device).float().reshape(B, T)
        vf_ok = torch.isfinite(vf) & (vf > 0.5)
    void = ign_px.reshape(B, T, *([1] * (targets.dim() - 4)), H, W).expand(targets.shape)
    if vf_ok is not None:
        void = void | (~vf_ok).reshape(B, T, *([1] * (targets.dim() - 2)))
    targets = torch.where(void, torch.zeros_like(targets), targets)
    sw = None
    if sample_weights is not None:
        s_ = sample_weights.to(device=targets.device).float().reshape(B)
        sw = torch.where(torch.isfinite(s_), s_, torch.zeros_like(s_)).clamp_min(0.0)
    return ign_px.float(), (vf_ok.float() if vf_ok is not None else None), sw, targets


class Phase7DistillHarness:
    """One zero-sync online-distillation step: frozen teacher -> student (DDP static_graph) -> GT + KD loss."""

    def __init__(
        self,
        student: nn.Module,                  # Phase7DistillStudent or DDP(Phase7DistillStudent)
        teacher: Phase7FrozenTeacher,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        cfg: Phase7DistillConfig | None = None,
        zclip: Any | None = None,
        device: torch.device | str = "cuda",
        post_step_hooks: Sequence[Any] = (),
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.criterion = criterion
        self.optimizer = optimizer
        self.cfg = cfg if cfg is not None else Phase7DistillConfig()
        self.zclip = zclip
        self.device = torch.device(device)
        self.post_step_hooks = list(post_step_hooks)
        self._crit_takes_qm = hasattr(criterion, "iter1_weight") and hasattr(criterion, "coarse_weight")
        c = self.cfg
        # Annealable weights live in ONE device buffer -> changing them never recompiles the KD region.
        self.kd_weights = torch.tensor(
            [c.w_kd_mask, c.w_kd_occ, c.w_kd_s4, c.w_feat, 1.0 / float(c.kd_temperature)],
            device=self.device, dtype=torch.float32,
        )
        self.kd_fn = torch.compile(phase7_kd_terms, fullgraph=True, dynamic=False) if c.compile_kd else phase7_kd_terms
        self._kd_fn_masked: Any = None  # lazily compiled on the first step that passes `valid_frame_mask`

    def set_kd_weights(self, **kw: float) -> None:
        names = ("w_kd_mask", "w_kd_occ", "w_kd_s4", "w_feat")
        with torch.no_grad():
            for i, n in enumerate(names):
                if n in kw:
                    self.kd_weights[i].fill_(float(kw[n]))
            if "kd_temperature" in kw:
                self.kd_weights[4].fill_(1.0 / float(kw["kd_temperature"]))

    def _params(self) -> list[nn.Parameter]:
        return [p for p in self.student.parameters() if p.requires_grad]

    def step(self, frames: torch.Tensor, prompt_mask: torch.Tensor, targets: torch.Tensor, **masks: Any) -> dict[str, torch.Tensor]:
        """Fwd + bwd + clip + opt step; returns DETACHED device tensors only (no `.item()`)."""
        logs = self.forward_backward(frames, prompt_mask, targets, **masks)
        self.clip_and_step()
        return logs

    def forward_backward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_pixel_mask: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Teacher fwd (no_grad) + student fwd + GT/KD loss + bwd + zclip: `0` host syncs (harness-owned code).

        G10 unknown_void isolation (all optional; absent => the original step bit-for-bit):
        `ignore_pixel_mask [B, T, H, W]` / `valid_frame_mask [B, T]` / `sample_weights [B]` go to the GT criterion
        (main loss + isolated QM aux with global denominators); frame 0's ignore mask keeps void prompt pixels out
        of the student's QM query seeding; `valid_frame_mask` restricts every KD term to known frames.
        """
        self.optimizer.zero_grad(set_to_none=True)
        masked = ignore_pixel_mask is not None or valid_frame_mask is not None or sample_weights is not None
        if masked:
            ignore_pixel_mask, valid_frame_mask, sample_weights, targets = sanitize_void_masks(
                targets, ignore_pixel_mask, valid_frame_mask, sample_weights)
        crit_masks = {k: v for k, v in (("ignore_pixel_mask", ignore_pixel_mask), ("valid_frame_mask", valid_frame_mask),
                                        ("sample_weights", sample_weights)) if v is not None}
        with torch.amp.autocast("cuda", dtype=self.cfg.amp_dtype, enabled=self.device.type == "cuda"):
            t_out = self.teacher(frames, prompt_mask)
            if ignore_pixel_mask is not None:
                ign0 = ignore_pixel_mask[:, 0] if ignore_pixel_mask.dim() == 4 else ignore_pixel_mask[:, 0, 0]
                s_out = self.student(frames, prompt_mask, ign0.reshape(prompt_mask.shape))
            else:
                s_out = self.student(frames, prompt_mask)
            loss_gt, _ = self.criterion(
                s_out["mask_logits"], targets,
                occ_logits=s_out.get("occ_logits"), aux_mask_logits=s_out.get("aux_mask_logits"),
                corr_aux_dict=s_out.get("corr_aux"), pass1_mask_logits_s4=s_out.get("pass1_mask_logits_s4"),
                unc_logits=s_out.get("unc_logits"),
                **(
                    {k: s_out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1") if isinstance(s_out.get(k), torch.Tensor)}
                    if self._crit_takes_qm
                    else {}
                ),
                return_metrics=False,
                **crit_masks,
            )
            s_s4 = s_out.get("pass1_mask_logits_s4")
            t_s4 = t_out.get("pass1_mask_logits_s4")
            if not (isinstance(s_s4, torch.Tensor) and isinstance(t_s4, torch.Tensor) and s_s4.shape == t_s4.shape):
                s_s4 = s_out["occ_logits"]
                t_s4 = s_out["occ_logits"].detach()     # KL(x || x) == 0 exactly: inert s4 term
            if not masked:
                kd_sum, kd_terms = self.kd_fn(
                    s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                    s_s4, t_s4, s_out["phase7_feat"], t_out["feat"], self.kd_weights,
                )
            else:
                kd_sum, kd_terms = self.kd_masked(
                    s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                    s_s4, t_s4, s_out["phase7_feat"], t_out["feat"],
                    valid_frame_mask.reshape(frames.shape[0], frames.shape[1]) if valid_frame_mask is not None else None,
                    ignore_pixel_mask, sample_weights,
                )
            loss = float(self.cfg.w_gt) * loss_gt.float() + kd_sum
        loss.backward()
        logs = {"loss": loss.detach(), "loss_gt": loss_gt.detach().float(), "kd_terms": kd_terms}
        if self.zclip is not None:
            self.zclip.clip(self._params())
            cs = getattr(self.zclip, "clip_scale", None)
            if isinstance(cs, torch.Tensor):
                logs["clip_scale"] = cs.detach().clone()   # 0.0 => non-finite grads were guarded (step skipped)
        return logs

    def kd_masked(self, s_mask: torch.Tensor, t_mask: torch.Tensor, s_occ: torch.Tensor, t_occ: torch.Tensor,
                  s_s4: torch.Tensor, t_s4: torch.Tensor, s_feat: torch.Tensor, t_feat: torch.Tensor,
                  frame_valid: torch.Tensor | None, ignore_pixel_mask: torch.Tensor | None,
                  sample_weights: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked KD with batch-global denominators: the pure-tensor parts run as one fullgraph region
        (`compile_kd`), the detached DDP denominator `all_reduce` (world_size > 1) and the division run outside it."""
        if self._kd_fn_masked is None:
            self._kd_fn_masked = (torch.compile(phase7_kd_terms_masked_parts, fullgraph=True, dynamic=False)
                                  if self.cfg.compile_kd else phase7_kd_terms_masked_parts)
        nums, dens = self._kd_fn_masked(s_mask, t_mask, s_occ, t_occ, s_s4, t_s4, s_feat, t_feat, self.kd_weights,
                                        frame_valid, ignore_pixel_mask, sample_weights)
        return phase7_kd_finalize(nums, phase7_kd_global_denoms(dens), self.kd_weights)

    def clip_and_step(self) -> None:
        """Optimizer step (+ post-step hooks).  NOTE: the production Walnut `okls` matrix optimizer
        (`b300_400m_scratch/.../optimizers/okls.py`) builds a small `torch.tensor([...], device=cuda)` per step,
        a pageable H2D copy that `set_sync_debug_mode` flags; that is upstream code outside G6 ownership."""
        self.optimizer.step()
        for h in self.post_step_hooks:
            h()


def init_single_rank_process_group(backend: str = "nccl", port: int = 29571) -> bool:
    """Idempotent world_size=1 process group (for DDP static_graph checks/benchmarks)."""
    import os

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return False
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    dist.init_process_group(backend=backend, rank=0, world_size=1)
    return True


def wrap_student_ddp(student: Phase7DistillStudent, device: torch.device) -> nn.Module:
    from torch.nn.parallel import DistributedDataParallel as DDP

    dev_ids = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else None
    return DDP(student, device_ids=dev_ids, static_graph=True, broadcast_buffers=False, gradient_as_bucket_view=True)


class _MultiOptimizer:
    """Minimal fan-out wrapper (`zero_grad` / `step`) over the Walnut student optimizer + the KD-head AdamW."""

    def __init__(self, *opts: Any) -> None:
        self.opts = [o for o in opts if o is not None]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for o in self.opts:
            o.step()


def build_phase7_distill_harness(
    student: nn.Module,
    teacher: nn.Module,
    *,
    device: torch.device | str = "cuda",
    cfg: Phase7DistillConfig | None = None,
    ddp: bool = True,
    compile_student: bool = True,
    compile_teacher: bool = True,
    compile_qm: bool = True,
    fast_teacher: bool = True,
    teacher_fp8: bool = False,
    teacher_cuda_graph: bool = True,
    feat_lr: float = 1e-3,
) -> Phase7DistillHarness:
    """Production wiring: G3 Walnut optimizer + `VOSLossQ4Gen20D`(+QM aux) + FusedGPUZClip + regional
    `fullgraph=True` compile + `DDP(static_graph=True)` + frozen teacher."""
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
        build_walnut_h4k4_g3_optimizer,
        build_walnut_h4k4_gen20d_criterion,
        patch_vos_loss_gen20d_qm_aux,
    )

    dev = torch.device(device)
    if fast_teacher:
        # G7 teacher stack (includes its own regional compile) -> skip the plain teacher compile below
        teacher = prepare_fast_teacher(teacher, fp8=teacher_fp8, cuda_graph=teacher_cuda_graph)
        compile_teacher = False
    raw_t = _raw_corr(teacher)
    if compile_teacher or compile_student:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        if compile_teacher:
            apply_regional_compile(teacher, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        if compile_student:
            apply_regional_compile(student, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    if compile_qm and isinstance(getattr(_raw_corr(student), "qm_refiner", None), nn.Module):
        # G7: the QM K=2 refiner runs a per-frame Python loop of ~40 tiny ops; one fullgraph region (default mode,
        # NO cudagraphs -> grad accumulation / zero_grad semantics unchanged) cuts the 8x8x512 student fwd
        # 62.6 -> 38.9 ms and bwd 147.8 -> 89.5 ms.
        from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import compile_walnut_h4k4_g3_regions

        got = compile_walnut_h4k4_g3_regions(student, cudagraphs=False, fullgraph=True)
        ref_m = _raw_corr(student).qm_refiner
        if "qm_refiner" not in got and getattr(ref_m, "_compiled_call_impl", None) is None:
            raise RuntimeError("compile_qm=True but the QM refiner region was not compiled")
    frozen = Phase7FrozenTeacher(teacher)
    student.train(True)
    crit = patch_vos_loss_gen20d_qm_aux(build_walnut_h4k4_gen20d_criterion(dev))
    # Only detach `unc_logits` when the criterion's uncertainty loss is OFF (otherwise unc_head must keep training).
    unc_on = bool(getattr(getattr(crit, "criterion", crit), "_enable_unc", False))
    unit = Phase7DistillStudent(student, int(raw_t.config.d_model), detach_outputs=(() if unc_on else ("unc_logits",)))
    opt_main = build_walnut_h4k4_g3_optimizer(student)
    from second_opt.optimizers.common import CautiousAdamW

    # KD-head projection: CautiousAdamW supports the fused zclip `clip_scale` (plain AdamW would stay unclipped)
    opt_feat = CautiousAdamW(unit.feat_proj.parameters(), lr=float(feat_lr), weight_decay=0.0, use_cudagraph=False)
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    feat_clipped = attach_clip_scale_to_optimizer(opt_feat, zclip)
    if not attach_clip_scale_to_optimizer(opt_main, zclip):  # attached last -> owns the final `apply_scale`
        raise RuntimeError("Walnut student optimizer does not support the fused zclip clip_scale")
    if not feat_clipped:
        raise RuntimeError("KD-head CautiousAdamW did not bind the fused zclip clip_scale")
    model_unit: nn.Module = unit
    if ddp:
        init_single_rank_process_group("nccl" if dev.type == "cuda" else "gloo")
        model_unit = wrap_student_ddp(unit, dev)
    return Phase7DistillHarness(model_unit, frozen, crit, _MultiOptimizer(opt_main, opt_feat), cfg=cfg, zclip=zclip, device=dev)


@contextlib.contextmanager
def tf32_enabled() -> Any:
    """Walnut `train_vos.py` numerics (TF32 matmul/cuDNN, fp32 matmul precision `high`)."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev[0], prev[1]
        torch.set_float32_matmul_precision(prev[2])


__all__ = [
    "KV_POLICIES",
    "compute_fg_conf_quality",
    "compute_kv_evict_idx",
    "TwoTimescaleKVBank",
    "Phase7StreamConfig",
    "Phase7OnlineStreamer",
    "phase7_frame_quality",
    "nvsubq_streaming_tile",
    "build_phase7_student_128m",
    "build_phase7_teacher_400m_h4k4",
    "Phase7DistillConfig",
    "Phase7FrozenTeacher",
    "Phase7DistillStudent",
    "phase7_kd_terms",
    "phase7_kd_terms_masked",
    "phase7_kd_terms_masked_parts",
    "phase7_kd_global_denoms",
    "phase7_kd_finalize",
    "sanitize_void_masks",
    "Phase7DistillHarness",
    "init_single_rank_process_group",
    "wrap_student_ddp",
    "build_phase7_distill_harness",
    "prepare_fast_teacher",
    "tf32_enabled",
]
