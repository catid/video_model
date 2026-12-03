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
    cur_step: int,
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
        cur_step: int,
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
        cur_step: int,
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
                cur_step=int(cur_step),
                fifo_qual=self.qual.unsqueeze(1),
                min_gap=min_gap,
                num_key=num_key,
            )[:, 0]
        else:
            evict = torch.zeros((B,), device=dev, dtype=torch.long)
        p = self.phys.gather(1, evict.unsqueeze(1))   # [B, 1] freed physical slot
        r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
        keep = r + (r >= evict.unsqueeze(1)).to(dtype=torch.long)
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
) -> tuple[dict[str, torch.Tensor], Any]:
    """`stateful_streaming_128m._mf_bank_step` with the `if better.any():` host-sync gate removed.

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
            step_idx=step_idx, recent_cap=mf_recent_cap,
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


@dataclass
class _Phase7StreamerState(_StreamerState):
    kv_banks: dict[int, TwoTimescaleKVBank] = field(default_factory=dict)
    qm_state: torch.Tensor | None = None                # [B, Q, D_q] causal online QM state
    qm_prompt: torch.Tensor | None = None               # [B, 1, H, W] fp32 (only read at t=0 seeding)
    prompt_area_t: torch.Tensor | None = None           # [B] fp32 input-res prompt area (device)
    last_q: torch.Tensor | None = None                  # [B] fp32 last committed frame quality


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
        qm = getattr(self.model, "qm_refiner", None)
        self._qm = qm if (cfg.use_qm and isinstance(qm, nn.Module)) else None
        self._qm_fn: Any = self._qm
        if self._qm is not None and cfg.compile_qm:
            self._qm_fn = torch.compile(self._qm, fullgraph=True, dynamic=False)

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
                    step_idx=step_idx, mf_recent_cap=mf_cap,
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
                q_t, cur_step=step_idx, policy=self.cfg.kv_policy, min_gap=int(self.cfg.mem_min_gap),
                num_key=int(self.cfg.num_key),
            )
            for bank in banks:  # identical metadata in every A block -> one shared plan per tick
                bank.apply_commit(plan, validate=bool(self.cfg.validate_bank))
        state.last_q = q_t
        first_bank = state.kv_banks.get(m.first_a_idx)
        state.step_idx = step_idx + 1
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
        )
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

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, Any]:
        out = dict(self.student(frames, prompt_mask, return_aux=True))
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

    def step(self, frames: torch.Tensor, prompt_mask: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fwd + bwd + clip + opt step; returns DETACHED device tensors only (no `.item()`)."""
        logs = self.forward_backward(frames, prompt_mask, targets)
        self.clip_and_step()
        return logs

    def forward_backward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Teacher fwd (no_grad) + student fwd + GT/KD loss + bwd + zclip: `0` host syncs (harness-owned code)."""
        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=self.cfg.amp_dtype, enabled=self.device.type == "cuda"):
            t_out = self.teacher(frames, prompt_mask)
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
            )
            s_s4 = s_out.get("pass1_mask_logits_s4")
            t_s4 = t_out.get("pass1_mask_logits_s4")
            if not (isinstance(s_s4, torch.Tensor) and isinstance(t_s4, torch.Tensor) and s_s4.shape == t_s4.shape):
                s_s4 = s_out["occ_logits"]
                t_s4 = s_out["occ_logits"].detach()     # KL(x || x) == 0 exactly: inert s4 term
            kd_sum, kd_terms = self.kd_fn(
                s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                s_s4, t_s4, s_out["phase7_feat"], t_out["feat"], self.kd_weights,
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
    raw_t = _raw_corr(teacher)
    if compile_teacher or compile_student:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        if compile_teacher:
            apply_regional_compile(teacher, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        if compile_student:
            apply_regional_compile(student, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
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
    "Phase7DistillHarness",
    "init_single_rank_process_group",
    "wrap_student_ddp",
    "build_phase7_distill_harness",
    "tf32_enabled",
]
