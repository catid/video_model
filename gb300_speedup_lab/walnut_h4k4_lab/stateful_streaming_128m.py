#!/usr/bin/env python3
"""Infinite-Horizon O(1) Live-Video Stateful Streaming Prototype for 128M `CorrHyena4DV3` (+ optional `ALF`).

Implements **Walnut Request #4**: exact single-frame (`T=1` per tick, `1x` encode) `O(1)`-memory
streaming inference for `causal_temporal=True` `CorrHyena4DV3` (`SlimB+IC2` `2H:2G:4A`, `128M` / `400M`),
with optional **1-pass `ALF-Win4` / `ALF-Full` causal slot carry** (`0` extra trunk passes!).

Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.

Architecture of `StatefulVOSStreamer`:
  - `reset(prompt_frame, prompt_mask)` encodes `t = 0` ONCE (`1x`) and initializes all `O(1)` states.
  - `step(frame_t)` encodes ONLY the incoming frame `frame_t` (`T = 1`, NEVER re-running `W = 16` frames!):
      1. `HighResBoundaryStem` + `PromptPatchEmbed`: exact `t=0` (with `prompt_s4`, `prompt_proj`,
         `prompt_frame_emb`) vs `t > 0` (`prop_frame_emb` only).
      2. Input dual-time correspondence (`corr_enc` + `anchor_cv_in` against cached `t=0` `phi0_in`
         + `adj_corr_in` against cached `t-1` `phi_prev_in`).
      3. `HyenaND3D` (`L0, L4`, `2d_plus_1d_causal` or `3d` causal):
         - Exact causal `short_conv_t` (`k=3`, 2-frame history buffer) / `short_conv` (`3d`).
         - Precomputed 2D spatial kernel spectrum (`1x` at `reset()`).
         - Precomputed causal `TemporalKernel1D` taps + bounded `L_hyena`-frame ring buffer
           (exact parity for all `t < L_hyena`, strictly `O(1)` memory for `t >= L_hyena`!).
      4. `FrameChunkGatedDeltaNet2` (`L1, L5`, `bidirectional=False`):
         - Exact `O(1)` persistent FP32 recurrent state `S_t in R^{B x H x d x d}` carried via
           `gdn2_state_scan_pytorch(..., init_state=S_prev)`.
         - Exact `pin_t0_vis` (`1.0` strictly at `t == 0`, learned `vis_proj` at `t > 0`) and
           `use_occ_freeze` handling, plus full `use_m3` (cumulative `theta` + trapezoidal `WU_prev`) support.
      5. `FlashAttention3D` (`L2, L3, L6, L7`):
         - Bounded `K_mem`-slot visual KV memory bank (`1` permanently pinned `t=0` full-res slot +
           `K_mem - 2` retained past slots + `1` current frame `t` = `K_mem` attended slots max;
           strictly `K_mem - 1` stored slots between ticks from frame `K_mem - 1` onward!).
         - Clean `AsymKV` `2x2` K/V pooling support (`asym_kv_mode="match_causal_full"` for exact parity
           with `CorrHyena4DV3(causal_temporal=True)`, or `"pool_t_gt_0"` for `4x` smaller `t > 0` KV bank
           with exact centered `2j + 0.5` RoPE!).
         - Exact per-frame `v0_resid` flow from `first_a_idx` (`L2`) into `L3, L6, L7` BEFORE KV bank commit.
         - Configurable eviction (`"fifo"`, `"quality"` matching `eval_vos_streaming.py`, `"recent2"`).
      6. `MidTrunkDualCorrBlockV3`:
         - Exact causal `O(1)` state carrying `t=0` `phi0_mid` (`AnchorCV2`), `t-1` `phi_prev_mid` (`AdjCorr`),
           exact `O(1)` `SAMURAIMotionGate` Kalman recurrence (`c_vis, c_vis_prev2, var_vis, gap, v_prev`),
           and `SelfBootstrappedMultiFrameBank` (`MFBank`) pinned `t=0` + bounded recent ring (`t_prev_vis`)
           + exact running causal `t*_best` (`s < t`).
      7. `ALF` (`alf_win4` / `alf_full` / `alf_win4_attn`):
         - Exact 1-pass causal slot cache (`pv, ps, dx_embed`) via `alf.mix_single_frame_sublayer` and
           `alf.prepare_single_frame_state` (`0` extra trunk passes!).
      8. `SimpleFPNSkipDecoderV2` (`Fast2Tap-v2` + `DualPathS4PromptSkip` + `FastIC2` + `occ_head`):
         - Runs strictly on `T = 1` current frame (`1x`) using cached `t=0` `DualPathS4` FG/BG prototypes,
           cached `t=0` `FastIC2` `(e_fg0, e_bg0)`, cached `t-1` `(phi_prev_s8, p1_prev_s8)`, and `O(1)`
           causal running accumulators for `FastIC2` dynamic prototypes `(e_fg_dyn, e_bg_dyn)`.

Also includes:
  - `StatefulStreamingAdapter` implementing `eval_vos_streaming.py`'s `StreamingVOSAdapter` protocol,
  - `SlidingWindowReferenceRunner` (`W=16` / `W=8`) + `ALFSlotCarrySlidingWindowAdapter`,
  - `compute_theoretical_state_footprint` (`128M` / `400M` exact byte audit),
  - Apples-to-apples comparison harnesses for (1) `T <= K_mem` parity, (2) `T=16`/`T=32`/`T=64` synthetic
    multi-gap stress (`evaluate_long_horizon_t16` protocol), and (3) real full-length zero-leak
    `DAVIS-17` / `LVOS v2` / `SA-V` via `eval_vos_streaming.py`'s exact firewall & native-res scoring.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import (
    FlashAttention3D,
    _apply_norm_and_3d_rope,
    apply_3d_rope_pytorch,
    build_3d_rope_cos_sin,
)
from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _apply_temp_rope_pytorch,
    gdn2_state_scan_pytorch,
)
from second_opt.vos.hyena_nd import HyenaND3D
from second_opt.vos.models import (
    AdjacentFrameCostVolume,
    AllPairsAnchorCostVolumeV2,
    CorrHyena4DV3,
    DecoderIterCorr2Pass,
    DualPathS4PromptSkip,
    FlowGuidedS8AnchorCorr,
    HR64RidgeLDAMatcher,
    MidTrunkDualCorrBlockV3,
    SAMURAIMotionGate,
    SelfBootstrappedMultiFrameBank,
    SimpleFPNSkipDecoder,
    SobelBoundaryConvexUpsample2x,
    _autocast_compute_dtype,
    _bilinear_keep_dtype,
    _dual_area_max_prompt,
    _extract_s4_fg_bg_masks,
    _safe_l2_normalize,
    _seq_forward_zero_cat,
    _spatial_grad_mag,
)

# =============================================================================
# Streaming-Eval Integration Note (`eval_vos_streaming.py` Hook Points)
# =============================================================================

STREAMING_EVAL_INTEGRATION_NOTE: str = """
=== `eval_vos_streaming.py` Integration Note (Zero Edits to `b300_400m_scratch/`) ===

`b300_400m_scratch/results_vos/eval_vos_streaming.py` already separates inference from
evaluation via the `StreamingVOSAdapter` Protocol (`eval_vos_streaming.py:1000-1012`):
  - `reset(frame_p_u8, prompt_mask_p_f32, prompt_frame_idx)`
  - `step_strict(frame_t_u8, frame_idx) -> (mask_logit_hw, occ_logit, info_dict)`
  - `step_chunk(frames_chunk_u8, frame_indices) -> (mask_logits_nhw, occ_logits_n, infos)`

Two clean hook points let `eval_vos_streaming.py` run BOTH ALF-Win4 1-pass sliding-window
AND true O(1) `StatefulVOSStreamer` with identical firewall, multi-object merge, HMM-v3b,
and native-resolution DAVIS/LVOS/SA-V scoring:

(A) 1-Pass `ALF` Causal Slot-Carry Inside `W=16` Sliding Window (`ALFSlotCarrySlidingWindowAdapter`):
    - Hook point 1 (`eval_vos_streaming.py:1069-1093`, `SlidingWindowStreamingAdapter._run_model_batch`):
      By default, an `ALF`-patched `CorrHyena4DV3` runs `eval_passes=2` (Pass 1 plain + Pass 2
      shifted ALF feedback) on every window forward (`2x` trunk cost).
    - Hook point 2 (`gb300_speedup_lab/alf_128m/alf_module.py:739-761`, `_alf_corrgdn2_forward`):
      `_alf_corrgdn2_forward` natively supports `alf_external_prev=(prev_slots, prev_z_top)` and
      `alf_return_slots=True`! On `reset()`, encode `[frame_p]` (`T=1`) once to seed `slot_cache[p]`.
      On every subsequent strict tick `t` with window `[idx_0, ..., idx_{T'-1}]`, every predecessor
      `idx_0 .. idx_{T'-2}` is already in `slot_cache`, so we concatenate their cached `(slots, z_top)`
      and execute a SINGLE `1x` trunk pass (`0` extra Jacobi passes!), caching `idx_{T'-1}`'s last-frame
      `(slots, z_top)` for future ticks.
    - Hook point 3 (`eval_vos_streaming.py:1693`, `iter_infer_videos_batched`):
      `isinstance(ad, SlidingWindowStreamingAdapter)` dispatches to `step_chunk_group`; passing
      `ALFSlotCarrySlidingWindowAdapter` (which conforms to `StreamingVOSAdapter` without subclassing
      `SlidingWindowStreamingAdapter`) falls cleanly into `single_tasks` (`eval_vos_streaming.py:1707`)
      with zero changes to `eval_vos_streaming.py`.

(B) True `O(1)` `StatefulVOSStreamer` (`StatefulStreamingAdapter`):
    - Hook point 1 (`eval_vos_streaming.py:1639`, `iter_infer_videos_batched` & `1744`, `infer_video`):
      Pass `adapter_factory=lambda: StatefulStreamingAdapter(model, stream_cfg, device=dev)`.
      Because `StatefulStreamingAdapter` conforms to `StreamingVOSAdapter` (and is NOT a
      `SlidingWindowStreamingAdapter`), `iter_infer_videos_batched` routes it automatically into
      `single_tasks` (`eval_vos_streaming.py:1719-1728`), calling `ad.reset(...)` ONCE at the
      object's prompt frame `p` (`1x` frame-0 encode) and `ad.step_strict(frame_t, t)` (`T=1`,
      `1x` frame encode) on every subsequent frame `t > p`!
    - Hook point 2 (`eval_vos_streaming.py:3137-3146`, CLI `main()`):
      To expose natively in `eval_vos_streaming.py` in a future PR, add `--engine sliding|stateful`
      and `--k-mem 8|16` and swap `SlidingWindowStreamingAdapter` for `StatefulStreamingAdapter`
      inside `adapter_factory` (zero changes to firewall, `score_video`, HMM-v3b, or shard merge!).
    - Note on Checkpoint Loading (`eval_vos_streaming.py:758-806`, `load_streaming_model`):
      For `ALF-128M` checkpoints (which store `alf.*` keys), attach `patch_corrgdn2_with_alf(model, alf_cfg)`
      BEFORE `model.load_state_dict(sd, strict=True)`. `load_walnut_checkpoint()` in this module handles
      both plain `CorrHyena4DV3` and `ALF`-patched checkpoints transparently.
"""


# =============================================================================
# 1. Configuration & State Containers
# =============================================================================


@dataclass(frozen=True)
class StatefulStreamConfig:
    """Configuration for `StatefulVOSStreamer` (`O(1)` live-video streaming)."""

    k_mem: int = 8
    """Max frames attended in each `FlashAttention3D` block (`1` pinned `t=0` + `k_mem-2` past + `1` current)."""

    hyena_history: int | None = None
    """Bounded causal history length `L_hyena` for `HyenaND3D` `TemporalKernel1D` (default: `k_mem`)."""

    mf_recent_cap: int | None = None
    """Bounded causal ring size for `MFBank` `t_prev_vis` search (default: `k_mem`)."""

    eviction_policy: Literal["fifo", "quality", "recent2"] = "quality"
    """KV bank eviction policy once `len(dyn_slots) > k_mem - 2` (`t=0` is ALWAYS pinned)."""

    mem_recent: int = 2
    """Number of most recent non-pinned frames protected from eviction under `quality`/`recent2`."""

    mem_min_gap: int = 4
    """Preferred minimum frame spacing for older quality-retained KV slots."""

    asym_kv_mode: Literal["match_causal_full", "pool_t_gt_0"] = "match_causal_full"
    """`match_causal_full` matches `CorrHyena4DV3(causal_temporal=True)` bit-for-bit (unpooled KV);
    `pool_t_gt_0` enables `AsymKV` `2x2` K/V pooling on `t > 0` slots (full-res `t=0`, `4x` smaller KV bank)."""

    prefix_mode: Literal["auto", "off", "causal_pinned"] = "auto"
    """Prefix token (`anchor_tok + registers`) handling:
    - `auto`: `off` (matches `alf_module.py:453` under `causal_temporal=True` and `R=0` causal models).
    - `causal_pinned`: freeze `t=0` prefix K/V in `FA3D` and initial `s_pre` in `GDN2` (0 future leak)."""

    ic2_dyn_decay: float = 1.0
    """EMA decay in `(0, 1]` for `FastIC2` causal running dynamic prototypes (`1.0` = exact causal cumsum)."""

    quality_source: Literal["fg_conf", "pred_iou"] = "fg_conf"
    """Causal quality score source matching `eval_vos_streaming.py`."""

    dtype: Literal["auto", "bfloat16", "float32"] = "auto"
    """Compute/cache precision (`auto` preserves input tensor dtype; `bfloat16` uses AMP on CUDA)."""

    allow_non_causal: bool = False
    """Must stay False for real inference (guards against accidentally streaming a bidirectional checkpoint)."""

    @property
    def eff_hyena_history(self) -> int:
        return max(1, int(self.hyena_history if self.hyena_history is not None else self.k_mem))

    @property
    def eff_mf_recent_cap(self) -> int:
        return max(1, int(self.mf_recent_cap if self.mf_recent_cap is not None else self.k_mem))


@dataclass
class _HyenaBlockState:
    short_hist: torch.Tensor | None = None          # [B, 3C, kt-1, H, W] (causal short_conv_t / 3d)
    h_ring: torch.Tensor | None = None              # [B, C, <=L_hyena, H, W] (for 2d_plus_1d_causal)
    z_ring: torch.Tensor | None = None              # [B, C, <=L_hyena, H, W] (only if 3d causal)
    kern_hw_fft: torch.Tensor | None = None         # [Bk, C_k, 2H, W+1] complex64 cached 2D RFFT
    kern_t_exp: torch.Tensor | None = None          # [Bk, C, L_hyena] FP32 causal temporal taps
    kern_3d_fft: torch.Tensor | None = None         # [Bk, C_k, L_hyena, 2H, W+1] (only if 3d causal)
    cond_t0: torch.Tensor | None = None             # [B, C_in] cached t=0 FiLM conditioning


@dataclass
class _GDN2BlockState:
    S: torch.Tensor | None = None                   # [B, H, D, D] FP32 persistent recurrent matrix
    theta_prev: torch.Tensor | None = None          # [B, 1, H, D//2] FP32 (M3 only)
    WU_prev: torch.Tensor | None = None             # [B, 1, H, D, D] FP32 (M3 only)


@dataclass
class _KVSlot:
    frame_idx: int
    fed_pos: int
    q_score: float
    k: torch.Tensor                                 # [B, L_slot, H_kv, D]
    v: torch.Tensor                                 # [B, L_slot, H_kv, D]


@dataclass
class _FA3DBlockState:
    pinned_prefix: tuple[torch.Tensor, torch.Tensor] | None = None  # optional [B, R, H_kv, D]
    pinned_t0: _KVSlot | None = None                # PERMANENTLY pinned t=0 full-res slot
    dyn_slots: list[_KVSlot] = field(default_factory=list)  # bounded <= max(0, K_mem - 2)
    pending_kv: tuple[torch.Tensor, torch.Tensor] | None = None  # staged current frame before q_score commit


@dataclass
class _MotionGateState:
    has_t0: torch.Tensor                            # [B] bool
    c_vis: torch.Tensor                             # [B, 2] FP32
    c_vis_prev2: torch.Tensor                       # [B, 2] FP32
    var_vis: torch.Tensor                           # [B] FP32
    gap: torch.Tensor                               # [B] FP32
    v_prev: torch.Tensor                            # [B] FP32
    c_prev_step: torch.Tensor                       # [B, 2] FP32 (for adaptive mode)
    var_prev_step: torch.Tensor                     # [B] FP32 (for adaptive mode)


@dataclass
class _MFFrameEntry:
    step_idx: int
    phi_mf: torch.Tensor                            # [B, N, c_mf]
    m_mem: torch.Tensor                             # [B, N, 2] FP32
    conf: torch.Tensor                              # [B] FP32
    # Optional PtrBank caches (None when use_ptr_dist_bank=False)
    p_fg: torch.Tensor | None = None                # [B, K_fg, c_mf]
    c_fg: torch.Tensor | None = None                # [B, K_fg, 2]
    v_fg: torch.Tensor | None = None                # [B, K_fg]
    p_neg: torch.Tensor | None = None               # [B, K_neg, c_mf]
    c_neg: torch.Tensor | None = None               # [B, K_neg, 2]
    v_neg: torch.Tensor | None = None               # [B, K_neg]


@dataclass
class _MFBankState:
    m0_area: torch.Tensor                           # [B, Hp, Wp] FP32
    m0_max: torch.Tensor                            # [B, Hp, Wp] FP32
    t0_entry: _MFFrameEntry | None = None           # pinned t=0
    best_phi: torch.Tensor | None = None            # [B, N, c_mf] running causal best s < t
    best_m: torch.Tensor | None = None              # [B, N, 2] FP32
    best_conf: torch.Tensor | None = None           # [B] FP32
    best_score: torch.Tensor | None = None          # [B] FP32 (conf - 0.05*1[s==0])
    recent_ring: list[_MFFrameEntry] = field(default_factory=list)  # bounded <= mf_recent_cap


@dataclass
class _MidTrunkState:
    phi0_mid: torch.Tensor | None = None            # [B, 1, N, c_mid]
    m0_2ch_mid: torch.Tensor | None = None          # [B, N, 2]
    phi_prev_mid: torch.Tensor | None = None        # [B, 1, Hp, Wp, c_mid]
    mf_state: _MFBankState | None = None
    motion_state: _MotionGateState | None = None


@dataclass
class _DecoderState:
    fg_proto_s4: torch.Tensor | None = None         # [B, sim_dim] FP32 (DualPathS4PromptSkip)
    bg_proto_s4: torch.Tensor | None = None         # [B, sim_dim] FP32
    # FastIC2 (`DecoderIterCorr2Pass`) O(1) causal state
    ic2_m0_s4: torch.Tensor | None = None           # [B, 1, H4, W4] FP32
    ic2_e_fg0: torch.Tensor | None = None           # [B, c_corr] FP32
    ic2_e_bg0: torch.Tensor | None = None           # [B, c_corr] FP32
    ic2_has_fg0: torch.Tensor | None = None         # [B, 1, 1, 1] bool
    ic2_has_bg0: torch.Tensor | None = None         # [B, 1, 1, 1] bool
    ic2_fg_dyn_num: torch.Tensor | None = None      # [B, c_corr] FP32
    ic2_fg_dyn_den: torch.Tensor | None = None      # [B, 1] FP32
    ic2_bg_dyn_num: torch.Tensor | None = None      # [B, c_corr] FP32
    ic2_bg_dyn_den: torch.Tensor | None = None      # [B, 1] FP32
    ic2_phi_prev: torch.Tensor | None = None        # [B, 1, H8, W8, c_corr]
    ic2_p1_prev_s8: torch.Tensor | None = None      # [B, 1, 1, H8, W8] FP32
    # Optional FlowGuidedS8AnchorCorr / HR64RidgeLDAMatcher caches
    s8_phi0: torch.Tensor | None = None             # [B, c_s8, H8, W8]
    s8_m0: torch.Tensor | None = None               # [B, 2, H8, W8]
    lda_w: torch.Tensor | None = None               # [B, d_lda] FP32
    lda_all_p: torch.Tensor | None = None           # [B, 12, d_lda] FP32
    lda_valid: torch.Tensor | None = None           # [B, 1] bool


@dataclass
class _ALFState:
    pv: torch.Tensor | None = None                  # [2L, B*N, D]
    ps: torch.Tensor | None = None                  # [2L, B*N, 2L] FP32 or None
    dx_embed: torch.Tensor | None = None            # [B, 1, N, D] or None


@dataclass
class _StreamerState:
    batch_size: int
    img_hw: tuple[int, int]
    grid_hw: tuple[int, int]
    prompt_area_in: int
    step_idx: int = 0
    # Pre-trunk causal anchor & prev frame
    phi0_in: torch.Tensor | None = None             # [B, 1, N, c_feat]
    m0_2ch_in: torch.Tensor | None = None           # [B, N, 2]
    phi_prev_in: torch.Tensor | None = None         # [B, 1, Hp, Wp, c_feat]
    # Per-block states
    hyena_states: dict[int, _HyenaBlockState] = field(default_factory=dict)
    gdn2_states: dict[int, _GDN2BlockState] = field(default_factory=dict)
    fa3d_states: dict[int, _FA3DBlockState] = field(default_factory=dict)
    mid_state: _MidTrunkState = field(default_factory=_MidTrunkState)
    dec_state: _DecoderState = field(default_factory=_DecoderState)
    alf_state: _ALFState | None = None


# =============================================================================
# 2. Exact Single-Frame Submodule Helpers (100% Parity with `b300_400m_scratch`)
# =============================================================================


def _tensor_nbytes(obj: Any, seen: set[int] | None = None) -> int:
    """Recursively sum exact byte footprint (`numel * element_size`) of all cached tensors in `obj`."""
    if seen is None:
        seen = set()
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        tid = id(obj)
        if tid in seen:
            return 0
        seen.add(tid)
        return int(obj.numel() * obj.element_size())
    if dataclasses.is_dataclass(obj):
        return sum(_tensor_nbytes(getattr(obj, f.name), seen) for f in dataclasses.fields(obj))
    if isinstance(obj, Mapping):
        return sum(_tensor_nbytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_nbytes(v, seen) for v in obj)
    return 0


def _anchor_cv_v2_step(
    cv_mod: AllPairsAnchorCostVolumeV2,
    phi_t_n: torch.Tensor,          # [B, 1, Hp, Wp, C] already L2-normalized
    phi0_flat: torch.Tensor,        # [B, 1, N, C] cached t=0 L2-normalized
    m0_2ch: torch.Tensor,           # [B, N, 2] cached t=0 dual area/max prompt
) -> dict[str, Any]:
    """Exact single-frame `AllPairsAnchorCostVolumeV2` against cached `t=0` anchor (`phi0_flat`)."""
    B, _one, Hp, Wp, C = phi_t_n.shape
    N = Hp * Wp
    dtype = _autocast_compute_dtype(phi_t_n)
    phi_flat = phi_t_n.to(dtype=dtype).reshape(B, 1, N, C)
    phi0 = phi0_flat.to(dtype=dtype)
    m0 = m0_2ch.to(dtype=dtype)
    coords = cv_mod._get_coords(Hp, Wp, phi_t_n.device).to(dtype=dtype)  # (1, 1, N, 2)

    scale = cv_mod.logit_scale.float().exp().clamp(max=50.0)
    z_dust = (
        cv_mod.dustbin_cos.float().clamp(-0.5, 0.95) * scale
        if cv_mod.dustbin_cos is not None
        else None
    )

    with torch.amp.autocast(device_type=phi_t_n.device.type, enabled=False):
        cos_sim = torch.matmul(phi_flat.float(), phi0.float().transpose(-1, -2))  # (B, 1, N, N)
        sim = cos_sim * scale
        if z_dust is not None:
            dust_col = z_dust.view(1, 1, 1, 1).expand(B, 1, N, 1)
            attn_ext = torch.softmax(torch.cat([sim, dust_col], dim=-1), dim=-1)
            attn_f = attn_ext[..., :N]
            p_dust = attn_ext[..., N:].to(dtype=dtype)
        else:
            attn_f = torch.softmax(sim, dim=-1)
            p_dust = phi_flat.new_zeros((B, 1, N, 1))
        attn = attn_f.to(dtype=dtype)

        p_warp = torch.matmul(attn.float(), m0.float().unsqueeze(1)).to(dtype=dtype)
        f_warp = torch.matmul(attn.float(), phi0.float()).to(dtype=dtype)
        inv_non_dust = 1.0 / (1.0 - p_dust.float()).clamp_min(1e-4)
        u_flow = ((torch.matmul(attn.float(), coords.float()) * inv_non_dust) - coords.float()).to(dtype=dtype)

        fg_bool = (m0[..., 1].float() > 0.05).view(B, 1, 1, N)
        bg_bool = ~fg_bool
        has_fg = fg_bool.any(dim=-1, keepdim=True)
        has_bg = bg_bool.any(dim=-1, keepdim=True)
        z_one = cos_sim.new_zeros((B, 1, N, 1))
        s_fg_max_f = torch.where(has_fg, cos_sim.masked_fill(~fg_bool, -2.0).amax(dim=-1, keepdim=True), z_one)
        s_bg_max_f = torch.where(has_bg, cos_sim.masked_fill(~bg_bool, -2.0).amax(dim=-1, keepdim=True), z_one)
        fg_bg_margin_f = torch.where(has_fg & has_bg, s_fg_max_f - s_bg_max_f, z_one)

        attn_fg = torch.softmax(sim.masked_fill(~fg_bool, -1e4), dim=-1)
        u_fg_raw = (torch.matmul(attn_fg, coords.float()) - coords.float()).to(dtype=dtype)
        u_fg_flow = torch.where(has_fg, u_fg_raw, torch.zeros_like(u_fg_raw))

        if cv_mod.use_dual_softmax_cycle:
            a_rev = torch.softmax(sim, dim=-2)
            p_cycle_f = (attn_f * a_rev).sum(dim=-1, keepdim=True)
        else:
            p_cycle_f = z_one

        s_fg_flat = s_fg_max_f.squeeze(-1)
        mrg_flat = fg_bg_margin_f.squeeze(-1)
        pw_area_flat = p_warp[..., 0].float()
        pw_max_flat = p_warp[..., 1].float()
        pcyc_flat = p_cycle_f.squeeze(-1)
        pdust_flat = p_dust.float().squeeze(-1)
        k8 = min(8, N)
        occ_stats = torch.stack(
            [
                s_fg_flat.amax(dim=-1),
                s_fg_flat.topk(k8, dim=-1).values.mean(dim=-1),
                mrg_flat.amax(dim=-1),
                mrg_flat.topk(k8, dim=-1).values.mean(dim=-1),
                pw_max_flat.amax(dim=-1),
                pw_area_flat.mean(dim=-1),
                pcyc_flat.amax(dim=-1),
                pdust_flat.mean(dim=-1),
            ],
            dim=-1,
        ).to(dtype=dtype)

    dense = torch.cat(
        [
            p_warp,
            f_warp,
            u_flow,
            u_fg_flow,
            fg_bg_margin_f.to(dtype=dtype),
            s_fg_max_f.to(dtype=dtype),
            s_bg_max_f.to(dtype=dtype),
            p_dust,
            p_cycle_f.to(dtype=dtype),
        ],
        dim=-1,
    ).view(B, 1, Hp, Wp, -1)

    return {
        "dense": dense,
        "p_warp": p_warp.view(B, 1, Hp, Wp, 2),
        "f_warp": f_warp.view(B, 1, Hp, Wp, C),
        "u_flow": u_flow.view(B, 1, Hp, Wp, 2),
        "occ_stats": occ_stats,
    }


def _adj_corr_step(
    adj_mod: AdjacentFrameCostVolume,
    phi_prev_n: torch.Tensor,       # [B, 1, Hp, Wp, C] L2-normalized (t-1, or t=0 at step 0)
    phi_cur_n: torch.Tensor,        # [B, 1, Hp, Wp, C] L2-normalized (t)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-frame causal `AdjacentFrameCostVolume` (`t-1 -> t`)."""
    dtype = _autocast_compute_dtype(phi_cur_n)
    c2d, c4d = adj_mod._corr_pair(phi_prev_n.to(dtype=dtype), phi_cur_n.to(dtype=dtype))
    scale_adj = adj_mod.logit_scale.float().exp().clamp(max=40.0)
    with torch.amp.autocast(device_type=phi_cur_n.device.type, enabled=False):
        c2d_f = c2d.float()
        attn_adj = torch.softmax(c2d_f * scale_adj, dim=-1)
        grid = adj_mod._offset_grid.to(device=phi_cur_n.device, dtype=torch.float32)  # type: ignore[operator]
        u_adj = torch.matmul(attn_adj, grid)
        top2 = c2d_f.topk(k=min(2, c2d_f.shape[-1]), dim=-1).values
        s_adj_max = top2[..., 0:1]
        s_adj_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_adj_max)
        adj_aux = torch.cat([u_adj, s_adj_max, s_adj_mrg], dim=-1).to(dtype=dtype)
    e_motion = adj_mod.mlp(c4d)
    return e_motion, adj_aux


def _hyena_step(
    mixer: HyenaND3D,
    x_t: torch.Tensor,              # [B, 1, Hp, Wp, C_in]
    state: _HyenaBlockState,
    *,
    step_idx: int,
    max_hist: int,
    prompt_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact `O(1)` causal single-frame step for `HyenaND3D` (`2d_plus_1d_causal` or `3d` causal)."""
    B, _one, H, W, _C_in = x_t.shape
    C = mixer.d_model

    # 1. Resolve & cache t=0 causal FiLM conditioning (no-op when film_mode == "none")
    if step_idx == 0:
        if mixer.film_mode == "none":
            state.cond_t0 = None
        else:
            state.cond_t0 = mixer._resolve_conditioning(x_t, None, prompt_mask, None)
    cond = state.cond_t0

    # 2. QKV linear projections on T=1
    q_proj = mixer.wq(x_t)
    k_proj = mixer.wk(x_t)
    v_proj = mixer.wv(x_t)

    # 3. Causal short depthwise conv (`separable`, `3d`, `spatial_2d`, or `none`)
    if mixer.short_conv_mode == "none":
        q = q_proj.movedim(-1, 1).contiguous()
        k = k_proj.movedim(-1, 1).contiguous()
        v = v_proj.movedim(-1, 1).contiguous()
        qkv_dtype = q.dtype
    else:
        assert mixer.short_conv is not None
        qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()  # [B, 3C, 1, H, W]
        if mixer.short_conv_mode == "spatial_2d":
            qkv = mixer.short_conv(qkv)
        elif mixer.short_conv_mode == "separable":
            assert mixer.short_conv_t is not None
            s_cur = mixer.short_conv(qkv)  # [B, 3C, 1, H, W]
            kt_s = int(mixer.short_conv_t.kernel_size[0])
            if kt_s > 1:
                if state.short_hist is None:
                    state.short_hist = torch.zeros(
                        (B, 3 * C, kt_s - 1, H, W), device=s_cur.device, dtype=s_cur.dtype
                    )
                win = torch.cat([state.short_hist, s_cur], dim=2)  # [B, 3C, kt_s, H, W]
                qkv = mixer.short_conv_t(win)
                state.short_hist = win[:, :, 1:].contiguous()
            else:
                qkv = mixer.short_conv_t(s_cur)
        elif mixer.short_conv_mode == "3d":
            kt_s = int(mixer.short_conv.kernel_size[0])
            if kt_s > 1:
                if state.short_hist is None:
                    state.short_hist = torch.zeros(
                        (B, 3 * C, kt_s - 1, H, W), device=qkv.device, dtype=qkv.dtype
                    )
                win = torch.cat([state.short_hist, qkv], dim=2)  # [B, 3C, kt_s, H, W]
                qkv = mixer.short_conv(win)
                state.short_hist = win[:, :, 1:].contiguous()
            else:
                qkv = mixer.short_conv(qkv)
        else:
            raise ValueError(f"Unsupported short_conv_mode={mixer.short_conv_mode!r}")
        q, k, v = qkv.chunk(3, dim=1)
        qkv_dtype = qkv.dtype

    # 4. Inner gate: z = RMSNorm(L2Norm(q) * SiLU(k))
    q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
    z_t = mixer._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), mixer.in_norm_w, mixer.rms_norm_eps).to(qkv_dtype)

    # 5. Long Convolution
    L_h = max(1, int(max_hist))
    if mixer.spatial_temporal_mode != "3d":
        assert mixer.temporal_kernel is not None
        # Precompute spatial 2D FFT kernel + causal 1D temporal taps ONCE at reset (`t == 0`)!
        if state.kern_hw_fft is None or state.kern_t_exp is None:
            kern_blh, coords = mixer.kernel_gen((1, H, W), conditioning=cond, use_triton=False)
            kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=False).squeeze(2)  # [Bk, C_k, KH, KW]
            fft_hw = (2 * H, 2 * W)
            state.kern_hw_fft = torch.fft.rfft2(kern_hw.float(), s=fft_hw, dim=(2, 3)).contiguous()
            kern_t = mixer.temporal_kernel(
                L_h, conditioning=cond, causal=True, out_dtype=torch.float32
            )  # [Bk, C_k, L_h]
            if mixer.kernel_group_size > 1:
                kern_t = kern_t.repeat_interleave(mixer.kernel_group_size, dim=1)
            state.kern_t_exp = kern_t.contiguous()  # [Bk, C, L_h] FP32

        # 5a. Spatial 2D FFT-conv + spatial shortcut on T=1
        fft_hw = (2 * H, 2 * W)
        fk = state.kern_hw_fft
        if mixer.kernel_group_size > 1:
            fk = fk.repeat_interleave(mixer.kernel_group_size, dim=1)
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            fx = torch.fft.rfft2(z_t.float(), s=fft_hw, dim=(3, 4))  # [B, C, 1, 2H, W+1]
            h_full = torch.fft.irfft2(fx * fk.unsqueeze(2), s=fft_hw, dim=(3, 4))
            h_hw_t = (
                h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                + mixer.shortcut.float().view(1, C, 1, 1, 1) * z_t.float()
            ).to(z_t.dtype)  # [B, C, 1, H, W]

        # 5b. Causal 1D temporal conv against bounded `L_h`-frame ring (`h_ring[:, :, lag] == h_hw[t - lag]`)
        if state.h_ring is None:
            state.h_ring = h_hw_t
        elif L_h == 1:
            state.h_ring = h_hw_t
        else:
            state.h_ring = torch.cat([h_hw_t, state.h_ring[:, :, : L_h - 1]], dim=2).contiguous()

        cur_len = int(state.h_ring.shape[2])
        k_t_cur = state.kern_t_exp[:, :, :cur_len]  # [Bk, C, cur_len] FP32
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            h_conv_t = (state.h_ring.float() * k_t_cur[:, :, :, None, None]).sum(dim=2, keepdim=True)
            h_tot_t = (
                h_conv_t + mixer.temporal_kernel.shortcut_t.float().view(1, C, 1, 1, 1) * h_hw_t.float()
            ).to(z_t.dtype)
    else:
        # Causal 3D mode fallback: precompute spatial 2D FFT of each causal lag `0..L_h-1`
        if state.kern_3d_fft is None:
            kern_blh, coords = mixer.kernel_gen((L_h, H, W), conditioning=cond, use_triton=False)
            kern_bhl = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=False)
            kern_causal = kern_bhl[:, :, L_h - 1 :, :, :].contiguous()  # [Bk, C_k, L_h, KH, KW]
            fft_hw = (2 * H, 2 * W)
            state.kern_3d_fft = torch.fft.rfft2(kern_causal.float(), s=fft_hw, dim=(3, 4)).contiguous()
        if state.z_ring is None:
            state.z_ring = z_t
        elif L_h == 1:
            state.z_ring = z_t
        else:
            state.z_ring = torch.cat([z_t, state.z_ring[:, :, : L_h - 1]], dim=2).contiguous()
        cur_len = int(state.z_ring.shape[2])
        fft_hw = (2 * H, 2 * W)
        fk3 = state.kern_3d_fft[:, :, :cur_len]
        if mixer.kernel_group_size > 1:
            fk3 = fk3.repeat_interleave(mixer.kernel_group_size, dim=1)
        with torch.amp.autocast(device_type=z_t.device.type, enabled=False):
            fz = torch.fft.rfft2(state.z_ring.float(), s=fft_hw, dim=(3, 4))  # [B, C, cur_len, 2H, W+1]
            spec_sum = (fz * fk3).sum(dim=2, keepdim=True)  # [B, C, 1, 2H, W+1]
            h_full = torch.fft.irfft2(spec_sum, s=fft_hw, dim=(3, 4))
            h_conv_t = h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1].to(z_t.dtype)
            h_tot_t = h_conv_t + mixer.shortcut.to(z_t.dtype).view(1, C, 1, 1, 1) * z_t

    # 6. Outer bounded gate + RMSNorm + `wo`
    y_cf = mixer._rmsnorm_cf_pytorch(
        torch.sigmoid(v.float()) * h_tot_t.float(), mixer.out_norm_w, mixer.rms_norm_eps
    ).to(z_t.dtype)
    y_blh = y_cf.movedim(1, -1).contiguous()  # [B, 1, H, W, C]
    return mixer.wo(y_blh) if mixer.wo is not None else y_blh


def _gdn2_step(
    mixer: FrameChunkGatedDeltaNet2,
    x_t: torch.Tensor,              # [B, 1, Hp, Wp, C_in]
    state: _GDN2BlockState,
    *,
    step_idx: int,
    occ_logit: torch.Tensor | None = None,
    frame_vis: torch.Tensor | None = None,
    prefix_tokens: torch.Tensor | None = None,  # optional [B, R, C_in] seeded ONLY at t=0
) -> torch.Tensor:
    """Exact `O(1)` persistent-state single-frame step for causal `FrameChunkGatedDeltaNet2`."""
    if mixer.bidirectional:
        raise ValueError("StatefulVOSStreamer requires causal FrameChunkGatedDeltaNet2 (bidirectional=False)")
    B, _one, H_sp, W_sp, C_in = x_t.shape
    N = H_sp * W_sp
    H = mixer.n_heads
    D = mixer.head_dim

    x_flat = x_t.reshape(B, N, C_in)
    q_sp_raw = mixer.wq(x_flat).view(B, N, H, D)
    k_sp_raw = mixer.wk(x_flat).view(B, N, H, D)
    v_sp = mixer.wv(x_flat).view(B, N, H, D)

    # Optional frozen t=0 causal prefix seeding into initial S_0 (ONLY at t == 0)
    if step_idx == 0 and prefix_tokens is not None and prefix_tokens.shape[1] > 0:
        R = int(prefix_tokens.shape[1])
        k_pre_raw = mixer.wk(prefix_tokens).view(B, R, H, D)
        v_pre = mixer.wv(prefix_tokens).view(B, R, H, D)
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6)
        kp = k_pre.permute(0, 2, 1, 3)  # [B, H, R, D]
        vp = v_pre.float().permute(0, 2, 1, 3)
        s_pre = torch.matmul(kp.transpose(-1, -2), vp) / float(R)
        state.S = s_pre if state.S is None else (state.S + s_pre)

    x_pool = x_flat.view(B, 1, N, C_in).mean(dim=2)  # [B, 1, C_in]
    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool)))  # [B, 1, 3*H*D]

    if frame_vis is not None:
        vis_raw = frame_vis.float().reshape(B, 1).clamp(0.0, 1.0)
    else:
        vis_raw = torch.sigmoid(mixer.vis_proj(x_pool).reshape(B, 1).float())

    # CRITICAL: pin_t0_vis pins ONLY frame t == 0, NEVER t > 0!
    if step_idx == 0 and mixer.pin_t0_vis:
        vis_f = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
    else:
        vis_f = vis_raw

    rg_f = raw_g.view(B, 1, H, 3, D).float()
    a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
    sb_base = torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
    w_base = torch.sigmoid(rg_f[:, :, :, 2, :])
    vis_4d = vis_f.view(B, 1, 1, 1)
    sb_t = vis_4d * sb_base
    w_t = vis_4d * w_base

    # Optional external occlusion freeze (pins ONLY t == 0, applies learned freeze at t > 0!)
    if mixer.use_occ_freeze and occ_logit is not None:
        assert mixer.occ_freeze_scale is not None and mixer.occ_freeze_bias is not None
        if step_idx == 0:
            g_vis = torch.ones((B, 1), device=a_t.device, dtype=torch.float32)
        else:
            ol = occ_logit.float().reshape(B, 1)
            g_vis = torch.sigmoid(mixer.occ_freeze_scale.float() * ol + mixer.occ_freeze_bias.float())
        g4 = g_vis.view(B, 1, 1, 1)
        a_t = 1.0 - g4 * (1.0 - a_t)
        sb_t = torch.sqrt(g4.clamp_min(1e-12)) * sb_t
        w_t = g4 * w_t
        vis_f = vis_f * g_vis

    sal_logits = mixer.salience_proj(x_flat).view(B, 1, N, H).float()
    sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))

    q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    if mixer.use_2d_rope:
        cos, sin = mixer._get_rope((1, H_sp, W_sp), x_flat.device, t_offset=0)
        q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
        k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)

    q_f = q_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()  # [B, 1, H, N, D]
    k_f = k_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
    v_f = v_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()

    if mixer.use_m3:
        assert mixer.tau_proj is not None and mixer.theta_proj is not None
        dtheta = math.pi * torch.tanh(mixer.theta_proj(x_pool).float().view(B, 1, H, D // 2))
        dtheta = dtheta * vis_f.view(B, 1, 1, 1)
        if step_idx == 0 or state.theta_prev is None:
            theta = torch.zeros((B, 1, H, D // 2), device=x_flat.device, dtype=torch.float32)
        else:
            theta = state.theta_prev + dtheta
        state.theta_prev = theta

        q_f = _apply_temp_rope_pytorch(q_f, theta)
        k_f = _apply_temp_rope_pytorch(k_f, theta)

        spi1 = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
        k_w1 = k_f * spi1
        v_w1 = v_f * spi1
        G1 = torch.matmul(k_w1.transpose(-1, -2), k_w1)
        U1 = torch.matmul(k_w1.transpose(-1, -2), v_w1)

        use_mimo2 = (
            mixer.m3_mimo_rank >= 2
            and mixer.mimo_proj is not None
            and mixer.mimo_mix_proj is not None
            and mixer.mimo_v_scale is not None
        )
        if use_mimo2:
            assert mixer.mimo_proj is not None and mixer.mimo_mix_proj is not None and mixer.mimo_v_scale is not None
            sal2 = mixer.mimo_proj(x_flat).view(B, 1, N, H).float()
            sqrt_pi2 = torch.sqrt(torch.softmax(sal2, dim=2).clamp_min(1e-12))
            spi2 = sqrt_pi2.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w2 = k_f * spi2
            v_w2 = (v_f * (1.0 + mixer.mimo_v_scale.view(1, 1, H, 1, D).to(dtype=v_f.dtype))) * spi2
            G2 = torch.matmul(k_w2.transpose(-1, -2), k_w2)
            U2 = torch.matmul(k_w2.transpose(-1, -2), v_w2)
            mix = (0.5 * torch.sigmoid(mixer.mimo_mix_proj(x_pool).float())).view(B, 1, H, 1, 1).to(dtype=G1.dtype)
            G_t = (1.0 - mix) * G1 + mix * G2
            U_t = (1.0 - mix) * U1 + mix * U2
        else:
            G_t, U_t = G1, U1

        WU = U_t.float() * w_t.unsqueeze(-2)
        if step_idx == 0 or state.WU_prev is None:
            U_scan = WU.to(dtype=U_t.dtype)
        else:
            lam = (0.1 + 0.8 * torch.sigmoid(mixer.tau_proj(x_pool).float())).view(B, 1, H, 1, 1)
            vis_5d = vis_f.view(B, 1, 1, 1, 1)
            U_scan = (lam * WU + (1.0 - lam) * vis_5d * a_t[:, :, :, :, None] * state.WU_prev).to(dtype=U_t.dtype)
        state.WU_prev = WU
        w_scan = torch.ones_like(w_t)
    else:
        spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
        k_w = k_f * spi_bth
        v_w = v_f * spi_bth
        G_t = torch.matmul(k_w.transpose(-1, -2), k_w)  # [B, 1, H, D, D]
        U_scan = torch.matmul(k_w.transpose(-1, -2), v_w)
        w_scan = w_t

    S_all, S_next = gdn2_state_scan_pytorch(G_t, U_scan, a_t, sb_t, w_scan, init_state=state.S)
    state.S = S_next  # FP32 [B, H, D, D]

    o_mem = torch.matmul(q_f, S_all)  # [B, 1, H, N, D]
    skip_s = mixer.d_skip.float().view(1, 1, H, 1, 1)
    o_sp = mixer._head_rms_norm(o_mem.float() + skip_s * v_f.float()).to(dtype=o_mem.dtype)
    o_flat = o_sp.permute(0, 1, 3, 2, 4).reshape(B, N, mixer.d_attn)
    out = mixer.wo(o_flat) if mixer.wo is not None else o_flat
    out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
    return out.view(B, 1, H_sp, W_sp, out_dim)


def _fa3d_step(
    mixer: FlashAttention3D,
    x_t: torch.Tensor,              # [B, 1, Hp, Wp, C_in]
    state: _FA3DBlockState,
    *,
    step_idx: int,
    asym_kv_mode: Literal["match_causal_full", "pool_t_gt_0"],
    v0_resid_t: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_v_t: bool = False,
    prefix_tokens: torch.Tensor | None = None,  # optional [B, R, C_in] pinned ONLY at t=0
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact bounded-KV-bank single-frame step for `FlashAttention3D` (supports `AsymKV` + `v0_resid`)."""
    B, _one, Hp, Wp, C_in = x_t.shape
    HW = Hp * Wp
    device = x_t.device
    t_rope = step_idx if mixer.temporal_rope else 0

    # Optional frozen t=0 prefix K/V (ONLY encoded once at t == 0 if caller enables `causal_pinned`)
    if step_idx == 0 and prefix_tokens is not None and prefix_tokens.shape[1] > 0:
        assert mixer.wk is not None and mixer.wv is not None
        R = int(prefix_tokens.shape[1])
        kp = mixer.wk(prefix_tokens).view(B, R, mixer.n_kv_heads, mixer.head_dim)
        vp = mixer.wv(prefix_tokens).view(B, R, mixer.n_kv_heads, mixer.head_dim)
        if mixer.use_qk_norm and mixer.k_norm_w is not None:
            kp = _apply_norm_and_3d_rope(kp, mixer.k_norm_w, None, None, mixer.rms_norm_eps, False)
        state.pinned_prefix = (kp, vp)

    # 1. Query projection + Q-norm + RoPE at full resolution (Hp, Wp)
    x_q_flat = x_t.reshape(B, HW, C_in)
    q = mixer.wq(x_q_flat).view(B, HW, mixer.n_heads, mixer.head_dim)
    q_cos: torch.Tensor | None = None
    q_sin: torch.Tensor | None = None
    if mixer.use_3d_rope:
        q_cos, q_sin = mixer._get_rope((1, Hp, Wp), device, t_offset=t_rope)
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, q_cos, q_sin, mixer.rms_norm_eps, False)
    elif mixer.use_qk_norm:
        q = _apply_norm_and_3d_rope(q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, False)

    # 2. Key/Value projection for current frame `t` (t=0 ALWAYS full-res; optional 2x2 AsymKV pool for t > 0)
    assert mixer.wk is not None and mixer.wv is not None
    pool_kv = (
        step_idx > 0
        and asym_kv_mode == "pool_t_gt_0"
        and mixer.asym_kv_pool
        and mixer.asym_kv_stride > 1
        and min(Hp, Wp) >= mixer.asym_kv_min_hw
    )
    if pool_kv:
        s = int(mixer.asym_kv_stride)
        x_4d = x_t[:, 0].permute(0, 3, 1, 2).contiguous()  # [B, C_in, Hp, Wp]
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

    # 3. Exact ResFormer `v0_resid` blend on current frame `t` BEFORE KV bank insertion!
    if v0_resid_t is not None:
        v0_eff = v0_resid_t
        if v0_eff.shape[1] != v_t.shape[1] and pool_kv and v0_eff.shape[1] == HW:
            # Pool unpooled v0_t with identical s x s avg_pool2d if shapes differ
            s = int(mixer.asym_kv_stride)
            v0_4d = (
                v0_eff.reshape(B, Hp, Wp, mixer.n_kv_heads * mixer.head_dim)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            v0_p = F.avg_pool2d(v0_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
            v0_eff = v0_p.permute(0, 2, 3, 1).reshape(B, L_kv_t, mixer.n_kv_heads, mixer.head_dim).contiguous()
        v_t = mixer._apply_v0_resid(v_t, v0_eff, v_resid_lambda)

    v_ret = v_t if return_v_t else None

    # 4. Assemble `[optional_prefix, pinned_t0, dyn_slots..., current_t]` and run SDPA
    k_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []
    if state.pinned_prefix is not None:
        k_parts.append(state.pinned_prefix[0])
        v_parts.append(state.pinned_prefix[1])
    if state.pinned_t0 is not None:
        k_parts.append(state.pinned_t0.k)
        v_parts.append(state.pinned_t0.v)
    for slot in state.dyn_slots:
        k_parts.append(slot.k)
        v_parts.append(slot.v)
    k_parts.append(k_t)
    v_parts.append(v_t)

    k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=1)
    v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)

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
    out_5d = out.view(B, 1, Hp, Wp, out_dim)

    # Stage `(k_t, v_t)` for post-decode quality-aware commit!
    state.pending_kv = (k_t.detach(), v_t.detach())
    return out_5d, v_ret


def _commit_fa3d_slot(
    state: _FA3DBlockState,
    *,
    frame_idx: int,
    fed_pos: int,
    q_score: float,
    k_mem: int,
    eviction_policy: Literal["fifo", "quality", "recent2"],
    mem_recent: int,
    mem_min_gap: int,
) -> None:
    """Commit staged `(k_t, v_t)` into the bounded `K_mem`-slot KV bank (`t=0` ALWAYS pinned!)."""
    if state.pending_kv is None:
        return
    k_t, v_t = state.pending_kv
    state.pending_kv = None

    slot = _KVSlot(frame_idx=int(frame_idx), fed_pos=int(fed_pos), q_score=float(q_score), k=k_t, v=v_t)
    if state.pinned_t0 is None:
        state.pinned_t0 = slot
        return

    cap_dyn = max(0, int(k_mem) - 2)
    if cap_dyn == 0:
        state.dyn_slots.clear()
        return

    state.dyn_slots.append(slot)
    while len(state.dyn_slots) > cap_dyn:
        n_cur = len(state.dyn_slots)
        if eviction_policy == "fifo":
            state.dyn_slots.pop(0)
            continue

        r_prot = max(0, min(int(mem_recent), cap_dyn))
        older_end = n_cur - r_prot
        if older_end <= 0:
            state.dyn_slots.pop(0)
            continue

        if eviction_policy == "recent2":
            # Evict the older slot whose removal best preserves even spacing across older history
            if older_end == 1:
                evict_i = 0
            else:
                # Pick interior slot with smallest combined neighbor distance (keeps endpoints & spread!)
                best_i = 0
                best_span = float("inf")
                for i in range(older_end):
                    left_pos = 0 if i == 0 else state.dyn_slots[i - 1].fed_pos
                    right_pos = state.dyn_slots[i + 1].fed_pos if (i + 1 < n_cur) else state.dyn_slots[i].fed_pos
                    span = float(right_pos - left_pos)
                    if span < best_span:
                        best_span = span
                        best_i = i
                evict_i = best_i
            state.dyn_slots.pop(evict_i)
        else:
            # `quality`: protect `r_prot` most recent slots; among older slots evict lowest quality
            # (with mild redundancy penalty if another higher-quality slot sits within `mem_min_gap`,
            # breaking ties by evicting oldest!)
            min_gap = max(1, int(mem_min_gap))
            evict_i = 0
            worst_key: tuple[float, int] | None = None
            for i in range(older_end):
                si = state.dyn_slots[i]
                redundant = any(
                    (j != i)
                    and (abs(si.fed_pos - state.dyn_slots[j].fed_pos) < min_gap)
                    and (state.dyn_slots[j].q_score >= si.q_score)
                    for j in range(n_cur)
                )
                eff_q = si.q_score - (0.15 if redundant else 0.0)
                key = (eff_q, si.fed_pos)
                if worst_key is None or key < worst_key:
                    worst_key = key
                    evict_i = i
            state.dyn_slots.pop(evict_i)


def _motion_gate_step(
    mg: SAMURAIMotionGate,
    p_mid_t: torch.Tensor,          # [B, 1, Hp, Wp] in [0, 1] (t=0 already pinned to m0_area)
    vis_prob_t: torch.Tensor,       # [B, 1] (t=0 already pinned to 1.0)
    state: _MotionGateState | None,
    *,
    step_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, _MotionGateState]:
    """Exact `O(1)` Kalman recurrence matching `SAMURAIMotionGate.forward` bit-for-bit."""
    B, _one, Hp, Wp = p_mid_t.shape
    out_dtype = _autocast_compute_dtype(p_mid_t)
    yy, xx = mg._get_yx(Hp, Wp, p_mid_t.device)
    yy_b = yy.view(1, 1, Hp, Wp)
    xx_b = xx.view(1, 1, Hp, Wp)

    with torch.amp.autocast(device_type=p_mid_t.device.type, enabled=False):
        p_f = p_mid_t.float().clamp(0.0, 1.0)
        mass = p_f.sum(dim=(-2, -1))  # [B, 1]
        has_mass = mass > 1e-3  # [B, 1]
        mass_safe = mass.clamp_min(1e-4)

        cy = torch.where(has_mass, (p_f * yy_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
        cx = torch.where(has_mass, (p_f * xx_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
        c_cur = torch.stack([cy[:, 0], cx[:, 0]], dim=-1)  # [B, 2]

        dist2_self = (yy_b - cy.view(B, 1, 1, 1)).square() + (xx_b - cx.view(B, 1, 1, 1)).square()
        var_raw = (p_f * dist2_self).sum(dim=(-2, -1)) / mass_safe
        var_cur = torch.where(has_mass, var_raw.clamp(0.01, 0.35), torch.full_like(var_raw, 0.15))[:, 0]  # [B]

        sb2 = mg.log_sigma_base.float().exp().clamp(0.05, 1.0).square()
        sr2 = mg.log_sigma_reappear.float().exp().clamp(0.10, 2.5).square()
        vel_damp = torch.sigmoid(mg.vel_damp_logit.float())
        v_cur = (vis_prob_t.float().clamp(0.0, 1.0) * has_mass.float())[:, 0]  # [B]

        if step_idx == 0 or state is None:
            c_hat = c_cur  # [B, 2]
            se2 = (var_cur + sb2).clamp_min(1e-4)  # [B]
            next_state = _MotionGateState(
                has_t0=has_mass[:, 0],
                c_vis=c_cur,
                c_vis_prev2=c_cur,
                var_vis=var_cur,
                gap=torch.zeros_like(var_cur),
                v_prev=has_mass[:, 0].float(),
                c_prev_step=c_cur,
                var_prev_step=var_cur,
            )
        else:
            # 1. Predict current frame `t` strictly from state at `t - 1` (exact match to lines 19168-19174!)
            vel = (state.c_vis - state.c_vis_prev2).clamp(-0.45, 0.45) * vel_damp
            c_hat = (state.c_vis + state.v_prev.unsqueeze(-1) * vel).clamp(-1.0, 1.0)
            se2 = (
                state.var_vis + sb2 + ((1.0 - state.v_prev) + 0.25 * state.gap).clamp_min(0.0) * sr2
            ).clamp_min(1e-4)

            # 2. Optional Gen 9A adaptive distractor-jump suppression for frame `t`'s update
            v_upd = v_cur
            if mg.adaptive and mg.jump_thresh_logit is not None and mg.jump_suppress_logit is not None:
                jump_dist = torch.sqrt(((c_cur - state.c_prev_step).square().sum(dim=-1)) + 1e-6)
                rad_prev = torch.sqrt(state.var_prev_step.clamp_min(1e-4))
                thresh = 0.25 + 0.50 * torch.sigmoid(mg.jump_thresh_logit.float())
                alpha_sup = torch.sigmoid(mg.jump_suppress_logit.float())
                jump_pen = alpha_sup * torch.sigmoid(8.0 * (jump_dist - (rad_prev + thresh)))
                v_upd = (v_upd * (1.0 - jump_pen)).clamp(0.0, 1.0)

            # 3. Advance exact O(1) linear recurrence `s[t] = (1 - v[t]) * s[t-1] + rhs[t]`
            a_t = 1.0 - v_upd
            c_vis_prev2_new = a_t.unsqueeze(-1) * state.c_vis_prev2 + v_upd.unsqueeze(-1) * state.c_vis
            c_vis_new = a_t.unsqueeze(-1) * state.c_vis + v_upd.unsqueeze(-1) * c_cur
            var_vis_new = a_t * state.var_vis + v_upd * var_cur
            gap_new = a_t * state.gap + a_t
            next_state = _MotionGateState(
                has_t0=state.has_t0,
                c_vis=c_vis_new,
                c_vis_prev2=c_vis_prev2_new,
                var_vis=var_vis_new,
                gap=gap_new,
                v_prev=v_upd,
                c_prev_step=c_cur,
                var_prev_step=var_cur,
            )

        dy = yy_b - c_hat[:, 0].view(B, 1, 1, 1)
        dx = xx_b - c_hat[:, 1].view(B, 1, 1, 1)
        log_g = (-(dy.square() + dx.square()) / (2.0 * se2.view(B, 1, 1, 1))).clamp(-12.0, 0.0)
        has_t0_4d = next_state.has_t0.view(B, 1, 1, 1)
        log_g = torch.where(has_t0_4d, log_g, torch.zeros_like(log_g))
        sig_eff = torch.sqrt(se2).view(B, 1, 1, 1)
        ny = torch.where(has_t0_4d, (dy / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dy))
        nx = torch.where(has_t0_4d, (dx / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dx))
        mot_feats = torch.stack([torch.exp(log_g), ny, nx], dim=-1).to(dtype=out_dtype)
    return mot_feats, log_g, next_state


def _mf_bank_step(
    mf: SelfBootstrappedMultiFrameBank,
    x_mid_t: torch.Tensor,          # [B, 1, Hp, Wp, d_in]
    phi_mid_n_t: torch.Tensor,      # [B, 1, Hp, Wp, C]
    prompt_mask: torch.Tensor | None,
    occ_stats_in_t: torch.Tensor | None,  # [B, 1, 8]
    state: _MFBankState | None,
    *,
    step_idx: int,
    recent_cap: int,
) -> tuple[dict[str, torch.Tensor], _MFBankState]:
    """Exact strictly-causal `O(1)` step for `SelfBootstrappedMultiFrameBank`."""
    B, _one, Hp, Wp, _ = x_mid_t.shape
    N = Hp * Wp
    c_mf = mf.c_mf
    dtype = _autocast_compute_dtype(x_mid_t)

    mid_mask_logits = mf.mid_mask_head(x_mid_t).squeeze(-1)  # [B, 1, Hp, Wp]
    p_mid_raw = torch.sigmoid(mid_mask_logits.float())

    if step_idx == 0 or state is None:
        assert prompt_mask is not None
        m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).float()
        state = _MFBankState(m0_area=m0_2ch[:, 0], m0_max=m0_2ch[:, 1])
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

    conf_logits = mf.mid_occ_head(torch.cat([gap_phi, os_in], dim=-1).to(dtype=x_mid_t.dtype)).squeeze(-1)  # [B, 1]
    conf_raw = torch.sigmoid(conf_logits.float())
    conf = torch.ones_like(conf_raw) if step_idx == 0 else conf_raw  # [B, 1]

    m_mem_cur = torch.stack(
        [p_mid.detach().reshape(B, N), p_mid_max.detach().reshape(B, N)], dim=-1
    )  # [B, N, 2] FP32
    phi_cur_bnc = phi_mf_d[:, 0]  # [B, N, c_mf]
    conf_cur_b = conf[:, 0]       # [B] FP32

    # Select strictly causal `[t_prev_vis, t*_best]` over `s < t` (at t=0, both anchor to frame 0)
    if step_idx == 0 or state.t0_entry is None or state.best_phi is None:
        k_prev = phi_cur_bnc
        m_prev = m_mem_cur * conf_cur_b.square().view(B, 1, 1)
        k_best = phi_cur_bnc
        m_best = m_mem_cur * conf_cur_b.square().view(B, 1, 1)
    else:
        assert state.best_m is not None and state.best_conf is not None
        # Build deduplicated candidate list for `t_prev_vis`: pinned t=0 + recent ring
        cands: list[_MFFrameEntry] = []
        seen_steps: set[int] = set()
        for ent in [state.t0_entry, *state.recent_ring]:
            if ent.step_idx not in seen_steps:
                seen_steps.add(ent.step_idx)
                cands.append(ent)
        # Score each candidate `s < t` per batch element identically to `models.py:19495-19503`
        cand_scores: list[torch.Tensor] = []
        for ent in cands:
            lag = float(max(0, step_idx - 1 - ent.step_idx))
            pen = 0.08 * min(lag, 6.0) + 1e-4 * lag + (0.10 if ent.step_idx == 0 else 0.0)
            cand_scores.append(ent.conf.detach() - pen)
        score_mat = torch.stack(cand_scores, dim=1)  # [B, M_cand]
        best_c_idx = score_mat.argmax(dim=1)  # [B]

        cand_phi = torch.stack([e.phi_mf for e in cands], dim=1)   # [B, M, N, c_mf]
        cand_m = torch.stack([e.m_mem for e in cands], dim=1)      # [B, M, N, 2]
        cand_c = torch.stack([e.conf for e in cands], dim=1)       # [B, M]
        b_ar = torch.arange(B, device=x_mid_t.device)
        k_prev = cand_phi[b_ar, best_c_idx]
        w_prev = cand_c[b_ar, best_c_idx].square().view(B, 1, 1)
        m_prev = cand_m[b_ar, best_c_idx] * w_prev

        # Exact running causal `t*_best` over `0 <= s < t`!
        k_best = state.best_phi
        w_best = state.best_conf.square().view(B, 1, 1)
        m_best = state.best_m * w_best

    k_bank = torch.cat([k_prev, k_best], dim=1)  # [B, 2N, c_mf]
    m_bank = torch.cat([m_prev, m_best], dim=1)  # [B, 2N, 2] FP32
    q_b = phi_cur_bnc  # [B, N, c_mf]

    scale_f = mf.logit_scale.float().exp().clamp(max=50.0)
    z_dust_f = mf.dustbin_cos.float().clamp(-0.5, 0.95) * scale_f
    cos_sim = torch.bmm(q_b, k_bank.transpose(1, 2))  # [B, N, 2N]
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
    dense_mf = torch.cat([p_warp_mf, f_warp_mf, margin, s_fg, p_dust_mf, p_mid_ch], dim=-1).view(
        B, 1, Hp, Wp, c_mf + 6
    )

    if mf.use_ptr_dist_bank:
        raise NotImplementedError(
            "SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True) is not enabled in SlimB+IC2; "
            "extend `_MFFrameEntry` pointer caching if needed."
        )

    # Commit frame `t` into bounded `O(1)` MFBank state AFTER reading strictly causal `s < t`!
    cur_entry = _MFFrameEntry(
        step_idx=int(step_idx),
        phi_mf=phi_cur_bnc.detach(),
        m_mem=m_mem_cur.detach(),
        conf=conf_cur_b.detach(),
    )
    score_cur = conf_cur_b.detach() - (0.05 if step_idx == 0 else 0.0)
    if step_idx == 0 or state.t0_entry is None:
        state.t0_entry = cur_entry
        state.best_phi = cur_entry.phi_mf.clone()
        state.best_m = cur_entry.m_mem.clone()
        state.best_conf = cur_entry.conf.clone()
        state.best_score = score_cur.clone()
        # Keep `t0_entry` permanently separate so `recent_ring` holds ONLY `t >= 1` entries
        # (cap = `recent_cap - 1`): exact parity for `T <= recent_cap` AND strictly constant bytes from `t = recent_cap - 1`!
        state.recent_ring = []
    else:
        assert state.best_score is not None and state.best_phi is not None
        assert state.best_m is not None and state.best_conf is not None
        better = score_cur > state.best_score  # strict `>` matches argmax tie-break toward earlier frames!
        if better.any():
            b3 = better.view(B, 1, 1)
            state.best_phi = torch.where(b3, cur_entry.phi_mf, state.best_phi)
            state.best_m = torch.where(b3, cur_entry.m_mem, state.best_m)
            state.best_conf = torch.where(better, cur_entry.conf, state.best_conf)
            state.best_score = torch.where(better, score_cur, state.best_score)
        cap_non_t0 = max(0, int(recent_cap) - 1)
        if cap_non_t0 > 0:
            state.recent_ring.append(cur_entry)
            if len(state.recent_ring) > cap_non_t0:
                state.recent_ring = state.recent_ring[-cap_non_t0:]

    fg_bg_margin_map = dense_mf[..., c_mf + 2]  # [B, 1, Hp, Wp]
    return {
        "dense": dense_mf,
        "mid_mask_logits": mid_mask_logits.unsqueeze(2),  # [B, 1, 1, Hp, Wp]
        "p_mid": p_mid,
        "conf": conf,
        "conf_logits": conf_logits,
        "fg_bg_margin": fg_bg_margin_map,
    }, state


def _mid_trunk_step(
    mid: MidTrunkDualCorrBlockV3,
    x_t: torch.Tensor,              # [B, 1, Hp, Wp, D]
    prompt_mask: torch.Tensor | None,
    occ_stats_in_t: torch.Tensor,   # [B, 1, 8]
    state: _MidTrunkState,
    *,
    step_idx: int,
    mf_recent_cap: int,
) -> dict[str, Any]:
    """Exact strictly-causal `O(1)` step for `MidTrunkDualCorrBlockV3`."""
    B, _one, Hp, Wp, D = x_t.shape
    N = Hp * Wp
    x_norm = mid.mid_q_norm(x_t)
    phi_mid = mid.mid_to_corr(x_norm)
    phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)

    # 1. AnchorCV2 against cached t=0 anchor
    if step_idx == 0 or state.phi0_mid is None or state.m0_2ch_mid is None:
        assert prompt_mask is not None
        dtype = _autocast_compute_dtype(phi_mid_n)
        state.phi0_mid = phi_mid_n.to(dtype=dtype).reshape(B, 1, N, mid.c_mid).detach()
        state.m0_2ch_mid = (
            _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dtype).detach()
        )
    cv = _anchor_cv_v2_step(mid.anchor_cv_mid, phi_mid_n, state.phi0_mid, state.m0_2ch_mid)
    feats: list[torch.Tensor] = [cv["dense"]]

    # 2. AdjacentFrameCostVolume (`t-1 -> t`)
    if mid.adj_corr_mid is not None:
        if step_idx == 0 or state.phi_prev_mid is None:
            phi_prev = phi_mid_n
        else:
            phi_prev = state.phi_prev_mid
        e_adj, adj_aux = _adj_corr_step(mid.adj_corr_mid, phi_prev, phi_mid_n)
        state.phi_prev_mid = phi_mid_n.detach()
        feats.extend([e_adj, adj_aux])

    # 3. SelfBootstrappedMultiFrameBank
    mid_mask_logits: torch.Tensor | None = None
    p_mid: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    occ_logit_mid: torch.Tensor | None = None
    fg_bg_margin: torch.Tensor | None = None
    if mid.mf_bank is not None:
        mf_out, state.mf_state = _mf_bank_step(
            mid.mf_bank,
            x_norm,
            phi_mid_n,
            prompt_mask,
            occ_stats_in_t,
            state.mf_state,
            step_idx=step_idx,
            recent_cap=mf_recent_cap,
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
            p_mid = _dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float().unsqueeze(1)
        else:
            p_mid = cv["p_warp"][..., 0].float()
    if conf is None:
        pw_max = cv["p_warp"][..., 1].float().amax(dim=(-2, -1)).clamp(0.0, 1.0)
        conf = torch.ones_like(pw_max) if step_idx == 0 else pw_max

    # 4. SAMURAIMotionGate (`O(1)` Kalman recurrence)
    log_g: torch.Tensor | None = None
    if mid.motion_gate is not None:
        mot_feats, log_g, state.motion_state = _motion_gate_step(
            mid.motion_gate, p_mid, conf, state.motion_state, step_idx=step_idx
        )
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


def _dual_path_s4_step(
    mod: DualPathS4PromptSkip,
    f_s4_t: torch.Tensor,           # [B, c4, H4, W4]
    prompt_mask: torch.Tensor | None,
    dec_state: _DecoderState,
    *,
    step_idx: int,
) -> torch.Tensor:
    """Exact single-frame `DualPathS4PromptSkip` using cached `t=0` FG/BG prototypes."""
    B, _c4, H4, W4 = f_s4_t.shape
    out_dtype = _autocast_compute_dtype(f_s4_t)
    is_cl = f_s4_t.is_contiguous(memory_format=torch.channels_last)

    emb_raw = mod.sim_proj(f_s4_t).to(dtype=out_dtype)  # [B, sim_dim, H4, W4]
    sim_dim = int(emb_raw.shape[1])
    emb_nhwc = emb_raw.permute(0, 2, 3, 1).contiguous()
    inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
    with torch.amp.autocast(device_type=f_s4_t.device.type, enabled=False):
        emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
        e_f = emb_norm.float()  # [B, H4, W4, sim_dim]
        if step_idx == 0 or dec_state.fg_proto_s4 is None or dec_state.bg_proto_s4 is None:
            assert prompt_mask is not None
            m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)
            m_fg_hw = m_fg[:, 0].unsqueeze(-1)
            m_bg_hw = m_bg[:, 0].unsqueeze(-1)
            fg_p = (e_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
            bg_p = (e_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
            dec_state.fg_proto_s4 = F.normalize(fg_p, p=2.0, dim=-1, eps=1e-6).detach()
            dec_state.bg_proto_s4 = F.normalize(bg_p, p=2.0, dim=-1, eps=1e-6).detach()

        sim_fg = torch.einsum("bhwc,bc->bhw", e_f, dec_state.fg_proto_s4)
        sim_bg = torch.einsum("bhwc,bc->bhw", e_f, dec_state.bg_proto_s4)
        sim_diff = sim_fg - sim_bg
        if is_cl:
            aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=-1).permute(0, 3, 1, 2).to(dtype=out_dtype)
        else:
            aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=1).to(dtype=out_dtype)
    return f_s4_t + mod.aff_fuse(aff).to(dtype=f_s4_t.dtype)


def _iter_corr_2pass_step(
    ic: DecoderIterCorr2Pass,
    f4_1_t: torch.Tensor,           # [B, d4, H4, W4]
    prompt_mask: torch.Tensor | None,
    occ_logits_t: torch.Tensor,     # [B, 1, 1]
    dec_state: _DecoderState,
    *,
    step_idx: int,
    dyn_decay: float = 1.0,
    ring_proto_fn: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact strictly-causal `O(1)` step for `DecoderIterCorr2Pass` (`FastIC2`)."""
    B, _d4, H4, W4 = f4_1_t.shape
    comp_dtype = _autocast_compute_dtype(f4_1_t)
    f4_1 = f4_1_t if f4_1_t.dtype == comp_dtype else f4_1_t.to(dtype=comp_dtype)

    logits_s4_1 = ic.pass1_mask_head(f4_1)
    p1_raw = torch.sigmoid(logits_s4_1.detach().float())  # [B, 1, H4, W4]
    p1_ent = p1_raw * (1.0 - p1_raw)
    p1_grad = _spatial_grad_mag(p1_raw)

    if ic.fast_v2:
        p_cues_8 = f4_1.new_zeros((B, 8, H4, W4))
        p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
        p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
        p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
        unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_8)
    else:
        p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
        unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_3)
    u1_raw = torch.sigmoid(unc_logits.detach().float())  # [B, 1, H4, W4]

    # CRITICAL: pin ONLY at `t == 0`; at `t > 0` use predicted `occ_p`, `p1_raw`, `u1_raw`!
    if step_idx == 0:
        occ_1 = torch.ones((B, 1, 1, 1, 1), device=f4_1.device, dtype=torch.float32)
        if prompt_mask is not None:
            m0_s4 = _dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1]
        else:
            m0_s4 = p1_raw
        dec_state.ic2_m0_s4 = m0_s4.detach()
        p1_eff = m0_s4.unsqueeze(1)  # [B, 1, 1, H4, W4]
        u1_eff = torch.zeros_like(p1_eff)
    else:
        occ_1 = torch.sigmoid(occ_logits_t.detach().float()).view(B, 1, 1, 1, 1)
        p1_eff = p1_raw.unsqueeze(1)
        u1_eff = u1_raw.unsqueeze(1)

    sem_s8 = ic.s8_sem_proj(f4_1)
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
    c_corr = int(ic.c_corr)

    p1_s8 = F.interpolate(p1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)
    u1_s8 = F.interpolate(u1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)

    with torch.amp.autocast(device_type=sem_s8.device.type, enabled=False):
        phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, 1, c_corr, H8, W8)
        phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()  # [B, 1, H8, W8, c_corr]
        z_aff = phi_s8_f.new_zeros((B, 1, 1, H8, W8))

        if step_idx == 0 or dec_state.ic2_e_fg0 is None or dec_state.ic2_e_bg0 is None:
            if prompt_mask is not None:
                m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
            else:
                m_fg0 = sem_s8.new_zeros((B, 1, H8, W8), dtype=torch.float32)
                m_bg0 = sem_s8.new_ones((B, 1, H8, W8), dtype=torch.float32)
            has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5  # [B, 1, 1, 1]
            has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
            phi0 = phi_s8_f[:, 0]
            e_fg0 = F.normalize(
                (phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg0 = F.normalize(
                (phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            dec_state.ic2_e_fg0 = e_fg0.detach()
            dec_state.ic2_e_bg0 = e_bg0.detach()
            dec_state.ic2_has_fg0 = has_fg0.detach()
            dec_state.ic2_has_bg0 = has_bg0.detach()
            dec_state.ic2_fg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
            dec_state.ic2_fg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)
            dec_state.ic2_bg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
            dec_state.ic2_bg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)

            proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
            sims2 = torch.bmm(phi_bhwc_f.reshape(B, H8 * W8, c_corr), proto_mat2).view(B, 1, H8, W8, 2)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0
        else:
            assert dec_state.ic2_has_fg0 is not None and dec_state.ic2_has_bg0 is not None
            assert dec_state.ic2_fg_dyn_num is not None and dec_state.ic2_fg_dyn_den is not None
            assert dec_state.ic2_bg_dyn_num is not None and dec_state.ic2_bg_dyn_den is not None
            e_fg0 = dec_state.ic2_e_fg0
            e_bg0 = dec_state.ic2_e_bg0
            has_fg0 = dec_state.ic2_has_fg0
            has_bg0 = dec_state.ic2_has_bg0

            # Strictly causal O(1) running dynamic prototype update over frames `1 .. t`
            cert_t = 1.0 - u1_s8  # [B, 1, 1, H8, W8]
            w_fg = p1_s8 * cert_t * occ_1
            p1_dil = F.max_pool2d(p1_s8.reshape(B, 1, H8, W8), kernel_size=9, stride=1, padding=4).view(B, 1, 1, H8, W8)
            w_bg = (p1_dil - p1_s8).clamp(0.0, 1.0) * cert_t

            decay = float(max(1e-4, min(1.0, dyn_decay)))
            fg_num_t = (phi_s8_f * w_fg).sum(dim=(1, 3, 4))  # [B, c_corr]
            fg_den_t = w_fg.sum(dim=(1, 3, 4))               # [B, 1]
            bg_num_t = (phi_s8_f * w_bg).sum(dim=(1, 3, 4))
            bg_den_t = w_bg.sum(dim=(1, 3, 4))

            dec_state.ic2_fg_dyn_num = decay * dec_state.ic2_fg_dyn_num + fg_num_t.detach()
            dec_state.ic2_fg_dyn_den = decay * dec_state.ic2_fg_dyn_den + fg_den_t.detach()
            dec_state.ic2_bg_dyn_num = decay * dec_state.ic2_bg_dyn_num + bg_num_t.detach()
            dec_state.ic2_bg_dyn_den = decay * dec_state.ic2_bg_dyn_den + bg_den_t.detach()

            has_fg_dyn = dec_state.ic2_fg_dyn_den > 1e-3
            has_bg_dyn = dec_state.ic2_bg_dyn_den > 1e-3
            e_fg_dyn_raw = F.normalize(
                dec_state.ic2_fg_dyn_num / dec_state.ic2_fg_dyn_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_bg_dyn_raw = F.normalize(
                dec_state.ic2_bg_dyn_num / dec_state.ic2_bg_dyn_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6
            )
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
            sims4 = torch.bmm(phi_bhwc_f.reshape(B, H8 * W8, c_corr), proto_mat).view(B, 1, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)

        proto_aff_6 = (
            torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2)
            .reshape(B, 6, H8, W8)
            .to(dtype=comp_dtype)
        )
        phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)

    # Exact backward temporal correlation `t -> t-1`
    if step_idx == 0 or dec_state.ic2_phi_prev is None or dec_state.ic2_p1_prev_s8 is None:
        phi_prev = phi_bhwc
        p1_prev_s8 = p1_s8
    else:
        phi_prev = dec_state.ic2_phi_prev
        p1_prev_s8 = dec_state.ic2_p1_prev_s8

    dec_state.ic2_phi_prev = phi_bhwc.detach()
    dec_state.ic2_p1_prev_s8 = p1_s8.detach()

    r = ic.radius
    k2 = (2 * r + 1) ** 2
    with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
        pa_n = phi_bhwc.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
        pb_n = phi_prev.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
        pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
        c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(B, k2, H8, W8)
        c2d_d = c2d_n.to(dtype=comp_dtype)

        top2 = torch.topk(c2d_n, k=2, dim=1).values
        c2d_max = top2[:, 0:1]
        c2d_margin = top2[:, 0:1] - top2[:, 1:2]
        p1_prev_4d = p1_prev_s8.reshape(B, 1, H8, W8)
        p1_prev_u = F.pad(p1_prev_4d, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(B, k2, H8, W8)
        w_adj = torch.softmax(10.0 * c2d_n, dim=1)
        p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
        stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

    if ic.fast_v2:
        assert ic.adj_s8_conv is not None
        e_adj = ic.adj_s8_conv(c2d_d).to(dtype=comp_dtype)
        cat_s8_41 = torch.cat([e_adj, proto_aff_6, stats_3], dim=1)
        up_41 = _bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
        e_adj_s4 = up_41[:, :32]
        aux_s4_9 = up_41[:, 32:]
    else:
        assert ic.adj_s8_mlp is not None
        c4d = F.unfold(c2d_d, kernel_size=3, padding=1).transpose(1, 2).reshape(B, 1, H8, W8, 9 * k2)
        e_adj = ic.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(B, 32, H8, W8).to(dtype=comp_dtype)
        e_adj_s4 = _bilinear_keep_dtype(e_adj, size=(H4, W4))
        aux_s4_9 = _bilinear_keep_dtype(torch.cat([proto_aff_6, stats_3], dim=1), size=(H4, W4))

    p1_eff_flat = p1_eff.reshape(B, 1, H4, W4)
    u1_eff_flat = u1_eff.reshape(B, 1, H4, W4)
    occ_map = occ_1.reshape(B, 1, 1, 1).expand(B, 1, H4, W4)
    s4_cues_5 = torch.cat(
        [
            p1_eff_flat,
            p1_eff_flat * (1.0 - p1_eff_flat),
            u1_eff_flat,
            _spatial_grad_mag(p1_eff_flat),
            occ_map,
        ],
        dim=1,
    ).to(dtype=comp_dtype)

    delta_ring: torch.Tensor | None = None
    if ic.fast_v2:
        if ring_proto_fn is not None:
            ring_2, delta_ring = ring_proto_fn(f4_1, p1_eff_flat)
            ring_2 = ring_2.to(dtype=comp_dtype)
        else:
            ring_2 = f4_1.new_zeros((B, 2, H4, W4))
        tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
        delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, tail_16)
    else:
        tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)
        delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, tail_14)
        if ring_proto_fn is not None:
            _, delta_ring = ring_proto_fn(f4_1, p1_eff_flat)

    gate_map = (0.25 + 0.75 * u1_eff_flat) * ic._pass2_gate
    f4_2 = f4_1_t + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1_t.dtype)
    if delta_ring is not None:
        f4_2 = f4_2 + delta_ring.to(dtype=f4_1_t.dtype)

    return f4_2, logits_s4_1.view(B, 1, 1, H4, W4), unc_logits.view(B, 1, 1, H4, W4)


def _s8_anchor_corr_step(
    mod: FlowGuidedS8AnchorCorr,
    f8_t: torch.Tensor,
    f_s4_t: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    u_flow_s16_t: torch.Tensor | None,
    dec_state: _DecoderState,
    *,
    step_idx: int,
) -> torch.Tensor:
    """Exact single-frame `FlowGuidedS8AnchorCorr` using cached `t=0` `phi0` and `m0_s8`."""
    B = int(f8_t.shape[0])
    H8, W8 = int(f8_t.shape[-2]), int(f8_t.shape[-1])
    dtype = _autocast_compute_dtype(f8_t)
    f_s8 = mod.s8_enc(f_s4_t)
    if f_s8.shape[-2:] != (H8, W8):
        f_s8 = F.interpolate(f_s8, size=(H8, W8), mode="bilinear", align_corners=False)
    C = mod.c_s8
    phi_bt = F.normalize(f_s8.float(), p=2.0, dim=1, eps=1e-6).to(dtype=dtype)
    if step_idx == 0 or dec_state.s8_phi0 is None or dec_state.s8_m0 is None:
        assert prompt_mask is not None
        dec_state.s8_phi0 = phi_bt.detach()
        dec_state.s8_m0 = _dual_area_max_prompt(prompt_mask, H8, W8).to(dtype=dtype).detach()

    phi0 = dec_state.s8_phi0
    m0_s8 = dec_state.s8_m0
    scale = mod.logit_scale.float().exp().clamp(max=40.0)
    r = mod.r_loc
    k2 = mod.k_loc * mod.k_loc
    phi0_u = F.pad(phi0, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).permute(0, 4, 5, 1, 2, 3).reshape(B * H8 * W8, C, k2)
    phi_q = phi_bt.permute(0, 2, 3, 1).reshape(B * H8 * W8, 1, C)
    m0_u = F.pad(m0_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(B, 2, k2, H8, W8)

    with torch.amp.autocast(device_type=f8_t.device.type, enabled=False):
        c_loc_f = torch.matmul(phi_q.float(), phi0_u.float()).view(B, H8, W8, k2).permute(0, 3, 1, 2)
        attn_loc_f = torch.softmax(c_loc_f * scale, dim=1)
        p_s8_loc = torch.einsum("buhw,bmuhw->bmhw", attn_loc_f, m0_u.float()).to(dtype=dtype)
        c_loc = c_loc_f.to(dtype=dtype)
        loc_max = c_loc_f.amax(dim=1, keepdim=True).to(dtype=dtype)

    base_yx = mod._get_base_yx(H8, W8, f8_t.device)
    if u_flow_s16_t is not None:
        Hp, Wp = int(u_flow_s16_t.shape[2]), int(u_flow_s16_t.shape[3])
        u_s8 = F.interpolate(
            u_flow_s16_t.detach().float().permute(0, 1, 4, 2, 3).reshape(B, 2, Hp, Wp),
            size=(H8, W8),
            mode="bilinear",
            align_corners=True,
        )
        src_yx = (base_yx + u_s8).clamp(-1.5, 1.5)
    else:
        src_yx = base_yx.expand(B, -1, -1, -1)
    grid_xy = src_yx.permute(0, 2, 3, 1).flip(-1).contiguous()
    phi0_w = F.normalize(
        F.grid_sample(phi0.float(), grid_xy, mode="bilinear", padding_mode="border", align_corners=True),
        p=2.0,
        dim=1,
        eps=1e-6,
    ).to(dtype=dtype)
    m0_w = F.grid_sample(m0_s8.float(), grid_xy, mode="bilinear", padding_mode="zeros", align_corners=True).to(dtype=dtype)

    with torch.amp.autocast(device_type=f8_t.device.type, enabled=False):
        phi_bt_f = phi_bt.float()
        phi0_wp_f = F.pad(phi0_w.float(), (1, 1, 1, 1))
        m0_wp_f = F.pad(m0_w.float(), (1, 1, 1, 1))
        c_w_list = [(phi_bt_f * phi0_wp_f[:, :, dy : dy + H8, dx : dx + W8]).sum(dim=1) for dy in range(3) for dx in range(3)]
        m_w_list = [m0_wp_f[:, :, dy : dy + H8, dx : dx + W8] for dy in range(3) for dx in range(3)]
        c_warp_f = torch.stack(c_w_list, dim=1)
        attn_w_f = torch.softmax(c_warp_f * scale, dim=1)
        p_s8_warp = (attn_w_f.unsqueeze(1) * torch.stack(m_w_list, dim=2)).sum(dim=2).to(dtype=dtype)
        c_warp = c_warp_f.to(dtype=dtype)
        warp_max = c_warp_f.amax(dim=1, keepdim=True).to(dtype=dtype)

        m_fg = (m0_s8[:, 1:2].float() > 0.05).float()
        m_bg = (1.0 - m_fg).clamp(0.0, 1.0)
        has_fg = m_fg.sum(dim=(-2, -1), keepdim=True) > 0.5
        has_bg = m_bg.sum(dim=(-2, -1), keepdim=True) > 0.5
        p_fg = F.normalize((phi0.float() * m_fg).sum(dim=(-2, -1), keepdim=True) / m_fg.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-4), p=2.0, dim=1, eps=1e-6)
        p_bg = F.normalize((phi0.float() * m_bg).sum(dim=(-2, -1), keepdim=True) / m_bg.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-4), p=2.0, dim=1, eps=1e-6)
        s_fg = torch.where(has_fg, (phi_bt_f * p_fg).sum(dim=1, keepdim=True), torch.zeros((B, 1, H8, W8), device=f8_t.device))
        s_bg = torch.where(has_bg, (phi_bt_f * p_bg).sum(dim=1, keepdim=True), torch.zeros((B, 1, H8, W8), device=f8_t.device))
        s_diff = torch.where(has_fg & has_bg, s_fg - s_bg, torch.zeros_like(s_fg))
        proto_3 = torch.cat([s_fg, s_bg, s_diff], dim=1).to(dtype=dtype)

    corr_cat = torch.cat([c_loc, p_s8_loc, loc_max, c_warp, p_s8_warp, warp_max, proto_3], dim=1)
    return f8_t + mod.fuse(corr_cat).to(dtype=f8_t.dtype) + mod.feat_skip(f_s8.to(dtype=dtype)).to(dtype=f8_t.dtype)


def _decoder_step(
    dec: SimpleFPNSkipDecoder,
    taps_t: Sequence[torch.Tensor],     # list of [B, 1, Hp, Wp, D]
    f_s2_t: torch.Tensor,               # [B, c2, H2, W2]
    f_s4_t: torch.Tensor,               # [B, c4, H4, W4]
    out_hw: tuple[int, int],
    *,
    prompt_mask: torch.Tensor | None,
    frame_rgb_t: torch.Tensor,          # [B, 1, 3, H, W]
    u_flow_s16_t: torch.Tensor | None,  # [B, 1, Hp, Wp, 2]
    occ_stats_t: torch.Tensor | None,   # [B, 1, occ_stats_dim]
    mid_dist_margin_t: torch.Tensor | None,
    dec_state: _DecoderState,
    step_idx: int,
    ic2_dyn_decay: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Exact single-frame (`T=1`, `1x`) `SimpleFPNSkipDecoderV2` execution with cached `t=0`/`t-1` state."""
    B, _one, Hp, Wp, _ = taps_t[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B, dec.dec_dim, Hp, Wp)
        for proj, t in zip(dec.tap_projs, taps_t)
    ]
    f16 = dec.tap_fuse(torch.cat(proj_maps, dim=1))
    if dec.patch_size >= 16:
        if dec.use_fast_2tap_v2:
            f8 = dec.up16_8(f16)
        else:
            f8_up = (
                _bilinear_keep_dtype(f16, scale_factor=2.0)
                if dec._pure_bf16_interp
                else F.interpolate(f16, scale_factor=2.0, mode="bilinear", align_corners=False)
            )
            f8 = dec.up16_8(f8_up)
    else:
        f8 = dec.up16_8(f16)

    # Presence / occlusion head
    f16_occ = f16.detach() if dec.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    gmp = f16_occ.flatten(-2).max(dim=-1).values
    if dec.occ_stats_dim > 0:
        if occ_stats_t is not None:
            os_flat = occ_stats_t.reshape(B, dec.occ_stats_dim).to(dtype=gap.dtype)
        else:
            os_flat = gap.new_zeros((B, dec.occ_stats_dim))
        occ_base_in = torch.cat([gap, gmp, os_flat], dim=-1)
    else:
        occ_base_in = torch.cat([gap, gmp], dim=-1)

    occ_logits: torch.Tensor | None = None
    if not dec.use_occ_head_v2:
        occ_logits = dec.occ_head(occ_base_in).view(B, 1, 1)

    if dec.s8_anchor_corr is not None:
        f8 = _s8_anchor_corr_step(
            dec.s8_anchor_corr, f8, f_s4_t, prompt_mask, u_flow_s16_t, dec_state, step_idx=step_idx
        )

    hr64_lda_stats: torch.Tensor | None = None
    if dec.hr64_ridgelda is not None:
        # Cached t=0 Ridge-LDA step
        lda = dec.hr64_ridgelda
        H8, W8 = int(f8.shape[-2]), int(f8.shape[-1])
        comp_dt = _autocast_compute_dtype(f8)
        d = lda.d_lda
        phi_raw = lda.feat_proj(f_s4_t if f_s4_t.dtype == comp_dt else f_s4_t.to(dtype=comp_dt))
        if phi_raw.shape[-2:] != (H8, W8):
            phi_raw = _bilinear_keep_dtype(phi_raw, size=(H8, W8))
        if step_idx == 0 and prompt_mask is not None:
            f8, hr64_lda_stats = lda(f8, f_s4_t, prompt_mask, B, 1)
            # Cache t=0 LDA params cleanly for t > 0
            with torch.amp.autocast(device_type=f8.device.type, enabled=False):
                phi_f = _safe_l2_normalize(phi_raw.float(), dim=1, eps=1e-4)
                phi0 = phi_f.permute(0, 2, 3, 1).reshape(B, H8 * W8, d)
                m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
                m_fg_f, m_bg_f = m_fg0.reshape(B, H8 * W8), m_bg0.reshape(B, H8 * W8)
                n_fg, n_bg = m_fg_f.sum(dim=-1, keepdim=True), m_bg_f.sum(dim=-1, keepdim=True)
                valid = (n_fg > 0.5) & (n_bg > 0.5)
                w_fg, w_bg = m_fg_f / n_fg.clamp_min(1.0), m_bg_f / n_bg.clamp_min(1.0)
                mu_fg = torch.bmm(w_fg.unsqueeze(1), phi0).squeeze(1)
                mu_bg = torch.bmm(w_bg.unsqueeze(1), phi0).squeeze(1)
                diff_bg = (phi0 - mu_bg.unsqueeze(1)) * torch.sqrt(w_bg.clamp_min(0.0)).unsqueeze(-1)
                sigma_bg = torch.bmm(diff_bg.transpose(1, 2), diff_bg)
                lam = F.softplus(lda.log_ridge.float()).clamp(1e-2, 10.0)
                eye = torch.eye(d, device=f8.device, dtype=torch.float32).unsqueeze(0)
                L_chol = torch.linalg.cholesky(sigma_bg + lam * eye)
                w_lda = _safe_l2_normalize(
                    torch.where(valid, torch.cholesky_solve((mu_fg - mu_bg).unsqueeze(-1), L_chol).squeeze(-1), 0.0),
                    dim=-1,
                    eps=1e-4,
                )
                s_lda0 = torch.where(valid.unsqueeze(-1), torch.einsum("bnd,bd->bn", phi0, w_lda), 0.0)
                hy, hx = max(1, H8 // 2), max(1, W8 // 2)
                q_masks = torch.zeros((4, H8, W8), device=f8.device, dtype=torch.float32)
                q_masks[0, :hy, :hx] = 1.0
                q_masks[1, :hy, hx:] = 1.0
                q_masks[2, hy:, :hx] = 1.0
                q_masks[3, hy:, hx:] = 1.0
                q_w = (m_fg0 * q_masks.unsqueeze(0)).reshape(B, 4, H8 * W8)
                q_sum = q_w.sum(dim=-1, keepdim=True)
                fg_p = _safe_l2_normalize(
                    torch.where(valid.unsqueeze(1), torch.where(q_sum > 0.5, torch.bmm(q_w / q_sum.clamp_min(1.0), phi0), mu_fg.unsqueeze(1).expand(B, 4, d)), 0.0),
                    dim=-1,
                    eps=1e-4,
                )
                k_neg = min(8, H8 * W8)
                bg_sc = torch.where(m_bg_f > 0.5, s_lda0, torch.full_like(s_lda0, -1e4))
                neg_idx = torch.topk(bg_sc, k=k_neg, dim=-1).indices
                neg_p = torch.gather(phi0, 1, neg_idx.unsqueeze(-1).expand(B, k_neg, d))
                if k_neg < 8:
                    neg_p = F.pad(neg_p, (0, 0, 0, 8 - k_neg))
                neg_p = _safe_l2_normalize(torch.where(valid.unsqueeze(1), neg_p, 0.0), dim=-1, eps=1e-4)
                dec_state.lda_w = w_lda.detach()
                dec_state.lda_all_p = torch.cat([fg_p, neg_p], dim=1).detach()
                dec_state.lda_valid = valid.detach()
        elif dec_state.lda_w is not None and dec_state.lda_all_p is not None and dec_state.lda_valid is not None:
            with torch.amp.autocast(device_type=f8.device.type, enabled=False):
                phi_btnc = _safe_l2_normalize(phi_raw.float(), dim=1, eps=1e-4).permute(0, 2, 3, 1).reshape(B, H8 * W8, d)
                valid = dec_state.lda_valid
                s_lda = torch.where(valid.unsqueeze(-1), torch.einsum("bnd,bd->bn", phi_btnc, dec_state.lda_w), 0.0)
                sims12 = torch.where(
                    valid.view(B, 1, 1), torch.bmm(phi_btnc, dec_state.lda_all_p.transpose(1, 2)), torch.zeros((B, H8 * W8, 12), device=f8.device)
                )
                s_fg4, s_neg8 = sims12[..., :4], sims12[..., 4:]
                s_fg_max = s_fg4.amax(dim=-1, keepdim=True)
                s_neg_max = s_neg8.amax(dim=-1, keepdim=True)
                s_neg_mean = s_neg8.mean(dim=-1, keepdim=True)
                margin_fg_neg = s_fg_max - s_neg_max
                margin_lda_neg = s_lda.unsqueeze(-1) - s_neg_max
                feat_16 = torch.cat(
                    [s_lda.unsqueeze(-1), s_fg4, s_fg_max, s_neg_max, s_neg_mean, margin_fg_neg, margin_lda_neg, s_neg8[..., :6]],
                    dim=-1,
                ).reshape(B, H8, W8, 16).permute(0, 3, 1, 2).contiguous()
                k_top = min(16, H8 * W8)
                hr64_lda_stats = torch.stack(
                    [s_lda.amax(dim=-1), torch.topk(s_lda, k=k_top, dim=-1).values.mean(dim=-1), margin_fg_neg.squeeze(-1).amax(dim=-1), (s_lda > 0.25).float().mean(dim=-1)],
                    dim=-1,
                ).unsqueeze(1)
            f8 = f8 + lda.out_proj(feat_16.to(dtype=comp_dt)).to(dtype=f8.dtype)

    if dec.use_occ_head_v2:
        lda_flat = hr64_lda_stats.reshape(B, 4).to(dtype=gap.dtype) if hr64_lda_stats is not None else gap.new_zeros((B, 4))
        md_flat = (
            mid_dist_margin_t.detach().float().reshape(B, -1).amax(dim=-1, keepdim=True).to(dtype=gap.dtype)
            if mid_dist_margin_t is not None
            else gap.new_zeros((B, 1))
        )
        s8m_flat = gap.new_zeros((B, 1))
        occ_logits = dec.occ_head(torch.cat([occ_base_in, lda_flat, md_flat, s8m_flat], dim=-1)).view(B, 1, 1)
    assert occ_logits is not None

    f_s4_eff = f_s4_t
    if dec.s4_prompt_skip is not None:
        f_s4_eff = _dual_path_s4_step(dec.s4_prompt_skip, f_s4_eff, prompt_mask, dec_state, step_idx=step_idx)

    need_f4_up = (not dec.use_fast_2tap_v2) or (
        dec.devos_skip is not None and not getattr(dec.devos_skip, "fast_v2", False)
    )
    f4_up: torch.Tensor | None = None
    if need_f4_up:
        f4_up = (
            _bilinear_keep_dtype(f8, size=f_s4_eff.shape[-2:])
            if dec._pure_bf16_interp
            else F.interpolate(f8, size=f_s4_eff.shape[-2:], mode="bilinear", align_corners=False)
        )
    if dec.devos_skip is not None:
        f_s4_eff = dec.devos_skip(f8, f4_up, f_s4_eff)
    if dec.use_fast_2tap_v2:
        f4 = dec.fuse_s4[1](dec.fuse_s4[0](f8, f_s4_eff))
    else:
        assert f4_up is not None
        f4 = _seq_forward_zero_cat(dec.fuse_s4, f4_up, f_s4_eff)

    if dec.iter_corr is not None:
        f4, _p1_s4, _unc = _iter_corr_2pass_step(
            dec.iter_corr,
            f4,
            prompt_mask,
            occ_logits,
            dec_state,
            step_idx=step_idx,
            dyn_decay=ic2_dyn_decay,
            ring_proto_fn=dec.ring_proto_s4,
        )
    elif dec.ring_proto_s4 is not None:
        _, delta_ring = dec.ring_proto_s4(f4, None)
        f4 = f4 + delta_ring.to(dtype=f4.dtype)

    if dec.pixelshuffle_4x is not None:
        logits_full = dec.pixelshuffle_4x(f4, f_s2_t, out_hw, frames_rgb=frame_rgb_t)
    elif dec.convex_up is not None:
        logits_full = dec.convex_up(f4, f_s2_t, out_hw)
    else:
        assert dec.fuse_s2 is not None
        if dec.use_fast_2tap_v2:
            f2 = dec.fuse_s2[0](f4, f_s2_t)
            for i in range(1, len(dec.fuse_s2)):
                f2 = dec.fuse_s2[i](f2)
        else:
            f2_up = (
                _bilinear_keep_dtype(f4, size=f_s2_t.shape[-2:])
                if dec._pure_bf16_interp
                else F.interpolate(f4, size=f_s2_t.shape[-2:], mode="bilinear", align_corners=False)
            )
            f2 = _seq_forward_zero_cat(dec.fuse_s2, f2_up, f_s2_t)
        if isinstance(dec.s2_convex_up, SobelBoundaryConvexUpsample2x):
            logits_full = dec.s2_convex_up(f2, out_hw, frames_rgb=frame_rgb_t)
        elif dec.s2_convex_up is not None:
            logits_full = dec.s2_convex_up(f2, out_hw)
        else:
            assert dec.mask_head is not None
            logits_full = F.interpolate(dec.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)

    return {
        "mask_logits": logits_full.view(B, 1, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits.view(B, 1, 1),
    }


def _compute_causal_quality_from_logits(
    mask_logit_hw: torch.Tensor,
    occ_logit: float,
    prompt_area_in: int,
) -> tuple[float, float, int]:
    """Exact replica of `eval_vos_streaming.py:compute_frame_quality` (zero external dependency)."""
    occ_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit))))))
    prob = torch.sigmoid(mask_logit_hw.float())
    fg = prob >= 0.5
    area = int(fg.sum().item())
    if area < 4:
        return 0.0, occ_prob, area
    if prompt_area_in > 0 and (area < 0.25 * prompt_area_in or area > 4.0 * prompt_area_in):
        return 0.0, occ_prob, area
    conf = float(prob[fg].mean().item())
    return float(occ_prob * conf), occ_prob, area


# =============================================================================
# 3. `StatefulVOSStreamer` — True `O(1)` Frame-by-Frame Live-Video Streamer
# =============================================================================


class StatefulVOSStreamer:
    """Exact `O(1)`-memory stateful live-video streamer for `CorrHyena4DV3` (`causal_temporal=True`, +/- `ALF`).

    Usage:
        streamer = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=8))
        out0 = streamer.reset(frame_0, prompt_mask)    # encodes t=0 ONCE (1x)
        for t in range(1, T):
            out_t = streamer.step(frame_t)             # encodes ONLY frame_t (1x, T=1!)
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: StatefulStreamConfig | None = None,
    ) -> None:
        raw_model = getattr(model, "_orig_mod", model)
        if not isinstance(raw_model, CorrHyena4DV3):
            raise TypeError(f"StatefulVOSStreamer expects CorrHyena4DV3, got {type(raw_model).__name__}")
        self.model: CorrHyena4DV3 = raw_model
        self.cfg = cfg if cfg is not None else StatefulStreamConfig()
        if int(self.cfg.k_mem) < 2:
            raise ValueError(f"k_mem must be >= 2 (pinned t=0 + current), got {self.cfg.k_mem}")
        if (not bool(getattr(raw_model.config, "causal_temporal", False))) and (not bool(self.cfg.allow_non_causal)):
            raise ValueError(
                "StatefulVOSStreamer requires a model with config.causal_temporal=True "
                "(got causal_temporal=False; pass allow_non_causal=True only for synthetic diagnostics)."
            )
        self._state: _StreamerState | None = None

    @property
    def is_initialized(self) -> bool:
        return self._state is not None

    @property
    def step_count(self) -> int:
        return 0 if self._state is None else int(self._state.step_idx)

    def _get_alf(self) -> Any | None:
        alf = getattr(self.model, "alf", None)
        if alf is not None and bool(getattr(alf, "active", False)) and getattr(alf.cfg, "mode", "none") != "none":
            return alf
        return None

    def _use_causal_pinned_prefix(self) -> bool:
        if self.cfg.prefix_mode == "off":
            return False
        if self.cfg.prefix_mode == "causal_pinned":
            return bool(self.model.anchor_tok is not None or self.model.registers is not None)
        # `auto`: `off` (matches `alf_module.py:453` under causal_temporal=True and R=0 causal models)
        return False

    def clear(self) -> None:
        """Drop all cached state immediately (guarantees 0.0 cross-object leakage)."""
        self._state = None

    @staticmethod
    def _normalize_frame_shape(frame: torch.Tensor) -> torch.Tensor:
        if frame.ndim == 3:
            return frame.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]
        if frame.ndim == 4:
            return frame.unsqueeze(1)               # [B, 1, 3, H, W]
        if frame.ndim == 5 and frame.shape[1] == 1:
            return frame
        raise ValueError(f"Expected frame shaped [3,H,W], [B,3,H,W], or [B,1,3,H,W], got {tuple(frame.shape)}")

    @staticmethod
    def _normalize_prompt_shape(prompt_mask: torch.Tensor, B: int) -> torch.Tensor:
        if prompt_mask.ndim == 2:
            pm = prompt_mask.unsqueeze(0).unsqueeze(0)
        elif prompt_mask.ndim == 3:
            pm = prompt_mask.unsqueeze(1) if prompt_mask.shape[0] == B else prompt_mask.unsqueeze(0)
        elif prompt_mask.ndim == 4:
            pm = prompt_mask
        else:
            raise ValueError(f"Expected 2D/3D/4D prompt_mask, got {tuple(prompt_mask.shape)}")
        if pm.shape[0] != B or pm.shape[1] != 1:
            raise ValueError(f"Prompt mask shape {tuple(pm.shape)} incompatible with B={B}, K=1")
        return pm

    def _encode_pre_trunk_single(
        self,
        frame_5d: torch.Tensor,          # [B, 1, 3, H, W]
        prompt_mask: torch.Tensor | None,
        state: _StreamerState,
        *,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor | None]:
        """Run `stem + patch_embed + corr_enc + anchor_cv_in + adj_corr_in` on `T=1`."""
        m = self.model
        B, _one, C_rgb, H, W = frame_5d.shape
        x_rgb = frame_5d.reshape(B, C_rgb, H, W)

        if step_idx == 0:
            assert prompt_mask is not None
            f_s2, f_s4 = m.stem(frame_5d, prompt_mask)
            x = m.patch_embed(frame_5d, prompt_mask)
        else:
            # Exact `t > 0` stem path (NO prompt_s4 injection!)
            stem = m.stem
            x_in = x_rgb.to(memory_format=torch.channels_last) if getattr(stem, "_channels_last_input", False) else x_rgb
            f_s2 = stem.s2_blk(stem.s2_in(x_in))
            f_s4 = stem.s4_blk(stem.s4_in(f_s2))
            # Exact `t > 0` patch_embed path (`prop_frame_emb`, NO `prompt_proj`!)
            pe = m.patch_embed
            p = pe.patch_size
            if pe._can_use_patch_linear(pe.rgb_proj, p, H, W):
                Hp_e, Wp_e = H // p, W // p
                x_raw = pe._patch_conv2d_linear(pe.rgb_proj, x_rgb, p).view(B, 1, Hp_e, Wp_e, pe.rgb_proj.out_channels)
            else:
                x_raw = pe.rgb_proj(x_rgb)
                Hp_e, Wp_e = int(x_raw.shape[-2]), int(x_raw.shape[-1])
                x_raw = x_raw.view(B, 1, -1, Hp_e, Wp_e).permute(0, 1, 3, 4, 2).contiguous()
            x = x_raw + pe.prop_frame_emb.to(dtype=x_raw.dtype)

        Hp, Wp = int(x.shape[2]), int(x.shape[3])
        N = Hp * Wp

        # Optional frozen causal `t=0` prefix tokens
        prefix_t0: torch.Tensor | None = None
        if step_idx == 0 and self._use_causal_pinned_prefix():
            assert prompt_mask is not None
            parts: list[torch.Tensor] = []
            if m.anchor_tok is not None:
                parts.append(m.anchor_tok.encode(f_s4, prompt_mask).to(dtype=x.dtype))
            if m.registers is not None:
                parts.append(m.registers.expand(B, -1, -1).to(dtype=x.dtype))
            if parts:
                prefix_t0 = torch.cat(parts, dim=1)

        # Input dual-time correspondence (`corr_enc` + `anchor_cv_in` + `adj_corr_in`)
        phi_map = m.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, 1, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        if step_idx == 0 or state.phi0_in is None or state.m0_2ch_in is None:
            assert prompt_mask is not None
            dt = _autocast_compute_dtype(phi_in_n)
            state.phi0_in = phi_in_n.to(dtype=dt).reshape(B, 1, N, phi_in_n.shape[-1]).detach()
            state.m0_2ch_in = (
                _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dt).detach()
            )
            phi_prev = phi_in_n
        else:
            assert state.phi_prev_in is not None
            phi_prev = state.phi_prev_in

        cv_in = _anchor_cv_v2_step(m.anchor_cv_in, phi_in_n, state.phi0_in, state.m0_2ch_in)
        e_adj_in, adj_aux_in = _adj_corr_step(m.adj_corr_in, phi_prev, phi_in_n)
        state.phi_prev_in = phi_in_n.detach()

        corr_normed = m.corr_in_norm(torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1))
        corr_delta = torch.tanh(m.gamma_in.to(dtype=x.dtype)) * m.corr_to_trunk(corr_normed)
        x_init = x + corr_delta
        return f_s2, f_s4, x_init, cv_in, prefix_t0

    @torch.inference_mode()
    def _run_single_tick(
        self,
        frame_5d: torch.Tensor,          # [B, 1, 3, H, W]
        prompt_mask: torch.Tensor | None,
        state: _StreamerState,
        *,
        step_idx: int,
        frame_idx: int,
    ) -> dict[str, Any]:
        """Execute ONE strictly-causal single-frame tick (`T=1`, `1x` encode across all submodules)."""
        m = self.model
        alf = self._get_alf()
        B, _one, _C3, H, W = frame_5d.shape

        # 1. Pre-trunk (`1x` frame encode)
        f_s2, f_s4, x_init, cv_in, prefix_t0 = self._encode_pre_trunk_single(
            frame_5d, prompt_mask, state, step_idx=step_idx
        )
        Hp, Wp, C_dim = int(x_init.shape[2]), int(x_init.shape[3]), int(x_init.shape[4])
        N_sp = Hp * Wp

        u_flow_s16 = cv_in["u_flow"]
        occ_stats_in = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None
        mid_vis_gate: torch.Tensor | None = None
        mid_occ_logit: torch.Tensor | None = None
        mid_dist_margin: torch.Tensor | None = None

        # 2. ALF Path 1: Input Injection (`t >= 1` using cached `z_{t-1}`)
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

        # 3. Trunk blocks `0 .. L-1` (`1x` single pass!)
        for b_idx, blk in enumerate(m.blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            need_v0 = bool(m.use_value_resid and (b_idx == m.first_a_idx))

            # ---- Sublayer 2*b_idx: Mixer (+ ALF Path 2 mix if active and t > 0) ----
            if alf is not None and alf_prev is not None:
                h_mix_sp = alf.mix_single_frame_sublayer(
                    2 * b_idx, x_sp, alf_prev.pv, alf_prev.ps, norm_weight=None
                )
            else:
                h_mix_sp = x_sp
            h_mix_5d = orig_blk.norm1(h_mix_sp.reshape(B, 1, Hp, Wp, C_dim))

            if blk_kind == "H":
                h_st = state.hyena_states.setdefault(b_idx, _HyenaBlockState())
                f_mix_5d = _hyena_step(
                    orig_blk.mixer,
                    h_mix_5d,
                    h_st,
                    step_idx=step_idx,
                    max_hist=hyena_hist,
                    prompt_mask=prompt_mask,
                )
            elif blk_kind == "G":
                g_st = state.gdn2_states.setdefault(b_idx, _GDN2BlockState())
                pass_vis = mid_vis_gate if getattr(orig_blk, "_gdn2_accepts_vis", False) else None
                pass_occ = mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None
                pref_arg = orig_blk.norm1(prefix_t0) if (step_idx == 0 and prefix_t0 is not None) else None
                f_mix_5d = _gdn2_step(
                    orig_blk.mixer,
                    h_mix_5d,
                    g_st,
                    step_idx=step_idx,
                    occ_logit=pass_occ,
                    frame_vis=pass_vis,
                    prefix_tokens=pref_arg,
                )
            elif blk_kind == "A":
                a_st = state.fa3d_states.setdefault(b_idx, _FA3DBlockState())
                use_v0_here = bool(orig_blk.use_value_resid and v0_t is not None)
                pref_arg = orig_blk.norm1(prefix_t0) if (step_idx == 0 and prefix_t0 is not None) else None
                f_mix_5d, v_cap = _fa3d_step(
                    orig_blk.mixer,
                    h_mix_5d,
                    a_st,
                    step_idx=step_idx,
                    asym_kv_mode=self.cfg.asym_kv_mode,
                    v0_resid_t=(v0_t if use_v0_here else None),
                    v_resid_lambda=(orig_blk.v_resid_logit if use_v0_here else None),
                    return_v_t=need_v0,
                    prefix_tokens=pref_arg,
                )
                if need_v0 and v_cap is not None:
                    v0_t = v_cap
            else:
                raise NotImplementedError(f"Unsupported block kind {blk_kind!r} in StatefulVOSStreamer")

            f_mix = f_mix_5d.reshape(B, 1, N_sp, C_dim)
            x_sp = x_sp + f_mix
            if alf is not None:
                slots_t.append(f_mix)

            # ---- Sublayer 2*b_idx + 1: MLP (+ ALF Path 2 mix + norm2) ----
            raw_n2_eps = getattr(orig_blk.norm2, "eps", 1e-6)
            norm2_eps_f = 1e-6 if raw_n2_eps is None else float(raw_n2_eps)
            if alf is not None and alf_prev is not None:
                h_mlp_norm = alf.mix_single_frame_sublayer(
                    2 * b_idx + 1,
                    x_sp,
                    alf_prev.pv,
                    alf_prev.ps,
                    norm_weight=orig_blk.norm2.weight,
                    norm_eps=norm2_eps_f,
                )
            else:
                h_mlp_norm = orig_blk.norm2(x_sp)

            f_mlp = orig_blk.forward_mlp_delta_normed(h_mlp_norm.reshape(B, N_sp, C_dim)).reshape(B, 1, N_sp, C_dim)
            x_sp = x_sp + f_mlp
            if alf is not None:
                slots_t.append(f_mlp)

            # ---- MidPointRequery after block `mid_requery_idx` ----
            if b_idx == m.mid_requery_idx and m.mid_corr_block is not None:
                x_5d = x_sp.reshape(B, 1, Hp, Wp, C_dim)
                mid_out = _mid_trunk_step(
                    m.mid_corr_block,
                    x_5d,
                    prompt_mask,
                    occ_stats_in,
                    state.mid_state,
                    step_idx=step_idx,
                    mf_recent_cap=mf_cap,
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

        # 4. Update `ALF` 1-pass causal slot cache (`z_top` is strictly pre-`norm_f`!)
        if alf is not None:
            pv_next, ps_next, dx_next = alf.prepare_single_frame_state(slots_t, x_sp)
            state.alf_state = _ALFState(
                pv=pv_next.detach() if pv_next is not None else None,
                ps=ps_next.detach() if ps_next is not None else None,
                dx_embed=dx_next.detach() if dx_next is not None else None,
            )

        # 5. Decode `T=1` current frame (`1x`)
        occ_stats = torch.cat([occ_stats_in, occ_stats_mid], dim=-1) if occ_stats_mid is not None else occ_stats_in
        dec_out = _decoder_step(
            m.decoder,
            taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=prompt_mask,
            frame_rgb_t=frame_5d,
            u_flow_s16_t=u_flow_s16,
            occ_stats_t=occ_stats,
            mid_dist_margin_t=mid_dist_margin,
            dec_state=state.dec_state,
            step_idx=step_idx,
            ic2_dyn_decay=self.cfg.ic2_dyn_decay,
        )

        # 6. Compute causal frame quality & commit FA3D KV slots (bounded `O(1)`!)
        ml_0 = dec_out["mask_logits"][0, 0, 0]
        ol_0 = float(dec_out["occ_logits"][0, 0, 0].item())
        q_score, occ_prob, pred_area = _compute_causal_quality_from_logits(ml_0, ol_0, state.prompt_area_in)
        if step_idx == 0:
            q_score = 1.0
        for a_st in state.fa3d_states.values():
            _commit_fa3d_slot(
                a_st,
                frame_idx=frame_idx,
                fed_pos=step_idx,
                q_score=q_score,
                k_mem=self.cfg.k_mem,
                eviction_policy=self.cfg.eviction_policy,
                mem_recent=self.cfg.mem_recent,
                mem_min_gap=self.cfg.mem_min_gap,
            )

        # Collect KV slot indices from first A block for diagnostics
        first_a_st = state.fa3d_states.get(m.first_a_idx)
        retained_indices: list[int] = []
        if first_a_st is not None:
            if first_a_st.pinned_t0 is not None:
                retained_indices.append(first_a_st.pinned_t0.frame_idx)
            retained_indices.extend(s.frame_idx for s in first_a_st.dyn_slots)

        state.step_idx = step_idx + 1
        dec_out["info"] = {
            "step_idx": int(step_idx),
            "frame_idx": int(frame_idx),
            "q_score": float(q_score),
            "occ_prob": float(occ_prob),
            "pred_area_in": int(pred_area),
            "kv_slots_stored": len(retained_indices),
            "mem_indices": retained_indices,
            "window_len": min(self.cfg.k_mem, step_idx + 1),
        }
        return dec_out

    @torch.inference_mode()
    def reset(
        self,
        prompt_frame: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        prompt_frame_idx: int = 0,
    ) -> dict[str, Any]:
        """Reset ALL state and encode `t = 0` ONCE (`1x` frame encode)."""
        self.clear()
        frame_5d = self._normalize_frame_shape(prompt_frame)
        B, _one, _C3, H, W = frame_5d.shape
        if B > 1 and self.cfg.eviction_policy == "quality":
            raise ValueError(
                "StatefulVOSStreamer.reset() with B > 1 is unsupported under eviction_policy='quality' "
                "(each clip has distinct quality/eviction trajectories); call run_clip() or stream B=1 per object."
            )
        pm_4d = self._normalize_prompt_shape(prompt_mask, B).to(device=frame_5d.device, dtype=torch.float32)
        p = int(self.model.config.patch_size)
        prompt_area = int((pm_4d[0, 0] > 0.5).sum().item())
        self._state = _StreamerState(
            batch_size=B,
            img_hw=(H, W),
            grid_hw=(H // p, W // p),
            prompt_area_in=prompt_area,
            step_idx=0,
        )
        return self._run_single_tick(
            frame_5d, pm_4d, self._state, step_idx=0, frame_idx=int(prompt_frame_idx)
        )

    @torch.inference_mode()
    def step(
        self,
        frame_t: torch.Tensor,
        *,
        frame_idx: int | None = None,
    ) -> dict[str, Any]:
        """Encode ONLY the incoming single frame `frame_t` (`T = 1`, `1x` encode) in `O(1)` memory."""
        if self._state is None:
            raise RuntimeError("StatefulVOSStreamer.reset(prompt_frame, prompt_mask) must be called before step()")
        frame_5d = self._normalize_frame_shape(frame_t)
        B, _one, _C3, H, W = frame_5d.shape
        if B != self._state.batch_size or (H, W) != self._state.img_hw:
            raise ValueError(
                f"Frame shape {(B, H, W)} != initialized {(self._state.batch_size, *self._state.img_hw)}"
            )
        cur_step = self._state.step_idx
        f_idx = cur_step if frame_idx is None else int(frame_idx)
        return self._run_single_tick(frame_5d, None, self._state, step_idx=cur_step, frame_idx=f_idx)

    @torch.inference_mode()
    def run_clip(
        self,
        frames: torch.Tensor,            # [B, T, 3, H, W]
        prompt_mask: torch.Tensor,       # [B, 1, H, W]
    ) -> dict[str, torch.Tensor]:
        """Convenience rollout over a `[B, T, 3, H, W]` clip using `reset()` + `T-1` `step()` calls.

        When `B > 1` and `eviction_policy == "quality"`, each clip in the batch has its own
        independent occlusion/quality trajectory and KV eviction schedule, so we run per-clip `B=1`
        streams to guarantee bit-for-bit batch invariance (zero cross-sample eviction contamination).
        """
        B, T = int(frames.shape[0]), int(frames.shape[1])
        if B > 1 and self.cfg.eviction_policy == "quality":
            b_mls: list[torch.Tensor] = []
            b_ols: list[torch.Tensor] = []
            for b in range(B):
                res_b = self.run_clip(frames[b : b + 1], prompt_mask[b : b + 1])
                b_mls.append(res_b["mask_logits"])
                b_ols.append(res_b["occ_logits"])
            return {
                "mask_logits": torch.cat(b_mls, dim=0),  # [B, T, 1, H, W]
                "occ_logits": torch.cat(b_ols, dim=0),   # [B, T, 1]
            }
        out0 = self.reset(frames[:, 0], prompt_mask, prompt_frame_idx=0)
        mls = [out0["mask_logits"]]
        ols = [out0["occ_logits"]]
        for t in range(1, T):
            ot = self.step(frames[:, t], frame_idx=t)
            mls.append(ot["mask_logits"])
            ols.append(ot["occ_logits"])
        return {
            "mask_logits": torch.cat(mls, dim=1),  # [B, T, 1, H, W]
            "occ_logits": torch.cat(ols, dim=1),   # [B, T, 1]
        }

    def state_breakdown(self) -> dict[str, int]:
        """Exact live cached state bytes broken down by every architectural component."""
        if self._state is None:
            return {
                "pre_trunk": 0,
                "hyena": 0,
                "gdn2": 0,
                "fa3d_kv": 0,
                "mid_trunk": 0,
                "alf": 0,
                "decoder": 0,
                "total_bytes": 0,
            }
        st = self._state
        b_pre = _tensor_nbytes((st.phi0_in, st.m0_2ch_in, st.phi_prev_in))
        b_hyena = _tensor_nbytes(st.hyena_states)
        b_gdn2 = _tensor_nbytes(st.gdn2_states)
        b_fa3d = _tensor_nbytes(st.fa3d_states)
        b_mid = _tensor_nbytes(st.mid_state)
        b_alf = _tensor_nbytes(st.alf_state)
        b_dec = _tensor_nbytes(st.dec_state)
        tot = b_pre + b_hyena + b_gdn2 + b_fa3d + b_mid + b_alf + b_dec
        return {
            "pre_trunk": b_pre,
            "hyena": b_hyena,
            "gdn2": b_gdn2,
            "fa3d_kv": b_fa3d,
            "mid_trunk": b_mid,
            "alf": b_alf,
            "decoder": b_dec,
            "total_bytes": tot,
        }

    def state_bytes(self) -> int:
        """Total live cached state bytes across all submodules."""
        return int(self.state_breakdown()["total_bytes"])


# =============================================================================
# 4. Analytical & Meta `128M` / `400M` `O(1)` State Footprint Audit
# =============================================================================


def compute_theoretical_state_footprint(
    *,
    d_model: int = 1024,
    n_hyena: int = 2,
    n_gdn2: int = 2,
    n_fa3d: int = 4,
    head_dim: int = 128,
    img_size: int = 512,
    patch_size: int = 16,
    k_mem: int = 8,
    hyena_history: int | None = None,
    asym_kv: bool = False,
    asym_stride: int = 2,
    alf_mode: Literal["none", "alf_win4", "alf_full"] = "alf_win4",
    c_corr_in: int = 192,
    c_corr_mid: int = 192,
    c_mf: int = 128,
    c_ic2: int = 64,
    kernel_groups: int = 128,
    batch_size: int = 1,
    cache_dtype_bytes: int = 2,  # 2 = BF16, 4 = FP32
) -> dict[str, Any]:
    """Compute exact steady-state `O(1)` per-clip streaming state bytes (`t >= K_mem`) for `128M`/`400M`.

    Matches `StatefulVOSStreamer.state_breakdown()` component-for-component!
    """
    B = int(batch_size)
    D = int(d_model)
    Hp = int(img_size) // int(patch_size)
    Wp = Hp
    N = Hp * Wp
    H_k = (Hp + asym_stride - 1) // asym_stride
    W_k = (Wp + asym_stride - 1) // asym_stride
    N_pool = H_k * W_k
    n_heads = D // int(head_dim)
    L_tot = n_hyena + n_gdn2 + n_fa3d
    L_h = int(hyena_history if hyena_history is not None else k_mem)
    dt = int(cache_dtype_bytes)
    f32 = 4

    # 1. Pre-trunk: phi0_in [B,1,N,c_in] + phi_prev_in [B,1,Hp,Wp,c_in] + m0_2ch [B,N,2]
    pre_bytes = B * (2 * N * c_corr_in + N * 2) * dt

    # 2. HyenaND3D (`n_hyena` blocks, `separable` k=3 + `2d_plus_1d_causal`):
    #    - short_hist: [B, 3*D, 2, Hp, Wp] * dt
    #    - h_ring: [B, D, L_h, Hp, Wp] * dt
    #    - kern_hw_fft: [1, C_k, 2*Hp, Wp+1] * 8 (complex64)
    #    - kern_t_exp: [1, D, L_h] * 4 (FP32)
    hyena_per = (
        B * (3 * D * 2 * N + D * L_h * N) * dt
        + kernel_groups * (2 * Hp) * (Wp + 1) * 8
        + D * L_h * f32
    )
    hyena_bytes = n_hyena * hyena_per

    # 3. GDN2 (`n_gdn2` blocks): FP32 S_t [B, H, head_dim, head_dim]
    gdn2_per = B * n_heads * head_dim * head_dim * f32
    gdn2_bytes = n_gdn2 * gdn2_per

    # 4. FA3D KV Bank (`n_fa3d` blocks):
    #    Between steps: 1 pinned full-res t=0 slot + max(0, k_mem - 2) dynamic slots (`K` + `V`)
    n_dyn = max(0, int(k_mem) - 2)
    toks_stored = N + n_dyn * (N_pool if asym_kv else N)
    fa3d_per = B * 2 * toks_stored * D * dt
    fa3d_bytes = n_fa3d * fa3d_per

    # 5. MidTrunk (`AnchorCV2` + `AdjCorr` + `SAMURAIMotionGate` + `MFBank` (`t0` + `best` + `L_h-1` recent))
    #    - phi0_mid + phi_prev_mid + m0_2ch_mid
    #    - MFBank: m0_area/m0_max (FP32) + (1 + L_h) entries * (phi_mf[N*c_mf]*dt + m_mem[N*2]*4 + conf*4) + best_score*4
    #    - MotionGate: has_t0 (B*1 bool) + 10*B FP32 scalars
    mf_entries = 1 + max(1, L_h)  # t0 + best + max(0, L_h - 1) recent_ring
    mid_bytes = (
        B * (2 * N * c_corr_mid + N * 2) * dt
        + B * (2 * N) * f32
        + mf_entries * B * (N * c_mf * dt + N * 2 * f32 + f32)
        + B * f32
        + B * (1 + 10 * f32)
    )

    # 6. ALF 1-frame cache:
    #    - pv: [2L, B*N, D] * dt
    #    - ps: [2L, B*N, 2L] * 4 (ONLY for `alf_full`, 0 for `alf_win4`!)
    #    - dx_embed: [B, 1, N, D] * dt
    if alf_mode == "none":
        alf_bytes = 0
    elif alf_mode == "alf_win4":
        alf_bytes = (2 * L_tot * B * N * D + B * N * D) * dt
    else:
        alf_bytes = (2 * L_tot * B * N * D + B * N * D) * dt + (2 * L_tot * B * N * 2 * L_tot) * f32

    # 7. Decoder (`DualPathS4` + `FastIC2`):
    #    - DualPathS4: 2 * [B, 64] FP32
    #    - FastIC2: m0_s4 [B,1,H4,W4] FP32 + e_fg0/bg0/dyn_num (4*c_ic2) + dyn_den (2) FP32 + has_fg0/bg0 (2 bool)
    #               + phi_prev [B,1,H8,W8,c_ic2]*dt + p1_prev [B,1,1,H8,W8]*4
    H4, W4 = img_size // 4, img_size // 4
    H8, W8 = img_size // 8, img_size // 8
    dec_bytes = (
        B * 2 * 64 * f32
        + B * H4 * W4 * f32
        + B * (4 * c_ic2 + 2) * f32
        + B * 2
        + B * H8 * W8 * c_ic2 * dt
        + B * H8 * W8 * f32
    )

    total = pre_bytes + hyena_bytes + gdn2_bytes + fa3d_bytes + mid_bytes + alf_bytes + dec_bytes
    return {
        "config": {
            "d_model": D,
            "img_size": img_size,
            "k_mem": k_mem,
            "hyena_history": L_h,
            "asym_kv": asym_kv,
            "alf_mode": alf_mode,
            "cache_dtype": "bfloat16" if dt == 2 else "float32",
            "batch_size": B,
        },
        "bytes": {
            "pre_trunk": pre_bytes,
            "hyena": hyena_bytes,
            "gdn2": gdn2_bytes,
            "fa3d_kv": fa3d_bytes,
            "mid_trunk": mid_bytes,
            "alf": alf_bytes,
            "decoder": dec_bytes,
            "total_bytes": total,
        },
        "mib": {
            "pre_trunk": round(pre_bytes / (1024**2), 3),
            "hyena": round(hyena_bytes / (1024**2), 3),
            "gdn2": round(gdn2_bytes / (1024**2), 3),
            "fa3d_kv": round(fa3d_bytes / (1024**2), 3),
            "mid_trunk": round(mid_bytes / (1024**2), 3),
            "alf": round(alf_bytes / (1024**2), 3),
            "decoder": round(dec_bytes / (1024**2), 3),
            "total_mib": round(total / (1024**2), 3),
        },
    }


# =============================================================================
# 5. `eval_vos_streaming.py` Adapters (`StatefulStreamingAdapter` & `SlidingWindowReferenceRunner`)
# =============================================================================


class StatefulStreamingAdapter:
    """`eval_vos_streaming.py`-compatible `StreamingVOSAdapter` backed by `StatefulVOSStreamer` (`O(1)` memory!)."""

    def __init__(
        self,
        model: nn.Module,
        cfg: StatefulStreamConfig | None = None,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else StatefulStreamConfig()
        self.device = torch.device(device)
        self.streamer = StatefulVOSStreamer(model, self.cfg)
        self._amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and self.cfg.dtype in ("auto", "bfloat16"))
            else torch.float32
        )
        self._use_amp = bool(self.device.type == "cuda" and self._amp_dtype == torch.bfloat16)

    def _u8_to_model_tensor(self, frame_u8: torch.Tensor) -> torch.Tensor:
        return (
            frame_u8.to(device=self.device, dtype=torch.float32, non_blocking=(self.device.type == "cuda"))
            .mul_(1.0 / 255.0)
            .unsqueeze(0)
        )

    def reset(
        self,
        frame_p_u8: torch.Tensor,
        prompt_mask_p_f32: torch.Tensor,
        prompt_frame_idx: int = 0,
    ) -> None:
        fr = self._u8_to_model_tensor(frame_p_u8)
        pm = prompt_mask_p_f32.to(device=self.device, dtype=torch.float32)
        if pm.ndim == 2:
            pm = pm.unsqueeze(0).unsqueeze(0)
        elif pm.ndim == 3:
            pm = pm.unsqueeze(0)
        pm = (pm > 0.5).to(dtype=torch.float32)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp
        ):
            self.streamer.reset(fr, pm, prompt_frame_idx=int(prompt_frame_idx))

    def step_strict(
        self,
        frame_t_u8: torch.Tensor,
        frame_idx: int,
    ) -> tuple[torch.Tensor, float, dict[str, Any]]:
        fr = self._u8_to_model_tensor(frame_t_u8)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp
        ):
            out = self.streamer.step(fr, frame_idx=int(frame_idx))
        ml = out["mask_logits"][0, 0, 0].float()
        ol = float(out["occ_logits"][0, 0, 0].float().item())
        return ml, ol, dict(out["info"])

    def step_chunk(
        self,
        frames_chunk_u8: Sequence[torch.Tensor],
        frame_indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        mls: list[torch.Tensor] = []
        ols: list[float] = []
        infos: list[dict[str, Any]] = []
        for fr, f_idx in zip(frames_chunk_u8, frame_indices):
            ml, ol, info = self.step_strict(fr, int(f_idx))
            mls.append(ml)
            ols.append(ol)
            infos.append(info)
        return torch.stack(mls, dim=0), torch.tensor(ols, dtype=torch.float32), infos


def _import_eval_vos_streaming() -> Any:
    """Import `b300_400m_scratch/results_vos/eval_vos_streaming.py` cleanly without editing it."""
    rv_dir = Path(__file__).resolve().parents[2] / "b300_400m_scratch" / "results_vos"
    if str(rv_dir) not in sys.path:
        sys.path.insert(0, str(rv_dir))
    import eval_vos_streaming  # type: ignore[import-not-found]

    return eval_vos_streaming


class SlidingWindowReferenceRunner:
    """Clean `W=16` (or `W=8`) sliding-window re-encode reference runner for apples-to-apples comparisons.

    Supports:
      1. Tensor-clip strict-causal (`N=1`) sliding-window rollout `run_clip(frames, prompt_mask)` using
         exact `eval_vos_streaming.py` `select_memory_indices` (`quality`/`recent2`/`recent_fifo`),
      2. Full-length video `SlidingWindowStreamingAdapter` creation for `eval_vos_streaming.py` runs.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        window_size: int = 16,
        mem_recent: int = 2,
        mem_min_gap: int = 4,
        mem_policy: Literal["quality", "spread", "recent2", "spread_r1", "recent_fifo"] = "quality",
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        eval_passes_override: int | None = None,
    ) -> None:
        self.model = model
        self.window_size = max(2, int(window_size))
        self.mem_recent = int(mem_recent)
        self.mem_min_gap = int(mem_min_gap)
        self.mem_policy = mem_policy
        self.dtype = dtype
        self.eval_passes_override = eval_passes_override

    def _call_model(self, frames_w: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, Any]:
        if self.eval_passes_override is not None and hasattr(self.model, "alf"):
            return self.model(frames_w, prompt_mask, return_aux=False, eval_passes_override=self.eval_passes_override)
        return self.model(frames_w, prompt_mask, return_aux=False)

    @torch.inference_mode()
    def run_clip(
        self,
        frames: torch.Tensor,            # [B, T, 3, H, W] float32 in [0, 1]
        prompt_mask: torch.Tensor,       # [B, 1, H, W]
        *,
        strict_prefix: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run strict `N=1` sliding-window `W` re-encode over `[B, T, 3, H, W]` (`t=0` permanently pinned).

        When `strict_prefix=False` and `T <= W`, uses a single clip forward (fast path matching `evaluate_long_horizon_t16`).
        When `strict_prefix=True`, evaluates every frame `t = 0 .. T-1` on its exact causal prefix `[0..t]` (matching `eval_vos_streaming.py`).
        """
        evs = _import_eval_vos_streaming()
        B, T, _C3, H, W = frames.shape
        dev = frames.device
        amp_dt = torch.bfloat16 if (dev.type == "cuda" and self.dtype == "bfloat16") else torch.float32
        use_amp = bool(dev.type == "cuda" and amp_dt == torch.bfloat16)

        if (not strict_prefix) and T <= self.window_size:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=use_amp):
                out = self._call_model(frames, prompt_mask)
            return {
                "mask_logits": out["mask_logits"].float(),
                "occ_logits": out["occ_logits"].float(),
            }

        mask_out = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        occ_out = torch.zeros((B, T, 1), device=dev, dtype=torch.float32)

        # Per-batch causal history matching `eval_vos_streaming.py` `PastFrameRecord`
        for b in range(B):
            pm_b = prompt_mask[b : b + 1]
            p_area = int((pm_b > 0.5).sum().item())
            hist: list[Any] = []
            # t = 0
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=use_amp):
                out0 = self._call_model(frames[b : b + 1, :1], pm_b)
            mask_out[b, 0] = out0["mask_logits"][0, 0].float()
            occ_out[b, 0] = out0["occ_logits"][0, 0].float()

            max_mem = self.window_size - 2
            for t in range(1, T):
                mem_sel = evs.select_memory_indices(
                    hist,
                    max_mem=max_mem,
                    mem_recent=self.mem_recent,
                    mem_min_gap=self.mem_min_gap,
                    policy=self.mem_policy,
                )
                idxs = [0] + [hist[i].frame_idx for i in mem_sel] + [t]
                win_f = frames[b : b + 1, idxs]
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=use_amp):
                    out_t = self._call_model(win_f, pm_b)
                ml_t = out_t["mask_logits"][0, -1].float()  # [1, H, W]
                ol_t = out_t["occ_logits"][0, -1].float()   # [1]
                mask_out[b, t] = ml_t
                occ_out[b, t] = ol_t
                q_s, occ_p, area_in = _compute_causal_quality_from_logits(ml_t[0], float(ol_t[0].item()), p_area)
                hist.append(
                    evs.PastFrameRecord(
                        frame_idx=t,
                        fed_pos=t,
                        frame_u8=torch.empty(0, dtype=torch.uint8),
                        q_score=q_s,
                        occ_prob=occ_p,
                        pred_area_in=area_in,
                    )
                )
        return {"mask_logits": mask_out, "occ_logits": occ_out}

    def make_streaming_adapter(
        self,
        *,
        img_size: int = 512,
        device: torch.device | str = "cpu",
    ) -> Any:
        evs = _import_eval_vos_streaming()
        sw_cfg = evs.SlidingWindowConfig(
            window_size=self.window_size,
            mem_recent=self.mem_recent,
            mem_min_gap=self.mem_min_gap,
            mem_policy=self.mem_policy,
            img_size=int(img_size),
            tta="none",
            dtype=self.dtype,
        )
        return evs.SlidingWindowStreamingAdapter(self.model, sw_cfg, device=device)


class ALFSlotCarrySlidingWindowAdapter:
    """1-pass `ALF` causal slot-carry `StreamingVOSAdapter` inside `W=16` sliding window (`1x` trunk pass!).

    Implements Hook Point (A) of `STREAMING_EVAL_INTEGRATION_NOTE` using `_alf_corrgdn2_forward`'s
    native `alf_external_prev` + `alf_return_slots=True` path (`alf_module.py:739-761`) with zero
    edits to `eval_vos_streaming.py`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        window_size: int = 16,
        mem_recent: int = 2,
        mem_min_gap: int = 4,
        mem_policy: Literal["quality", "spread", "recent2", "spread_r1", "recent_fifo"] = "quality",
        carry_mode: Literal["auto", "window_slots", "query_prev"] = "auto",
        max_cache_frames: int = 128,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.window_size = max(2, int(window_size))
        self.mem_recent = int(mem_recent)
        self.mem_min_gap = int(mem_min_gap)
        self.mem_policy = mem_policy
        if carry_mode == "auto":
            self.carry_mode: Literal["window_slots", "query_prev"] = (
                "query_prev" if mem_policy in ("spread", "spread_r1") else "window_slots"
            )
        else:
            self.carry_mode = carry_mode
        self.max_cache_frames = max(self.window_size + 2, int(max_cache_frames))
        self.device = torch.device(device)
        self._amp_dtype = torch.bfloat16 if (dtype == "bfloat16" and self.device.type == "cuda") else torch.float32
        self._use_amp = bool(self.device.type == "cuda" and self._amp_dtype == torch.bfloat16)

        self._prompt_frame_u8: torch.Tensor | None = None
        self._prompt_mask_f32: torch.Tensor | None = None
        self._prompt_frame_idx: int = 0
        self._prompt_area_in: int = 0
        self._history: list[Any] = []
        self._fed_counter: int = 0
        # Bounded CPU-offloaded map `frame_idx -> (list[2L x [1, 1, N, D]], z_top [1, 1, N, D])`
        # Every stored slice is `.detach().clone().to(device="cpu")` so NO `[1, W, N, D]` view or GPU memory leaks!
        self._slot_cache: dict[int, tuple[list[torch.Tensor], torch.Tensor]] = {}
        # O(1) 1-frame immediate predecessor cache for Walnut Gen-20A `carry_mode="query_prev"` (`f_{t-1} -> slot W-1`)
        self._prev_query_pair: tuple[list[torch.Tensor], torch.Tensor] | None = None
        self.single_pass_ticks: int = 0
        self.fallback_two_pass_ticks: int = 0

    def _has_active_alf(self) -> bool:
        alf = getattr(self.model, "alf", None)
        return bool(alf is not None and getattr(alf, "active", False) and getattr(alf.cfg, "mode", "none") != "none")

    def _u8_list_to_tensor(self, frames_u8: Sequence[torch.Tensor]) -> torch.Tensor:
        return (
            torch.stack(list(frames_u8), dim=0)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32, non_blocking=(self.device.type == "cuda"))
            .mul_(1.0 / 255.0)
        )

    def _extract_cloned_frame_slots(
        self,
        out: Mapping[str, Any],
        t_idx: int,
        *,
        to_cpu: bool,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Extract ONE time slice (`t_idx`) as freshly cloned contiguous storage (never retaining `[1, W, N, D]`)."""
        dst_dev = torch.device("cpu") if to_cpu else self.device
        t_len_out = int(out["alf_z_top"].shape[1])
        t_pos = t_idx if t_idx >= 0 else (t_len_out + t_idx)
        slots_1 = [
            s[:, t_pos : t_pos + 1].detach().to(device=dst_dev, dtype=self._amp_dtype).clone().contiguous()
            for s in out["alf_slots"]
        ]
        z_1 = out["alf_z_top"][:, t_pos : t_pos + 1].detach().to(device=dst_dev, dtype=self._amp_dtype).clone().contiguous()
        return slots_1, z_1

    def _prune_slot_cache(self) -> None:
        """Keep `_slot_cache` strictly bounded (`<= max_cache_frames`) on long videos (e.g., 1000+ frame LVOS v2)."""
        if len(self._slot_cache) <= self.max_cache_frames:
            return
        keep: set[int] = {self._prompt_frame_idx}
        # Always protect most recent frames
        n_recent_keep = max(self.mem_recent + 2, 4)
        for rec in self._history[-n_recent_keep:]:
            keep.add(int(rec.frame_idx))
        # Fill remaining budget with highest-quality past frames (matches `quality` memory selection)
        rem_budget = max(0, self.max_cache_frames - len(keep))
        if rem_budget > 0:
            cands = sorted(
                (r for r in self._history if int(r.frame_idx) in self._slot_cache and int(r.frame_idx) not in keep),
                key=lambda r: (float(r.q_score), int(r.fed_pos)),
                reverse=True,
            )
            for r in cands[:rem_budget]:
                keep.add(int(r.frame_idx))
        for k in list(self._slot_cache.keys()):
            if k not in keep:
                del self._slot_cache[k]

    @torch.inference_mode()
    def reset(
        self,
        frame_p_u8: torch.Tensor,
        prompt_mask_p_f32: torch.Tensor,
        prompt_frame_idx: int = 0,
    ) -> None:
        self._prompt_frame_u8 = frame_p_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        pm = prompt_mask_p_f32.detach().to(device="cpu", dtype=torch.float32)
        if pm.ndim == 2:
            pm = pm.unsqueeze(0)
        self._prompt_mask_f32 = (pm > 0.5).to(dtype=torch.float32).contiguous()
        self._prompt_frame_idx = int(prompt_frame_idx)
        self._prompt_area_in = int((self._prompt_mask_f32 > 0.5).sum().item())
        self._history = []
        self._fed_counter = 0
        self._slot_cache.clear()
        self._prev_query_pair = None
        self.single_pass_ticks = 0
        self.fallback_two_pass_ticks = 0

        # Seed cache with ONE single-frame `T=1` pass so tick 1 is ALREADY 1-pass!
        if self._has_active_alf():
            fr0 = self._u8_list_to_tensor([self._prompt_frame_u8])
            pm0 = self._prompt_mask_f32.unsqueeze(0).to(device=self.device, dtype=torch.float32)
            with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                out0 = self.model(
                    fr0, pm0, return_aux=False, eval_passes_override=1, alf_return_slots=True
                )
            if "alf_slots" in out0 and "alf_z_top" in out0:
                if self.carry_mode == "query_prev":
                    self._prev_query_pair = self._extract_cloned_frame_slots(out0, 0, to_cpu=False)
                else:
                    self._slot_cache[self._prompt_frame_idx] = self._extract_cloned_frame_slots(out0, 0, to_cpu=True)

    @torch.inference_mode()
    def step_strict(
        self,
        frame_t_u8: torch.Tensor,
        frame_idx: int,
    ) -> tuple[torch.Tensor, float, dict[str, Any]]:
        assert self._prompt_frame_u8 is not None and self._prompt_mask_f32 is not None
        evs = _import_eval_vos_streaming()
        f_idx = int(frame_idx)
        max_mem = max(0, self.window_size - 2)
        mem_sel = evs.select_memory_indices(
            self._history,
            max_mem=max_mem,
            mem_recent=self.mem_recent,
            mem_min_gap=self.mem_min_gap,
            policy=self.mem_policy,
        )
        win_frames = [self._prompt_frame_u8] + [self._history[i].frame_u8 for i in mem_sel] + [frame_t_u8]
        win_idxs = [self._prompt_frame_idx] + [self._history[i].frame_idx for i in mem_sel] + [f_idx]
        fr_bt = self._u8_list_to_tensor(win_frames)
        pm_b1 = self._prompt_mask_f32.unsqueeze(0).to(device=self.device, dtype=torch.float32)

        used_one_pass = False
        if self._has_active_alf():
            if self.carry_mode == "query_prev":
                if self._prev_query_pair is not None:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                        out = self.model(
                            fr_bt,
                            pm_b1,
                            return_aux=False,
                            alf_query_prev=self._prev_query_pair,
                            alf_return_slots=True,
                        )
                    used_one_pass = True
                    self.single_pass_ticks += 1
                else:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                        out = self.model(fr_bt, pm_b1, return_aux=False, alf_return_slots=True)
                    self.fallback_two_pass_ticks += 1
                if "alf_slots" in out and "alf_z_top" in out:
                    self._prev_query_pair = self._extract_cloned_frame_slots(out, -1, to_cpu=False)
            else:
                preds = win_idxs[:-1]
                if preds and all(pi in self._slot_cache for pi in preds):
                    n_slots = len(self._slot_cache[preds[0]][0])
                    prev_slots = [
                        torch.cat([self._slot_cache[pi][0][si] for pi in preds], dim=1).to(
                            device=self.device, non_blocking=(self.device.type == "cuda")
                        )
                        for si in range(n_slots)
                    ]
                    prev_z = torch.cat([self._slot_cache[pi][1] for pi in preds], dim=1).to(
                        device=self.device, non_blocking=(self.device.type == "cuda")
                    )
                    with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                        out = self.model(
                            fr_bt,
                            pm_b1,
                            return_aux=False,
                            alf_external_prev=(prev_slots, prev_z),
                            alf_return_slots=True,
                        )
                    used_one_pass = True
                    self.single_pass_ticks += 1
                else:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                        out = self.model(fr_bt, pm_b1, return_aux=False, alf_return_slots=True)
                    self.fallback_two_pass_ticks += 1
                if "alf_slots" in out and "alf_z_top" in out:
                    self._slot_cache[f_idx] = self._extract_cloned_frame_slots(out, -1, to_cpu=True)
                    self._prune_slot_cache()
        else:
            with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                out = self.model(fr_bt, pm_b1, return_aux=False)

        ml = out["mask_logits"][0, -1, 0].float()
        ol = float(out["occ_logits"][0, -1, 0].float().item())
        q_s, occ_p, area_in = _compute_causal_quality_from_logits(ml, ol, self._prompt_area_in)
        self._fed_counter += 1
        self._history.append(
            evs.PastFrameRecord(
                frame_idx=f_idx,
                fed_pos=self._fed_counter,
                frame_u8=frame_t_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous(),
                q_score=q_s,
                occ_prob=occ_p,
                pred_area_in=area_in,
            )
        )
        return ml, ol, {
            "window_len": len(win_idxs),
            "mem_indices": win_idxs[1:-1],
            "q_score": q_s,
            "occ_prob": occ_p,
            "pred_area_in": area_in,
            "alf_1pass_carry": used_one_pass,
        }

    def step_chunk(
        self,
        frames_chunk_u8: Sequence[torch.Tensor],
        frame_indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        mls: list[torch.Tensor] = []
        ols: list[float] = []
        infos: list[dict[str, Any]] = []
        for fr, f_idx in zip(frames_chunk_u8, frame_indices):
            ml, ol, info = self.step_strict(fr, int(f_idx))
            mls.append(ml)
            ols.append(ol)
            infos.append(info)
        return torch.stack(mls, dim=0), torch.tensor(ols, dtype=torch.float32), infos


# =============================================================================
# 6. Zero-Leak Firewall & Full Benchmark Harnesses (Parity, T=16/32/64, Full Videos)
# =============================================================================


def load_walnut_checkpoint(
    ckpt_path: str | Path,
    *,
    which: Literal["ema", "raw"] = "ema",
    device: torch.device | str = "cpu",
    d_model: int = 1024,
    d_ff: int = 5120,
    kernel_groups: int = 128,
    img_size: int = 512,
    t_len: int = 8,
    causal_temporal: bool | None = None,
    alf_mode: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load either a `train_vos.py` checkpoint OR a `train_alf_128m.py` checkpoint strictly."""
    from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, build_slimb_ic2_128m
    from second_opt.vos.model_soup import load_checkpoint_state_dict

    p = Path(ckpt_path).resolve()
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(ck, Mapping) and ("model_preset" in ck or "model_config" in ck):
        # Standard `train_vos.py` checkpoint format
        evs = _import_eval_vos_streaming()
        return evs.load_streaming_model(p, which=which, device=device)

    # `train_alf_128m.py` checkpoint format (`{"model": sd, "ema_best": ..., "ema": ..., "alf_cfg": ..., "model_kwargs": ...}`)
    if isinstance(ck, Mapping):
        if which == "ema":
            sd = (
                ck.get("ema_best")
                or ck.get("ema")
                or ck.get("ema_state_dict")
                or load_checkpoint_state_dict(ck, which="ema")
            )
        else:
            sd = (
                ck.get("model")
                or ck.get("model_state_dict")
                or ck.get("state_dict")
                or load_checkpoint_state_dict(ck, which="raw")
            )
    else:
        sd = ck

    # Respect persisted `model_kwargs` from the checkpoint so causal_temporal / geometry never silently mismatches!
    ck_mkw = ck.get("model_kwargs") if isinstance(ck, Mapping) else None
    if isinstance(ck_mkw, Mapping):
        if "causal_temporal" in ck_mkw:
            ck_causal = bool(ck_mkw["causal_temporal"])
            if causal_temporal is not None and bool(causal_temporal) != ck_causal:
                raise ValueError(
                    f"Checkpoint {p.name} has model_kwargs.causal_temporal={ck_causal}, "
                    f"contradicting caller causal_temporal={causal_temporal}"
                )
            eff_causal = ck_causal
        else:
            eff_causal = True if causal_temporal is None else bool(causal_temporal)
        d_model = int(ck_mkw.get("d_model", d_model))
        d_ff = int(ck_mkw.get("d_ff", d_ff))
        kernel_groups = int(ck_mkw.get("kernel_groups", kernel_groups))
        img_size = int(ck_mkw.get("img_size", img_size))
        t_len = int(ck_mkw.get("t_len", t_len))
    else:
        eff_causal = True if causal_temporal is None else bool(causal_temporal)

    has_alf_keys = any(k.startswith("alf.") for k in sd.keys())
    eff_alf_cfg: ALFConfig | None = None
    if has_alf_keys or alf_mode != "none":
        raw_alf = ck.get("alf_cfg") if isinstance(ck, Mapping) else None
        if isinstance(raw_alf, Mapping):
            eff_alf_cfg = ALFConfig(**{k: v for k, v in raw_alf.items() if k in ALFConfig.__dataclass_fields__})
            if has_alf_keys and eff_alf_cfg.mode != "none":
                eff_alf_cfg.active = True
        elif has_alf_keys:
            mode_inf = (
                "alf_full"
                if "alf.frontier_query" in sd
                else ("alf_win4" if "alf.frontier_logit" in sd else "alf_inject_only")
            )
            eff_alf_cfg = ALFConfig(mode=mode_inf if alf_mode == "auto" else alf_mode)  # type: ignore[arg-type]

    # Infer `d_model`, `d_ff`, `num_registers`, `delta_num_anchors` from state dict cleanly
    inferred_d = int(sd["norm_f.weight"].shape[0]) if "norm_f.weight" in sd else int(d_model)
    inferred_dff = (
        int(sd["blocks.0.mlp.w1.weight"].shape[0]) if "blocks.0.mlp.w1.weight" in sd else int(d_ff)
    )
    extra_kw: dict[str, Any] = {}
    if isinstance(ck_mkw, Mapping) and "head_dim" in ck_mkw:
        extra_kw["head_dim"] = int(ck_mkw["head_dim"])
    if "registers" not in sd:
        extra_kw["num_registers"] = 0
    if not any(k.startswith("anchor_tok.") for k in sd.keys()):
        extra_kw["delta_num_anchors"] = 0

    model = build_slimb_ic2_128m(
        d_model=inferred_d,
        d_ff=inferred_dff,
        kernel_groups=kernel_groups,
        img_size=img_size,
        t_len=t_len,
        causal_temporal=eff_causal,
        alf_cfg=eff_alf_cfg,
        device="cpu",
        extra_model_kwargs=extra_kw,
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device=torch.device(device))
    model.eval()
    return model, {
        "ckpt_path": str(p),
        "which": which,
        "d_model": inferred_d,
        "d_ff": inferred_dff,
        "causal_temporal": eff_causal,
        "alf_mode": eff_alf_cfg.mode if eff_alf_cfg is not None else "none",
    }


def verify_walnut_eval_firewall(
    *,
    val_manifest_path: Path | None = None,
    data_root: Path = Path("/home/catid/video_data/extracted"),
) -> Any:
    """Enforce `eval_vos_streaming.py` SHA-256 zero-leak firewall (supports `/dev/shm/gb300_vos/` cluster cache)."""
    evs = _import_eval_vos_streaming()
    from second_opt.vos.data import verify_manifest_sha256

    cand_paths = [
        val_manifest_path,
        evs.DEFAULT_VAL_MANIFEST,
        Path("/dev/shm/gb300_vos/manifests/val_videos.json"),
    ]
    mpath: Path | None = None
    for cp in cand_paths:
        if cp is not None and Path(cp).is_file():
            mpath = Path(cp).resolve()
            break
    if mpath is None:
        raise FileNotFoundError("Could not locate frozen val_videos.json manifest")
    if "test_videos" in mpath.name:
        raise RuntimeError(f"Refusing to evaluate on test manifest: {mpath}")

    actual_sha = verify_manifest_sha256(mpath)
    data = json.loads(mpath.read_text())
    base_root = Path(data.get("cache_root", mpath.parent))
    if not base_root.is_dir():
        alt_root = Path("/dev/shm/gb300_vos/vos_cache")
        if alt_root.is_dir():
            base_root = alt_root

    allowed: set[str] = set()
    by_ds: dict[str, set[str]] = {}
    for s_entry in data["shards"]:
        s_dir = Path(s_entry["path"])
        if not s_dir.is_absolute():
            s_dir = base_root / s_dir
        meta = json.loads((s_dir / "meta.json").read_text())
        for c in meta["clips"]:
            rk = str(c["recording_key"])
            ds = str(c["dataset"])
            allowed.add(rk)
            by_ds.setdefault(ds, set()).add(rk)

    test_keys: set[str] = set()
    sav_test_txt = Path(data_root) / "sav" / "sav_test" / "sav_test.txt"
    if sav_test_txt.is_file():
        for ln in sav_test_txt.read_text().splitlines():
            v = ln.strip()
            if v:
                test_keys.add(f"sav:{v}")
    overlap = allowed & test_keys
    if overlap:
        raise RuntimeError(f"Eval firewall violation: {len(overlap)} val keys overlap test keys")

    return evs.EvalFirewallInfo(
        val_manifest_path=str(mpath),
        val_manifest_sha256=actual_sha,
        allowed_recording_keys=frozenset(allowed),
        test_recording_keys=frozenset(test_keys),
        dataset_video_counts={k: len(v) for k, v in sorted(by_ds.items())},
    )


@torch.inference_mode()
def evaluate_long_horizon_comparison(
    model: nn.Module,
    *,
    val_manifest: str | Path = "/dev/shm/gb300_vos/manifests/val_videos_local.json",
    target_ts: Sequence[int] = (16,),
    k_mem_list: Sequence[int] = (8, 16),
    sliding_window_t: int = 16,
    eviction_policy: Literal["fifo", "quality", "recent2"] = "quality",
    asym_kv_mode: Literal["match_causal_full", "pool_t_gt_0"] = "match_causal_full",
    val_batch_size: int = 4,
    max_batches: int | None = None,
    seed: int = 2026,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Compare True `O(1)` Stateful Streaming (`K_mem=8,16`) vs `W=16` Sliding-Window Re-Encode on `T=16/32/64` stress!"""
    from gb300_frontier_archs.synthetic_t16.evaluator import _LongHorizonTrackStats, _update_raw_occ50_and_long_stats
    from gb300_frontier_archs.synthetic_t16.generator import SYNTH_T16_PRESETS, synthesize_long_horizon_clip_gpu
    from gb300_frontier_archs.transfer_ablations.dual_val import CachedVOSValSplit
    from second_opt.vos.metrics import VOSMetricAccumulator
    from second_opt.vos.regional_compile import eval_eager_guard

    dev = torch.device(device)
    split = CachedVOSValSplit(val_manifest, batch_size=val_batch_size, max_batches=max_batches)
    eff_cfg = SYNTH_T16_PRESETS["default_r7"]
    ds_names = list(split.dataset_names)

    results: dict[str, Any] = {}
    model.eval()
    with eval_eager_guard(model):
        for target_t in target_ts:
            t_key = f"T={int(target_t)}"
            runners: dict[str, Any] = {
                f"sliding_W{sliding_window_t}": SlidingWindowReferenceRunner(
                    model, window_size=sliding_window_t, mem_policy="quality"
                ),
            }
            for km in k_mem_list:
                runners[f"stateful_K{km}"] = StatefulVOSStreamer(
                    model,
                    StatefulStreamConfig(
                        k_mem=int(km),
                        eviction_policy=eviction_policy,
                        asym_kv_mode=asym_kv_mode,
                    ),
                )

            t_report: dict[str, Any] = {}
            for rname, runner in runners.items():
                acc_raw = VOSMetricAccumulator(ds_names, threshold=0.5)
                acc_occ50 = VOSMetricAccumulator(ds_names, threshold=0.5)
                long_raw = _LongHorizonTrackStats()
                long_occ50 = _LongHorizonTrackStats()
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                n_frames_tot = 0
                state_mib_max = 0.0

                for bi, batch_t8 in enumerate(split.iter_gpu_batches(dev, dtype=amp_dtype)):
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(int(seed) + bi * 1009)
                    batch_long, meta = synthesize_long_horizon_clip_gpu(
                        batch_t8,
                        batch_b=None,
                        config=eff_cfg,
                        target_t=int(target_t),
                        return_metadata=True,
                        generator=gen,
                    )
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")
                    ):
                        out = runner.run_clip(batch_long.frames, batch_long.prompt_mask)
                    if isinstance(runner, StatefulVOSStreamer):
                        state_mib_max = max(state_mib_max, runner.state_bytes() / (1024**2))
                    n_frames_tot += int(batch_long.frames.shape[0] * batch_long.frames.shape[1])
                    _update_raw_occ50_and_long_stats(
                        acc_raw,
                        acc_occ50,
                        long_raw,
                        long_occ50,
                        out["mask_logits"],
                        batch_long.target_masks,
                        batch_long.dataset_ids,
                        valid_frame_mask=batch_long.valid_frame_mask,
                        occ_logits=out.get("occ_logits"),
                        is_pad=batch_long.is_pad,
                        meta=meta,
                    )

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
                else:
                    peak_vram_gib = 0.0
                elapsed = max(1e-6, time.perf_counter() - t0)
                raw_s = acc_raw.summarize()
                occ_s = acc_occ50.summarize()
                t_report[rname] = {
                    "raw_JF": round(float(raw_s["J_and_F"]), 6),
                    "raw_J": round(float(raw_s["J"]), 6),
                    "raw_F": round(float(raw_s["F"]), 6),
                    "raw_reappear_J": raw_s["reappear_J"],
                    "occ50_JF": round(float(occ_s["J_and_F"]), 6),
                    "occ50_reappear_J": occ_s["reappear_J"],
                    "long_horizon_raw": long_raw.summarize(),
                    "fps": round(n_frames_tot / elapsed, 2),
                    "elapsed_s": round(elapsed, 3),
                    "peak_vram_gib": round(peak_vram_gib, 3),
                    "state_mib": round(state_mib_max, 3),
                }
                print(
                    f"[{t_key}] {rname:14s} | raw_JF={raw_s['J_and_F']:.4f} "
                    f"reapp_J={raw_s['reappear_J']} | fps={n_frames_tot / elapsed:.2f} "
                    f"elapsed={elapsed:.1f}s | vram={peak_vram_gib:.3f} GiB state={state_mib_max:.2f} MiB",
                    flush=True,
                )
            results[t_key] = t_report
    return results


@torch.inference_mode()
def evaluate_full_videos_comparison(
    model: nn.Module,
    *,
    datasets: Sequence[str] = ("davis2017", "lvos_v2", "sav"),
    k_mem_list: Sequence[int] = (8, 16),
    sliding_window_t: int = 16,
    eviction_policy: Literal["fifo", "quality", "recent2"] = "quality",
    asym_kv_mode: Literal["match_causal_full", "pool_t_gt_0"] = "match_causal_full",
    max_videos_per_dataset: int = 0,
    img_size: int = 512,
    enable_hmm_v3b: bool = True,
    data_root: Path = Path("/home/catid/video_data/extracted"),
    val_manifest_path: Path | None = None,
    device: torch.device | str = "cuda",
    dtype: Literal["bfloat16", "float32"] = "bfloat16",
) -> dict[str, Any]:
    """Compare True `O(1)` Stateful Streaming (`K_mem=8,16`) vs `W=16` Sliding-Window on zero-leak full videos!

    Uses `eval_vos_streaming.py`'s exact SHA-256 zero-leak firewall, online multi-object merge,
    online causal HMM-v3b, and native-res `score_video` (reporting FPS, peak VRAM, `[1..30]`,
    `[31..100]`, `[101+]` buckets, and `reapp_J`).
    """
    evs = _import_eval_vos_streaming()
    from second_opt.vos.regional_compile import eval_eager_guard

    dev = torch.device(device)
    firewall = verify_walnut_eval_firewall(val_manifest_path=val_manifest_path, data_root=data_root)

    tasks: list[Any] = []
    for ds in datasets:
        ds_k = ds.strip().lower()
        if ds_k == "davis2017":
            ds_tasks = evs._discover_davis2017(data_root, firewall, protocol="official")
        elif ds_k == "lvos_v2":
            ds_tasks = evs._discover_lvos_v2(data_root, firewall)
        elif ds_k == "sav":
            ds_tasks = evs._discover_sav(data_root, firewall, sav_fps=6)
        else:
            raise ValueError(f"Unsupported dataset {ds!r}")
        if max_videos_per_dataset > 0:
            ds_tasks = ds_tasks[: int(max_videos_per_dataset)]
        tasks.extend(ds_tasks)

    engines: list[tuple[str, Any]] = [
        (
            f"sliding_W{sliding_window_t}",
            lambda: SlidingWindowReferenceRunner(
                model, window_size=sliding_window_t, mem_policy="quality", dtype=dtype
            ).make_streaming_adapter(img_size=img_size, device=dev),
        )
    ]
    alf_mod = getattr(model, "alf", None)
    if alf_mod is not None and getattr(alf_mod, "active", False) and getattr(alf_mod.cfg, "mode", "none") != "none":
        engines.append(
            (
                f"alf_1pass_carry_W{sliding_window_t}",
                lambda: ALFSlotCarrySlidingWindowAdapter(
                    model, window_size=sliding_window_t, mem_policy="quality", dtype=dtype, device=dev
                ),
            )
        )
    for km in k_mem_list:
        engines.append(
            (
                f"stateful_K{km}",
                lambda _km=int(km): StatefulStreamingAdapter(
                    model,
                    StatefulStreamConfig(
                        k_mem=_km,
                        eviction_policy=eviction_policy,
                        asym_kv_mode=asym_kv_mode,
                        dtype=dtype,
                    ),
                    device=dev,
                ),
            )
        )

    out_report: dict[str, Any] = {
        "firewall_sha256": firewall.val_manifest_sha256,
        "datasets": list(datasets),
        "n_videos": len(tasks),
        "engines": {},
    }
    model.eval()
    with eval_eager_guard(model):
        for ename, factory in engines:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            all_recs: list[dict[str, Any]] = []
            tot_fwds = 0
            tot_obj_frames = 0
            for task in tasks:
                vin, gt = task.build_inputs()
                vres = evs.infer_video(
                    vin,
                    factory,
                    mode="strict",
                    img_size=img_size,
                    enable_hmm_v3b=enable_hmm_v3b,
                    max_batch_objs=1,
                )
                tot_fwds += int(vres.n_forwards)
                tot_obj_frames += sum(len(m) for m in vres.indep_masks_packed.values())
                obj_recs, _rows = evs.score_video(vres, gt, bound_th=0.008)
                all_recs.extend(obj_recs)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
            else:
                peak_vram_gib = 0.0
            elapsed = max(1e-6, time.perf_counter() - t0)

            per_ds: dict[str, Any] = {}
            for ds_k in sorted({r["dataset"] for r in all_recs}):
                ds_recs = [r for r in all_recs if r["dataset"] == ds_k]
                indep_agg = evs._aggregate_track_group([r["independent"] for r in ds_recs])
                merged_list = [r["merged"] for r in ds_recs if r.get("merged") is not None]
                merged_agg = evs._aggregate_track_group(merged_list) if merged_list else None
                hmm_list = [r["hmm_v3b_merged"] or r["hmm_v3b_independent"] for r in ds_recs if r.get("hmm_v3b_independent") is not None]
                hmm_agg = evs._aggregate_track_group(hmm_list) if hmm_list else None
                primary = merged_agg if merged_agg is not None else indep_agg
                per_ds[ds_k] = {
                    "J_and_F": primary["J_and_F"],
                    "J": primary["J"],
                    "F": primary["F"],
                    "reapp_J": primary["reapp_J"],
                    "decay_frame_buckets": primary["decay_frame_buckets"],
                    "hmm_v3b_JF": hmm_agg["J_and_F"] if hmm_agg is not None else None,
                    "hmm_v3b_reapp_J": hmm_agg["reapp_J"] if hmm_agg is not None else None,
                }
            out_report["engines"][ename] = {
                "fps": round(tot_obj_frames / elapsed, 2),
                "total_forwards": tot_fwds,
                "total_scored_obj_frames": tot_obj_frames,
                "elapsed_s": round(elapsed, 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "per_dataset": per_ds,
            }
    return out_report


# =============================================================================
# 7. CLI Entrypoint (Ready for GB300 Evaluation & Benchmarking)
# =============================================================================


def _cli_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Walnut Request #4: O(1) Stateful Streaming vs W=16 Sliding-Window")
    ap.add_argument(
        "--mode",
        choices=("footprint", "t16", "full_video", "integration_note"),
        default="footprint",
    )
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--which", choices=("ema", "raw"), default="ema")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--k-mem", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--target-t", type=int, nargs="+", default=[16])
    ap.add_argument("--eviction", choices=("fifo", "quality", "recent2"), default="quality")
    ap.add_argument("--asym-kv", choices=("match_causal_full", "pool_t_gt_0"), default="match_causal_full")
    ap.add_argument("--datasets", type=str, default="davis2017,lvos_v2,sav")
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "integration_note":
        print(STREAMING_EVAL_INTEGRATION_NOTE)
        return

    if args.mode == "footprint":
        rows = []
        for label, d_m in (("128M", 1024), ("400M", 2048)):
            for km in args.k_mem:
                for asym in (False, True):
                    for alf_m in ("none", "alf_win4", "alf_full"):
                        fp = compute_theoretical_state_footprint(
                            d_model=d_m,
                            k_mem=km,
                            asym_kv=asym,
                            alf_mode=alf_m,  # type: ignore[arg-type]
                            img_size=args.img_size,
                            cache_dtype_bytes=(2 if args.dtype == "bfloat16" else 4),
                        )
                        rows.append({"model": label, **fp})
        txt = json.dumps(rows, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt)
        print(txt)
        return

    if args.ckpt is None:
        raise SystemExit("--ckpt is required for --mode t16 or --mode full_video")
    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model, ck_meta = load_walnut_checkpoint(args.ckpt, which=args.which, device=dev, img_size=args.img_size)
    amp_dt = torch.bfloat16 if (args.dtype == "bfloat16" and dev.type == "cuda") else torch.float32

    if args.mode == "t16":
        rep = evaluate_long_horizon_comparison(
            model,
            target_ts=args.target_t,
            k_mem_list=args.k_mem,
            sliding_window_t=args.window,
            eviction_policy=args.eviction,
            asym_kv_mode=args.asym_kv,
            max_batches=(args.max_batches if args.max_batches > 0 else None),
            device=dev,
            amp_dtype=amp_dt,
        )
    else:
        ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
        rep = evaluate_full_videos_comparison(
            model,
            datasets=ds_list,
            k_mem_list=args.k_mem,
            sliding_window_t=args.window,
            eviction_policy=args.eviction,
            asym_kv_mode=args.asym_kv,
            max_videos_per_dataset=args.max_videos,
            img_size=args.img_size,
            device=dev,
            dtype=args.dtype,
        )
    payload = {"ckpt_meta": ck_meta, "report": rep}
    txt = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    _cli_main()
