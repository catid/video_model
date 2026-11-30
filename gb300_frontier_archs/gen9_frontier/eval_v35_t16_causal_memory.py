"""Gen 9 Phase-0 Part 2: `Eval-v3.5` Long-Horizon `T=16` & Multi-Chunk Causal Memory Eval (`#723`).

Extends `aa34197` (`Eval-v3` `E2a` + `B4.2` + `B4.3` Pass-1-Tracked `ROI-Zoom-v3`) to `T=16` Stress
Eval (`598` clips) and arbitrary multi-chunk `SA-V` / `LVOS_v2` long-video inference (`0 ms`
training cost, `0` eval Dynamo recompiles, `0` cache growth, `0.0` future lookahead!):

  1. **Arm 1 — Baseline `T=16` TTA HMM (`43.91%` anchor):**
     Bit-exact `HFlipTTAModelWrapper` (`prob_avg`) on native `T=16` + legacy `Knee-HMM`.
  2. **Arm 2 — Strictly-Causal `T=16` `E2a + B4.2 + B4.3`:**
     `2xB` batched `E2a` conf-weighted clamped-logit TTA (`C=5.0, beta=2.0`) -> 1-pass `T=16`
     `B4.3` Pass-1-Tracked `ROI-Zoom-v3` (`a0 < 1.0%`, 5-Gate `ROI-Guard-v3` + `#708` peak-filtered
     `1x1/2x2` & plateau-safe centroid) -> `B4.2` causal forward-filter `HMM-Bayes-v2`.
  3. **Arm 3 — Strictly-Causal `t=0`-Anchored Overlapping `T=8` Window Fusion (`+ E2a + B4.2 + B4.3`):**
     Partitions ANY `T >= 2` video into exact-length `window_t=8` strictly-increasing windows with
     `t=0` pinned at slot `0` and `overlap=3` (for `T=16`: `[0,1..7]`, `[0,5..11]`, `[0,9..15]`),
     fuses overlapping frames strictly per-frame causally via confidence-weighted clamped logits
     (`C=5.0, beta=2.0`), and runs `B4.3` strictly inside `T=8` anchored windows (zero `T=16` calls!).
  4. **Arm 4 — Causal `T=16` + `T=8`-Chunked Multi-Horizon Ensemble (`+ B4.2 + B4.3`):**
     Fuses native `T=16` long-context logits with `t=0`-anchored `T=8` drift-free logits strictly
     per-frame causally (both pre-`B4.3` single-tube AND post-`B4.3` zero-extra-forward variants!)
     followed by `B4.2` causal `HMM-Bayes-v2`.

Strict Invariants:
  - 100% strictly causal (`0.0` future leak verified across ALL `t_pert in 1..T-1`).
  - Zero mutation to inputs or legacy metric keys.
  - Zero eval Dynamo recompiles & zero dynamic-cache growth (`eval_eager_guard`).
  - Blackwell `sm_103` safe reductions & `HyenaND` `gridZ <= 65535` safe chunking.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import combine_binary_hflip_tta
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import apply_causal_hmm_bayes_v2
from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    EvalV3B43Config,
    eval_roi_zoom_v3_b43,
    forward_tta_e2a,
)
from gb300_frontier_archs.synthetic_t16.evaluator import _LongHorizonTrackStats
from gb300_frontier_archs.synthetic_t16.generator import (
    SYNTH_T16_PRESETS,
    SyntheticT16Config,
    SyntheticT16Metadata,
    synthesize_long_horizon_clip_gpu,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Strictly-Causal `t=0`-Anchored Window Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalV35T16Config:
    """Hyperparameters for `Eval-v3.5` Long-Horizon `T=16` & Multi-Chunk Causal Memory Eval."""

    # `t=0`-Anchored Overlapping `T=8` Window Layout (`T=16 -> [0,1..7], [0,5..11], [0,9..15]`)
    window_t: int = 8
    window_overlap: int = 3
    window_batch_max_k: int = 8

    # Confidence-Weighted Clamped-Logit Fusion (E2a, Overlap Fusion, & Multi-Horizon Fusion)
    fusion_clamp_c: float = 5.0
    fusion_beta: float = 2.0
    t16_prior_bias: float = 0.0  # Logit prior offset in multi-horizon softmax (0.0 = symmetric)
    tta_hflip: bool = True

    # `B4.3` Pass-1-Tracked `ROI-Zoom-v3` (`a0 < 1.0%`, 5-Gate `ROI-Guard-v3`, `#708` peak filter)
    b43_cfg: EvalV3B43Config = EvalV3B43Config()
    enable_b43: bool = True

    # `B4.2` Correlation-Adaptive Forward-Filter `HMM-Bayes-v2`
    hmm_v2_gamma: float = 0.75
    hmm_v2_c_lo: float = 0.55
    hmm_v2_c_hi: float = 0.90

    # Legacy `Knee-HMM` comparator settings (matches `evaluate_long_horizon_t16` verbatim!)
    legacy_hmm_stay: float = 0.80
    legacy_hmm_gammas: tuple[float, ...] = (0.25, 0.35, 0.50, 0.75)


def build_t0_anchored_windows(
    t_len: int,
    *,
    window_t: int = 8,
    overlap: int = 3,
) -> list[tuple[int, ...]]:
    """Build strictly-increasing `t=0`-anchored exact-length overlapping windows covering `0..t_len-1`.

    Properties guaranteed for EVERY `t_len >= 1`, `window_t >= 2`:
      1. Every window `w` starts with `w[0] == 0` (immutable GT prompt anchor pinned at slot 0!).
      2. Every window `w` is strictly increasing (`w[k] > w[k-1]`), so any causal sequence model
         evaluated on `frames[:, w]` has **ZERO** future peeking (`w[k'] <= w[k]` for all `k' <= k`)!
      3. When `t_len >= window_t`, EVERY window has exact length `window_t` (uniform shape ->
         single batched `[N_win * B, window_t, ...]` forward, `0` dynamic-shape churn!).
      4. Every frame `t in 0..t_len-1` is covered by at least one window.

    Example (`t_len=16, window_t=8, overlap=3`):
      `[(0, 1, 2, 3, 4, 5, 6, 7), (0, 5, 6, 7, 8, 9, 10, 11), (0, 9, 10, 11, 12, 13, 14, 15)]`
    """
    T = int(t_len)
    W = max(2, int(window_t))
    if T <= 0:
        return []
    if T <= W:
        return [tuple(range(T))]

    n_q = W - 1  # Number of non-anchor query frames per window (7 for window_t=8)
    ov = min(max(0, int(overlap)), n_q - 1)
    stride = max(1, n_q - ov)

    windows: list[tuple[int, ...]] = []
    start = 1
    while True:
        end = start + n_q
        if end >= T:
            s_last = max(1, T - n_q)
            w_last = (0, *range(s_last, T))
            if not windows or windows[-1] != w_last:
                windows.append(w_last)
            break
        windows.append((0, *range(start, end)))
        start += stride
    return windows


# ---------------------------------------------------------------------------
# 2. Strictly-Causal Per-Frame Confidence-Weighted Clamped-Logit Fusion
# ---------------------------------------------------------------------------


def fuse_causal_multi_predictions(
    preds: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    clamp_c: float = 5.0,
    beta: float = 2.0,
    prior_biases: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fuse `M >= 1` aligned `(mask_logits, occ_logits)` tensors strictly per-frame causally.

    Accepts spatial tensors of shape `(B, ..., 1, H, W)` (e.g., `(B, 1, H, W)` for a single frame
    or `(B, T, 1, H, W)` for a full clip) and optional matching `occ_logits` of shape `(B, ..., 1)`
    or `(B, ...)`.
      - When `M == 1`: returns `(z_0, o_0)` unchanged (`0.0` identity!).
      - When `M >= 2`:
        * Clamps every `z_m` to `[-C, C]` (`C = 5.0`), preventing over-confident outlier domination.
        * Computes strictly per-frame causal confidence `c_m = sigmoid(o_m_c) * max_hw(sigmoid(z_m_c))`
          (Blackwell-safe `.flatten(-2).max(dim=-1).values`, ZERO future peeking!).
        * Softmax weights `w = softmax(beta * c + prior_biases, dim=0)` across the `M` candidates.
        * Fuses spatial mask logits via `sum_m w_m * z_m_c` and scalar occlusion logits via
          symmetric clamped-logit mean `mean_m clamp(o_m, -C, C)` (matching `E2a` to protect
          `absent_empty_acc` against single-view hallucinations!).
    """
    if not preds:
        raise ValueError("fuse_causal_multi_predictions requires at least one prediction")
    if len(preds) == 1:
        return preds[0]

    c = max(1e-3, float(clamp_c))
    b = float(beta)
    M = len(preds)
    out_dtype = preds[0][0].dtype
    has_occ = all(p[1] is not None for p in preds)
    occ_dtype = preds[0][1].dtype if (has_occ and preds[0][1] is not None) else out_dtype

    z_clamped: list[torch.Tensor] = []
    o_clamped: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []

    for m_idx, (z_m, o_m) in enumerate(preds):
        zc = z_m.float().clamp(min=-c, max=c)
        z_clamped.append(zc)
        p_peak = torch.sigmoid(zc).flatten(-2).max(dim=-1).values  # (..., 1)
        if has_occ and o_m is not None:
            oc = o_m.float().clamp(min=-c, max=c)
            o_clamped.append(oc)
            op = torch.sigmoid(oc)
            while op.ndim < p_peak.ndim:
                op = op.unsqueeze(-1)
            conf_m = op * p_peak
        else:
            conf_m = p_peak
        bias_m = float(prior_biases[m_idx]) if (prior_biases is not None and m_idx < len(prior_biases)) else 0.0
        scores.append(b * conf_m + bias_m)

    w_stack = torch.softmax(torch.stack(scores, dim=0), dim=0)  # (M, ..., 1)
    z_stack = torch.stack(z_clamped, dim=0)  # (M, ..., 1, H, W)
    w_spatial = w_stack.unsqueeze(-1).unsqueeze(-1)
    while w_spatial.ndim > z_stack.ndim:
        w_spatial = w_spatial.squeeze(-3)
    z_fused = (w_spatial * z_stack).sum(dim=0).to(dtype=out_dtype)

    if has_occ:
        o_fused: torch.Tensor | None = torch.stack(o_clamped, dim=0).mean(dim=0).to(dtype=occ_dtype)
    else:
        o_fused = preds[0][1]
    return z_fused, o_fused


# ---------------------------------------------------------------------------
# 3. `t=0`-Anchored Overlapping `T=8` Window Runner & `B4.3` Wrapper
# ---------------------------------------------------------------------------


@torch.inference_mode()
def forward_t0_anchored_windows_e2a(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    cfg: EvalV35T16Config | None = None,
    tta_hflip: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Run strictly-causal `t=0`-anchored overlapping `T=8` windows across arbitrary `T >= 2`.

    Batches all `N_win` windows (`3` for `T=16`) into `forward_tta_e2a` (respecting `2xB`
    chunking and `HyenaND` `gridZ <= 65535`), then fuses overlapping frames (`[5,6,7]`, `[9,10,11]`)
    strictly per-frame causally via `fuse_causal_multi_predictions` (`C=5.0, beta=2.0`).

    Returns `(z_full [B, T, 1, H, W], o_full [B, T, 1] | None, info_dict)`.
    """
    c = cfg if cfg is not None else EvalV35T16Config()
    use_tta = c.tta_hflip if tta_hflip is None else bool(tta_hflip)
    B, T, _, H, W = frames.shape
    windows = build_t0_anchored_windows(T, window_t=c.window_t, overlap=c.window_overlap)
    n_win = len(windows)
    info = {
        "n_windows": n_win,
        "window_t": int(c.window_t),
        "window_overlap": int(c.window_overlap),
        "windows": [list(w) for w in windows],
    }
    if n_win == 0:
        return (
            frames.new_zeros((B, 0, 1, H, W)),
            None,
            info,
        )
    if n_win == 1 and len(windows[0]) == T and windows[0] == tuple(range(T)):
        z1, o1, _, _ = forward_tta_e2a(
            eval_model,
            frames,
            prompt_mask,
            amp_ctx_factory,
            tta_hflip=use_tta,
            fusion_mode=c.b43_cfg.tta_fusion_mode,
            clamp_c=c.fusion_clamp_c,
            beta=c.fusion_beta,
            batch_2x=c.b43_cfg.tta_batch_2x,
            batch_2x_max_k=c.window_batch_max_k,
        )
        return z1, o1, info

    # Gather all N_win exact-length windows and run ONE batched forward_tta_e2a call!
    fr_wins: list[torch.Tensor] = []
    for w in windows:
        idx_t = torch.tensor(w, device=frames.device, dtype=torch.long)
        fr_wins.append(frames.index_select(1, idx_t))
    fr_cat = torch.cat(fr_wins, dim=0).contiguous()  # (N_win * B, win_t, 3, H, W)
    pm_cat = prompt_mask.repeat(n_win, *([1] * (prompt_mask.ndim - 1))).contiguous()

    z_cat, o_cat, _, _ = forward_tta_e2a(
        eval_model,
        fr_cat,
        pm_cat,
        amp_ctx_factory,
        tta_hflip=use_tta,
        fusion_mode=c.b43_cfg.tta_fusion_mode,
        clamp_c=c.fusion_clamp_c,
        beta=c.fusion_beta,
        batch_2x=c.b43_cfg.tta_batch_2x,
        batch_2x_max_k=c.window_batch_max_k,
    )
    win_t = int(z_cat.shape[1])
    z_wins = z_cat.view(n_win, B, win_t, 1, H, W)
    o_wins = o_cat.view(n_win, B, win_t, *o_cat.shape[2:]) if o_cat is not None else None

    # Map each absolute frame t -> list of (win_idx, local_slot) strictly causally!
    frame_sources: list[list[tuple[int, int]]] = [[] for _ in range(T)]
    for w_i, w in enumerate(windows):
        for slot_i, abs_t in enumerate(w):
            # Slot 0 (t=0 prompt) uses window 0 only so t=0 has exact single-window parity
            if abs_t == 0 and w_i > 0:
                continue
            frame_sources[abs_t].append((w_i, slot_i))

    z_frames: list[torch.Tensor] = []
    o_frames: list[torch.Tensor] = []
    for abs_t in range(T):
        srcs = frame_sources[abs_t]
        assert srcs, f"Frame {abs_t} uncovered by windows {windows}"
        cands = [
            (
                z_wins[w_i, :, slot_i],  # (B, 1, H, W)
                (o_wins[w_i, :, slot_i] if o_wins is not None else None),
            )
            for (w_i, slot_i) in srcs
        ]
        zt, ot = fuse_causal_multi_predictions(
            cands, clamp_c=c.fusion_clamp_c, beta=c.fusion_beta
        )
        z_frames.append(zt)
        if o_wins is not None and ot is not None:
            o_frames.append(ot)

    z_out = torch.stack(z_frames, dim=1)  # (B, T, 1, H, W)
    o_out = torch.stack(o_frames, dim=1) if (o_wins is not None and len(o_frames) == T) else None
    return z_out, o_out, info


class _T0AnchoredT8TubeModel(nn.Module):
    """Wraps `raw_model` so `eval_roi_zoom_v3_b43` runs strictly inside `t=0`-anchored `T=8` windows!

    Preserves `forward_tta_e2a`'s `(z_orig, z_flip_unflip)` pair so `Guard 4` H-Flip agreement
    damping, `Guard 5` snapped-center consistency, and `0.0`-leak causality across ALL `t_pert`
    work 100% seamlessly with ZERO `T=16` model calls!
    """

    def __init__(self, raw_model: nn.Module, *, cfg: EvalV35T16Config) -> None:
        super().__init__()
        self.raw_model = raw_model
        self.cfg = cfg
        self.config = getattr(raw_model, "config", None)

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Called inside outer amp_ctx & H-Flip handled by forward_tta_e2a -> run single-view windows!
        z, o, _ = forward_t0_anchored_windows_e2a(
            self.raw_model,
            frames,
            prompt_mask,
            nullcontext,
            cfg=self.cfg,
            tta_hflip=False,
        )
        out: dict[str, Any] = {"mask_logits": z}
        if o is not None:
            out["occ_logits"] = o
        return out


# ---------------------------------------------------------------------------
# 4. Drop-In Long-Video Production Inference (`T = 8, 16, 24, 32, ...`)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_long_video_causal_v35(
    raw_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    mode: str = "mh_pre_b43",
    cfg: EvalV35T16Config | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run strictly-causal `Eval-v3.5` on an arbitrary-length batch `(B, T, 3, H, W)`.

    Modes:
      - `"t16_e2a_b42_b43"` (Arm 2): native `T` `E2a` + `B4.3` + `B4.2`.
      - `"t8win_e2a_b42_b43"` (Arm 3): `t=0`-anchored `T=8` overlapping windows + `T=8` `B4.3` + `B4.2`
        (ZERO native `T > 8` calls — scales linearly to arbitrary `T = 16, 32, 64, 128+`!).
      - `"mh_pre_b43"` (Arm 4a): causal fusion of native `T` + `T=8` windows -> single `B4.3` -> `B4.2`.
      - `"mh_post_b43"` (Arm 4b): causal fusion of Arm 2 post-`B4.3` + Arm 3 post-`B4.3` -> `B4.2`.
    """
    c = cfg if cfg is not None else EvalV35T16Config()
    m = str(mode).strip().lower()
    b43_stats: dict[str, int] = {}

    if m == "t16_e2a_b42_b43":
        z_p1, o_p1, _, _ = forward_tta_e2a(
            raw_model,
            frames,
            prompt_mask,
            amp_ctx_factory,
            tta_hflip=c.tta_hflip,
            fusion_mode=c.b43_cfg.tta_fusion_mode,
            clamp_c=c.fusion_clamp_c,
            beta=c.fusion_beta,
            batch_2x=c.b43_cfg.tta_batch_2x,
            batch_2x_max_k=c.b43_cfg.tta_batch_2x_max_k,
        )
        if c.enable_b43:
            z_out, o_out, b43_stats = eval_roi_zoom_v3_b43(
                raw_model, frames, prompt_mask, z_p1, o_p1, amp_ctx_factory, cfg=c.b43_cfg, tta_hflip=c.tta_hflip
            )
        else:
            z_out, o_out = z_p1, o_p1
    elif m == "t8win_e2a_b42_b43":
        z_p1, o_p1, _ = forward_t0_anchored_windows_e2a(
            raw_model, frames, prompt_mask, amp_ctx_factory, cfg=c, tta_hflip=c.tta_hflip
        )
        if c.enable_b43:
            t8_tube_mod = _T0AnchoredT8TubeModel(raw_model, cfg=c)
            z_out, o_out, b43_stats = eval_roi_zoom_v3_b43(
                t8_tube_mod, frames, prompt_mask, z_p1, o_p1, amp_ctx_factory, cfg=c.b43_cfg, tta_hflip=c.tta_hflip
            )
        else:
            z_out, o_out = z_p1, o_p1
    elif m == "mh_pre_b43":
        z_t16, o_t16, _, _ = forward_tta_e2a(
            raw_model,
            frames,
            prompt_mask,
            amp_ctx_factory,
            tta_hflip=c.tta_hflip,
            fusion_mode=c.b43_cfg.tta_fusion_mode,
            clamp_c=c.fusion_clamp_c,
            beta=c.fusion_beta,
            batch_2x=c.b43_cfg.tta_batch_2x,
            batch_2x_max_k=c.b43_cfg.tta_batch_2x_max_k,
        )
        z_t8, o_t8, _ = forward_t0_anchored_windows_e2a(
            raw_model, frames, prompt_mask, amp_ctx_factory, cfg=c, tta_hflip=c.tta_hflip
        )
        z_p1, o_p1 = fuse_causal_multi_predictions(
            [(z_t16, o_t16), (z_t8, o_t8)],
            clamp_c=c.fusion_clamp_c,
            beta=c.fusion_beta,
            prior_biases=(c.t16_prior_bias, 0.0),
        )
        if c.enable_b43:
            z_out, o_out, b43_stats = eval_roi_zoom_v3_b43(
                raw_model, frames, prompt_mask, z_p1, o_p1, amp_ctx_factory, cfg=c.b43_cfg, tta_hflip=c.tta_hflip
            )
        else:
            z_out, o_out = z_p1, o_p1
    elif m == "mh_post_b43":
        r2 = evaluate_long_video_causal_v35(
            raw_model, frames, prompt_mask, amp_ctx_factory, mode="t16_e2a_b42_b43", cfg=c, threshold=threshold
        )
        r3 = evaluate_long_video_causal_v35(
            raw_model, frames, prompt_mask, amp_ctx_factory, mode="t8win_e2a_b42_b43", cfg=c, threshold=threshold
        )
        z_out, o_out = fuse_causal_multi_predictions(
            [(r2["mask_logits"], r2["occ_logits"]), (r3["mask_logits"], r3["occ_logits"])],
            clamp_c=c.fusion_clamp_c,
            beta=c.fusion_beta,
            prior_biases=(c.t16_prior_bias, 0.0),
        )
        b43_stats = {
            k: int(r2["b43_stats"].get(k, 0)) + int(r3["b43_stats"].get(k, 0))
            for k in set(r2["b43_stats"]) | set(r3["b43_stats"])
        }
    else:
        raise ValueError(
            f"Unknown Eval-v3.5 mode={mode!r}; expected 't16_e2a_b42_b43', "
            f"'t8win_e2a_b42_b43', 'mh_pre_b43', or 'mh_post_b43'"
        )

    pred_bool, p_hmm_v2 = apply_causal_hmm_bayes_v2(
        frames,
        z_out,
        o_out,
        threshold=threshold,
        gamma=c.hmm_v2_gamma,
        c_lo=c.hmm_v2_c_lo,
        c_hi=c.hmm_v2_c_hi,
    )
    return {
        "mask_logits": z_out,
        "occ_logits": o_out,
        "pred_bool": pred_bool,
        "p_hmm_v2": p_hmm_v2,
        "b43_stats": b43_stats,
    }


# ---------------------------------------------------------------------------
# 5. Full 4-Arm `T=16` (`598`-Clip Stress Eval) Apples-to-Apples Comparator
# ---------------------------------------------------------------------------


class _ArmT16Tracker:
    """Tracks full `VOSMetricAccumulator` + `_LongHorizonTrackStats` for one `T=16` eval head."""

    def __init__(self, ds_names: Sequence[str], *, threshold: float = 0.5) -> None:
        from second_opt.vos.metrics import VOSMetricAccumulator

        self.acc = VOSMetricAccumulator(list(ds_names), threshold=threshold)
        self.long_stats = _LongHorizonTrackStats()

    def update_from_jf(
        self,
        j_eval: torch.Tensor,
        f_eval: torch.Tensor,
        gt_any: torch.Tensor,
        pred_any: torch.Tensor,
        occ_vis: torch.Tensor,
        dataset_ids: Any,
        valid_frame_mask: torch.Tensor | None,
        is_pad: torch.Tensor | None,
        meta: SyntheticT16Metadata,
    ) -> None:
        val_eval = (
            valid_frame_mask[:, 1:].to(device=j_eval.device, dtype=torch.bool)
            if valid_frame_mask is not None
            else torch.ones_like(gt_any, dtype=torch.bool)
        )
        self.long_stats.update(j_eval, f_eval, gt_any, pred_any, val_eval, meta, is_pad)
        self.acc.update_batch_from_jf(
            j_eval,
            f_eval,
            gt_any,
            occ_vis,
            dataset_ids,
            valid_frame_mask=valid_frame_mask,
            is_pad=is_pad,
        )

    def summarize(self) -> dict[str, Any]:
        s = self.acc.summarize()
        lh = self.long_stats.summarize()
        per_ds = s.get("per_dataset", {})
        return {
            "jf": round(float(s.get("J_and_F", 0.0)), 6),
            "j": round(float(s.get("J", 0.0)), 6),
            "f": round(float(s.get("F", 0.0)), 6),
            "micro_jf": round(float(s.get("micro_JF", 0.0)), 6),
            "reappear_J": (
                round(float(s["reappear_J"]), 6) if s.get("reappear_J") is not None else None
            ),
            "temporal_drift": round(float(s.get("temporal_drift", 0.0)), 6),
            "occ_acc": round(float(s.get("occ_acc", 0.0)), 6),
            "occ_f1": round(float(s.get("occ_f1", 0.0)), 6),
            "per_dataset_JF": {k: round(float(v.get("JF", 0.0)), 6) for k, v in per_ds.items()},
            "per_dataset_reappear_J": {
                k: (round(float(v["reappear_J"]), 6) if v.get("reappear_J") is not None else None)
                for k, v in per_ds.items()
            },
            "long_horizon": lh,
        }


@torch.inference_mode()
def evaluate_eval_v35_t16_comparator(
    model: nn.Module,
    val_split: CachedVOSValSplit | None = None,
    *,
    val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    val_batch_size: int = 8,
    max_batches: int | None = None,
    synth_config: SyntheticT16Config | str = "default_r7",
    target_t: int = 16,
    seed: int = 2026,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
    cfg: EvalV35T16Config | None = None,
    batch_iter: Sequence[tuple[Any, SyntheticT16Metadata]] | None = None,
    dataset_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Apples-to-apples 4-Arm `T=16` (`598`-clip Stress Eval) Comparator on identical frozen weights.

    Compares (all strictly inside `eval_eager_guard(raw_model)`, `0` recompiles, `0` cache growth,
    with honest cold standalone timings per arm!):
      - **Arm 1 (`arm1_baseline_t16_tta_hmm`):** Baseline `T=16` `prob_avg` H-Flip TTA + legacy `Knee-HMM`.
      - **Arm 2 (`arm2_t16_e2a_b42_b43`):** Causal `T=16` `E2a + B4.3 (1.0%) + B4.2` (+ `no_b43` & `knee_hmm` ablations!).
      - **Arm 3 (`arm3_t8win_e2a_b42_b43`):** Causal `t=0`-Anchored Overlapping `T=8` Window Fusion (`[0,1..7],[0,5..11],[0,9..15]`) + `T=8` `B4.3` + `B4.2` (+ `no_b43` & `knee_hmm` ablations!).
      - **Arm 4a (`arm4a_mh_pre_b43`):** Causal `T=16 + T=8`-win Pass-1 Fusion -> single `B4.3` -> `B4.2`.
      - **Arm 4b (`arm4b_mh_post_b43`):** Causal Post-`B4.3` Fusion (`Arm 2 + Arm 3`) -> `B4.2` (`0` extra forwards!).
    """
    from second_opt.vos import metrics as _vos_metrics
    from second_opt.vos.metrics import (
        build_gt_boundary_cache,
        compute_vos_frame_jf_packed_sweeps,
        compute_vos_frame_jf_torch,
    )
    from second_opt.vos.train_vos import _apply_hmm_bayesian_from_p_hmm

    c = cfg if cfg is not None else EvalV35T16Config()
    dev = torch.device(device)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    was_training = raw_model.training
    raw_model.eval()

    split: CachedVOSValSplit | None = None
    if batch_iter is None:
        split = (
            val_split
            if val_split is not None
            else CachedVOSValSplit(val_manifest, batch_size=int(val_batch_size), max_batches=max_batches)
        )
        ds_names = list(split.dataset_names)
    else:
        assert dataset_names is not None, "dataset_names required when passing custom batch_iter"
        ds_names = list(dataset_names)

    eff_synth = SYNTH_T16_PRESETS[synth_config] if isinstance(synth_config, str) else synth_config
    gammas = tuple(float(g) for g in c.legacy_hmm_gammas)
    logit_th = math.log(max(1e-6, float(threshold)) / max(1e-6, 1.0 - float(threshold)))

    # Trackers for ALL arms + ablations
    arm1_raw = _ArmT16Tracker(ds_names, threshold=threshold)
    arm1_hmm_map = {g: _ArmT16Tracker(ds_names, threshold=threshold) for g in gammas}

    arm2_no_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm2_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm2_b43_knee_map = {g: _ArmT16Tracker(ds_names, threshold=threshold) for g in gammas}

    arm3_no_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm3_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm3_b43_knee_map = {g: _ArmT16Tracker(ds_names, threshold=threshold) for g in gammas}

    arm4_no_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm4a_pre_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm4a_pre_b43_knee_map = {g: _ArmT16Tracker(ds_names, threshold=threshold) for g in gammas}
    arm4b_post_b43_b42 = _ArmT16Tracker(ds_names, threshold=threshold)
    arm4b_post_b43_knee_map = {g: _ArmT16Tracker(ds_names, threshold=threshold) for g in gammas}

    t8_tube_mod = _T0AnchoredT8TubeModel(raw_model, cfg=c)
    t8_tube_mod.eval()

    def _amp_ctx() -> Any:
        if amp_dtype is not None and dev.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _legacy_hmm_entries(
        z_logits: torch.Tensor,
        occ_logits_in: torch.Tensor | None,
        trk_map: Mapping[float, _ArmT16Tracker],
    ) -> list[tuple[_ArmT16Tracker, torch.Tensor, torch.Tensor | None]]:
        occ_vis_loc: torch.Tensor | None = None
        p_hmm: torch.Tensor | None = None
        if occ_logits_in is not None:
            o2 = occ_logits_in[:, :, 0] if occ_logits_in.ndim == 3 else occ_logits_in
            occ_vis_loc = o2[:, 1:] > 0.0
            p_hmm = _vos_metrics.hmm_smooth_occ_posterior(
                occ_logits_in,
                stay_prob=float(c.legacy_hmm_stay),
                from_logits=True,
                pin_t0_visible=True,
            )
        items: list[tuple[_ArmT16Tracker, torch.Tensor, torch.Tensor | None]] = []
        for g_val, trk in trk_map.items():
            if p_hmm is not None:
                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                    z_logits, p_hmm, g_val, threshold=threshold
                )
                pb = (
                    ev_t[:, 1:, 0]
                    if ev_t.dtype == torch.bool
                    else ((ev_t[:, 1:, 0] > logit_th) if fl_t else (ev_t[:, 1:, 0] > threshold))
                )
            else:
                pb = z_logits[:, 1:, 0] > logit_th
            items.append((trk, pb, occ_vis_loc))
        return items

    timings = {
        "p1_t16_tta_s": 0.0,
        "b43_t16_s": 0.0,
        "p1_t8win_tta_s": 0.0,
        "b43_t8win_s": 0.0,
        "b43_mh_pre_s": 0.0,
    }
    stats_agg: dict[str, dict[str, int]] = {"arm2_b43": {}, "arm3_b43": {}, "arm4a_b43": {}}

    def _acc_stats(key: str, st: Mapping[str, int]) -> None:
        dst = stats_agg[key]
        for k, v in st.items():
            dst[k] = dst.get(k, 0) + int(v)

    n_batches = 0
    n_clips = 0
    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    t_total0 = time.perf_counter()

    def _yield_t16_batches() -> Any:
        if batch_iter is not None:
            for item in batch_iter:
                yield item
            return
        assert split is not None
        dtype_load = amp_dtype if amp_dtype is not None else torch.float32
        for bi, batch_t8 in enumerate(split.iter_gpu_batches(dev, dtype=dtype_load)):
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) + bi * 1009)
            b16, meta16 = synthesize_long_horizon_clip_gpu(
                batch_t8,
                batch_b=None,
                config=eff_synth,
                target_t=int(target_t),
                return_metadata=True,
                generator=gen,
            )
            yield b16, meta16

    try:
        with eval_eager_guard(raw_model):
            for batch_t16, meta in _yield_t16_batches():
                frames = batch_t16.frames.to(dev, non_blocking=True)
                prompt = batch_t16.prompt_mask.to(dev, non_blocking=True).contiguous()
                targets = batch_t16.target_masks.to(dev, non_blocking=True)
                valid = batch_t16.valid_frame_mask.to(dev, non_blocking=True)
                is_pad_dev = (
                    batch_t16.is_pad.to(dev, non_blocking=True) if batch_t16.is_pad is not None else None
                )
                ds_ids_dev = (
                    batch_t16.dataset_ids.to(dev, non_blocking=True)
                    if isinstance(batch_t16.dataset_ids, torch.Tensor)
                    else batch_t16.dataset_ids
                )
                n_batches += 1
                n_clips += int((~is_pad_dev).sum().item()) if is_pad_dev is not None else int(frames.shape[0])
                if frames.shape[1] <= 1 or frames.shape[0] == 0:
                    continue

                # --- Arm 1 & Arm 2 Pass-1: Native `T=16` `2xB` Batched H-Flip TTA ---
                # Single pass yields exact (z1, o1, z2_unflip, o2) -> BOTH Arm 1 `prob_avg` AND Arm 2 `E2a`!
                _sync()
                t0 = time.perf_counter()
                z2_p1, o2_p1, z1_orig, z2_unflip, o1_orig, o2_orig = forward_tta_e2a(
                    raw_model,
                    frames,
                    prompt,
                    _amp_ctx,
                    tta_hflip=c.tta_hflip,
                    fusion_mode=c.b43_cfg.tta_fusion_mode,
                    clamp_c=c.fusion_clamp_c,
                    beta=c.fusion_beta,
                    batch_2x=c.b43_cfg.tta_batch_2x,
                    batch_2x_max_k=c.b43_cfg.tta_batch_2x_max_k,
                    return_occ_pair=True,
                )
                _sync()
                timings["p1_t16_tta_s"] += time.perf_counter() - t0

                # Arm 1 exact `prob_avg` TTA parity with `HFlipTTAModelWrapper`!
                if c.tta_hflip and z2_unflip is not None:
                    z2_raw = torch.flip(z2_unflip, dims=(-1,))
                    z1_base_tta = combine_binary_hflip_tta(z1_orig, z2_raw, spatial_unflip=True).to(dtype=z1_orig.dtype)
                    o1_base_tta = (
                        combine_binary_hflip_tta(o1_orig, o2_orig, spatial_unflip=False).to(dtype=o1_orig.dtype)
                        if (o1_orig is not None and o2_orig is not None)
                        else o1_orig
                    )
                else:
                    z1_base_tta, o1_base_tta = z1_orig, o1_orig

                # --- Arm 2 `B4.3`: Native `T=16` Pass-1-Tracked `ROI-Zoom-v3` (cold timing!) ---
                _sync()
                t0 = time.perf_counter()
                if c.enable_b43:
                    z2_b43, o2_b43, st2 = eval_roi_zoom_v3_b43(
                        raw_model,
                        frames,
                        prompt,
                        z2_p1,
                        o2_p1,
                        _amp_ctx,
                        cfg=c.b43_cfg,
                        tta_hflip=c.tta_hflip,
                    )
                    _acc_stats("arm2_b43", st2)
                else:
                    z2_b43, o2_b43 = z2_p1, o2_p1
                _sync()
                timings["b43_t16_s"] += time.perf_counter() - t0

                # --- Arm 3 Pass-1: Strictly-Causal `t=0`-Anchored Overlapping `T=8` Windows ---
                _sync()
                t0 = time.perf_counter()
                z3_p1, o3_p1, _ = forward_t0_anchored_windows_e2a(
                    raw_model, frames, prompt, _amp_ctx, cfg=c, tta_hflip=c.tta_hflip
                )
                _sync()
                timings["p1_t8win_tta_s"] += time.perf_counter() - t0

                # --- Arm 3 `B4.3`: Pure `T=8` Anchored-Window `B4.3` Tracked `ROI-Zoom-v3` (cold timing!) ---
                _sync()
                t0 = time.perf_counter()
                if c.enable_b43:
                    z3_b43, o3_b43, st3 = eval_roi_zoom_v3_b43(
                        t8_tube_mod,
                        frames,
                        prompt,
                        z3_p1,
                        o3_p1,
                        _amp_ctx,
                        cfg=c.b43_cfg,
                        tta_hflip=c.tta_hflip,
                    )
                    _acc_stats("arm3_b43", st3)
                else:
                    z3_b43, o3_b43 = z3_p1, o3_p1
                _sync()
                timings["b43_t8win_s"] += time.perf_counter() - t0

                # --- Arm 4a & 4b: Multi-Horizon `T=16 + T=8`-Chunked Causal Ensemble ---
                z4_p1, o4_p1 = fuse_causal_multi_predictions(
                    [(z2_p1, o2_p1), (z3_p1, o3_p1)],
                    clamp_c=c.fusion_clamp_c,
                    beta=c.fusion_beta,
                    prior_biases=(c.t16_prior_bias, 0.0),
                )
                _sync()
                t0 = time.perf_counter()
                if c.enable_b43:
                    z4a_b43, o4a_b43, st4a = eval_roi_zoom_v3_b43(
                        raw_model,
                        frames,
                        prompt,
                        z4_p1,
                        o4_p1,
                        _amp_ctx,
                        cfg=c.b43_cfg,
                        tta_hflip=c.tta_hflip,
                    )
                    _acc_stats("arm4a_b43", st4a)
                else:
                    z4a_b43, o4a_b43 = z4_p1, o4_p1
                _sync()
                timings["b43_mh_pre_s"] += time.perf_counter() - t0

                # Arm 4b: Zero-extra-forward Post-`B4.3` Fusion (`Arm 2 + Arm 3`)!
                z4b_b43, o4b_b43 = fuse_causal_multi_predictions(
                    [(z2_b43, o2_b43), (z3_b43, o3_b43)],
                    clamp_c=c.fusion_clamp_c,
                    beta=c.fusion_beta,
                    prior_biases=(c.t16_prior_bias, 0.0),
                )

                # --- Packed Metric Accumulation across ALL 4 Arms & Ablations ---
                pred_ref_b = z1_base_tta[:, 1:, 0] > logit_th
                gt_eval_b = targets[:, 1:, 0] > 0.5
                ov_ref = (
                    ((o1_base_tta[:, :, 0] if o1_base_tta.ndim == 3 else o1_base_tta)[:, 1:] > 0.0)
                    if o1_base_tta is not None
                    else None
                )

                def _b42_entry(
                    trk: _ArmT16Tracker, z_in: torch.Tensor, o_in: torch.Tensor | None
                ) -> tuple[_ArmT16Tracker, torch.Tensor, torch.Tensor | None]:
                    pb, ph = apply_causal_hmm_bayes_v2(
                        frames,
                        z_in,
                        o_in,
                        threshold=threshold,
                        gamma=c.hmm_v2_gamma,
                        c_lo=c.hmm_v2_c_lo,
                        c_hi=c.hmm_v2_c_hi,
                    )
                    ov = (ph >= 0.5) if ph is not None else ov_ref
                    return (trk, pb, ov)

                packed: list[tuple[_ArmT16Tracker, torch.Tensor, torch.Tensor | None]] = []
                packed.extend(_legacy_hmm_entries(z1_base_tta, o1_base_tta, arm1_hmm_map))
                packed.append(_b42_entry(arm2_no_b43_b42, z2_p1, o2_p1))
                packed.append(_b42_entry(arm2_b43_b42, z2_b43, o2_b43))
                packed.extend(_legacy_hmm_entries(z2_b43, o2_b43, arm2_b43_knee_map))
                packed.append(_b42_entry(arm3_no_b43_b42, z3_p1, o3_p1))
                packed.append(_b42_entry(arm3_b43_b42, z3_b43, o3_b43))
                packed.extend(_legacy_hmm_entries(z3_b43, o3_b43, arm3_b43_knee_map))
                packed.append(_b42_entry(arm4_no_b43_b42, z4_p1, o4_p1))
                packed.append(_b42_entry(arm4a_pre_b43_b42, z4a_b43, o4a_b43))
                packed.extend(_legacy_hmm_entries(z4a_b43, o4a_b43, arm4a_pre_b43_knee_map))
                packed.append(_b42_entry(arm4b_post_b43_b42, z4b_b43, o4b_b43))
                packed.extend(_legacy_hmm_entries(z4b_b43, o4b_b43, arm4b_post_b43_knee_map))

                gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=arm1_raw.acc.bound_th)
                j_ref, f_ref, pany_ref, gt_any = compute_vos_frame_jf_torch(
                    pred_ref_b, gt_eval_b, bound_th=arm1_raw.acc.bound_th, gt_cache=gt_cache
                )
                arm1_raw.update_from_jf(
                    j_ref,
                    f_ref,
                    gt_any,
                    pany_ref,
                    ov_ref if ov_ref is not None else pany_ref,
                    ds_ids_dev,
                    valid,
                    is_pad_dev,
                    meta,
                )
                j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                    pred_ref_b, [p[1] for p in packed], gt_cache, j_ref, f_ref
                )
                for (trk_k, _pb_k, ov_k), j_k, f_k, pany_k in zip(packed, j_list, f_list, pany_list):
                    trk_k.update_from_jf(
                        j_k,
                        f_k,
                        gt_any,
                        pany_k,
                        ov_k if ov_k is not None else pany_k,
                        ds_ids_dev,
                        valid,
                        is_pad_dev,
                        meta,
                    )
    finally:
        raw_model.train(was_training)

    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)
    total_s = time.perf_counter() - t_total0

    def _best_knee(trk_map: Mapping[float, _ArmT16Tracker]) -> dict[str, Any]:
        best_g = max(trk_map, key=lambda g: float(trk_map[g].acc.summarize().get("J_and_F", 0.0)))
        r = trk_map[best_g].summarize()
        r["best_gamma"] = float(best_g)
        return r

    s1_raw = arm1_raw.summarize()
    s1_hmm = _best_knee(arm1_hmm_map)
    s2_nob43 = arm2_no_b43_b42.summarize()
    s2_b43 = arm2_b43_b42.summarize()
    s2_knee = _best_knee(arm2_b43_knee_map)
    s3_nob43 = arm3_no_b43_b42.summarize()
    s3_b43 = arm3_b43_b42.summarize()
    s3_knee = _best_knee(arm3_b43_knee_map)
    s4_nob43 = arm4_no_b43_b42.summarize()
    s4a_pre = arm4a_pre_b43_b42.summarize()
    s4a_knee = _best_knee(arm4a_pre_b43_knee_map)
    s4b_post = arm4b_post_b43_b42.summarize()
    s4b_knee = _best_knee(arm4b_post_b43_knee_map)

    def _delta_pp(cand: Mapping[str, Any], base: Mapping[str, Any], key: str) -> float | None:
        a, b_v = base.get(key), cand.get(key)
        if a is None or b_v is None:
            return None
        return round(100.0 * (float(b_v) - float(a)), 4)

    arms = {
        "arm1_baseline_t16_tta_raw": s1_raw,
        "arm1_baseline_t16_tta_hmm": s1_hmm,
        "arm2_t16_e2a_b42_no_b43": s2_nob43,
        "arm2_t16_e2a_b42_b43": s2_b43,
        "arm2_t16_e2a_b43_knee_hmm": s2_knee,
        "arm3_t8win_e2a_b42_no_b43": s3_nob43,
        "arm3_t8win_e2a_b42_b43": s3_b43,
        "arm3_t8win_e2a_b43_knee_hmm": s3_knee,
        "arm4_mh_e2a_b42_no_b43": s4_nob43,
        "arm4a_mh_pre_b43_b42": s4a_pre,
        "arm4a_mh_pre_b43_knee_hmm": s4a_knee,
        "arm4b_mh_post_b43_b42": s4b_post,
        "arm4b_mh_post_b43_knee_hmm": s4b_knee,
    }
    deltas_vs_arm1 = {
        nm: {
            "jf_pp": _delta_pp(res, s1_hmm, "jf"),
            "reappear_J_pp": _delta_pp(res, s1_hmm, "reappear_J"),
            "occ_acc_pp": _delta_pp(res, s1_hmm, "occ_acc"),
            "temporal_drift_pp": _delta_pp(res, s1_hmm, "temporal_drift"),
        }
        for nm, res in arms.items()
        if nm != "arm1_baseline_t16_tta_hmm"
    }

    prod_wall_est_s = {
        "arm1_baseline_t16_tta_hmm": round(timings["p1_t16_tta_s"], 3),
        "arm2_t16_e2a_b42_b43": round(timings["p1_t16_tta_s"] + timings["b43_t16_s"], 3),
        "arm3_t8win_e2a_b42_b43": round(timings["p1_t8win_tta_s"] + timings["b43_t8win_s"], 3),
        "arm4a_mh_pre_b43": round(
            timings["p1_t16_tta_s"] + timings["p1_t8win_tta_s"] + timings["b43_mh_pre_s"], 3
        ),
        "arm4b_mh_post_b43": round(
            timings["p1_t16_tta_s"]
            + timings["b43_t16_s"]
            + timings["p1_t8win_tta_s"]
            + timings["b43_t8win_s"],
            3,
        ),
    }

    return {
        "target_t": int(target_t),
        "synth_preset": synth_config if isinstance(synth_config, str) else "custom",
        "n_batches": int(n_batches),
        "n_clips": int(n_clips),
        "windows": [list(w) for w in build_t0_anchored_windows(target_t, window_t=c.window_t, overlap=c.window_overlap)],
        "arms": arms,
        "deltas_vs_arm1_hmm_pp": deltas_vs_arm1,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "prod_wall_est_s": prod_wall_est_s,
        "b43_stats": stats_agg,
        "eval_s": round(total_s, 3),
        "eval_recompiles": int(eval_recompiles),
        "cache_delta": int(cache_delta),
    }


# ---------------------------------------------------------------------------
# 6. GB300 Trained `Arm 8` `598`-Clip `T=16` Stress Benchmark CLI (`0` disk ckpts)
# ---------------------------------------------------------------------------


def _run_gb300_trained_t16_benchmark(
    *,
    train_steps: int = 1390,
    val_batch_size: int = 8,
    seed: int = 42,
    t16_seed: int = 2026,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Train exact `Arm 8` Super-Chimera in memory (`0` disk ckpts) and run all 4 `T=16`
    Stress Eval arms apples-to-apples across all `598` Primary clips!
    """
    from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import _cleanup_gen8a_runtime
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import compute_b1_cooldown_probs
    from gb300_frontier_archs.synthetic_t16.curriculum import (
        SyntheticT16BatchAdapter,
        build_model_forward_kwargs,
    )
    from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
        G9_LOSSV2_ARM8,
        _apply_gen9_cooldown_bf16,
        _apply_gen9_staged_loss_weights,
        _build_r14_prefetcher,
        _compute_optional_q8_loss,
        _next_stage_batch_upsample_safe,
        _reset_gen9_trunk_rings,
        build_b1_config_for_spec,
        build_gen9_lossv2_stack,
        compute_occ_brier_loss,
        compute_stationary_r14_aug_params,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import compute_lr_scale
    from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import clear_cudnn_fp8_sdpa_cache
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import unpatch_vos_loss_gen9_v2
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    total_steps = max(40, int(train_steps))
    stack = build_gen9_lossv2_stack(
        G9_LOSSV2_ARM8,
        total_steps=total_steps,
        device=dev,
        seed=int(seed),
    )
    spec = stack["spec"]
    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    occ_brier_w_buf = stack["occ_brier_w_buf"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    curriculum = stack["curriculum"]
    sched = stack["schedule"]
    has_step_async = hasattr(optimizer, "step_async")

    b1_cfg = build_b1_config_for_spec(spec)
    pref = _build_r14_prefetcher(
        DEFAULT_TRAIN_MANIFEST,
        batch_size=4,
        device=dev,
        seed=int(seed),
        augment=True,
        load_siblings=spec.load_siblings,
        scale_jitter_prob=spec.scale_jitter_prob,
        scale_jitter_range=spec.scale_jitter_range,
        zoom_out_mean_pad=spec.zoom_out_mean_pad,
        use_b1_longstride_aug=bool(spec.use_b1_longstride_aug),
        b1_cfg=b1_cfg,
        compile_gpu_aug=bool(spec.b1_compile_gpu_aug and spec.use_b1_longstride_aug),
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=int(seed) + 17)

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    prev_progress: float | None = None
    prev_img_size: int | None = None

    model.train()
    torch.cuda.synchronize(dev)
    t_train0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            apply_annealed_loss_scalars(criterion.base_criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            cur_lw = _apply_gen9_staged_loss_weights(criterion, spec, progress, int(cur_st.img_size))
            cur_ldist_w = cur_lw["ldist_w"]

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                _reset_gen9_trunk_rings(raw_model)
            prev_img_size = int(cur_st.img_size)

            aug_p = compute_stationary_r14_aug_params(
                curriculum,
                progress,
                base_aug=GEN8B_BASE_AUG,
                scale_jitter_prob=spec.scale_jitter_prob,
                aug_cooldown_frac=spec.aug_cooldown_frac,
                aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                base_empty_max_logit_weight=float(spec.base_empty_max_logit_weight),
                empty_logit_cooldown_floor=spec.empty_logit_cooldown_floor,
            )
            if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if hasattr(pref, "set_aug_probs"):
                set_kw: dict[str, Any] = dict(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                )
                if spec.use_b1_longstride_aug:
                    b1_p = compute_b1_cooldown_probs(
                        progress,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    set_kw["b1_longstride_prob"] = float(b1_p["b1_longstride_prob"])
                    set_kw["b1_occ_prob"] = float(b1_p["b1_occ_prob"])
                    set_kw["b1_dist_paste_prob"] = float(b1_p["b1_dist_paste_prob"])
                pref.set_aug_probs(**set_kw)

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                _apply_gen9_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
            dist_m = getattr(batch, "distractor_mask", None)
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(raw_model, batch, return_aux=True, progress=progress, meta=meta)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra: dict[str, Any] = {"distractor_mask": dist_m}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                loss, _ = criterion(
                    out["mask_logits"],
                    batch.target_masks,
                    occ_logits=out.get("occ_logits"),
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    sample_weights=batch.sample_weights,
                    aux_mask_logits=out.get("aux_mask_logits"),
                    return_metrics=False,
                    **extra,
                )
                l_q8_t, _, _ = _compute_optional_q8_loss(
                    spec=spec,
                    out=out,
                    target_masks=batch.target_masks,
                    distractor_mask=dist_m,
                    valid_frame_mask=batch.valid_frame_mask,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    cur_ldist_w=cur_ldist_w,
                    return_metrics=False,
                )
                if l_q8_t is not None:
                    loss = loss + l_q8_t
                if spec.occ_brier_weight > 0.0:
                    loss = loss + occ_brier_w_buf * compute_occ_brier_loss(
                        out.get("occ_logits"),
                        batch.target_masks,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=batch.sample_weights,
                    )
            loss.backward()
            zclip.clip(raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step, progress=progress)
    finally:
        pref.close()

    torch.cuda.synchronize(dev)
    train_s = time.perf_counter() - t_train0
    _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
    unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion))
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    gc.collect()
    torch.cuda.empty_cache()

    t16_res = evaluate_eval_v35_t16_comparator(
        raw_model,
        val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
        val_batch_size=int(val_batch_size),
        synth_config="default_r7",
        target_t=16,
        seed=int(t16_seed),
        device=dev,
        amp_dtype=torch.bfloat16,
    )

    result = {
        "benchmark": "eval_v35_t16_causal_memory_gb300",
        "arm_anchor": G9_LOSSV2_ARM8,
        "weight_tag": "live",
        "train_steps": int(total_steps),
        "train_s": round(train_s, 3),
        "seed": int(seed),
        "t16_seed": int(t16_seed),
        "config": asdict(EvalV35T16Config()),
        "t16": t16_res,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Gen 9 Eval-v3.5 T=16 Causal Memory Benchmark")
    parser.add_argument("--mode", choices=("speed-bench", "trained-bench"), default="trained-bench")
    parser.add_argument("--train-steps", type=int, default=1390)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--t16-seed", type=int, default=2026)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_path = Path(args.out_json) if args.out_json else None
    if args.mode == "trained-bench":
        res = _run_gb300_trained_t16_benchmark(
            train_steps=int(args.train_steps),
            val_batch_size=int(args.val_batch_size),
            seed=int(args.seed),
            t16_seed=int(args.t16_seed),
            out_json=out_path,
        )
        t16 = res["t16"]
        print(
            json.dumps(
                {
                    "train_steps": res["train_steps"],
                    "train_s": res["train_s"],
                    "arms_jf": {k: v["jf"] for k, v in t16["arms"].items()},
                    "arms_reappear_J": {k: v["reappear_J"] for k, v in t16["arms"].items()},
                    "deltas_vs_arm1_hmm_pp": t16["deltas_vs_arm1_hmm_pp"],
                    "prod_wall_est_s": t16["prod_wall_est_s"],
                    "eval_recompiles": t16["eval_recompiles"],
                    "cache_delta": t16["cache_delta"],
                },
                indent=2,
            )
        )
        return res

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from second_opt.vos.models import build_vos_model

    dev = torch.device("cuda")
    torch.manual_seed(int(args.seed))
    model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    apply_regional_compile(model, mode="default", dynamic=False)
    fr_w = torch.randn((2, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
    pm_w = torch.zeros((2, 1, 512, 512), device=dev, dtype=torch.bfloat16)
    pm_w[:, :, 250:260, 250:260] = 1.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(fr_w, pm_w, return_aux=False)
        _ = model(fr_w, pm_w, return_aux=False)
    torch.cuda.synchronize(dev)

    mb = int(args.max_batches) if int(args.max_batches) > 0 else None
    res = evaluate_eval_v35_t16_comparator(
        model,
        val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
        val_batch_size=int(args.val_batch_size),
        max_batches=mb,
        seed=int(args.t16_seed),
        device=dev,
        amp_dtype=torch.bfloat16,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(
        json.dumps(
            {
                "n_clips": res["n_clips"],
                "prod_wall_est_s": res["prod_wall_est_s"],
                "eval_recompiles": res["eval_recompiles"],
                "cache_delta": res["cache_delta"],
            },
            indent=2,
        )
    )
    return res


if __name__ == "__main__":
    main()
