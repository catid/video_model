"""Long-Horizon `T=16` `reappear_J` Evaluator & Anchor-Pinned Sliding-Window Rollout (`R7-4`).

Plugs seamlessly into ANY VOS model (`corrgdn2_v2_2048_l8`, `corrgdn2_2h4g2a_2048_l8`,
`deltatok_v5_active_2048_l8`, and `corryaad_ettt_2048_l8`!) strictly under
`@torch.inference_mode()` + `eval_eager_guard(raw_model)` (`0` Dynamo recompiles, `0` cache growth):

  1. **`evaluate_long_horizon_t16` (Native `T=16` Stress-Test Evaluator):**
     - Deterministically constructs reproducible `T=16` long-horizon stress clips strictly from
       a frozen `CachedVOSValSplit` (`val_videos_local.json`: `SA-V`, `LVOS_v2`, `DAVIS17`),
       using strictly intra-split donors (`0` train/val leakage!).
     - Runs a SINGLE native `T=16` forward pass (`t=0` prompt -> `t=1..15` semi-supervised VOS)
       and computes simultaneously for `Raw`, `Occ@0.50`, and `HMM-Bayes` (`stay=0.80`,
       `gamma in (0.25, 0.35, 0.50, 0.75)`):
         * Overall & per-dataset `J`, `F`, `J&F`, `micro_JF`, `early_JF`, `late_JF`,
           `temporal_drift`, `occ_acc`, `occ_f1`, and **`reappear_J`** (`SA-V`, `LVOS_v2`, `DAVIS17`)!
         * Fine-grained multi-gap diagnostics:
             - **`gap1_reappear_J`** (visible frames after Gap #1)
             - **`gap2_reappear_J`** (visible frames after Gap #2 — double-occlusion recovery!)
             - **`reappear_first_frame_J`** (very first visible frame immediately exiting occlusion!)
             - **`crossing_J` / `crossing_F`** (distractor-crossing frames)
             - **`absent_empty_acc`** (exact empty-frame rejection during synthetic occlusion gaps)
             - **`per_mode_JF` & `per_mode_reappear_J`** across all active synthesis modes!
  2. **`evaluate_anchor_pinned_sliding_window` (`R7-4 §3.2` Long-Video Rollout):**
     - Evaluates arbitrary-length videos (`T_clip >= 8..360+`) with a fixed window (`window_t=16`
       or `8`), pinning **Slot 0 = immutable ground-truth `(I_0, M_0)`**, **Slot 1 = dynamic RAM
       anchor** (highest `HMM_p * mask_conf`), and **Slot 2 = dynamic DRM anchor** (highest
       distractor-challenge confident visible frame), with confidence-weighted overlap blending!
  3. **`compare_t8_vs_t16_reappear`:** Structured delta table tracking `+5 to +10 pp` target
     lifts on `SA-V` and `LVOS_v2` `reappear_J`!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
)
from gb300_frontier_archs.synthetic_t16.generator import (
    MODE_NAMES,
    SYNTH_T16_PRESETS,
    SyntheticT16Config,
    SyntheticT16Metadata,
    synthesize_long_horizon_clip_gpu,
)


@dataclass
class _LongHorizonTrackStats:
    """Running exact float64 accumulators for multi-gap `T=16` reappearance & crossing metrics."""

    gap1_j_sum: float = 0.0
    gap1_n: int = 0
    gap2_j_sum: float = 0.0
    gap2_n: int = 0
    first_reapp_j_sum: float = 0.0
    first_reapp_n: int = 0
    crossing_j_sum: float = 0.0
    crossing_f_sum: float = 0.0
    crossing_n: int = 0
    absent_correct: int = 0
    absent_n: int = 0
    mode_jf_sum: dict[str, float] = field(default_factory=lambda: {m: 0.0 for m in MODE_NAMES})
    mode_clips: dict[str, int] = field(default_factory=lambda: {m: 0 for m in MODE_NAMES})
    mode_reapp_j_sum: dict[str, float] = field(default_factory=lambda: {m: 0.0 for m in MODE_NAMES})
    mode_reapp_n: dict[str, int] = field(default_factory=lambda: {m: 0 for m in MODE_NAMES})

    def update(
        self,
        j_eval: torch.Tensor,          # (B, T-1) float64
        f_eval: torch.Tensor,          # (B, T-1) float64
        gt_vis_eval: torch.Tensor,     # (B, T-1) bool
        pred_any_eval: torch.Tensor,   # (B, T-1) bool
        valid_eval: torch.Tensor,      # (B, T-1) bool
        meta: SyntheticT16Metadata,
        is_pad: torch.Tensor | None,
    ) -> None:
        B = int(j_eval.shape[0])
        active_b = (
            (~is_pad.to(device=j_eval.device, dtype=torch.bool))
            if is_pad is not None
            else torch.ones((B,), device=j_eval.device, dtype=torch.bool)
        )
        act_bt = active_b.view(B, 1) & valid_eval

        reapp = meta.is_reappearance_frame[:, 1:].to(device=j_eval.device) & act_bt
        first_reapp = meta.is_reappear_first_frame[:, 1:].to(device=j_eval.device) & act_bt
        gap_idx = meta.gap_index[:, 1:].to(device=j_eval.device)
        crossing = meta.is_distractor_crossing_frame[:, 1:].to(device=j_eval.device) & act_bt
        occ_f = meta.is_occluded_frame[:, 1:].to(device=j_eval.device) & act_bt & (~gt_vis_eval)

        g1_mask = reapp & (gap_idx == 1)
        g2_mask = reapp & (gap_idx >= 2)

        # Single packed D2H scalar reduction per batch (zero per-frame Python loops!)
        scalars = torch.stack(
            [
                torch.where(g1_mask, j_eval, torch.zeros_like(j_eval)).sum(),
                g1_mask.to(torch.float64).sum(),
                torch.where(g2_mask, j_eval, torch.zeros_like(j_eval)).sum(),
                g2_mask.to(torch.float64).sum(),
                torch.where(first_reapp, j_eval, torch.zeros_like(j_eval)).sum(),
                first_reapp.to(torch.float64).sum(),
                torch.where(crossing, j_eval, torch.zeros_like(j_eval)).sum(),
                torch.where(crossing, f_eval, torch.zeros_like(f_eval)).sum(),
                crossing.to(torch.float64).sum(),
                (occ_f & (~pred_any_eval)).to(torch.float64).sum(),
                occ_f.to(torch.float64).sum(),
            ]
        ).cpu().tolist()

        self.gap1_j_sum += float(scalars[0])
        self.gap1_n += int(round(scalars[1]))
        self.gap2_j_sum += float(scalars[2])
        self.gap2_n += int(round(scalars[3]))
        self.first_reapp_j_sum += float(scalars[4])
        self.first_reapp_n += int(round(scalars[5]))
        self.crossing_j_sum += float(scalars[6])
        self.crossing_f_sum += float(scalars[7])
        self.crossing_n += int(round(scalars[8]))
        self.absent_correct += int(round(scalars[9]))
        self.absent_n += int(round(scalars[10]))

        # Per-mode summary (B is small, single packed transfer)
        valid_f = act_bt.to(torch.float64)
        clip_n = valid_f.sum(dim=1).clamp_min(1.0)
        clip_jf = 0.5 * (
            (j_eval * valid_f).sum(dim=1) / clip_n + (f_eval * valid_f).sum(dim=1) / clip_n
        )
        reapp_f = reapp.to(torch.float64)
        clip_reapp_j = (j_eval * reapp_f).sum(dim=1)
        clip_reapp_n = reapp_f.sum(dim=1)

        per_clip = torch.stack(
            [
                meta.mode_ids.to(device=j_eval.device, dtype=torch.float64),
                active_b.to(torch.float64),
                clip_jf,
                clip_reapp_j,
                clip_reapp_n,
            ],
            dim=0,
        ).cpu().tolist()

        for b in range(B):
            if per_clip[1][b] < 0.5:
                continue
            m_idx = int(round(per_clip[0][b]))
            m_name = MODE_NAMES[m_idx] if 0 <= m_idx < len(MODE_NAMES) else "double_occ_reappear"
            self.mode_jf_sum[m_name] += float(per_clip[2][b])
            self.mode_clips[m_name] += 1
            self.mode_reapp_j_sum[m_name] += float(per_clip[3][b])
            self.mode_reapp_n[m_name] += int(round(per_clip[4][b]))

    def summarize(self) -> dict[str, Any]:
        return {
            "gap1_reappear_J": round(self.gap1_j_sum / self.gap1_n, 6) if self.gap1_n > 0 else None,
            "gap1_reappear_frames": self.gap1_n,
            "gap2_reappear_J": round(self.gap2_j_sum / self.gap2_n, 6) if self.gap2_n > 0 else None,
            "gap2_reappear_frames": self.gap2_n,
            "reappear_first_frame_J": (
                round(self.first_reapp_j_sum / self.first_reapp_n, 6) if self.first_reapp_n > 0 else None
            ),
            "reappear_first_frames": self.first_reapp_n,
            "crossing_J": round(self.crossing_j_sum / self.crossing_n, 6) if self.crossing_n > 0 else None,
            "crossing_F": round(self.crossing_f_sum / self.crossing_n, 6) if self.crossing_n > 0 else None,
            "crossing_JF": (
                round(0.5 * (self.crossing_j_sum + self.crossing_f_sum) / self.crossing_n, 6)
                if self.crossing_n > 0
                else None
            ),
            "crossing_frames": self.crossing_n,
            "absent_empty_acc": (
                round(self.absent_correct / float(self.absent_n), 6) if self.absent_n > 0 else None
            ),
            "absent_frames": self.absent_n,
            "per_mode_JF": {
                m: round(self.mode_jf_sum[m] / self.mode_clips[m], 6)
                for m in MODE_NAMES
                if self.mode_clips[m] > 0
            },
            "per_mode_reappear_J": {
                m: round(self.mode_reapp_j_sum[m] / self.mode_reapp_n[m], 6)
                for m in MODE_NAMES
                if self.mode_reapp_n[m] > 0
            },
        }


def _update_raw_occ50_and_long_stats(
    acc_raw: Any,
    acc_occ50: Any,
    long_raw: _LongHorizonTrackStats,
    long_occ50: _LongHorizonTrackStats,
    mask_logits: torch.Tensor,
    targets: torch.Tensor,
    dataset_ids: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None,
    occ_logits: torch.Tensor | None,
    is_pad: torch.Tensor | None,
    meta: SyntheticT16Metadata,
    threshold: float = 0.5,
    occ_gate_threshold: float = 0.50,
) -> None:
    """Single disk-dilation GPU pass updating `Raw` + `Occ@0.50` accumulators AND multi-gap `T=16` stats."""
    from second_opt.vos.metrics import compute_vos_frame_jf_torch

    pred_t = mask_logits.detach()
    if pred_t.ndim == 5:
        pred_t = pred_t[:, :, 0]
    gt_t = targets.detach()
    if gt_t.ndim == 5:
        gt_t = gt_t[:, :, 0]

    logit_th = math.log(threshold / max(1e-7, 1.0 - threshold))
    pred_b = pred_t[:, 1:] > logit_th
    gt_b = gt_t[:, 1:] if gt_t.dtype == torch.bool else (gt_t[:, 1:] > 0.5)

    j_raw, f_raw, pred_any_raw, gt_any_raw = compute_vos_frame_jf_torch(
        pred_b, gt_b, bound_th=acc_raw.bound_th
    )

    if occ_logits is not None and mask_logits.shape[1] > 1:
        occ_t = occ_logits.detach()
        if occ_t.ndim == 3:
            occ_t = occ_t[:, :, 0]
        pred_vis_gpu = occ_t[:, 1:] > 0.0
        occ_prob = torch.sigmoid(occ_t.float())[:, 1:]
        vis_gate = occ_prob >= float(occ_gate_threshold)
        empty_jf = (~gt_any_raw).to(torch.float64)
        j_occ50 = torch.where(vis_gate, j_raw, empty_jf)
        f_occ50 = torch.where(vis_gate, f_raw, empty_jf)
        pred_any_occ50 = pred_any_raw & vis_gate
    else:
        pred_vis_gpu = pred_any_raw
        j_occ50 = j_raw
        f_occ50 = f_raw
        pred_any_occ50 = pred_any_raw

    val_eval = (
        valid_frame_mask[:, 1:].to(device=j_raw.device, dtype=torch.bool)
        if valid_frame_mask is not None
        else torch.ones_like(gt_any_raw, dtype=torch.bool)
    )
    long_raw.update(j_raw, f_raw, gt_any_raw, pred_any_raw, val_eval, meta, is_pad)
    long_occ50.update(j_occ50, f_occ50, gt_any_raw, pred_any_occ50, val_eval, meta, is_pad)

    packed = torch.stack(
        [
            j_raw,
            f_raw,
            j_occ50,
            f_occ50,
            gt_any_raw.to(torch.float64),
            pred_vis_gpu.to(torch.float64),
        ],
        dim=0,
    ).cpu().tolist()
    j_r_cpu, f_r_cpu, j_o_cpu, f_o_cpu, gt_vis_f, pred_vis_f = packed
    gt_vis_cpu = [[v > 0.5 for v in row] for row in gt_vis_f]
    pred_vis_cpu = [[v > 0.5 for v in row] for row in pred_vis_f]

    valid_eval_cpu: list[list[bool]] | None = None
    if valid_frame_mask is not None:
        valid_eval_cpu = valid_frame_mask.detach().cpu().numpy().astype(bool)[:, 1:].tolist()

    pad_np = is_pad.detach().cpu().numpy().astype(bool) if is_pad is not None else None
    ds_list = dataset_ids.detach().cpu().tolist() if isinstance(dataset_ids, torch.Tensor) else list(dataset_ids)

    bsz = mask_logits.shape[0]
    for b in range(bsz):
        if pad_np is not None and pad_np[b]:
            continue
        ds_name = acc_raw.dataset_names[int(ds_list[b])]
        v_row = valid_eval_cpu[b] if valid_eval_cpu is not None else None
        acc_raw._accumulate_clip_frames(ds_name, j_r_cpu[b], f_r_cpu[b], gt_vis_cpu[b], pred_vis_cpu[b], v_row)
        acc_occ50._accumulate_clip_frames(ds_name, j_o_cpu[b], f_o_cpu[b], gt_vis_cpu[b], pred_vis_cpu[b], v_row)


@torch.inference_mode()
def evaluate_anchor_pinned_sliding_window(
    raw_model: nn.Module,
    frames: torch.Tensor,          # (B, T_total, 3, H, W)
    prompt_mask: torch.Tensor,     # (B, 1, H, W)
    *,
    window_t: int = 16,
    overlap: int = 2,
    use_dynamic_ram_drm: bool = True,
    hmm_stay_prob: float = 0.80,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """`R7-4 §3.2` Anchor-Pinned Sliding-Window Rollout for arbitrary-length clips (`T_total >= window_t`).

    Window slot layout (`W = window_t`, e.g. `16` or `8`):
      - **Slot `0` (IMMUTABLE):** Ground-truth `(frames[:, 0], prompt_mask)`.
      - **Slots `1..2` (Dynamic `DAM4SAM` RAM/DRM Anchors, when `use_dynamic_ram_drm=True` and `window_t >= 6`):**
          * Slot `1` (`RAM`): most recent high-confidence visible frame (`score = p_occ * mean_fg_conf`),
          * Slot `2` (`DRM`): highest distractor-challenge confident visible frame (highest boundary uncertainty!).
      - **Active Query Slots:** Slide across `t = 1..T_total-1` with `overlap`-frame confidence-weighted
        logit blending, returning exact `(B, T_total, 1, H, W)` `mask_logits` and `(B, T_total, 1)` `occ_logits`!
    """
    from second_opt.vos.metrics import hmm_smooth_occ_posterior

    B, T_tot, C, H, W = frames.shape
    dev = frames.device
    win_t = max(2, int(window_t))

    if T_tot <= win_t:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            out = raw_model(frames, prompt_mask, return_aux=False)
        res: dict[str, torch.Tensor] = {"mask_logits": out["mask_logits"].float()}
        if out.get("occ_logits") is not None:
            res["occ_logits"] = out["occ_logits"].float()
        return res

    use_anchors = bool(use_dynamic_ram_drm and win_t >= 6)
    n_dyn = 2 if use_anchors else 0
    n_query = win_t - 1 - n_dyn
    ov = min(max(0, int(overlap)), max(0, n_query - 1))
    stride = max(1, n_query - ov)

    logits_acc = torch.zeros((B, T_tot, 1, H, W), device=dev, dtype=torch.float32)
    weight_acc = torch.zeros((B, T_tot, 1, 1, 1), device=dev, dtype=torch.float32)
    occ_acc = torch.zeros((B, T_tot, 1), device=dev, dtype=torch.float32)
    occ_w_acc = torch.zeros((B, T_tot, 1), device=dev, dtype=torch.float32)
    has_occ = False

    # Initialize RAM/DRM anchor indices to t=0 until confident visible predictions arrive
    ram_idx = torch.zeros((B,), device=dev, dtype=torch.long)
    drm_idx = torch.zeros((B,), device=dev, dtype=torch.long)
    best_ram_score = torch.full((B,), -1.0, device=dev, dtype=torch.float32)
    best_drm_score = torch.full((B,), -1.0, device=dev, dtype=torch.float32)

    b_arange = torch.arange(B, device=dev)
    t_start = 1
    first_win = True

    while t_start < T_tot:
        q_end = min(T_tot, t_start + n_query)
        q_ts = list(range(t_start, q_end))
        # Pad short final tail cleanly by repeating last frame index (never writes past T_tot)
        q_ts_pad = q_ts + [T_tot - 1] * (n_query - len(q_ts))
        q_idx_t = torch.tensor(q_ts_pad, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)  # (B, n_query)

        if use_anchors:
            t0_col = torch.zeros((B, 1), device=dev, dtype=torch.long)
            win_idx = torch.cat(
                [t0_col, ram_idx.unsqueeze(1), drm_idx.unsqueeze(1), q_idx_t], dim=1
            )  # (B, win_t)
            q_offset = 3
        else:
            t0_col = torch.zeros((B, 1), device=dev, dtype=torch.long)
            win_idx = torch.cat([t0_col, q_idx_t], dim=1)
            q_offset = 1

        win_frames = frames[b_arange.unsqueeze(1), win_idx]  # (B, win_t, 3, H, W)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            out = raw_model(win_frames, prompt_mask, return_aux=False)

        ml = out["mask_logits"].float()  # (B, win_t, 1, H, W)
        ol = out.get("occ_logits")
        if ol is not None:
            has_occ = True
            ol_f = ol.float()
            if ol_f.ndim == 2:
                ol_f = ol_f.unsqueeze(-1)
            p_hmm = hmm_smooth_occ_posterior(
                ol_f, stay_prob=float(hmm_stay_prob), from_logits=True, pin_t0_visible=True
            )
            if p_hmm.ndim == 3:
                p_hmm = p_hmm.squeeze(-1)  # (B, win_t)
        else:
            ol_f = None
            p_hmm = torch.ones((B, win_t), device=dev, dtype=torch.float32)

        if first_win:
            logits_acc[:, 0] = ml[:, 0]
            weight_acc[:, 0] = 1.0
            if ol_f is not None:
                occ_acc[:, 0] = ol_f[:, 0]
                occ_w_acc[:, 0] = 1.0
            first_win = False

        # Confidence-weighted accumulation strictly on real query frames `q_ts`
        probs = torch.sigmoid(ml[:, q_offset : q_offset + len(q_ts)])  # (B, n_real, 1, H, W)
        # Pixel confidence = 1 - entropy proxy `4*p*(1-p)` averaged spatially, weighted by p_hmm
        pix_conf = (1.0 - 4.0 * probs * (1.0 - probs)).mean(dim=(2, 3, 4))  # (B, n_real)
        frame_w = (0.25 + 0.75 * pix_conf * p_hmm[:, q_offset : q_offset + len(q_ts)]).clamp(0.1, 2.0)

        for local_i, abs_t in enumerate(q_ts):
            w_b = frame_w[:, local_i].view(B, 1, 1, 1)
            logits_acc[:, abs_t] += ml[:, q_offset + local_i] * w_b
            weight_acc[:, abs_t] += w_b
            if ol_f is not None:
                wo_b = frame_w[:, local_i].view(B, 1)
                occ_acc[:, abs_t] += ol_f[:, q_offset + local_i] * wo_b
                occ_w_acc[:, abs_t] += wo_b

            # Update dynamic RAM (clean high-conf visible) & DRM (high-uncertainty distractor visible) anchors
            if use_anchors:
                p_vis_i = p_hmm[:, q_offset + local_i]
                fg_area_i = (probs[:, local_i] > 0.5).float().mean(dim=(1, 2, 3))
                conf_vis = (p_vis_i >= 0.65) & (fg_area_i >= 0.002)
                ram_sc = p_vis_i * pix_conf[:, local_i]
                # Distractor challenge proxy: moderate uncertainty while clearly visible!
                unc_i = (4.0 * probs[:, local_i] * (1.0 - probs[:, local_i])).mean(dim=(1, 2, 3))
                drm_sc = p_vis_i * unc_i

                upd_ram = conf_vis & (ram_sc >= best_ram_score * 0.90)
                best_ram_score = torch.where(upd_ram, ram_sc, best_ram_score)
                ram_idx = torch.where(upd_ram, torch.full_like(ram_idx, abs_t), ram_idx)

                upd_drm = conf_vis & (drm_sc > best_drm_score)
                best_drm_score = torch.where(upd_drm, drm_sc, best_drm_score)
                drm_idx = torch.where(upd_drm, torch.full_like(drm_idx, abs_t), drm_idx)

        if q_end >= T_tot:
            break
        t_start += stride

    out_dict: dict[str, torch.Tensor] = {
        "mask_logits": logits_acc / weight_acc.clamp_min(1e-6),
    }
    if has_occ:
        out_dict["occ_logits"] = occ_acc / occ_w_acc.clamp_min(1e-6)
    return out_dict


@torch.inference_mode()
def evaluate_long_horizon_t16(
    raw_model: nn.Module,
    val_split: CachedVOSValSplit | None = None,
    *,
    val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    val_batch_size: int = 8,
    max_batches: int | None = None,
    synth_config: SyntheticT16Config | str = "default_r7",
    target_t: int = 16,
    seed: int = 2026,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype = torch.bfloat16,
    threshold: float = 0.5,
    occ_gate_threshold: float = 0.50,
    hmm_bayes_stay: float = 0.80,
    hmm_bayes_gamma_sweep: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    use_sliding_window: bool = False,
    sliding_window_t: int = 8,
    check_zero_cache_growth: bool = True,
) -> dict[str, Any]:
    """Evaluate ANY VOS model on deterministic `T=16` multi-gap long-horizon stress clips (`SA-V / LVOS_v2 / DAVIS17`).

    Strictly uses intra-split donors (`0` train/val leakage), runs under `@torch.inference_mode()`
    + `eval_eager_guard(raw_model)` (`0` Dynamo recompiles, `0` cache growth), and reports
    full `Raw` + `Occ@0.50` + `HMM-Bayes` metrics PLUS `gap1_reappear_J`, `gap2_reappear_J`,
    `reappear_first_frame_J`, `crossing_JF`, `absent_empty_acc`, and per-dataset `reappear_J`!
    """
    from second_opt.vos.metrics import VOSMetricAccumulator, hmm_smooth_occ_posterior
    from second_opt.vos.train_vos import _apply_hmm_bayesian_from_p_hmm

    split = (
        val_split
        if val_split is not None
        else CachedVOSValSplit(val_manifest, batch_size=val_batch_size, max_batches=max_batches)
    )
    dev = torch.device(device)
    was_training = raw_model.training
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    compiles_before = dynamo_compile_count()
    t0 = time.perf_counter()

    ds_names = list(split.dataset_names)
    acc_raw = VOSMetricAccumulator(ds_names, threshold=threshold)
    acc_occ50 = VOSMetricAccumulator(ds_names, threshold=threshold)
    gammas = [float(g) for g in hmm_bayes_gamma_sweep if float(g) > 0.0]
    acc_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(ds_names, threshold=threshold) for g in gammas
    }
    long_raw = _LongHorizonTrackStats()
    long_occ50 = _LongHorizonTrackStats()

    eff_cfg = SYNTH_T16_PRESETS[synth_config] if isinstance(synth_config, str) else synth_config

    try:
        raw_model.eval()
        with eval_eager_guard(raw_model):
            for bi, batch_t8 in enumerate(split.iter_gpu_batches(dev, dtype=amp_dtype)):
                # Strictly deterministic per-batch GPU generator -> reproducible A/B across models!
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(seed) + bi * 1009)
                batch_t16, meta = synthesize_long_horizon_clip_gpu(
                    batch_t8,
                    batch_b=None,  # Strictly intra-split rolled donor -> 0 train/val leakage!
                    config=eff_cfg,
                    target_t=int(target_t),
                    return_metadata=True,
                    generator=gen,
                )

                if use_sliding_window:
                    out = evaluate_anchor_pinned_sliding_window(
                        raw_model,
                        batch_t16.frames,
                        batch_t16.prompt_mask,
                        window_t=int(sliding_window_t),
                        hmm_stay_prob=float(hmm_bayes_stay),
                        amp_dtype=amp_dtype,
                    )
                else:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                        out = raw_model(batch_t16.frames, batch_t16.prompt_mask, return_aux=False)

                mask_logits = out["mask_logits"]
                occ_logits = out.get("occ_logits")

                _update_raw_occ50_and_long_stats(
                    acc_raw,
                    acc_occ50,
                    long_raw,
                    long_occ50,
                    mask_logits,
                    batch_t16.target_masks,
                    batch_t16.dataset_ids,
                    valid_frame_mask=batch_t16.valid_frame_mask,
                    occ_logits=occ_logits,
                    is_pad=batch_t16.is_pad,
                    meta=meta,
                    threshold=threshold,
                    occ_gate_threshold=occ_gate_threshold,
                )

                if acc_hmm:
                    p_hmm = (
                        hmm_smooth_occ_posterior(
                            occ_logits,
                            stay_prob=float(hmm_bayes_stay),
                            from_logits=True,
                            pin_t0_visible=True,
                        )
                        if (occ_logits is not None and mask_logits.shape[1] > 1)
                        else None
                    )
                    for g_val, acc_hb in acc_hmm.items():
                        if p_hmm is not None:
                            eval_hb, from_logits_hb = _apply_hmm_bayesian_from_p_hmm(
                                mask_logits, p_hmm, g_val, threshold=threshold
                            )
                        else:
                            eval_hb, from_logits_hb = mask_logits, True
                        acc_hb.update_batch(
                            eval_hb,
                            batch_t16.target_masks,
                            batch_t16.dataset_ids,
                            valid_frame_mask=batch_t16.valid_frame_mask,
                            occ_logits=occ_logits,
                            is_pad=batch_t16.is_pad,
                            from_logits=from_logits_hb,
                        )
    finally:
        raw_model.train(was_training)

    elapsed_s = time.perf_counter() - t0
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    compiles_after = dynamo_compile_count()
    cache_delta = int(cache_after - cache_before)
    eval_recompiles = int(compiles_after - compiles_before)

    if check_zero_cache_growth and cache_delta != 0:
        raise AssertionError(
            f"Dynamic cache grew during T=16 eval_eager_guard: {cache_before} -> {cache_after}"
        )
    if eval_recompiles != 0:
        raise AssertionError(f"Unexpected Dynamo recompile(s) during T=16 eval: {eval_recompiles}")

    raw_sum = acc_raw.summarize()
    occ50_sum = acc_occ50.summarize()
    hmm_by_gamma: dict[str, dict[str, Any]] = {}
    best_hmm_jf = -1.0
    best_hmm_gamma: float | None = None
    best_hmm_reapp: float | None = None
    best_hmm_per_ds_reapp: dict[str, float | None] = {}

    for g_val, acc_hb in acc_hmm.items():
        hs = acc_hb.summarize()
        jf = float(hs["J_and_F"])
        hmm_by_gamma[f"{g_val:.2f}"] = {
            "J": float(hs["J"]),
            "F": float(hs["F"]),
            "JF": jf,
            "micro_JF": float(hs["micro_JF"]),
            "reappear_J": hs["reappear_J"],
        }
        if jf > best_hmm_jf:
            best_hmm_jf = jf
            best_hmm_gamma = g_val
            best_hmm_reapp = hs["reappear_J"]
            best_hmm_per_ds_reapp = {
                k: v.get("reappear_J") for k, v in hs["per_dataset"].items()
            }

    return {
        "target_t": int(target_t),
        "synth_preset": synth_config if isinstance(synth_config, str) else "custom",
        "use_sliding_window": bool(use_sliding_window),
        "n_clips": int(raw_sum["total_clips"]),
        "n_datasets": len(raw_sum["per_dataset"]),
        "raw_J": float(raw_sum["J"]),
        "raw_F": float(raw_sum["F"]),
        "raw_JF": float(raw_sum["J_and_F"]),
        "raw_micro_JF": float(raw_sum["micro_JF"]),
        "raw_reappear_J": raw_sum["reappear_J"],
        "raw_temporal_drift": float(raw_sum.get("temporal_drift", 0.0)),
        "occ50_JF": float(occ50_sum["J_and_F"]),
        "occ50_reappear_J": occ50_sum["reappear_J"],
        "hmm_bayes_best_JF": round(best_hmm_jf, 6) if best_hmm_jf >= 0.0 else float(raw_sum["J_and_F"]),
        "hmm_bayes_best_gamma": best_hmm_gamma,
        "hmm_bayes_best_reappear_J": best_hmm_reapp,
        "hmm_bayes_by_gamma": hmm_by_gamma,
        "occ_acc": float(raw_sum["occ_acc"]),
        "occ_f1": float(raw_sum["occ_f1"]),
        "per_dataset_JF": {
            k: round(float(v["JF"]), 6) for k, v in raw_sum["per_dataset"].items()
        },
        "per_dataset_reappear_J_raw": {
            k: v.get("reappear_J") for k, v in raw_sum["per_dataset"].items()
        },
        "per_dataset_reappear_J_occ50": {
            k: v.get("reappear_J") for k, v in occ50_sum["per_dataset"].items()
        },
        "per_dataset_reappear_J_hmm": best_hmm_per_ds_reapp,
        "long_horizon_raw": long_raw.summarize(),
        "long_horizon_occ50": long_occ50.summarize(),
        "eval_s": round(elapsed_s, 3),
        "cache_delta": cache_delta,
        "eval_recompiles": eval_recompiles,
    }


def compare_t8_vs_t16_reappear(
    baseline_res: dict[str, Any],
    candidate_res: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact `Δ reappear_J` & multi-gap deltas (in pp) between baseline and candidate evals."""

    def _pp_delta(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round((float(b) - float(a)) * 100.0, 3)

    per_ds_delta: dict[str, float | None] = {}
    base_ds = baseline_res.get("per_dataset_reappear_J_raw", {})
    cand_ds = candidate_res.get("per_dataset_reappear_J_raw", {})
    for ds_k in sorted(set(base_ds.keys()) | set(cand_ds.keys())):
        per_ds_delta[ds_k] = _pp_delta(base_ds.get(ds_k), cand_ds.get(ds_k))

    lh_b = baseline_res.get("long_horizon_raw", {})
    lh_c = candidate_res.get("long_horizon_raw", {})
    return {
        "delta_raw_JF_pp": _pp_delta(baseline_res.get("raw_JF"), candidate_res.get("raw_JF")),
        "delta_hmm_JF_pp": _pp_delta(
            baseline_res.get("hmm_bayes_best_JF"), candidate_res.get("hmm_bayes_best_JF")
        ),
        "delta_raw_reappear_J_pp": _pp_delta(
            baseline_res.get("raw_reappear_J"), candidate_res.get("raw_reappear_J")
        ),
        "delta_occ50_reappear_J_pp": _pp_delta(
            baseline_res.get("occ50_reappear_J"), candidate_res.get("occ50_reappear_J")
        ),
        "delta_hmm_reappear_J_pp": _pp_delta(
            baseline_res.get("hmm_bayes_best_reappear_J"),
            candidate_res.get("hmm_bayes_best_reappear_J"),
        ),
        "delta_gap1_reappear_J_pp": _pp_delta(
            lh_b.get("gap1_reappear_J"), lh_c.get("gap1_reappear_J")
        ),
        "delta_gap2_reappear_J_pp": _pp_delta(
            lh_b.get("gap2_reappear_J"), lh_c.get("gap2_reappear_J")
        ),
        "delta_reappear_first_frame_J_pp": _pp_delta(
            lh_b.get("reappear_first_frame_J"), lh_c.get("reappear_first_frame_J")
        ),
        "delta_crossing_JF_pp": _pp_delta(lh_b.get("crossing_JF"), lh_c.get("crossing_JF")),
        "delta_per_dataset_reappear_J_raw_pp": per_ds_delta,
    }


__all__ = [
    "compare_t8_vs_t16_reappear",
    "evaluate_anchor_pinned_sliding_window",
    "evaluate_long_horizon_t16",
]
