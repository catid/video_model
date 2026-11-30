#!/usr/bin/env python3
"""Post-Gen-9B Offline Weight Soup (Stage A) & Diverse Logit Ensemble (Stage B) Evaluator.

Strictly causal, zero training mutation, locked frozen SHA-256 Primary & Custom Val manifests.
Evaluates:
  - Stage A: Intra-run co-basin FP64 weight interpolation W(alpha) = alpha*ema + (1-alpha)*raw
             for alpha in {1.00, 0.85, 0.70, 0.50} on g9b_3, g9b_7 (and g9b_1).
  - Stage B: Diverse multi-model logit ensemble (2-way g9b_3 + g9b_7 and 3-way + g9b_1),
             fusing BOTH mask_logits AND occ_logits BEFORE HMM-Bayes-v2 & Std-HMM across:
             base, leg_tta_comp (Gen 8B/9B Custom record pipeline), ev3_tta_comp, and ms640_comp.

Usage:
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/eval_gen9b_soup_and_ensemble.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import second_opt.vos.metrics as _vos_metrics
from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset
from second_opt.vos.metrics import (
    VOSMetricAccumulator,
    build_gt_boundary_cache,
    compute_vos_frame_jf_packed_sweeps,
    compute_vos_frame_jf_torch,
)
from second_opt.vos.hyena_nd import invalidate_eval_filter_cache
from second_opt.vos.models import VOSModelConfig, build_vos_model
from second_opt.vos.train_vos import (
    _apply_hmm_bayes_v2_gate,
    _apply_hmm_bayesian_from_p_hmm,
    _combine_binary_hflip_tta,
    _compute_causal_adj_frame_corr,
    _compute_extra_val_summary_stats,
    _eval_model_forward_tta,
    _eval_roi_zoom_batch,
    _eval_roi_zoom_v3_batch,
    _eval_sam2long_batch,
    _hmm_filter_occ_adaptive,
    eval_eager_guard,
)

DEFAULT_CHECKPOINTS: dict[str, Path] = {
    "g9b_3": REPO_ROOT / "results_vos/gen9b_full/g9b_3_fast2tap_ic2_flagship/checkpoint.pt",
    "g9b_7": REPO_ROOT / "results_vos/gen9b_full/g9b_7_ic2_s8win2_v9_chimera/checkpoint.pt",
    "g9b_1": REPO_ROOT / "results_vos/gen9b_full/g9b_1_fast2tap_v2_flagship/checkpoint.pt",
}
PRIMARY_VAL_MANIFEST = REPO_ROOT / "data/manifests/val_videos.json"
CUSTOM_VAL_MANIFEST = REPO_ROOT / "data/manifests/custom_val_videos.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "results_vos/gen9b_ensemble/summary.json"


def _invalidate_all_caches(model: nn.Module) -> None:
    invalidate_eval_filter_cache(model)
    try:
        from second_opt.vos.hyena_nd import invalidate_eval_filter_cache as _hyena_inv

        _hyena_inv(model)
    except Exception:
        pass


def _build_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    preset = str(ckpt["model_preset"])
    mcfg = dict(ckpt.get("model_config") or {})
    valid_fields = set(getattr(VOSModelConfig, "__dataclass_fields__", {}).keys())
    build_kw: dict[str, Any] = {}
    for k, v in mcfg.items():
        if k in valid_fields and k not in ("family", "preset_name"):
            build_kw[k] = v
    build_kw["hyena_backend"] = "triton"
    build_kw["grad_checkpoint"] = False
    build_kw["use_fp8_sdpa"] = False
    model = build_vos_model(preset, **build_kw).to(device)
    try:
        from second_opt.vos import fused_gn_gelu as _fgn_mod

        if hasattr(_fgn_mod, "set_fused_gn_gelu_enabled"):
            _fgn_mod.set_fused_gn_gelu_enabled(model, True)
    except Exception:
        pass
    model.eval()
    return model, ckpt


def _make_interpolated_state_dict(
    ema_sd: dict[str, torch.Tensor],
    raw_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Exact FP64 co-basin interpolation W(alpha) = alpha * ema + (1 - alpha) * raw."""
    a = float(alpha)
    if abs(a - 1.0) <= 1e-12:
        return ema_sd
    if abs(a) <= 1e-12:
        return raw_sd
    out: dict[str, torch.Tensor] = {}
    for k, v_ema in ema_sd.items():
        v_raw = raw_sd.get(k)
        if v_raw is not None and v_ema.is_floating_point() and v_raw.shape == v_ema.shape:
            out[k] = (a * v_ema.to(torch.float64) + (1.0 - a) * v_raw.to(torch.float64)).to(dtype=v_ema.dtype)
        else:
            out[k] = v_ema
    return out


def _load_sd_into_model(model: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(
            f"[warn] load_state_dict missing={len(missing)} unexpected={len(unexpected)} "
            f"(first={missing[:3]}, {unexpected[:3]})",
            flush=True,
        )
    _invalidate_all_caches(model)


def _extract_reapp_j(summary: dict[str, Any]) -> float | None:
    pd = summary.get("per_dataset")
    if not isinstance(pd, dict):
        return None
    vals: list[float] = []
    # Prefer weighted reappear mean if counts are present, else macro over datasets with reappear_J
    num = 0.0
    den = 0.0
    for ds_info in pd.values():
        if not isinstance(ds_info, dict):
            continue
        rj = ds_info.get("reappear_J")
        rc = ds_info.get("reappear_frames", ds_info.get("reappear_count", 0))
        if rj is not None and math.isfinite(float(rj)):
            vals.append(float(rj))
            if rc and int(rc) > 0:
                num += float(rj) * float(rc)
                den += float(rc)
    if den > 0.0:
        return round(num / den, 6)
    return round(sum(vals) / len(vals), 6) if vals else None


def _compact_metrics(summary: dict[str, Any], *, is_custom: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "J_and_F": round(float(summary["J_and_F"]), 6),
        "J": round(float(summary["J"]), 6),
        "F": round(float(summary["F"]), 6),
        "occ_acc": round(float(summary.get("occ_acc", 0.0)), 6),
        "occ_f1": round(float(summary.get("occ_f1", 0.0)), 6),
    }
    rj = _extract_reapp_j(summary)
    if rj is not None:
        out["reapp_J"] = rj
    for ds_k in ("DAVIS17", "SA-V", "LVOS_v2"):
        if ds_k in summary:
            out[ds_k] = round(float(summary[ds_k]), 6)
    if is_custom:
        m_macro, m_ndoms, micro = _compute_extra_val_summary_stats(summary)
        if m_macro is not None:
            out["M_multi_clip_macro"] = round(float(m_macro), 6)
            out["M_multi_clip_n_domains"] = int(m_ndoms)
        if micro is not None:
            out["micro_JF"] = round(float(micro), 6)
    return out


def _fuse_multi_model_logits(
    tensors: list[torch.Tensor],
    weights: Sequence[float],
    *,
    mode: str,
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse M model logit tensors (mask or occ) BEFORE HMM gating."""
    mode_l = mode.strip().lower()
    w_sum = sum(float(w) for w in weights)
    ws = [float(w) / w_sum for w in weights]

    if mode_l == "prob_mean":
        p_acc: torch.Tensor | None = None
        for t, w in zip(tensors, ws):
            pt = torch.sigmoid(t.float()) * w
            p_acc = pt if p_acc is None else (p_acc + pt)
        assert p_acc is not None
        p_c = p_acc.clamp(min=eps, max=1.0 - eps)
        return torch.log(p_c) - torch.log1p(-p_c)

    if mode_l == "conf_clamped":
        c = max(1e-3, float(clamp_val))
        beta = max(0.0, float(conf_beta))
        num: torch.Tensor | None = None
        den: torch.Tensor | None = None
        for t, w in zip(tensors, ws):
            zf = t.float()
            zc = zf.clamp(min=-c, max=c)
            cw = w * (1.0 + beta * (torch.sigmoid(zf) - 0.5).abs())
            num = cw * zc if num is None else (num + cw * zc)
            den = cw if den is None else (den + cw)
        assert num is not None and den is not None
        return num / den.clamp_min(1e-6)

    if mode_l == "logit_avg":
        acc: torch.Tensor | None = None
        for t, w in zip(tensors, ws):
            term = t.float() * w
            acc = term if acc is None else (acc + term)
        assert acc is not None
        return acc

    raise ValueError(f"Unsupported fusion mode: {mode!r}")


@torch.inference_mode()
def _eval_stage_a_single_alpha(
    model: nn.Module,
    val_loader: FixedVOSValidationLoader,
    dataset_names: list[str],
    device: torch.device,
    *,
    std_gammas: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    v2_gammas: Sequence[float] = (0.25, 0.35, 0.50),
) -> dict[str, Any]:
    """Fast GPU Stage-A evaluation: Base + Std-HMM + Adaptive HMM-Bayes-v2."""
    acc_base = VOSMetricAccumulator(dataset_names, threshold=0.5)
    acc_std = {g: VOSMetricAccumulator(dataset_names, threshold=0.5) for g in std_gammas}
    acc_v2 = {g: VOSMetricAccumulator(dataset_names, threshold=0.5) for g in v2_gammas}
    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)

    with eval_eager_guard(model):
        for batch in val_loader:
            frames = batch.frames.to(device, non_blocking=True)
            prompt = batch.prompt_mask.to(device, non_blocking=True).contiguous()
            targets = batch.target_masks.to(device, non_blocking=True)
            valid = batch.valid_frame_mask.to(device, non_blocking=True)
            is_pad = batch.is_pad.to(device, non_blocking=True) if batch.is_pad is not None else None
            ds_ids = (
                batch.dataset_ids.to(device, non_blocking=True)
                if isinstance(batch.dataset_ids, torch.Tensor)
                else batch.dataset_ids
            )

            with amp_ctx():
                out = model(frames, prompt, return_aux=False)
            z = out["mask_logits"]
            o = out.get("occ_logits")

            pred_raw_b = z[:, 1:, 0] > 0.0
            gt_eval_b = targets[:, 1:, 0] > 0.5
            gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc_base.bound_th)
            j_raw, f_raw, pred_any_raw, gt_any_raw = compute_vos_frame_jf_torch(
                pred_raw_b, gt_eval_b, bound_th=acc_base.bound_th, gt_cache=gt_cache
            )
            occ_vis_t: torch.Tensor | None = None
            if o is not None:
                o2 = o[:, :, 0] if o.ndim == 3 else o
                occ_vis_t = o2[:, 1:] > 0.0
            pred_vis = occ_vis_t if occ_vis_t is not None else pred_any_raw
            acc_base.update_batch_from_jf(
                j_raw, f_raw, gt_any_raw, pred_vis, ds_ids, valid_frame_mask=valid, is_pad=is_pad
            )

            packed_accs: list[VOSMetricAccumulator] = []
            packed_preds: list[torch.Tensor] = []
            if o is not None:
                p_hmm_std = _vos_metrics.hmm_smooth_occ_posterior(
                    o, stay_prob=0.80, stay_vis=0.85, stay_abs=0.72, from_logits=True, pin_t0_visible=True
                )
                for g_val, acc_s in acc_std.items():
                    ev_s, fl_s = _apply_hmm_bayesian_from_p_hmm(z, p_hmm_std, g_val, threshold=0.5, tau_vis=0.70)
                    pb_s = ev_s[:, 1:, 0] if ev_s.dtype == torch.bool else ((ev_s[:, 1:, 0] > 0.0) if fl_s else (ev_s[:, 1:, 0] > 0.5))
                    packed_accs.append(acc_s)
                    packed_preds.append(pb_s)

                c_adj = _compute_causal_adj_frame_corr(frames)
                p_hmm_v2 = _hmm_filter_occ_adaptive(o, c_adj, pin_t0_visible=True)
                for g_val, acc_v in acc_v2.items():
                    pb_v = _apply_hmm_bayes_v2_gate(z, p_hmm_v2, c_adj, gamma=g_val, threshold=0.5)[:, 1:, 0]
                    packed_accs.append(acc_v)
                    packed_preds.append(pb_v)

                j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                    pred_raw_b, packed_preds, gt_cache, j_raw, f_raw
                )
                for acc_k, j_k, f_k, pany_k in zip(packed_accs, j_list, f_list, pany_list):
                    acc_k.update_batch_from_jf(
                        j_k, f_k, gt_any_raw, occ_vis_t if occ_vis_t is not None else pany_k,
                        ds_ids, valid_frame_mask=valid, is_pad=is_pad,
                    )

    base_s = acc_base.summarize()
    std_by_g = {f"{g:g}": _compact_metrics(a.summarize()) for g, a in acc_std.items()}
    best_std_g = max(std_by_g, key=lambda k: std_by_g[k]["J_and_F"])
    v2_by_g = {f"{g:g}": _compact_metrics(a.summarize()) for g, a in acc_v2.items()}
    best_v2_g = max(v2_by_g, key=lambda k: v2_by_g[k]["J_and_F"])
    return {
        "base": _compact_metrics(base_s),
        "std_hmm_best_gamma": float(best_std_g),
        "std_hmm_best": std_by_g[best_std_g],
        "std_hmm_by_gamma": {k: v["J_and_F"] for k, v in std_by_g.items()},
        "hmm_v2_best_gamma": float(best_v2_g),
        "hmm_v2_best": v2_by_g[best_v2_g],
        "hmm_v2_by_gamma": {k: v["J_and_F"] for k, v in v2_by_g.items()},
    }


@torch.inference_mode()
def _collect_model_pre_hmm_streams(
    model: nn.Module,
    val_loader: FixedVOSValidationLoader,
    device: torch.device,
    *,
    collect_meta: bool = False,
    tta_max_batch: int = 8,
    ms640_max_batch: int = 4,
    ms640_weight: float = 0.65,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor] | None]:
    """Run strictly-causal inference ONCE for one model, caching FP16 pre-HMM mask & occ streams on CPU.

    Produces 4 exact pre-HMM streams matching Gen 9B `train_vos.py`:
      - `base`: single-pass 512^2
      - `leg_tta_comp`: Legacy 512^2 `prob_mean` H-Flip TTA (full) -> S2L-v2 -> ROI-Zoom-v2
      - `ev3_tta_comp`: Eval-v3 512^2 `conf_clamped` H-Flip TTA (full) -> S2L-v2 -> ROI-Zoom-v3
      - `ms640_comp`:   0.35*512^2 + 0.65*640^2 `conf_clamped` TTA -> ROI-Zoom-v3 (full TTA)
    """
    amp_ctx_factory = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
    stream_names = ("base", "leg_tta_comp", "ev3_tta_comp", "ms640_comp")
    z_lists: dict[str, list[torch.Tensor]] = {k: [] for k in stream_names}
    o_lists: dict[str, list[torch.Tensor]] = {k: [] for k in stream_names}

    gt_list: list[torch.Tensor] = []
    valid_list: list[torch.Tensor] = []
    ds_id_list: list[torch.Tensor] = []
    cadj_list: list[torch.Tensor] = []

    def _norm_occ(o_t: torch.Tensor | None, bsz: int, tlen: int) -> torch.Tensor:
        if o_t is None:
            return torch.full((bsz, tlen), 10.0, dtype=torch.float32)
        o2 = o_t[:, :, 0] if o_t.ndim == 3 else o_t
        return o2.detach().float().cpu()

    with eval_eager_guard(model):
        for batch in val_loader:
            frames = batch.frames.to(device, non_blocking=True)
            prompt = batch.prompt_mask.to(device, non_blocking=True).contiguous()
            is_pad = batch.is_pad
            if is_pad is not None and bool(is_pad.any().item()):
                keep_idx = (~is_pad).nonzero(as_tuple=False).flatten()
                keep_dev = keep_idx.to(device)
                frames = frames.index_select(0, keep_dev)
                prompt = prompt.index_select(0, keep_dev)
                targets_cpu = batch.target_masks.index_select(0, keep_idx)
                valid_cpu = batch.valid_frame_mask.index_select(0, keep_idx)
                ds_ids_cpu = (
                    batch.dataset_ids.index_select(0, keep_idx)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else torch.tensor([int(batch.dataset_ids[int(i)]) for i in keep_idx.tolist()], dtype=torch.long)
                )
            else:
                targets_cpu = batch.target_masks
                valid_cpu = batch.valid_frame_mask
                ds_ids_cpu = (
                    batch.dataset_ids.cpu()
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else torch.tensor(list(batch.dataset_ids), dtype=torch.long)
                )

            B, T, C, H, W = frames.shape
            if B == 0:
                continue

            c_adj = _compute_causal_adj_frame_corr(frames)
            if collect_meta:
                gt_list.append((targets_cpu[:, 1:, 0] > 0.5).cpu())
                valid_list.append(valid_cpu.bool().cpu())
                ds_id_list.append(ds_ids_cpu.long().cpu())
                cadj_list.append(c_adj.detach().float().cpu())

            # 1. Single 2xB forward producing BOTH orig (base) AND flip (shared across leg_tta & ev3_tta!)
            mb = max(1, int(tta_max_batch))
            z1_l: list[torch.Tensor] = []
            z2_l: list[torch.Tensor] = []
            o1_l: list[torch.Tensor] = []
            o2_l: list[torch.Tensor] = []
            has_o = True
            for i0 in range(0, B, mb):
                i1 = min(B, i0 + mb)
                k = i1 - i0
                fr_s = frames[i0:i1]
                pm_s = prompt[i0:i1]
                fr_c = torch.cat([fr_s, torch.flip(fr_s, dims=(-1,))], dim=0).contiguous()
                pm_c = torch.cat([pm_s, torch.flip(pm_s, dims=(-1,))], dim=0).contiguous()
                with amp_ctx_factory():
                    oc = model(fr_c, pm_c, return_aux=False)
                zc = oc["mask_logits"]
                ot = oc.get("occ_logits")
                z1_l.append(zc[:k])
                z2_l.append(zc[k:])
                if ot is None:
                    has_o = False
                else:
                    o1_l.append(ot[:k])
                    o2_l.append(ot[k:])
                del fr_c, pm_c, oc
            z_base = z1_l[0] if len(z1_l) == 1 else torch.cat(z1_l, dim=0)
            z2_raw = z2_l[0] if len(z2_l) == 1 else torch.cat(z2_l, dim=0)
            if has_o and o1_l:
                o_base = o1_l[0] if len(o1_l) == 1 else torch.cat(o1_l, dim=0)
                o2_raw = o2_l[0] if len(o2_l) == 1 else torch.cat(o2_l, dim=0)
            else:
                o_base, o2_raw = None, None

            z_lists["base"].append(z_base[:, 1:, 0].detach().to(torch.float16).cpu())
            o_lists["base"].append(_norm_occ(o_base, B, T))

            # H-Flip TTA fusions (prob_mean for legacy, conf_clamped for Eval-v3)
            z_tta_leg = _combine_binary_hflip_tta(z_base, z2_raw, spatial_unflip=True, fusion_mode="prob_mean").to(dtype=z_base.dtype)
            o_tta_leg = (
                _combine_binary_hflip_tta(o_base, o2_raw, spatial_unflip=False, fusion_mode="prob_mean").to(dtype=o_base.dtype)
                if (o_base is not None and o2_raw is not None)
                else o_base
            )
            z_tta_v3 = _combine_binary_hflip_tta(
                z_base, z2_raw, spatial_unflip=True, fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0
            ).to(dtype=z_base.dtype)
            o_tta_v3 = (
                _combine_binary_hflip_tta(
                    o_base, o2_raw, spatial_unflip=False, fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0
                ).to(dtype=o_base.dtype)
                if (o_base is not None and o2_raw is not None)
                else o_base
            )

            p0_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
            use_s2l_b = (p0_4d[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= 256.0

            # 2. Legacy TTA Composed (S2L-v2 + ROI-Zoom-v2, tta_hflip=True prob_mean)
            leg_s2l_l, leg_s2l_o = _eval_sam2long_batch(
                model, frames, z_tta_leg, o_tta_leg, amp_ctx_factory,
                return_occ=True, tta_hflip=True, tta_batch_2x=True, tta_max_batch=tta_max_batch,
                tta_fusion="prob_mean",
            )
            leg_base_l = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), leg_s2l_l, z_tta_leg)
            if o_tta_leg is not None and leg_s2l_o is not None:
                leg_base_o = torch.where(use_s2l_b.view(-1, *([1] * (o_tta_leg.ndim - 1))), leg_s2l_o, o_tta_leg)
            else:
                leg_base_o = leg_s2l_o if leg_s2l_o is not None else o_tta_leg
            leg_comp_l, leg_comp_o = _eval_roi_zoom_batch(
                model, frames, prompt, leg_base_l, leg_base_o, amp_ctx_factory,
                mode="causal_chunked", area_thresh=0.005, ultra_area_thresh=0.0020,
                return_occ=True, use_v2_tiers=True, use_v2_chunk2_anchor=True,
                tta_hflip=True, tta_batch_2x=True, tta_max_batch=tta_max_batch,
                tta_fusion="prob_mean",
            )
            eff_leg_o = leg_comp_o if leg_comp_o is not None else leg_base_o
            z_lists["leg_tta_comp"].append(leg_comp_l[:, 1:, 0].detach().to(torch.float16).cpu())
            o_lists["leg_tta_comp"].append(_norm_occ(eff_leg_o, B, T))
            del leg_s2l_l, leg_s2l_o, leg_base_l, leg_base_o, leg_comp_l, leg_comp_o

            # 3. Eval-v3 TTA Composed (S2L-v2 + ROI-Zoom-v3, conf_clamped full TTA)
            v3_s2l_l, v3_s2l_o = _eval_sam2long_batch(
                model, frames, z_tta_v3, o_tta_v3, amp_ctx_factory,
                return_occ=True, tta_hflip=True, tta_batch_2x=True, tta_max_batch=tta_max_batch,
                tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
            )
            v3_base_l = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), v3_s2l_l, z_tta_v3)
            if o_tta_v3 is not None and v3_s2l_o is not None:
                v3_base_o = torch.where(use_s2l_b.view(-1, *([1] * (o_tta_v3.ndim - 1))), v3_s2l_o, o_tta_v3)
            else:
                v3_base_o = v3_s2l_o if v3_s2l_o is not None else o_tta_v3
            v3_comp_l, v3_comp_o = _eval_roi_zoom_v3_batch(
                model, frames, prompt, v3_base_l, v3_base_o, amp_ctx_factory,
                c_adj=c_adj, tta_hflip=True, tta_batch_2x=True, tta_max_batch=tta_max_batch,
                tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
                guard4_iou_thresh=0.20, return_occ=True,
            )
            eff_v3_o = v3_comp_o if v3_comp_o is not None else v3_base_o
            z_lists["ev3_tta_comp"].append(v3_comp_l[:, 1:, 0].detach().to(torch.float16).cpu())
            o_lists["ev3_tta_comp"].append(_norm_occ(eff_v3_o, B, T))
            del v3_s2l_l, v3_s2l_o, v3_base_l, v3_base_o, v3_comp_l, v3_comp_o

            # 4. Multi-Scale 640^2 Composed (0.35*512^2 + 0.65*640^2 conf_clamped TTA -> ROI-Zoom-v3)
            ms_hw = 640
            fr_640 = F.interpolate(
                frames.reshape(B * T, C, H, W).float(), size=(ms_hw, ms_hw), mode="bilinear", align_corners=False
            ).to(dtype=frames.dtype).reshape(B, T, C, ms_hw, ms_hw)
            pm_640 = (F.interpolate(p0_4d.float(), size=(ms_hw, ms_hw), mode="nearest") > 0.5).to(dtype=prompt.dtype)
            z_640, o_640, _, _ = _eval_model_forward_tta(
                model, fr_640, pm_640, amp_ctx_factory,
                tta_hflip=True, batch_2x=True, max_batch=ms640_max_batch,
                fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0,
            )
            del fr_640, pm_640
            z_640_dn = F.interpolate(
                z_640.reshape(B * T, 1, ms_hw, ms_hw).float(), size=(H, W), mode="bilinear", align_corners=False
            ).reshape(B, T, 1, H, W)
            w_ms = float(ms640_weight)
            z_ms = ((1.0 - w_ms) * z_tta_v3.float() + w_ms * z_640_dn).to(dtype=z_base.dtype)
            o_ms = (
                ((1.0 - w_ms) * o_tta_v3.float() + w_ms * o_640.float()).to(dtype=o_tta_v3.dtype)
                if (o_tta_v3 is not None and o_640 is not None)
                else o_tta_v3
            )
            ms_c_l, ms_c_o = _eval_roi_zoom_v3_batch(
                model, frames, prompt, z_ms, o_ms, amp_ctx_factory,
                c_adj=c_adj, tta_hflip=True, tta_batch_2x=True, tta_max_batch=tta_max_batch,
                tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
                guard4_iou_thresh=0.20, return_occ=True,
            )
            eff_ms_o = ms_c_o if ms_c_o is not None else o_ms
            z_lists["ms640_comp"].append(ms_c_l[:, 1:, 0].detach().to(torch.float16).cpu())
            o_lists["ms640_comp"].append(_norm_occ(eff_ms_o, B, T))
            del z_640, o_640, z_640_dn, z_ms, o_ms, ms_c_l, ms_c_o

    streams = {
        k: {"z": torch.cat(z_lists[k], dim=0), "o": torch.cat(o_lists[k], dim=0)}
        for k in stream_names
    }
    meta = (
        {
            "gt": torch.cat(gt_list, dim=0),
            "valid": torch.cat(valid_list, dim=0),
            "ds_ids": torch.cat(ds_id_list, dim=0),
            "c_adj": torch.cat(cadj_list, dim=0),
        }
        if collect_meta
        else None
    )
    return streams, meta


@torch.inference_mode()
def _score_fused_candidates_on_gpu(
    model_streams: dict[str, dict[str, dict[str, torch.Tensor]]],
    meta: dict[str, torch.Tensor],
    dataset_names: list[str],
    stream_name: str,
    candidates: list[dict[str, Any]],
    device: torch.device,
    *,
    is_custom: bool = False,
    chunk_size: int = 16,
    v2_gammas: Sequence[float] = (0.25, 0.35, 0.50),
    std_gammas: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
) -> dict[str, dict[str, Any]]:
    """Score ALL solo + ensemble candidates on a given stream in ONE packed GPU pass per chunk!"""
    N = int(meta["gt"].shape[0])
    H, W = int(meta["gt"].shape[-2]), int(meta["gt"].shape[-1])
    T_eval = int(meta["gt"].shape[1])

    # Build accumulators for every (cand_name, gate_key)
    accs: dict[str, dict[str, VOSMetricAccumulator]] = {}
    for c in candidates:
        cn = str(c["name"])
        accs[cn] = {"raw": VOSMetricAccumulator(dataset_names, threshold=0.5)}
        for g in v2_gammas:
            accs[cn][f"hmm_v2_g{g:g}"] = VOSMetricAccumulator(dataset_names, threshold=0.5)
        for g in std_gammas:
            accs[cn][f"std_hmm_g{g:g}"] = VOSMetricAccumulator(dataset_names, threshold=0.5)

    bound_th = 0.008
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        B = i1 - i0
        gt_b = meta["gt"][i0:i1].to(device, non_blocking=True)
        valid_b = meta["valid"][i0:i1].to(device, non_blocking=True)
        ds_ids_b = meta["ds_ids"][i0:i1].to(device, non_blocking=True)
        c_adj_b = meta["c_adj"][i0:i1].to(device, non_blocking=True)
        gt_cache = build_gt_boundary_cache(gt_b, bound_th=bound_th)

        # Load per-model chunks once to GPU
        z_gpu: dict[str, torch.Tensor] = {}
        o_gpu: dict[str, torch.Tensor] = {}
        for m_name, m_st in model_streams.items():
            z_gpu[m_name] = m_st[stream_name]["z"][i0:i1].to(device, non_blocking=True)
            o_gpu[m_name] = m_st[stream_name]["o"][i0:i1].to(device, non_blocking=True)

        # Use first candidate's raw prediction as reference anchor for packed delta-skip conv2d
        ref_pred: torch.Tensor | None = None
        j_ref: torch.Tensor | None = None
        f_ref: torch.Tensor | None = None
        gt_any_ref: torch.Tensor | None = None

        packed_accs: list[VOSMetricAccumulator] = []
        packed_preds: list[torch.Tensor] = []
        packed_occ_vis: list[torch.Tensor] = []

        for c in candidates:
            cn = str(c["name"])
            m_names: list[str] = list(c["models"])
            weights: list[float] = list(c["weights"])
            fusion: str = str(c["fusion"])

            if len(m_names) == 1:
                z_ens = z_gpu[m_names[0]].float()
                o_ens = o_gpu[m_names[0]].float()
            else:
                z_ens = _fuse_multi_model_logits(
                    [z_gpu[m] for m in m_names], weights, mode=fusion, clamp_val=5.0, conf_beta=2.0
                )
                o_ens = _fuse_multi_model_logits(
                    [o_gpu[m] for m in m_names], weights, mode=fusion, clamp_val=5.0, conf_beta=2.0
                )

            occ_vis = o_ens[:, 1:] > 0.0
            pb_raw = z_ens > 0.0

            if ref_pred is None:
                ref_pred = pb_raw
                j_ref, f_ref, _, gt_any_ref = compute_vos_frame_jf_torch(
                    ref_pred, gt_b, bound_th=bound_th, gt_cache=gt_cache
                )
                accs[cn]["raw"].update_batch_from_jf(
                    j_ref, f_ref, gt_any_ref, occ_vis, ds_ids_b, valid_frame_mask=valid_b
                )
            else:
                packed_accs.append(accs[cn]["raw"])
                packed_preds.append(pb_raw)
                packed_occ_vis.append(occ_vis)

            # Build 5D dummy-t0 view `(B, T, 1, H, W)` for exact reuse of `_apply_hmm_bayes_v2_gate` & `_apply_hmm_bayesian_from_p_hmm`
            z_5d = torch.empty((B, T_eval + 1, 1, H, W), device=device, dtype=torch.float32)
            z_5d[:, 0] = 0.0
            z_5d[:, 1:, 0] = z_ens

            # Post-fusion HMM-Bayes-v2 (forward-only adaptive!)
            p_hmm_v2 = _hmm_filter_occ_adaptive(o_ens, c_adj_b, pin_t0_visible=True)
            for g in v2_gammas:
                pb_v2 = _apply_hmm_bayes_v2_gate(z_5d, p_hmm_v2, c_adj_b, gamma=g, threshold=0.5)[:, 1:, 0]
                packed_accs.append(accs[cn][f"hmm_v2_g{g:g}"])
                packed_preds.append(pb_v2)
                packed_occ_vis.append(occ_vis)

            # Post-fusion Std-HMM (asymmetric knee-protected!)
            p_hmm_std = _vos_metrics.hmm_smooth_occ_posterior(
                o_ens, stay_prob=0.80, stay_vis=0.85, stay_abs=0.72, from_logits=True, pin_t0_visible=True
            )
            for g in std_gammas:
                ev_s, fl_s = _apply_hmm_bayesian_from_p_hmm(z_5d, p_hmm_std, g, threshold=0.5, tau_vis=0.70)
                pb_s = ev_s[:, 1:, 0] if ev_s.dtype == torch.bool else ((ev_s[:, 1:, 0] > 0.0) if fl_s else (ev_s[:, 1:, 0] > 0.5))
                packed_accs.append(accs[cn][f"std_hmm_g{g:g}"])
                packed_preds.append(pb_s)
                packed_occ_vis.append(occ_vis)

            # Flush packed sweeps in sub-batches of 48 to keep peak GPU VRAM tiny (<6 GB)
            if len(packed_preds) >= 48:
                assert ref_pred is not None and j_ref is not None and f_ref is not None and gt_any_ref is not None
                j_l, f_l, _ = compute_vos_frame_jf_packed_sweeps(ref_pred, packed_preds, gt_cache, j_ref, f_ref)
                for ak, jk, fk, ovk in zip(packed_accs, j_l, f_l, packed_occ_vis):
                    ak.update_batch_from_jf(jk, fk, gt_any_ref, ovk, ds_ids_b, valid_frame_mask=valid_b)
                packed_accs.clear()
                packed_preds.clear()
                packed_occ_vis.clear()

        if packed_preds:
            assert ref_pred is not None and j_ref is not None and f_ref is not None and gt_any_ref is not None
            j_l, f_l, _ = compute_vos_frame_jf_packed_sweeps(ref_pred, packed_preds, gt_cache, j_ref, f_ref)
            for ak, jk, fk, ovk in zip(packed_accs, j_l, f_l, packed_occ_vis):
                ak.update_batch_from_jf(jk, fk, gt_any_ref, ovk, ds_ids_b, valid_frame_mask=valid_b)

    results: dict[str, dict[str, Any]] = {}
    for c in candidates:
        cn = str(c["name"])
        raw_m = _compact_metrics(accs[cn]["raw"].summarize(), is_custom=is_custom)
        v2_map = {f"{g:g}": _compact_metrics(accs[cn][f"hmm_v2_g{g:g}"].summarize(), is_custom=is_custom) for g in v2_gammas}
        std_map = {f"{g:g}": _compact_metrics(accs[cn][f"std_hmm_g{g:g}"].summarize(), is_custom=is_custom) for g in std_gammas}
        best_v2_g = max(v2_map, key=lambda k: v2_map[k]["J_and_F"])
        best_std_g = max(std_map, key=lambda k: std_map[k]["J_and_F"])
        all_opts = [
            ("raw", None, raw_m),
            ("hmm_v2", float(best_v2_g), v2_map[best_v2_g]),
            ("std_hmm", float(best_std_g), std_map[best_std_g]),
        ]
        best_gate, best_g, best_m = max(all_opts, key=lambda x: x[2]["J_and_F"])
        results[cn] = {
            "models": c["models"],
            "weights": c["weights"],
            "fusion": c["fusion"],
            "raw": raw_m,
            "hmm_v2_best_gamma": float(best_v2_g),
            "hmm_v2_best": v2_map[best_v2_g],
            "hmm_v2_by_gamma": {k: v["J_and_F"] for k, v in v2_map.items()},
            "std_hmm_best_gamma": float(best_std_g),
            "std_hmm_best": std_map[best_std_g],
            "std_hmm_by_gamma": {k: v["J_and_F"] for k, v in std_map.items()},
            "best_gate": best_gate,
            "best_gamma": best_g,
            "best": best_m,
        }
    return results


def _build_stage_b_candidates(active_models: list[str]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    # Solo controls
    for m in active_models:
        cands.append({"name": f"solo_{m}", "models": [m], "weights": [1.0], "fusion": "solo"})

    # 2-way g9b_3 + g9b_7 across pi_7 in {0.40, 0.50, 0.60} x {conf_clamped, prob_mean}
    if "g9b_3" in active_models and "g9b_7" in active_models:
        for pi7 in (0.40, 0.50, 0.60):
            pi3 = round(1.0 - pi7, 4)
            for fus in ("conf_clamped", "prob_mean"):
                cands.append({
                    "name": f"ens2_3v7_pi{int(round(pi7 * 100))}_{fus}",
                    "models": ["g9b_3", "g9b_7"],
                    "weights": [pi3, pi7],
                    "fusion": fus,
                })

    # 3-way g9b_3 + g9b_7 + g9b_1 across (0.40, 0.40, 0.20) & equal x {conf_clamped, prob_mean}
    if all(m in active_models for m in ("g9b_3", "g9b_7", "g9b_1")):
        for tag, ws in (("40_40_20", [0.40, 0.40, 0.20]), ("eq3", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])):
            for fus in ("conf_clamped", "prob_mean"):
                cands.append({
                    "name": f"ens3_371_{tag}_{fus}",
                    "models": ["g9b_3", "g9b_7", "g9b_1"],
                    "weights": ws,
                    "fusion": fus,
                })
    return cands


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-Gen-9B Stage-A Weight Soup & Stage-B Logit Ensemble Eval")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--stage-a-threshold-pp", type=float, default=0.05)
    parser.add_argument("--skip-custom", action="store_true", default=False)
    args = parser.parse_args()

    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    t_start = time.perf_counter()

    # Verify checkpoints exist
    for name, path in DEFAULT_CHECKPOINTS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")

    # Load frozen Primary Val manifest with strict SHA-256 verification
    pri_ds = VOSMemmapDataset(PRIMARY_VAL_MANIFEST, verify_sha256=True)
    pri_loader = FixedVOSValidationLoader(
        pri_ds, args.val_batch_size, rank=0, world_size=1, device=device, dtype=torch.bfloat16, cache_shard=True
    )
    print(
        f"[init] Primary Val: {len(pri_ds)} clips, sha256={pri_ds.manifest_sha256[:16]}..., "
        f"datasets={pri_ds.dataset_names}",
        flush=True,
    )

    # =========================================================================
    # STAGE A: Intra-Run Co-Basin FP64 Interpolation W(alpha) = alpha*ema + (1-alpha)*raw
    # =========================================================================
    stage_a_results: dict[str, Any] = {}
    selected_alpha: dict[str, float] = {}
    alphas = (1.00, 0.85, 0.70, 0.50)
    min_gain = float(args.stage_a_threshold_pp) / 100.0

    print("\n================ STAGE A: Intra-Run Co-Basin FP64 Weight Soup ================", flush=True)
    for m_name in ("g9b_3", "g9b_7", "g9b_1"):
        t_m0 = time.perf_counter()
        model, ckpt = _build_model_from_ckpt(DEFAULT_CHECKPOINTS[m_name], device)
        ema_sd = ckpt["ema_state_dict"]
        raw_sd = ckpt["model_state_dict"]
        by_alpha: dict[str, Any] = {}
        for a in alphas:
            sd_a = _make_interpolated_state_dict(ema_sd, raw_sd, a)
            _load_sd_into_model(model, sd_a)
            res_a = _eval_stage_a_single_alpha(model, pri_loader, list(pri_ds.dataset_names), device)
            by_alpha[f"{a:.2f}"] = res_a
            print(
                f"  [Stage A] {m_name} alpha={a:.2f}: "
                f"Base={res_a['base']['J_and_F']*100:.2f}% "
                f"(D={res_a['base'].get('DAVIS17',0)*100:.2f} S={res_a['base'].get('SA-V',0)*100:.2f} "
                f"L={res_a['base'].get('LVOS_v2',0)*100:.2f} reapp={res_a['base'].get('reapp_J',0)*100:.2f}) | "
                f"StdHMM={res_a['std_hmm_best']['J_and_F']*100:.2f}% (g={res_a['std_hmm_best_gamma']:g}) | "
                f"HMMv2={res_a['hmm_v2_best']['J_and_F']*100:.2f}% (g={res_a['hmm_v2_best_gamma']:g})",
                flush=True,
            )

        ema_base = float(by_alpha["1.00"]["base"]["J_and_F"])
        best_a_key = max(by_alpha, key=lambda k: float(by_alpha[k]["base"]["J_and_F"]))
        best_base = float(by_alpha[best_a_key]["base"]["J_and_F"])
        delta_base = best_base - ema_base
        chosen_a = float(best_a_key) if (delta_base >= min_gain) else 1.00
        selected_alpha[m_name] = chosen_a
        stage_a_results[m_name] = {
            "preset": str(ckpt["model_preset"]),
            "step": int(ckpt.get("step", 0)),
            "best_ema_decay": ckpt.get("best_ema_decay"),
            "by_alpha": by_alpha,
            "best_base_alpha": float(best_a_key),
            "delta_base_vs_ema_pp": round(delta_base * 100.0, 4),
            "selected_alpha_for_stage_b": chosen_a,
            "wall_s": round(time.perf_counter() - t_m0, 2),
        }
        print(
            f"  -> {m_name} Stage-A decision: best_alpha={best_a_key} (delta={delta_base*100:+.2f} pp) "
            f"=> selected alpha={chosen_a:.2f} for Stage B",
            flush=True,
        )
        del model, ckpt, ema_sd, raw_sd
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE B: Diverse Multi-Model Logit Ensemble (Primary + Custom Val)
    # =========================================================================
    active_models = ["g9b_3", "g9b_7", "g9b_1"]
    candidates = _build_stage_b_candidates(active_models)
    stream_names = ("base", "leg_tta_comp", "ev3_tta_comp", "ms640_comp")

    def _run_stage_b_split(
        split_name: str,
        ds: VOSMemmapDataset,
        loader: FixedVOSValidationLoader,
        *,
        is_custom: bool,
    ) -> dict[str, Any]:
        print(f"\n================ STAGE B ({split_name.upper()} — {len(ds)} clips) ================", flush=True)
        t_sp0 = time.perf_counter()
        model_streams: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
        meta: dict[str, torch.Tensor] | None = None

        for idx_m, m_name in enumerate(active_models):
            t_inf0 = time.perf_counter()
            model, ckpt = _build_model_from_ckpt(DEFAULT_CHECKPOINTS[m_name], device)
            sd_use = _make_interpolated_state_dict(
                ckpt["ema_state_dict"], ckpt["model_state_dict"], selected_alpha[m_name]
            )
            _load_sd_into_model(model, sd_use)
            st_m, meta_m = _collect_model_pre_hmm_streams(
                model, loader, device, collect_meta=(idx_m == 0)
            )
            model_streams[m_name] = st_m
            if meta_m is not None:
                meta = meta_m
            print(
                f"  [infer] {split_name} {m_name} (alpha={selected_alpha[m_name]:.2f}): "
                f"4 pre-HMM streams cached in {time.perf_counter() - t_inf0:.1f}s",
                flush=True,
            )
            del model, ckpt, sd_use
            gc.collect()
            torch.cuda.empty_cache()

        assert meta is not None
        by_stream: dict[str, Any] = {}
        overall_best_jf = -1.0
        overall_best_info: dict[str, Any] = {}

        for st_name in stream_names:
            t_sc0 = time.perf_counter()
            res_st = _score_fused_candidates_on_gpu(
                model_streams,
                meta,
                list(ds.dataset_names),
                st_name,
                candidates,
                device,
                is_custom=is_custom,
            )
            by_stream[st_name] = res_st
            print(f"\n  --- {split_name.upper()} Stream `{st_name}` ({time.perf_counter() - t_sc0:.1f}s) ---", flush=True)
            for cn, info in res_st.items():
                bm = info["best"]
                extra_str = ""
                if not is_custom:
                    extra_str = (
                        f" D={bm.get('DAVIS17',0)*100:.2f} S={bm.get('SA-V',0)*100:.2f} "
                        f"L={bm.get('LVOS_v2',0)*100:.2f} reapp={bm.get('reapp_J',0)*100:.2f}"
                    )
                else:
                    extra_str = f" M{bm.get('M_multi_clip_n_domains',23)}={bm.get('M_multi_clip_macro',0)*100:.2f} micro={bm.get('micro_JF',0)*100:.2f}"
                print(
                    f"    {cn:34s}: raw={info['raw']['J_and_F']*100:.2f}% | "
                    f"HMMv2={info['hmm_v2_best']['J_and_F']*100:.2f}%(g={info['hmm_v2_best_gamma']:g}) | "
                    f"StdHMM={info['std_hmm_best']['J_and_F']*100:.2f}%(g={info['std_hmm_best_gamma']:g}) | "
                    f"BEST={bm['J_and_F']*100:.2f}% [{info['best_gate']}]{extra_str}",
                    flush=True,
                )
                if (not cn.startswith("solo_")) and bm["J_and_F"] > overall_best_jf:
                    overall_best_jf = float(bm["J_and_F"])
                    overall_best_info = {
                        "stream": st_name,
                        "candidate": cn,
                        "models": info["models"],
                        "weights": info["weights"],
                        "fusion": info["fusion"],
                        "best_gate": info["best_gate"],
                        "best_gamma": info["best_gamma"],
                        "metrics": bm,
                    }

        # Free CPU stream caches immediately before next split
        del model_streams, meta
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "manifest": str(ds.manifest_path),
            "manifest_sha256": ds.manifest_sha256,
            "num_clips": len(ds),
            "by_stream": by_stream,
            "overall_best_ensemble": overall_best_info,
            "wall_s": round(time.perf_counter() - t_sp0, 2),
        }

    stage_b_primary = _run_stage_b_split("primary", pri_ds, pri_loader, is_custom=False)
    pri_loader.clear_cache()

    stage_b_custom: dict[str, Any] | None = None
    if not args.skip_custom:
        cust_ds = VOSMemmapDataset(CUSTOM_VAL_MANIFEST, verify_sha256=True)
        cust_loader = FixedVOSValidationLoader(
            cust_ds, args.val_batch_size, rank=0, world_size=1, device=device, dtype=torch.bfloat16, cache_shard=True
        )
        print(
            f"\n[init] Custom Val: {len(cust_ds)} clips, sha256={cust_ds.manifest_sha256[:16]}..., "
            f"n_domains={len(cust_ds.dataset_names)}",
            flush=True,
        )
        stage_b_custom = _run_stage_b_split("custom", cust_ds, cust_loader, is_custom=True)
        cust_loader.clear_cache()

    total_wall_s = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "checkpoints": {k: str(v) for k, v in DEFAULT_CHECKPOINTS.items()},
        "stage_a_threshold_pp": float(args.stage_a_threshold_pp),
        "stage_a_weight_soup": stage_a_results,
        "selected_alpha_for_stage_b": selected_alpha,
        "stage_b_primary": stage_b_primary,
        "stage_b_custom": stage_b_custom,
        "total_wall_s": total_wall_s,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved {args.output_json} in {total_wall_s:.1f}s!", flush=True)
    bp = stage_b_primary["overall_best_ensemble"]
    print(
        f"  PRIMARY BEST ENSEMBLE: {bp['metrics']['J_and_F']*100:.2f}% "
        f"({bp['stream']} | {bp['candidate']} | {bp['best_gate']} g={bp['best_gamma']})",
        flush=True,
    )
    if stage_b_custom is not None:
        bc = stage_b_custom["overall_best_ensemble"]
        print(
            f"  CUSTOM  BEST ENSEMBLE: {bc['metrics']['J_and_F']*100:.2f}% "
            f"({bc['stream']} | {bc['candidate']} | {bc['best_gate']} g={bc['best_gamma']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
