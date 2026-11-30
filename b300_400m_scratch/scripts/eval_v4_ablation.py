#!/usr/bin/env python3
"""Eval-v4.1 certification harness (board #957 item 3, rules from #959).

Pass/fail uses FIXED gamma = 0.35 for every HMM gate. Best-of gamma over {0.25, 0.35, 0.50} (the same
3 options for every gate) is reported as supporting evidence only. For each subject in
{g9b_3, g9b_7, ens2 = 50/50 conf_clamped(g9b_3, g9b_7)} and the held-out g9b_1:

  pri512 : Eval-v4.1 512^2  Primary J&F  >   Eval-v3 512^2  Primary J&F
  pri640 : Eval-v4.1 MS-640 Primary J&F  >   Eval-v3 MS-640 Primary J&F
  cust512: Eval-v4.1 512^2  Custom  J&F  >=  Legacy         Custom  J&F
  cust640: Eval-v4.1 MS-640 Custom  J&F  >=  Legacy         Custom  J&F

Eval-v4.1 passes only if all four hold on all four subjects. Weights are EMA (``ema_state_dict``),
loaded strictly; any missing/unexpected key aborts.

Pre-HMM streams (all with H-Flip TTA except ``base``):
  base     : single pass 512^2
  L0_leg   : prob_mean TTA    -> SAM2Long-v2 -> ROI-Zoom-v2          Legacy           (gate: Std-HMM)
  E0_ev3   : conf_clamped TTA -> SAM2Long-v2 -> ROI-Zoom-v3          Eval-v3 512^2    (gate: HMM-v2)
  RZ2c     : conf_clamped TTA -> SAM2Long-v2 -> ROI-Zoom-v4.1 Path 1 (= ROI-Zoom-v2 on the conf TTA stream)
  E41      : conf_clamped TTA -> SAM2Long-v2 -> ROI-Zoom-v4.1        Eval-v4.1 512^2  (gate: HMM-v3b)
  E0_ms640 : 0.35*512^2 + 0.65*640^2 TTA -> ROI-Zoom-v3              Eval-v3 MS-640   (gate: HMM-v2)
  E51_p1   : MS-640 -> SAM2Long-v2 -> ROI-Zoom-v4.1 Path 1
  E51      : MS-640 -> SAM2Long-v2 -> ROI-Zoom-v4.1                  Eval-v4.1 MS-640 (gate: HMM-v3b)

Usage:
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_v4_ablation.py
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
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import second_opt.vos.metrics as _vos_metrics
from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset
from second_opt.vos.eval_v4 import apply_hmm_bayes_v3b_gate, composed_eval_v41, hmm_filter_occ_v3b, roi_zoom_v41
from second_opt.vos.hyena_nd import invalidate_eval_filter_cache
from second_opt.vos.metrics import (
    VOSMetricAccumulator,
    build_gt_boundary_cache,
    compute_vos_frame_jf_packed_sweeps,
    compute_vos_frame_jf_torch,
)
from second_opt.vos.model_soup import load_checkpoint_state_dict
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

CHECKPOINTS: dict[str, Path] = {
    "g9b_3": REPO_ROOT / "results_vos/gen9b_full/g9b_3_fast2tap_ic2_flagship/checkpoint.pt",
    "g9b_7": REPO_ROOT / "results_vos/gen9b_full/g9b_7_ic2_s8win2_v9_chimera/checkpoint.pt",
    "g9b_1": REPO_ROOT / "results_vos/gen9b_full/g9b_1_fast2tap_v2_flagship/checkpoint.pt",
}
PRIMARY_VAL_MANIFEST = REPO_ROOT / "data/manifests/val_videos.json"
CUSTOM_VAL_MANIFEST = REPO_ROOT / "data/manifests/custom_val_videos.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "results_vos/eval_v4_ablation/summary_v41.json"

GAMMAS = (0.25, 0.35, 0.50)
FIXED_GAMMA_KEY = "0.35"
STREAMS: list[tuple[str, tuple[str, ...]]] = [
    ("base", ("std", "v2", "v3b")),
    ("L0_leg", ("std", "v2", "v3b")),
    ("E0_ev3", ("v2", "v3b")),
    ("RZ2c", ("v2", "v3b")),
    ("E41", ("v2", "v3b")),
    ("E0_ms640", ("v2", "v3b")),
    ("E51_p1", ("v3b",)),
    ("E51", ("v2", "v3b")),
]
CACHE_STREAMS = ("L0_leg", "E0_ev3", "E41", "E0_ms640", "E51")
DOMAIN_STREAMS = {"L0_leg", "E0_ev3", "E41", "E0_ms640", "E51"}
GATE_PREFIX = {"std": "std_g", "v2": "hmmv2_g", "v3b": "hmmv3b_g"}
GATE_NAME = {"std": "std_hmm", "v2": "hmm_v2", "v3b": "hmm_v3b"}


# ----------------------------------------------------------------------------- model / metrics helpers


def _build_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    mcfg = dict(ckpt.get("model_config") or {})
    valid_fields = set(getattr(VOSModelConfig, "__dataclass_fields__", {}).keys())
    build_kw = {k: v for k, v in mcfg.items() if k in valid_fields and k not in ("family", "preset_name")}
    build_kw.update(hyena_backend="triton", grad_checkpoint=False, use_fp8_sdpa=False)
    model = build_vos_model(str(ckpt["model_preset"]), **build_kw).to(device)
    try:
        from second_opt.vos import fused_gn_gelu as _fgn

        if hasattr(_fgn, "set_fused_gn_gelu_enabled"):
            _fgn.set_fused_gn_gelu_enabled(model, True)
    except Exception:
        pass
    sd = load_checkpoint_state_dict(ckpt, which="ema")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{ckpt_path}: missing={missing[:5]} unexpected={unexpected[:5]}")
    invalidate_eval_filter_cache(model)
    model.eval()
    meta = {
        "path": str(ckpt_path),
        "state_dict_key": "ema_state_dict",
        "step": ckpt.get("step"),
        "best_ema_decay": ckpt.get("best_ema_decay"),
        "preset": ckpt.get("model_preset"),
    }
    del ckpt, sd
    return model, meta


def _reapp_j(summary: dict[str, Any]) -> float | None:
    pd = summary.get("per_dataset")
    if not isinstance(pd, dict):
        return None
    num = den = 0.0
    vals: list[float] = []
    for info in pd.values():
        if not isinstance(info, dict):
            continue
        rj = info.get("reappear_J")
        rc = info.get("reappear_frames", info.get("reappear_count", 0))
        if rj is not None and math.isfinite(float(rj)):
            vals.append(float(rj))
            if rc and int(rc) > 0:
                num += float(rj) * float(rc)
                den += float(rc)
    if den > 0.0:
        return round(num / den, 6)
    return round(sum(vals) / len(vals), 6) if vals else None


def _compact(summary: dict[str, Any], *, is_custom: bool, include_domains: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "J_and_F": round(float(summary["J_and_F"]), 6),
        "J": round(float(summary["J"]), 6),
        "F": round(float(summary["F"]), 6),
        "occ_acc": round(float(summary.get("occ_acc", 0.0)), 6),
    }
    rj = _reapp_j(summary)
    if rj is not None:
        out["reapp_J"] = rj
    pd = summary.get("per_dataset", {})
    for ds in ("DAVIS17", "SA-V", "LVOS_v2"):
        if ds in summary:
            out[ds] = round(float(summary[ds]), 6)
    if is_custom:
        m_macro, m_ndoms, micro = _compute_extra_val_summary_stats(summary)
        if m_macro is not None:
            out["M_multi_clip_macro"] = round(float(m_macro), 6)
        if micro is not None:
            out["micro_JF"] = round(float(micro), 6)
        if include_domains and isinstance(pd, dict):
            out["per_domain_JF"] = {
                k: round(float(v.get("JF", v.get("J_and_F", 0.0))), 6) for k, v in sorted(pd.items()) if isinstance(v, dict)
            }
    return out


def _new_accs(dataset_names: list[str], streams: list[tuple[str, tuple[str, ...]]]) -> dict[str, VOSMetricAccumulator]:
    accs: dict[str, VOSMetricAccumulator] = {}
    for stag, gates in streams:
        accs[f"{stag}__raw"] = VOSMetricAccumulator(dataset_names, threshold=0.5)
        for gate in gates:
            for g in GAMMAS:
                accs[f"{stag}__{GATE_PREFIX[gate]}{g:g}"] = VOSMetricAccumulator(dataset_names, threshold=0.5)
    return accs


def _summarize(
    stag: str, gates: tuple[str, ...], accs: dict[str, VOSMetricAccumulator], *, is_custom: bool, include_domains: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": _compact(accs[f"{stag}__raw"].summarize(), is_custom=is_custom, include_domains=False)}
    for gate in gates:
        by_g = {
            f"{g:g}": _compact(
                accs[f"{stag}__{GATE_PREFIX[gate]}{g:g}"].summarize(), is_custom=is_custom, include_domains=include_domains
            )
            for g in GAMMAS
        }
        best = max(by_g, key=lambda k: by_g[k]["J_and_F"])
        name = GATE_NAME[gate]
        out[f"{name}_g035"] = by_g[FIXED_GAMMA_KEY]
        out[f"{name}_best"] = by_g[best]
        out[f"{name}_best_gamma"] = float(best)
        out[f"{name}_by_gamma"] = {k: v["J_and_F"] for k, v in by_g.items()}
    return out


def _occ_vis(o: torch.Tensor | None) -> torch.Tensor | None:
    if o is None:
        return None
    return (o[:, :, 0] if o.ndim == 3 else o)[:, 1:] > 0.0


def _gate_preds(z5: torch.Tensor, o: torch.Tensor | None, c_adj: torch.Tensor, gates: tuple[str, ...]) -> list[tuple[str, torch.Tensor]]:
    """Boolean ``(B, T-1, H, W)`` predictions for every requested gate and gamma."""
    out: list[tuple[str, torch.Tensor]] = []
    if o is None:
        return out
    if "std" in gates:
        p_std = _vos_metrics.hmm_smooth_occ_posterior(
            o, stay_prob=0.80, stay_vis=0.85, stay_abs=0.72, from_logits=True, pin_t0_visible=True
        )
        for g in GAMMAS:
            ev, fl = _apply_hmm_bayesian_from_p_hmm(z5, p_std, g, threshold=0.5, tau_vis=0.70)
            pb = ev[:, 1:, 0] if ev.dtype == torch.bool else ((ev[:, 1:, 0] > 0.0) if fl else (ev[:, 1:, 0] > 0.5))
            out.append((f"{GATE_PREFIX['std']}{g:g}", pb))
    if "v2" in gates:
        p_v2 = _hmm_filter_occ_adaptive(o, c_adj, pin_t0_visible=True)
        for g in GAMMAS:
            out.append((f"{GATE_PREFIX['v2']}{g:g}", _apply_hmm_bayes_v2_gate(z5, p_v2, c_adj, gamma=g, threshold=0.5)[:, 1:, 0]))
    if "v3b" in gates:
        p3, pk3, ra3 = hmm_filter_occ_v3b(o, z5, c_adj, pin_t0_visible=True)
        for g in GAMMAS:
            out.append(
                (f"{GATE_PREFIX['v3b']}{g:g}", apply_hmm_bayes_v3b_gate(z5, p3, pk3, ra3, c_adj, gamma=g, threshold=0.5)[:, 1:, 0])
            )
    return out


def _score_batch(
    stream_map: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    streams: list[tuple[str, tuple[str, ...]]],
    ref_tag: str,
    accs: dict[str, VOSMetricAccumulator],
    gt_eval: torch.Tensor,
    valid: torch.Tensor,
    ds_ids: torch.Tensor,
    c_adj: torch.Tensor,
) -> None:
    bound_th = accs[f"{ref_tag}__raw"].bound_th
    gt_cache = build_gt_boundary_cache(gt_eval, bound_th=bound_th)
    z_ref, o_ref = stream_map[ref_tag]
    pred_ref = z_ref[:, 1:, 0] > 0.0
    j_ref, f_ref, pany_ref, gt_any = compute_vos_frame_jf_torch(pred_ref, gt_eval, bound_th=bound_th, gt_cache=gt_cache)
    ov_ref = _occ_vis(o_ref)
    accs[f"{ref_tag}__raw"].update_batch_from_jf(
        j_ref, f_ref, gt_any, ov_ref if ov_ref is not None else pany_ref, ds_ids, valid_frame_mask=valid
    )
    pending: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []

    def _flush() -> None:
        if not pending:
            return
        j_l, f_l, pa_l = compute_vos_frame_jf_packed_sweeps(pred_ref, [p for _, p, _ in pending], gt_cache, j_ref, f_ref)
        for (acc, _, ov), jk, fk, pak in zip(pending, j_l, f_l, pa_l):
            acc.update_batch_from_jf(jk, fk, gt_any, ov if ov is not None else pak, ds_ids, valid_frame_mask=valid)
        pending.clear()

    for stag, gates in streams:
        zs, os_ = stream_map[stag]
        ov = _occ_vis(os_)
        if stag != ref_tag:
            pending.append((accs[f"{stag}__raw"], zs[:, 1:, 0] > 0.0, ov))
        for key, pb in _gate_preds(zs, os_, c_adj, gates):
            pending.append((accs[f"{stag}__{key}"], pb, ov))
            if len(pending) >= 36:
                _flush()
    _flush()


# ----------------------------------------------------------------------------- single-model pass


@torch.inference_mode()
def evaluate_model(
    name: str,
    model: nn.Module,
    loader: FixedVOSValidationLoader,
    dataset_names: list[str],
    device: torch.device,
    *,
    is_custom: bool,
    cache: bool,
    collect_meta: bool,
    tta_max_batch: int = 8,
    ms640_max_batch: int = 4,
    ms640_weight: float = 0.65,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor] | None]:
    amp = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
    accs = _new_accs(dataset_names, STREAMS)
    cz: dict[str, list[torch.Tensor]] = {k: [] for k in CACHE_STREAMS} if cache else {}
    co: dict[str, list[torch.Tensor]] = {k: [] for k in CACHE_STREAMS} if cache else {}
    meta: dict[str, list[torch.Tensor]] = {"gt": [], "valid": [], "ds_ids": [], "c_adj": []}
    rz_stats: dict[str, int] = {}
    rz_stats_ms: dict[str, int] = {}
    tm: dict[str, float] = {k: 0.0 for k in ("tta", "legacy", "s2l", "rz3", "rz41", "ms640", "score")}
    t0 = time.perf_counter()

    def _occ_cpu(o: torch.Tensor | None, b: int, t: int) -> torch.Tensor:
        if o is None:
            return torch.full((b, t), 10.0, dtype=torch.float32)
        return (o[:, :, 0] if o.ndim == 3 else o).detach().float().cpu()

    with eval_eager_guard(model):
        for i_batch, batch in enumerate(loader):
            if max_batches is not None and i_batch >= max_batches:
                break
            frames = batch.frames.to(device, non_blocking=True)
            prompt = batch.prompt_mask.to(device, non_blocking=True).contiguous()
            targets = batch.target_masks.to(device, non_blocking=True)
            valid = batch.valid_frame_mask.to(device, non_blocking=True)
            ds_ids = (
                batch.dataset_ids.to(device)
                if isinstance(batch.dataset_ids, torch.Tensor)
                else torch.tensor(list(batch.dataset_ids), device=device)
            )
            if batch.is_pad is not None and bool(batch.is_pad.any().item()):
                keep = (~batch.is_pad).nonzero(as_tuple=False).flatten().to(device)
                frames, prompt, targets, valid, ds_ids = (x.index_select(0, keep) for x in (frames, prompt, targets, valid, ds_ids))
            B, T, C, H, W = frames.shape
            if B == 0:
                continue
            c_adj = _compute_causal_adj_frame_corr(frames)
            p0 = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
            use_s2l = (p0[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= 256.0
            if collect_meta:
                meta["gt"].append((targets[:, 1:, 0] > 0.5).cpu())
                meta["valid"].append(valid.bool().cpu())
                meta["ds_ids"].append(ds_ids.long().cpu())
                meta["c_adj"].append(c_adj.float().cpu())

            def _s2l_gate(s_l, s_o, b_l, b_o):
                o_l = torch.where(use_s2l.view(-1, 1, 1, 1, 1), s_l, b_l)
                if b_o is not None and s_o is not None:
                    return o_l, torch.where(use_s2l.view(-1, *([1] * (b_o.ndim - 1))), s_o, b_o)
                return o_l, (s_o if s_o is not None else b_o)

            # 1. one 2xB forward -> base + flipped; legacy (prob_mean) and Eval-v3 (conf_clamped) TTA fusions
            ts = time.perf_counter()
            z1s, z2s, o1s, o2s = [], [], [], []
            for i0 in range(0, B, tta_max_batch):
                i1 = min(B, i0 + tta_max_batch)
                k = i1 - i0
                fr_c = torch.cat([frames[i0:i1], torch.flip(frames[i0:i1], dims=(-1,))], dim=0).contiguous()
                pm_c = torch.cat([prompt[i0:i1], torch.flip(prompt[i0:i1], dims=(-1,))], dim=0).contiguous()
                with amp():
                    oc = model(fr_c, pm_c, return_aux=False)
                z1s.append(oc["mask_logits"][:k])
                z2s.append(oc["mask_logits"][k:])
                if oc.get("occ_logits") is not None:
                    o1s.append(oc["occ_logits"][:k])
                    o2s.append(oc["occ_logits"][k:])
                del fr_c, pm_c, oc
            z_base, z2 = torch.cat(z1s, 0), torch.cat(z2s, 0)
            o_base = torch.cat(o1s, 0) if len(o1s) == len(z1s) else None
            o2 = torch.cat(o2s, 0) if len(o2s) == len(z2s) else None
            z_leg = _combine_binary_hflip_tta(z_base, z2, spatial_unflip=True, fusion_mode="prob_mean").to(z_base.dtype)
            o_leg = (
                _combine_binary_hflip_tta(o_base, o2, spatial_unflip=False, fusion_mode="prob_mean").to(o_base.dtype)
                if o_base is not None and o2 is not None
                else o_base
            )
            z_v3 = _combine_binary_hflip_tta(
                z_base, z2, spatial_unflip=True, fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0
            ).to(z_base.dtype)
            o_v3 = (
                _combine_binary_hflip_tta(
                    o_base, o2, spatial_unflip=False, fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0
                ).to(o_base.dtype)
                if o_base is not None and o2 is not None
                else o_base
            )
            del z2, o2, z1s, z2s, o1s, o2s
            tm["tta"] += time.perf_counter() - ts

            # 2. Legacy: SAM2Long-v2 (prob_mean) -> ROI-Zoom-v2
            ts = time.perf_counter()
            s_l, s_o = _eval_sam2long_batch(
                model, frames, z_leg, o_leg, amp, return_occ=True, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="prob_mean",
            )
            b_l, b_o = _s2l_gate(s_l, s_o, z_leg, o_leg)
            z_L0, o_L0 = _eval_roi_zoom_batch(
                model, frames, prompt, b_l, b_o, amp, mode="causal_chunked", area_thresh=0.005, ultra_area_thresh=0.0020,
                return_occ=True, use_v2_tiers=True, use_v2_chunk2_anchor=True, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="prob_mean",
            )
            o_L0 = o_L0 if o_L0 is not None else b_o
            del s_l, s_o, b_l, b_o, z_leg, o_leg
            tm["legacy"] += time.perf_counter() - ts

            # 3. shared SAM2Long-v2 on the conf_clamped TTA stream
            ts = time.perf_counter()
            s_l, s_o = _eval_sam2long_batch(
                model, frames, z_v3, o_v3, amp, return_occ=True, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
            )
            bv_l, bv_o = _s2l_gate(s_l, s_o, z_v3, o_v3)
            del s_l, s_o
            tm["s2l"] += time.perf_counter() - ts

            # 4. Eval-v3 512^2: ROI-Zoom-v3
            ts = time.perf_counter()
            z_E0, o_E0 = _eval_roi_zoom_v3_batch(
                model, frames, prompt, bv_l, bv_o, amp, c_adj=c_adj, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
                guard4_iou_thresh=0.20, return_occ=True,
            )
            o_E0 = o_E0 if o_E0 is not None else bv_o
            tm["rz3"] += time.perf_counter() - ts

            # 5. Eval-v4.1 512^2: ROI-Zoom-v4.1 (Path 1 output = RZ2c)
            ts = time.perf_counter()
            c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
            z_E41, o_E41, z_RZ2c, o_RZ2c = roi_zoom_v41(
                model, frames, prompt, bv_l, bv_o, amp, c_adj=c_adj, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
                guard4_iou_thresh=0.20, c1_cache=c1_cache, stats_out=rz_stats,
            )
            if o_E41 is None:
                o_E41 = bv_o
            if o_RZ2c is None:
                o_RZ2c = bv_o
            tm["rz41"] += time.perf_counter() - ts

            # 6. MS-640: Eval-v3 (ROI-Zoom-v3, no SAM2Long, as in train_vos) and Eval-v4.1 (SAM2Long-v2 -> ROI-Zoom-v4.1)
            ts = time.perf_counter()
            ms = 640
            fr640 = F.interpolate(frames.reshape(B * T, C, H, W).float(), size=(ms, ms), mode="bilinear", align_corners=False)
            fr640 = fr640.to(frames.dtype).reshape(B, T, C, ms, ms)
            pm640 = (F.interpolate(p0.float(), size=(ms, ms), mode="nearest") > 0.5).to(prompt.dtype)
            z640, o640, _, _ = _eval_model_forward_tta(
                model, fr640, pm640, amp, tta_hflip=True, batch_2x=True, max_batch=ms640_max_batch,
                fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0,
            )
            del fr640, pm640
            z640 = F.interpolate(z640.reshape(B * T, 1, ms, ms).float(), size=(H, W), mode="bilinear", align_corners=False)
            z_ms = ((1.0 - ms640_weight) * z_v3.float() + ms640_weight * z640.reshape(B, T, 1, H, W)).to(z_base.dtype)
            o_ms = (
                ((1.0 - ms640_weight) * o_v3.float() + ms640_weight * o640.float()).to(o_v3.dtype)
                if o_v3 is not None and o640 is not None
                else o_v3
            )
            del z640, o640
            z_E0ms, o_E0ms = _eval_roi_zoom_v3_batch(
                model, frames, prompt, z_ms, o_ms, amp, c_adj=c_adj, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, tta_fusion="conf_clamped", tta_clamp=5.0, tta_conf_beta=2.0,
                guard4_iou_thresh=0.20, return_occ=True,
            )
            o_E0ms = o_E0ms if o_E0ms is not None else o_ms
            z_E51, o_E51, z_E51p1, o_E51p1 = composed_eval_v41(
                model, frames, prompt, z_ms, o_ms, amp, c_adj=c_adj, tta_hflip=True, tta_batch_2x=True,
                tta_max_batch=tta_max_batch, c1_cache=c1_cache, stats_out=rz_stats_ms,
            )
            if o_E51 is None:
                o_E51 = o_ms
            if o_E51p1 is None:
                o_E51p1 = o_ms
            tm["ms640"] += time.perf_counter() - ts

            stream_map = {
                "base": (z_base, o_base),
                "L0_leg": (z_L0, o_L0),
                "E0_ev3": (z_E0, o_E0),
                "RZ2c": (z_RZ2c, o_RZ2c),
                "E41": (z_E41, o_E41),
                "E0_ms640": (z_E0ms, o_E0ms),
                "E51_p1": (z_E51p1, o_E51p1),
                "E51": (z_E51, o_E51),
            }
            if cache:
                for k in CACHE_STREAMS:
                    zs, os_ = stream_map[k]
                    cz[k].append(zs[:, 1:, 0].detach().to(torch.float16).cpu())
                    co[k].append(_occ_cpu(os_, B, T))

            ts = time.perf_counter()
            _score_batch(stream_map, STREAMS, "base", accs, targets[:, 1:, 0] > 0.5, valid, ds_ids, c_adj)
            tm["score"] += time.perf_counter() - ts
            del stream_map, z_v3, o_v3, z_ms, o_ms, bv_l, bv_o, c1_cache

    res = {
        "model": name,
        "wall_s": round(time.perf_counter() - t0, 1),
        "timings_s": {k: round(v, 1) for k, v in tm.items()},
        "roi_v41_stats_512": rz_stats,
        "roi_v41_stats_ms640": rz_stats_ms,
        "streams": {
            stag: _summarize(stag, gates, accs, is_custom=is_custom, include_domains=is_custom and stag in DOMAIN_STREAMS)
            for stag, gates in STREAMS
        },
    }
    cached = {k: {"z": torch.cat(cz[k], 0), "o": torch.cat(co[k], 0)} for k in cz} if cache else {}
    meta_out = {k: torch.cat(v, 0) for k, v in meta.items()} if collect_meta else None
    return res, cached, meta_out


# ----------------------------------------------------------------------------- 2-way ensemble on cached streams


def _fuse2(a: torch.Tensor, b: torch.Tensor, clamp_val: float = 5.0, beta: float = 2.0) -> torch.Tensor:
    a, b = a.float(), b.float()
    ca = 0.5 * (1.0 + beta * (torch.sigmoid(a) - 0.5).abs())
    cb = 0.5 * (1.0 + beta * (torch.sigmoid(b) - 0.5).abs())
    return (ca * a.clamp(-clamp_val, clamp_val) + cb * b.clamp(-clamp_val, clamp_val)) / (ca + cb).clamp_min(1e-6)


@torch.inference_mode()
def evaluate_ens2(
    m1: dict[str, dict[str, torch.Tensor]],
    m2: dict[str, dict[str, torch.Tensor]],
    meta: dict[str, torch.Tensor],
    dataset_names: list[str],
    device: torch.device,
    *,
    is_custom: bool,
    chunk: int = 16,
) -> dict[str, Any]:
    ens_streams = [(k, ("std", "v2", "v3b")) for k in CACHE_STREAMS]
    accs = _new_accs(dataset_names, ens_streams)
    N, T1, H, W = meta["gt"].shape
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        B = i1 - i0
        gt = meta["gt"][i0:i1].to(device)
        valid = meta["valid"][i0:i1].to(device)
        ds_ids = meta["ds_ids"][i0:i1].to(device)
        c_adj = meta["c_adj"][i0:i1].to(device)
        smap: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        for k in CACHE_STREAMS:
            z = _fuse2(m1[k]["z"][i0:i1].to(device), m2[k]["z"][i0:i1].to(device))
            o = _fuse2(m1[k]["o"][i0:i1].to(device), m2[k]["o"][i0:i1].to(device))
            z5 = torch.zeros((B, T1 + 1, 1, H, W), device=device, dtype=torch.float32)
            z5[:, 1:, 0] = z
            smap[k] = (z5, o)
        _score_batch(smap, ens_streams, CACHE_STREAMS[0], accs, gt, valid, ds_ids, c_adj)
    return {
        stag: _summarize(stag, gates, accs, is_custom=is_custom, include_domains=is_custom) for stag, gates in ens_streams
    }


# ----------------------------------------------------------------------------- criteria & reporting


def _pick(streams: dict[str, Any], stag: str, gate: str, mode: str) -> dict[str, Any]:
    return streams[stag][f"{GATE_NAME[gate]}_{mode}"]


def _criteria(pri: dict[str, Any], cust: dict[str, Any] | None, mode: str) -> dict[str, Any]:
    def d(a: dict[str, Any], b: dict[str, Any], key: str = "J_and_F") -> float | None:
        if a.get(key) is None or b.get(key) is None:
            return None
        return 100.0 * (float(a[key]) - float(b[key]))

    e0, e41 = _pick(pri, "E0_ev3", "v2", mode), _pick(pri, "E41", "v3b", mode)
    e0ms, e51 = _pick(pri, "E0_ms640", "v2", mode), _pick(pri, "E51", "v3b", mode)
    out: dict[str, Any] = {
        "pri512_pp": d(e41, e0),
        "pri640_pp": d(e51, e0ms),
        "pri512_reappJ_pp": d(e41, e0, "reapp_J"),
        "pri640_reappJ_pp": d(e51, e0ms, "reapp_J"),
    }
    ok = (out["pri512_pp"] or 0.0) > 0.0 and (out["pri640_pp"] or 0.0) > 0.0
    if cust is not None:
        l0 = _pick(cust, "L0_leg", "std", mode)
        out["cust512_pp"] = d(_pick(cust, "E41", "v3b", mode), l0)
        out["cust640_pp"] = d(_pick(cust, "E51", "v3b", mode), l0)
        ok = ok and out["cust512_pp"] >= 0.0 and out["cust640_pp"] >= 0.0
    out["pass"] = bool(ok)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def _component_rows(pri: dict[str, Any], cust: dict[str, Any] | None, mode: str) -> list[tuple[str, Any, Any, Any]]:
    rows_spec = [
        ("HMM-v3b alone (E0 v3b - E0 v2)", ("E0_ev3", "v3b"), ("E0_ev3", "v2")),
        ("ROI-v3 -> ROI-v2 (RZ2c v2 - E0 v2)", ("RZ2c", "v2"), ("E0_ev3", "v2")),
        ("ROI-v4.1 Path 2 (E41 v2 - RZ2c v2)", ("E41", "v2"), ("RZ2c", "v2")),
        ("Eval-v4.1 512 (E41 v3b - E0 v2)", ("E41", "v3b"), ("E0_ev3", "v2")),
        ("MS: Path 2 (E51 v3b - E51_p1 v3b)", ("E51", "v3b"), ("E51_p1", "v3b")),
        ("Eval-v4.1 MS (E51 v3b - E0ms v2)", ("E51", "v3b"), ("E0_ms640", "v2")),
    ]
    rows = []
    for label, (sa, ga), (sb, gb) in rows_spec:
        if sa not in pri or sb not in pri:
            continue
        a, b = _pick(pri, sa, ga, mode), _pick(pri, sb, gb, mode)
        dp = 100.0 * (a["J_and_F"] - b["J_and_F"])
        dr = 100.0 * ((a.get("reapp_J") or 0.0) - (b.get("reapp_J") or 0.0))
        dc = None
        if cust is not None and sa in cust and sb in cust:
            dc = 100.0 * (_pick(cust, sa, ga, mode)["J_and_F"] - _pick(cust, sb, gb, mode)["J_and_F"])
        rows.append((label, round(dp, 2), round(dr, 2), None if dc is None else round(dc, 2)))
    return rows


def _print_subject(subject: str, pri: dict[str, Any], cust: dict[str, Any] | None) -> None:
    print(f"\n=== {subject} ===", flush=True)
    for mode in ("g035", "best"):
        tag = "fixed gamma=0.35 (DECIDES)" if mode == "g035" else "best-of gamma (supporting)"
        print(f"  [{tag}]", flush=True)
        for label, stag, gate in (
            ("Legacy", "L0_leg", "std"),
            ("Eval-v3 512", "E0_ev3", "v2"),
            ("Eval-v4.1 512", "E41", "v3b"),
            ("Eval-v3 MS640", "E0_ms640", "v2"),
            ("Eval-v4.1 MS640", "E51", "v3b"),
        ):
            p = _pick(pri, stag, gate, mode)
            line = (
                f"    {label:16s} Pri={100 * p['J_and_F']:6.2f} D={100 * p.get('DAVIS17', 0):6.2f} "
                f"S={100 * p.get('SA-V', 0):6.2f} L={100 * p.get('LVOS_v2', 0):6.2f} rJ={100 * (p.get('reapp_J') or 0):6.2f}"
            )
            if cust is not None:
                c = _pick(cust, stag, gate, mode)
                line += f" | Cust={100 * c['J_and_F']:6.2f}"
            print(line, flush=True)
        print(f"    criteria: {_criteria(pri, cust, mode)}", flush=True)
        for label, dp, dr, dc in _component_rows(pri, cust, mode):
            print(f"      {label:38s} Pri {dp:+6.2f}  rJ {dr:+6.2f}  Cust {'' if dc is None else f'{dc:+6.2f}'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Eval-v4.1 certification (fixed gamma decides)")
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    ap.add_argument("--max-batches", type=int, default=None, help="smoke test: limit batches per split")
    args = ap.parse_args()

    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    t_start = time.perf_counter()
    for k, p in CHECKPOINTS.items():
        if not p.is_file():
            raise FileNotFoundError(f"{k}: {p}")

    pri_ds = VOSMemmapDataset(PRIMARY_VAL_MANIFEST, verify_sha256=True)
    cust_ds = VOSMemmapDataset(CUSTOM_VAL_MANIFEST, verify_sha256=True)
    loaders = {
        "primary": (pri_ds, FixedVOSValidationLoader(pri_ds, args.val_batch_size, rank=0, world_size=1, device=device, dtype=torch.bfloat16, cache_shard=True)),
        "custom": (cust_ds, FixedVOSValidationLoader(cust_ds, args.val_batch_size, rank=0, world_size=1, device=device, dtype=torch.bfloat16, cache_shard=True)),
    }
    print(f"[init] primary {len(pri_ds)} clips sha={pri_ds.manifest_sha256[:16]} | custom {len(cust_ds)} clips sha={cust_ds.manifest_sha256[:16]}", flush=True)

    report: dict[str, Any] = {
        "rule": "fixed gamma=0.35 decides; pass = pri512>0 & pri640>0 & cust512>=0 & cust640>=0 on g9b_3, g9b_7, ens2, g9b_1(held-out)",
        "gammas": list(GAMMAS),
        "manifests": {"primary": pri_ds.manifest_sha256, "custom": cust_ds.manifest_sha256},
        "models": {},
        "ens2_g9b_3_g9b_7": {},
    }
    cached: dict[str, dict[str, Any]] = {"primary": {}, "custom": {}}
    metas: dict[str, dict[str, torch.Tensor] | None] = {"primary": None, "custom": None}

    def _run(name: str, cache: bool, first: bool) -> None:
        print(f"\n[load] {name}", flush=True)
        model, mmeta = _build_model(CHECKPOINTS[name], device)
        report["models"][name] = {"checkpoint": mmeta}
        for split, (ds, loader) in loaders.items():
            res, cst, mt = evaluate_model(
                name, model, loader, ds.dataset_names, device,
                is_custom=(split == "custom"), cache=cache, collect_meta=first, max_batches=args.max_batches,
            )
            report["models"][name][split] = res
            if cache:
                cached[split][name] = cst
            if mt is not None:
                metas[split] = mt
            print(f"[{name}/{split}] wall={res['wall_s']}s timings={res['timings_s']} rz512={res['roi_v41_stats_512']} rzms={res['roi_v41_stats_ms640']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        _print_subject(name, report["models"][name]["primary"]["streams"], report["models"][name]["custom"]["streams"])

    _run("g9b_3", cache=True, first=True)
    _run("g9b_7", cache=True, first=False)

    for split, (ds, _) in loaders.items():
        mt = metas[split]
        assert mt is not None
        report["ens2_g9b_3_g9b_7"][split] = evaluate_ens2(
            cached[split]["g9b_3"], cached[split]["g9b_7"], mt, ds.dataset_names, device, is_custom=(split == "custom")
        )
        cached[split].clear()
    metas = {"primary": None, "custom": None}
    gc.collect()
    _print_subject("ens2 (g9b_3 + g9b_7)", report["ens2_g9b_3_g9b_7"]["primary"], report["ens2_g9b_3_g9b_7"]["custom"])

    _run("g9b_1", cache=False, first=False)

    subjects = {
        "g9b_3": (report["models"]["g9b_3"]["primary"]["streams"], report["models"]["g9b_3"]["custom"]["streams"]),
        "g9b_7": (report["models"]["g9b_7"]["primary"]["streams"], report["models"]["g9b_7"]["custom"]["streams"]),
        "ens2": (report["ens2_g9b_3_g9b_7"]["primary"], report["ens2_g9b_3_g9b_7"]["custom"]),
        "g9b_1_heldout": (report["models"]["g9b_1"]["primary"]["streams"], report["models"]["g9b_1"]["custom"]["streams"]),
    }
    report["criteria"] = {
        mode: {s: _criteria(p, c, mode) for s, (p, c) in subjects.items()} for mode in ("g035", "best")
    }
    report["components_g035"] = {s: _component_rows(p, c, "g035") for s, (p, c) in subjects.items()}
    report["verdict_g035"] = "PASS" if all(v["pass"] for v in report["criteria"]["g035"].values()) else "FAIL"
    report["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(f"\n[done] {args.output_json} in {report['total_wall_s']}s", flush=True)
    print("[criteria g035]", json.dumps(report["criteria"]["g035"], indent=2), flush=True)
    print("[criteria best]", json.dumps(report["criteria"]["best"], indent=2), flush=True)
    print(f"[VERDICT fixed gamma] {report['verdict_g035']}", flush=True)


if __name__ == "__main__":
    main()
