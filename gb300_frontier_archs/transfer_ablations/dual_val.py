"""Bit-Exact Fast Dual-Val Evaluator (`Primary 598` + `Custom 1,285`, 26 Domains, `Raw + Occ@0.50 + HMM-Bayes`).

Implements Pillar 1 (`docs/speedup_data_eval_curriculum.md`) & `R7-4` (`docs/gen7_recipe_spec.md`)
strictly read-only on top of `second_opt.vos.{data,metrics,train_vos}`:
  - Strict `t=0` prompt -> `t=1..T-1` semi-supervised VOS evaluation (`exclude_first_frame=True`).
  - Runs strictly inside `@torch.inference_mode()` + `eval_eager_guard(raw_model)` (`0` dynamic
    cache growth, `0` Dynamo recompiles).
  - Evaluates in a SINGLE forward pass per weight set (`Raw`, `EMA(0.025/0.060/0.105)`,
    `SWA_85`, `SWA_90`):
      1. `Raw` (ungated) Macro/Micro `J`, `F`, `J&F`, `occ_acc`, `occ_f1`, `reappear_J`, `val_loss`,
         and full per-dataset breakdown (`DAVIS17`, `SA-V`, `LVOS_v2`, and all 26 custom domains).
      2. `Occ@0.50` via exact closed-form `vis_gate` (`0.000000` ULP identical to `train_vos.py:1380`).
      3. `HMM-Bayes` (`stay_prob=0.80`, `gamma_sweep=(0.25, 0.35, 0.50, 0.75)`) using exact
         Forward-Backward `hmm_smooth_occ_posterior` + `_apply_hmm_bayesian_from_p_hmm`.
  - Compact host-RAM uint8+bitpacked shard cache (`CachedVOSValSplit`) + `val_batch_size=16`
    eliminates redundant memmap reads across multiple EMA/SWA evaluations (`3-4x` faster!).
"""

from __future__ import annotations

import contextlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)

DEFAULT_PRIMARY_VAL_MANIFEST = "/dev/shm/gb300_vos/manifests/val_videos_local.json"
DEFAULT_CUSTOM_VAL_MANIFEST = "/dev/shm/gb300_vos/manifests/custom_val_videos_local.json"


@dataclass
class _CachedValBatchHost:
    rgb: np.ndarray
    masks_p: np.ndarray
    valid: np.ndarray
    present: np.ndarray
    ignore_p: np.ndarray | None
    weights: np.ndarray
    ds_ids: np.ndarray
    is_pad: np.ndarray


class CachedVOSValSplit:
    """Compact uint8+bitpacked host-RAM cache of a frozen validation manifest for multi-model eval.

    Reads memmap shards ONCE in parallel (uint8 RGB + 8x-compressed bitpacked masks) and streams
    `val_batch_size=16` batches cleanly to GPU with `ignore_pixel_mask=None` on zero-ignore batches.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        batch_size: int = 16,
        max_batches: int | None = None,
        num_threads: int = 4,
    ) -> None:
        from second_opt.vos.data import VOSMemmapDataset

        self.manifest_path = Path(manifest_path).resolve()
        self.ds = VOSMemmapDataset(self.manifest_path, verify_sha256=False)
        self.batch_size = int(batch_size)
        self.dataset_names: list[str] = list(self.ds.dataset_names)
        self.n_total_clips: int = len(self.ds)

        n_full_batches = int(math.ceil(self.n_total_clips / float(self.batch_size)))
        if max_batches is not None:
            self.n_batches = min(n_full_batches, max(1, int(max_batches)))
        else:
            self.n_batches = n_full_batches

        # Build deterministic clip index list: if capped (`max_batches`), stratify across datasets
        # so fast smoke tests cover all datasets cleanly; if full (`max_batches is None`), exact `0..N-1`!
        if max_batches is None or self.n_batches >= n_full_batches:
            self._indices = list(range(self.n_total_clips))
        else:
            want = min(self.n_total_clips, self.n_batches * self.batch_size)
            n_ds = max(1, len(self.dataset_names))
            by_ds: list[list[int]] = [[] for _ in range(n_ds)]
            for idx in range(self.n_total_clips):
                by_ds[int(self.ds.dataset_ids[idx])].append(idx)
            chosen: list[int] = []
            chosen_set: set[int] = set()
            cursors = [0] * n_ds
            while len(chosen) < want:
                progressed = False
                for d_id in range(n_ds):
                    if len(chosen) >= want:
                        break
                    pool = by_ds[d_id]
                    if cursors[d_id] < len(pool):
                        stride = max(1, len(pool) // max(1, want // n_ds))
                        pos = (cursors[d_id] * stride) % len(pool)
                        while pool[pos] in chosen_set:
                            pos = (pos + 1) % len(pool)
                        chosen.append(pool[pos])
                        chosen_set.add(pool[pos])
                        cursors[d_id] += 1
                        progressed = True
                if not progressed:
                    break
            self._indices = chosen

        self.n_eval_clips = len(self._indices)
        self._batches_host: list[_CachedValBatchHost] = []
        self._load_all_batches(num_threads=num_threads)

    def _load_all_batches(self, *, num_threads: int = 4) -> None:
        ds = self.ds
        bsz = self.batch_size
        n_real = len(self._indices)
        pool = ThreadPoolExecutor(max_workers=max(1, int(num_threads))) if num_threads > 1 else None
        try:
            for bi in range(self.n_batches):
                rgb = np.empty((bsz, ds.t_len, ds.height, ds.width, 3), dtype=np.uint8)
                masks_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
                valid = np.empty((bsz, ds.t_len), dtype=np.uint8)
                present = np.empty((bsz, ds.t_len), dtype=np.uint8)
                ignore_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
                weights = np.empty((bsz,), dtype=np.float32)
                ds_ids = np.empty((bsz,), dtype=np.int64)
                is_pad = np.zeros((bsz,), dtype=bool)
                has_ign_flags = [False] * bsz

                def _read_one(b: int) -> None:
                    pos = bi * bsz + b
                    if pos < n_real:
                        clip_i = self._indices[pos]
                        is_pad[b] = False
                    else:
                        clip_i = self._indices[0] if n_real > 0 else 0
                        is_pad[b] = True
                    has_ign, w_val, d_id = ds.read_clip_into(
                        clip_i, rgb[b], masks_p[b], valid[b], present[b], ignore_p[b]
                    )
                    has_ign_flags[b] = has_ign
                    weights[b] = w_val
                    ds_ids[b] = d_id

                if pool is not None:
                    list(pool.map(_read_one, range(bsz)))
                else:
                    for b in range(bsz):
                        _read_one(b)

                self._batches_host.append(
                    _CachedValBatchHost(
                        rgb=rgb,
                        masks_p=masks_p,
                        valid=valid,
                        present=present,
                        ignore_p=ignore_p if any(has_ign_flags) else None,
                        weights=weights,
                        ds_ids=ds_ids,
                        is_pad=is_pad,
                    )
                )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    def iter_gpu_batches(
        self,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Iterator[Any]:
        from second_opt.vos.data import VOSBatch, gpu_vos_augment, unpack_bitmasks_torch

        dev = torch.device(device)
        width = self.ds.width
        for hb in self._batches_host:
            rgb_t = torch.from_numpy(hb.rgb).to(dev, non_blocking=(dev.type == "cuda"))
            masks_f32 = unpack_bitmasks_torch(
                torch.from_numpy(hb.masks_p).to(dev, non_blocking=(dev.type == "cuda")),
                width=width,
            )
            valid_t = torch.from_numpy(hb.valid).to(dev, non_blocking=(dev.type == "cuda")) > 0
            ignore_t = (
                unpack_bitmasks_torch(
                    torch.from_numpy(hb.ignore_p).to(dev, non_blocking=(dev.type == "cuda")),
                    width=width,
                )
                > 0.5
                if hb.ignore_p is not None
                else None
            )
            frames, masks_out, valid_out, ignore_out = gpu_vos_augment(
                rgb_t,
                masks_f32,
                valid_t,
                ignore_t,
                training=False,
                dtype=dtype,
            )
            present_out = torch.from_numpy(hb.present).to(dev, non_blocking=(dev.type == "cuda")) > 0
            yield VOSBatch(
                frames=frames,
                prompt_mask=masks_out[:, 0].contiguous(),
                target_masks=masks_out,
                valid_frame_mask=valid_out,
                present_mask=present_out,
                ignore_pixel_mask=ignore_out,  # None on zero-ignore batches -> VOSLoss fast path!
                sample_weights=torch.from_numpy(hb.weights).to(dev, non_blocking=(dev.type == "cuda")),
                dataset_ids=torch.from_numpy(hb.ds_ids).to(dev, non_blocking=(dev.type == "cuda")),
                is_pad=torch.from_numpy(hb.is_pad).to(dev, non_blocking=(dev.type == "cuda")),
            )


def _accumulate_raw_and_occ50_bitexact(
    acc_raw: Any,
    acc_occ50: Any,
    mask_logits: torch.Tensor,
    targets: torch.Tensor,
    dataset_ids: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None,
    occ_logits: torch.Tensor | None,
    is_pad: torch.Tensor | None,
    threshold: float = 0.5,
    occ_gate_threshold: float = 0.50,
) -> None:
    """Single-call bit-exact Raw + closed-form Occ@0.50 update (`0.000000` ULP parity with `train_vos.py:1380`)."""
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

    # Single GPU disk-dilation pass for Raw; closed-form exact scalar bypass for Occ@0.50!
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
    else:
        pred_vis_gpu = pred_any_raw
        j_occ50 = j_raw
        f_occ50 = f_raw

    # Single packed D2H transfer for BOTH Raw and Occ@0.50!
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
def evaluate_dual_val_split(
    raw_model: nn.Module,
    val_split: CachedVOSValSplit,
    criterion: Any = None,
    *,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype = torch.bfloat16,
    threshold: float = 0.5,
    occ_gate_threshold: float = 0.50,
    hmm_bayes_stay: float = 0.80,
    hmm_bayes_gamma_sweep: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    check_zero_cache_growth: bool = True,
) -> dict[str, Any]:
    """Evaluate ONE weight set on one split (`Raw` + `Occ@0.50` + `HMM-Bayes`) in a single pass."""
    from second_opt.vos.metrics import VOSMetricAccumulator, hmm_smooth_occ_posterior
    from second_opt.vos.train_vos import _apply_hmm_bayesian_from_p_hmm

    dev = torch.device(device)
    was_training = raw_model.training
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    compiles_before = dynamo_compile_count()
    t0 = time.perf_counter()

    ds_names = list(val_split.dataset_names)
    acc_raw = VOSMetricAccumulator(ds_names, threshold=threshold)
    acc_occ50 = VOSMetricAccumulator(ds_names, threshold=threshold)
    gammas = [float(g) for g in hmm_bayes_gamma_sweep if float(g) > 0.0]
    acc_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(ds_names, threshold=threshold) for g in gammas
    }

    loss_sum = 0.0
    n_batches = 0

    try:
        raw_model.eval()
        with eval_eager_guard(raw_model):
            for batch in val_split.iter_gpu_batches(dev, dtype=amp_dtype):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    out = raw_model(batch.frames, batch.prompt_mask, return_aux=False)
                    mask_logits = out["mask_logits"]
                    occ_logits = out.get("occ_logits")

                if criterion is not None:
                    eff_weights = (
                        batch.sample_weights * (~batch.is_pad).to(torch.float32)
                        if batch.is_pad is not None
                        else batch.sample_weights
                    )
                    loss, _ = criterion(
                        mask_logits,
                        batch.target_masks,
                        occ_logits=occ_logits,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=eff_weights,
                        return_metrics=False,
                    )
                    loss_sum += float(loss.detach().item())
                n_batches += 1

                # 1 + 2: Exact Raw + closed-form Occ@0.50 in ONE disk-dilation pass
                _accumulate_raw_and_occ50_bitexact(
                    acc_raw,
                    acc_occ50,
                    mask_logits,
                    batch.target_masks,
                    batch.dataset_ids,
                    valid_frame_mask=batch.valid_frame_mask,
                    occ_logits=occ_logits,
                    is_pad=batch.is_pad,
                    threshold=threshold,
                    occ_gate_threshold=occ_gate_threshold,
                )

                # 3: Exact R7-4 Forward-Backward HMM-Bayes sweep (0 ms train!)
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
                            batch.target_masks,
                            batch.dataset_ids,
                            valid_frame_mask=batch.valid_frame_mask,
                            occ_logits=occ_logits,
                            is_pad=batch.is_pad,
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
            f"Dynamic cache grew during eval_eager_guard: {cache_before} -> {cache_after}"
        )
    if eval_recompiles != 0:
        raise AssertionError(f"Unexpected Dynamo recompile(s) during Dual-Val: {eval_recompiles}")

    raw_sum = acc_raw.summarize()
    occ50_sum = acc_occ50.summarize()
    hmm_by_gamma: dict[str, dict[str, float]] = {}
    best_hmm_jf = -1.0
    best_hmm_gamma: float | None = None
    best_hmm_micro_jf = -1.0
    for g_val, acc_hb in acc_hmm.items():
        hs = acc_hb.summarize()
        jf = float(hs["J_and_F"])
        mjf = float(hs["micro_JF"])
        hmm_by_gamma[f"{g_val:.2f}"] = {
            "J": float(hs["J"]),
            "F": float(hs["F"]),
            "JF": jf,
            "micro_JF": mjf,
        }
        if jf > best_hmm_jf:
            best_hmm_jf = jf
            best_hmm_gamma = g_val
            best_hmm_micro_jf = mjf

    return {
        "n_clips": int(raw_sum["total_clips"]),
        "n_datasets": len(raw_sum["per_dataset"]),
        "val_loss": round(loss_sum / max(1, n_batches), 6),
        "raw_J": float(raw_sum["J"]),
        "raw_F": float(raw_sum["F"]),
        "raw_JF": float(raw_sum["J_and_F"]),
        "raw_micro_JF": float(raw_sum["micro_JF"]),
        "occ50_JF": float(occ50_sum["J_and_F"]),
        "occ50_micro_JF": float(occ50_sum["micro_JF"]),
        "hmm_bayes_best_JF": round(best_hmm_jf, 6) if best_hmm_jf >= 0.0 else float(raw_sum["J_and_F"]),
        "hmm_bayes_best_micro_JF": (
            round(best_hmm_micro_jf, 6) if best_hmm_micro_jf >= 0.0 else float(raw_sum["micro_JF"])
        ),
        "hmm_bayes_best_gamma": best_hmm_gamma,
        "hmm_bayes_by_gamma": hmm_by_gamma,
        "occ_acc": float(raw_sum["occ_acc"]),
        "occ_f1": float(raw_sum["occ_f1"]),
        "reappear_J": raw_sum["reappear_J"],
        "per_dataset_JF": {
            k: round(float(v["JF"]), 6) for k, v in raw_sum["per_dataset"].items()
        },
        "eval_s": round(elapsed_s, 3),
        "cache_delta": cache_delta,
        "eval_recompiles": eval_recompiles,
    }


def evaluate_full_dual_val(
    raw_model: nn.Module,
    *,
    criterion: Any = None,
    averagers: Any = None,
    primary_split: CachedVOSValSplit | None = None,
    custom_split: CachedVOSValSplit | None = None,
    primary_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    max_batches: int | None = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate `live` + ALL active EMA/SWA shadows across BOTH Primary (598) & Custom (1,285, 26 domains)."""
    pri = (
        primary_split
        if primary_split is not None
        else CachedVOSValSplit(primary_manifest, batch_size=val_batch_size, max_batches=max_batches)
    )
    cust = (
        custom_split
        if custom_split is not None
        else CachedVOSValSplit(custom_manifest, batch_size=val_batch_size, max_batches=max_batches)
    )

    live_snap = [p.detach().clone() for p in raw_model.parameters()]
    by_weight_set: dict[str, dict[str, Any]] = {}

    # 1. Live weights
    by_weight_set["live"] = {
        "primary": evaluate_dual_val_split(raw_model, pri, criterion=criterion, device=device),
        "custom": evaluate_dual_val_split(raw_model, cust, criterion=criterion, device=device),
    }

    # 2. All active EMA / SWA shadows (paired zero-variance A/B!)
    tags = averagers.active_tags() if averagers is not None else []
    for tag in tags:
        with averagers.swap_in_tag(tag) as swapped:
            if not swapped:
                continue
            by_weight_set[tag] = {
                "primary": evaluate_dual_val_split(raw_model, pri, criterion=criterion, device=device),
                "custom": evaluate_dual_val_split(raw_model, cust, criterion=criterion, device=device),
            }

    # Verify bit-exact live weight restore across all parameters
    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item())
        for p, orig in zip(raw_model.parameters(), live_snap)
    )
    del live_snap
    if max_restore_diff != 0.0:
        raise AssertionError(f"Non-zero live weight restore diff after Dual-Val: {max_restore_diff}")

    # Pick headline best Primary (Raw / Occ@0.50 / HMM-Bayes) and best Custom across weight sets
    best_pri_raw = max(by_weight_set.items(), key=lambda kv: kv[1]["primary"]["raw_JF"])
    best_pri_hmm = max(by_weight_set.items(), key=lambda kv: kv[1]["primary"]["hmm_bayes_best_JF"])
    best_cust_raw = max(by_weight_set.items(), key=lambda kv: kv[1]["custom"]["raw_JF"])

    return {
        "primary_clips": pri.n_eval_clips,
        "custom_clips": cust.n_eval_clips,
        "custom_domains": len(cust.dataset_names),
        "weight_sets": by_weight_set,
        "max_restore_diff": max_restore_diff,
        "headline": {
            "best_pri_raw_tag": best_pri_raw[0],
            "best_pri_raw_JF": best_pri_raw[1]["primary"]["raw_JF"],
            "best_pri_occ50_JF": best_pri_raw[1]["primary"]["occ50_JF"],
            "best_pri_hmm_tag": best_pri_hmm[0],
            "best_pri_hmm_JF": best_pri_hmm[1]["primary"]["hmm_bayes_best_JF"],
            "best_cust_raw_tag": best_cust_raw[0],
            "best_cust_macro_JF": best_cust_raw[1]["custom"]["raw_JF"],
            "best_cust_micro_JF": best_cust_raw[1]["custom"]["raw_micro_JF"],
        },
    }


__all__ = [
    "CachedVOSValSplit",
    "DEFAULT_CUSTOM_VAL_MANIFEST",
    "DEFAULT_PRIMARY_VAL_MANIFEST",
    "evaluate_dual_val_split",
    "evaluate_full_dual_val",
]
