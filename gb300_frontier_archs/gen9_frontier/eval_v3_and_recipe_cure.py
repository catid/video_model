"""Gen 9 `Eval-v3` (Strictly-Causal Training-Free Eval Stack) & Gen 9 Recipe Cure.

Implements exact blueprints from:
  - `b300_400m_scratch/docs/gen9_scale_jitter_and_decoder_forensics.md` (§2.2 & §3.2)
  - `b300_400m_scratch/docs/gen9_optimizer_schedule_and_swa_frontier.md` (§1.2 & §3.1)

Zero modifications to `b300_400m_scratch/` or committed `gen8a_frontier/` files.
Strictly causal (zero future peeking), zero D2H syncs in training augmentation,
Blackwell sm_103 safe max reductions, and bit-exact `0.0` disabled parity!
"""

from __future__ import annotations

import math
import queue
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    combine_binary_hflip_tta,
    compute_custom_domain_aggregates,
    gpu_vos_augment_r14,
    R14VOSBatchPrefetcher,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)


# ---------------------------------------------------------------------------
# 1. Gen 9 Recipe Cure: Stationary Cooldown (`end=0.90`), Annealed `L_dist`,
#    Strictly Monotonic Zero-Teleport Long-Span `tsp`, & Narrow EMA + Tri-SWA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gen9RecipeCureConfig:
    """Gen 9 Recipe Cure hyperparameters curing Gen 8B's late-tail & `tsp=0` / `L_dist` dips."""

    # Stationary cooldown ending at progress=0.90 so final 10% BF16 CD is 100% stationary!
    aug_cooldown_frac: float = 0.25
    aug_cooldown_end_frac: float = 0.90
    # Calibrated 44% scale-aug balance (vs 65% overload in Gen 8B -> restores 56% native-scale!)
    scale_jitter_prob: float = 0.20
    scale_jitter_range: tuple[float, float] = (0.75, 1.55)
    zoom_out_mean_pad: bool = True
    tiny_zoom_prob: float = 0.12
    tiny_zoom_in_prob: float = 0.12
    # Restored strictly monotonic zero-teleport long-span temporal stride (cures LVOS t=0->1!)
    monotonic_tsp_prob: float = 0.15
    # Annealed L_dist: 0.0 in Stage 1 (256^2) -> 0.15 in Stages 2-3 -> 0.06 cooldown floor
    ldist_stage1_end: float = 0.15
    ldist_peak_weight: float = 0.15
    ldist_cooldown_floor: float = 0.06
    # Base non-scale augmentations (matched to Gen 8B)
    occ_aug_prob: float = 0.20
    occ_cooldown_floor: float = 0.12
    copy_paste_prob: float = 0.35
    aniso_ar_prob: float = 0.15
    anchor_swap_prob: float = 0.30
    prompt_jitter_prob: float = 0.25
    prompt_part_drop_prob: float = 0.10
    empty_max_logit_weight: float = 0.30
    empty_logit_cooldown_floor: float = 0.20
    # Narrow EDM2 Power-EMA + Tri-SWA (`gen9_optimizer_schedule_and_swa_frontier.md` §3.1)
    ema_sigmas: tuple[float, ...] = (0.015, 0.030, 0.060)
    ema_update_every: int = 2
    swa_fracs: tuple[float, ...] = (0.85, 0.90, 0.95)


def compute_gen9_aug_cooldown_remain(
    progress: float,
    *,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
) -> float:
    """Linear cooldown multiplier `1.0 -> 0.0` over `[end - frac, end]` (`0.0` during final BF16 CD!)."""
    p = min(1.0, max(0.0, float(progress)))
    frac = max(0.0, float(aug_cooldown_frac))
    end = min(1.0, max(0.0, float(aug_cooldown_end_frac)))
    if frac <= 0.0:
        return 0.0 if p >= end and end < 1.0 else 1.0
    start = max(0.0, end - frac)
    if p <= start:
        return 1.0
    if p >= end:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - (p - start) / max(1e-6, end - start))))


def compute_gen9_ldist_weight(
    progress: float,
    *,
    stage1_end: float = 0.15,
    peak_weight: float = 0.15,
    cooldown_floor: float = 0.06,
    aug_cooldown_frac: float = 0.25,
    aug_cooldown_end_frac: float = 0.90,
) -> float:
    """Gen 9 annealed `L_dist`: `0.0` in Stage 1 (`256^2`) -> `peak` -> `floor` by `end_frac`."""
    p = min(1.0, max(0.0, float(progress)))
    peak = max(0.0, float(peak_weight))
    if peak <= 0.0 or p < float(stage1_end):
        return 0.0
    floor = min(peak, max(0.0, float(cooldown_floor)))
    remain = compute_gen9_aug_cooldown_remain(
        p,
        aug_cooldown_frac=aug_cooldown_frac,
        aug_cooldown_end_frac=aug_cooldown_end_frac,
    )
    return float(floor + (peak - floor) * remain)


def compute_gen9_stage_aug_params(
    progress: float,
    *,
    img_size: int,
    use_synth_t16: bool,
    cfg: Gen9RecipeCureConfig,
) -> dict[str, float | int]:
    """Compute Gen 9 stationary-cooldown augmentation & `L_dist` schedule at `progress in [0, 1]`."""
    remain = compute_gen9_aug_cooldown_remain(
        progress,
        aug_cooldown_frac=cfg.aug_cooldown_frac,
        aug_cooldown_end_frac=cfg.aug_cooldown_end_frac,
    )
    # Resolution-scaled tiny zoom & prompt jitter radius (matches `HorizonCurriculum.stage_aug_params`)
    if int(img_size) <= 256:
        eff_tz = 0.0
        eff_tzi = float(cfg.tiny_zoom_in_prob) * 0.5
        eff_pj_rad = 1
        eff_sj = float(cfg.scale_jitter_prob) * 0.5
    elif int(img_size) <= 384:
        eff_tz = float(cfg.tiny_zoom_prob) * 0.75
        eff_tzi = float(cfg.tiny_zoom_in_prob)
        eff_pj_rad = 2
        eff_sj = float(cfg.scale_jitter_prob)
    else:
        eff_tz = float(cfg.tiny_zoom_prob)
        eff_tzi = float(cfg.tiny_zoom_in_prob)
        eff_pj_rad = 3
        eff_sj = float(cfg.scale_jitter_prob)

    base_occ = 0.10 if use_synth_t16 else float(cfg.occ_aug_prob)
    occ_floor = min(base_occ, float(cfg.occ_cooldown_floor))
    cur_occ = occ_floor + (base_occ - occ_floor) * remain

    emp_base = float(cfg.empty_max_logit_weight)
    emp_floor = min(emp_base, float(cfg.empty_logit_cooldown_floor))
    cur_emp = emp_floor + (emp_base - emp_floor) * remain

    cur_ldist = compute_gen9_ldist_weight(
        progress,
        stage1_end=cfg.ldist_stage1_end,
        peak_weight=cfg.ldist_peak_weight,
        cooldown_floor=cfg.ldist_cooldown_floor,
        aug_cooldown_frac=cfg.aug_cooldown_frac,
        aug_cooldown_end_frac=cfg.aug_cooldown_end_frac,
    )
    return {
        "remain": remain,
        "occ_aug_prob": cur_occ,
        "copy_paste_prob": float(cfg.copy_paste_prob) * remain,
        "tiny_zoom_prob": eff_tz * remain,
        "tiny_zoom_in_prob": eff_tzi * remain,
        "scale_jitter_prob": eff_sj * remain,
        "aniso_ar_prob": float(cfg.aniso_ar_prob) * remain,
        "anchor_swap_prob": float(cfg.anchor_swap_prob) * remain,
        "monotonic_tsp_prob": (0.0 if use_synth_t16 else float(cfg.monotonic_tsp_prob) * remain),
        "prompt_jitter_prob": float(cfg.prompt_jitter_prob) * remain,
        "prompt_jitter_radius": int(eff_pj_rad),
        "prompt_part_drop_prob": float(cfg.prompt_part_drop_prob) * remain,
        "empty_max_logit_weight": cur_emp,
        "distractor_loss_weight": cur_ldist,
    }


_MONOTONIC_TSP_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_monotonic_tsp_tables(device: torch.device, t_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(idx_tbl [3, T] long, keep_tbl [3, T] bool)` with strictly increasing valid indices."""
    key = (device, int(t_len))
    cached = _MONOTONIC_TSP_CACHE.get(key)
    if cached is not None:
        return cached

    T = int(t_len)
    if T == 8:
        rows_idx = [
            [0, 2, 4, 6, 7, 7, 7, 7],  # 2x uniform forward long-span (5 valid frames)
            [0, 3, 4, 5, 6, 7, 7, 7],  # 3x early t=0->1 jump curing LVOS early_JF (6 valid frames)
            [0, 2, 3, 5, 6, 7, 7, 7],  # multi-stride {1,2} forward motion (6 valid frames)
        ]
        rows_keep = [
            [True, True, True, True, True, False, False, False],
            [True, True, True, True, True, True, False, False],
            [True, True, True, True, True, True, False, False],
        ]
    else:
        # Generic strictly monotonic forward-only stride tables for any T >= 4
        r0 = list(range(0, T, 2))
        if r0[-1] != T - 1:
            r0.append(T - 1)
        jump = min(3, max(2, T - 2))
        r1 = [0] + list(range(jump, T))
        r2 = [0] + list(range(2, T))
        rows_idx = []
        rows_keep = []
        for r in (r0, r1, r2):
            k_len = len(r)
            rows_idx.append(r + [T - 1] * (T - k_len))
            rows_keep.append([True] * k_len + [False] * (T - k_len))

    idx_tbl = torch.tensor(rows_idx, dtype=torch.long, device=device)
    keep_tbl = torch.tensor(rows_keep, dtype=torch.bool, device=device)
    _MONOTONIC_TSP_CACHE[key] = (idx_tbl, keep_tbl)
    return idx_tbl, keep_tbl


def apply_monotonic_long_span_tsp(
    frames: torch.Tensor,
    masks: torch.Tensor,
    valid: torch.Tensor,
    ignore: torch.Tensor | None = None,
    distractor: torch.Tensor | None = None,
    *,
    prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Strictly monotonic, zero-teleport GPU long-span forward stride augmentation (zero D2H syncs!).

    Every valid frame transition satisfies `src_idx[t] > src_idx[t-1]` (`t=0` pinned to `0`),
    exposing the model to `2x-3x` forward jumps (`LVOS`/`SA-V`/`DAVIS`) while masking out
    padded tail slots via `valid_out=False` (zero backward teleportation, zero duplicate-frame bias!).
    """
    p = float(prob)
    t_len = int(frames.shape[1])
    if p <= 0.0 or t_len < 4:
        return frames, masks, valid, ignore, distractor

    bsz = int(frames.shape[0])
    dev = frames.device
    idx_tbl, keep_tbl = _get_monotonic_tsp_tables(dev, t_len)

    do_tsp = torch.rand((bsz,), device=dev, generator=generator) < p
    u = torch.rand((bsz,), device=dev, generator=generator)
    row_sel = torch.where(
        u < (1.0 / 3.0),
        torch.zeros((bsz,), dtype=torch.long, device=dev),
        torch.where(
            u < (2.0 / 3.0),
            torch.ones((bsz,), dtype=torch.long, device=dev),
            torch.full((bsz,), 2, dtype=torch.long, device=dev),
        ),
    )
    t_ident = torch.arange(t_len, device=dev, dtype=torch.long).view(1, t_len).expand(bsz, t_len)
    k_ident = torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
    sel_idx = torch.where(do_tsp.view(bsz, 1), idx_tbl[row_sel], t_ident)
    sel_keep = torch.where(do_tsp.view(bsz, 1), keep_tbl[row_sel], k_ident)

    c_rgb, h, w = int(frames.shape[2]), int(frames.shape[3]), int(frames.shape[4])
    p5_rgb = sel_idx.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, c_rgb, h, w)
    p5_m = sel_idx.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
    keep_5d = sel_keep.view(bsz, t_len, 1, 1, 1)

    frames_out = frames.gather(1, p5_rgb)
    masks_out = masks.gather(1, p5_m) * keep_5d.to(dtype=masks.dtype)
    valid_out = valid.gather(1, sel_idx) & sel_keep
    ignore_out = (ignore.gather(1, p5_m) & keep_5d) if ignore is not None else None
    dist_out = (distractor.gather(1, p5_m) & keep_5d) if distractor is not None else None
    return frames_out, masks_out, valid_out, ignore_out, dist_out


class Gen9VOSBatchPrefetcher(R14VOSBatchPrefetcher):
    """`R14VOSBatchPrefetcher` + thread-safe strictly monotonic zero-teleport long-span `tsp`."""

    def __init__(
        self,
        loader: Any,
        device: torch.device | str,
        *,
        monotonic_tsp_prob: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self._monotonic_tsp_prob: float = float(max(0.0, min(1.0, float(monotonic_tsp_prob))))
        # Always force legacy ping-pong temporal_stride_prob=0.0 in upstream aug!
        kwargs["temporal_stride_prob"] = 0.0
        kwargs["temporal_stride_v2"] = False
        super().__init__(loader, device, **kwargs)

    def set_aug_probs(
        self,
        *args: Any,
        monotonic_tsp_prob: float | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs["temporal_stride_prob"] = 0.0
        super().set_aug_probs(*args, **kwargs)
        if monotonic_tsp_prob is not None:
            with self._aug_lock:
                self._monotonic_tsp_prob = float(max(0.0, min(1.0, float(monotonic_tsp_prob))))

    def get_aug_probs(self) -> dict[str, float]:
        snap = super().get_aug_probs()
        with self._aug_lock:
            snap["monotonic_tsp_prob"] = float(self._monotonic_tsp_prob)
        return snap

    def _build_gpu_batch_async(self, *, block: bool = True) -> tuple[Any, torch.cuda.Event] | None:
        from second_opt.vos.data import (
            VOSBatch,
            _apply_prompt_morph_jitter,
            _apply_prompt_part_drop,
            unpack_bitmasks_torch,
        )

        assert self._copy_stream is not None
        if block:
            item = self._ready_q.get()
        else:
            try:
                item = self._ready_q.get_nowait()
            except queue.Empty:
                return None
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = self._slots[item]
        w = self.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw = self._snapshot_aug_state()[:5]
        with self._aug_lock:
            cur_mtsp = float(self._monotonic_tsp_prob)

        with torch.cuda.stream(self._copy_stream):
            rgb_g = slot.rgb.to(self.device, non_blocking=True)
            masks_p_g = slot.masks_p.to(self.device, non_blocking=True)
            valid_g = slot.valid.to(self.device, non_blocking=True) > 0
            ignore_p_g = slot.ignore_p.to(self.device, non_blocking=True) if has_ignore else None
            distractor_p_g = (
                slot.distractor_p.to(self.device, non_blocking=True)
                if (has_distractor and slot.distractor_p is not None)
                else None
            )
            weights_g = slot.weights.to(self.device, non_blocking=True)
            ds_ids_g = slot.ds_ids.to(self.device, non_blocking=True)
            copy_ev = self._copy_stream.record_event()
            slot.copy_done_event = copy_ev
            self._free_q.put(item)

            masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
            ignore_bool = unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
            distractor_bool = (
                unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
            )
            frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment_r14(
                rgb_g,
                masks_f32,
                valid_g,
                ignore_bool,
                training=self.training and self.augment,
                dtype=self.dtype,
                target_hw=target_hw,
                distractor_bool=distractor_bool,
                return_distractor=True,
                **aug_kw,
            )
            if self.training and self.augment and cur_mtsp > 0.0:
                frames, masks_out, valid_out, ignore_out, distractor_out = apply_monotonic_long_span_tsp(
                    frames,
                    masks_out,
                    valid_out,
                    ignore_out,
                    distractor_out,
                    prob=cur_mtsp,
                )
            prompt_mask = masks_out[:, 0]
            if self.training and self.augment:
                if pj_prob > 0.0:
                    prompt_mask = _apply_prompt_morph_jitter(prompt_mask, prob=pj_prob, max_radius=pj_rad)
                if ppd_prob > 0.0:
                    prompt_mask = _apply_prompt_part_drop(prompt_mask, prob=ppd_prob)
            present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
            ready_ev = self._copy_stream.record_event()

        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt_mask,
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=weights_g,
            dataset_ids=ds_ids_g,
            is_pad=None,
            distractor_mask=distractor_out,
        )
        return batch, ready_ev


class Gen9AveragerTracker:
    """Gen 9 Narrow Power-EMA (`0.015, 0.030, 0.060` @ `k=2`) + Tri-SWA (`85/90/95`) + `0.5*EMA+0.5*SWA_95` blend!

    Drop-in compatible with `evaluate_full_dual_val` (`active_tags()`, `swap_in_tag(tag)`, `update(step)`),
    with bit-exact `0.0` restoration of live model parameters on context exit!
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        total_steps: int,
        ema_sigmas: Sequence[float] = (0.015, 0.030, 0.060),
        ema_update_every: int = 2,
        swa_fracs: Sequence[float] = (0.85, 0.90, 0.95),
        sharding: Any = None,
        swa_dtype: torch.dtype = torch.bfloat16,
        blend_ema_sigma: float = 0.030,
    ) -> None:
        self.model = model
        self.total_steps = max(1, int(total_steps))
        self.ema_sigmas = [float(s) for s in ema_sigmas]
        self.swa_fracs = [float(f) for f in swa_fracs]
        self.blend_ema_sigma = float(blend_ema_sigma)
        self.blend_tag = f"blend_ema{self.blend_ema_sigma:.3f}_swa95"

        self.ema = ShardedPowerModelEMA(
            model,
            self.ema_sigmas,
            update_every=max(1, int(ema_update_every)),
            sharding=sharding,
            shard_ema=True,
        )
        self._ema_updates: int = 0
        self.swas: dict[str, LateTailSWA] = {}
        for frac in self.swa_fracs:
            tag = f"swa_{int(round(frac * 100.0))}"
            self.swas[tag] = LateTailSWA(
                model,
                total_steps=self.total_steps,
                start_frac=frac,
                dtype=swa_dtype,
                use_stochastic_rounding=(swa_dtype == torch.bfloat16),
                update_every=1,
                sharding=sharding,
                shard_swa=True,
            )

    @torch.no_grad()
    def update(self, step: int) -> None:
        st = int(step)
        self.ema.update(st)
        self._ema_updates += 1
        for swa in self.swas.values():
            swa.update(st)

    def _invalidate_caches(self) -> None:
        fn = getattr(self.model, "invalidate_eval_filter_cache", None)
        if callable(fn):
            fn()

    def active_tags(self) -> list[str]:
        """Return active shadow tags (`live` is evaluated directly by `evaluate_full_dual_val`)."""
        tags: list[str] = []
        if self._ema_updates > 0:
            for s in self.ema_sigmas:
                tags.append(f"ema_{s:.3f}")
        for k, swa in self.swas.items():
            if swa.n_avg > 0:
                tags.append(k)
        # Expose zero-cost weight-space 0.5*EMA + 0.5*SWA_95 blend when both are populated!
        if (
            self._ema_updates > 0
            and "swa_95" in self.swas
            and self.swas["swa_95"].n_avg > 0
            and any(abs(s - self.blend_ema_sigma) < 1e-6 for s in self.ema_sigmas)
        ):
            tags.append(self.blend_tag)
        return tags

    @contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        if tag == "live":
            yield True
            return
        if tag.startswith("ema_"):
            try:
                sigma = float(tag[len("ema_") :])
            except ValueError:
                yield False
                return
            match_s = next((s for s in self.ema_sigmas if abs(s - sigma) < 1e-6), None)
            if match_s is None or self._ema_updates <= 0:
                yield False
                return
            with self.ema.swap_in(match_s):
                self._invalidate_caches()
                try:
                    yield True
                finally:
                    self._invalidate_caches()
            return
        if tag in self.swas:
            swa = self.swas[tag]
            if swa.n_avg <= 0:
                yield False
                return
            ok = swa.swap_in()
            try:
                if ok:
                    self._invalidate_caches()
                yield ok
            finally:
                if ok:
                    swa.swap_out()
                    self._invalidate_caches()
            return
        if tag == self.blend_tag:
            match_s = next((s for s in self.ema_sigmas if abs(s - self.blend_ema_sigma) < 1e-6), None)
            swa95 = self.swas.get("swa_95")
            if match_s is None or swa95 is None or self._ema_updates <= 0 or swa95.n_avg <= 0:
                yield False
                return
            # Exact 0.5 * theta_ema + 0.5 * theta_swa95 weight-space blend with 0.0-diff live weight restoration!
            params = list(self.model.parameters())
            live_backup = [p.detach().clone() for p in params]
            swa_swapped = False
            try:
                with self.ema.swap_in(match_s):
                    ema_vals = [p.detach().clone() for p in params]
                swa_swapped = bool(swa95.swap_in())
                if not swa_swapped:
                    yield False
                    return
                with torch.no_grad():
                    for p, e_t in zip(params, ema_vals):
                        p.copy_((0.5 * p.float() + 0.5 * e_t.float()).to(dtype=p.dtype))
                del ema_vals
                self._invalidate_caches()
                yield True
            finally:
                if swa_swapped:
                    swa95.swap_out()
                with torch.no_grad():
                    for p, b_t in zip(params, live_backup):
                        p.copy_(b_t)
                del live_backup
                self._invalidate_caches()
            return
        yield False

    def get_summary(self) -> dict[str, Any]:
        return {
            "ema_sigmas": list(self.ema_sigmas),
            "ema_num_updates": int(self._ema_updates),
            "swa_counts": {k: int(v.n_avg) for k, v in self.swas.items()},
            "blend_tag": self.blend_tag,
            "active_tags": self.active_tags(),
        }


# ---------------------------------------------------------------------------
# 2. Gen 9 `Eval-v3`: Clamped Confidence-Weighted Logit TTA, Chunk-1 Share,
#    `2xB` Batched TTA, `ROI-Guard 4`, & Strictly-Causal `512^2 + 640^2` TTA
# ---------------------------------------------------------------------------


def combine_binary_hflip_tta_v3(
    logits_orig: torch.Tensor,
    logits_flip_raw: torch.Tensor,
    *,
    occ_orig: torch.Tensor | None = None,
    occ_flip: torch.Tensor | None = None,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
    spatial_unflip: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gen 9 `Eval-v3` strictly-causal per-frame H-Flip TTA combiner (`§3.2` #2).

    Modes:
      - `"prob_avg"`: bit-exact delegation to R14 `combine_binary_hflip_tta` (`0.0` ULP parity!).
      - `"clamped_logit"`: `0.5 * (clamp(z1, -C, C) + clamp(unflip(z2), -C, C))`.
      - `"conf_weighted_logit"` (`C=5.0, beta=2.0`): per-frame causal confidence
        `c_i = occ_p_i * peak_p_i` (`peak_p_i = max_hw sigmoid(z_i)` via `.flatten(-2).max(dim=-1).values`,
        Blackwell-safe!), `w1, w2 = softmax([beta*c1, beta*c2])`,
        `z_tta = w1 * clamp(z1, -C, C) + w2 * clamp(unflip(z2), -C, C)`.
        Strictly causal per frame `t`, preserves outlier immunity AND cures arithmetic-mean
        dilution on crowded/occluded domains (`mosev2`, `synth100`)!
    """
    mode = str(fusion_mode).strip().lower()
    if mode == "prob_avg":
        return combine_binary_hflip_tta(
            logits_orig, logits_flip_raw, spatial_unflip=spatial_unflip, eps=eps
        )

    c = float(clamp_c)
    z1 = logits_orig.float().clamp(min=-c, max=c)
    z2 = (
        torch.flip(logits_flip_raw, dims=(-1,)).float()
        if spatial_unflip
        else logits_flip_raw.float()
    ).clamp(min=-c, max=c)

    if mode == "clamped_logit":
        return 0.5 * (z1 + z2)
    if mode != "conf_weighted_logit":
        raise ValueError(
            f"Unknown fusion_mode={fusion_mode!r}; expected 'prob_avg', 'clamped_logit', or 'conf_weighted_logit'"
        )

    # Strictly per-frame causal confidence (zero future peeking, Blackwell-safe max!)
    if z1.ndim >= 4:
        # Spatial mask logits: (B, T, 1, H, W) or (B, 1, H, W)
        p1_peak = torch.sigmoid(z1).flatten(-2).max(dim=-1).values  # (..., 1)
        p2_peak = torch.sigmoid(z2).flatten(-2).max(dim=-1).values
        if occ_orig is not None and occ_flip is not None:
            o1_p = torch.sigmoid(occ_orig.float())
            o2_p = torch.sigmoid(occ_flip.float())
            while o1_p.ndim < p1_peak.ndim:
                o1_p = o1_p.unsqueeze(-1)
                o2_p = o2_p.unsqueeze(-1)
            c1 = o1_p * p1_peak
            c2 = o2_p * p2_peak
        else:
            c1 = p1_peak
            c2 = p2_peak
        w_pair = torch.softmax(torch.stack([float(beta) * c1, float(beta) * c2], dim=-1), dim=-1)
        w1 = w_pair[..., 0].unsqueeze(-1).unsqueeze(-1)
        w2 = w_pair[..., 1].unsqueeze(-1).unsqueeze(-1)
        # Align singleton dims if ndim differs
        while w1.ndim > z1.ndim:
            w1 = w1.squeeze(-3)
            w2 = w2.squeeze(-3)
        return w1 * z1 + w2 * z2

    # Scalar occ logits (B, T, 1): symmetric clamped-logit average (equivalently beta-weighted by |z|)
    return 0.5 * (z1 + z2)


def _eval_forward_v3(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = False,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
    batch_2x_max_k: int = 8,
    orig_cached_pair: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run forward with optional `2xB` batched H-Flip TTA (`K <= 8`) or Chunk-1 orig cache reuse!

    Returns `(z_out, o_out, z_orig, z_flip_unflipped)` so downstream `ROI-Guard 4` can measure
    per-frame H-Flip agreement IoU with ZERO extra forward passes!
    """
    if not tta_hflip:
        if orig_cached_pair is not None:
            z1, o1 = orig_cached_pair
            return z1, o1, z1, None
        with amp_ctx_factory():
            out1 = eval_model(frames, prompt, return_aux=False)
        z1 = out1["mask_logits"]
        o1 = out1.get("occ_logits")
        return z1, o1, z1, None

    bsz = int(frames.shape[0])
    if orig_cached_pair is not None:
        # Chunk-1 cache share (`§3.2` #1): reuse unflipped Pass-1 result, run ONLY flipped pass!
        z1, o1 = orig_cached_pair
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
        with amp_ctx_factory():
            out2 = eval_model(frames_f, prompt_f, return_aux=False)
        z2 = out2["mask_logits"]
        o2 = out2.get("occ_logits")
        del frames_f, prompt_f, out2
    elif bsz <= int(batch_2x_max_k):
        # `2xB` batched TTA (`§3.2` #1): 1 launch instead of 2!
        fr_cat = torch.cat([frames, torch.flip(frames, dims=(-1,))], dim=0).contiguous()
        pm_cat = torch.cat([prompt, torch.flip(prompt, dims=(-1,))], dim=0).contiguous()
        with amp_ctx_factory():
            out_cat = eval_model(fr_cat, pm_cat, return_aux=False)
        z_cat = out_cat["mask_logits"]
        o_cat = out_cat.get("occ_logits")
        z1, z2 = z_cat[:bsz], z_cat[bsz:]
        if o_cat is not None:
            o1, o2 = o_cat[:bsz], o_cat[bsz:]
        else:
            o1, o2 = None, None
        del fr_cat, pm_cat, out_cat
    else:
        with amp_ctx_factory():
            out1 = eval_model(frames, prompt, return_aux=False)
        z1 = out1["mask_logits"]
        o1 = out1.get("occ_logits")
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
        with amp_ctx_factory():
            out2 = eval_model(frames_f, prompt_f, return_aux=False)
        z2 = out2["mask_logits"]
        o2 = out2.get("occ_logits")
        del frames_f, prompt_f, out1, out2

    z2_unflip = torch.flip(z2, dims=(-1,))
    z_tta = combine_binary_hflip_tta_v3(
        z1,
        z2,
        occ_orig=o1,
        occ_flip=o2,
        fusion_mode=fusion_mode,
        clamp_c=clamp_c,
        beta=beta,
        spatial_unflip=True,
    ).to(dtype=z1.dtype)
    o_tta = (
        combine_binary_hflip_tta_v3(
            o1,
            o2,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
            spatial_unflip=False,
        ).to(dtype=o1.dtype)
        if (o1 is not None and o2 is not None)
        else o1
    )
    return z_tta, o_tta, z1, z2_unflip


@torch.inference_mode()
def _eval_roi_zoom_batch_v3(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    area_thresh: float = 0.005,
    ultra_area_thresh: float = 0.0020,
    crop_size_tiny: int = 256,
    crop_size_ultra: int = 192,
    blend_alpha: float = 0.85,
    feather_px: int = 8,
    border_reject_frac: float = 0.35,
    tta_hflip: bool = True,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
    enable_roi_guard4: bool = True,
    guard4_iou_thresh: float = 0.20,
    orig_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    tta_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[Any, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int]]:
    """Causal chunked ROI-Zoom-v3 with Chunk-1 orig cache sharing (`§3.2` #1) & `ROI-Guard 4` (`§3.2` #3)."""
    from second_opt.vos.train_vos import (
        _compute_roi_crop_box,
        _make_cosine_feather_2d,
        _mask_bbox_and_center,
        _upsample_prompt_crop,
    )

    B, T, _, H, W = frames.shape
    stats = {"orig_c1_shared_hits": 0, "guard4_damped_frames": 0, "pasted_frames": 0}
    if T <= 1 or B == 0:
        return base_mask_logits, base_occ_logits, stats

    prompt_4d = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
    p0_bool = prompt_4d[:, 0] > 0.5
    area_frac = p0_bool.float().mean(dim=(-2, -1))
    active_mask = (area_frac > 0.0) & (area_frac < float(area_thresh))
    active_indices = [int(i) for i in active_mask.nonzero(as_tuple=False).flatten().cpu().tolist()]
    if not active_indices:
        return base_mask_logits, base_occ_logits, stats

    out_logits = base_mask_logits.clone()
    out_occ = base_occ_logits.clone() if base_occ_logits is not None else None
    t_split = min(3, T - 1)

    def _occ_prob_scalar(occ_t: torch.Tensor | None, b_idx: int, t_idx: int) -> float:
        if occ_t is None:
            return 1.0
        return float(torch.sigmoid(occ_t[b_idx, t_idx].float().reshape(())).item())

    def _paste_roi_frame_v3(
        b_idx: int,
        t_idx: int,
        box: tuple[int, int, int, int],
        roi_logits_11hw: torch.Tensor,
        roi_occ_logit: float | None,
        *,
        alpha_override: float | None = None,
        orig_crop_11hw: torch.Tensor | None = None,
        flip_crop_11hw: torch.Tensor | None = None,
    ) -> bool:
        y0, y1, x0, x1 = box
        sh, sw = y1 - y0, x1 - x0
        roi_crop = F.interpolate(
            roi_logits_11hw.float(), size=(sh, sw), mode="bilinear", align_corners=False
        )[0, 0]
        roi_bin = roi_crop > 0.0
        roi_area = float(roi_bin.sum().item())

        # Guard 1: reject interior-border saturation
        if roi_area > 0.0:
            bw_strip = min(2, sh, sw)
            bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
            if y0 > 0:
                bmask[:bw_strip, :] = True
            if y1 < H:
                bmask[sh - bw_strip :, :] = True
            if x0 > 0:
                bmask[:, :bw_strip] = True
            if x1 < W:
                bmask[:, sw - bw_strip :] = True
            if bool(bmask.any().item()):
                if (float((roi_bin & bmask).sum().item()) / roi_area) > float(border_reject_frac):
                    return False

        # Guard 2: reject when Pass-1 confidently tracks object outside ROI box
        base_bin = base_mask_logits[b_idx, t_idx, 0] > 0.0
        base_total = float(base_bin.sum().item())
        base_inside = float(base_bin[y0:y1, x0:x1].sum().item())
        if base_total >= 16.0 and (base_inside / base_total) < 0.25:
            return False

        # Guard 3: false-occlusion guard
        base_occ_p = _occ_prob_scalar(base_occ_logits, b_idx, t_idx)
        if base_occ_p >= 0.65 and base_inside >= 4.0 and roi_area == 0.0:
            return False

        eff_alpha = float(blend_alpha if alpha_override is None else alpha_override)

        # Guard 4 (`Eval-v3` §3.2 #3): H-Flip self-consistency crop damping!
        if enable_roi_guard4 and tta_hflip and orig_crop_11hw is not None and flip_crop_11hw is not None:
            o_bin = orig_crop_11hw[0, 0] > 0.0
            f_bin = flip_crop_11hw[0, 0] > 0.0
            union = float((o_bin | f_bin).sum().item())
            if union > 0.0:
                inter = float((o_bin & f_bin).sum().item())
                if (inter / union) < float(guard4_iou_thresh):
                    eff_alpha = 0.5 * eff_alpha
                    stats["guard4_damped_frames"] += 1

        w2d = _make_cosine_feather_2d(y0, y1, x0, x1, H, W, feather_px, frames.device)
        eff_w = eff_alpha * w2d
        base_crop = base_mask_logits[b_idx, t_idx, 0, y0:y1, x0:x1].float()
        out_logits[b_idx, t_idx, 0, y0:y1, x0:x1] = ((1.0 - eff_w) * base_crop + eff_w * roi_crop).to(
            dtype=out_logits.dtype
        )
        if out_occ is not None and roi_occ_logit is not None and base_occ_logits is not None:
            w_occ = 0.5 * eff_alpha
            b_occ_f = base_occ_logits[b_idx, t_idx].float()
            out_occ[b_idx, t_idx] = ((1.0 - w_occ) * b_occ_f + w_occ * float(roi_occ_logit)).to(
                dtype=out_occ.dtype
            )
        stats["pasted_frames"] += 1
        return True

    # ---- Chunk 1: frames [0..t_split], strictly t=0 prompt box, sharing orig_c1_cache! ----
    c1_boxes: dict[int, tuple[int, int, int, int]] = {}
    c1_base_s: dict[int, int] = {}
    c1_alpha: dict[int, float] = {}
    c1_valid_b: list[int] = []
    # Each entry: (z_tta, o_tta, z_orig, z_flip_unflip)
    c1_res: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}

    miss_shared_fr, miss_shared_pm, miss_shared_b, miss_shared_orig = [], [], [], []
    miss_fresh_fr, miss_fresh_pm, miss_fresh_b = [], [], []

    for b in active_indices:
        bb = _mask_bbox_and_center(p0_bool[b])
        if bb is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb
        af = float(area_frac[b].item())
        if af < float(ultra_area_thresh):
            base_s, alpha_b = int(crop_size_ultra), 0.85
        elif af < 0.0050:
            base_s, alpha_b = int(crop_size_tiny), 0.85
        elif af < 0.0100:
            base_s, alpha_b = 320, 0.70
        else:
            base_s, alpha_b = 352, 0.60
        box1 = _compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        y0, y1, x0, x1 = box1
        c1_boxes[b] = box1
        c1_base_s[b] = base_s
        c1_alpha[b] = alpha_b
        c1_valid_b.append(b)

        ckey = (b, box1)
        if tta_c1_cache is not None and ckey in tta_c1_cache:
            c1_res[b] = tta_c1_cache[ckey]
            continue

        fr_up = F.interpolate(
            frames[b, : t_split + 1, :, y0:y1, x0:x1].float(), size=(H, W), mode="bilinear", align_corners=False
        ).to(dtype=frames.dtype)
        pm_up = _upsample_prompt_crop(prompt_4d[b : b + 1, :, y0:y1, x0:x1], (H, W)).to(dtype=frames.dtype)

        if tta_hflip and orig_c1_cache is not None and ckey in orig_c1_cache:
            # Share unflipped Pass-1 Chunk-1 result — skip 50% of Chunk-1 TTA compute!
            miss_shared_fr.append(fr_up)
            miss_shared_pm.append(pm_up)
            miss_shared_b.append(b)
            miss_shared_orig.append(orig_c1_cache[ckey])
            stats["orig_c1_shared_hits"] += 1
        else:
            miss_fresh_fr.append(fr_up)
            miss_fresh_pm.append(pm_up)
            miss_fresh_b.append(b)

    if miss_shared_b:
        fr_s = torch.stack(miss_shared_fr, dim=0).contiguous()
        pm_s = torch.stack(miss_shared_pm, dim=0).contiguous()
        z1_s = torch.stack([p[0] for p in miss_shared_orig], dim=0)
        o1_s = (
            torch.stack([p[1] for p in miss_shared_orig], dim=0)
            if all(p[1] is not None for p in miss_shared_orig)
            else None
        )
        z_out_s, o_out_s, z1_ret_s, z2u_s = _eval_forward_v3(
            eval_model,
            fr_s,
            pm_s,
            amp_ctx_factory,
            tta_hflip=True,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
            orig_cached_pair=(z1_s, o1_s),
        )
        for k_i, b in enumerate(miss_shared_b):
            entry = (
                z_out_s[k_i].detach(),
                o_out_s[k_i].detach() if o_out_s is not None else None,
                z1_ret_s[k_i].detach() if z1_ret_s is not None else None,
                z2u_s[k_i].detach() if z2u_s is not None else None,
            )
            c1_res[b] = entry
            if tta_c1_cache is not None:
                tta_c1_cache[(b, c1_boxes[b])] = entry

    if miss_fresh_b:
        fr_f = torch.stack(miss_fresh_fr, dim=0).contiguous()
        pm_f = torch.stack(miss_fresh_pm, dim=0).contiguous()
        z_out_f, o_out_f, z1_ret_f, z2u_f = _eval_forward_v3(
            eval_model,
            fr_f,
            pm_f,
            amp_ctx_factory,
            tta_hflip=tta_hflip,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
        )
        for k_i, b in enumerate(miss_fresh_b):
            entry = (
                z_out_f[k_i].detach(),
                o_out_f[k_i].detach() if o_out_f is not None else None,
                z1_ret_f[k_i].detach() if z1_ret_f is not None else None,
                z2u_f[k_i].detach() if z2u_f is not None else None,
            )
            c1_res[b] = entry
            if tta_c1_cache is not None:
                tta_c1_cache[(b, c1_boxes[b])] = entry

    # Paste Chunk 1 & pick Chunk-2 anchor strictly causally from frames [0..t_split] (exact v2 parity!)
    c2_fr_list, c2_pm_list, c2_b_list, c2_boxes = [], [], [], {}
    for b in c1_valid_b:
        bz, bo, bz1, bz2u = c1_res[b]
        for t in range(1, t_split + 1):
            roi_occ_v = float(bo[t].float().reshape(()).item()) if bo is not None else None
            _paste_roi_frame_v3(
                b,
                t,
                c1_boxes[b],
                bz[t : t + 1],
                roi_occ_v,
                alpha_override=c1_alpha[b],
                orig_crop_11hw=(bz1[t : t + 1] if bz1 is not None else None),
                flip_crop_11hw=(bz2u[t : t + 1] if bz2u is not None else None),
            )
        if t_split >= T - 1:
            continue
        # Strictly causal ROI-Zoom-v2 Chunk-2 anchor from [1..t_split] (Blackwell-safe max!)
        src_logits = out_logits
        src_occ = out_occ if out_occ is not None else base_occ_logits
        anchor_t = 0
        anchor_bb: tuple[int, int, int, int, float, float] | None = None
        best_sc = -1.0
        for cand_t in range(1, t_split + 1):
            occ_p = _occ_prob_scalar(src_occ, b, cand_t)
            if occ_p < 0.70:
                continue
            pm_c = torch.sigmoid(src_logits[b, cand_t, 0].float())
            fg_c = pm_c >= 0.5
            area_c = float(fg_c.sum().item())
            if area_c < 8.0:
                continue
            fg_conf_c = float((pm_c * fg_c.float()).sum().item()) / area_c
            if fg_conf_c < 0.65:
                continue
            peak_c = float(pm_c.reshape(-1).max().item())
            sc_c = occ_p * peak_c
            if sc_c > best_sc:
                cand_bb = _mask_bbox_and_center(fg_c)
                if cand_bb is not None:
                    best_sc = sc_c
                    anchor_t = cand_t
                    anchor_bb = cand_bb

        if anchor_bb is not None:
            ay0, ay1, ax0, ax1, acy, acx = anchor_bb
            box2 = _compute_roi_crop_box(acy, acx, ay1 - ay0 + 1, ax1 - ax0 + 1, c1_base_s[b], H, W)
        else:
            # Occluded across Chunk 1: fall back cleanly to t=0 GT prompt with 1.25x expanded c1_box!
            cy0_1, cy1_1, cx0_1, cx1_1 = c1_boxes[b]
            c_y = 0.5 * float(cy0_1 + cy1_1)
            c_x = 0.5 * float(cx0_1 + cx1_1)
            exp_s = min(min(int(H), int(W)), int(math.ceil((1.25 * float(cy1_1 - cy0_1)) / 16.0) * 16))
            box2 = _compute_roi_crop_box(c_y, c_x, 1, 1, exp_s, H, W)

        y0, y1, x0, x1 = box2
        c2_boxes[b] = box2
        p0_tot = float(p0_bool[b].sum().item())
        p0_in = float(p0_bool[b, y0:y1, x0:x1].sum().item())
        if anchor_t == 0 or (p0_in >= 1.0 and p0_in >= 0.90 * p0_tot):
            anc_fr = frames[b, 0:1, :, y0:y1, x0:x1]
            anc_pm = prompt_4d[b : b + 1, :, y0:y1, x0:x1]
        else:
            anc_fr = frames[b, anchor_t : anchor_t + 1, :, y0:y1, x0:x1]
            anc_pm = (src_logits[b : b + 1, anchor_t, :, y0:y1, x0:x1] > 0.0).to(dtype=frames.dtype)

        seq_crop = torch.cat([anc_fr, frames[b, t_split + 1 :, :, y0:y1, x0:x1]], dim=0)
        fr_c2_b = F.interpolate(
            seq_crop.float(), size=(H, W), mode="bilinear", align_corners=False
        ).to(dtype=frames.dtype)
        pm_c2_b = _upsample_prompt_crop(anc_pm, (H, W)).to(dtype=frames.dtype)
        c2_fr_list.append(fr_c2_b)
        c2_pm_list.append(pm_c2_b)
        c2_b_list.append(b)

    if c2_b_list:
        fr_c2 = torch.stack(c2_fr_list, dim=0).contiguous()
        pm_c2 = torch.stack(c2_pm_list, dim=0).contiguous()
        z_c2, o_c2, z1_c2, z2u_c2 = _eval_forward_v3(
            eval_model,
            fr_c2,
            pm_c2,
            amp_ctx_factory,
            tta_hflip=tta_hflip,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
        )
        for k_i, b in enumerate(c2_b_list):
            for offset, t in enumerate(range(t_split + 1, T), start=1):
                roi_occ_v = float(o_c2[k_i, offset].float().reshape(()).item()) if o_c2 is not None else None
                _paste_roi_frame_v3(
                    b,
                    t,
                    c2_boxes[b],
                    z_c2[k_i, offset : offset + 1],
                    roi_occ_v,
                    alpha_override=c1_alpha[b],
                    orig_crop_11hw=(z1_c2[k_i, offset : offset + 1] if z1_c2 is not None else None),
                    flip_crop_11hw=(z2u_c2[k_i, offset : offset + 1] if z2u_c2 is not None else None),
                )

    return out_logits, out_occ, stats


def _round_mult16(val: float, min_val: int = 64) -> int:
    return max(int(min_val), int(round(val / 16.0)) * 16)


@torch.inference_mode()
def eval_multiscale_512_640_tta(
    raw_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    z_512_tta: torch.Tensor,
    o_512_tta: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    scale_factor: float = 1.25,
    w512: float = 0.35,
    w640: float = 0.65,
    fusion_mode: str = "conf_weighted_logit",
    clamp_c: float = 5.0,
    beta: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Strictly-causal multi-scale `512^2 + 640^2` (`1.25x`, exact `40x40` for `512^2`) H-Flip TTA (`§3.2` #4).

    Requires `patch_siren_640_coord_step(raw_model)` so `HyenaND3D` extrapolates cleanly past `32x32`
    with `0.0000` spatial lag shift.
    """
    B, T, C, H, W = frames.shape
    H_hi = _round_mult16(float(H) * float(scale_factor))
    W_hi = _round_mult16(float(W) * float(scale_factor))
    fr_hi = F.interpolate(
        frames.reshape(B * T, C, H, W).float(),
        size=(H_hi, W_hi),
        mode="bilinear",
        align_corners=False,
    ).to(dtype=frames.dtype).view(B, T, C, H_hi, W_hi)
    pm_4d = prompt.unsqueeze(1) if prompt.ndim == 3 else prompt
    pm_hi_f = F.interpolate(pm_4d.float(), size=(H_hi, W_hi), mode="bilinear", align_corners=False)
    pm_hi = (pm_hi_f >= 0.5).to(dtype=prompt.dtype)
    # Rescue tiny 1-px prompts if bilinear drops them
    lost = (pm_4d.flatten(-2).sum(dim=-1) > 0.5) & (pm_hi.flatten(-2).sum(dim=-1) < 0.5)
    if bool(lost.any().item()):
        pm_nn = (F.interpolate(pm_4d.float(), size=(H_hi, W_hi), mode="nearest") >= 0.5).to(dtype=prompt.dtype)
        pm_hi = torch.where(lost.view(B, 1, 1, 1), pm_nn, pm_hi)
    if prompt.ndim == 3:
        pm_hi = pm_hi[:, 0]

    # Guard upstream `hyena_nd.py:2917` Triton gridZ = B_eff * T * D <= 65535 hardware limit at 640^2 (`40x40`, N_fft=128)!
    d_model = int(getattr(getattr(raw_model, "config", None), "d_model", 2048))
    max_b_fwd = max(1, 65535 // max(1, T * d_model))  # 3 for D=2048, T=8 -> gridZ=49152 <= 65535!
    max_b_2x = max_b_fwd // 2  # 1 -> 2x1=2 (gridZ=32768); for chunk_b=3 runs 2 forwards/3 clips (1.5x faster!)
    if B <= max_b_fwd:
        z_hi_tta, o_hi_tta, _, _ = _eval_forward_v3(
            raw_model,
            fr_hi,
            pm_hi,
            amp_ctx_factory,
            tta_hflip=True,
            fusion_mode=fusion_mode,
            clamp_c=clamp_c,
            beta=beta,
            batch_2x_max_k=max_b_2x,
        )
    else:
        z_chunks: list[torch.Tensor] = []
        o_chunks: list[torch.Tensor] = []
        all_o = True
        for s_idx in range(0, B, max_b_fwd):
            e_idx = min(B, s_idx + max_b_fwd)
            zc, oc, _, _ = _eval_forward_v3(
                raw_model,
                fr_hi[s_idx:e_idx].contiguous(),
                pm_hi[s_idx:e_idx].contiguous(),
                amp_ctx_factory,
                tta_hflip=True,
                fusion_mode=fusion_mode,
                clamp_c=clamp_c,
                beta=beta,
                batch_2x_max_k=max_b_2x,
            )
            z_chunks.append(zc)
            if oc is not None:
                o_chunks.append(oc)
            else:
                all_o = False
        z_hi_tta = torch.cat(z_chunks, dim=0)
        o_hi_tta = torch.cat(o_chunks, dim=0) if (all_o and o_chunks) else None
    z_hi_down = F.interpolate(
        z_hi_tta.reshape(B * T, 1, H_hi, W_hi).float(),
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    ).view(B, T, 1, H, W)
    z_ms = (float(w512) * z_512_tta.float() + float(w640) * z_hi_down).to(dtype=z_512_tta.dtype)
    if o_512_tta is not None and o_hi_tta is not None:
        o_ms = (float(w512) * o_512_tta.float() + float(w640) * o_hi_tta.float()).to(dtype=o_512_tta.dtype)
    else:
        o_ms = o_512_tta
    return z_ms, o_ms


def compute_causal_adj_frame_continuity(
    frames: torch.Tensor,
    *,
    c_lo: float = 0.55,
    c_hi: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`B4.2` strictly-causal adjacent-frame appearance continuity `u(b, t) in [0, 1]` (`t = 1..T-1`).

    Uses ONLY frames `(t-1, t)` (zero future peeking, `<0.05 ms` on GPU, exposure-invariant mean-centered cosine!).
    Returns `(u [B, T-1], c_adj [B, T-1])`.
    """
    B, T, C, H, W = frames.shape
    if T <= 1:
        z = frames.new_zeros((B, 0), dtype=torch.float32)
        return z, z
    f_flat = frames.reshape(B * T, C, H, W).float()
    if H == 512 and W == 512:
        f_ds = F.avg_pool2d(f_flat, kernel_size=32, stride=32)
    else:
        f_ds = F.adaptive_avg_pool2d(f_flat, (min(16, H), min(16, W)))
    v = f_ds.view(B, T, -1)
    v = v - v.mean(dim=-1, keepdim=True)
    v = F.normalize(v, p=2.0, dim=-1, eps=1e-6)
    c_adj = (v[:, 1:] * v[:, :-1]).sum(dim=-1).clamp(-1.0, 1.0)  # (B, T-1)
    u = ((c_adj - float(c_lo)) / max(1e-6, float(c_hi) - float(c_lo))).clamp(0.0, 1.0)
    return u, c_adj


def apply_causal_hmm_bayes_v2(
    frames: torch.Tensor,
    mask_logits: torch.Tensor,
    occ_logits: torch.Tensor | None,
    *,
    threshold: float = 0.5,
    gamma: float = 0.75,
    c_lo: float = 0.55,
    c_hi: float = 0.90,
    peak_topk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`B4.2` Strictly-Causal Correlation-Adaptive Forward-Filter `HMM-Bayes-v2` + Dual-Evidence Empty Gate.

    Exact math from `b300_400m_scratch/docs/gen9_eval_v3_sav_breakthrough.md` §2.1:
      - Zero future lookahead (Forward-Only HMM filter `P(s_t=1 | z_{0:t})`, NO backward pass!).
      - Across `2.5s` `SA-V` cuts (`u -> 0`): `stay_vis = stay_abs = 0.50` -> zero `t=0` pin bleed!
      - On smooth `Custom`/`DAVIS` (`u -> 1`): `stay_vis = 0.88, stay_abs = 0.75` -> full anti-flicker protection!
      - Dual-Evidence Empty Gate: hard-zeros hallucinated absent `SA-V` blobs (`p_hmm < tau_hard(u)` OR
        `p_hmm < 0.58 & p_peak < 0.82`) while preserving confident visible `LVOS_v2` targets!

    Returns `(pred_bool [B, T-1, H, W], p_hmm_t1 [B, T-1] | None)`.
    """
    B, T, _, H, W = mask_logits.shape
    if T <= 1:
        return mask_logits.new_zeros((B, 0, H, W), dtype=torch.bool), None
    p_mask = torch.sigmoid(mask_logits[:, 1:, 0].float())  # (B, T-1, H, W)
    if occ_logits is None:
        return p_mask > float(threshold), None

    u, _ = compute_causal_adj_frame_continuity(frames, c_lo=c_lo, c_hi=c_hi)  # (B, T-1)
    o_f = (occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits).float()  # (B, T)

    # Strictly-causal forward-only HMM recursion (t=0 pinned visible: a1=0, a0=-1e9)
    a0 = torch.full((B,), -1e9, device=o_f.device, dtype=torch.float32)
    a1 = torch.zeros((B,), device=o_f.device, dtype=torch.float32)
    p_hmm_steps: list[torch.Tensor] = []
    for t in range(1, T):
        u_t = u[:, t - 1]
        sv = (0.50 + 0.38 * u_t).clamp(1e-5, 1.0 - 1e-5)
        sa = (0.50 + 0.25 * u_t).clamp(1e-5, 1.0 - 1e-5)
        log_sv = torch.log(sv)
        log_1m_sv = torch.log(1.0 - sv)
        log_sa = torch.log(sa)
        log_1m_sa = torch.log(1.0 - sa)
        z_t = o_f[:, t]
        a0_next = torch.logaddexp(a0 + log_sa, a1 + log_1m_sv) + F.logsigmoid(-z_t)
        a1_next = torch.logaddexp(a0 + log_1m_sa, a1 + log_sv) + F.logsigmoid(z_t)
        # Re-normalize log-posteriors every step for float32 numerical precision over long T
        log_z = torch.logaddexp(a0_next, a1_next)
        a0 = a0_next - log_z
        a1 = a1_next - log_z
        p_hmm_steps.append(torch.exp(a1).clamp(0.0, 1.0))

    p_hmm_t1 = torch.stack(p_hmm_steps, dim=1)  # (B, T-1)
    k_top = max(1, min(int(peak_topk), H * W))
    p_peak = torch.topk(p_mask.flatten(-2), k=k_top, dim=-1).values.mean(dim=-1)  # (B, T-1)

    tau_hard = 0.52 - 0.14 * u
    tau_vis = 0.85 - 0.15 * u
    hard_empty = (p_hmm_t1 < tau_hard) | ((p_hmm_t1 < 0.58) & (p_peak < 0.82))
    knee_scale = (p_hmm_t1 / tau_vis.clamp_min(1e-4)).clamp(0.0, 1.0).pow(float(gamma))
    p_eff = p_mask * knee_scale.unsqueeze(-1).unsqueeze(-1)
    pred_bool = (~hard_empty.unsqueeze(-1).unsqueeze(-1)) & (p_eff > float(threshold))
    return pred_bool, p_hmm_t1


class _EvalV3S2LWrapper(nn.Module):
    """Lightweight H-Flip TTA wrapper for SAM2Long-v2 using `Eval-v3` `2xB` batched + conf-weighted fusion."""

    def __init__(
        self,
        model: nn.Module,
        *,
        fusion_mode: str = "conf_weighted_logit",
        clamp_c: float = 5.0,
        beta: float = 2.0,
        batch_2x_max_k: int = 8,
    ) -> None:
        super().__init__()
        self.model = model
        self.fusion_mode = str(fusion_mode)
        self.clamp_c = float(clamp_c)
        self.beta = float(beta)
        self.batch_2x_max_k = int(batch_2x_max_k)

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        z, o, _, _ = _eval_forward_v3(
            self.model,
            frames,
            prompt_mask,
            nullcontext,
            tta_hflip=True,
            fusion_mode=self.fusion_mode,
            clamp_c=self.clamp_c,
            beta=self.beta,
            batch_2x_max_k=self.batch_2x_max_k,
        )
        out: dict[str, Any] = {"mask_logits": z}
        if o is not None:
            out["occ_logits"] = o
        return out


@torch.inference_mode()
def evaluate_gen9_eval_v3_batches(
    model: nn.Module,
    val_loader: Any,
    dataset_names: Sequence[str],
    *,
    dataset_clip_counts: Mapping[str, int] | None = None,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
    hmm_bayes_stay: float = 0.80,
    hmm_bayes_stay_vis: float = 0.85,
    hmm_bayes_stay_abs: float = 0.72,
    hmm_bayes_tau_vis: float = 0.70,
    hmm_bayes_gamma_sweep: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    roi_zoom_area_thresh: float = 0.005,
    composed_rz_ultra_thresh: float = 0.0020,
    composed_s2l_min_area: float = 256.0,
    eval_v3_conf_tta: bool = True,
    eval_v3_ms640_tta: bool = True,
    enable_roi_guard4: bool = True,
    enable_chunk1_cache_share: bool = True,
    tta_clamp_c: float = 5.0,
    tta_beta: float = 2.0,
    ms_w512: float = 0.35,
    ms_w640: float = 0.65,
) -> dict[str, Any]:
    """Single-pass Gen 9 `Eval-v3` + Legacy + `Eval-v2` Full-TTA comparator (zero mutation to legacy keys!).

    Emits:
      - `legacy_heads`: `raw`, `hmm_bayes`, `composed_s2l_rz`, `composed_s2l_rz_hmm_bayes` (0.0 parity!)
      - `eval_v2_tta_full_hmm_bayes`: R14 `Eval-v2` (`prob_avg`, no Guard 4) Full-TTA Composed + HMM
      - `eval_v3_conf_tta_full_hmm_bayes`: `Eval-v3` (`conf_weighted_logit` + `ROI-Guard 4` + Chunk-1 Share + `2xB` batch!)
      - `eval_v3_ms640_tta_full_hmm_bayes`: `Eval-v3` Multi-Scale `512^2 + 640^2` (`0.35/0.65`) + `conf_weighted_logit` + `ROI-Guard 4`!
    """
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
        HFlipTTAModelWrapper,
        _run_composed_s2l_rz_on_batch,
    )
    from second_opt.vos import metrics as _vos_metrics
    from second_opt.vos.metrics import (
        VOSLoss,
        VOSMetricAccumulator,
        build_gt_boundary_cache,
        compute_vos_frame_jf_packed_sweeps,
        compute_vos_frame_jf_torch,
    )
    from second_opt.vos.train_vos import (
        _apply_hmm_bayesian_from_p_hmm,
        _eval_sam2long_batch,
    )

    dev = torch.device(device)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    was_training = raw_model.training
    raw_model.eval()

    ds_list = list(dataset_names)
    gammas = tuple(float(g) for g in hmm_bayes_gamma_sweep)
    logit_th = math.log(max(1e-6, float(threshold)) / max(1e-6, 1.0 - float(threshold)))
    crit_eval = VOSLoss(loss_version="v2").to(dev)

    def _make_hmm_map() -> dict[float, VOSMetricAccumulator]:
        return {g: VOSMetricAccumulator(ds_list, threshold=threshold) for g in gammas}

    acc_raw = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_hmm = _make_hmm_map()
    acc_comp = VOSMetricAccumulator(ds_list, threshold=threshold)
    acc_comp_hmm = _make_hmm_map()

    acc_v2_tta_full_hmm = _make_hmm_map()
    acc_v3_conf_tta_hmm = _make_hmm_map() if eval_v3_conf_tta else None
    acc_v3_ms640_tta_hmm = _make_hmm_map() if eval_v3_ms640_tta else None
    acc_v3_conf_tta_hmm_v2 = VOSMetricAccumulator(ds_list, threshold=threshold) if eval_v3_conf_tta else None
    acc_v3_ms640_tta_hmm_v2 = VOSMetricAccumulator(ds_list, threshold=threshold) if eval_v3_ms640_tta else None

    v2_wrapper = HFlipTTAModelWrapper(raw_model)
    v2_wrapper.eval()
    v3_s2l_wrapper = _EvalV3S2LWrapper(
        raw_model, fusion_mode="conf_weighted_logit", clamp_c=tta_clamp_c, beta=tta_beta
    )
    v3_s2l_wrapper.eval()

    def _amp_ctx() -> Any:
        if amp_dtype is not None and dev.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _hmm_preds_for(
        z_logits: torch.Tensor,
        occ_logits_in: torch.Tensor | None,
        acc_map: Mapping[float, VOSMetricAccumulator],
    ) -> list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]]:
        occ_vis_loc: torch.Tensor | None = None
        p_hmm: torch.Tensor | None = None
        if occ_logits_in is not None:
            o2 = occ_logits_in[:, :, 0] if occ_logits_in.ndim == 3 else occ_logits_in
            occ_vis_loc = o2[:, 1:] > 0.0
            p_hmm = _vos_metrics.hmm_smooth_occ_posterior(
                occ_logits_in,
                stay_prob=float(hmm_bayes_stay),
                stay_vis=float(hmm_bayes_stay_vis),
                stay_abs=float(hmm_bayes_stay_abs),
                from_logits=True,
                pin_t0_visible=True,
            )
        out_items: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []
        for g_val, acc_g in acc_map.items():
            if p_hmm is not None:
                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                    z_logits, p_hmm, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                )
                pb = (
                    ev_t[:, 1:, 0]
                    if ev_t.dtype == torch.bool
                    else ((ev_t[:, 1:, 0] > logit_th) if fl_t else (ev_t[:, 1:, 0] > threshold))
                )
            else:
                pb = z_logits[:, 1:, 0] > logit_th
            out_items.append((acc_g, pb, occ_vis_loc))
        return out_items

    def _run_composed_v3_on_batch(
        frames: torch.Tensor,
        prompt: torch.Tensor,
        base_z: torch.Tensor,
        base_o: torch.Tensor | None,
        *,
        orig_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] | None,
        tta_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[Any, ...]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int]]:
        s2l_out = _eval_sam2long_batch(
            v3_s2l_wrapper,
            frames,
            base_z,
            base_o,
            _amp_ctx,
            return_occ=True,
        )
        assert isinstance(s2l_out, tuple)
        z_s2l, o_s2l = s2l_out

        p0_comp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
        p0_area_px = (p0_comp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
        use_s2l_b = p0_area_px >= float(composed_s2l_min_area)
        z_merged = torch.where(use_s2l_b.view(-1, 1, 1, 1, 1), z_s2l, base_z)
        if base_o is not None and o_s2l is not None:
            o_merged = torch.where(use_s2l_b.view(-1, *([1] * (base_o.ndim - 1))), o_s2l, base_o)
        else:
            o_merged = o_s2l if o_s2l is not None else base_o

        return _eval_roi_zoom_batch_v3(
            raw_model,
            frames,
            prompt,
            z_merged,
            o_merged,
            _amp_ctx,
            area_thresh=float(roi_zoom_area_thresh),
            ultra_area_thresh=float(composed_rz_ultra_thresh),
            tta_hflip=True,
            fusion_mode="conf_weighted_logit",
            clamp_c=tta_clamp_c,
            beta=tta_beta,
            enable_roi_guard4=enable_roi_guard4,
            orig_c1_cache=(orig_c1_cache if enable_chunk1_cache_share else None),
            tta_c1_cache=(tta_c1_cache if tta_c1_cache is not None else {}),
        )

    loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
    n_batches = 0
    n_clips = 0
    t_legacy_s = 0.0
    t_v2_tta_full_s = 0.0
    t_v3_conf_tta_s = 0.0
    t_v3_ms640_tta_s = 0.0
    total_v3_c1_hits = 0
    total_v3_guard4_damped = 0
    total_v3_pasted = 0

    c_before = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    t_total0 = time.perf_counter()

    try:
        with eval_eager_guard(raw_model):
            for batch in val_loader:
                frames = batch.frames.to(dev, non_blocking=True)
                prompt = batch.prompt_mask.to(dev, non_blocking=True).contiguous()
                targets = batch.target_masks.to(dev, non_blocking=True)
                valid = batch.valid_frame_mask.to(dev, non_blocking=True)
                ignore = batch.ignore_pixel_mask.to(dev, non_blocking=True) if batch.ignore_pixel_mask is not None else None
                weights = batch.sample_weights.to(dev, non_blocking=True)
                is_pad_dev = batch.is_pad.to(dev, non_blocking=True) if batch.is_pad is not None else None
                eff_weights = weights * (~is_pad_dev).to(weights.dtype) if is_pad_dev is not None else weights
                ds_ids_dev = (
                    batch.dataset_ids.to(dev, non_blocking=True)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else batch.dataset_ids
                )

                # --- 1. Legacy Pass-1 + Composed S2L+RZ (populates shared orig_c1_cache!) ---
                _sync()
                t0 = time.perf_counter()
                with _amp_ctx():
                    out1 = raw_model(frames, prompt, return_aux=False)
                z1 = out1["mask_logits"]
                o1 = out1.get("occ_logits")
                loss, _ = crit_eval(
                    z1,
                    targets,
                    occ_logits=o1,
                    valid_frame_mask=valid,
                    ignore_pixel_mask=ignore,
                    sample_weights=eff_weights,
                    return_metrics=False,
                )
                loss_sum += loss.detach().to(torch.float64)
                n_batches += 1
                n_clips += int((~is_pad_dev).sum().item()) if is_pad_dev is not None else int(frames.shape[0])
                if z1.shape[1] <= 1 or z1.shape[0] == 0:
                    continue

                rz_c1_cache_orig: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
                comp_z, comp_o = _run_composed_s2l_rz_on_batch(
                    raw_model,
                    frames,
                    prompt,
                    z1,
                    o1,
                    _amp_ctx,
                    roi_zoom_mode="causal_chunked",
                    roi_zoom_area_thresh=roi_zoom_area_thresh,
                    composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                    composed_s2l_min_area=composed_s2l_min_area,
                    rz_c1_cache=rz_c1_cache_orig,
                )
                _sync()
                t_legacy_s += time.perf_counter() - t0

                # --- 2. Shared Flipped Pass-1 (`z2`, `o2`) ---
                _sync()
                tp2 = time.perf_counter()
                frames_f = torch.flip(frames, dims=(-1,)).contiguous()
                prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
                with _amp_ctx():
                    out2 = raw_model(frames_f, prompt_f, return_aux=False)
                z2 = out2["mask_logits"]
                o2 = out2.get("occ_logits")
                del frames_f, prompt_f, out2
                _sync()
                t_p2_s = time.perf_counter() - tp2

                # --- 3. Exact Eval-v2 Full-TTA (`prob_avg`, isolated cache -> 1:1 vs g8b_arm1..5) ---
                _sync()
                tv2 = time.perf_counter()
                z_v2_tta = combine_binary_hflip_tta(z1, z2, spatial_unflip=True).to(dtype=z1.dtype)
                o_v2_tta = (
                    combine_binary_hflip_tta(o1, o2, spatial_unflip=False).to(dtype=o1.dtype)
                    if (o1 is not None and o2 is not None)
                    else o1
                )
                v2_comp_z, v2_comp_o = _run_composed_s2l_rz_on_batch(
                    v2_wrapper,
                    frames,
                    prompt,
                    z_v2_tta,
                    o_v2_tta,
                    _amp_ctx,
                    roi_zoom_mode="causal_chunked",
                    roi_zoom_area_thresh=roi_zoom_area_thresh,
                    composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                    composed_s2l_min_area=composed_s2l_min_area,
                    rz_c1_cache={},
                )
                _sync()
                t_v2_tta_full_s += t_p2_s + (time.perf_counter() - tv2)

                # --- 4. Gen 9 Eval-v3 Conf-Weighted Logit + ROI-Guard 4 + Chunk-1 Share ---
                v3_conf_z: torch.Tensor | None = None
                v3_conf_o: torch.Tensor | None = None
                z_v3_p1: torch.Tensor | None = None
                o_v3_p1: torch.Tensor | None = None
                if eval_v3_conf_tta or eval_v3_ms640_tta:
                    _sync()
                    tv3 = time.perf_counter()
                    z_v3_p1 = combine_binary_hflip_tta_v3(
                        z1,
                        z2,
                        occ_orig=o1,
                        occ_flip=o2,
                        fusion_mode="conf_weighted_logit",
                        clamp_c=tta_clamp_c,
                        beta=tta_beta,
                        spatial_unflip=True,
                    ).to(dtype=z1.dtype)
                    o_v3_p1 = (
                        combine_binary_hflip_tta_v3(
                            o1,
                            o2,
                            fusion_mode="conf_weighted_logit",
                            clamp_c=tta_clamp_c,
                            beta=tta_beta,
                            spatial_unflip=False,
                        ).to(dtype=o1.dtype)
                        if (o1 is not None and o2 is not None)
                        else o1
                    )
                    v3_tta_c1_shared: dict[tuple[int, tuple[int, int, int, int]], tuple[Any, ...]] = {}
                    if eval_v3_conf_tta:
                        v3_conf_z, v3_conf_o, st3 = _run_composed_v3_on_batch(
                            frames,
                            prompt,
                            z_v3_p1,
                            o_v3_p1,
                            orig_c1_cache=rz_c1_cache_orig,
                            tta_c1_cache=v3_tta_c1_shared,
                        )
                        total_v3_c1_hits += int(st3["orig_c1_shared_hits"])
                        total_v3_guard4_damped += int(st3["guard4_damped_frames"])
                        total_v3_pasted += int(st3["pasted_frames"])
                    _sync()
                    t_v3_conf_tta_s += t_p2_s + (time.perf_counter() - tv3)

                # --- 5. Gen 9 Eval-v3 Multi-Scale `512^2 + 640^2` Causal TTA (`0.35 / 0.65`) ---
                v3_ms_z: torch.Tensor | None = None
                v3_ms_o: torch.Tensor | None = None
                if eval_v3_ms640_tta:
                    assert z_v3_p1 is not None
                    _sync()
                    tms = time.perf_counter()
                    z_ms_p1, o_ms_p1 = eval_multiscale_512_640_tta(
                        raw_model,
                        frames,
                        prompt,
                        z_v3_p1,
                        o_v3_p1,
                        _amp_ctx,
                        scale_factor=1.25,
                        w512=ms_w512,
                        w640=ms_w640,
                        fusion_mode="conf_weighted_logit",
                        clamp_c=tta_clamp_c,
                        beta=tta_beta,
                    )
                    v3_ms_z, v3_ms_o, _ = _run_composed_v3_on_batch(
                        frames,
                        prompt,
                        z_ms_p1,
                        o_ms_p1,
                        orig_c1_cache=rz_c1_cache_orig,
                        tta_c1_cache=v3_tta_c1_shared,
                    )
                    _sync()
                    t_v3_ms640_tta_s += t_p2_s + (time.perf_counter() - tms)

                # --- 6. Packed GPU Metric Accumulation ---
                pred_raw_b = z1[:, 1:, 0] > logit_th
                gt_eval_b = targets[:, 1:, 0] > 0.5
                if z1.is_cuda:
                    gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc_raw.bound_th)
                    j_raw, f_raw, pred_any_raw, gt_any_raw = compute_vos_frame_jf_torch(
                        pred_raw_b, gt_eval_b, bound_th=acc_raw.bound_th, gt_cache=gt_cache
                    )
                    occ_vis_raw = (
                        ((o1[:, :, 0] if o1.ndim == 3 else o1)[:, 1:] > 0.0) if o1 is not None else None
                    )
                    acc_raw.update_batch_from_jf(
                        j_raw,
                        f_raw,
                        gt_any_raw,
                        occ_vis_raw if occ_vis_raw is not None else pred_any_raw,
                        ds_ids_dev,
                        valid_frame_mask=valid,
                        is_pad=is_pad_dev,
                    )
                    packed: list[tuple[VOSMetricAccumulator, torch.Tensor, torch.Tensor | None]] = []
                    packed.extend(_hmm_preds_for(z1, o1, acc_hmm))
                    comp_ov = (
                        ((comp_o[:, :, 0] if comp_o.ndim == 3 else comp_o)[:, 1:] > 0.0)
                        if comp_o is not None
                        else occ_vis_raw
                    )
                    packed.append((acc_comp, comp_z[:, 1:, 0] > logit_th, comp_ov))
                    packed.extend(_hmm_preds_for(comp_z, comp_o, acc_comp_hmm))
                    packed.extend(_hmm_preds_for(v2_comp_z, v2_comp_o, acc_v2_tta_full_hmm))
                    if v3_conf_z is not None and acc_v3_conf_tta_hmm is not None:
                        packed.extend(_hmm_preds_for(v3_conf_z, v3_conf_o, acc_v3_conf_tta_hmm))
                        if acc_v3_conf_tta_hmm_v2 is not None:
                            pb_v2c, ph_v2c = apply_causal_hmm_bayes_v2(
                                frames, v3_conf_z, v3_conf_o, threshold=threshold
                            )
                            ov_v2c = (ph_v2c >= 0.5) if ph_v2c is not None else occ_vis_raw
                            packed.append((acc_v3_conf_tta_hmm_v2, pb_v2c, ov_v2c))
                    if v3_ms_z is not None and acc_v3_ms640_tta_hmm is not None:
                        packed.extend(_hmm_preds_for(v3_ms_z, v3_ms_o, acc_v3_ms640_tta_hmm))
                        if acc_v3_ms640_tta_hmm_v2 is not None:
                            pb_v2m, ph_v2m = apply_causal_hmm_bayes_v2(
                                frames, v3_ms_z, v3_ms_o, threshold=threshold
                            )
                            ov_v2m = (ph_v2m >= 0.5) if ph_v2m is not None else occ_vis_raw
                            packed.append((acc_v3_ms640_tta_hmm_v2, pb_v2m, ov_v2m))

                    j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                        pred_raw_b, [p[1] for p in packed], gt_cache, j_raw, f_raw
                    )
                    for (acc_k, _pb_k, ov_k), j_k, f_k, pany_k in zip(packed, j_list, f_list, pany_list):
                        acc_k.update_batch_from_jf(
                            j_k,
                            f_k,
                            gt_any_raw,
                            ov_k if ov_k is not None else pany_k,
                            ds_ids_dev,
                            valid_frame_mask=valid,
                            is_pad=is_pad_dev,
                        )
                else:
                    # Exact CPU fallback for unit tests (mirrors R14 evaluator 1:1)
                    def _upd_cpu(acc_c: VOSMetricAccumulator, z_c: torch.Tensor, o_c: torch.Tensor | None) -> None:
                        acc_c.update_batch(
                            z_c,
                            targets,
                            batch.dataset_ids,
                            valid_frame_mask=valid,
                            occ_logits=o_c,
                            is_pad=batch.is_pad,
                            from_logits=True,
                        )

                    def _upd_hmm_cpu(
                        acc_map: Mapping[float, VOSMetricAccumulator], z_c: torch.Tensor, o_c: torch.Tensor | None
                    ) -> None:
                        p_h = (
                            _vos_metrics.hmm_smooth_occ_posterior(
                                o_c,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=float(hmm_bayes_stay_vis),
                                stay_abs=float(hmm_bayes_stay_abs),
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                            if o_c is not None
                            else None
                        )
                        for g_val, acc_g in acc_map.items():
                            if p_h is not None:
                                ev_t, fl_t = _apply_hmm_bayesian_from_p_hmm(
                                    z_c, p_h, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                                )
                            else:
                                ev_t, fl_t = z_c, True
                            acc_g.update_batch(
                                ev_t,
                                targets,
                                batch.dataset_ids,
                                valid_frame_mask=valid,
                                occ_logits=o_c,
                                is_pad=batch.is_pad,
                                from_logits=fl_t,
                            )

                    _upd_cpu(acc_raw, z1, o1)
                    _upd_hmm_cpu(acc_hmm, z1, o1)
                    _upd_cpu(acc_comp, comp_z, comp_o)
                    _upd_hmm_cpu(acc_comp_hmm, comp_z, comp_o)
                    _upd_hmm_cpu(acc_v2_tta_full_hmm, v2_comp_z, v2_comp_o)
                    if v3_conf_z is not None and acc_v3_conf_tta_hmm is not None:
                        _upd_hmm_cpu(acc_v3_conf_tta_hmm, v3_conf_z, v3_conf_o)
                        if acc_v3_conf_tta_hmm_v2 is not None:
                            pb_v2c, _ = apply_causal_hmm_bayes_v2(frames, v3_conf_z, v3_conf_o, threshold=threshold)
                            z_tmp = torch.zeros_like(v3_conf_z)
                            z_tmp[:, 1:, 0] = torch.where(pb_v2c, 1.0, -1.0)
                            _upd_cpu(acc_v3_conf_tta_hmm_v2, z_tmp, v3_conf_o)
                    if v3_ms_z is not None and acc_v3_ms640_tta_hmm is not None:
                        _upd_hmm_cpu(acc_v3_ms640_tta_hmm, v3_ms_z, v3_ms_o)
                        if acc_v3_ms640_tta_hmm_v2 is not None:
                            pb_v2m, _ = apply_causal_hmm_bayes_v2(frames, v3_ms_z, v3_ms_o, threshold=threshold)
                            z_tmp2 = torch.zeros_like(v3_ms_z)
                            z_tmp2[:, 1:, 0] = torch.where(pb_v2m, 1.0, -1.0)
                            _upd_cpu(acc_v3_ms640_tta_hmm_v2, z_tmp2, v3_ms_o)
    finally:
        if was_training:
            raw_model.train()

    eval_recompiles = int(dynamo_compile_count() - c_before)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    cache_delta = int(cache_after - cache_before)
    total_s = time.perf_counter() - t_total0

    def _summarize_acc(acc: VOSMetricAccumulator) -> dict[str, Any]:
        s = acc.summarize()
        per_ds = s.get("per_dataset", {})
        aggs = compute_custom_domain_aggregates(per_ds, dataset_clip_counts=dataset_clip_counts)
        return {
            "jf": round(float(s.get("J_and_F", 0.0)), 6),
            "micro_jf": round(float(s.get("micro_JF", 0.0)), 6),
            "m24_no_aot_fred_jf": round(float(aggs["m24_no_aot_fred_jf"]), 6),
            "m23_multiclip_jf": round(float(aggs["m23_multiclip_jf"]), 6),
            "per_dataset_jf": {k: round(float(v.get("JF", 0.0)), 6) for k, v in per_ds.items()},
        }

    def _best_hmm(acc_map: Mapping[float, VOSMetricAccumulator]) -> dict[str, Any]:
        best_g = max(acc_map, key=lambda g: float(acc_map[g].summarize().get("J_and_F", 0.0)))
        res = _summarize_acc(acc_map[best_g])
        res["best_gamma"] = float(best_g)
        return res

    s_raw = _summarize_acc(acc_raw)
    s_hmm = _best_hmm(acc_hmm)
    s_comp = _summarize_acc(acc_comp)
    s_comp_hmm = _best_hmm(acc_comp_hmm)
    s_v2_tta_full = _best_hmm(acc_v2_tta_full_hmm)
    s_v3_conf = _best_hmm(acc_v3_conf_tta_hmm) if acc_v3_conf_tta_hmm is not None else None
    s_v3_ms640 = _best_hmm(acc_v3_ms640_tta_hmm) if acc_v3_ms640_tta_hmm is not None else None
    s_v3_conf_hmm_v2 = _summarize_acc(acc_v3_conf_tta_hmm_v2) if acc_v3_conf_tta_hmm_v2 is not None else None
    s_v3_ms640_hmm_v2 = _summarize_acc(acc_v3_ms640_tta_hmm_v2) if acc_v3_ms640_tta_hmm_v2 is not None else None

    out: dict[str, Any] = {
        "n_batches": int(n_batches),
        "n_clips": int(n_clips),
        "val_loss": round(float(loss_sum.item()) / max(1, n_batches), 6),
        "raw_jf": s_raw["jf"],
        "hmm_bayes_jf": s_hmm["jf"],
        "composed_s2l_rz_jf": s_comp["jf"],
        "composed_s2l_rz_hmm_bayes_jf": s_comp_hmm["jf"],
        "composed_s2l_rz_hmm_bayes_micro_jf": s_comp_hmm["micro_jf"],
        "eval_v2_tta_full_hmm_bayes_jf": s_v2_tta_full["jf"],
        "eval_v2_tta_full_delta_vs_composed_pp": round(
            100.0 * (s_v2_tta_full["jf"] - s_comp_hmm["jf"]), 4
        ),
        "eval_v2_tta_full_prod_overhead_s": round(t_v2_tta_full_s, 3),
        "legacy_heads": {
            "raw": s_raw,
            "hmm_bayes": s_hmm,
            "composed_s2l_rz": s_comp,
            "composed_s2l_rz_hmm_bayes": s_comp_hmm,
        },
        "eval_v2_heads": {
            "tta_hflip_full_composed_s2l_rz_hmm_bayes": s_v2_tta_full,
        },
        "eval_v3_heads": {},
        "eval_v3_stats": {
            "orig_c1_shared_hits": int(total_v3_c1_hits),
            "guard4_damped_frames": int(total_v3_guard4_damped),
            "pasted_frames": int(total_v3_pasted),
            "legacy_eval_s": round(t_legacy_s, 3),
            "v2_tta_full_overhead_s": round(t_v2_tta_full_s, 3),
            "v3_conf_tta_overhead_s": round(t_v3_conf_tta_s, 3),
            "v3_c1_speedup_vs_v2_s": round(t_v2_tta_full_s - t_v3_conf_tta_s, 3),
            "v3_ms640_tta_overhead_s": round(t_v3_ms640_tta_s, 3),
        },
        "eval_s": round(total_s, 3),
        "eval_recompiles": int(eval_recompiles),
        "cache_delta": int(cache_delta),
    }
    if s_v3_conf is not None:
        out["eval_v3_conf_tta_full_hmm_bayes_jf"] = s_v3_conf["jf"]
        out["eval_v3_conf_delta_vs_v2_pp"] = round(
            100.0 * (s_v3_conf["jf"] - s_v2_tta_full["jf"]), 4
        )
        out["eval_v3_heads"]["eval_v3_conf_tta_full_hmm_bayes"] = s_v3_conf
    if s_v3_conf_hmm_v2 is not None:
        out["eval_v3_conf_tta_full_hmm_v2_jf"] = s_v3_conf_hmm_v2["jf"]
        out["eval_v3_conf_hmm_v2_delta_vs_v2_pp"] = round(
            100.0 * (s_v3_conf_hmm_v2["jf"] - s_v2_tta_full["jf"]), 4
        )
        out["eval_v3_heads"]["eval_v3_conf_tta_full_hmm_v2"] = s_v3_conf_hmm_v2
    if s_v3_ms640 is not None:
        out["eval_v3_ms640_tta_full_hmm_bayes_jf"] = s_v3_ms640["jf"]
        out["eval_v3_ms640_delta_vs_v2_pp"] = round(
            100.0 * (s_v3_ms640["jf"] - s_v2_tta_full["jf"]), 4
        )
        out["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_bayes"] = s_v3_ms640
    if s_v3_ms640_hmm_v2 is not None:
        out["eval_v3_ms640_tta_full_hmm_v2_jf"] = s_v3_ms640_hmm_v2["jf"]
        out["eval_v3_ms640_hmm_v2_delta_vs_v2_pp"] = round(
            100.0 * (s_v3_ms640_hmm_v2["jf"] - s_v2_tta_full["jf"]), 4
        )
        out["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"] = s_v3_ms640_hmm_v2
    return out


def evaluate_gen9_eval_v3_manifest(
    model: nn.Module,
    manifest_path: str | Path,
    *,
    device: torch.device | str = "cuda",
    batch_size: int = 16,
    max_batches: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run `evaluate_gen9_eval_v3_batches` directly on a frozen `VOSMemmapDataset` val manifest."""
    from second_opt.vos.data import FixedVOSValidationLoader, VOSMemmapDataset

    dev = torch.device(device)
    ds = VOSMemmapDataset(manifest_path, verify_sha256=False)
    ds_clip_counts: dict[str, int] | None = None
    if hasattr(ds, "dataset_ids") and hasattr(ds, "dataset_names"):
        try:
            counts: dict[str, int] = {}
            for d_id in ds.dataset_ids:
                nm = ds.dataset_names[int(d_id)]
                counts[nm] = counts.get(nm, 0) + 1
            ds_clip_counts = counts
        except Exception:
            ds_clip_counts = None

    loader: Any = FixedVOSValidationLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        device=dev,
        dtype=torch.bfloat16,
        cache_shard=(max_batches is None),
        cache_on_gpu=False,
        num_load_threads=4,
    )
    if max_batches is not None:
        limit = max(1, int(max_batches))

        class _SlicedLoader:
            def __init__(self, inner: Any, n: int) -> None:
                self._inner = inner
                self._n = n

            def __len__(self) -> int:
                return min(len(self._inner), self._n)

            def __iter__(self):
                for i, b in enumerate(self._inner):
                    if i >= self._n:
                        break
                    yield b

        loader = _SlicedLoader(loader, limit)

    return evaluate_gen9_eval_v3_batches(
        model,
        loader,
        list(ds.dataset_names),
        dataset_clip_counts=ds_clip_counts,
        device=dev,
        **kwargs,
    )
