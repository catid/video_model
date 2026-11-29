"""Stage-3 `Synthetic-T16` Curriculum, Multi-Stage Calibrator, & `R7-3A` Model Adapter.

Provides:
  1. `HorizonCurriculum` & `HORIZON_PRESETS`: 3-stage (`384^2 T8 -> 512^2 T8 -> 512^2 T16`)
     and 4-stage (`256^2 T8 -> 384^2 T8 -> 512^2 T8 -> 512^2 T16`) curricula with:
       - All 4 `256^2` tiny-object guards (`speedup_data_eval_curriculum.md §3.3`),
       - Exact `MXFP8` `M % 32 == 0` alignment validation across EVERY stage (rejecting the
         `mbs=2, T=16, n_prefix=8` trap where `M = 32,784 % 32 = 16 != 0`!),
       - Exact `is_horizon_transition` boundary hook to fire `optimizer.on_precision_switch()`
         at `T=8 -> T=16` (`G6` guardrail!),
       - Exact `compute_calibrated_steps_multistage` wall-clock step budgeting.
  2. `SyntheticT16BatchAdapter`: zero-overhead GPU adapter wrapping any `T=8` prefetcher
     (`AsyncVOSBatchPrefetcher`) to emit resized `T=8` batches in early stages and pure-GPU
     `Synthetic-T16` clips in Stage 3 without rebuilding DataLoaders or pinned buffers!
  3. `build_model_forward_kwargs`: universal forward-kwarg adapter plugging seamlessly into
     BOTH `corrgdn2_v2_2048_l8` (standard) AND `corryaad_ettt_2048_l8` (`R7-3A` `yaad_vis_override`).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from second_opt.vos.data import VOSBatch

from gb300_frontier_archs.synthetic_t16.generator import (
    SYNTH_T16_PRESETS,
    SyntheticT16Config,
    SyntheticT16Metadata,
    synthesize_long_horizon_clip_gpu,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    ScheduleConfig,
    resize_batch_for_stage,
)


@dataclass(frozen=True)
class HorizonStage:
    """One joint resolution x temporal-horizon training stage."""

    img_size: int
    t_len: int
    frac: float
    mbs: int = 4
    use_synth_t16: bool = False
    synth_preset: str = "default_r7"
    is_polish: bool = False
    synth_interleave_prob: float = 1.0


@dataclass(frozen=True)
class HorizonCurriculum:
    """Joint Progressive-Resolution x Long-Horizon (`T=8 -> T=12/16`) Curriculum (`R7-1`)."""

    name: str
    stages: tuple[HorizonStage, ...]
    boost_tiny_zoom_in_256: float = 0.35
    prompt_jitter_radius_256: int = 1
    prompt_jitter_radius_high: int = 2
    occ_cooldown_floor: float = 0.35
    empty_logit_cooldown_floor: float = 0.30

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("HorizonCurriculum requires at least 1 stage")
        tot_f = sum(float(s.frac) for s in self.stages)
        if abs(tot_f - 1.0) > 1e-5:
            raise ValueError(f"Horizon stage fracs must sum to 1.0, got {tot_f:.6f}")
        prev_sz = 0
        prev_t = 0
        for st in self.stages:
            if st.img_size <= 0 or (st.img_size % 32) != 0:
                raise ValueError(f"Stage img_size must be a positive multiple of 32, got {st.img_size}")
            if st.t_len < 2:
                raise ValueError(f"Stage t_len must be >= 2, got {st.t_len}")
            if st.img_size < prev_sz:
                raise ValueError("Stage img_size must be monotonically non-decreasing")
            if st.t_len < prev_t and not (st.is_polish and not st.use_synth_t16):
                raise ValueError(
                    "Stage t_len must be monotonically non-decreasing (except clean T=8 polish tail)"
                )
            if not (0.0 <= float(st.synth_interleave_prob) <= 1.0):
                raise ValueError(
                    f"Stage synth_interleave_prob must be in [0, 1], got {st.synth_interleave_prob}"
                )
            prev_sz = st.img_size
            prev_t = st.t_len

    def stage_boundaries(self) -> list[tuple[HorizonStage, float, float]]:
        out: list[tuple[HorizonStage, float, float]] = []
        acc = 0.0
        for idx, st in enumerate(self.stages):
            nxt = 1.0 if idx == len(self.stages) - 1 else round(acc + float(st.frac), 10)
            out.append((st, acc, nxt))
            acc = nxt
        return out

    def stage_for_progress(self, progress: float) -> tuple[int, HorizonStage]:
        p = min(1.0, max(0.0, float(progress)))
        bounds = self.stage_boundaries()
        for idx, (st, _lo, hi) in enumerate(bounds):
            if p < hi or idx == len(bounds) - 1:
                return idx, st
        return len(bounds) - 1, bounds[-1][0]

    def is_horizon_transition(
        self, prev_progress: float | None, cur_progress: float
    ) -> bool:
        """Return True on any temporal-horizon switch (`T=8 -> T=16` or `T=16 -> T=8` polish, `G6`)."""
        if prev_progress is None:
            return False
        _, st_prev = self.stage_for_progress(prev_progress)
        _, st_cur = self.stage_for_progress(cur_progress)
        return int(st_cur.t_len) != int(st_prev.t_len)

    def validate_with_schedule(self, sched: ScheduleConfig) -> None:
        max_sz = self.stages[-1].img_size
        first_full_res_p = 1.0
        for st, lo, _hi in self.stage_boundaries():
            if st.img_size == max_sz:
                first_full_res_p = lo
                break
        if sched.wsd_decay_type == "cosine" and sched.wsd_decay_frac >= 0.30:
            if first_full_res_p > 0.50 + 1e-6:
                raise ValueError(
                    f"Curriculum {self.name!r} enters {max_sz}^2 at progress={first_full_res_p:.2f} > 0.50 "
                    f"under {sched.name}!"
                )
        for st in self.stages:
            if st.img_size <= 256 and st.frac > 0.25 + 1e-6:
                raise ValueError(
                    f"Guard #1 violated: 256^2 bootstrap frac={st.frac:.2f} > 0.25 risks SA-V degradation!"
                )

    def validate_mxfp8_geometry(
        self,
        *,
        patch_size: int = 16,
        n_prefix: int = 8,
        fp8_min_m: int = 4096,
    ) -> list[dict[str, Any]]:
        """Assert exact `M % 32 == 0` MXFP8 alignment across ALL stages (catches `mbs=2 T=16` trap!)."""
        rows: list[dict[str, Any]] = []
        for idx, st in enumerate(self.stages):
            sz = int(st.img_size)
            hp = sz // int(patch_size)
            l_tok = int(st.t_len) * (hp * hp) + int(n_prefix)
            m_tot = int(st.mbs) * l_tok
            if (m_tot % 32) != 0:
                raise ValueError(
                    f"Stage {idx} ({sz}^2 T={st.t_len} mbs={st.mbs} n_prefix={n_prefix}) produces "
                    f"M={m_tot} (M % 32 == {m_tot % 32} != 0), violating MXFP8 32-row alignment!"
                )
            rows.append(
                {
                    "stage_idx": idx,
                    "img_size": sz,
                    "t_len": int(st.t_len),
                    "mbs": int(st.mbs),
                    "frac": float(st.frac),
                    "use_synth_t16": bool(st.use_synth_t16),
                    "L_tokens": l_tok,
                    "M_total": m_tot,
                    "M_mod_32": m_tot % 32,
                    "mxfp8_active": m_tot >= int(fp8_min_m),
                }
            )
        return rows

    def stage_aug_params(
        self,
        progress: float,
        base_aug: Mapping[str, float],
        *,
        aug_cooldown_frac: float = 0.25,
        base_empty_max_logit_weight: float = 0.30,
    ) -> dict[str, Any]:
        """Compute stage-aware `R6* + R7-1` augmentation kwargs (preserving all 4 `256^2` guards!)."""
        _, st = self.stage_for_progress(progress)
        img_size = int(st.img_size)
        in_256 = img_size <= 256
        in_low_res = img_size < int(self.stages[-1].img_size)

        eff_tiny_zoom = 0.0 if in_low_res else float(base_aug.get("tiny_zoom_prob", 0.15))
        base_tzi = float(base_aug.get("tiny_zoom_in_prob", 0.20))
        eff_tiny_zoom_in = max(base_tzi, float(self.boost_tiny_zoom_in_256)) if in_256 else base_tzi
        eff_pj_radius = int(self.prompt_jitter_radius_256 if in_256 else self.prompt_jitter_radius_high)

        # During Stage-3 Synthetic-T16, avoid double-stacking heavy T=8 occ_aug on top of Synthetic-T16 gaps;
        # during clean T=8 tail polish (`is_polish=True`), keep occ_aug minimal (`0.05`) to calibrate visible recall!
        if st.is_polish:
            base_occ = 0.05
        elif st.use_synth_t16:
            base_occ = 0.10
        else:
            base_occ = float(base_aug.get("occ_aug_prob", 0.40))
        base_cp = float(base_aug.get("copy_paste_prob", 0.25))
        base_ar = float(base_aug.get("aniso_ar_prob", 0.15))
        base_as = float(base_aug.get("anchor_swap_prob", 0.15))
        base_ts = float(base_aug.get("temporal_stride_prob", 0.15))
        base_pj = float(base_aug.get("prompt_jitter_prob", 0.25))
        base_ppd = float(base_aug.get("prompt_part_drop_prob", 0.10))

        p = min(1.0, max(0.0, float(progress)))
        if aug_cooldown_frac > 0.0 and p >= (1.0 - aug_cooldown_frac):
            cd_u = min(1.0, max(0.0, (p - (1.0 - aug_cooldown_frac)) / max(1e-6, aug_cooldown_frac)))
            remain = 1.0 - cd_u
            occ_floor = min(base_occ, float(self.occ_cooldown_floor))
            cur_occ = occ_floor + (base_occ - occ_floor) * remain
            emp_floor = min(float(base_empty_max_logit_weight), float(self.empty_logit_cooldown_floor))
            cur_empty_w = emp_floor + (float(base_empty_max_logit_weight) - emp_floor) * remain
            return {
                "img_size": img_size,
                "t_len": int(st.t_len),
                "mbs": int(st.mbs),
                "use_synth_t16": bool(st.use_synth_t16),
                "synth_preset": str(st.synth_preset),
                "occ_aug_prob": cur_occ,
                "copy_paste_prob": base_cp * remain,
                "tiny_zoom_prob": eff_tiny_zoom * remain,
                "tiny_zoom_in_prob": eff_tiny_zoom_in * remain,
                "aniso_ar_prob": base_ar * remain,
                "anchor_swap_prob": base_as * remain,
                "temporal_stride_prob": base_ts * remain,
                "prompt_jitter_prob": base_pj * remain,
                "prompt_jitter_radius": eff_pj_radius,
                "prompt_part_drop_prob": base_ppd * remain,
                "empty_max_logit_weight": cur_empty_w,
            }

        return {
            "img_size": img_size,
            "t_len": int(st.t_len),
            "mbs": int(st.mbs),
            "use_synth_t16": bool(st.use_synth_t16),
            "synth_preset": str(st.synth_preset),
            "occ_aug_prob": base_occ,
            "copy_paste_prob": base_cp,
            "tiny_zoom_prob": eff_tiny_zoom,
            "tiny_zoom_in_prob": eff_tiny_zoom_in,
            "aniso_ar_prob": base_ar,
            "anchor_swap_prob": base_as,
            "temporal_stride_prob": base_ts,
            "prompt_jitter_prob": base_pj,
            "prompt_jitter_radius": eff_pj_radius,
            "prompt_part_drop_prob": base_ppd,
            "empty_max_logit_weight": float(base_empty_max_logit_weight),
        }


HORIZON_PRESETS: dict[str, HorizonCurriculum] = {
    # Exact Gen 7 Blueprint §1.3 3-stage curricula (mbs=4 across ALL stages -> M%32==0!)
    "r7_3stage_35_50_15_t16": HorizonCurriculum(
        name="r7_3stage_35_50_15_t16",
        stages=(
            HorizonStage(384, 8, 0.35, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.50, mbs=4, use_synth_t16=False),
            HorizonStage(512, 16, 0.15, mbs=4, use_synth_t16=True, synth_preset="default_r7"),
        ),
    ),
    "r7_3stage_35_45_20_t16": HorizonCurriculum(
        name="r7_3stage_35_45_20_t16",
        stages=(
            HorizonStage(384, 8, 0.35, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.45, mbs=4, use_synth_t16=False),
            HorizonStage(512, 16, 0.20, mbs=4, use_synth_t16=True, synth_preset="default_r7"),
        ),
    ),
    # 4-stage combining arm4_progres3_safe (NEW #1 +1.25 pp Pri!) + Stage-3 Synthetic-T16!
    "r7_4stage_15_25_45_15_t16": HorizonCurriculum(
        name="r7_4stage_15_25_45_15_t16",
        stages=(
            HorizonStage(256, 8, 0.15, mbs=4, use_synth_t16=False),
            HorizonStage(384, 8, 0.25, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.45, mbs=4, use_synth_t16=False),
            HorizonStage(512, 16, 0.15, mbs=4, use_synth_t16=True, synth_preset="balanced_eval_density"),
        ),
    ),
    # Forward-only interleaved 4-stage (`#199`): 50% native forward T=8 + 50% Synthetic-T16 (p_clean_long=0.15)
    "r7_4stage_15_25_45_15_fwd_interleave50": HorizonCurriculum(
        name="r7_4stage_15_25_45_15_fwd_interleave50",
        stages=(
            HorizonStage(256, 8, 0.15, mbs=4, use_synth_t16=False),
            HorizonStage(384, 8, 0.25, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.45, mbs=4, use_synth_t16=False),
            HorizonStage(
                512,
                16,
                0.15,
                mbs=4,
                use_synth_t16=True,
                synth_preset="fwd_interleave_r7",
                synth_interleave_prob=0.50,
            ),
        ),
    ),
    # Calibrated 5-stage (`#193`): 50% clean_long in Stage-3 T=16 + final 5% clean T=8 tail polish!
    "r7_5stage_calib_clean50_polish": HorizonCurriculum(
        name="r7_5stage_calib_clean50_polish",
        stages=(
            HorizonStage(256, 8, 0.15, mbs=4, use_synth_t16=False),
            HorizonStage(384, 8, 0.25, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.40, mbs=4, use_synth_t16=False),
            HorizonStage(512, 16, 0.15, mbs=4, use_synth_t16=True, synth_preset="calib_clean50"),
            HorizonStage(512, 8, 0.05, mbs=4, use_synth_t16=False, is_polish=True),
        ),
    ),
    "r7_t12_fast": HorizonCurriculum(
        name="r7_t12_fast",
        stages=(
            HorizonStage(384, 8, 0.35, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.50, mbs=4, use_synth_t16=False),
            HorizonStage(512, 12, 0.15, mbs=4, use_synth_t16=True, synth_preset="t12_fast"),
        ),
    ),
    "t8_ctrl_3stage": HorizonCurriculum(
        name="t8_ctrl_3stage",
        stages=(
            HorizonStage(256, 8, 0.15, mbs=4, use_synth_t16=False),
            HorizonStage(384, 8, 0.30, mbs=4, use_synth_t16=False),
            HorizonStage(512, 8, 0.55, mbs=4, use_synth_t16=False),
        ),
    ),
}


def compute_calibrated_steps_multistage(
    budget_s: float,
    stage_ms: Mapping[tuple[Any, ...], float],
    curriculum: HorizonCurriculum,
    *,
    warmup_s: float = 0.0,
    min_steps: int = 20,
    sprint_dense_cooldown_frac: float = 0.0,
) -> tuple[int, float]:
    """Compute exact iso-time step budget `(N_total, blended_ms)` across multi-stage `(img_size, t_len)`.

    When `sprint_dense_cooldown_frac > 0.0`, splits every stage boundary `[lo, hi]` against
    `dense_start = 1.0 - sprint_dense_cooldown_frac`, weighting the SPRINT portion by
    `(img_size, t_len)` and the dense-cooldown portion by `(img_size, t_len, "dense")`
    (falling back to `(img_size, t_len)` if no separate dense measurement is present).
    """

    def _lookup_stage_ms(st: HorizonStage, *, dense: bool) -> float:
        sz = int(st.img_size)
        tl = int(st.t_len)
        key_dn = (sz, tl, "dense")
        key_sp = (sz, tl)
        eff_key = key_dn if (dense and key_dn in stage_ms) else key_sp
        if eff_key not in stage_ms:
            raise KeyError(
                f"Missing calibrated step time for stage {eff_key}; available={sorted(stage_ms, key=str)}"
            )
        p_syn = float(st.synth_interleave_prob) if st.use_synth_t16 else 1.0
        if st.use_synth_t16 and p_syn < 1.0 - 1e-9:
            b_dn = (sz, 8, "dense")
            b_sp = (sz, 8)
            base_key = b_dn if (dense and b_dn in stage_ms) else b_sp
            if base_key not in stage_ms:
                raise KeyError(
                    f"Missing interleaved T=8 calibrated step time {base_key}; available={sorted(stage_ms, key=str)}"
                )
            return p_syn * float(stage_ms[eff_key]) + (1.0 - p_syn) * float(stage_ms[base_key])
        return float(stage_ms[eff_key])

    cd_frac = max(0.0, min(1.0, float(sprint_dense_cooldown_frac)))
    dense_start = (1.0 - cd_frac) if cd_frac > 0.0 else 2.0

    blended_ms = 0.0
    for st, lo, hi in curriculum.stage_boundaries():
        sp_frac = max(0.0, min(hi, dense_start) - lo)
        dn_frac = max(0.0, hi - max(lo, dense_start))
        if sp_frac > 1e-12:
            blended_ms += sp_frac * _lookup_stage_ms(st, dense=False)
        if dn_frac > 1e-12:
            blended_ms += dn_frac * _lookup_stage_ms(st, dense=True)
    usable_ms = max(1.0, (float(budget_s) - float(warmup_s)) * 1000.0)
    n_steps = max(int(min_steps), int(math.floor(usable_ms / max(1.0, blended_ms))))
    return n_steps, round(blended_ms, 3)


def compute_yaad_vis_tf_alpha(
    progress: float,
    *,
    tf_frac: float = 0.25,
    alpha_max: float = 0.70,
) -> float:
    """Exact `R7-3A` linear-annealed visibility teacher-forcing weight (`0.0` for `progress >= tf_frac`)."""
    if tf_frac <= 0.0 or progress >= tf_frac:
        return 0.0
    return float(alpha_max) * max(0.0, 1.0 - max(0.0, float(progress)) / float(tf_frac))


def build_model_forward_kwargs(
    model: nn.Module,
    batch: VOSBatch,
    *,
    return_aux: bool = True,
    progress: float = 1.0,
    yaad_vis_tf_frac: float = 0.25,
    yaad_vis_tf_alpha_max: float = 0.70,
    training: bool = True,
    meta: SyntheticT16Metadata | None = None,
) -> dict[str, Any]:
    """Build forward kwargs compatible with BOTH `corrgdn2_v2_2048_l8` and `corryaad_ettt_2048_l8`.

    Inspects `model.forward` once so models supporting `yaad_vis_override` (`R7-3A`) receive
    exact ground-truth visibility during warmup (`progress < yaad_vis_tf_frac`) and strictly
    `None` (100% self-predicted) for `progress >= yaad_vis_tf_frac` and validation!
    """
    raw = getattr(model, "_orig_mod", model)
    raw = getattr(raw, "module", raw)
    sig_params = inspect.signature(raw.forward).parameters
    kw: dict[str, Any] = {"return_aux": bool(return_aux)}

    if training and ("yaad_vis_override" in sig_params):
        alpha_tf = compute_yaad_vis_tf_alpha(
            progress, tf_frac=yaad_vis_tf_frac, alpha_max=yaad_vis_tf_alpha_max
        )
        if alpha_tf > 0.0:
            if meta is not None:
                gt_vis = meta.yaad_vis_gt
            else:
                gt_vis = batch.present_mask.to(torch.float32).clone()
                gt_vis[:, 0] = 1.0
            kw["yaad_vis_override"] = gt_vis
            if "yaad_vis_tf_alpha" in sig_params:
                kw["yaad_vis_tf_alpha"] = alpha_tf
    return kw


class SyntheticT16BatchAdapter:
    """Zero-overhead Stage-3 GPU `Synthetic-T16` batch adapter wrapping any `T=8` prefetcher.

    Keeps the underlying `AsyncVOSBatchPrefetcher` fixed at `T=8` (zero DataLoader rebuild,
    zero pinned-buffer reallocation). During `use_synth_t16=True` stages, synthesizes `T=16`
    clips strictly on GPU using either a zero-cost rolled cross-clip donor (`use_second_batch=False`,
    zero extra H2D bandwidth!) or a fresh second prefetched batch (`use_second_batch=True`).
    """

    def __init__(
        self,
        prefetcher: Any,
        *,
        config: SyntheticT16Config | str = "default_r7",
        use_second_batch: bool = False,
        seed: int = 1234,
    ) -> None:
        self.prefetcher = prefetcher
        self.default_config = (
            SYNTH_T16_PRESETS[config] if isinstance(config, str) else config
        )
        self.use_second_batch = bool(use_second_batch)
        self._seed = int(seed)
        self._gen_by_dev: dict[tuple[str, int | None], torch.Generator] = {}
        self._interleave_ctr: int = 0

    def _get_generator(self, device: torch.device) -> torch.Generator:
        key = (device.type, device.index)
        g = self._gen_by_dev.get(key)
        if g is None:
            g = torch.Generator(device=device)
            g.manual_seed(self._seed)
            self._gen_by_dev[key] = g
        return g

    def next_stage_batch(
        self,
        stage: HorizonStage,
        *,
        return_metadata: bool = False,
        config_override: SyntheticT16Config | str | None = None,
        force_synth: bool | None = None,
        step_idx: int | None = None,
    ) -> VOSBatch | tuple[VOSBatch, SyntheticT16Metadata | None]:
        batch_a = resize_batch_for_stage(self.prefetcher.next_batch(), int(stage.img_size))
        if not stage.use_synth_t16:
            return (batch_a, None) if return_metadata else batch_a

        if force_synth is not None:
            do_synth = bool(force_synth)
        else:
            p_syn = float(stage.synth_interleave_prob)
            if p_syn >= 1.0 - 1e-9:
                do_synth = True
            elif p_syn <= 1e-9:
                do_synth = False
            else:
                idx = self._interleave_ctr if step_idx is None else int(step_idx)
                self._interleave_ctr += 1
                do_synth = int(math.floor((idx + 1) * p_syn + 1e-12)) > int(math.floor(idx * p_syn + 1e-12))

        if not do_synth:
            return (batch_a, None) if return_metadata else batch_a

        batch_b = (
            resize_batch_for_stage(self.prefetcher.next_batch(), int(stage.img_size))
            if self.use_second_batch
            else None
        )
        eff_cfg = (
            config_override
            if config_override is not None
            else SYNTH_T16_PRESETS.get(stage.synth_preset, self.default_config)
        )
        gen = self._get_generator(batch_a.frames.device)
        return synthesize_long_horizon_clip_gpu(
            batch_a,
            batch_b,
            config=eff_cfg,
            target_t=int(stage.t_len),
            return_metadata=return_metadata,
            generator=gen,
        )


__all__ = [
    "HORIZON_PRESETS",
    "HorizonCurriculum",
    "HorizonStage",
    "SyntheticT16BatchAdapter",
    "build_model_forward_kwargs",
    "compute_calibrated_steps_multistage",
    "compute_yaad_vis_tf_alpha",
]
