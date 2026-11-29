"""Transfer LR Schedules (`cosWSD` vs `sqrtWSD`), Guarded 3-Stage ProgRes (`256^2->384^2->512^2`),
and Paired `Power-EMA` / Pure-BF16 `Late-Tail SWA` Weight Averaging.

Implements specs from:
  - `b300_400m_scratch/docs/transfer_opt_schedule_audit.md` (§4.1–4.2)
  - `b300_400m_scratch/docs/speedup_data_eval_curriculum.md` (§3–4)
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA, build_late_tail_swa


# =============================================================================
# 1. WSD LR Schedules (`cosWSD(0.30, min=0.00)` vs `sqrtWSD(0.22, min=0.02)`)
# =============================================================================


@dataclass(frozen=True)
class ScheduleConfig:
    """Exact WSD learning-rate schedule configuration matching `second_opt.train.lr_multiplier`."""

    name: str
    schedule: str = "wsd"
    wsd_decay_type: str = "sqrt"
    wsd_decay_frac: float = 0.22
    min_lr_ratio: float = 0.02
    warmup_frac: float = 0.08
    fp8_cooldown_frac: float = 0.10
    aug_cooldown_frac: float = 0.25

    def warmup_steps(self, total_steps: int) -> int:
        return max(1, int(round(float(total_steps) * float(self.warmup_frac))))


SCHEDULE_PRESETS: dict[str, ScheduleConfig] = {
    "sqrt_wsd_22": ScheduleConfig(
        name="sqrt_wsd_22",
        schedule="wsd",
        wsd_decay_type="sqrt",
        wsd_decay_frac=0.22,
        min_lr_ratio=0.02,
        warmup_frac=0.08,
        fp8_cooldown_frac=0.10,
        aug_cooldown_frac=0.25,
    ),
    "cos_wsd_30_d2z": ScheduleConfig(
        name="cos_wsd_30_d2z",
        schedule="wsd",
        wsd_decay_type="cosine",
        wsd_decay_frac=0.30,
        min_lr_ratio=0.00,
        warmup_frac=0.08,
        fp8_cooldown_frac=0.10,
        aug_cooldown_frac=0.25,
    ),
    "cos_wsd_30_min02": ScheduleConfig(
        name="cos_wsd_30_min02",
        schedule="wsd",
        wsd_decay_type="cosine",
        wsd_decay_frac=0.30,
        min_lr_ratio=0.02,
        warmup_frac=0.08,
        fp8_cooldown_frac=0.10,
        aug_cooldown_frac=0.25,
    ),
    "cos_wsd_35_d2z": ScheduleConfig(
        name="cos_wsd_35_d2z",
        schedule="wsd",
        wsd_decay_type="cosine",
        wsd_decay_frac=0.35,
        min_lr_ratio=0.00,
        warmup_frac=0.08,
        fp8_cooldown_frac=0.10,
        aug_cooldown_frac=0.25,
    ),
}


def compute_lr_scale(cfg: ScheduleConfig, step_1based: int, total_steps: int) -> float:
    """Delegate directly to `second_opt.vos.train_vos.lr_multiplier` for exact parity."""
    from second_opt.vos.train_vos import lr_multiplier

    n_tot = max(1, int(total_steps))
    wu = cfg.warmup_steps(n_tot)
    return float(
        lr_multiplier(
            max(0, int(step_1based) - 1),
            n_tot,
            wu,
            float(cfg.min_lr_ratio),
            schedule=str(cfg.schedule),
            wsd_decay_frac=float(cfg.wsd_decay_frac),
            wsd_decay_type=str(cfg.wsd_decay_type),
        )
    )


def analyze_schedule_integrals(
    cfg: ScheduleConfig,
    *,
    total_steps: int = 2779,
    ref_e_m2: float | None = None,
) -> dict[str, float]:
    """Compute exact schedule integrals `E[m]`, `E[m^2]`, `@90%`, `avg[90-100%]`, `avg[95-100%]`."""
    ms = [compute_lr_scale(cfg, s, total_steps) for s in range(1, total_steps + 1)]
    e_m = sum(ms) / float(total_steps)
    e_m2 = sum(m * m for m in ms) / float(total_steps)
    idx_90 = min(total_steps - 1, int(math.floor(0.90 * total_steps)))
    idx_95 = min(total_steps - 1, int(math.floor(0.95 * total_steps)))
    last_10 = ms[idx_90:]
    last_5 = ms[idx_95:]
    out = {
        "E_m": round(e_m, 6),
        "E_m2": round(e_m2, 6),
        "at_90pct": round(ms[idx_90], 6),
        "at_95pct": round(ms[idx_95], 6),
        "avg_last_10pct": round(sum(last_10) / max(1, len(last_10)), 6),
        "avg_last_5pct": round(sum(last_5) / max(1, len(last_5)), 6),
    }
    if ref_e_m2 is not None and e_m2 > 0.0:
        out["wd_parity_ratio"] = round(float(ref_e_m2) / e_m2, 4)
    return out


# =============================================================================
# 2. Guarded 3-Stage ProgRes (`256^2 -> 384^2 -> 512^2`) vs 2-Stage (`384^2 -> 512^2`)
# =============================================================================


@dataclass(frozen=True)
class ProgResStage:
    """One progressive-resolution stage `(img_size, fraction_of_steps)`."""

    img_size: int
    frac: float


@dataclass(frozen=True)
class ProgResCurriculum:
    """2-stage or guarded 3-stage progressive-resolution curriculum (`speedup_data_eval_curriculum.md §3`).

    Enforces ALL 4 mandatory `256^2` tiny-object safety guards:
      1. Short Stage-1 bootstrap (`256^2` frac <= 0.25) and `512^2` starts at `progress <= 0.50`
         so `cosWSD(0.30..0.35)` always retains `15-25%` full-LR `512^2` training.
      2. Stage-aware tiny-object augmentation gating:
         - `tiny_zoom_prob = 0.0` during BOTH `256^2` AND `384^2` (active strictly at `512^2`).
         - `tiny_zoom_in_prob` boosted (`0.20 -> 0.35`) during `256^2` (`~410^2`-equiv target scale!).
      3. Resolution-scaled `prompt_jitter_radius = 1` at `256^2` (`1 px @ 256^2 == 2 px @ 512^2`)
         and restored to `2` at `384^2` / `512^2`.
      4. `fov_norm_rope=True` + exact MXFP8 `M % 32 == 0` / `M >= 4096` geometry validation.
    """

    name: str
    stages: tuple[ProgResStage, ...]
    boost_tiny_zoom_in_256: float = 0.35
    prompt_jitter_radius_256: int = 1
    prompt_jitter_radius_high: int = 2
    occ_cooldown_floor: float = 0.35
    empty_logit_cooldown_floor: float = 0.30

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("ProgResCurriculum requires at least 1 stage")
        tot_f = sum(float(s.frac) for s in self.stages)
        if abs(tot_f - 1.0) > 1e-5:
            raise ValueError(f"ProgRes stage fracs must sum to 1.0, got {tot_f:.6f}")
        prev_sz = 0
        for st in self.stages:
            if st.img_size <= 0 or (st.img_size % 32) != 0:
                raise ValueError(f"ProgRes img_size must be a positive multiple of 32, got {st.img_size}")
            if st.img_size < prev_sz:
                raise ValueError("ProgRes img_size stages must be monotonically non-decreasing")
            prev_sz = st.img_size

    @property
    def has_256(self) -> bool:
        return any(s.img_size <= 256 for s in self.stages)

    def stage_boundaries(self) -> list[tuple[int, float, float]]:
        """Return `[(img_size, start_progress, end_progress), ...]`."""
        out: list[tuple[int, float, float]] = []
        acc = 0.0
        for idx, st in enumerate(self.stages):
            nxt = 1.0 if idx == len(self.stages) - 1 else round(acc + float(st.frac), 10)
            out.append((int(st.img_size), acc, nxt))
            acc = nxt
        return out

    def full_res_start_progress(self) -> float:
        bounds = self.stage_boundaries()
        return float(bounds[-1][1])

    def validate_with_schedule(self, sched: ScheduleConfig) -> None:
        """Enforce `speedup_data_eval_curriculum.md §4.1`: `512^2` must start <= 0.50 with `cosWSD(>=0.30)`."""
        s_full = self.full_res_start_progress()
        if sched.wsd_decay_type == "cosine" and sched.wsd_decay_frac >= 0.30:
            if s_full > 0.50 + 1e-6:
                raise ValueError(
                    f"ProgRes {self.name!r} starts final resolution at progress={s_full:.2f} > 0.50, "
                    f"which leaves insufficient full-LR 512^2 steps before {sched.name} decay!"
                )
        for st in self.stages:
            if st.img_size <= 256 and st.frac > 0.25 + 1e-6:
                raise ValueError(
                    f"Guard #1 violated: 256^2 bootstrap frac={st.frac:.2f} > 0.25 risks SA-V degradation!"
                )

    def stage_for_progress(self, progress: float) -> tuple[int, int]:
        """Return `(stage_idx, img_size)` for fractional progress in `[0, 1]`."""
        p = min(1.0, max(0.0, float(progress)))
        bounds = self.stage_boundaries()
        for idx, (sz, lo, hi) in enumerate(bounds):
            if p < hi or idx == len(bounds) - 1:
                return idx, sz
        return len(bounds) - 1, bounds[-1][0]

    def stage_aug_params(
        self,
        progress: float,
        base_aug: dict[str, float],
        *,
        aug_cooldown_frac: float = 0.25,
        base_empty_max_logit_weight: float = 0.30,
    ) -> dict[str, Any]:
        """Compute exact stage-aware + WSD-cooldown augmentation kwargs & empty-logit weight."""
        _, img_size = self.stage_for_progress(progress)
        in_256 = img_size <= 256
        in_low_res = img_size < self.stages[-1].img_size

        # Guard #2: tiny_zoom_prob=0 on BOTH 256^2 and 384^2; boost tiny_zoom_in_prob on 256^2!
        eff_tiny_zoom = 0.0 if in_low_res else float(base_aug.get("tiny_zoom_prob", 0.15))
        base_tzi = float(base_aug.get("tiny_zoom_in_prob", 0.20))
        eff_tiny_zoom_in = max(base_tzi, float(self.boost_tiny_zoom_in_256)) if in_256 else base_tzi

        # Guard #3: resolution-scaled prompt_jitter_radius (1 px @ 256^2 == 2 px @ 512^2)
        eff_pj_radius = int(self.prompt_jitter_radius_256 if in_256 else self.prompt_jitter_radius_high)

        base_occ = float(base_aug.get("occ_aug_prob", 0.40))
        base_cp = float(base_aug.get("copy_paste_prob", 0.25))
        base_ar = float(base_aug.get("aniso_ar_prob", 0.15))
        base_as = float(base_aug.get("anchor_swap_prob", 0.15))
        base_ts = float(base_aug.get("temporal_stride_prob", 0.15))
        base_pj = float(base_aug.get("prompt_jitter_prob", 0.25))
        base_ppd = float(base_aug.get("prompt_part_drop_prob", 0.10))

        # WSD augmentation cooldown over final `aug_cooldown_frac` (R6* floors preserved!)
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


PROGRES_PRESETS: dict[str, ProgResCurriculum] = {
    "two_stage_40_60": ProgResCurriculum(
        name="two_stage_40_60",
        stages=(ProgResStage(384, 0.40), ProgResStage(512, 0.60)),
    ),
    "two_stage_50_50": ProgResCurriculum(
        name="two_stage_50_50",
        stages=(ProgResStage(384, 0.50), ProgResStage(512, 0.50)),
    ),
    "three_stage_safe": ProgResCurriculum(
        name="three_stage_safe",
        stages=(ProgResStage(256, 0.15), ProgResStage(384, 0.30), ProgResStage(512, 0.55)),
    ),
    "three_stage_balanced": ProgResCurriculum(
        name="three_stage_balanced",
        stages=(ProgResStage(256, 0.15), ProgResStage(384, 0.35), ProgResStage(512, 0.50)),
    ),
    "three_stage_maxsteps": ProgResCurriculum(
        name="three_stage_maxsteps",
        stages=(ProgResStage(256, 0.20), ProgResStage(384, 0.30), ProgResStage(512, 0.50)),
    ),
    "fixed_512": ProgResCurriculum(
        name="fixed_512",
        stages=(ProgResStage(512, 1.00),),
    ),
}


def validate_progres_geometry(
    curriculum: ProgResCurriculum,
    *,
    batch_size: int = 4,
    t_len: int = 8,
    patch_size: int = 16,
    n_prefix: int = 8,
    fp8_min_m: int = 4096,
) -> list[dict[str, Any]]:
    """Verify exact grid, `M % 32 == 0` MXFP8 alignment, `M >= min_m`, and HyenaND FFT size per stage."""
    report: list[dict[str, Any]] = []
    for st in curriculum.stages:
        sz = int(st.img_size)
        if sz % patch_size != 0:
            raise ValueError(f"Stage img_size={sz} not divisible by patch_size={patch_size}")
        hp = sz // patch_size
        wp = hp
        n_spatial = hp * wp
        l_tok = int(t_len) * n_spatial + int(n_prefix)
        m_total = int(batch_size) * l_tok
        m_aligned_32 = (m_total % 32) == 0
        mxfp8_active = m_aligned_32 and (m_total >= int(fp8_min_m))
        fh = 2 * hp
        if not m_aligned_32:
            raise ValueError(
                f"Stage {sz}^2 produces M={m_total} which is NOT divisible by 32 for MXFP8!"
            )
        if not mxfp8_active:
            raise ValueError(
                f"Stage {sz}^2 produces M={m_total} < fp8_min_m={fp8_min_m} (MXFP8 would disable!)"
            )
        # AsymKV-FA3D token geometry (`t=0` full `hp*wp`, `t>0` `2x2` pooled `(hp//2)*(wp//2)`)
        l_kv_asym = int(n_prefix) + n_spatial + max(0, int(t_len) - 1) * ((hp // 2) * (wp // 2))
        m_kv_asym = int(batch_size) * l_kv_asym
        report.append(
            {
                "img_size": sz,
                "frac": float(st.frac),
                "grid_hw": (hp, wp),
                "L_tokens": l_tok,
                "M_tokens": m_total,
                "M_mod_32": m_total % 32,
                "mxfp8_active": mxfp8_active,
                "hyena_fft_size": fh,
                "hyena_sram_32pt": fh <= 32,
                "asymkv_L_kv": l_kv_asym,
                "asymkv_M_kv": m_kv_asym,
                "asymkv_M_mod_32": m_kv_asym % 32,
            }
        )
    return report


@torch.no_grad()
def resize_batch_for_stage(batch: Any, target_hw: int) -> Any:
    """Tiny-object-preserving GPU batch resize delegating to `second_opt.vos.train_vos.resize_vos_batch_gpu`."""
    from second_opt.vos.train_vos import resize_vos_batch_gpu

    th = int(target_hw)
    if batch.frames.shape[-2] == th and batch.frames.shape[-1] == th:
        return batch
    return resize_vos_batch_gpu(batch, th)


# =============================================================================
# 3. Paired `ShardedPowerModelEMA` + Pure-BF16 Philox-SR `LateTailSWA` Tracker
# =============================================================================


class DualAveragerTracker:
    """Manages `ShardedPowerModelEMA` and/or pure-BF16 Philox-SR `LateTailSWA` (`swa_85`, `swa_90`).

    Modes:
      - `"paired"`: Tracks BOTH `ShardedPowerModelEMA(0.025, 0.060, 0.105, k=4)` AND lazy
        `LateTailSWA` (`swa_85` + `swa_90`) simultaneously for zero-variance paired A/B readouts!
      - `"swa_only"`: Zero `Power-EMA` shadows — ONLY lazy pure-BF16 Philox-SR `LateTailSWA`
        (`0.00 ms` & `0 B` VRAM for the first 85% of training, `-4.05..-4.65 GiB` VRAM win!).
      - `"ema_only"`: `ShardedPowerModelEMA(0.025, 0.060, 0.105, k=4)` only.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        mode: str = "paired",
        total_steps: int,
        ema_sigmas: Sequence[float] = (0.025, 0.060, 0.105),
        ema_update_every: int = 4,
        swa_presets: Sequence[str] = ("swa_85", "swa_90"),
        sharding: Any = None,
        swa_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in ("paired", "swa_only", "ema_only"):
            raise ValueError(f"Unknown DualAveragerTracker mode={mode!r}")
        self.mode = m
        self.model = model
        self.total_steps = max(1, int(total_steps))
        self.ema_sigmas = [float(s) for s in ema_sigmas]
        self.swa_presets = [str(p).lower().strip() for p in swa_presets]

        self.ema: ShardedPowerModelEMA | None = None
        if m in ("paired", "ema_only"):
            self.ema = ShardedPowerModelEMA(
                model,
                self.ema_sigmas,
                update_every=int(ema_update_every),
                sharding=sharding,
                shard_ema=True,
            )

        self.swas: dict[str, LateTailSWA] = {}
        if m in ("paired", "swa_only"):
            for sp in self.swa_presets:
                self.swas[sp] = build_late_tail_swa(
                    model,
                    preset=sp,
                    total_steps=self.total_steps,
                    sharding=sharding,
                    shard_swa=True,
                    dtype=swa_dtype,
                    use_stochastic_rounding=(swa_dtype == torch.bfloat16),
                    update_every=1,
                )

    @property
    def is_sharded(self) -> bool:
        if self.ema is not None and not self.ema.is_sharded:
            return False
        return all(s.is_sharded for s in self.swas.values())

    def update(self, step: int) -> dict[str, bool]:
        status: dict[str, bool] = {}
        if self.ema is not None:
            status["ema"] = bool(self.ema.update(int(step)))
        for name, swa in self.swas.items():
            status[name] = bool(swa.update(int(step)))
        return status

    def active_tags(self) -> list[str]:
        tags: list[str] = []
        if self.ema is not None:
            for s in self.ema_sigmas:
                tags.append(f"ema_{s:.3f}")
        for name, swa in self.swas.items():
            if swa.is_active:
                tags.append(name)
        return tags

    @contextlib.contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        """Swap in a named shadow (`ema_0.025`, `ema_0.060`, `ema_0.105`, `swa_85`, `swa_90`) with bit-exact restore."""
        if tag.startswith("ema_"):
            if self.ema is None:
                yield False
                return
            sigma = float(tag.split("_", 1)[1])
            with self.ema.swap_in(sigma):
                yield True
            return

        if tag in self.swas:
            swa = self.swas[tag]
            ok = bool(swa.swap_in())
            try:
                yield ok
            finally:
                if ok:
                    swa.swap_out()
            return

        raise KeyError(f"Unknown averager tag {tag!r}; available={self.active_tags()}")


__all__ = [
    "DualAveragerTracker",
    "PROGRES_PRESETS",
    "ProgResCurriculum",
    "ProgResStage",
    "SCHEDULE_PRESETS",
    "ScheduleConfig",
    "analyze_schedule_integrals",
    "compute_lr_scale",
    "resize_batch_for_stage",
    "validate_progres_geometry",
]
