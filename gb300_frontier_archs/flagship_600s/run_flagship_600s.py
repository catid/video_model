#!/usr/bin/env python3
"""Grand `600s` (`walnut`-Horizon!) 5-Arm Flagship Showdown (`#257`).

Benchmarks our top 5 verified Gen-7 architectures side-by-side at full **`600s` iso-time**
(`~3,800–4,900` steps — matching `walnut`'s 8x B300 `600s` horizon!) with BOTH:
  - Full **`1,883`-clip `T=8` Dual-Val** (`Primary 598` + `Custom 1,285` across `26` domains,
    `Raw + Occ@0.50 + HMM-Bayes` across all 6 weight sets `live`, `ema_0.025/0.060/0.105`,
    `swa_85/90`), AND
  - Full **`598`-clip Native `T=16` Long-Horizon Stress Eval** (`gap1/gap2/1st-fr reappear_J`,
    `crossing_JF`, `double_occ_reappear`, `cut_reentry`, `absent_empty_acc`, `raw_temporal_drift`)
    on BOTH `live` AND `best_pri_hmm_tag`!

The 5 Locked Flagship Arms (`seed=42`, `mbs=4`, `17/17` original `GroupNorm` intact, `0` `RMSNorm2D`,
`0` eval leaks, `1.0000x` 8-GPU ZeRO-1, `0` checkpoints on `/home`):
  1. **`flagship0_ctrl_600s`**: Exact `arm0_ctrl` baseline (`corrgdn2_v2_2048_l8`, S7 Pure Lossless,
     `sqrtWSD(0.22)`, `384^2(40%) -> 512^2(60%)`).
  2. **`flagship1_ult2_nvfp4_sprint_600s`**: #1 SPRINT `ult2_s9_nvfp4_cudnn_fp8_sprint`
     (`SPRINT 3:1` + `S9` + `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA` + `20%` dense cd + `10%` BF16 cd + W1).
  3. **`flagship2_ult3_nvfp4_dense_asymkv_600s`**: #1 All-Time 5/5 Grand Slam 100% Dense-Query Zero-Token-Drop
     `ult3_s9_nvfp4_cudnn_fp8_dense_asymkv` (`corrgdn2_v2` + `S9` + `Fused AsymKV(min_hw=24)` +
     `NVFP4[0..6]` + `4x cuDNN 9.26 FP8 SDPA` + `10%` BF16 cd + W1).
  4. **`flagship3_arm5_unified_t16_600s`**: #1 Unified `T=8 + T=16` `t16_arm5_sprint_s8_fwd_interleave50`
     (`SPRINT 2:2` + `S9` + `fwd_interleave50` + `20%` dense cd + `paired` EMA/SWA + W1).
  5. **`flagship4_yaad_s9_600s`**: #1 Fast-Weight Memory `yaad_arm6_s9_fused_asymkv_gn`
     (`CorrYaad-ETTT` + `YaadCUDAGraph` + `S9` + `Fused AsymKV(min_hw=24)` + W1).

Examples:
    # 1. Zero-GPU compliance, GroupNorm-intact, zero-leakage, & MXFP8 geometry audit (all 5 arms):
    "$GB300_PYTHON" gb300_frontier_archs/flagship_600s/run_flagship_600s.py --dry-run

    # 2. Single 600s iso-time flagship arm (STRICTLY ONE arm per gpu_lock.sh hold, zero checkpoints!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/flagship_600s/run_flagship_600s.py \
      --arm flagship0_ctrl_600s --budget-s 600 --seed 42 \
      --out gb300_frontier_archs/flagship_600s/results/flagship0_ctrl_600s.json

    # 3. Render exact JSON-sourced Markdown leaderboard from completed results:
    "$GB300_PYTHON" gb300_frontier_archs/flagship_600s/run_flagship_600s.py \
      --render-report gb300_frontier_archs/flagship_600s/results \
      --md-out gb300_frontier_archs/flagship_600s/results/FLAGSHIP_600S_RESULTS.md
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.sprint_vos import is_sprint_active, set_sprint_active
from gb300_speedup_lab.compile_stem.trunk_cudagraph import get_trunk_cudagraph_stats
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import set_cudnn_fp8_attn_enabled
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    compute_arch_step_loss,
)
from gb300_frontier_archs.deltatok_v5_active.sprint_champion_showdown import (
    _compute_blended_stage_ms,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import (
    ULTIMATE_S9_SPECS,
    _cleanup_graphs,
    _count_norm_types,
    _scoped_sprint_sdpa_override,
    build_ultimate_s9_stack,
    run_ultimate_dry_run_audit,
    run_ultimate_pilot_timing,
)
from gb300_frontier_archs.miras_yaad_ettt.run_yaad_ablation import (
    YAAD_ABLATION_ARMS,
    run_yaad_arm,
)
from gb300_frontier_archs.synthetic_t16.curriculum import HORIZON_PRESETS
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.synthetic_t16.run_t16_ablation import (
    _build_model_by_name,
    run_t16_ablation,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    TRANSFER_ABLATION_ARMS,
    audit_model_compliance,
    build_ablation_stack,
)
from gb300_frontier_archs.transfer_ablations.run_transfer_ablations import (
    _calibrate_arm_step_ms,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

DEFAULT_FLAGSHIP_TMP_DIR = "/dev/shm/gb300_tmp/flagship_600s"


# =============================================================================
# 1. Declarative 5-Arm `600s` Flagship Registry (`#257`)
# =============================================================================


@dataclass(frozen=True)
class FlagshipArmSpec:
    """Declarative specification for one `600s` walnut-horizon flagship arm."""

    name: str
    role: str
    backend: str  # "ctrl_s7" | "ultimate_s9" | "t16_unified_s9" | "yaad_s9"
    source_arm: str
    model_name: str
    description: str
    default_budget_s: float = 600.0
    t16_model_name: str = ""
    t16_curriculum_name: str = ""
    t16_sprint_dense_cooldown_frac: float = 0.0


FLAGSHIP_600S_ARMS: dict[str, FlagshipArmSpec] = {
    "flagship0_ctrl_600s": FlagshipArmSpec(
        name="flagship0_ctrl_600s",
        role="Control Baseline (S7)",
        backend="ctrl_s7",
        source_arm="arm0_ctrl",
        model_name="corrgdn2_v2_2048_l8",
        description=(
            "Exact arm0_ctrl control baseline at 600s iso-time: corrgdn2_v2_2048_l8 (17/17 GroupNorm), "
            "S7 Pure Lossless, sqrtWSD(0.22, min=0.02), 384^2(40%)->512^2(60%), attn_wd=0.015, "
            "aux_lr=9e-4, paired EMA+SWA"
        ),
    ),
    "flagship1_ult2_nvfp4_sprint_600s": FlagshipArmSpec(
        name="flagship1_ult2_nvfp4_sprint_600s",
        role="#1 SPRINT (ult2: NVFP4 + cuDNN FP8 + SPRINT 3:1)",
        backend="ultimate_s9",
        source_arm="ult2_s9_nvfp4_cudnn_fp8_sprint",
        model_name="corrgdn2_sprint_2h4g2a_2048_l8",
        description=(
            "#1 SPRINT ult2_s9_nvfp4_cudnn_fp8_sprint at 600s iso-time: SPRINT 3:1 (20% dense cd) + "
            "S9 (P1-K6 Lossless GroupNorm + TrunkCUDAGraph + hyena_loss_wave3) + NVFP4 MLPs[0..6] "
            "(RHT+SR, min_m=10000) + 2x cuDNN 9.26 FP8 SDPA + last-10% BF16 cd + W1 winners + paired EMA/SWA"
        ),
    ),
    "flagship2_ult3_nvfp4_dense_asymkv_600s": FlagshipArmSpec(
        name="flagship2_ult3_nvfp4_dense_asymkv_600s",
        role="#1 Overall 100% Dense-Query (ult3: NVFP4 + cuDNN FP8 + AsymKV)",
        backend="ultimate_s9",
        source_arm="ult3_s9_nvfp4_cudnn_fp8_dense_asymkv",
        model_name="corrgdn2_v2_2048_l8",
        description=(
            "#1 All-Time 5/5 Grand Slam 100% Dense-Query Zero-Token-Drop ult3_s9_nvfp4_cudnn_fp8_dense_asymkv "
            "at 600s iso-time: corrgdn2_v2_2048_l8 + S9 (P1-K6 Lossless GroupNorm + Fused AsymKV-FA3D(min_hw=24) "
            "+ TrunkCUDAGraph + hyena_loss_wave3) + NVFP4 MLPs[0..6] (RHT+SR, min_m=10000, MRO-composed with "
            "FusedAsymKV) + 4x cuDNN 9.26 FP8 SDPA (L_kv=2824) + last-10% BF16 cd + W1 winners + paired EMA/SWA"
        ),
    ),
    "flagship3_arm5_unified_t16_600s": FlagshipArmSpec(
        name="flagship3_arm5_unified_t16_600s",
        role="#1 Unified T=8 + T=16 (SPRINT 2:2 + Fwd-Interleave50)",
        backend="t16_unified_s9",
        source_arm="t16_arm5_sprint_s8_fwd_interleave50",
        model_name="corrgdn2_sprint_2h2g4a_2048_l8",
        description=(
            "#1 Unified T=8 + T=16 t16_arm5_sprint_s8_fwd_interleave50 at 600s iso-time: "
            "SPRINT 2:2 (20% dense cd) + S9 (P1-K6 Lossless GroupNorm + TrunkCUDAGraph(max_stages=2) + "
            "vos_loss_wave3(max_entries=4)) + r7_4stage_15_25_45_15_fwd_interleave50 (50% native forward "
            "T=8 / 50% Synthetic-T16 p_clean_long=0.15) + W1 winners + paired EMA/SWA"
        ),
        t16_model_name="corrgdn2_sprint_2h2g4a_2048_l8",
        t16_curriculum_name="r7_4stage_15_25_45_15_fwd_interleave50",
        t16_sprint_dense_cooldown_frac=0.20,
    ),
    "flagship4_yaad_s9_600s": FlagshipArmSpec(
        name="flagship4_yaad_s9_600s",
        role="#1 Fast-Weight Memory (CorrYaad-ETTT + YaadCG + S9)",
        backend="yaad_s9",
        source_arm="yaad_arm6_s9_fused_asymkv_gn",
        model_name="corryaad_ettt_2048_l8",
        description=(
            "#1 Fast-Weight Memory yaad_arm6_s9_fused_asymkv_gn at 600s iso-time: "
            "corryaad_ettt_2048_l8 (MIRAS-Yaad + ETTT) + YaadCUDAGraph + S9 (P1-K6 Lossless GroupNorm + "
            "Fused AsymKV-FA3D(min_hw=24)) + W1 winners (cosWSD 0.30, attn_wd=0.008, aux_lr=1.35e-3, "
            "256^2->384^2->512^2) + R7-3A vis TF + paired EMA/SWA"
        ),
    ),
}


def _assert_groupnorm_intact(model: nn.Module) -> dict[str, int]:
    counts = _count_norm_types(model)
    if counts["groupnorm_count"] <= 0 or counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm-intact guardrail violated: {counts}")
    return counts


def _validate_s10_flag(use_s10_wave5: bool) -> None:
    """Fail fast until Track 1 Wave 5 (`S10`) is committed & wired BEFORE `apply_regional_compile`."""
    if use_s10_wave5:
        raise ValueError(
            "use_s10_wave5=True is reserved for post-commit S10 integration (must run BEFORE "
            "apply_regional_compile across all stacks); keep use_s10_wave5=False for verified S7/S9 runs."
        )


# =============================================================================
# 2. Unified Dual-Val (`1,883` Clips) + Native `T=16` Stress Eval (`598` Clips)
# =============================================================================


def _run_unified_eval(
    raw_model: nn.Module,
    *,
    criterion: Any,
    averagers: Any,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run BOTH full `1,883`-clip `T=8` Dual-Val AND `598`-clip native `T=16` Stress Eval."""
    # Safety check: ensure SPRINT sparse mode and cuDNN FP8 SDPA are OFF during eval
    if is_sprint_active(raw_model):
        set_sprint_active(raw_model, False)
    set_cudnn_fp8_attn_enabled(raw_model, False)

    pri_split = CachedVOSValSplit(
        primary_val_manifest, batch_size=int(val_batch_size), max_batches=val_max_batches
    )
    cust_split = CachedVOSValSplit(
        custom_val_manifest, batch_size=int(val_batch_size), max_batches=val_max_batches
    )
    dual_val_res = evaluate_full_dual_val(
        raw_model,
        criterion=criterion,
        averagers=averagers,
        primary_split=pri_split,
        custom_split=cust_split,
        device=device,
    )

    t16_pri_split = (
        pri_split
        if int(t16_val_batch_size) == int(val_batch_size)
        else CachedVOSValSplit(
            primary_val_manifest, batch_size=int(t16_val_batch_size), max_batches=val_max_batches
        )
    )
    t16_eval_res: dict[str, Any] = {
        "live": evaluate_long_horizon_t16(
            raw_model,
            val_split=t16_pri_split,
            synth_config="default_r7",
            target_t=16,
            seed=2026,
            device=device,
        )
    }
    best_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
    if best_tag != "live" and best_tag in averagers.active_tags():
        with averagers.swap_in_tag(best_tag) as swapped:
            if swapped:
                t16_eval_res[best_tag] = evaluate_long_horizon_t16(
                    raw_model,
                    val_split=t16_pri_split,
                    synth_config="default_r7",
                    target_t=16,
                    seed=2026,
                    device=device,
                )
    return dual_val_res, t16_eval_res


# =============================================================================
# 3. Normalized Summary Builder & Exact JSON-Sourced Markdown Report Generator
# =============================================================================


def build_flagship_summary(
    spec: FlagshipArmSpec,
    raw_res: dict[str, Any],
    *,
    budget_s: float | None,
) -> dict[str, Any]:
    """Extract a uniform cross-arm summary block from any of the 4 underlying arm schemas."""
    dv = raw_res.get("dual_val") or {}
    dv_hl = dv.get("headline") or {}
    ws = dv.get("weight_sets") or {}
    live_pri = (ws.get("live") or {}).get("primary") or {}
    live_cust = (ws.get("live") or {}).get("custom") or {}
    best_hmm_tag = str(dv_hl.get("best_pri_hmm_tag", "live"))
    best_hmm_pri = (ws.get(best_hmm_tag) or {}).get("primary") or {}
    best_hmm_pd = best_hmm_pri.get("per_dataset_JF") or {}
    live_pd = live_pri.get("per_dataset_JF") or {}

    t16 = raw_res.get("long_horizon_t16_eval") or {}
    t16_live = t16.get("live") or {}
    t16_best = t16.get(best_hmm_tag) or t16_live
    t16_live_lr = t16_live.get("long_horizon_raw") or {}
    t16_live_lo = t16_live.get("long_horizon_occ50") or {}
    t16_best_lr = t16_best.get("long_horizon_raw") or {}

    cd_recomp = raw_res.get("cooldown_recompiles")
    if cd_recomp is None:
        cd_recomp = raw_res.get("bf16_cooldown_recompiles", 0)

    train_s = raw_res.get("train_s")
    if train_s is None:
        train_s = raw_res.get("train_wall_s")
    wall_s = raw_res.get("wall_s")
    if wall_s is None:
        wall_s = raw_res.get("total_wall_s")

    return {
        "arm": spec.name,
        "role": spec.role,
        "source_arm": spec.source_arm,
        "model_name": spec.model_name,
        "budget_s": budget_s,
        "total_steps": raw_res.get("total_steps"),
        "train_s": train_s,
        "wall_s": wall_s,
        "peak_vram_gib": raw_res.get("peak_vram_gib"),
        "norm_counts": raw_res.get("norm_counts"),
        "stage_median_ms": raw_res.get("stage_median_ms"),
        "cooldown_recompiles": cd_recomp,
        "zero_leakage": bool(raw_res.get("zero_leakage", True)),
        "max_restore_diff": dv.get("max_restore_diff"),
        "t8_headline": {
            "best_pri_raw_tag": dv_hl.get("best_pri_raw_tag"),
            "best_pri_raw_JF": dv_hl.get("best_pri_raw_JF"),
            "best_pri_occ50_JF": dv_hl.get("best_pri_occ50_JF"),
            "best_pri_hmm_tag": best_hmm_tag,
            "best_pri_hmm_JF": dv_hl.get("best_pri_hmm_JF"),
            "live_davis17": live_pd.get("davis2017"),
            "live_lvos_v2": live_pd.get("lvos_v2"),
            "live_sav": live_pd.get("sav"),
            "best_hmm_davis17": best_hmm_pd.get("davis2017"),
            "best_hmm_lvos_v2": best_hmm_pd.get("lvos_v2"),
            "best_hmm_sav": best_hmm_pd.get("sav"),
            "live_reappear_J": live_pri.get("reappear_J"),
            "best_hmm_reappear_J": best_hmm_pri.get("reappear_J"),
            "live_occ_f1": live_pri.get("occ_f1"),
            "best_cust_raw_tag": dv_hl.get("best_cust_raw_tag"),
            "best_cust_macro_JF": dv_hl.get("best_cust_macro_JF"),
            "best_cust_micro_JF": dv_hl.get("best_cust_micro_JF"),
            "live_cust_macro_JF": live_cust.get("raw_JF"),
            "live_cust_micro_JF": live_cust.get("raw_micro_JF"),
        },
        "t16_headline": {
            "live_raw_JF": t16_live.get("raw_JF"),
            "live_occ50_JF": t16_live.get("occ50_JF"),
            "live_hmm_JF": t16_live.get("hmm_bayes_best_JF"),
            "live_reappear_J": t16_live.get("raw_reappear_J"),
            "live_gap1_reappear_J": t16_live_lr.get("gap1_reappear_J"),
            "live_gap2_reappear_J": t16_live_lr.get("gap2_reappear_J"),
            "live_crossing_JF_occ50": t16_live_lo.get("crossing_JF"),
            "live_double_occ_occ50": (t16_live_lo.get("per_mode_JF") or {}).get("double_occ_reappear"),
            "live_cut_reentry_occ50": (t16_live_lo.get("per_mode_JF") or {}).get("cut_reentry"),
            "live_drift": t16_live.get("raw_temporal_drift"),
            "best_tag": best_hmm_tag,
            "best_hmm_JF": t16_best.get("hmm_bayes_best_JF"),
            "best_reappear_J": t16_best.get("raw_reappear_J"),
            "best_gap2_reappear_J": t16_best_lr.get("gap2_reappear_J"),
            "best_drift": t16_best.get("raw_temporal_drift"),
        },
    }


def _pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_ms(d: Any) -> str:
    if not isinstance(d, dict) or not d:
        return "—"
    return " / ".join(f"{k}:{float(v):.1f}" for k, v in d.items())


def render_flagship_report_md(results_dir: str | Path) -> str:
    """Generate exact JSON-sourced `FLAGSHIP_600S_RESULTS.md` from all completed `flagship*.json`."""
    rdir = Path(results_dir)
    rows: list[tuple[FlagshipArmSpec, dict[str, Any], dict[str, Any]]] = []
    for name, spec in FLAGSHIP_600S_ARMS.items():
        p = rdir / f"{name}.json"
        if p.exists():
            data = json.loads(p.read_text())
            summ = data.get("flagship_summary") or build_flagship_summary(
                spec, data, budget_s=data.get("budget_s", 600.0)
            )
            rows.append((spec, data, summ))

    lines: list[str] = [
        "# Grand `600s` (`walnut`-Horizon!) 5-Arm Flagship Showdown Results",
        "",
        "> **Protocol:** `gemini1` `1x NVIDIA GB300 256GB`, exact `600s` iso-time budget, `seed=42`, `mbs=4`, "
        "`17/17` original `GroupNorm` intact (`0` `RMSNorm2D`), `0` eval leakage, `1.0000x` 8-GPU ZeRO-1, "
        "`0` checkpoints on `/home`. Every arm is evaluated on BOTH full `1,883`-clip `T=8` Dual-Val "
        "(`Primary 598` + `Custom 1,285` / `26` domains, 6 weight tags) AND `598`-clip native `T=16` Stress Eval.",
        "",
        "## 1. Standard `T=8` Dual-Val Leaderboard (`600s` Iso-Time)",
        "",
        "| Arm | Role | Steps | Peak VRAM | Pri Raw (best) | Pri Occ@0.50 | Pri HMM-Bayes (best) | `DAVIS / LVOS / SA-V` (`live`) | Cust Macro / Micro (best) | CD Recomp |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for spec, _data, s in rows:
        t8 = s["t8_headline"]
        dls = f"{_pct(t8.get('live_davis17'))} / {_pct(t8.get('live_lvos_v2'))} / {_pct(t8.get('live_sav'))}"
        cust = f"{_pct(t8.get('best_cust_macro_JF'))} / {_pct(t8.get('best_cust_micro_JF'))}"
        vram = f"{float(s['peak_vram_gib']):.2f} GiB" if s.get("peak_vram_gib") is not None else "—"
        hmm_tag = t8.get("best_pri_hmm_tag") or "—"
        lines.append(
            f"| **`{spec.name}`** | {spec.role} | `{s.get('total_steps')}` | `{vram}` | "
            f"`{_pct(t8.get('best_pri_raw_JF'))}` | `{_pct(t8.get('best_pri_occ50_JF'))}` | "
            f"**`{_pct(t8.get('best_pri_hmm_JF'))}`** (`{hmm_tag}`) | {dls} | {cust} | `{s.get('cooldown_recompiles')}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Native `T=16` Long-Horizon Stress Eval (`598` Primary Clips)",
            "",
            "| Arm | `T=16` Raw (`live`) | `T=16` Occ@0.50 (`live`) | `T=16` HMM (`live` / `best`) | `reappear_J` (`live` / `best`) | `gap2` (`live` / `best`) | `crossing` / `double_occ` / `cut_reentry` (Occ50) | `drift` (`live` / `best`) |",
            "|---|---:|---:|---|---|---|---|---|",
        ]
    )
    for spec, _data, s in rows:
        t16 = s["t16_headline"]
        dl = t16.get("live_drift")
        db = t16.get("best_drift")
        drift_s = (
            f"`{float(dl):+.4f}` / `{float(db):+.4f}`"
            if (dl is not None and db is not None)
            else "—"
        )
        modes = (
            f"{_pct(t16.get('live_crossing_JF_occ50'))} / "
            f"{_pct(t16.get('live_double_occ_occ50'))} / "
            f"{_pct(t16.get('live_cut_reentry_occ50'))}"
        )
        lines.append(
            f"| **`{spec.name}`** | `{_pct(t16.get('live_raw_JF'))}` | `{_pct(t16.get('live_occ50_JF'))}` | "
            f"`{_pct(t16.get('live_hmm_JF'))}` / **`{_pct(t16.get('best_hmm_JF'))}`** | "
            f"`{_pct(t16.get('live_reappear_J'))}` / **`{_pct(t16.get('best_reappear_J'))}`** | "
            f"`{_pct(t16.get('live_gap2_reappear_J'))}` / `{_pct(t16.get('best_gap2_reappear_J'))}` | "
            f"{modes} | {drift_s} |"
        )

    lines.extend(
        [
            "",
            "## 3. Systems Timing Summary",
            "",
            "| Arm | `train_s` | `wall_s` | Stage Median (ms) | `zero_leakage` | `max_restore_diff` |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    for spec, _data, s in rows:
        ts = f"{float(s['train_s']):.1f}s" if s.get("train_s") is not None else "—"
        ws_s = f"{float(s['wall_s']):.1f}s" if s.get("wall_s") is not None else "—"
        lines.append(
            f"| **`{spec.name}`** | `{ts}` | `{ws_s}` | `{_fmt_ms(s.get('stage_median_ms'))}` | "
            f"`{s.get('zero_leakage')}` | `{s.get('max_restore_diff')}` |"
        )
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# 4. Zero-GPU Dry-Run Compliance, GroupNorm-Intact, Zero-Leakage, & Geometry Audit
# =============================================================================


def run_flagship_dry_run_audit(
    arms: Sequence[str] | None = None,
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU audit of ALL 5 `600s` flagship arms on `meta` device + leakage firewall."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    tr_p, pri_p, cust_p = Path(train_manifest), Path(primary_val_manifest), Path(custom_val_manifest)
    leak_report: dict[str, Any] = {"zero_leakage_verified": False, "skipped": True}
    if tr_p.exists() and pri_p.exists() and cust_p.exists():
        leak_report = verify_zero_eval_leakage(tr_p, [pri_p, cust_p], raise_on_leak=True)

    selected = list(arms) if arms else list(FLAGSHIP_600S_ARMS.keys())
    ult_names = [
        FLAGSHIP_600S_ARMS[n].source_arm
        for n in selected
        if FLAGSHIP_600S_ARMS[n].backend == "ultimate_s9"
    ]
    ult_audit = run_ultimate_dry_run_audit(ult_names) if ult_names else {}

    arm_reports: dict[str, Any] = {}
    for name in selected:
        spec = FLAGSHIP_600S_ARMS[name]
        if spec.backend == "ultimate_s9":
            rep = dict(ult_audit[spec.source_arm])
            assert rep["norm_counts"]["rmsnorm2d_count"] == 0
            assert rep["norm_counts"]["groupnorm_count"] > 0
            arm_reports[name] = {
                "role": spec.role,
                "source_arm": spec.source_arm,
                "model_name": spec.model_name,
                "norm_counts": rep["norm_counts"],
                "fused_gn_gelu": rep.get("fused_gn_gelu"),
                "compliance": rep["compliance"],
                "fp8_conversion": rep["fp8_conversion"],
                "nvfp4_blocks": int(rep.get("nvfp4_block_count", 0)),
                "fused_norm2_nvfp4_blocks": int(rep.get("fused_norm2_nvfp4_block_count", 0)),
                "asymkv_nvfp4_blocks_upgraded": int(rep.get("asymkv_nvfp4_blocks_upgraded", 0)),
                "cudnn_fp8_sdpa": rep.get("cudnn_fp8_sdpa", {}),
                "asymkv_fused_mxfp8": rep.get("asymkv_fused_mxfp8", {}),
                "geometry": rep["geometry"],
            }
        elif spec.backend == "ctrl_s7":
            ctrl = TRANSFER_ABLATION_ARMS[spec.source_arm]
            sched = ctrl.schedule_cfg()
            curr = ctrl.progres_cfg()
            curr.validate_with_schedule(sched)
            geom = validate_progres_geometry(curr, batch_size=4, t_len=8, n_prefix=8)
            with torch.device("meta"):
                m = build_vos_model(
                    ctrl.model_preset, t_len=8, img_size=512, hyena_backend="pytorch", fov_norm_rope=True
                )
                norm_counts = _assert_groupnorm_intact(m)
                fp8_conv = convert_vos_trunk_to_fp8(
                    m,
                    FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn"),
                )
                comp = audit_model_compliance(m, partition_vos_model(m))
            arm_reports[name] = {
                "role": spec.role,
                "source_arm": spec.source_arm,
                "model_name": spec.model_name,
                "norm_counts": norm_counts,
                "compliance": comp,
                "fp8_conversion": fp8_conv,
                "geometry": geom,
            }
        elif spec.backend == "t16_unified_s9":
            curr = HORIZON_PRESETS[spec.t16_curriculum_name]
            sched = SCHEDULE_PRESETS["cos_wsd_30_d2z"]
            curr.validate_with_schedule(sched)
            geom = curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
            with torch.device("meta"):
                m, fp8_fn, _ = _build_model_by_name(spec.t16_model_name, device=torch.device("meta"))
                gn_rep = patch_fused_groupnorm_stem_decoder(m)
                norm_counts = _assert_groupnorm_intact(m)
                fp8_conv = fp8_fn(
                    m,
                    FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn"),
                )
                comp = audit_model_compliance(m, partition_vos_model(m))
            arm_reports[name] = {
                "role": spec.role,
                "source_arm": spec.source_arm,
                "model_name": spec.model_name,
                "norm_counts": norm_counts,
                "fused_gn_gelu": {
                    "patched_conv_gn_act": gn_rep.patched_conv_gn_act,
                    "patched_groupnorms": gn_rep.patched_groupnorms,
                },
                "compliance": comp,
                "fp8_conversion": fp8_conv,
                "geometry": geom,
            }
        elif spec.backend == "yaad_s9":
            from gb300_frontier_archs.miras_yaad_ettt import (
                build_corryaad_ettt_2048_l8,
                convert_corryaad_trunk_to_fp8,
            )
            from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d
            from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8

            yaad_arm = YAAD_ABLATION_ARMS[spec.source_arm]
            sched = SCHEDULE_PRESETS[yaad_arm.schedule_name]
            yaad_arm.curriculum.validate_with_schedule(sched)
            geom = yaad_arm.curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
            with torch.device("meta"):
                m = build_corryaad_ettt_2048_l8(t_len=8, img_size=512, hyena_backend="pytorch")
                patch_asymkv_fa3d(m, pool_mode="avg")
                gn_rep = patch_fused_groupnorm_stem_decoder(m)
                norm_counts = _assert_groupnorm_intact(m)
                fp8_conv = convert_corryaad_trunk_to_fp8(
                    m,
                    FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn"),
                )
                asym_rep = patch_asymkv_fused_mxfp8(m, min_hw=24, fuse_norm2=True)
                comp = audit_model_compliance(m, partition_vos_model(m))
            arm_reports[name] = {
                "role": spec.role,
                "source_arm": spec.source_arm,
                "model_name": spec.model_name,
                "norm_counts": norm_counts,
                "fused_gn_gelu": {
                    "patched_conv_gn_act": gn_rep.patched_conv_gn_act,
                    "patched_groupnorms": gn_rep.patched_groupnorms,
                },
                "asymkv_fused_mxfp8": asym_rep,
                "compliance": comp,
                "fp8_conversion": fp8_conv,
                "geometry": geom,
            }
        else:
            raise ValueError(f"Unknown backend={spec.backend!r}")

    return {"leakage": leak_report, "arms": arm_reports}


# =============================================================================
# 5. Arm Execution Engines (Exact Audited Stacks + Unified Dual-Val & T=16 Eval)
# =============================================================================


def _run_ctrl_flagship(
    spec: FlagshipArmSpec,
    *,
    steps: int | None,
    budget_s: float | None,
    seed: int,
    train_manifest: str | Path,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    skip_val: bool,
    tmp_dir: str | Path,
) -> dict[str, Any]:
    """Run `flagship0_ctrl_600s` (exact `arm0_ctrl` S7 baseline + Dual-Val + native `T=16` eval)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = TRANSFER_ABLATION_ARMS[spec.source_arm]
    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_stage_ms: dict[int, float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_ablation_stack(
            arm, total_steps=100, batch_size=4, device=device, seed=seed, use_s7_lossless=True
        )
        probe_pref = _build_train_prefetcher(
            train_manifest, batch_size=4, device=device, seed=seed + 777, augment=True
        )
        try:
            calib_stage_ms = _calibrate_arm_step_ms(probe, probe_pref)
        finally:
            probe_pref.close()
            _cleanup_graphs(probe.raw_model, probe.criterion, clear_fp8_sdpa=False)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        blended_calib_ms = sum(
            float(st.frac) * float(calib_stage_ms[st.img_size]) for st in arm.progres_cfg().stages
        )
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()
    bundle = build_ablation_stack(
        arm, total_steps=total_steps, batch_size=4, device=device, seed=seed, use_s7_lossless=True
    )
    norm_counts = _assert_groupnorm_intact(bundle.raw_model)

    prefetcher = _build_train_prefetcher(
        train_manifest, batch_size=4, device=device, seed=seed, augment=True
    )
    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
    curriculum = bundle.curriculum
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    c_before_cd = 0
    cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None
    stage_step_ms: dict[int, list[float]] = {st.img_size: [] for st in curriculum.stages}
    stage_steady_recompiles: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_seen_steps: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_lock_compile: dict[int, int] = {}
    losses: list[float] = []

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            aug_p = curriculum.stage_aug_params(
                progress,
                R6_STAR_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
            )
            cur_sz = int(aug_p["img_size"])
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if hasattr(prefetcher, "set_aug_probs"):
                prefetcher.set_aug_probs(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                )
            if (not in_bf16_cooldown) and step >= cooldown_start:
                c_before_cd = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(
                    raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                )
                in_bf16_cooldown = True

            batch = resize_batch_for_stage(prefetcher.next_batch(), cur_sz)
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra: dict[str, Any] = {}
                if accepts_corr_aux and corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                    extra["corr_aux_weight"] = sc["corr_aux_weight"]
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
            loss.backward()
            zclip.clip(raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step)
            ev1.record()
            ev1.synchronize()
            step_ms = float(ev0.elapsed_time(ev1))
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {spec.name} at step {step}: {loss_f}")
            losses.append(loss_f)
            stage_seen_steps[cur_sz] += 1
            seen = stage_seen_steps[cur_sz]
            if seen == 2:
                stage_lock_compile[cur_sz] = dynamo_compile_count()
            elif seen > 2:
                if cur_sz in stage_lock_compile and not in_bf16_cooldown:
                    stage_steady_recompiles[cur_sz] = max(
                        stage_steady_recompiles[cur_sz],
                        dynamo_compile_count() - stage_lock_compile[cur_sz],
                    )
                if not in_bf16_cooldown:
                    stage_step_ms[cur_sz].append(step_ms)
        if in_bf16_cooldown:
            cooldown_recompiles = dynamo_compile_count() - c_before_cd
    finally:
        prefetcher.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    _cleanup_graphs(raw_model, criterion, clear_fp8_sdpa=False)
    torch.cuda.empty_cache()

    dual_val_res = None
    t16_eval_res = None
    if not skip_val:
        dual_val_res, t16_eval_res = _run_unified_eval(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            device=device,
        )

    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": spec.name,
        "source_arm": spec.source_arm,
        "description": spec.description,
        "model_name": spec.model_name,
        "budget_s": budget_s,
        "total_steps": total_steps,
        "train_s": round(train_s, 3),
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "norm_counts": norm_counts,
        "compliance": bundle.compliance,
        "opt_hyperparams": bundle.opt_hyperparams,
        "calib_stage_ms": {str(k): v for k, v in calib_stage_ms.items()} if calib_stage_ms else None,
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_steps": {f"{k}_T8": int(c) for k, c in stage_seen_steps.items()},
        "stage_steady_recompiles": {f"{k}_T8": int(c) for k, c in stage_steady_recompiles.items()},
        "stage_median_ms": {
            f"{k}_T8": round(statistics.median(v), 3)
            for k, v in stage_step_ms.items()
            if v
        },
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "all_finite": all(math.isfinite(x) for x in losses),
        "zero_leakage": True,
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _run_ultimate_flagship(
    spec: FlagshipArmSpec,
    *,
    steps: int | None,
    budget_s: float | None,
    seed: int,
    train_manifest: str | Path,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    skip_val: bool,
    tmp_dir: str | Path,
) -> dict[str, Any]:
    """Run `flagship1_ult2_nvfp4_sprint_600s` or `flagship2_ult3_nvfp4_dense_asymkv_600s` + Dual-Val + T=16."""
    from second_opt.vos.train_vos import set_lr_scale

    ult_spec = ULTIMATE_S9_SPECS[spec.source_arm]
    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    calib_stage_ms: dict[str, float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        curr = ult_spec.progres_cfg()
        unique_sz = tuple(sorted({st.img_size for st in curr.stages}))
        pilot = run_ultimate_pilot_timing(
            (spec.source_arm,),
            img_sizes=unique_sz,
            batch_size=4,
            t_len=8,
            warmup=3,
            timed=5,
            use_cudagraph=True,
            check_cooldown_recompiles=False,
        )[spec.source_arm]
        calib_stage_ms = pilot["stage_median_ms"]
        blended_calib_ms = _compute_blended_stage_ms(
            curr, calib_stage_ms, sprint_dense_cooldown_frac=ult_spec.sprint_dense_cooldown_frac
        )
        assert blended_calib_ms is not None
        total_steps = max(20, int(math.floor((float(budget_s) * 1000.0) / max(1.0, blended_calib_ms))))

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()
    bundle = build_ultimate_s9_stack(
        ult_spec,
        total_steps=total_steps,
        batch_size=4,
        t_len=8,
        device=device,
        seed=seed,
        use_cudagraph=True,
    )
    norm_counts = _assert_groupnorm_intact(bundle.raw_model)

    prefetcher = _build_train_prefetcher(
        train_manifest, batch_size=4, device=device, seed=seed, augment=True
    )
    model = bundle.model
    raw_model = bundle.raw_model
    criterion = bundle.criterion
    optimizer = bundle.optimizer
    zclip = bundle.zclip
    averagers = bundle.averagers
    sched = bundle.schedule
    curriculum = bundle.curriculum
    has_step_async = hasattr(optimizer, "step_async")

    sprint_dense_start = (
        total_steps - max(1, int(round(ult_spec.sprint_dense_cooldown_frac * total_steps))) + 1
        if ult_spec.sprint_dense_cooldown_frac > 0.0
        else total_steps + 1
    )
    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_sprint_dense_cooldown = False
    in_bf16_cooldown = False
    c_before_sprint_cd = 0
    c_before_bf16_cd = 0
    sprint_cooldown_recompiles = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None
    stage_step_ms: dict[int, list[float]] = {st.img_size: [] for st in curriculum.stages}
    stage_steady_recompiles: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_seen_steps: dict[int, int] = {st.img_size: 0 for st in curriculum.stages}
    stage_lock_compile: dict[int, int] = {}
    losses: list[float] = []

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()
    try:
        with _scoped_sprint_sdpa_override(ult_spec.use_sprint and ult_spec.use_cudnn_fp8_sdpa):
            for step in range(1, total_steps + 1):
                progress = float(step - 1) / float(max(1, total_steps))
                set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
                sc = apply_annealed_loss_scalars(criterion, progress)
                aug_p = curriculum.stage_aug_params(
                    progress,
                    R6_STAR_BASE_AUG,
                    aug_cooldown_frac=sched.aug_cooldown_frac,
                    base_empty_max_logit_weight=0.30,
                )
                cur_sz = int(aug_p["img_size"])
                if hasattr(criterion, "set_empty_max_logit_weight"):
                    criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
                if hasattr(prefetcher, "set_aug_probs"):
                    prefetcher.set_aug_probs(
                        occ_aug_prob=float(aug_p["occ_aug_prob"]),
                        copy_paste_prob=float(aug_p["copy_paste_prob"]),
                        tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                        tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                        aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                        anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                        temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                        prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                        prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                        prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                    )
                if (
                    (not in_sprint_dense_cooldown)
                    and step >= sprint_dense_start
                    and is_sprint_active(raw_model)
                ):
                    c_before_sprint_cd = dynamo_compile_count()
                    set_sprint_active(raw_model, False)
                    in_sprint_dense_cooldown = True

                if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                    if in_sprint_dense_cooldown:
                        sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
                    c_before_bf16_cd = dynamo_compile_count()
                    cooldown_info = set_cooldown_bf16(
                        raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                    )
                    if ult_spec.use_cudnn_fp8_sdpa:
                        cooldown_info["cudnn_fp8_sdpa_toggled"] = int(
                            set_cudnn_fp8_attn_enabled(raw_model, False)
                        )
                    in_bf16_cooldown = True

                batch = resize_batch_for_stage(prefetcher.next_batch(), cur_sz)
                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                ev0.record()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch.frames, batch.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        criterion,
                        out,
                        batch,
                        corr_aux_weight=sc["corr_aux_weight"],
                        saliency_loss_weight=0.0,
                        pointrend_weight=ult_spec.pointrend_weight,
                    )
                loss.backward()
                zclip.clip(raw_model.parameters())
                if has_step_async:
                    optimizer.step_async()
                else:
                    optimizer.step()
                averagers.update(step)
                ev1.record()
                ev1.synchronize()
                step_ms = float(ev0.elapsed_time(ev1))
                loss_f = float(loss.detach().item())
                if not math.isfinite(loss_f):
                    raise RuntimeError(f"Non-finite loss on {spec.name} at step {step}: {loss_f}")
                losses.append(loss_f)
                stage_seen_steps[cur_sz] += 1
                seen = stage_seen_steps[cur_sz]
                if seen == 2:
                    stage_lock_compile[cur_sz] = dynamo_compile_count()
                elif seen > 2:
                    if cur_sz in stage_lock_compile and not in_bf16_cooldown and not in_sprint_dense_cooldown:
                        stage_steady_recompiles[cur_sz] = max(
                            stage_steady_recompiles[cur_sz],
                            dynamo_compile_count() - stage_lock_compile[cur_sz],
                        )
                    if not in_bf16_cooldown and not in_sprint_dense_cooldown:
                        stage_step_ms[cur_sz].append(step_ms)

            if in_sprint_dense_cooldown and not in_bf16_cooldown:
                sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd
            if in_bf16_cooldown:
                bf16_cooldown_recompiles = dynamo_compile_count() - c_before_bf16_cd
    finally:
        prefetcher.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    cg_stats = {k: v for k, v in get_trunk_cudagraph_stats(raw_model).items() if k != "stage_keys"}
    cudnn_fp8_fwd_lens = (
        sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
        if ult_spec.use_cudnn_fp8_sdpa
        else []
    )
    cudnn_fp8_bwd_lens = (
        sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})
        if ult_spec.use_cudnn_fp8_sdpa
        else []
    )

    _cleanup_graphs(raw_model, criterion, clear_fp8_sdpa=ult_spec.use_cudnn_fp8_sdpa)
    torch.cuda.empty_cache()

    dual_val_res = None
    t16_eval_res = None
    if not skip_val:
        dual_val_res, t16_eval_res = _run_unified_eval(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            device=device,
        )

    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": spec.name,
        "source_arm": spec.source_arm,
        "description": spec.description,
        "model_name": spec.model_name,
        "budget_s": budget_s,
        "total_steps": total_steps,
        "train_s": round(train_s, 3),
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "norm_counts": norm_counts,
        "compliance": bundle.compliance,
        "fp8_conversion": bundle.fp8_conversion,
        "opt_hyperparams": bundle.opt_hyperparams,
        "trunk_cg_stats": cg_stats,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "calib_stage_ms": calib_stage_ms,
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_steps": {f"{k}_T8": int(c) for k, c in stage_seen_steps.items()},
        "stage_steady_recompiles": {f"{k}_T8": int(c) for k, c in stage_steady_recompiles.items()},
        "stage_median_ms": {
            f"{k}_T8": round(statistics.median(v), 3)
            for k, v in stage_step_ms.items()
            if v
        },
        "sprint_cooldown_recompiles": sprint_cooldown_recompiles,
        "cooldown_recompiles": bf16_cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "all_finite": all(math.isfinite(x) for x in losses),
        "zero_leakage": True,
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def run_flagship_arm(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = 600.0,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    skip_val: bool = False,
    tmp_dir: str | Path = DEFAULT_FLAGSHIP_TMP_DIR,
    use_s10_wave5: bool = False,
) -> dict[str, Any]:
    """Execute one `600s` walnut-horizon flagship arm (strictly 1 arm per `gpu_lock.sh` hold!)."""
    if arm_name not in FLAGSHIP_600S_ARMS:
        raise ValueError(f"Unknown flagship arm {arm_name!r}; choices={sorted(FLAGSHIP_600S_ARMS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")
    _validate_s10_flag(use_s10_wave5)

    spec = FLAGSHIP_600S_ARMS[arm_name]
    eff_budget = None if steps is not None else float(budget_s)  # type: ignore[arg-type]

    # Mandatory zero-eval-leakage firewall BEFORE touching GPU!
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    if spec.backend == "ctrl_s7":
        res = _run_ctrl_flagship(
            spec,
            steps=steps,
            budget_s=eff_budget,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            skip_val=skip_val,
            tmp_dir=tmp_dir,
        )
    elif spec.backend == "ultimate_s9":
        res = _run_ultimate_flagship(
            spec,
            steps=steps,
            budget_s=eff_budget,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            skip_val=skip_val,
            tmp_dir=tmp_dir,
        )
    elif spec.backend == "t16_unified_s9":
        res = run_t16_ablation(
            model_name=spec.t16_model_name,
            curriculum_name=spec.t16_curriculum_name,
            schedule_name="cos_wsd_30_d2z",
            averager_mode="paired",
            steps=steps,
            budget_s=eff_budget,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=min(int(val_batch_size), int(t16_val_batch_size)),
            val_max_batches=val_max_batches,
            skip_val=skip_val,
            use_s8=True,
            use_fused_gn_gelu=True,
            sprint_dense_cooldown_frac=float(spec.t16_sprint_dense_cooldown_frac),
            trunk_cg_max_stages=2,
            loss_cg_max_entries=4,
        )
        res["arm"] = spec.name
        res["source_arm"] = spec.source_arm
        res["budget_s"] = eff_budget
    elif spec.backend == "yaad_s9":
        res = run_yaad_arm(
            spec.source_arm,
            steps=steps,
            budget_s=eff_budget,
            seed=seed,
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            skip_val=skip_val,
        )
        res["arm"] = spec.name
        res["source_arm"] = spec.source_arm
        res["budget_s"] = eff_budget
        if "norm_counts" not in res and isinstance(res.get("s9_info"), dict):
            s9 = res["s9_info"]
            res["norm_counts"] = {
                "groupnorm_count": int(s9.get("n_groupnorm", 0)),
                "rmsnorm2d_count": int(s9.get("n_rmsnorm2d", 0)),
            }
    else:
        raise ValueError(f"Unknown backend={spec.backend!r}")

    res["zero_leakage"] = bool(leak_report["zero_leakage_verified"])
    res["flagship_summary"] = build_flagship_summary(spec, res, budget_s=eff_budget)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Grand 600s (walnut-Horizon) 5-Arm Flagship Showdown")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arm", type=str, default="flagship0_ctrl_600s", choices=sorted(FLAGSHIP_600S_ARMS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--use-s10-wave5", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--render-report", type=str, default=None, help="Directory of flagship*.json files")
    ap.add_argument("--md-out", type=str, default=None)
    args = ap.parse_args()

    if args.render_report:
        md = render_flagship_report_md(args.render_report)
        if args.md_out:
            out_p = Path(args.md_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md)
            print(f"Wrote {out_p} ({len(md)} bytes)")
        else:
            print(md)
        return

    if args.dry_run:
        rep = run_flagship_dry_run_audit()
        print("=== Grand 600s (walnut-Horizon) 5-Arm Flagship Showdown Dry-Run Audit (0 GPU) ===")
        lk = rep["leakage"]
        print(
            f"[Leakage Audit] verified={lk.get('zero_leakage_verified')} "
            f"train={lk.get('train_clips')} clips total_leaks={lk.get('total_leaks')}"
        )
        for name, a in rep["arms"].items():
            c = a["compliance"]
            nc = a["norm_counts"]
            fp8 = a["fp8_conversion"]
            print(
                f"  [Arm] {name:34s} | params={c['params_m']:.2f}M | T1={c['n_tier1_matrices']} "
                f"({c['tier1_share']*100:.2f}%) | ZeRO1={c['zero1_8gpu_imbalance']:.4f}x | "
                f"GN={nc['groupnorm_count']} RMS2D={nc['rmsnorm2d_count']} | "
                f"FP8={fp8.get('converted', 0)} | {a['role']}"
            )
        return

    res = run_flagship_arm(
        args.arm,
        steps=args.steps,
        budget_s=(None if args.steps is not None else args.budget_s),
        seed=args.seed,
        val_batch_size=args.val_batch_size,
        t16_val_batch_size=args.t16_val_batch_size,
        val_max_batches=args.val_max_batches,
        skip_val=args.skip_val,
        use_s10_wave5=args.use_s10_wave5,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")


if __name__ == "__main__":
    main()
