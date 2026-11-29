#!/usr/bin/env python3
"""Track 2 Gen 8B Pillar-2 (`#422`): `PtrBank-W8 + L_dist + S14 Q1 + PS4x-W8` `180s` Controlled A/B Runner.

Evaluates Gen 8 Pillar 2 (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8` accelerated by our Pure-Triton 3.9
`<0.35 ms` `ptr_distractor_mfbank_wave8` + `L_dist` (`distractor_loss_weight=0.20`) on `gemini1`'s `79.96%`
real sibling coverage + `S14 Q1` + `PS4x-W8`, 100% DDP-native with `0` `TrunkCUDAGraph` and `16/16` original
`GroupNorm`) apples-to-apples against committed `01438af` `g8a_arm1_l8_d2048_s14_t16`:
  - Same `180s` iso-time multi-stage calibration & `r7_4stage_15_25_45_15_fwd_interleave50` curriculum,
  - Same `cos_wsd_30_d2z` schedule, `R6_STAR_BASE_AUG`, `hyb_norokls_normuon_v3` + `OptW2/W3/W4` + `FusedGPUZClip`,
  - Same `VOSLoss v2` + `vos_loss_wave3(hist_exact, max_graph_entries=4)` + native `eda7b58` `compute_distractor_loss`,
  - Same `paired` EMA (`0.025, 0.060, 0.105`) + SWA (`swa_85, swa_90`),
  - Full Dual-Val (`1,883` tracks) + native `eda7b58` Composed `S2L+RZ+HMM` + `598`-clip native `T=16` Stress Eval
    + dedicated `M24` & distractor-heavy domain (`dancetrack`, `mosev2`, `personpath22`, `davis2017`, `sav`, `lvos_v2`)
    delta table vs `g8a_arm1_l8_d2048_s14_t16.json`.

Examples:
    # 1. Zero-GPU comprehensive readiness audit (meta 400M + sibling coverage + L_dist halo + hygiene):
    "$GB300_PYTHON" gb300_frontier_archs/synthetic_t16/gen8b_ptrbank_ldist_runner.py --arm ptrbank_q1 --dry-run

    # 2. Fast GB300 smoke (256 -> 384 -> 512 T=8/16 + interleave + BF16 CD + odd-aspect eval):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/synthetic_t16/gen8b_ptrbank_ldist_runner.py --arm ptrbank_q1 --smoke

    # 3. Full 180s iso-time run (strictly 1 arm per gpu_lock.sh hold, AFTER @bug-hunter [audit-pass]!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/synthetic_t16/gen8b_ptrbank_ldist_runner.py \
      --arm ptrbank_q1 --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/synthetic_t16/results/g8b_ptrbank_ldist_s14_q1_t16.json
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
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    clear_cudnn_fp8_sdpa_cache,
    is_cudnn_fp8_sdpa_available,
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
    DEFAULT_SITE_HEADROOMS,
    Wave6NVFP4ReLU2MLP,
    patch_nvfp4_fused_relu2_wave6,
    seed_nvfp4_sr_rank,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    DEFAULT_QKV_HEADROOMS,
    patch_trunk_crossblock_l2_q1,
    set_wave7_nvfp4_qkv_enabled,
)
from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3, patch_vos_loss_v2_wave3
from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
    patch_ptr_distractor_mfbank_wave8,
    unpatch_ptr_distractor_mfbank_wave8,
)
from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import _count_norm_types
from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    GEN8A_ASYMKV_MIN_HW,
    GEN8A_CURRICULUM_NAME,
    GEN8A_NVFP4_MIN_M,
    GEN8A_SCHEDULE_NAME,
    _apply_gen8a_cooldown_bf16,
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _evaluate_composed_s2l_rz_hmm_split,
    _reset_gen8a_nvfp4_rings,
    _to_jsonable,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
)
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    audit_model_compliance,
    inspect_optimizer_hyperparams,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    DualAveragerTracker,
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

G8B_PTR_Q1_NAME = "g8b_ptrbank_ldist_s14_q1_t16"
G8B_PTR_L2_NAME = "g8b_ptrbank_ldist_s14_l2_t16"

DEFAULT_G8B_PTR_TMP_ROOT = "/dev/shm/gb300_tmp/gen8b_ptrbank_ldist"
DEFAULT_G8A_ANCHOR_JSON = (
    Path(__file__).resolve().parent.parent
    / "gen8a_frontier"
    / "results"
    / "g8a_arm1_l8_d2048_s14_t16.json"
)
SINGLE_CLIP_CUSTOM_DOMAINS = frozenset({"fred", "aot"})
DISTRACTOR_FOCUS_DOMAINS = ("dancetrack", "mosev2", "personpath22", "davis2017", "lvos_v2", "sav")

GEN8B_PTR_ARM_SPECS: dict[str, dict[str, Any]] = {
    G8B_PTR_Q1_NAME: {
        "short": "ptrbank_q1",
        "preset": "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        "crossblock_mode": "q1",
        "default_ldist_weight": 0.20,
        "d_model": 2048,
        "n_layers": 8,
        "d_ff": 7680,
        "expected_tier1": 48,
        "expected_gn": 16,
        "expected_nvfp4_mlps": 7,
        "expected_q1_blocks": 6,
        "expected_h": 2,
        "expected_g": 2,
        "expected_a": 4,
        "expected_mf_out_dim": 160,
        "layer_pattern": ["H", "G", "A", "A", "H", "G", "A", "A"],
        "description": (
            "Gen 8B Pillar-2 Flagship: corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8 (395.80M, 48/48 Tier-1, "
            "16/16 GroupNorm, 1.0000x ZeRO-1, 0 CUDAGraphs DDP-native) + Wave-8B Pure-Triton <0.35ms "
            "ptr_distractor_mfbank_wave8 (0 added params) + L_dist (w=0.20, 79.96% sibling coverage) + "
            "S14 Q1 (7/8 NVFP4 MLP + 6/8 Q1 QKV+O + 4x cuDNN FP8 SDPA + 2x GDN2-W6 + 2x Hyena-Q3 + "
            "Q2(AnchorCV2/AdjCorr/ConcatRMSNorm626) + PS4x-W8 + OptW3/W4)"
        ),
    },
    G8B_PTR_L2_NAME: {
        "short": "ptrbank_l2",
        "preset": "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        "crossblock_mode": "l2",
        "default_ldist_weight": 0.20,
        "d_model": 2048,
        "n_layers": 8,
        "d_ff": 7680,
        "expected_tier1": 48,
        "expected_gn": 16,
        "expected_nvfp4_mlps": 7,
        "expected_q1_blocks": 0,
        "expected_h": 2,
        "expected_g": 2,
        "expected_a": 4,
        "expected_mf_out_dim": 160,
        "layer_pattern": ["H", "G", "A", "A", "H", "G", "A", "A"],
        "description": (
            "Gen 8B Pillar-2 L2 Control: identical to g8b_ptrbank_ldist_s14_q1_t16 with S14 crossblock_mode=l2 "
            "(matching 01438af g8a_arm1 crossblock_mode=l2) + Wave-8B ptr_distractor_mfbank_wave8 + L_dist (w=0.20)"
        ),
    },
}

GEN8B_PTR_ARM_ALIASES: dict[str, str] = {
    "ptrbank": G8B_PTR_Q1_NAME,
    "ptrbank_q1": G8B_PTR_Q1_NAME,
    "q1": G8B_PTR_Q1_NAME,
    "arm1": G8B_PTR_Q1_NAME,
    G8B_PTR_Q1_NAME: G8B_PTR_Q1_NAME,
    "ptrbank_l2": G8B_PTR_L2_NAME,
    "l2": G8B_PTR_L2_NAME,
    "arm2": G8B_PTR_L2_NAME,
    G8B_PTR_L2_NAME: G8B_PTR_L2_NAME,
}


def _build_ptrbank_train_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool = True,
    load_siblings: bool = True,
) -> Any:
    """Build `AsyncVOSBatchPrefetcher` 1:1 matching `iso_comparison._build_train_prefetcher` + `L_dist` siblings."""
    from second_opt.vos.data import AsyncVOSBatchPrefetcher, DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(
        Path(train_manifest),
        verify_sha256=False,
        load_siblings=bool(load_siblings),
    )
    loader = DistributedVOSLoader(
        ds,
        batch_size=int(batch_size),
        rank=0,
        world_size=1,
        seed=int(seed),
        shuffle=True,
        dataset_sampling_weights="v4_balanced_hard",
        num_threads=4,
    )
    return AsyncVOSBatchPrefetcher(
        loader,
        device,
        dtype=torch.bfloat16,
        training=True,
        augment=bool(augment),
        n_slots=4,
        double_buffer=True,
        load_distractors=bool(load_siblings),
        occ_aug_prob=R6_STAR_BASE_AUG["occ_aug_prob"],
        occ_aug_v2=True,
        copy_paste_prob=R6_STAR_BASE_AUG["copy_paste_prob"],
        tiny_zoom_prob=R6_STAR_BASE_AUG["tiny_zoom_prob"],
        tiny_zoom_in_prob=R6_STAR_BASE_AUG["tiny_zoom_in_prob"],
        aniso_ar_prob=R6_STAR_BASE_AUG["aniso_ar_prob"],
        anchor_swap_prob=R6_STAR_BASE_AUG["anchor_swap_prob"],
        anchor_swap_monotonic=True,
        temporal_stride_prob=R6_STAR_BASE_AUG["temporal_stride_prob"],
        temporal_stride_v2=True,
        prompt_jitter_prob=R6_STAR_BASE_AUG["prompt_jitter_prob"],
        prompt_jitter_radius=2,
        prompt_part_drop_prob=R6_STAR_BASE_AUG["prompt_part_drop_prob"],
    )


def resolve_ptrbank_arm_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in GEN8B_PTR_ARM_ALIASES:
        raise ValueError(f"Unknown Gen 8B PtrBank arm {name!r}; expected one of {sorted(GEN8B_PTR_ARM_ALIASES)}")
    return GEN8B_PTR_ARM_ALIASES[key]


def _compute_m24_from_per_dataset(per_dataset_jf: dict[str, float]) -> float | None:
    vals = [float(v) for k, v in per_dataset_jf.items() if str(k).lower() not in SINGLE_CLIP_CUSTOM_DOMAINS]
    if not vals:
        return None
    return round(sum(vals) / float(len(vals)), 6)


def _extract_distractor_domains_summary(
    dual_val_res: dict[str, Any] | None,
    composed_res: dict[str, Any] | None,
    t16_res: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract M24 multi-clip custom macro + key distractor domains (`dancetrack`, `mosev2`, `personpath22`, etc.)."""
    out: dict[str, Any] = {}
    if dual_val_res:
        hl = dual_val_res.get("headline") or {}
        ws = dual_val_res.get("weight_sets") or {}
        pri_tag = str(hl.get("best_pri_hmm_tag", "live"))
        cust_tag = str(hl.get("best_cust_raw_tag", "live"))
        pri_pds = ((ws.get(pri_tag) or {}).get("primary") or {}).get("per_dataset_JF") or {}
        cust_pds = ((ws.get(cust_tag) or {}).get("custom") or {}).get("per_dataset_JF") or {}
        out["raw_best_tags"] = {"primary": pri_tag, "custom": cust_tag}
        out["cust_raw_macro26"] = round(float(hl.get("best_cust_macro_JF", 0.0)), 6)
        out["cust_raw_m24"] = _compute_m24_from_per_dataset(cust_pds)
        out["cust_raw_micro"] = round(float(hl.get("best_cust_micro_JF", 0.0)), 6)
        out["pri_raw_per_dataset"] = {k: round(float(v), 6) for k, v in pri_pds.items()}
        out["cust_raw_focus"] = {
            k: round(float(cust_pds[k]), 6) for k in ("dancetrack", "mosev2", "personpath22", "sav") if k in cust_pds
        }
    if composed_res:
        for k, v in composed_res.items():
            pds = v.get("composed_s2l_rz_per_dataset_jf") or {}
            if k.startswith("primary:"):
                out["pri_composed_jf"] = round(float(v.get("composed_s2l_rz_hmm_bayes_jf", 0.0)), 6)
                out["pri_composed_per_dataset"] = {dk: round(float(dv), 6) for dk, dv in pds.items()}
            elif k.startswith("custom:"):
                out["cust_composed_macro26"] = round(float(v.get("composed_s2l_rz_hmm_bayes_jf", 0.0)), 6)
                out["cust_composed_m24"] = _compute_m24_from_per_dataset(pds)
                out["cust_composed_micro"] = round(float(v.get("composed_s2l_rz_hmm_bayes_micro_jf", 0.0)), 6)
                out["cust_composed_focus"] = {
                    dk: round(float(pds[dk]), 6) for dk in ("dancetrack", "mosev2", "personpath22", "sav") if dk in pds
                }
    if t16_res and "live" in t16_res:
        lv = t16_res["live"]
        out["t16_live"] = {
            "hmm_bayes_best_JF": round(float(lv.get("hmm_bayes_best_JF", 0.0)), 6),
            "occ50_JF": round(float(lv.get("occ50_JF", 0.0)), 6),
            "raw_JF": round(float(lv.get("raw_JF", 0.0)), 6),
            "hmm_bayes_best_reappear_J": round(float(lv.get("hmm_bayes_best_reappear_J", 0.0)), 6),
            "raw_temporal_drift": round(float(lv.get("raw_temporal_drift", 0.0)), 6),
        }
    return out


def build_comparison_vs_g8a_arm1(
    result: dict[str, Any],
    anchor_json_path: str | Path = DEFAULT_G8A_ANCHOR_JSON,
) -> dict[str, Any] | None:
    """Compute direct numeric deltas against committed `01438af` `g8a_arm1_l8_d2048_s14_t16.json`."""
    p = Path(anchor_json_path)
    if not p.exists():
        return None
    ref = json.loads(p.read_text())
    ref_dom = _extract_distractor_domains_summary(
        ref.get("dual_val"), ref.get("composed_s2l_rz_hmm"), ref.get("long_horizon_t16_eval")
    )
    cur_dom = result.get("distractor_domains_summary") or _extract_distractor_domains_summary(
        result.get("dual_val"), result.get("composed_s2l_rz_hmm"), result.get("long_horizon_t16_eval")
    )

    def _delta(cur_v: Any, ref_v: Any) -> dict[str, Any] | None:
        if cur_v is None or ref_v is None:
            return None
        return {
            "current": round(float(cur_v), 6),
            "g8a_arm1": round(float(ref_v), 6),
            "delta": round(float(cur_v) - float(ref_v), 6),
        }

    ref_hl = (ref.get("dual_val") or {}).get("headline") or {}
    cur_hl = (result.get("dual_val") or {}).get("headline") or {}
    ref_st = ref.get("stage_median_ms") or {}
    cur_st = result.get("stage_median_ms") or {}

    return {
        "anchor_file": str(p),
        "anchor_arm": str(ref.get("arm", "g8a_arm1_l8_d2048_s14_t16")),
        "total_steps": _delta(result.get("total_steps"), ref.get("total_steps")),
        "blended_calib_ms": _delta(result.get("blended_calib_ms"), ref.get("blended_calib_ms")),
        "stage_512_T8_ms": _delta(cur_st.get("512_T8"), ref_st.get("512_T8")),
        "stage_512_T16_ms": _delta(cur_st.get("512_T16"), ref_st.get("512_T16")),
        "peak_vram_gib": _delta(result.get("peak_vram_gib"), ref.get("peak_vram_gib")),
        "pri_hmm_JF": _delta(cur_hl.get("best_pri_hmm_JF"), ref_hl.get("best_pri_hmm_JF")),
        "pri_occ50_JF": _delta(cur_hl.get("best_pri_occ50_JF"), ref_hl.get("best_pri_occ50_JF")),
        "pri_raw_JF": _delta(cur_hl.get("best_pri_raw_JF"), ref_hl.get("best_pri_raw_JF")),
        "pri_composed_JF": _delta(cur_dom.get("pri_composed_jf"), ref_dom.get("pri_composed_jf")),
        "cust_raw_macro26": _delta(cur_dom.get("cust_raw_macro26"), ref_dom.get("cust_raw_macro26")),
        "cust_raw_m24": _delta(cur_dom.get("cust_raw_m24"), ref_dom.get("cust_raw_m24")),
        "cust_raw_micro": _delta(cur_dom.get("cust_raw_micro"), ref_dom.get("cust_raw_micro")),
        "cust_composed_macro26": _delta(cur_dom.get("cust_composed_macro26"), ref_dom.get("cust_composed_macro26")),
        "cust_composed_m24": _delta(cur_dom.get("cust_composed_m24"), ref_dom.get("cust_composed_m24")),
        "cust_composed_micro": _delta(cur_dom.get("cust_composed_micro"), ref_dom.get("cust_composed_micro")),
        "t16_live_hmm_JF": _delta(
            (cur_dom.get("t16_live") or {}).get("hmm_bayes_best_JF"),
            (ref_dom.get("t16_live") or {}).get("hmm_bayes_best_JF"),
        ),
        "t16_live_occ50_JF": _delta(
            (cur_dom.get("t16_live") or {}).get("occ50_JF"),
            (ref_dom.get("t16_live") or {}).get("occ50_JF"),
        ),
        "t16_live_raw_JF": _delta(
            (cur_dom.get("t16_live") or {}).get("raw_JF"),
            (ref_dom.get("t16_live") or {}).get("raw_JF"),
        ),
        "dancetrack_raw": _delta(
            (cur_dom.get("cust_raw_focus") or {}).get("dancetrack"),
            (ref_dom.get("cust_raw_focus") or {}).get("dancetrack"),
        ),
        "dancetrack_composed": _delta(
            (cur_dom.get("cust_composed_focus") or {}).get("dancetrack"),
            (ref_dom.get("cust_composed_focus") or {}).get("dancetrack"),
        ),
        "mosev2_raw": _delta(
            (cur_dom.get("cust_raw_focus") or {}).get("mosev2"),
            (ref_dom.get("cust_raw_focus") or {}).get("mosev2"),
        ),
        "mosev2_composed": _delta(
            (cur_dom.get("cust_composed_focus") or {}).get("mosev2"),
            (ref_dom.get("cust_composed_focus") or {}).get("mosev2"),
        ),
        "personpath22_composed": _delta(
            (cur_dom.get("cust_composed_focus") or {}).get("personpath22"),
            (ref_dom.get("cust_composed_focus") or {}).get("personpath22"),
        ),
    }


def _apply_ptrbank_s14_model_patches(
    raw_model: nn.Module,
    *,
    arm_name: str,
    crossblock_mode: Literal["l2", "q1"],
    fp8_enabled: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply canonical `S14` + Wave-8B `ptr_distractor_mfbank_wave8` in strict order (0 CUDAGraphs, 16/16 GN)."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    if crossblock_mode not in ("l2", "q1"):
        raise ValueError(f"crossblock_mode must be 'l2' or 'q1', got {crossblock_mode!r}")

    spec = GEN8B_PTR_ARM_SPECS[arm_name]
    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})

    # Verify native PtrBank configuration before patching
    mf_banks = [m for m in raw_model.modules() if isinstance(m, SelfBootstrappedMultiFrameBank)]
    if len(mf_banks) != 1 or not bool(getattr(mf_banks[0], "use_ptr_dist_bank", False)):
        raise RuntimeError(f"{arm_name}: expected 1 native SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True)")
    if int(mf_banks[0].out_dim) != spec["expected_mf_out_dim"]:
        raise RuntimeError(
            f"{arm_name}: expected mf_bank.out_dim={spec['expected_mf_out_dim']}, got {mf_banks[0].out_dim}"
        )

    # 1. Pre-FP8 lossless stem/decoder (16/16 original GroupNorm intact, 0 RMSNorm2D!)
    gn_gelu_rep = patch_fused_groupnorm_stem_decoder(raw_model)
    stem_w5_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=False)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != spec["expected_gn"] or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm guardrail violated on {arm_name}: {norm_counts}")

    # 2. MXFP8 + Wave 6A NVFP4[0..6] + FusedAsymKV + cuDNN FP8 SDPA
    fp8_info: dict[str, Any] = {"converted": 0, "skipped": 0}
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_info = dict(convert_vos_trunk_to_fp8(raw_model, fp8_cfg))
        if int(fp8_info.get("converted", 0)) != spec["expected_tier1"]:
            raise RuntimeError(f"Expected {spec['expected_tier1']} MXFP8 on {arm_name}, got {fp8_info}")

    fused_relu2_info = patch_vos_mlp_fused_relu2(raw_model)
    nvfp4_info = patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=GEN8A_NVFP4_MIN_M,
        min_dim=512,
    )
    rmsnorm_mxfp8_info = patch_trunk_fused_rmsnorm_mxfp8(raw_model, fuse_norm2=True)
    nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)
    fa3d_prep_info = patch_fa3d_fused_prep(raw_model, prefer_bhld=False)
    asym_fused_info = patch_asymkv_fused_mxfp8(
        raw_model,
        min_hw=GEN8A_ASYMKV_MIN_HW,
        pool_mode="avg",
        prefer_bhld=False,
        convert_plain_fa3d=True,
        fuse_norm2=True,
    )
    nvfp4_w6_info = patch_nvfp4_fused_relu2_wave6(
        raw_model,
        use_delayed_amax=True,
        headrooms=DEFAULT_SITE_HEADROOMS,
        fuse_norm2=True,
    )
    seed_nvfp4_sr_rank(0, int(seed))
    fp8_sdpa_info = patch_fa3d_cudnn_fp8(
        raw_model,
        static_train_ls=STATIC_TRAIN_LS,
        static_kv_ls=eff_kv_ls,
    )

    # 3. Post-FP8 S14 mixer & correlation kernels + Wave-8B Pure-Triton PtrBank!
    # Keep `patch_mf_bank=False` on Q2 (avoids #391/#392 #2 out_dim=160 bug while accelerating AnchorCV2,
    # AdjCorr, and 626-ch MidTrunkDualCorrBlockV3 ConcatRMSNorm!), then accelerate native PtrBank with Wave-8B!
    gdn2_fast_n = int(patch_gdn2_fast(raw_model))
    gdn2_w6_rep = patch_gdn2_core_wave6(raw_model)
    corr_hyena_info = patch_corr_hyena_fast(raw_model)
    q2_rep = patch_mfbank_corr_q2_wave7(
        raw_model,
        patch_mf_bank=False,
        compile_corr_in=False,
        compile_mid_corr=False,
    )
    ptr_w8_rep = patch_ptr_distractor_mfbank_wave8(raw_model, attach_if_disabled=False)
    if ptr_w8_rep.patched_native_ptr_banks != 1 or ptr_w8_rep.added_params != 0:
        raise RuntimeError(f"{arm_name}: expected 1 native PtrBank w/ 0 added params, got {ptr_w8_rep}")

    hyena_w3_n = int(patch_hyena_wave3(raw_model))
    hyena_q3_rep = patch_hyena_q3_wave7(raw_model)
    wave7_info = patch_trunk_crossblock_l2_q1(
        raw_model,
        mode=str(crossblock_mode),
        nvfp4_skip_last_n=1,
        nvfp4_min_m=GEN8A_NVFP4_MIN_M,
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
        qkv_headrooms=DEFAULT_QKV_HEADROOMS,
        fuse_mixer_wo=True,
    )

    n_w6_mlp = sum(1 for m in raw_model.modules() if isinstance(m, Wave6NVFP4ReLU2MLP))
    q1_active_indices = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    expected_q1_idx = list(range(1, spec["n_layers"] - 1)) if crossblock_mode == "q1" else []

    if n_w6_mlp != spec["expected_nvfp4_mlps"]:
        raise RuntimeError(f"{arm_name}: expected {spec['expected_nvfp4_mlps']} Wave6 NVFP4 MLPs, got {n_w6_mlp}")
    if q1_active_indices != expected_q1_idx:
        raise RuntimeError(f"{arm_name}: expected Q1 blocks {expected_q1_idx}, got {q1_active_indices}")
    if gdn2_w6_rep.patched_gdn2_modules != spec["expected_g"]:
        raise RuntimeError(f"{arm_name}: expected {spec['expected_g']} gdn2_core_wave6, got {gdn2_w6_rep}")
    if hyena_q3_rep.patched_modules != spec["expected_h"]:
        raise RuntimeError(f"{arm_name}: expected {spec['expected_h']} hyena_q3_wave7, got {hyena_q3_rep}")
    if int(fp8_sdpa_info.get("patched", 0)) != spec["expected_a"]:
        raise RuntimeError(f"{arm_name}: expected {spec['expected_a']} cuDNN FP8 SDPA, got {fp8_sdpa_info}")
    if n_trunk_cg != 0:
        raise RuntimeError(f"{arm_name}: expected 0 trunk CUDAGraph wrappers, got {n_trunk_cg}")

    return {
        "crossblock_mode": crossblock_mode,
        "norm_counts": norm_counts,
        "fp8_info": fp8_info,
        "fused_gn_gelu": _to_jsonable(gn_gelu_rep),
        "stem_decoder_wave5": _to_jsonable(stem_w5_rep),
        "fused_relu2_mxfp8": dict(fused_relu2_info),
        "nvfp4_mlp": dict(nvfp4_info),
        "fused_rmsnorm_qkv_mxfp8": dict(rmsnorm_mxfp8_info),
        "nvfp4_norm2_upgrade": dict(nvfp4_norm2_info),
        "fa3d_fused_prep": dict(fa3d_prep_info),
        "asymkv_fused_mxfp8": dict(asym_fused_info),
        "nvfp4_fused_relu2_wave6": dict(nvfp4_w6_info),
        "wave6_nvfp4_mlp_count": int(n_w6_mlp),
        "nvfp4_mlp_pct": round(100.0 * float(n_w6_mlp) / float(spec["n_layers"]), 2),
        "wave7_crossblock_l2_q1": dict(wave7_info),
        "q1_active_block_indices": q1_active_indices,
        "cudnn_fp8_sdpa": dict(fp8_sdpa_info),
        "cudnn_fp8_static_kv_ls": sorted(eff_kv_ls),
        "gdn2_fast_patched": gdn2_fast_n,
        "gdn2_core_wave6": {
            "patched": int(gdn2_w6_rep.patched_gdn2_modules),
            "skipped_m3": int(gdn2_w6_rep.skipped_m3_modules),
            "skipped_head_dim": int(gdn2_w6_rep.skipped_non_d128_modules),
        },
        "corr_hyena_fast": dict(corr_hyena_info),
        "mfbank_corr_q2_wave7": {
            "patched_mf_bank": int(q2_rep.patched_mf_bank),
            "patched_adj_corr": int(q2_rep.patched_adj_corr),
            "patched_anchor_cv": int(q2_rep.patched_anchor_cv),
            "patched_mid_corr_v3": int(q2_rep.patched_mid_corr_v3),
            "patched_mid_corr_v2": int(q2_rep.patched_mid_corr_v2),
        },
        "ptr_distractor_mfbank_wave8": _to_jsonable(ptr_w8_rep),
        "mf_bank_out_dim": int(mf_banks[0].out_dim),
        "hyena_wave3_patched": hyena_w3_n,
        "hyena_q3_wave7": {
            "patched": int(hyena_q3_rep.patched_modules),
            "total": int(hyena_q3_rep.total_hyena_modules),
            "seam1_eligible": int(hyena_q3_rep.seam1_eligible),
            "seam2_eligible": int(hyena_q3_rep.seam2_eligible),
        },
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
    }


def build_ptrbank_s14_stack(
    arm_name: str,
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    crossblock_mode: Literal["l2", "q1"] | None = None,
    distractor_loss_weight: float | None = None,
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete DDP-native Gen 8B Pillar-2 (`PtrBank-W8 + L_dist + S14 Q1/L2 + PS4x-W8 + OptW3/W4`) stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    arm = resolve_ptrbank_arm_name(arm_name)
    spec = GEN8B_PTR_ARM_SPECS[arm]
    cb_mode: Literal["l2", "q1"] = (
        crossblock_mode if crossblock_mode is not None else spec["crossblock_mode"]
    )
    ldist_w = (
        float(distractor_loss_weight)
        if distractor_loss_weight is not None
        else float(spec["default_ldist_weight"])
    )
    dev = torch.device(device)

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    # 1. Build native eda7b58 PtrBank model on target device
    raw_model = build_vos_model(
        spec["preset"],
        t_len=8,
        img_size=512,
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
    ).to(dev)

    # 2. Apply S14 + Wave-8B PtrBank model patches (0 TrunkCUDAGraph, 16/16 GroupNorm intact!)
    patch_info = _apply_ptrbank_s14_model_patches(
        raw_model,
        arm_name=arm,
        crossblock_mode=cb_mode,
        fp8_enabled=bool(fp8_enabled),
        seed=int(seed),
    )
    if dev.type == "cuda":
        patch_info["cudnn_fp8_available"] = bool(is_cudnn_fp8_sdpa_available(dev))

    # 3. Partition + Compliance Audit + ShardingPlan + channels_last + PS4x-W8 (AFTER channels_last_1x1!)
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    if (
        int(compliance["n_tier1_matrices"]) != spec["expected_tier1"]
        or abs(float(compliance["zero1_8gpu_imbalance"]) - 1.0) > 1e-6
    ):
        raise RuntimeError(f"Compliance guardrail violated on {arm}: {compliance}")
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    if hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    cl_1x1_n = int(patch_channels_last_1x1(raw_model))
    ps4x_w8_rep = patch_ps4x_sobel_wave8(raw_model, fix_1x1_ddp_grad_stride=True)
    if ps4x_w8_rep.patched_ps4x_modules != 1:
        raise RuntimeError(f"{arm}: expected 1 ps4x_sobel_wave8 patched module, got {ps4x_w8_rep}")
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 4. Exact locked Gen 8A `hyb_norokls_normuon_v3` optimizer hyperparams (1:1 vs g8a_arm1!)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": 1.05e-3,
        "mlp_wd": 0.033,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 1.0e-3,
        "aux_conv_wd": 0.024,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
    }
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.00125,
        weight_decay=0.0095,
        embed_weight_decay=0.016,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    opt_hyperparams = inspect_optimizer_hyperparams(optimizer)

    # 5. Full S14 Optimizer Stack (`unified_aux_conv + M3 + OptW2 + OptW3 + OptW4 + FusedZClip`)
    unified_aux = patch_hybrid_optimizer_unified_aux_conv(optimizer, max_padded_buckets=4)
    optimize_hybrid_optimizer_m3(
        optimizer,
        enable_mlp_cudagraph=(dev.type == "cuda"),
        enable_dual_stream=(dev.type == "cuda"),
        schur_min_block=512,
        staggered_refresh=False,
    )
    opt_w2_info = optimize_hybrid_optimizer_wave2(
        optimizer,
        enable_fast_ns=True,
        enable_aux_conv_cg=(dev.type == "cuda"),
        enable_fast_aux_adamw=True,
        enable_fast_okls=True,
        fast_wy_tf32=True,
        fast_syrk_cublas=True,
        schur_min_block=256,
        staggered_refresh=False,
        exact_cov_every=1,
    )
    opt_w3_info = enable_syrk_ns_wave3(optimizer, mode="auto", include_aux_conv=True)
    opt_w4_info = enable_okls_tma_syrk_wave4(optimizer)

    zclip = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, apply_scale=False)
    attach_clip_scale_to_optimizer(optimizer, zclip)

    # 6. Locked VOSLoss v2 + vos_loss_wave3 (`L_dist` added explicitly via native `compute_distractor_loss`!)
    criterion: Any = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.75,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        distractor_loss_weight=float(max(0.0, ldist_w)),
    )
    criterion.set_ohem_top_frac(0.35)
    criterion = patch_vos_loss_v2_wave3(
        criterion,
        lovasz_mode="hist_exact",
        use_cudagraph=(dev.type == "cuda"),
        max_graph_entries=max(1, int(loss_cg_max_entries)),
        device=dev,
    )

    # 7. Locked `paired` EMA/SWA tracker (1:1 vs g8a_arm1!)
    averagers = DualAveragerTracker(
        raw_model,
        mode="paired",
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )

    # 8. Strictly LAST: Regional Compile (`fullgraph=True`, tracing Wave-8B PtrBank inside `mid_corr_block`!)
    # + Q2 `compile_corr_in=True` with `patch_mf_bank=False` preserved!
    q2_compiled_corr_in = 0
    if dev.type == "cuda" and compile_regions:
        model, criterion = apply_regional_compile(
            raw_model,
            criterion,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=False,
            patch_1x1_channels_last=False,
        )
        q2_c_rep = patch_mfbank_corr_q2_wave7(
            raw_model,
            patch_mf_bank=False,
            compile_corr_in=True,
            compile_mid_corr=False,
        )
        q2_compiled_corr_in = int(q2_c_rep.compiled_corr_in_mods)
    else:
        model = raw_model

    post_param_ids = [id(p) for p in raw_model.parameters()]
    if post_param_ids != pre_param_ids:
        raise RuntimeError(f"Post-optimizer patching mutated nn.Parameter identities on {arm}!")
    if _count_trunk_cudagraph_wrappers(raw_model) != 0:
        raise RuntimeError(f"{arm}: trunk CUDAGraph wrapper unexpectedly present after compile!")

    patch_info["channels_last_1x1_converted"] = cl_1x1_n
    patch_info["ps4x_sobel_wave8"] = _to_jsonable(ps4x_w8_rep)
    patch_info["mfbank_corr_q2_wave7"]["compiled_corr_in_mods"] = q2_compiled_corr_in
    patch_info["optimizer_stack"] = {
        "unified_aux_conv_normuon": bool(unified_aux is not None),
        "opt_wave2": _to_jsonable(opt_w2_info),
        "opt_wave3_syrk_ns": _to_jsonable(opt_w3_info),
        "opt_wave4_okls_tma_syrk": _to_jsonable(opt_w4_info),
        "fused_zclip_apply_scale": False,
    }

    return {
        "arm": arm,
        "preset": spec["preset"],
        "crossblock_mode": cb_mode,
        "distractor_loss_weight": ldist_w,
        "model": model,
        "raw_model": raw_model,
        "criterion": criterion,
        "optimizer": optimizer,
        "zclip": zclip,
        "averagers": averagers,
        "curriculum": curriculum,
        "horizon_geometry": geom,
        "compliance": compliance,
        "fp8_info": patch_info["fp8_info"],
        "norm_counts": patch_info["norm_counts"],
        "opt_hyperparams": opt_hyperparams,
        "s14_info": patch_info,
    }


def run_ptrbank_ldist_readiness_audit(
    arm_name: str = "all",
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """Zero-GPU comprehensive audit of Gen 8B Pillar-2 (`PtrBank-W8 + L_dist + S14 Q1/L2`) on `meta` + CPU."""
    from second_opt.vos.data import VOSMemmapDataset
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank, build_vos_model, partition_vos_model

    arms = (
        [G8B_PTR_Q1_NAME, G8B_PTR_L2_NAME]
        if str(arm_name).strip().lower() == "all"
        else [resolve_ptrbank_arm_name(arm_name)]
    )

    arm_audits: dict[str, Any] = {}
    for arm in arms:
        spec = GEN8B_PTR_ARM_SPECS[arm]
        with torch.device("meta"):
            m = build_vos_model(
                spec["preset"],
                t_len=8,
                img_size=512,
                hyena_backend="pytorch",
                grad_checkpoint=False,
            )
        pre_ids = [id(p) for p in m.parameters()]
        p_info = _apply_ptrbank_s14_model_patches(
            m,
            arm_name=arm,
            crossblock_mode=spec["crossblock_mode"],
            fp8_enabled=True,
            seed=42,
        )
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        ps4x_rep = patch_ps4x_sobel_wave8(m, fix_1x1_ddp_grad_stride=True)
        post_ids = [id(p) for p in m.parameters()]
        assert post_ids == pre_ids, f"Param IDs mutated on {arm}!"

        # Verify clean idempotent unpatch restores native `_compute_ptr_dist_features`
        un_rep = unpatch_ptr_distractor_mfbank_wave8(m)
        assert un_rep == 1
        mf_m = [x for x in m.modules() if isinstance(x, SelfBootstrappedMultiFrameBank)][0]
        assert not hasattr(mf_m, "_orig_wave8_compute_ptr_dist_features")

        arm_audits[arm] = {
            "preset": spec["preset"],
            "crossblock_mode": spec["crossblock_mode"],
            "default_ldist_weight": spec["default_ldist_weight"],
            "params_m": comp["params_m"],
            "n_tier1_matrices": comp["n_tier1_matrices"],
            "zero1_8gpu_imbalance": comp["zero1_8gpu_imbalance"],
            "norm_counts": p_info["norm_counts"],
            "wave6_nvfp4_mlp_count": p_info["wave6_nvfp4_mlp_count"],
            "q1_active_block_indices": p_info["q1_active_block_indices"],
            "mf_bank_out_dim": p_info["mf_bank_out_dim"],
            "ptr_distractor_mfbank_wave8": p_info["ptr_distractor_mfbank_wave8"],
            "mfbank_corr_q2_wave7": p_info["mfbank_corr_q2_wave7"],
            "ps4x_sobel_wave8": _to_jsonable(ps4x_rep),
            "trunk_cudagraph_wrappers": p_info["trunk_cudagraph_wrappers"],
            "param_ids_preserved": True,
            "unpatch_clean": True,
        }

    # Sibling coverage & zero eval leakage on gemini1
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )
    ds = VOSMemmapDataset(train_manifest, verify_sha256=False, load_siblings=True)
    sib_stats = dict(ds.sibling_coverage_stats())
    n_total = int(sib_stats.get("total_clips", len(ds)))
    n_with_sib = int(sib_stats.get("clips_with_siblings", 0))
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    assert sib_cov_pct > 50.0, f"Unexpectedly low sibling coverage on gemini1: {sib_cov_pct}%"

    # CPU L_dist r=2 halo guard & t=0 exclusion verification
    logits = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    target = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)
    target[:, :, :, 2:5, 2:5] = 1.0
    dist = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)
    dist[:, :, :, 2:5, 5:7] = 1.0    # within r=2 halo of target -> MUST get 0.0 grad!
    dist[:, :, :, 10:13, 10:13] = 1.0  # far sibling -> >0 grad on t>=1, 0.0 grad on t=0!
    ld = compute_distractor_loss(logits, target, dist)
    ld.backward()
    g = logits.grad
    assert g is not None
    t0_max_grad = float(g[:, 0].abs().max().item())
    halo_max_grad = float(g[:, 1:, :, 2:5, 5:7].abs().max().item())
    far_min_grad = float(g[:, 1:, :, 10:13, 10:13].abs().min().item())
    assert t0_max_grad == 0.0, f"L_dist leaked gradient onto t=0: {t0_max_grad}"
    assert halo_max_grad == 0.0, f"L_dist leaked gradient into r=2 halo: {halo_max_grad}"
    assert far_min_grad > 0.0, f"L_dist produced zero gradient on far sibling: {far_min_grad}"

    # Static hygiene check on runner itself
    src_text = Path(__file__).read_text()
    forbidden = (".amax(", "QuACK", "/home/catid/second", "torch.save(", "TrunkCUDAGraph", "YaadCUDAGraph", "RMSNorm2D")
    hygiene_hits = [tok for tok in forbidden if tok in src_text and f'"{tok}"' not in src_text]
    assert not hygiene_hits, f"Hygiene hits in runner: {hygiene_hits}"

    return {
        "arms": arm_audits,
        "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
        "sibling_coverage": {
            "n_total": n_total,
            "n_with_siblings": n_with_sib,
            "coverage_pct": sib_cov_pct,
        },
        "ldist_cpu_check": {
            "loss": round(float(ld.item()), 6),
            "t0_max_grad": t0_max_grad,
            "r2_halo_max_grad": halo_max_grad,
            "far_sibling_min_grad": round(far_min_grad, 6),
        },
        "anchor_json_present": DEFAULT_G8A_ANCHOR_JSON.exists(),
        "hygiene_clean": True,
    }


def run_ptrbank_ldist_gpu_smoke(
    arm_name: str = G8B_PTR_Q1_NAME,
    *,
    crossblock_mode: Literal["l2", "q1"] | None = None,
    distractor_loss_weight: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast GB300 smoke: 256->384->512 T=8/T=16 + real L_dist + interleave + BF16 CD + odd-aspect eval."""
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    arm = resolve_ptrbank_arm_name(arm_name)
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_ptrbank_s14_stack(
        arm,
        total_steps=64,
        device=dev,
        seed=seed,
        crossblock_mode=crossblock_mode,
        distractor_loss_weight=distractor_loss_weight,
        loss_cg_max_entries=4,
    )
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    ldist_w = float(stack["distractor_loss_weight"])
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(crit.forward).parameters
    has_step_async = hasattr(opt, "step_async")

    mf_bank = [m for m in raw_model.modules() if isinstance(m, SelfBootstrappedMultiFrameBank)][0]
    ptr_param_names = ("q_fg", "ptr_k_proj.weight", "ptr_out_proj.weight", "ptr_logit_scale", "ptr_dust_cos")

    def _synth(sz: int, t_len: int, b: int = 4) -> tuple[torch.Tensor, ...]:
        frames = torch.randn((b, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
        pm = torch.zeros((b, 1, sz, sz), device=dev, dtype=torch.float32)
        pm[:, :, sz // 6 : sz // 3, sz // 6 : sz // 3] = 1.0
        tgt = pm.unsqueeze(1).expand(b, t_len, 1, sz, sz).contiguous()
        dist = torch.zeros((b, t_len, 1, sz, sz), device=dev, dtype=torch.float32)
        dist[:, :, :, (2 * sz) // 3 : (5 * sz) // 6, (2 * sz) // 3 : (5 * sz) // 6] = 1.0
        vfm = torch.ones((b, t_len), device=dev, dtype=torch.bool)
        sw = torch.ones((b,), device=dev, dtype=torch.float32)
        return frames, pm, tgt, dist, vfm, sw

    set_lr_scale(opt, 1.0)
    model.train()
    all_finite = True
    ddp_grad_stride_mismatches: list[str] = []
    ptr_grads_verified = False
    ldist_values: list[float] = []

    def _one_step(
        frames: torch.Tensor,
        pm: torch.Tensor,
        tgt: torch.Tensor,
        dist: torch.Tensor,
        vfm: torch.Tensor,
        sw: torch.Tensor,
        *,
        check_strides_and_ptr: bool = False,
    ) -> float:
        nonlocal all_finite, ddp_grad_stride_mismatches, ptr_grads_verified
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = 0.10
            loss, _ = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vfm,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )
            if ldist_w > 0.0:
                ld = compute_distractor_loss(
                    out["mask_logits"],
                    tgt,
                    dist,
                    valid_frame_mask=vfm,
                    sample_weights=sw,
                )
                ldist_values.append(float(ld.detach().item()))
                loss = loss + ldist_w * ld
        loss.backward()
        if check_strides_and_ptr:
            ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
            named_mf = dict(mf_bank.named_parameters())
            for pn in ptr_param_names:
                p = named_mf[pn]
                if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
                    raise RuntimeError(f"Missing/non-finite PtrBank grad on {pn}!")
            ptr_grads_verified = True
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        ev1.record()
        ev1.synchronize()
        lf = float(loss.detach().item())
        if not math.isfinite(lf):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    stage_ms: dict[str, float] = {}
    ring_reset_log: list[dict[str, int]] = []
    prev_sz: int | None = None
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        if prev_sz is not None and sz != prev_sz:
            ring_reset_log.append(_reset_gen8a_nvfp4_rings(raw_model))
        prev_sz = sz
        b_in = _synth(sz, t_len)
        ts = [_one_step(*b_in, check_strides_and_ptr=(sz == 512 and t_len == 8 and i == 4)) for i in range(7)]
        stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(ts[4:]), 3)

    # Interleave 512^2 T=8 <-> 512^2 T=16 -> 0 Dynamo recompiles!
    if hasattr(opt, "on_precision_switch"):
        opt.on_precision_switch()
    b8 = _synth(512, 8)
    b16 = _synth(512, 16)
    comp_before_il = dynamo_compile_count()
    for _ in range(2):
        _one_step(*b8)
        _one_step(*b16)
    interleave_recompiles = int(dynamo_compile_count() - comp_before_il)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Step-90% BF16 cooldown
    c_before_cd = dynamo_compile_count()
    cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, opt)
    q1_active_after_cd = [
        i for i, b in enumerate(raw_model.blocks) if bool(getattr(b, "nvfp4_qkv_active", False))
    ]
    _one_step(*b8)
    _one_step(*b16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Eval eager guard check on T=8, T=16, AND odd-aspect 384x512 (0 recompiles, 0 cache delta, 0 _ptr_grid_cache!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
    raw_model.eval()
    c_before_eval = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    odd_f = torch.randn((2, 8, 3, 384, 512), device=dev, dtype=torch.bfloat16)
    odd_pm = torch.zeros((2, 1, 384, 512), device=dev, dtype=torch.float32)
    odd_pm[:, :, 100:180, 120:220] = 1.0
    with torch.inference_mode(), eval_eager_guard(raw_model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o8 = raw_model(b8[0][:2], b8[1][:2], return_aux=False)
        o16 = raw_model(b16[0][:2], b16[1][:2], return_aux=False)
        o_odd = raw_model(odd_f, odd_pm, return_aux=False)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after - cache_before)
    ptr_grid_cache_len = len(getattr(mf_bank, "_ptr_grid_cache", {}))
    eval_shapes_ok = (
        tuple(o8["mask_logits"].shape) == (2, 8, 1, 512, 512)
        and tuple(o16["mask_logits"].shape) == (2, 16, 1, 512, 512)
        and tuple(o_odd["mask_logits"].shape) == (2, 8, 1, 384, 512)
        and bool(torch.isfinite(o8["mask_logits"]).all().item())
        and bool(torch.isfinite(o16["mask_logits"]).all().item())
        and bool(torch.isfinite(o_odd["mask_logits"]).all().item())
    )
    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    s14_info = stack["s14_info"]

    del stack, model, raw_model, crit, opt, zclip, b8, b16, o8, o16, o_odd, odd_f, odd_pm
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "crossblock_mode": s14_info["crossblock_mode"],
        "distractor_loss_weight": ldist_w,
        "all_finite": bool(all_finite),
        "ptr_grads_verified": bool(ptr_grads_verified),
        "ldist_mean_loss": round(sum(ldist_values) / max(1, len(ldist_values)), 6) if ldist_values else 0.0,
        "ldist_nonzero": bool(ldist_values and max(ldist_values) > 0.0),
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
        "s14_info": s14_info,
        "stage_median_ms": stage_ms,
        "ring_reset_log": ring_reset_log,
        "peak_vram_gib": peak_vram_gib,
        "interleave_recompiles": interleave_recompiles,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "q1_active_after_cooldown": q1_active_after_cd,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "ptr_grid_cache_len": int(ptr_grid_cache_len),
        "eval_shapes_ok": bool(eval_shapes_ok),
    }


def run_ptrbank_ldist_iso_time(
    arm_name: str = G8B_PTR_Q1_NAME,
    *,
    steps: int | None = None,
    budget_s: float | None = 180.0,
    seed: int = 42,
    crossblock_mode: Literal["l2", "q1"] | None = None,
    distractor_loss_weight: float | None = None,
    eval_composed_s2l_rz: bool = True,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    loss_cg_max_entries: int = 4,
    tmp_dir: str | Path | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute one 100% DDP-native Gen 8B Pillar-2 (`PtrBank-W8 + L_dist`) `180s` Dual-Val + Composed + `T=16` run."""
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    arm = resolve_ptrbank_arm_name(arm_name)
    spec = GEN8B_PTR_ARM_SPECS[arm]
    cb_mode: Literal["l2", "q1"] = (
        crossblock_mode if crossblock_mode is not None else spec["crossblock_mode"]
    )
    ldist_w = (
        float(distractor_loss_weight)
        if distractor_loss_weight is not None
        else float(spec["default_ldist_weight"])
    )
    use_ldist = ldist_w > 0.0

    curriculum: HorizonCurriculum = HORIZON_PRESETS[GEN8A_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[GEN8A_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    eff_tmp = tmp_dir if tmp_dir is not None else f"{DEFAULT_G8B_PTR_TMP_ROOT}/{spec['short']}"
    tmp_path = _ensure_clean_shm_tmp(eff_tmp)
    device = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_ptrbank_s14_stack(
            arm,
            total_steps=100,
            device=device,
            seed=seed,
            crossblock_mode=cb_mode,
            distractor_loss_weight=ldist_w,
            loss_cg_max_entries=loss_cg_max_entries,
        )
        pref_p = _build_ptrbank_train_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed + 777,
            augment=augment,
            load_siblings=use_ldist,
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            accepts_corr_aux_p = "corr_aux_dict" in inspect.signature(probe["criterion"].forward).parameters
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(
                        st, return_metadata=True, force_synth=force_synth
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"],
                        batch,
                        return_aux=True,
                        progress=0.0,
                        meta=meta,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra: dict[str, Any] = {}
                        if accepts_corr_aux_p and corr_aux:
                            extra["corr_aux_dict"] = corr_aux
                            extra["corr_aux_weight"] = 0.10
                        loss, _ = probe["criterion"](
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
                        dist_m = getattr(batch, "distractor_mask", None)
                        if use_ldist and dist_m is not None:
                            loss = loss + ldist_w * compute_distractor_loss(
                                out["mask_logits"],
                                batch.target_masks,
                                dist_m,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                sample_weights=batch.sample_weights,
                            )
                    loss.backward()
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async_p:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    if it >= n_warm:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                return round(statistics.median(times), 3) if times else 180.0

            calib_ms = {}
            seen_k: set[tuple[int, int]] = set()
            prev_calib_sz: int | None = None
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key not in seen_k:
                    seen_k.add(key)
                    if prev_calib_sz is not None and int(st.img_size) != prev_calib_sz:
                        _reset_gen8a_nvfp4_rings(probe["raw_model"])
                    prev_calib_sz = int(st.img_size)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_gen8a_runtime(probe["criterion"], clear_fp8_sdpa=True)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_ptrbank_s14_stack(
        arm,
        total_steps=total_steps,
        device=device,
        seed=seed,
        crossblock_mode=cb_mode,
        distractor_loss_weight=ldist_w,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    pref = _build_ptrbank_train_prefetcher(
        train_manifest,
        batch_size=4,
        device=device,
        seed=seed,
        augment=augment,
        load_siblings=use_ldist,
    )
    ds_train = getattr(getattr(pref, "loader", None), "dataset", None)
    sib_stats = dict(ds_train.sibling_coverage_stats()) if (ds_train is not None and hasattr(ds_train, "sibling_coverage_stats")) else {}
    n_ds_total = int(sib_stats.get("total_clips", len(ds_train) if ds_train is not None else 0))
    n_ds_sib = int(sib_stats.get("clips_with_siblings", 0))
    sib_cov_pct = round(float(sib_stats.get("coverage_pct", 0.0)), 2)
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    c_before_bf16_cd = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    horizon_switches = 0
    ring_reset_events: list[dict[str, int]] = []
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    ldist_active_steps = 0
    ldist_nonzero_steps = 0
    ldist_loss_sum = 0.0
    ldist_loss_max = 0.0
    prev_progress: float | None = None
    prev_img_size: int | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)

            if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                ring_reset_events.append(_reset_gen8a_nvfp4_rings(raw_model))
            prev_img_size = int(cur_st.img_size)

            aug_p = curriculum.stage_aug_params(
                progress,
                R6_STAR_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
            )
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(pref, "set_aug_probs"):
                pref.set_aug_probs(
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

            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = _apply_gen8a_cooldown_bf16(raw_model, optimizer)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(
                raw_model,
                batch,
                return_aux=True,
                progress=progress,
                meta=meta,
            )
            ld_val_t: torch.Tensor | None = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra = {}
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
                dist_m = getattr(batch, "distractor_mask", None)
                if use_ldist and dist_m is not None:
                    ld_val_t = compute_distractor_loss(
                        out["mask_logits"],
                        batch.target_masks,
                        dist_m,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        sample_weights=batch.sample_weights,
                    )
                    loss = loss + ldist_w * ld_val_t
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
            t_cur = int(batch.frames.shape[1])
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {arm} at step {step} ({skey}): {loss_f}")
            losses.append(loss_f)
            if ld_val_t is not None:
                ld_f = float(ld_val_t.detach().item())
                if not math.isfinite(ld_f):
                    raise RuntimeError(f"Non-finite L_dist on {arm} at step {step}: {ld_f}")
                ldist_active_steps += 1
                if ld_f > 0.0:
                    ldist_nonzero_steps += 1
                ldist_loss_sum += ld_f
                ldist_loss_max = max(ldist_loss_max, ld_f)

            stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
            seen = stage_seen_steps[skey]
            if seen == 2:
                stage_lock_compile[skey] = dynamo_compile_count()
                stage_steady_recompiles.setdefault(skey, 0)
            elif seen > 2 and not in_bf16_cooldown:
                if (not cur_st.use_synth_t16) or (t_cur == 16):
                    stage_steady_recompiles[skey] = max(
                        stage_steady_recompiles.get(skey, 0),
                        dynamo_compile_count() - stage_lock_compile[skey],
                    )
                stage_step_ms.setdefault(skey, []).append(step_ms)

        if in_bf16_cooldown:
            bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
    finally:
        pref.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean pre-eval teardown + guaranteed BF16 eval guard!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    set_wave7_nvfp4_qkv_enabled(raw_model, False)
    _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`1,883` Tracks) + Composed S2L+RZ+HMM + Native `T=16` Stress Eval ----
    dual_val_res = None
    composed_s2l_rz_res = None
    t16_eval_res = None
    eval_recompiles = 0
    eval_cache_delta = 0
    if not skip_val:
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)
        pri_split = CachedVOSValSplit(
            primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        cust_split = CachedVOSValSplit(
            custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )

        best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
        if eval_composed_s2l_rz and val_max_batches is None:
            composed_s2l_rz_res = {}
            if best_pri_tag != "live" and best_pri_tag in averagers.active_tags():
                with averagers.swap_in_tag(best_pri_tag) as swapped:
                    if swapped:
                        composed_s2l_rz_res[f"primary:{best_pri_tag}"] = _evaluate_composed_s2l_rz_hmm_split(
                            raw_model, primary_val_manifest, device=device, batch_size=val_batch_size
                        )
            else:
                composed_s2l_rz_res["primary:live"] = _evaluate_composed_s2l_rz_hmm_split(
                    raw_model, primary_val_manifest, device=device, batch_size=val_batch_size
                )
            if best_cust_tag != "live" and best_cust_tag in averagers.active_tags():
                with averagers.swap_in_tag(best_cust_tag) as swapped:
                    if swapped:
                        composed_s2l_rz_res[f"custom:{best_cust_tag}"] = _evaluate_composed_s2l_rz_hmm_split(
                            raw_model, custom_val_manifest, device=device, batch_size=val_batch_size
                        )
            else:
                composed_s2l_rz_res["custom:live"] = _evaluate_composed_s2l_rz_hmm_split(
                    raw_model, custom_val_manifest, device=device, batch_size=val_batch_size
                )

        t16_pri_split = (
            pri_split
            if int(t16_val_batch_size) == int(val_batch_size)
            else CachedVOSValSplit(
                primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches
            )
        )
        t16_eval_res = {
            "live": evaluate_long_horizon_t16(
                raw_model,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        }
        if best_pri_tag != "live" and best_pri_tag in averagers.active_tags():
            with averagers.swap_in_tag(best_pri_tag) as swapped:
                if swapped:
                    t16_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )
        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)

    n_trunk_cg = _count_trunk_cudagraph_wrappers(raw_model)
    if n_trunk_cg != 0:
        raise RuntimeError(f"{arm}: expected 0 trunk CUDAGraph wrappers, found {n_trunk_cg}")

    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    dom_summary = _extract_distractor_domains_summary(dual_val_res, composed_s2l_rz_res, t16_eval_res)
    res: dict[str, Any] = {
        "arm": arm,
        "description": spec["description"],
        "preset": spec["preset"],
        "crossblock_mode": cb_mode,
        "distractor_loss_weight": ldist_w,
        "ldist_stats": {
            "sibling_coverage_pct": sib_cov_pct,
            "n_train_clips": n_ds_total,
            "n_clips_with_siblings": n_ds_sib,
            "active_steps": int(ldist_active_steps),
            "nonzero_mask_steps": int(ldist_nonzero_steps),
            "mean_ldist_loss": round(ldist_loss_sum / max(1, ldist_active_steps), 6) if ldist_active_steps else 0.0,
            "max_ldist_loss": round(ldist_loss_max, 6),
        },
        "layer_pattern": spec["layer_pattern"],
        "curriculum": GEN8A_CURRICULUM_NAME,
        "schedule": GEN8A_SCHEDULE_NAME,
        "use_rmsnorm2d_stem_decoder": False,
        "use_trunk_cudagraph": False,
        "trunk_cudagraph_wrappers": int(n_trunk_cg),
        "norm_counts": stack["norm_counts"],
        "s14_info": stack["s14_info"],
        "compliance": stack["compliance"],
        "fp8_info": stack["fp8_info"],
        "opt_hyperparams": stack["opt_hyperparams"],
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "total_steps": int(total_steps),
        "budget_s": budget_s,
        "seed": int(seed),
        "train_s": round(train_s, 3),
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "horizon_switches": int(horizon_switches),
        "nvfp4_ring_resets": len(ring_reset_events),
        "nvfp4_ring_reset_events": ring_reset_events,
        "synth_t16_steps": int(synth_t16_steps),
        "stage3_native_t8_steps": int(stage3_native_t8_steps),
        "cooldown_recompiles": int(bf16_cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "eval_recompiles": int(eval_recompiles),
        "eval_cache_delta": int(eval_cache_delta),
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "calib_ms": ({f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None),
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_steps": stage_seen_steps,
        "stage_steady_recompiles": stage_steady_recompiles,
        "stage_median_ms": {
            k: round(statistics.median(v), 3) if v else 0.0 for k, v in stage_step_ms.items()
        },
        "all_finite": True,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "distractor_domains_summary": dom_summary,
        "dual_val": dual_val_res,
        "composed_s2l_rz_hmm": composed_s2l_rz_res,
        "long_horizon_t16_eval": t16_eval_res,
    }
    res["comparison_vs_g8a_arm1"] = build_comparison_vs_g8a_arm1(res)
    return res


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Track 2 Gen 8B Pillar-2: PtrBank-W8 + L_dist + S14 Q1/L2 Controlled 180s A/B Runner"
    )
    ap.add_argument("--arm", type=str, default="ptrbank_q1", help="ptrbank_q1 | ptrbank_l2 | all (dry-run/smoke only)")
    ap.add_argument("--crossblock-mode", type=str, default=None, choices=["l2", "q1"])
    ap.add_argument("--distractor-loss-weight", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--no-composed-s2l-rz", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    arm_arg = str(args.arm).strip().lower()
    cb_override: Literal["l2", "q1"] | None = (
        ("q1" if args.crossblock_mode == "q1" else "l2") if args.crossblock_mode is not None else None
    )
    if arm_arg == "all":
        if not (args.dry_run or args.smoke):
            raise ValueError(
                "Strictly 1 arm per gpu_lock.sh hold for full 180s runs (pass --arm ptrbank_q1 or --arm ptrbank_l2)!"
            )
        if args.dry_run:
            rep: Any = run_ptrbank_ldist_readiness_audit("all")
        else:
            rep = {
                a: run_ptrbank_ldist_gpu_smoke(
                    a, crossblock_mode=cb_override, distractor_loss_weight=args.distractor_loss_weight
                )
                for a in (G8B_PTR_Q1_NAME, G8B_PTR_L2_NAME)
            }
    else:
        arm = resolve_ptrbank_arm_name(arm_arg)
        if args.dry_run:
            rep = run_ptrbank_ldist_readiness_audit(arm)
        elif args.smoke:
            rep = run_ptrbank_ldist_gpu_smoke(
                arm,
                crossblock_mode=cb_override,
                distractor_loss_weight=args.distractor_loss_weight,
                seed=int(args.seed),
            )
        else:
            rep = run_ptrbank_ldist_iso_time(
                arm,
                steps=args.steps,
                budget_s=(None if args.steps is not None else args.budget_s),
                seed=int(args.seed),
                crossblock_mode=cb_override,
                distractor_loss_weight=args.distractor_loss_weight,
                eval_composed_s2l_rz=(not bool(args.no_composed_s2l_rz)),
                val_batch_size=int(args.val_batch_size),
                t16_val_batch_size=int(args.t16_val_batch_size),
                val_max_batches=args.val_max_batches,
                skip_val=bool(args.skip_val),
            )
    txt = json.dumps(_to_jsonable(rep), indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "DEFAULT_G8A_ANCHOR_JSON",
    "G8B_PTR_L2_NAME",
    "G8B_PTR_Q1_NAME",
    "GEN8B_PTR_ARM_SPECS",
    "build_comparison_vs_g8a_arm1",
    "build_ptrbank_s14_stack",
    "resolve_ptrbank_arm_name",
    "run_ptrbank_ldist_gpu_smoke",
    "run_ptrbank_ldist_iso_time",
    "run_ptrbank_ldist_readiness_audit",
]


if __name__ == "__main__":
    raise SystemExit(main())
