"""Track 2 Workstream 1 (`gb300_frontier_archs/transfer_ablations/`):
Transfer Schedule, Optimizer, 3-Stage ProgRes, & Tier-1 Arch Iso-Time Dual-Val Ablations.

All arms are 100% from-scratch, uniformly accelerated by the verified S7 Pure Lossless stack
(`gb300_speedup_lab`), and evaluated strictly on pinned Dual-Val (`val_videos_local.json`
Primary J&F + Occ@0.50 + HMM-Bayes + `custom_val_videos_local.json` 26-domain Custom J&F).

Strictly read-only imports from `second_opt` (`b300_400m_scratch`) and `gb300_speedup_lab`.
"""

from __future__ import annotations

from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_dual_val_split,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    S7_LOSSLESS_CORE_NO_EMA,
    S8_WAVE3_CG_EXTRA,
    TRANSFER_ABLATION_ARMS,
    TransferAblationArm,
    TransferStackBundle,
    apply_asymkv_min_hw_guard,
    audit_model_compliance,
    build_ablation_stack,
    inspect_optimizer_hyperparams,
    tag_gdn2_gates_no_wd,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    PROGRES_PRESETS,
    SCHEDULE_PRESETS,
    DualAveragerTracker,
    ProgResCurriculum,
    ProgResStage,
    ScheduleConfig,
    analyze_schedule_integrals,
    compute_lr_scale,
    resize_batch_for_stage,
    validate_progres_geometry,
)

__all__ = [
    "CachedVOSValSplit",
    "DEFAULT_CUSTOM_VAL_MANIFEST",
    "DEFAULT_PRIMARY_VAL_MANIFEST",
    "DEFAULT_TRAIN_MANIFEST",
    "DualAveragerTracker",
    "PROGRES_PRESETS",
    "ProgResCurriculum",
    "ProgResStage",
    "S7_LOSSLESS_CORE_NO_EMA",
    "S8_WAVE3_CG_EXTRA",
    "SCHEDULE_PRESETS",
    "ScheduleConfig",
    "TRANSFER_ABLATION_ARMS",
    "TransferAblationArm",
    "TransferStackBundle",
    "analyze_schedule_integrals",
    "apply_asymkv_min_hw_guard",
    "audit_model_compliance",
    "build_ablation_stack",
    "compute_lr_scale",
    "evaluate_dual_val_split",
    "evaluate_full_dual_val",
    "inspect_optimizer_hyperparams",
    "resize_batch_for_stage",
    "tag_gdn2_gates_no_wd",
    "validate_progres_geometry",
]
