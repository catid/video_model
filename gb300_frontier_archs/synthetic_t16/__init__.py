"""Track 2 Workstream 3B (`R7-1` + `R7-3A` + `R7-4`): Pure-GPU `Synthetic-T16` Curriculum & Long-Horizon `reappear_J` Evaluator."""

from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    HorizonStage,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
    compute_yaad_vis_tf_alpha,
)
from gb300_frontier_archs.synthetic_t16.evaluator import (
    compare_t8_vs_t16_reappear,
    evaluate_anchor_pinned_sliding_window,
    evaluate_long_horizon_t16,
)
from gb300_frontier_archs.synthetic_t16.generator import (
    MODE_CLEAN_LONG,
    MODE_CUT_REENTRY,
    MODE_DOUBLE_OCC_REAPPEAR,
    MODE_NAMES,
    MODE_PINGPONG_CROSSING,
    SYNTH_T16_PRESETS,
    SyntheticT16Config,
    SyntheticT16Metadata,
    synthesize_long_horizon_clip_gpu,
    verify_zero_eval_leakage,
)

__all__ = [
    "HORIZON_PRESETS",
    "HorizonCurriculum",
    "HorizonStage",
    "MODE_CLEAN_LONG",
    "MODE_CUT_REENTRY",
    "MODE_DOUBLE_OCC_REAPPEAR",
    "MODE_NAMES",
    "MODE_PINGPONG_CROSSING",
    "SYNTH_T16_PRESETS",
    "SyntheticT16BatchAdapter",
    "SyntheticT16Config",
    "SyntheticT16Metadata",
    "build_model_forward_kwargs",
    "compare_t8_vs_t16_reappear",
    "compute_calibrated_steps_multistage",
    "compute_yaad_vis_tf_alpha",
    "evaluate_anchor_pinned_sliding_window",
    "evaluate_long_horizon_t16",
    "synthesize_long_horizon_clip_gpu",
    "verify_zero_eval_leakage",
]
