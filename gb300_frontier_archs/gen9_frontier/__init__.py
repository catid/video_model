"""Track 2 Gen 9 Frontier (`gb300_frontier_archs/gen9_frontier/`).

100% from-scratch, DDP-native (`0` CUDAGraphs, `100%` original `GroupNorm`, `0` norm swaps,
`48/48` Tier-1 MXFP8, `1.0000x` 8-GPU ZeRO-1) implementations of:
  1. Gen 9 `Eval-v3` (Chunk-1 cache sharing, `2xB` batched TTA, clamped confidence-weighted
     logit TTA fusion, `ROI-Guard 4` H-Flip agreement damping, strictly-causal `512^2 + 640^2` TTA)
     + Gen 9 Recipe Cure (`aug_cooldown_end_frac=0.90`, narrow Power-EMA `0.015/0.030/0.060` @ `k=2`,
     `swa_85/90/95` + `0.5*EMA + 0.5*SWA_95` weight-space blend, strictly monotonic zero-teleport
     long-span `tsp`, annealed `L_dist` `0 -> 0.15 -> 0.06`, calibrated `44%` scale-aug balance).
  2. Gen 9 Frontier Arch Pillars (`CausalObjDistQ8` under `mid_corr_block.obj_dist_q8`,
     `S8WindowFusion` under `decoder.s8_win_fusion`, and `640^2` SIREN `coord_step=1/31` fix).
"""

from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    CausalObjDistQ8,
    S8WindowFusion,
    compute_causal_obj_dist_q8_loss,
    patch_causal_obj_dist_q8,
    patch_s8_window_fusion,
    patch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    Gen9AveragerTracker,
    Gen9RecipeCureConfig,
    Gen9VOSBatchPrefetcher,
    apply_causal_hmm_bayes_v2,
    apply_monotonic_long_span_tsp,
    combine_binary_hflip_tta_v3,
    compute_causal_adj_frame_continuity,
    compute_gen9_aug_cooldown_remain,
    compute_gen9_ldist_weight,
    evaluate_gen9_eval_v3_batches,
    evaluate_gen9_eval_v3_manifest,
)

__all__ = [
    "CausalObjDistQ8",
    "Gen9AveragerTracker",
    "Gen9RecipeCureConfig",
    "Gen9VOSBatchPrefetcher",
    "S8WindowFusion",
    "apply_causal_hmm_bayes_v2",
    "apply_monotonic_long_span_tsp",
    "combine_binary_hflip_tta_v3",
    "compute_causal_adj_frame_continuity",
    "compute_causal_obj_dist_q8_loss",
    "compute_gen9_aug_cooldown_remain",
    "compute_gen9_ldist_weight",
    "evaluate_gen9_eval_v3_batches",
    "evaluate_gen9_eval_v3_manifest",
    "patch_causal_obj_dist_q8",
    "patch_s8_window_fusion",
    "patch_siren_640_coord_step",
]
