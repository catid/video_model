"""Optimization, EMA, Muon, and evaluation utilities for fixed-budget VOS distillation."""

from src.optim.ema import (
    EMAConfig,
    MultiEMATracker,
    SingleEMAShadow,
    build_multi_ema_from_config,
    default_distill_ema_configs,
    fast_distill_ema_configs,
    fast_distill_ema_with_swa85_configs,
    fast_distill_ema_with_swa_configs,
    power_ema_gamma_from_sigma,
    power_ema_sigma_from_gamma,
)
from src.optim.eval_utils import (
    assign_videos_lpt,
    evaluate_manifest_distill,
    evaluate_multi_ema_manifest,
    get_vos_dataset_classes,
    get_vos_metrics_funcs,
)
from src.optim.model_soup import (
    average_state_dicts,
    build_greedy_soup,
    build_uniform_soup,
    extract_checkpoint_state_dict,
    reconcile_aliased_state_dict,
    save_checkpoint_atomic,
    verify_alias_parity,
)
from src.optim.muon import (
    MuonWithAuxAdamW,
    build_muon_optimizer,
    build_muon_param_groups,
    is_muon_parameter,
    zeropower_via_newtonschulz5,
)

__all__ = [
    "EMAConfig",
    "SingleEMAShadow",
    "MultiEMATracker",
    "power_ema_sigma_from_gamma",
    "power_ema_gamma_from_sigma",
    "default_distill_ema_configs",
    "fast_distill_ema_configs",
    "fast_distill_ema_with_swa_configs",
    "fast_distill_ema_with_swa85_configs",
    "build_multi_ema_from_config",
    "assign_videos_lpt",
    "evaluate_manifest_distill",
    "evaluate_multi_ema_manifest",
    "get_vos_dataset_classes",
    "get_vos_metrics_funcs",
    "average_state_dicts",
    "build_greedy_soup",
    "build_uniform_soup",
    "extract_checkpoint_state_dict",
    "reconcile_aliased_state_dict",
    "save_checkpoint_atomic",
    "verify_alias_parity",
    "MuonWithAuxAdamW",
    "build_muon_optimizer",
    "build_muon_param_groups",
    "is_muon_parameter",
    "zeropower_via_newtonschulz5",
]
