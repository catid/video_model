"""1-Call `walnut` Drop-In Speedup Integration & Full `train_vos.py` Lifecycle Verification.

Provides production-ready drop-in integration for the verified GB300 / B300 Gen-7 Wave-4/5 Track-1+2 stacks
— including **#1 ALL-TIME Pure-Lossless `S10-CG + opt_wave3_syrk_ns`** (`s10_lossless`: `stem_decoder_wave5` +
`fused_gn_gelu` + `opt_wave3_syrk_ns`, `17/17` original `GroupNorm` intact, `384^2 97.75 ms / 512^2 155.73 ms`,
blended `132.54 ms` [`1.543×`] @ `34.65 GiB`), **#1 ALL-TIME 5/5 `T=8` Dense-Query Grand Slam
`s10_ult3_nvfp4_dense_asymkv`** (`ult3` + `S10` + `opt_wave3_syrk_ns`: `100%` dense query,
`FusedAsymKV(min_hw=24)` + `NVFP4[0..6]` MRO + `4× cuDNN 9.26 FP8 SDPA (8200, 2824)` — `40.60%` Pri HMM /
`64.48%` Cust Macro / `65.20%` Cust Micro @ `36.26 GiB`), **#1 ALL-TIME Unified `T=8 + T=16` Flagship
`s10_ult5_nvfp4_dense_asymkv_t16`** (`ult5` + `S10` + `opt_wave3_syrk_ns` + `TrunkCUDAGraph(max_cached_stages=2)`
+ `FastVOSLossV2Wave3(max_graph_entries=4)`: `44.00%` `T=16` HMM / `39.51%` `T=8` Raw / `277.6 ms` `512^2 T=16`
@ `53.08 GiB`), plus Wave-4 `S9` / `S9-CG+AsymKV` / `s9_ult2_nvfp4_cudnn_fp8` / `SPRINT` / `A12` and legacy
`S6` / `A2` / `A5` presets — with full compatibility for `6c29c46` (`pre/post_aux_conv_opt`,
`steady_mono_graphs`), progressive resolution (`256^2 -> 384^2 -> 512^2 -> 512^2 T=16`), zero-recompile BF16 &
SPRINT cooldowns, variable-aspect `eval_eager_guard`, bit-exact EMA/SWA restore, and 8-GPU
`SplitPhaseShardingPlan` BF16 `all_gather`.

Strictly read-only imports from `second_opt` and sibling `gb300_speedup_lab/` modules.
"""

from __future__ import annotations

import contextlib
import inspect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.regional_compile import (
    _collect_instance_caches,
    _collect_module_level_caches,
    eval_eager_guard,
)
from gb300_speedup_lab.integration.stacked_speedups import (
    SpeedupContext,
    apply_stage,
    parse_enable_features,
    validate_wired_features,
)

DEFAULT_TRAIN_MANIFEST = "/dev/shm/gb300_vos/manifests/train_manifest_v4_local_subset.json"
DEFAULT_VAL_MANIFEST = "/dev/shm/gb300_vos/manifests/val_videos_local.json"

# Exact gen6c_2 optimizer kwargs (`walnut` flagship `hyb_norokls_normuon_v3` AOL + MARS)
GEN6C_OPT_KWARGS: dict[str, Any] = {
    "mlp_lr": 0.00105,
    "mlp_wd": 0.043,
    "mlp_ns_precond": "aol",
    "aux_conv_lr": 0.001,
    "aux_conv_wd": 0.03,
    "aux_conv_ns_precond": "aol",
    "aux_corr_lr_scale": 1.5,
    "nesterov_alpha": 0.5,
    "sketch_seed": 42,
}

# Features that alter `nn.Parameter` objects / shapes or select a non-default model architecture
# and MUST run BEFORE `partition_vos_model` / optimizer creation.
# Note: `fused_gn_gelu` and `asymkv_fused_mxfp8` (avg-pool, `min_hw=24`) preserve 100% of
# `nn.Parameter` identities in-place and work as literal 1-line post-optimizer drop-ins!
PRE_OPT_MUTATING_FEATURES: frozenset[str] = frozenset(
    {
        "preset_2h4g2a",
        "preset_sprint_2h2g4a",
        "preset_sprint_2h4g2a",
        "rmsnorm2d_stem_decoder",
        "asymkv_fa3d",
        "pixelshuffle4x",
        "two_tap_decoder",
        "sprint_vos",
    }
)

# Canonical verified presets matching `gb300_speedup_lab/RESULTS.md` (`eb087db`)
_S6_CORE_NO_EMA: tuple[str, ...] = (
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
)

# Gen 7 Wave-4 Pure Lossless Core (S9 / S9-CG): keeps 100% original `nn.GroupNorm` math via
# `fused_gn_gelu` (ZERO `RMSNorm2D`!) + Wave-3 `hyena_wave3` + `vos_loss_wave3` + `trunk_cudagraph`.
_S9_CORE_NO_CG_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "corr_hyena_fast",
    "hyena_wave3",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "vos_loss_wave3",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
)
_S9_CORE_NO_EMA: tuple[str, ...] = _S9_CORE_NO_CG_NO_EMA + ("trunk_cudagraph",)

# Gen 7 Wave-5 Pure Lossless Core (S10 / S10-CG): adds `stem_decoder_wave5` (pure-Triton fused
# SobelBoundaryConvexUpsample2x + zero-cat ConvGNAct splits, `17/17` original `GroupNorm` intact,
# ZERO `RMSNorm2D`!) + Wave-5B `opt_wave3_syrk_ns` (Blackwell 2D-TMA upper-tri SYRK & fused A^2+Poly!).
_S10_CORE_NO_CG_NO_EMA: tuple[str, ...] = (
    "fused_gn_gelu",
    "stem_decoder_wave5",
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "gdn2_fast",
    "corr_hyena_fast",
    "hyena_wave3",
    "gaa_flat_concat",
    "channels_last_1x1",
    "regional_compile",
    "vos_loss_wave3",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
    "opt_wave3_syrk_ns",
)
_S10_CORE_NO_EMA: tuple[str, ...] = _S10_CORE_NO_CG_NO_EMA + ("trunk_cudagraph",)

# Presets whose default TrunkCUDAGraph / VOSLoss CG capacity targets interleaved `T=8 <-> T=16`
_T16_INTERLEAVE_PRESETS: frozenset[str] = frozenset(
    {
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
    }
)

WALNUT_PRESETS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    # --- Legacy Wave-2 S6 / A2 / A5 presets (preserved for 100% backward compatibility) ---
    "s6_lossless": _S6_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    "s6_lossless_k1": _S6_CORE_NO_EMA + ("batched_sharded_ema",),
    "s6_lossless_swa": _S6_CORE_NO_EMA + ("late_tail_swa",),
    "s6_rmsnorm2d": ("rmsnorm2d_stem_decoder",) + _S6_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    "a2_nvfp4": (
        "rmsnorm2d_stem_decoder",
        "nvfp4_mlp",
    )
    + _S6_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "a5_tier2_swa": (
        "preset_2h4g2a",
        "rmsnorm2d_stem_decoder",
        "asymkv_fa3d",
        "pixelshuffle4x",
        "nvfp4_mlp",
    )
    + _S6_CORE_NO_EMA
    + ("late_tail_swa",),
    # --- Gen 7 Wave-4 Production Presets (ALL keep original GroupNorm via `fused_gn_gelu`, ZERO `RMSNorm2D`!) ---
    # 1. Pure Lossless S9-CG (1-line drop-in, 105.96 / 168.57 ms, 35.02 GiB `-26.72 GiB` vs S0)
    "s9_lossless": _S9_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 2. Pure Lossless S9 without TrunkCUDAGraph (1-line drop-in, 164.80 ms @ 512^2, 48.56 GiB)
    "s9_lossless_no_cg": _S9_CORE_NO_CG_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 3. Pure Lossless S9-CG + LateTailSWA (1-line drop-in, lazy BF16 Philox-SR tail averaging)
    "s9_lossless_swa": _S9_CORE_NO_EMA + ("late_tail_swa",),
    # 4. Dense-Query Champion S9-CG+AsymKV (`min_hw=24` built-in, 1-line drop-in, 99.58 / 153.06 ms, 1.553x, 34.70 GiB)
    "s9_asymkv_champ": ("asymkv_fused_mxfp8",) + _S9_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 5. Gen 7 `champ1`: SPRINT 2H:2G:4A (4x FA3D, full-res s=2 Sobel decoder + intact GroupNorm + TrunkCG)
    "s9_sprint_2h2g4a": (
        "preset_sprint_2h2g4a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # 6. Gen 7 `champ2` (#1 Overall HMM / DAVIS / LVOS): SPRINT 2H:4G:2A (full-res s=2 Sobel + intact GroupNorm + TrunkCG)
    "s9_sprint_2h4g2a": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # Alias to the flagship Gen 7 SPRINT 2H:4G:2A champion
    "s9_sprint_champ": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    # 7. `eb087db` A12 Production SPRINT 3:1 + PS4x + SWA Frontier (80.56 / 116.66 ms, 2.001x, 29.73 GiB, 0 RMSNorm2D!)
    "a12_sprint_ps4x_swa": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "pixelshuffle4x",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # 8. `eb087db` A12b Production SPRINT 4xFA + PS4x + SWA Frontier (80.09 / 118.34 ms, 1.985x, 29.73 GiB, 0 RMSNorm2D!)
    "a12b_sprint_ps4x_swa": (
        "preset_sprint_2h2g4a",
        "sprint_vos",
        "pixelshuffle4x",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # 9. `ec5f145` Ultimate #2 ALL-TIME OVERALL CHAMPION (40.50% HMM, 65.02% Cust Micro, 36.83 GiB, 1,456 st!):
    #    SPRINT 3:1 + P1-K6 GroupNorm + NVFP4 blocks[0..6] (min_m=10000) + cuDNN 9.26 FP8 SDPA + TrunkCG
    "s9_ult2_nvfp4_cudnn_fp8": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S9_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s9_ult2_nvfp4_cudnn_fp8_swa": (
        "preset_sprint_2h4g2a",
        "sprint_vos",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S9_CORE_NO_EMA
    + ("late_tail_swa",),
    # --- Gen 7 Wave-5 Production Presets (`S10` + `ult3` + `ult5` + `opt_wave3_syrk_ns` — ALL 1-Line Drop-Ins!) ---
    # 10. `7285e23`+`bba28c3`+`b3e4db7` #1 ALL-TIME Pure Lossless S10-CG+OptW3 (`384^2 97.75 ms / 512^2 155.73 ms`, `1.543x`, `34.65 GiB`, 17/17 GN!)
    "s10_lossless": _S10_CORE_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 11. Pure Lossless S10 without TrunkCUDAGraph (`512^2 153.73 ms`, `47.89 GiB`, 8x B300 DDP overlap friendly!)
    "s10_lossless_no_cg": _S10_CORE_NO_CG_NO_EMA + ("batched_sharded_ema", "ema_k4"),
    # 12. Pure Lossless S10-CG + LateTailSWA
    "s10_lossless_swa": _S10_CORE_NO_EMA + ("late_tail_swa",),
    # 13. `f8b5f07`+`7285e23`+`bba28c3` #1 ALL-TIME 5/5 `T=8` GRAND SLAM (`ult3` + `S10` + `opt_wave3_syrk_ns`):
    #     100% Dense Query (ZERO token drop!), FusedAsymKV(min_hw=24) + NVFP4[0..6] MRO (min_m=10000) +
    #     4x cuDNN 9.26 FP8 SDPA (8200, 2824) + S10 Pure Lossless (17/17 GN!) + opt_wave3_syrk_ns — literal 1-line drop-in!
    "s10_ult3_nvfp4_dense_asymkv": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s10_ult3_nvfp4_dense_asymkv_swa": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("late_tail_swa",),
    # 14. `189a65f`+`7285e23`+`bba28c3` #1 ALL-TIME UNIFIED `T=8 + T=16` FLAGSHIP (`44.00%` T=16 HMM / `39.51%` T=8 Raw):
    #     Exact `s10_ult3_nvfp4_dense_asymkv` stack auto-configured with `TrunkCUDAGraph(max_cached_stages=2)` +
    #     `FastVOSLossV2Wave3(max_graph_entries=4)` + cuDNN FP8 SDPA on BOTH `(8200, 2824)` & `(16392, 4872)`!
    "s10_ult5_nvfp4_dense_asymkv_t16": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("batched_sharded_ema", "ema_k4"),
    "s10_ult5_nvfp4_dense_asymkv_t16_swa": (
        "asymkv_fused_mxfp8",
        "nvfp4_mlp",
        "nvfp4_fused_rmsnorm",
        "cudnn_fp8_sdpa",
    )
    + _S10_CORE_NO_EMA
    + ("late_tail_swa",),
}


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    return cur


def resolve_preset_features(
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
) -> list[str]:
    """Resolve a preset name and/or explicit feature list into a validated, deduplicated feature list."""
    out: list[str] = []
    if preset is not None and str(preset).strip():
        key = str(preset).strip().lower()
        if key not in WALNUT_PRESETS:
            raise ValueError(
                f"Unknown walnut preset {preset!r}. Expected one of: {sorted(WALNUT_PRESETS)}"
            )
        out.extend(WALNUT_PRESETS[key])

    if features is not None:
        extra = parse_enable_features(features) if isinstance(features, str) else list(features)
        for f in extra:
            if f not in out:
                out.append(f)

    if out:
        validate_wired_features(out)
        if ("fused_gn_gelu" in out or "stem_decoder_wave5" in out) and "rmsnorm2d_stem_decoder" in out:
            raise ValueError(
                "Cannot combine 'fused_gn_gelu'/'stem_decoder_wave5' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'!"
            )
        model_presets = [
            f
            for f in ("preset_2h4g2a", "preset_sprint_2h2g4a", "preset_sprint_2h4g2a")
            if f in out
        ]
        if len(model_presets) > 1:
            raise ValueError(
                f"Cannot combine mutually exclusive model architecture presets: {model_presets}"
            )
    return out


def dynamo_compile_count() -> int:
    """Return total PyTorch Dynamo + AOTAutograd compilations across all regions."""
    c = torch._dynamo.utils.counters
    return int(c["stats"]["unique_graphs"]) + int(c["aot_autograd"]["total"])


def snapshot_dynamic_caches(model: nn.Module | None = None) -> tuple[int, dict[str, int]]:
    """Return `(total_entries, per_cache_sizes)` across all module-level & model-instance dynamic caches."""
    roots: list[nn.Module] = []
    if model is not None:
        roots.append(model)
        raw = _unwrap_model(model)
        if raw is not model:
            roots.append(raw)

    mod_caches = _collect_module_level_caches()
    inst_caches = _collect_instance_caches(roots)
    per_cache: dict[str, int] = {}
    total = 0
    for idx, d in enumerate(mod_caches):
        n = len(d)
        per_cache[f"module_{idx}"] = n
        total += n
    for idx, d in enumerate(inst_caches):
        n = len(d)
        per_cache[f"instance_{idx}"] = n
        total += n
    return total, per_cache


def _flush_optimizer_curvature_on_precision_switch(optimizer: Any) -> int:
    """Mirror `train_vos.py:2988-3006`: flush stale FP8/NVFP4 Kronecker curvature factors cleanly."""
    if optimizer is None:
        return 0
    refreshed = 0
    visited: set[int] = set()
    stack: list[Any] = [optimizer]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        fn = getattr(cur, "on_precision_switch", None) or getattr(cur, "request_refresh", None)
        if callable(fn):
            res = fn()
            refreshed += int(res) if isinstance(res, int) else 1
        for attr in (
            "matrix_opt",
            "aux_opt",
            "attn_opt",
            "mlp_opt",
            "aux_conv_opt",
            "pre_aux_conv_opt",
            "post_aux_conv_opt",
            "inner",
            "optimizer",
            "_optimizer",
        ):
            sub = getattr(cur, attr, None)
            if sub is not None:
                stack.append(sub)
        for list_attr in ("optimizers", "sub_optimizers"):
            subs = getattr(cur, list_attr, None)
            if isinstance(subs, (list, tuple)):
                stack.extend(subs)
    return refreshed


def set_cooldown_bf16(
    model: nn.Module,
    *,
    enabled: bool = False,
    optimizer: Any = None,
    flush_okls: bool = True,
) -> dict[str, int]:
    """Toggle MXFP8 (`FP8Linear` / `FusedReLU2MXFP8MLP` / `FusedAsymKVHybridBlock`), NVFP4
    (`NVFP4ReLU2MLP`), and cuDNN FP8 SDPA cleanly.

    Designed for Step-90% BF16 cooldown (`enabled=False`) with **0 Dynamo recompiles**:
      1. Calls `second_opt.vos.fp8_linear.set_fp8_enabled(raw_model, enabled)`.
      2. Calls `gb300_speedup_lab.fp8_trunk.nvfp4_mlp.set_nvfp4_enabled(raw_model, enabled)`
         and `gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe.set_cudnn_fp8_attn_enabled(raw_model, enabled)`,
         and synchronizes `.fp8_active` / `.fp8_attn_active` flags on any patched block/MLP/mixer.
      3. When `flush_okls=True` and `optimizer is not None` (and transitioning to BF16), invokes
         `on_precision_switch()` / `request_refresh()` across optimizer sub-components (exact
         parity with `train_vos.py:2985-3006`).
    """
    from second_opt.vos.fp8_linear import set_fp8_enabled

    raw = _unwrap_model(model)
    flag = bool(enabled)
    fp8_toggled = int(set_fp8_enabled(raw, flag))

    nvfp4_toggled = 0
    try:
        from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import set_nvfp4_enabled

        nvfp4_toggled = int(set_nvfp4_enabled(raw, flag))
    except Exception:
        nvfp4_toggled = 0

    cudnn_fp8_toggled = 0
    try:
        from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import set_cudnn_fp8_attn_enabled

        cudnn_fp8_toggled = int(set_cudnn_fp8_attn_enabled(raw, flag))
    except Exception:
        cudnn_fp8_toggled = 0

    # Ensure `fp8_active` / `fp8_attn_active` flags on patched blocks/MLPs/mixers stay in sync too
    for mod in raw.modules():
        if hasattr(mod, "fp8_active"):
            mod.fp8_active = flag
        if hasattr(mod, "fp8_attn_active"):
            mod.fp8_attn_active = flag

    okls_refreshed = 0
    if flush_okls and (not flag) and optimizer is not None:
        okls_refreshed = _flush_optimizer_curvature_on_precision_switch(optimizer)

    return {
        "fp8_toggled": fp8_toggled,
        "nvfp4_toggled": nvfp4_toggled,
        "cudnn_fp8_toggled": cudnn_fp8_toggled,
        "okls_refreshed": okls_refreshed,
    }


@contextlib.contextmanager
def ema_or_swa_eval_context(
    ema: Any,
    sigma: float | str | None = None,
) -> Iterator[bool]:
    """Uniform `swap_in -> eval -> swap_out` context manager for `PowerModelEMA`, `ShardedPowerModelEMA`, and `LateTailSWA`.

    Yields `True` if shadow weights were swapped in, `False` if `ema is None` or SWA is not yet active.
    Always restores bit-exact live model weights on exit (including on exception).
    """
    if ema is None:
        yield False
        return

    # LateTailSWA exposes `swap_in() -> bool` + `swap_out()` (not a context manager)
    if hasattr(ema, "swap_out") and callable(getattr(ema, "swap_out")):
        swapped = bool(ema.swap_in())
        try:
            yield swapped
        finally:
            if swapped:
                ema.swap_out()
        return

    # PowerModelEMA / ShardedPowerModelEMA expose contextmanager `swap_in(sigma)`
    if hasattr(ema, "swap_in") and callable(getattr(ema, "swap_in")):
        eff_sigma = sigma
        if eff_sigma is None:
            sigmas = getattr(ema, "sigmas", None)
            if sigmas:
                eff_sigma = sigmas[len(sigmas) // 2]
            else:
                raise ValueError("ema_or_swa_eval_context requires `sigma` when ema.sigmas is empty")
        with ema.swap_in(eff_sigma):
            yield True
        return

    yield False


@dataclass
class WalnutStackHandle:
    """Unified handle returned by `apply_walnut_speedup_stack` and `build_walnut_training_stack`."""

    model: nn.Module
    raw_model: nn.Module
    criterion: Any = None
    optimizer: Any = None
    zclip: Any = None
    ema: Any = None
    partition: Any = None
    sharding: Any = None
    preset: str = "custom"
    features: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def set_cooldown_bf16(
        self,
        *,
        enabled: bool = False,
        flush_okls: bool = True,
    ) -> dict[str, int]:
        return set_cooldown_bf16(
            self.raw_model,
            enabled=enabled,
            optimizer=self.optimizer,
            flush_okls=flush_okls,
        )

    def eval_guard(self, *, extra_modules: Sequence[nn.Module] = ()) -> Any:
        return eval_eager_guard(self.raw_model, extra_modules=extra_modules)

    def ema_context(self, sigma: float | str | None = None) -> Any:
        return ema_or_swa_eval_context(self.ema, sigma=sigma)

    def set_sprint_active(self, active: bool = False) -> bool:
        """Toggle `SPRINT-VOS` token dropping (call with `active=False` for final 20% dense cooldown; 0 recompiles)."""
        try:
            from gb300_speedup_lab.compile_stem.sprint_vos import set_sprint_active

            return bool(set_sprint_active(self.raw_model, bool(active)))
        except Exception:
            return False

    def trunk_cg_stats(self) -> dict[str, Any]:
        """Return `TrunkCUDAGraph` capture/replay/eviction telemetry (safe no-op if not enabled)."""
        try:
            from gb300_speedup_lab.compile_stem.trunk_cudagraph import get_trunk_cudagraph_stats

            return dict(get_trunk_cudagraph_stats(self.raw_model))
        except Exception:
            return {"enabled": False, "active_stages": 0, "active_block_graphs": 0}

    def clear_trunk_graphs(self) -> int:
        """Release all captured `TrunkCUDAGraph` pools cleanly (returns freed block graph count)."""
        try:
            from gb300_speedup_lab.compile_stem.trunk_cudagraph import clear_trunk_graphs

            return int(clear_trunk_graphs(self.raw_model))
        except Exception:
            return 0

    def sprint_cudnn_fp8_context(self) -> Any:
        """Scoped context enabling `cuDNN 9.26 FP8 SDPA` inside `SPRINT-VOS` sparse `'A'` blocks."""
        active = ("sprint_vos" in self.features) and ("cudnn_fp8_sdpa" in self.features)
        return sprint_cudnn_fp8_context(enabled=active)


def _model_has_fp8_linears(raw_model: nn.Module) -> bool:
    from second_opt.vos.fp8_linear import FP8Linear

    return any(isinstance(m, FP8Linear) for m in raw_model.modules())


def _fa3d_sparse_post_qkv_with_sdpa_override(
    mixer: Any,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L_sub: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Mirror `sprint_vos._fa3d_sparse_post_qkv` while honoring `mixer._sdpa_override` (`cuDNN 9.26 FP8 SDPA`)."""
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod

    q = q_flat.view(B, L_sub, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and bool(_sv_mod._HAS_TRITON) and q.is_cuda
    if mixer.use_3d_rope and cos_sub is not None and sin_sub is not None:
        q = _sv_mod.apply_batched_norm_and_rope(
            q, mixer.q_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = _sv_mod.apply_batched_norm_and_rope(
            k, mixer.k_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
    elif mixer.use_qk_norm:
        q = _sv_mod.apply_batched_norm_and_rope(
            q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = _sv_mod.apply_batched_norm_and_rope(
            k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )

    used_v_resid_lambda = False
    if v0_resid is not None and v0_resid.shape == v.shape:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            used_v_resid_lambda = True
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = lam.view(1, 1, mixer.n_kv_heads if lam.shape[0] == mixer.n_kv_heads else 1, 1)
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)
    causal_flag = bool(mixer.is_causal) and (attn_mask is None)
    sdpa_override = getattr(mixer, "_sdpa_override", None)
    if sdpa_override is not None:
        attn_out = sdpa_override(
            mixer,
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )
    else:
        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=causal_flag,
            enable_gqa=mixer.enable_gqa,
        )

    attn_out = attn_out.transpose(1, 2).reshape(B, L_sub, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    if (
        not used_v_resid_lambda
        and isinstance(v_resid_lambda, torch.Tensor)
        and v_resid_lambda.requires_grad
    ):
        out = out + (v_resid_lambda.sum().to(dtype=out.dtype) * 0.0)
    return out, ((k, v) if return_kv else None)


@contextlib.contextmanager
def sprint_cudnn_fp8_context(enabled: bool = True) -> Iterator[None]:
    """Scoped bridge routing `SPRINT-VOS` sparse `'A'` blocks through `mixer._sdpa_override` (`cuDNN 9.26 FP8 SDPA`).

    Guarantees exact restoration of `sprint_vos._fa3d_sparse_post_qkv` and
    `trunk_cudagraph._fa3d_sparse_post_qkv` on exit (zero permanent monkeypatching).
    """
    if not enabled:
        yield
        return
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod

    orig_sv = _sv_mod._fa3d_sparse_post_qkv
    orig_cg = _tcg_mod._fa3d_sparse_post_qkv
    _sv_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    _tcg_mod._fa3d_sparse_post_qkv = _fa3d_sparse_post_qkv_with_sdpa_override  # type: ignore[assignment]
    try:
        yield
    finally:
        _sv_mod._fa3d_sparse_post_qkv = orig_sv  # type: ignore[assignment]
        _tcg_mod._fa3d_sparse_post_qkv = orig_cg  # type: ignore[assignment]


_FUSED_ASYMKV_NORM2_NVFP4_CLS: type[Any] | None = None


def _get_fused_asymkv_norm2_nvfp4_cls() -> type[Any]:
    """Return the composed `FusedAsymKVHybridBlock + FusedNorm2NVFP4HybridBlock` class (cached singleton)."""
    global _FUSED_ASYMKV_NORM2_NVFP4_CLS
    if _FUSED_ASYMKV_NORM2_NVFP4_CLS is None:
        from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVHybridBlock
        from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock

        class _FusedAsymKVNorm2NVFP4HybridBlock(FusedAsymKVHybridBlock, FusedNorm2NVFP4HybridBlock):
            """Composes `FusedAsymKVHybridBlock` (`norm1+AsymKV MXFP8`) with `FusedNorm2NVFP4HybridBlock` (`norm2->NVFP4`)."""

            _run_norm2_mlp = FusedNorm2NVFP4HybridBlock._run_norm2_mlp

        _FUSED_ASYMKV_NORM2_NVFP4_CLS = _FusedAsymKVNorm2NVFP4HybridBlock
    return _FUSED_ASYMKV_NORM2_NVFP4_CLS


def _upgrade_asymkv_nvfp4_blocks(model: nn.Module) -> int:
    """Restore fused `norm2->NVFP4` on `FusedAsymKVHybridBlock` blocks carrying `NVFP4ReLU2MLP` (idempotent)."""
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVHybridBlock
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP

    target_cls = _get_fused_asymkv_norm2_nvfp4_cls()
    upgraded = 0
    for mod in model.modules():
        if isinstance(mod, FusedAsymKVHybridBlock) and isinstance(getattr(mod, "mlp", None), NVFP4ReLU2MLP):
            if not isinstance(mod, target_cls):
                mod.__class__ = target_cls
            upgraded += 1
    return upgraded


def _resolve_nvfp4_min_m(feat_list: Sequence[str], nvfp4_min_m: int | None) -> int:
    if nvfp4_min_m is not None:
        return int(nvfp4_min_m)
    if "nvfp4_mlp" in feat_list and ("sprint_vos" in feat_list or "asymkv_fused_mxfp8" in feat_list):
        return 10000
    return 20000


def _resolve_cg_capacities(
    preset: str | None,
    trunk_cg_max_stages: int | None,
    loss_cg_max_entries: int | None,
    *,
    t_len: int = 8,
) -> tuple[int, int]:
    is_t16 = (str(preset or "").strip().lower() in _T16_INTERLEAVE_PRESETS) or (int(t_len) >= 16)
    eff_trunk = int(trunk_cg_max_stages) if trunk_cg_max_stages is not None else (2 if is_t16 else 1)
    eff_loss = int(loss_cg_max_entries) if loss_cg_max_entries is not None else (4 if is_t16 else 2)
    return max(1, eff_trunk), max(1, eff_loss)


def _apply_nvfp4_with_min_m(raw_model: nn.Module, *, min_m: int = 20000) -> dict[str, int]:
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4

    return patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=int(min_m),
    )


def apply_walnut_pre_opt_stack(
    model: nn.Module,
    *,
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
    fp8_enabled: bool = True,
    nvfp4_min_m: int | None = None,
) -> dict[str, Any]:
    """Apply pre-partition model patches (`pre_fp8` -> MXFP8 conversion -> `fp8` -> `post_fp8_pre_partition`).

    Call this BEFORE `partition_vos_model` / `create_vos_optimizer` when integrating parameter-mutating
    presets (`s9_ult2_nvfp4_cudnn_fp8`, `s9_sprint_2h2g4a`, `s9_sprint_2h4g2a`, `a12_sprint_ps4x_swa`,
    `a12b_sprint_ps4x_swa`, `s6_rmsnorm2d`, `a2_nvfp4`, `a5_tier2_swa`) into an existing `train_vos.py` setup.
    For `s10_lossless`, `s10_lossless_no_cg`, `s10_lossless_swa`, `s10_ult3_nvfp4_dense_asymkv`,
    `s10_ult5_nvfp4_dense_asymkv_t16`, `s9_lossless`, `s9_asymkv_champ`, and `s6_lossless`, this step is
    optional — `apply_walnut_speedup_stack(...)` runs everything in 1 call!
    """
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

    raw = _unwrap_model(model)
    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_nvfp4_min_m = _resolve_nvfp4_min_m(feat_list, nvfp4_min_m)
    already: set[str] = set(getattr(raw, "_walnut_pre_opt_applied", set()))

    # Only run un-applied pre-opt features (strict idempotency!)
    pending = [f for f in feat_list if f not in already]
    ctx = SpeedupContext(enabled=pending, model=raw)

    # 1. pre_fp8
    applied_pre = apply_stage("pre_fp8", ctx)
    raw = ctx.model

    # 2. MXFP8 trunk conversion (skip if already converted by caller)
    fp8_converted = 0
    if fp8_enabled and not _model_has_fp8_linears(raw):
        min_dim = int(getattr(getattr(raw, "config", None), "min_matrix_dim", 512))
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=min_dim,
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        conv_info = convert_vos_trunk_to_fp8(raw, fp8_cfg)
        fp8_converted = int(conv_info.get("converted", 0))

    # 3. fp8 stage (honor custom nvfp4_min_m, AsymKV+NVFP4 MRO bridge, & AsymKV (8200, 2824) FP8 SDPA!)
    applied_fp8: list[str] = []
    has_asymkv_any = ("asymkv_fused_mxfp8" in feat_list) or ("asymkv_fa3d" in feat_list)
    for f in (
        "fused_relu2_mxfp8",
        "nvfp4_mlp",
        "fused_rmsnorm_qkv_mxfp8",
        "nvfp4_fused_rmsnorm",
        "fa3d_fused_prep",
        "asymkv_fused_mxfp8",
        "cudnn_fp8_sdpa",
        "triton_fp8_fa",
    ):
        if f not in pending:
            continue
        if f == "nvfp4_mlp":
            ctx.meta["nvfp4_mlp"] = _apply_nvfp4_with_min_m(raw, min_m=eff_nvfp4_min_m)
        elif f == "cudnn_fp8_sdpa" and has_asymkv_any:
            from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
                STATIC_ASYM_KV_LS,
                STATIC_TRAIN_LS,
                patch_fa3d_cudnn_fp8,
            )

            # Unlock BOTH (8200, 2824) [512^2 T=8 AsymKV] AND (16392, 4872) [512^2 T=16 AsymKV]!
            ctx.meta["cudnn_fp8_sdpa"] = patch_fa3d_cudnn_fp8(
                raw,
                static_train_ls=STATIC_TRAIN_LS,
                static_kv_ls=STATIC_ASYM_KV_LS | frozenset({2824}),
            )
        else:
            sub_ctx = SpeedupContext(enabled=[f], model=raw, meta=ctx.meta)
            apply_stage("fp8", sub_ctx)
        applied_fp8.append(f)

    # Restore fused `norm2->NVFP4` MRO whenever BOTH `asymkv_fused_mxfp8` and `nvfp4_fused_rmsnorm` are active
    if "asymkv_fused_mxfp8" in feat_list and "nvfp4_fused_rmsnorm" in feat_list:
        ctx.meta["asymkv_nvfp4_blocks_upgraded"] = int(_upgrade_asymkv_nvfp4_blocks(raw))

    # 4. post_fp8_pre_partition
    applied_post_fp8 = apply_stage("post_fp8_pre_partition", ctx)

    done = already | set(applied_pre) | set(applied_fp8) | set(applied_post_fp8)
    raw._walnut_pre_opt_applied = done  # type: ignore[attr-defined]
    ctx.meta["fp8_converted_layers"] = fp8_converted
    ctx.meta["applied_pre_opt"] = sorted(done)
    return ctx.meta


def _install_configured_ema_or_swa(
    ctx: SpeedupContext,
    raw_model: nn.Module,
    *,
    ema_mode: str | None,
    ema_update_every: int | None,
    swa_preset: str,
    swa_total_steps: int | None,
    swa_start_step: int | None,
) -> None:
    """Install/configure `ShardedPowerModelEMA` or `LateTailSWA` respecting caller step budget."""
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA, build_late_tail_swa

    eff_mode = ema_mode
    if eff_mode is None:
        if ctx.has("late_tail_swa"):
            eff_mode = "late_tail_swa"
        elif ctx.has("batched_sharded_ema"):
            eff_mode = "sharded_ema"
        else:
            eff_mode = "keep"

    if eff_mode == "keep":
        if ema_update_every is not None and ctx.ema is not None and hasattr(ctx.ema, "update_every"):
            ctx.ema.update_every = int(ema_update_every)
        return

    if eff_mode == "none":
        old = ctx.ema
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.meta["ema_mode"] = "none"
        return

    if eff_mode == "late_tail_swa":
        old = ctx.ema
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if swa_start_step is not None:
            ctx.ema = LateTailSWA(
                raw_model,
                start_step=int(swa_start_step),
                dtype=torch.bfloat16,
                use_stochastic_rounding=True,
                update_every=int(ema_update_every or 1),
                sharding=ctx.sharding,
                shard_swa=True,
            )
            ctx.meta["late_tail_swa"] = {
                "start_step": int(swa_start_step),
                "dtype": "bfloat16",
                "sr": True,
                "sharded": bool(ctx.ema.is_sharded),
            }
        else:
            eff_total = int(swa_total_steps if swa_total_steps is not None else 5000)
            ctx.ema = build_late_tail_swa(
                raw_model,
                preset=swa_preset,
                total_steps=eff_total,
                sharding=ctx.sharding,
                shard_swa=True,
                update_every=int(ema_update_every or 1),
            )
            ctx.meta["late_tail_swa"] = {
                "preset": swa_preset,
                "total_steps": eff_total,
                "start_step": int(ctx.ema.start_step),
                "dtype": "bfloat16",
                "sr": True,
                "sharded": bool(ctx.ema.is_sharded),
            }
        return

    if eff_mode == "sharded_ema":
        old = ctx.ema
        sigmas = list(getattr(old, "sigmas", [0.025, 0.060, 0.105]))
        eff_k = (
            int(ema_update_every)
            if ema_update_every is not None
            else (4 if ctx.has("ema_k4") else int(getattr(old, "update_every", 1)))
        )
        ctx.ema = None
        del old
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctx.ema = ShardedPowerModelEMA(
            raw_model,
            sigmas,
            update_every=eff_k,
            sharding=ctx.sharding,
            shard_ema=True,
        )
        ctx.meta["batched_sharded_ema"] = {
            "sigmas": sigmas,
            "update_every": eff_k,
            "sharded": bool(ctx.ema.shard_ema),
        }
        return

    raise ValueError(
        f"Unknown ema_mode={ema_mode!r}. Expected None, 'keep', 'none', 'sharded_ema', or 'late_tail_swa'."
    )


def apply_walnut_speedup_stack(
    model: nn.Module,
    *,
    criterion: Any = None,
    optimizer: Any = None,
    zclip: Any = None,
    ema: Any = None,
    partition: Any = None,
    sharding: Any = None,
    preset: str | None = "s9_lossless",
    features: Sequence[str] | str | None = None,
    ema_mode: str | None = None,
    ema_update_every: int | None = None,
    swa_preset: str = "swa_85",
    swa_total_steps: int | None = None,
    swa_start_step: int | None = None,
    enable_pipelined_allgather: bool | None = None,
    comm_dtype: torch.dtype = torch.bfloat16,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    nvfp4_min_m: int | None = None,
    trunk_cg_max_stages: int | None = None,
    loss_cg_max_entries: int | None = None,
) -> WalnutStackHandle:
    """1-Call `walnut` drop-in speedup patcher for existing `train_vos.py` objects.

    Safety guarantees:
      - For `preset="s10_lossless"`, `"s10_lossless_no_cg"`, `"s10_lossless_swa"`,
        `"s10_ult3_nvfp4_dense_asymkv"`, `"s10_ult5_nvfp4_dense_asymkv_t16"`, `"s9_lossless"`,
        `"s9_asymkv_champ"`, and `"s6_lossless"` (zero parameter-mutating features; 100% of
        `nn.Parameter` IDs & `GroupNorm` weights preserved in-place!), works as a literal 1-line call
        right after `create_vos_optimizer` / `PowerModelEMA` / `GPUZClip` creation!
      - If a parameter-mutating feature (`preset_2h4g2a`, `preset_sprint_2h2g4a`, `preset_sprint_2h4g2a`,
        `sprint_vos`, `rmsnorm2d_stem_decoder`, `asymkv_fa3d`, `pixelshuffle4x`, `two_tap_decoder`) is
        requested AFTER `optimizer` already exists and wasn't applied via `apply_walnut_pre_opt_stack(...)`,
        raises a clear `ValueError` instead of silently leaving dangling optimizer/EMA parameter references.
      - When `enable_pipelined_allgather=True` (or `None` with `sharding.world_size > 1`),
        wraps `(sharding, optimizer)` in `SplitPhaseShardingPlan` + `PipelinedHybridOptimizer`
        AFTER `unified_aux_conv_normuon` / `dual_stream_cg_opt` / `opt_wave2` / `opt_wave3_syrk_ns` /
        `fused_zclip`, keeping all CUDAGraph & ZClip hooks 100% intact.
    """
    raw = _unwrap_model(model)
    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_trunk_cg_stages, eff_loss_cg_entries = _resolve_cg_capacities(
        preset, trunk_cg_max_stages, loss_cg_max_entries
    )
    already_pre: set[str] = set(getattr(raw, "_walnut_pre_opt_applied", set()))

    if optimizer is not None:
        unapplied_mut = sorted((set(feat_list) & PRE_OPT_MUTATING_FEATURES) - already_pre)
        if unapplied_mut:
            raise ValueError(
                f"Feature(s) {unapplied_mut} mutate nn.Parameters and MUST be applied BEFORE "
                "partition_vos_model() / create_vos_optimizer(). Call "
                "`apply_walnut_pre_opt_stack(raw_model, preset=...)` before partitioning, "
                "or use `build_walnut_training_stack(preset=...)`!"
            )

    meta: dict[str, Any] = {}
    if feat_list:
        pre_meta = apply_walnut_pre_opt_stack(
            raw,
            preset=None,
            features=feat_list,
            fp8_enabled=fp8_enabled,
            nvfp4_min_m=nvfp4_min_m,
        )
        meta.update(pre_meta)

    if channels_last_2d and hasattr(raw, "enable_channels_last_conv"):
        raw.enable_channels_last_conv()

    # Build SpeedupContext for post-partition stages (skip EMA hooks in stacked_speedups since we configure them with exact swa/k params below)
    post_feats = [
        f
        for f in feat_list
        if f not in ("batched_sharded_ema", "ema_k4", "late_tail_swa")
    ]
    ctx = SpeedupContext(
        enabled=post_feats,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        meta=meta,
    )

    # Stage 4a: channels_last_1x1
    apply_stage("post_partition_pre_opt", ctx)

    # Stage 4b: optimizer, zclip, optional fused_vos_loss_v2 (guard None components cleanly!)
    if ctx.optimizer is None:
        ctx.enabled = [
            f
            for f in ctx.enabled
            if f
            not in (
                "unified_aux_conv_normuon",
                "dual_stream_cg_opt",
                "opt_wave2",
                "opt_wave3_syrk_ns",
                "opt_wave3_syrk_ns_fp8",
                "fused_zclip",
            )
        ]
    if ctx.criterion is None:
        ctx.enabled = [f for f in ctx.enabled if f != "fused_vos_loss_v2"]
    apply_stage("post_opt_pre_compile", ctx)

    # Optional 8-GPU Split-Phase Pipelined BF16 `all_gather` wrapper
    use_pipelined = (
        bool(enable_pipelined_allgather)
        if enable_pipelined_allgather is not None
        else bool(ctx.sharding is not None and getattr(ctx.sharding, "world_size", 1) > 1)
    )
    if use_pipelined and ctx.optimizer is not None and ctx.sharding is not None:
        from second_opt.train import HybridOptimizer

        from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
            PipelinedHybridOptimizer,
            SplitPhaseShardingPlan,
        )

        if isinstance(ctx.optimizer, HybridOptimizer) and not isinstance(
            ctx.optimizer, PipelinedHybridOptimizer
        ):
            split_plan = (
                ctx.sharding
                if isinstance(ctx.sharding, SplitPhaseShardingPlan)
                else SplitPhaseShardingPlan(
                    ctx.sharding,
                    default_comm_dtype=comm_dtype,
                    all_gather_op=all_gather_op,
                )
            )
            ctx.sharding = split_plan
            ctx.optimizer = PipelinedHybridOptimizer(
                ctx.optimizer,
                split_sharding=split_plan,
                comm_dtype=comm_dtype,
                fuse_apply_to_sendbuf=(comm_dtype == torch.bfloat16),
                all_gather_op=all_gather_op,
            )
            ctx.meta["pipelined_bf16_allgather"] = {
                "world_size": int(split_plan.world_size),
                "comm_dtype": str(comm_dtype),
                "mlp_sendbuf_fused": bool(ctx.optimizer._mlp_sendbuf_fused),
                "attn_sendbuf_fused": bool(ctx.optimizer._attn_sendbuf_fused),
            }

    # Configure ShardedPowerModelEMA / LateTailSWA with exact sharding & caller step budget
    ema_ctx = SpeedupContext(
        enabled=feat_list,
        model=ctx.model,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        ema=ctx.ema,
        partition=ctx.partition,
        sharding=ctx.sharding,
        meta=ctx.meta,
    )
    _install_configured_ema_or_swa(
        ema_ctx,
        raw,
        ema_mode=ema_mode,
        ema_update_every=ema_update_every,
        swa_preset=swa_preset,
        swa_total_steps=swa_total_steps,
        swa_start_step=swa_start_step,
    )
    ctx.ema = ema_ctx.ema

    # Stage 5: compile (`regional_compile` -> `vos_loss_wave3` -> `trunk_cudagraph`, strictly LAST!)
    if "regional_compile" in feat_list:
        rc_ctx = SpeedupContext(
            enabled=["regional_compile"],
            model=ctx.model,
            criterion=ctx.criterion,
            meta=ctx.meta,
        )
        apply_stage("compile", rc_ctx)
        ctx.model = rc_ctx.model
        ctx.criterion = rc_ctx.criterion
    if "vos_loss_wave3" in feat_list and ctx.criterion is not None:
        from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

        dev = next(raw.parameters()).device
        ctx.criterion = patch_vos_loss_v2_wave3(
            ctx.criterion,
            lovasz_mode="hist_exact",
            use_cudagraph=(dev.type == "cuda"),
            max_graph_entries=eff_loss_cg_entries,
            device=dev,
        )
        ctx.meta["vos_loss_wave3"] = {
            "lovasz_mode": "hist_exact",
            "use_cudagraph": bool(dev.type == "cuda"),
            "max_graph_entries": int(eff_loss_cg_entries),
        }
    if "trunk_cudagraph" in feat_list:
        from gb300_speedup_lab.compile_stem.trunk_cudagraph import patch_trunk_cudagraph

        ctx.meta["trunk_cudagraph"] = patch_trunk_cudagraph(
            ctx.model,
            num_warmup_iters=2,
            max_cached_stages=eff_trunk_cg_stages,
        )

    return WalnutStackHandle(
        model=ctx.model,
        raw_model=raw,
        criterion=ctx.criterion,
        optimizer=ctx.optimizer,
        zclip=ctx.zclip,
        ema=ctx.ema,
        partition=ctx.partition,
        sharding=ctx.sharding,
        preset=str(preset or "custom"),
        features=feat_list,
        meta=ctx.meta,
    )


def build_walnut_training_stack(
    *,
    preset: str = "s9_lossless",
    features: Sequence[str] | str | None = None,
    model_preset: str = "corrgdn2_v2_2048_l8",
    img_size: int = 512,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    shard_optimizer: bool | None = None,
    enable_pipelined_allgather: bool | None = None,
    comm_dtype: torch.dtype = torch.bfloat16,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
    ema_mode: str | None = None,
    ema_update_every: int | None = None,
    swa_preset: str = "swa_85",
    swa_total_steps: int | None = None,
    swa_start_step: int | None = None,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    grad_checkpoint: bool = False,
    nvfp4_min_m: int | None = None,
    trunk_cg_max_stages: int | None = None,
    loss_cg_max_entries: int | None = None,
    opt_kwargs: dict[str, Any] | None = None,
    lr: float = 0.03,
    aux_lr: float = 0.0009,
    weight_decay: float = 0.015,
) -> WalnutStackHandle:
    """Complete 1-call factory matching `walnut`'s exact `gen6c_2` recipe + canonical speedup stack."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    feat_list = resolve_preset_features(preset=preset, features=features)
    eff_trunk_cg_stages, eff_loss_cg_entries = _resolve_cg_capacities(
        preset, trunk_cg_max_stages, loss_cg_max_entries, t_len=t_len
    )
    eff_model_preset = model_preset
    if "preset_sprint_2h4g2a" in feat_list or "preset_sprint_2h2g4a" in feat_list:
        from gb300_speedup_lab.compile_stem.sprint_vos import register_sprint_presets

        register_sprint_presets()
        eff_model_preset = (
            "corrgdn2_sprint_2h4g2a_2048_l8"
            if "preset_sprint_2h4g2a" in feat_list
            else "corrgdn2_sprint_2048_l8"
        )
    elif "preset_2h4g2a" in feat_list:
        from gb300_speedup_lab.compile_stem.arch_speedups import register_arch_speedup_presets

        register_arch_speedup_presets()
        eff_model_preset = "corrgdn2_2h4g2a_2048_l8"

    # 1. Build base model on target device
    raw_model = build_vos_model(
        eff_model_preset,
        t_len=int(t_len),
        img_size=int(img_size),
        hyena_backend="triton",
        grad_checkpoint=bool(grad_checkpoint),
        fov_norm_rope=True,
    ).to(dev)

    # 2. Pre-partition mutations + MXFP8 + FP8/NVFP4 + post-FP8 kernels
    apply_walnut_pre_opt_stack(
        raw_model,
        preset=None,
        features=feat_list,
        fp8_enabled=fp8_enabled,
        nvfp4_min_m=nvfp4_min_m,
    )

    # 3. Partition + ShardingPlan BEFORE channels_last / compile
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(
        partition.matrix_params,
        rank=int(rank),
        world_size=int(world_size),
    )

    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()

    # 4. Build `hyb_norokls_normuon_v3` optimizer (exact gen6c_2 defaults)
    eff_opt_kwargs = dict(GEN6C_OPT_KWARGS)
    if opt_kwargs:
        eff_opt_kwargs.update(opt_kwargs)
    eff_shard_opt = bool(world_size > 1) if shard_optimizer is None else bool(shard_optimizer)
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(lr),
        aux_lr=float(aux_lr),
        weight_decay=float(weight_decay),
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=eff_shard_opt,
        kwargs=eff_opt_kwargs,
    )

    # 5. Build VOSLoss v2 (exact gen6c_2 weights)
    criterion = VOSLoss(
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
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)

    # 6. Build baseline GPUZClip + PowerModelEMA (upgraded in `apply_walnut_speedup_stack` if enabled)
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    base_ema_k = int(ema_update_every) if ema_update_every is not None else 1
    ema: Any = None
    if ema_mode != "none" and "late_tail_swa" not in feat_list and "batched_sharded_ema" not in feat_list:
        ema = PowerModelEMA(
            raw_model,
            parse_power_ema_sigmas("0.025,0.060,0.105"),
            update_every=base_ema_k,
        )

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset=None,
        features=feat_list,
        ema_mode=ema_mode,
        ema_update_every=ema_update_every,
        swa_preset=swa_preset,
        swa_total_steps=swa_total_steps,
        swa_start_step=swa_start_step,
        enable_pipelined_allgather=enable_pipelined_allgather,
        comm_dtype=comm_dtype,
        all_gather_op=all_gather_op,
        fp8_enabled=fp8_enabled,
        channels_last_2d=channels_last_2d,
        nvfp4_min_m=nvfp4_min_m,
        trunk_cg_max_stages=eff_trunk_cg_stages,
        loss_cg_max_entries=eff_loss_cg_entries,
    )
    handle.preset = str(preset)
    handle.meta["model_preset"] = eff_model_preset
    handle.meta["params_total"] = int(sum(p.numel() for p in handle.raw_model.parameters()))
    handle.meta["params_m"] = round(handle.meta["params_total"] / 1e6, 2)
    return handle


# =============================================================================
# Real-Data Variable-Aspect Validation & Full `train_vos.py` Lifecycle Helpers
# =============================================================================


@torch.no_grad()
def resize_vos_batch_hw(batch: Any, target_h: int, target_w: int) -> Any:
    """Resize a `VOSBatch` to arbitrary `(target_h, target_w)` (square or non-square variable aspect)."""
    from second_opt.vos.data import VOSBatch

    b, t, c, h, w = batch.frames.shape
    th, tw = int(target_h), int(target_w)
    if h == th and w == tw:
        return batch

    frames_r = F.interpolate(
        batch.frames.reshape(b * t, c, h, w).float(),
        size=(th, tw),
        mode="bilinear",
        align_corners=False,
    ).to(dtype=batch.frames.dtype).reshape(b, t, c, th, tw).contiguous()

    prompt_r = F.interpolate(
        batch.prompt_mask.float(),
        size=(th, tw),
        mode="nearest",
    ).to(dtype=batch.prompt_mask.dtype).contiguous()

    targets_r = F.interpolate(
        batch.target_masks.reshape(b * t, 1, h, w).float(),
        size=(th, tw),
        mode="nearest",
    ).to(dtype=batch.target_masks.dtype).reshape(b, t, 1, th, tw).contiguous()

    if batch.ignore_pixel_mask is not None:
        ign_r = (
            F.interpolate(
                batch.ignore_pixel_mask.reshape(b * t, 1, h, w).float(),
                size=(th, tw),
                mode="nearest",
            ).reshape(b, t, 1, th, tw)
            > 0.5
        ).contiguous()
    else:
        ign_r = None

    present_r = (targets_r.sum(dim=(2, 3, 4)) > 0.5) & batch.valid_frame_mask
    return VOSBatch(
        frames=frames_r,
        prompt_mask=prompt_r,
        target_masks=targets_r,
        valid_frame_mask=batch.valid_frame_mask,
        present_mask=present_r,
        ignore_pixel_mask=ign_r,
        sample_weights=batch.sample_weights,
        dataset_ids=batch.dataset_ids,
        is_pad=batch.is_pad,
    )


def load_stratified_val_batches(
    manifest_path: str | Path = DEFAULT_VAL_MANIFEST,
    *,
    n_batches: int = 24,
    batch_size: int = 4,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Any], list[str], int]:
    """Load `n_batches` stratified real validation batches spanning ALL datasets in `val_videos_local.json`.

    Returns `(batches, dataset_names, total_real_clips)` with bit-identical ordering across runs.
    """
    from second_opt.vos.data import (
        VOSBatch,
        VOSMemmapDataset,
        gpu_vos_augment,
        unpack_bitmasks_torch,
    )

    dev = torch.device(device)
    ds = VOSMemmapDataset(Path(manifest_path), verify_sha256=False)
    n_total = len(ds)
    n_ds = max(1, len(ds.dataset_names))

    # Group clip indices by dataset name for balanced stratification across DAVIS17 / LVOSv2 / SAV
    by_ds: list[list[int]] = [[] for _ in range(n_ds)]
    for idx in range(n_total):
        d_id = int(ds.dataset_ids[idx])
        by_ds[d_id].append(idx)

    want_clips = min(n_total, int(n_batches) * int(batch_size))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    cursors = [0] * n_ds
    while len(chosen) < want_clips:
        progressed = False
        for d_id in range(n_ds):
            if len(chosen) >= want_clips:
                break
            pool = by_ds[d_id]
            if cursors[d_id] < len(pool):
                # Stride evenly across each dataset instead of taking only the first video
                stride = max(1, len(pool) // max(1, want_clips // n_ds))
                pos = (cursors[d_id] * stride) % len(pool)
                # Ensure unique clip index in O(1) lookup
                while pool[pos] in chosen_set:
                    pos = (pos + 1) % len(pool)
                chosen.append(pool[pos])
                chosen_set.add(pool[pos])
                cursors[d_id] += 1
                progressed = True
        if not progressed:
            break

    bsz = int(batch_size)
    n_full = int(math.ceil(len(chosen) / float(bsz)))
    rgb = np.empty((bsz, ds.t_len, ds.height, ds.width, 3), dtype=np.uint8)
    masks_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
    valid = np.empty((bsz, ds.t_len), dtype=np.uint8)
    present = np.empty((bsz, ds.t_len), dtype=np.uint8)
    ignore_p = np.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
    weights = np.empty((bsz,), dtype=np.float32)
    ds_ids = np.empty((bsz,), dtype=np.int64)
    is_pad = np.zeros((bsz,), dtype=bool)

    batches: list[Any] = []
    for bi in range(n_full):
        batch_has_ign = False
        for b in range(bsz):
            pos = bi * bsz + b
            if pos < len(chosen):
                clip_i = chosen[pos]
                is_pad[b] = False
            else:
                clip_i = chosen[0]
                is_pad[b] = True
            has_ign, w_val, d_id = ds.read_clip_into(
                clip_i, rgb[b], masks_p[b], valid[b], present[b], ignore_p[b]
            )
            batch_has_ign = batch_has_ign or has_ign
            weights[b] = w_val
            ds_ids[b] = d_id

        rgb_t = torch.from_numpy(rgb).to(dev)
        masks_f32 = unpack_bitmasks_torch(torch.from_numpy(masks_p).to(dev), width=ds.width)
        valid_t = torch.from_numpy(valid).to(dev) > 0
        ignore_t = (
            unpack_bitmasks_torch(torch.from_numpy(ignore_p).to(dev), width=ds.width) > 0.5
            if batch_has_ign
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
        if ignore_out is None:
            ignore_out = torch.zeros(
                (bsz, ds.t_len, 1, ds.height, ds.width), dtype=torch.bool, device=dev
            )
        present_out = torch.from_numpy(present).to(dev) > 0
        batches.append(
            VOSBatch(
                frames=frames.clone(),
                prompt_mask=masks_out[:, 0].clone(),
                target_masks=masks_out.clone(),
                valid_frame_mask=valid_out.clone(),
                present_mask=present_out.clone(),
                ignore_pixel_mask=ignore_out.clone(),
                sample_weights=torch.from_numpy(weights.copy()).to(dev),
                dataset_ids=torch.from_numpy(ds_ids.copy()).to(dev),
                is_pad=torch.from_numpy(is_pad.copy()).to(dev),
            )
        )

    return batches, list(ds.dataset_names), len(chosen)


@torch.inference_mode()
def evaluate_val_batches_eager(
    handle: WalnutStackHandle,
    val_batches: Sequence[Any],
    dataset_names: Sequence[str],
    *,
    swap_ema_sigma: float | str | None = None,
    use_ema_or_swa: bool = False,
    threshold: float = 0.5,
    amp_dtype: torch.dtype = torch.bfloat16,
    check_cache_zero_growth: bool = True,
) -> dict[str, Any]:
    """Run real VOS validation under `eval_eager_guard` with zero cache growth and zero recompiles."""
    from second_opt.vos.metrics import VOSMetricAccumulator

    raw = handle.raw_model
    was_training = raw.training
    dev = next(raw.parameters()).device
    cache_before, _ = snapshot_dynamic_caches(raw)
    compiles_before = dynamo_compile_count()

    acc = VOSMetricAccumulator(list(dataset_names), threshold=float(threshold))
    loss_sum = 0.0
    n_batches = 0

    ema_ctx = (
        ema_or_swa_eval_context(handle.ema, sigma=swap_ema_sigma)
        if use_ema_or_swa
        else contextlib.nullcontext(False)
    )

    swapped = False
    try:
        with ema_ctx as did_swap:
            swapped = bool(did_swap)
            raw.eval()
            with eval_eager_guard(raw):
                for batch in val_batches:
                    frames = batch.frames.to(dev, non_blocking=True)
                    prompt = batch.prompt_mask.to(dev, non_blocking=True).contiguous()
                    targets = batch.target_masks.to(dev, non_blocking=True)
                    valid = batch.valid_frame_mask.to(dev, non_blocking=True)
                    ignore = (
                        batch.ignore_pixel_mask.to(dev, non_blocking=True)
                        if batch.ignore_pixel_mask is not None
                        else None
                    )
                    weights = batch.sample_weights.to(dev, non_blocking=True)
                    if batch.is_pad is not None:
                        is_pad_dev = batch.is_pad.to(dev, non_blocking=True)
                        eff_weights = weights * (~is_pad_dev).to(torch.float32)
                    else:
                        eff_weights = weights

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                        out = raw(frames, prompt, return_aux=False)
                        mask_logits = out["mask_logits"]
                        occ_logits = out.get("occ_logits")

                    if handle.criterion is not None:
                        loss, _ = handle.criterion(
                            mask_logits,
                            targets,
                            occ_logits=occ_logits,
                            valid_frame_mask=valid,
                            ignore_pixel_mask=ignore,
                            sample_weights=eff_weights,
                            return_metrics=False,
                        )
                        loss_sum += float(loss.detach().item())
                    n_batches += 1

                    acc.update_batch(
                        mask_logits,
                        targets,
                        batch.dataset_ids,
                        valid_frame_mask=valid,
                        occ_logits=occ_logits,
                        is_pad=batch.is_pad,
                        from_logits=True,
                    )
    finally:
        raw.train(was_training)

    cache_after, _ = snapshot_dynamic_caches(raw)
    compiles_after = dynamo_compile_count()
    summary = acc.summarize()
    summary["JF"] = float(summary.get("J_and_F", summary.get("macro_JF", 0.0)))
    summary["val_loss"] = round(loss_sum / max(1, n_batches), 6)
    summary["n_batches"] = n_batches
    summary["swapped_ema_or_swa"] = swapped
    summary["cache_delta"] = int(cache_after - cache_before)
    summary["eval_recompiles"] = int(compiles_after - compiles_before)

    if check_cache_zero_growth and summary["cache_delta"] != 0:
        raise AssertionError(
            f"Dynamic resolution cache grew during eval_eager_guard: {cache_before} -> {cache_after}"
        )
    if summary["eval_recompiles"] != 0:
        raise AssertionError(
            f"Unexpected Dynamo recompile(s) during eval_eager_guard: {summary['eval_recompiles']}"
        )
    return summary


def run_train_step(
    handle: WalnutStackHandle,
    batch: Any,
    *,
    step: int,
    lr_scale: float = 1.0,
    corr_aux_weight: float = 0.10,
) -> float:
    """Execute one full `train_vos.py`-equivalent training step (fwd + loss + bwd + zclip + opt + ema)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    model = handle.model
    criterion = handle.criterion
    optimizer = handle.optimizer
    zclip = handle.zclip
    ema = handle.ema

    model.train()
    set_lr_scale(optimizer, float(lr_scale))
    optimizer.zero_grad(set_to_none=True)

    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    prompt_in = batch.prompt_mask.contiguous()

    with handle.sprint_cudnn_fp8_context():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, prompt_in, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = float(corr_aux_weight)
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
    if zclip is not None:
        zclip.clip(handle.raw_model.parameters())

    if hasattr(optimizer, "step_async"):
        sig = inspect.signature(optimizer.step_async).parameters
        if "ema" in sig and "ema_step" in sig:
            optimizer.step_async(ema=ema, ema_step=int(step))
        else:
            optimizer.step_async()
            if ema is not None:
                ema.update(int(step))
    else:
        optimizer.step()
        if ema is not None:
            ema.update(int(step))

    return float(loss.detach().item())


def apply_annealed_loss_scalars(criterion: Any, progress: float) -> dict[str, float]:
    """Apply `train_vos.py`-exact annealed VOSLoss v2 scalars at fractional progress `in [0, 1]`."""
    p = min(1.0, max(0.0, float(progress)))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * p))
    cur_ohem = 0.35 + (0.15 - 0.35) * p
    cur_aux = 0.10 + (0.35 - 0.10) * cos_f
    cur_corr_aux = 0.05 + (0.10 - 0.05) * cos_f
    cur_bd_tversky = 0.10 + 0.05 * p
    # Empty-logit anneal during last 15% WSD cooldown (0.30 -> 0.10)
    if p >= 0.85:
        remain = max(0.0, 1.0 - (p - 0.85) / 0.15)
        cur_empty = 0.10 + (0.30 - 0.10) * remain
    else:
        cur_empty = 0.30

    if hasattr(criterion, "set_ohem_top_frac"):
        criterion.set_ohem_top_frac(cur_ohem)
    if hasattr(criterion, "set_aux_weight"):
        criterion.set_aux_weight(cur_aux)
    else:
        criterion.aux_weight = cur_aux
    if hasattr(criterion, "set_corr_aux_weight"):
        criterion.set_corr_aux_weight(cur_corr_aux)
    if hasattr(criterion, "set_empty_max_logit_weight"):
        criterion.set_empty_max_logit_weight(cur_empty)
    if hasattr(criterion, "set_boundary_tversky_weight"):
        criterion.set_boundary_tversky_weight(cur_bd_tversky)

    return {
        "ohem_top_frac": cur_ohem,
        "aux_weight": cur_aux,
        "corr_aux_weight": cur_corr_aux,
        "empty_max_logit_weight": cur_empty,
        "boundary_tversky_weight": cur_bd_tversky,
    }


def run_full_lifecycle_verification(
    *,
    preset: str = "s9_lossless",
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: str | Path = DEFAULT_VAL_MANIFEST,
    batch_size: int = 4,
    stage1_steps: int = 4,
    stage2_pre_eval_steps: int = 4,
    stage2_post_eval_steps: int = 2,
    sprint_dense_cooldown_steps: int = 2,
    cooldown_steps: int = 3,
    ema_mode: str | None = None,
    swa_start_step: int | None = None,
    grad_checkpoint: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete end-to-end `train_vos.py` lifecycle verification on real staged clips.

    Verifies:
      1. Stage-1 (`384^2`) training + per-step annealed scalars -> `0` steady recompiles.
      2. Stage-1 (`384^2`) -> Stage-2 (`512^2`) ProgRes switch -> single expected `512^2` compile,
         bounded `TrunkCUDAGraph` LRU eviction, then `0` steady recompiles across annealed scalars.
      3. Mid-run variable-aspect real `val_videos_local.json` evaluation under `eval_eager_guard`
         at `(512, 512)`, `(384, 512)`, `(512, 384)`, `(320, 448)` -> `0` dynamic cache growth,
         `0` eval recompiles, `0` post-val recompiles, `0` extra `TrunkCUDAGraph` captures.
      4. Optional `SPRINT -> Dense` 20% cooldown (`set_sprint_active(False)`) -> `0` recompiles,
         followed by Step-90% `FP8 + NVFP4 + cuDNN-FP8 -> BF16` cooldown (`set_cooldown_bf16`) ->
         `0` recompiles.
      5. `ShardedPowerModelEMA` / `LateTailSWA` `swap_in -> eval -> swap_out` -> bit-exact
         (`max_abs_diff == 0.0`) live weight restore.
    """
    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches

    device = torch.device("cuda")
    feat_preview = resolve_preset_features(preset=preset)
    has_sprint = "sprint_vos" in feat_preview
    eff_sprint_cd_steps = int(sprint_dense_cooldown_steps) if has_sprint else 0
    total_steps = (
        stage1_steps
        + stage2_pre_eval_steps
        + stage2_post_eval_steps
        + eff_sprint_cd_steps
        + cooldown_steps
    )

    # Load real staged train clips (`512^2`) + Stage-1 (`384^2`) resized copies
    train_512 = _build_real_batches(
        str(train_manifest), n_batches=4, batch_size=batch_size, img_size=512, device=device, seed=seed
    )
    train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]

    # Load real staged val clips (`512^2`) and create true variable-aspect copies
    val_512, val_ds_names, _ = load_stratified_val_batches(
        val_manifest, n_batches=3, batch_size=batch_size, device=device
    )
    var_aspect_val = [
        val_512[0],
        resize_vos_batch_hw(val_512[1 % len(val_512)], 384, 512),
        resize_vos_batch_hw(val_512[2 % len(val_512)], 512, 384),
        resize_vos_batch_hw(val_512[0], 320, 448),
    ]

    handle = build_walnut_training_stack(
        preset=preset,
        img_size=512,
        t_len=8,
        device=device,
        seed=seed,
        ema_mode=ema_mode,
        swa_start_step=swa_start_step,
        swa_total_steps=total_steps,
        grad_checkpoint=grad_checkpoint,
    )

    losses: list[float] = []
    step = 0
    try:
        # --- Phase 1: Stage-1 (384x384) with per-step annealed scalars ---
        c_stage1_after_warmup = 0
        stage1_steady_recompiles = 0
        for i in range(stage1_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_384[i % len(train_384)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite Stage-1 loss at step {step}: {loss_val}"
            losses.append(loss_val)
            if i == 1:
                # First step traces 384^2 + step 2 settles any 1-time optimizer warmup; lock counter here
                c_stage1_after_warmup = dynamo_compile_count()
            elif i > 1:
                stage1_steady_recompiles = dynamo_compile_count() - c_stage1_after_warmup

        # --- Phase 2: Stage-1 (384^2) -> Stage-2 (512^2) ProgRes switch ---
        c_before_512 = dynamo_compile_count()
        c_after_512_warmup = 0
        stage2_steady_recompiles = 0
        for i in range(stage2_pre_eval_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_512[i % len(train_512)], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite Stage-2 loss at step {step}: {loss_val}"
            losses.append(loss_val)
            if i == 1:
                c_after_512_warmup = dynamo_compile_count()
            elif i > 1:
                stage2_steady_recompiles = dynamo_compile_count() - c_after_512_warmup
        progres_compile_delta = c_after_512_warmup - c_before_512

        # --- Phase 3: Mid-run variable-aspect real validation under eval_eager_guard ---
        cg_before_val = int(handle.trunk_cg_stats().get("total_captures", 0))
        val_var = evaluate_val_batches_eager(
            handle,
            var_aspect_val,
            val_ds_names,
            use_ema_or_swa=False,
            check_cache_zero_growth=True,
        )
        val_eval_cg_captures_delta = int(handle.trunk_cg_stats().get("total_captures", 0)) - cg_before_val

        # Resume 512^2 training immediately after variable-aspect eval -> MUST trigger 0 recompiles!
        c_before_post_val = dynamo_compile_count()
        for i in range(stage2_post_eval_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / float(total_steps))
            loss_val = run_train_step(
                handle, train_512[(i + 1) % len(train_512)], step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite post-val loss at step {step}: {loss_val}"
            losses.append(loss_val)
        post_val_recompiles = dynamo_compile_count() - c_before_post_val

        # --- Phase 3b (Optional for SPRINT presets): SPRINT -> Dense 20% cooldown -> 0 recompiles! ---
        sprint_cooldown_recompiles = 0
        sprint_was_active = False
        if eff_sprint_cd_steps > 0:
            c_before_sprint_cd = dynamo_compile_count()
            sprint_was_active = handle.set_sprint_active(False)
            for i in range(eff_sprint_cd_steps):
                step += 1
                sc = apply_annealed_loss_scalars(handle.criterion, 0.80 + 0.04 * i)
                loss_val = run_train_step(
                    handle, train_512[i % len(train_512)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"]
                )
                assert math.isfinite(loss_val), f"Non-finite SPRINT-dense cooldown loss at step {step}: {loss_val}"
                losses.append(loss_val)
            sprint_cooldown_recompiles = dynamo_compile_count() - c_before_sprint_cd

        # --- Phase 4: Step-90% FP8 -> BF16 AND NVFP4 -> BF16 cooldown -> 0 recompiles! ---
        c_before_cooldown = dynamo_compile_count()
        cooldown_info = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        for i in range(cooldown_steps):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.03 * i)
            loss_val = run_train_step(
                handle, train_512[i % len(train_512)], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(loss_val), f"Non-finite cooldown BF16 loss at step {step}: {loss_val}"
            losses.append(loss_val)
        cooldown_recompiles = dynamo_compile_count() - c_before_cooldown

        # --- Phase 5: EMA / SWA swap_in -> eval -> swap_out (bit-exact live weight restore!) ---
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_val_summary: dict[str, Any] | None = None
        ema_changed_weights = False
        if handle.ema is not None:
            with handle.ema_context() as swapped:
                if swapped:
                    ema_changed_weights = any(
                        not torch.equal(p.detach(), orig)
                        for p, orig in zip(handle.raw_model.parameters(), live_snap)
                    )
            ema_val_summary = evaluate_val_batches_eager(
                handle,
                val_512[:2],
                val_ds_names,
                use_ema_or_swa=True,
                check_cache_zero_growth=True,
            )
        max_restore_diff = max(
            float((p.detach() - orig).abs().max().item())
            for p, orig in zip(handle.raw_model.parameters(), live_snap)
        )
        del live_snap

        trunk_cg_stats = handle.trunk_cg_stats()
        n_groupnorms = sum(1 for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm))
        return {
            "preset": preset,
            "model_preset": handle.meta.get("model_preset"),
            "total_steps": step,
            "all_finite": all(math.isfinite(x) for x in losses),
            "losses": [round(x, 6) for x in losses],
            "n_groupnorms": int(n_groupnorms),
            "stage1_steady_recompiles": int(stage1_steady_recompiles),
            "progres_compile_delta": int(progres_compile_delta),
            "stage2_steady_recompiles": int(stage2_steady_recompiles),
            "val_cache_delta": int(val_var["cache_delta"]),
            "val_eval_recompiles": int(val_var["eval_recompiles"]),
            "val_eval_cg_captures_delta": int(val_eval_cg_captures_delta),
            "val_jf": float(val_var["JF"]),
            "post_val_recompiles": int(post_val_recompiles),
            "sprint_was_active": bool(sprint_was_active),
            "sprint_cooldown_recompiles": int(sprint_cooldown_recompiles),
            "cooldown_info": cooldown_info,
            "cooldown_recompiles": int(cooldown_recompiles),
            "ema_changed_weights": bool(ema_changed_weights),
            "ema_max_restore_diff": float(max_restore_diff),
            "ema_val_jf": float(ema_val_summary["JF"]) if ema_val_summary is not None else None,
            "ema_val_cache_delta": int(ema_val_summary["cache_delta"]) if ema_val_summary is not None else 0,
            "trunk_cg_stats": trunk_cg_stats,
        }
    finally:
        handle.clear_trunk_graphs()


__all__ = [
    "DEFAULT_TRAIN_MANIFEST",
    "DEFAULT_VAL_MANIFEST",
    "GEN6C_OPT_KWARGS",
    "PRE_OPT_MUTATING_FEATURES",
    "WALNUT_PRESETS",
    "WalnutStackHandle",
    "apply_annealed_loss_scalars",
    "apply_walnut_pre_opt_stack",
    "apply_walnut_speedup_stack",
    "build_walnut_training_stack",
    "dynamo_compile_count",
    "ema_or_swa_eval_context",
    "evaluate_val_batches_eager",
    "load_stratified_val_batches",
    "resize_vos_batch_hw",
    "resolve_preset_features",
    "run_full_lifecycle_verification",
    "run_train_step",
    "set_cooldown_bf16",
    "snapshot_dynamic_caches",
    "sprint_cudnn_fp8_context",
]
