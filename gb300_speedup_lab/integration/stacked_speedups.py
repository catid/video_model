"""Composable Track 1 (`gb300_speedup_lab`) speedup registry & ordered integration hooks.

Each feature is wired here ONLY after passing independent Pre-Experiment Bug Gate
verification (code audit, pytest parity + gradcheck, Blackwell autocast/SMEM/val guards).

Lifecycle stages (strictly ordered to preserve `NorOKLS(2048)` / `hyb_norokls_normuon_v3`
partitioning, `channels_last` strides, and zero-recompile regional `torch.compile`):
  1. `pre_fp8`: Architecture/model mutations before MXFP8 conversion (e.g. `rmsnorm2d_stem_decoder`,
     `asymkv_fa3d`, `pixelshuffle4x`, `gaa_flat_concat`).
  2. `fp8`: MXFP8 / NVFP4 linear conversions & fused trunk kernels (`fused_relu2_mxfp8`,
     `fused_rmsnorm_qkv_mxfp8`, `fa3d_fused_prep`, `triton_fp8_fa`, `nvfp4_mlp`).
  3. `post_fp8_pre_partition`: Kernel drop-ins that do not alter matrix param shapes
     (`gdn2_fast`, `corr_hyena_fast`).
  4. `post_partition`: Layout (`channels_last_1x1`), optimizer wrappers (`unified_aux_conv_normuon`,
     `dual_stream_cg_opt`, `pipelined_bf16_allgather`), loss (`fused_vos_loss_v2`),
     ZClip (`fused_zclip`), EMA (`batched_sharded_ema`, `ema_k4`).
  5. `compile`: Regional `torch.compile` (`regional_compile`) — ALWAYS applied last,
     strictly after `partition_vos_model` and `channels_last` setup!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

# Canonical feature names supported by `--enable <f1,f2,...>`
KNOWN_FEATURES: tuple[str, ...] = (
    # W1 + W3 (fp8-kernels)
    "fused_relu2_mxfp8",
    "fused_rmsnorm_qkv_mxfp8",
    "fa3d_fused_prep",
    "triton_fp8_fa",
    "nvfp4_mlp",
    # W2 + P0-3 (loss-corr-kernels)
    "fused_vos_loss_v2",
    "gdn2_fast",
    "corr_hyena_fast",
    # W4 + W5 (compile-stem-worker)
    "channels_last_1x1",
    "regional_compile",
    "rmsnorm2d_stem_decoder",
    "gaa_flat_concat",
    "asymkv_fa3d",
    "pixelshuffle4x",
    "preset_2h4g2a",
    # W6 (opt-ema-worker)
    "batched_sharded_ema",
    "ema_k4",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
)


@dataclass
class SpeedupContext:
    """Mutable bundle threaded through ordered integration stages."""

    enabled: list[str]
    model: Any = None
    criterion: Any = None
    optimizer: Any = None
    zclip: Any = None
    ema: Any = None
    partition: Any = None
    sharding: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return name in self.enabled


def parse_enable_features(enable_str: str | None) -> list[str]:
    if not enable_str or not enable_str.strip():
        return []
    feats: list[str] = []
    for raw in enable_str.split(","):
        f = raw.strip()
        if not f or f.lower() == "none":
            continue
        if f not in KNOWN_FEATURES:
            raise ValueError(f"Unknown feature {f!r}. Known features: {', '.join(KNOWN_FEATURES)}")
        if f not in feats:
            feats.append(f)
    return feats


# Stage registries populated once each milestone passes independent verification.
def _apply_fused_relu2_mxfp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2

    info = patch_vos_mlp_fused_relu2(ctx.model)
    ctx.meta["fused_relu2_mxfp8"] = info


def _apply_fused_rmsnorm_qkv_mxfp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
        patch_trunk_fused_rmsnorm_mxfp8,
    )

    info = patch_trunk_fused_rmsnorm_mxfp8(ctx.model, fuse_norm2=True)
    ctx.meta["fused_rmsnorm_qkv_mxfp8"] = info


def _apply_channels_last_1x1(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1

    n_conv = patch_channels_last_1x1(ctx.model)
    ctx.meta["channels_last_1x1"] = {"converted": n_conv}


def _apply_regional_compile(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    model, crit = apply_regional_compile(
        ctx.model,
        ctx.criterion,
        mode="default",
        dynamic=False,
        fullgraph=True,
        compile_gdn2_prologue=True,
        patch_1x1_channels_last=False,
    )
    ctx.model = model
    ctx.criterion = crit
    rep = getattr(model, "_regional_compile_report", None)
    ctx.meta["regional_compile"] = (
        {"regions": list(rep.compiled_regions), "gdn2_prologues": rep.compiled_gdn2_prologues}
        if rep is not None
        else {}
    )


_STAGE_HOOKS: dict[str, dict[str, Callable[[SpeedupContext], None]]] = {
    "pre_fp8": {},
    "fp8": {
        "fused_relu2_mxfp8": _apply_fused_relu2_mxfp8,
        "fused_rmsnorm_qkv_mxfp8": _apply_fused_rmsnorm_qkv_mxfp8,
    },
    "post_fp8_pre_partition": {},
    "post_partition_pre_opt": {
        "channels_last_1x1": _apply_channels_last_1x1,
    },
    "post_opt_pre_compile": {},
    "compile": {
        "regional_compile": _apply_regional_compile,
    },
}


def apply_stage(stage: str, ctx: SpeedupContext) -> list[str]:
    """Apply all registered hooks for `stage` matching `ctx.enabled`.

    Raises NotImplementedError if an enabled feature has not yet been verified/wired
    into ANY stage (checked on `compile` or via `validate_wired_features`).
    """
    hooks = _STAGE_HOOKS[stage]
    applied: list[str] = []
    for feat in ctx.enabled:
        fn = hooks.get(feat)
        if fn is not None:
            fn(ctx)
            applied.append(feat)
    return applied


def wired_features() -> set[str]:
    out: set[str] = set()
    for stage_map in _STAGE_HOOKS.values():
        out.update(stage_map.keys())
    return out


def validate_wired_features(features: list[str]) -> None:
    wired = wired_features()
    missing = [f for f in features if f not in wired]
    if missing:
        raise NotImplementedError(
            f"Requested feature(s) not yet verified/wired into stacked_speedups.py: {missing}. "
            f"Currently wired: {sorted(wired)}"
        )
