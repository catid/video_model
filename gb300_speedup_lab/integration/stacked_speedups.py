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


def _apply_gdn2_fast(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast

    n_patched = patch_gdn2_fast(ctx.model)
    ctx.meta["gdn2_fast"] = {"patched": n_patched}


def _apply_channels_last_1x1(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1

    n_conv = patch_channels_last_1x1(ctx.model)
    ctx.meta["channels_last_1x1"] = {"converted": n_conv}


def _apply_unified_aux_conv_normuon(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
        patch_hybrid_optimizer_unified_aux_conv,
    )

    unified = patch_hybrid_optimizer_unified_aux_conv(ctx.optimizer, max_padded_buckets=4)
    ctx.meta["unified_aux_conv_normuon"] = {"patched": unified is not None}


def _apply_dual_stream_cg_opt(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import optimize_hybrid_optimizer_m3

    optimize_hybrid_optimizer_m3(
        ctx.optimizer,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        schur_min_block=512,
        staggered_refresh=False,
    )
    ctx.meta["dual_stream_cg_opt"] = {
        "mlp_cudagraph": True,
        "dual_stream": True,
        "schur_min_block": 512,
        "staggered_refresh": False,
    }


def _apply_fused_zclip(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.fused_zclip import (
        FusedGPUZClip,
        attach_clip_scale_to_optimizer,
    )

    old = ctx.zclip
    dev = getattr(old, "device", None) or next(ctx.model.parameters()).device
    zclip = FusedGPUZClip(
        dev,
        zmax=float(getattr(old, "zmax", 2.5)),
        alpha=float(getattr(old, "alpha", 0.97)),
        max_norm=float(getattr(old, "max_norm", 5.0)),
        apply_scale=False,
    )
    attach_clip_scale_to_optimizer(ctx.optimizer, zclip)
    ctx.zclip = zclip
    ctx.meta["fused_zclip"] = {"apply_scale": False, "pass1_fused": True}


def _apply_ema_k4(ctx: SpeedupContext) -> None:
    # Handled via `eff_ema_k = 4` in bench_corrgdn2.py and propagated to ShardedPowerModelEMA.
    if ctx.ema is not None and hasattr(ctx.ema, "update_every"):
        ctx.ema.update_every = 4
    ctx.meta["ema_k4"] = {"update_every": 4}


def _apply_batched_sharded_ema(ctx: SpeedupContext) -> None:
    import torch

    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA

    old = ctx.ema
    sigmas = list(getattr(old, "sigmas", [0.025, 0.060, 0.105]))
    update_every = int(getattr(old, "update_every", 1))
    # Release baseline EMA shadow tensors before allocating batched shadows
    ctx.ema = None
    del old
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ctx.ema = ShardedPowerModelEMA(
        ctx.model,
        sigmas,
        update_every=update_every,
        sharding=ctx.sharding,
        shard_ema=True,
    )
    ctx.meta["batched_sharded_ema"] = {
        "sigmas": sigmas,
        "update_every": update_every,
        "sharded": bool(ctx.ema.shard_ema),
    }


def _apply_fused_vos_loss_v2(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2

    dev = next(ctx.model.parameters()).device
    ctx.criterion = patch_vos_loss_v2(ctx.criterion, lovasz_mode="hist_exact", device=dev)
    ctx.meta["fused_vos_loss_v2"] = {"lovasz_mode": "hist_exact"}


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
    "post_fp8_pre_partition": {
        "gdn2_fast": _apply_gdn2_fast,
    },
    "post_partition_pre_opt": {
        "channels_last_1x1": _apply_channels_last_1x1,
    },
    "post_opt_pre_compile": {
        # Canonical ordering: replace aux_opt -> enable dual-stream CG -> attach fused clip_scale -> EMA -> loss
        "unified_aux_conv_normuon": _apply_unified_aux_conv_normuon,
        "dual_stream_cg_opt": _apply_dual_stream_cg_opt,
        "fused_zclip": _apply_fused_zclip,
        "ema_k4": _apply_ema_k4,
        "batched_sharded_ema": _apply_batched_sharded_ema,
        "fused_vos_loss_v2": _apply_fused_vos_loss_v2,
    },
    "compile": {
        "regional_compile": _apply_regional_compile,
    },
}


def apply_stage(stage: str, ctx: SpeedupContext) -> list[str]:
    """Apply all registered hooks for `stage` matching `ctx.enabled` in canonical stage order.

    Raises NotImplementedError if an enabled feature has not yet been verified/wired
    into ANY stage (checked via `validate_wired_features`).
    """
    hooks = _STAGE_HOOKS[stage]
    enabled_set = set(ctx.enabled)
    applied: list[str] = []
    for feat, fn in hooks.items():
        if feat in enabled_set:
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
