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
    "asymkv_fused_mxfp8",
    "cudnn_fp8_sdpa",
    "fa3d_fused_fp8_sdpa",
    "triton_fp8_fa",
    "nvfp4_mlp",
    "nvfp4_mlp_m10k",
    "nvfp4_fused_rmsnorm",
    "nvfp4_fused_relu2_wave6",
    "wave7_l2_crossblock",
    "wave7_q1_nvfp4_qkv",
    "native_asym_kv",
    "gen9_mxfp8_v2",
    "gen9_q1_v2_hybrid",
    "gluon_nvfp4_hyena_sm103",
    "gluon_nvfp4_fp8_hpre_opt2",
    # W2 + P0-3 (loss-corr-kernels)
    "fused_vos_loss_v2",
    "gdn2_fast",
    "gdn2_core_wave6",
    "corr_hyena_fast",
    "hyena_wave3",
    "hyena_q3_wave7",
    "hyena_640_wave10",
    "s17_stem_gdn2_640_fast",
    "s18_corr_loss_640_fast",
    "s19_2tap_vosloss_fast",
    "vos_loss_wave3",
    "fused_gn_gelu",
    "stem_decoder_wave5",
    "gen9_decoder_2tap_ic2_fast",
    # W4 + W5 (compile-stem-worker)
    "channels_last_1x1",
    "regional_compile",
    "trunk_cudagraph",
    "rmsnorm2d_stem_decoder",
    "gaa_flat_concat",
    "asymkv_fa3d",
    "pixelshuffle4x",
    "two_tap_decoder",
    "preset_2h4g2a",
    "preset_sprint_2h2g4a",
    "preset_sprint_2h4g2a",
    "sprint_vos",
    # W6 (opt-ema-worker)
    "batched_sharded_ema",
    "ema_k4",
    "fused_zclip",
    "unified_aux_conv_normuon",
    "dual_stream_cg_opt",
    "opt_wave2",
    "opt_wave3_syrk_ns",
    "opt_wave3_syrk_ns_fp8",
    "opt_wave4_okls_tma_syrk",
    "opt_wave5_gen9_okls",
    "opt_wave6_fused_step",
    "mfbank_corr_q2_wave7",
    "vos_loss_q4_wave7",
    "late_tail_swa",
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
def _apply_preset_2h4g2a(ctx: SpeedupContext) -> None:
    # Preset registration & build_vos_model("corrgdn2_2h4g2a_2048_l8") happens pre-build in bench_corrgdn2.py.
    ctx.meta["preset_2h4g2a"] = {"layer_pattern": list(getattr(ctx.model.config, "layer_pattern", []))}


def _apply_preset_sprint_2h2g4a(ctx: SpeedupContext) -> None:
    ctx.meta["preset_sprint_2h2g4a"] = {"layer_pattern": list(getattr(ctx.model.config, "layer_pattern", []))}


def _apply_preset_sprint_2h4g2a(ctx: SpeedupContext) -> None:
    ctx.meta["preset_sprint_2h4g2a"] = {"layer_pattern": list(getattr(ctx.model.config, "layer_pattern", []))}


def _apply_sprint_vos(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.sprint_vos import patch_sprint_vos

    info = patch_sprint_vos(ctx.model, keep_ratio=0.5, salient_frac=0.875)
    ctx.meta["sprint_vos"] = info


def _apply_rmsnorm2d_stem_decoder(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import patch_rmsnorm2d_stem_decoder

    rep = patch_rmsnorm2d_stem_decoder(ctx.model, fuse_register_concat=False)
    ctx.meta["rmsnorm2d_stem_decoder"] = {
        "replaced_groupnorms": rep.replaced_groupnorms,
        "patched_stems_p4": rep.patched_stems_p4,
        "patched_dual_path_s4": rep.patched_dual_path_s4,
        "patched_sobel_ups": rep.patched_sobel_ups,
        "patched_decoders_interp": rep.patched_decoders_interp,
    }


def _apply_gaa_flat_concat(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import patch_flat_register_concat

    patched = patch_flat_register_concat(ctx.model)
    ctx.meta["gaa_flat_concat"] = {"patched": bool(patched)}


def _apply_asymkv_fa3d(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d

    n_rep = patch_asymkv_fa3d(ctx.model, pool_mode="avg")
    ctx.meta["asymkv_fa3d"] = {"replaced": n_rep, "pool_mode": "avg"}


def _apply_pixelshuffle4x(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.arch_speedups import patch_sobel_s4_pixelshuffle4x

    info = patch_sobel_s4_pixelshuffle4x(ctx.model)
    ctx.meta["pixelshuffle4x"] = info


def _apply_two_tap_decoder(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.decoder_2tap_and_t16 import patch_two_tap_decoder

    rep = patch_two_tap_decoder(ctx.model)
    ctx.meta["two_tap_decoder"] = {
        "old_tap_indices": list(rep.old_tap_indices),
        "new_tap_indices": list(rep.new_tap_indices),
        "params_removed": rep.params_removed,
    }


def _apply_fused_gn_gelu(ctx: SpeedupContext) -> None:
    if ctx.has("rmsnorm2d_stem_decoder"):
        raise ValueError("Cannot enable both 'fused_gn_gelu' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'")
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    rep = patch_fused_groupnorm_stem_decoder(ctx.model)
    ctx.meta["fused_gn_gelu"] = {
        "patched_conv_gn_act": rep.patched_conv_gn_act,
        "patched_groupnorms": rep.patched_groupnorms,
        "patched_stems_p4": rep.patched_stems_p4,
        "patched_dual_path_s4": rep.patched_dual_path_s4,
        "patched_sobel_ups": rep.patched_sobel_ups,
        "patched_decoders_interp": rep.patched_decoders_interp,
    }


def _apply_stem_decoder_wave5(ctx: SpeedupContext) -> None:
    if ctx.has("rmsnorm2d_stem_decoder"):
        raise ValueError("Cannot enable both 'stem_decoder_wave5' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'")
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
        patch_stem_decoder_lossless_wave5,
    )

    rep = patch_stem_decoder_lossless_wave5(ctx.model, apply_fused_gn_gelu=False)
    ctx.meta["stem_decoder_wave5"] = {
        "patched_stems_p4": rep.patched_stems_p4,
        "patched_dual_path_s4": rep.patched_dual_path_s4,
        "patched_decoders_interp": rep.patched_decoders_interp,
        "patched_sobel_edges_bf16": rep.patched_sobel_edges_bf16,
        "patched_sobel_convex_fused": rep.patched_sobel_convex_fused,
        "patched_hybrid_s2_convex": rep.patched_hybrid_s2_convex,
    }


def _apply_gen9_decoder_2tap_ic2_fast(ctx: SpeedupContext) -> None:
    if ctx.has("rmsnorm2d_stem_decoder"):
        raise ValueError(
            "Cannot enable both 'gen9_decoder_2tap_ic2_fast' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'"
        )
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
    )

    rep = patch_gen9_decoder_2tap_ic2_fast(ctx.model)
    ctx.meta["gen9_decoder_2tap_ic2_fast"] = {
        "patched_fpn_decoder": rep.patched_fpn_decoder,
        "patched_convnext_s2": rep.patched_convnext_s2,
        "patched_devos_skip": rep.patched_devos_skip,
        "patched_iter_corr": rep.patched_iter_corr,
        "patched_sobel_up2x": rep.patched_sobel_up2x,
        "skipped_already_patched": rep.skipped_already_patched,
        "skipped_unsupported": rep.skipped_unsupported,
    }


def _apply_native_asym_kv(ctx: SpeedupContext) -> None:
    from second_opt.vos.models import FlashAttention3D

    if ctx.has("asymkv_fa3d") or ctx.has("asymkv_fused_mxfp8"):
        raise ValueError("Cannot mix 'native_asym_kv' with legacy 'asymkv_fa3d'/'asymkv_fused_mxfp8'")
    n_enabled = 0
    for mod in ctx.model.modules():
        if isinstance(mod, FlashAttention3D):
            mod.asym_kv_pool = True
            n_enabled += 1
    ctx.meta["native_asym_kv"] = {"enabled_fa3d": n_enabled}


_LEGACY_TRUNK_FP8_CONFLICTS = (
    "fused_relu2_mxfp8",
    "nvfp4_mlp",
    "nvfp4_mlp_m10k",
    "fused_rmsnorm_qkv_mxfp8",
    "nvfp4_fused_rmsnorm",
    "fa3d_fused_prep",
    "asymkv_fused_mxfp8",
    "nvfp4_fused_relu2_wave6",
    "wave7_l2_crossblock",
    "wave7_q1_nvfp4_qkv",
    "corr_hyena_fast",
)


def _apply_gen9_mxfp8_v2(ctx: SpeedupContext) -> None:
    bad = [f for f in _LEGACY_TRUNK_FP8_CONFLICTS if ctx.has(f)]
    if bad or ctx.has("gen9_q1_v2_hybrid"):
        raise ValueError(f"Cannot mix 'gen9_mxfp8_v2' with {bad or ['gen9_q1_v2_hybrid']}")
    from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2

    info = patch_trunk_gen9_q1_v2(
        ctx.model,
        patch_nvfp4_mlp_fast=False,
        patch_mxfp8_v2=True,
        patch_fp8_linears=True,
    )
    ctx.meta["gen9_mxfp8_v2"] = info


def _apply_gen9_q1_v2_hybrid(ctx: SpeedupContext) -> None:
    bad = [f for f in _LEGACY_TRUNK_FP8_CONFLICTS if ctx.has(f)]
    if bad:
        raise ValueError(f"Cannot mix 'gen9_q1_v2_hybrid' with legacy trunk patches: {bad}")
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv

    from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2

    mlp_info = enable_nvfp4_mlp(
        ctx.model,
        skip_last_n_blocks=1,
        min_m=8000,
        use_rht=True,
        use_bwd_sr=True,
    )
    qkv_info = enable_nvfp4_qkv(
        ctx.model,
        skip_first_n_blocks=1,
        skip_last_n_blocks=1,
        min_m=8000,
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
    )
    g9_info = patch_trunk_gen9_q1_v2(
        ctx.model,
        nvfp4_min_m=8000,
        nvfp4_qkv_skip_kinds=("A",),
        patch_nvfp4_mlp_fast=True,
        patch_mxfp8_v2=True,
        patch_fp8_linears=True,
    )
    ctx.meta["gen9_q1_v2_hybrid"] = {
        "nvfp4_mlp": mlp_info,
        "nvfp4_qkv": qkv_info,
        "gen9_q1_v2": g9_info,
    }


def _apply_fused_relu2_mxfp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2

    info = patch_vos_mlp_fused_relu2(ctx.model)
    ctx.meta["fused_relu2_mxfp8"] = info


def _apply_nvfp4_mlp(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4

    # min_m=20000 automatically selects fused MXFP8 @ 384^2 (M=18464) and native NVFP4 @ 512^2 (M=32800).
    info = patch_vos_mlp_nvfp4(
        ctx.model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=20000,
    )
    ctx.meta["nvfp4_mlp"] = info


def _apply_nvfp4_mlp_m10k(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4

    # ult3/ult5 Blackwell Precision Law threshold: enables NVFP4 at BOTH 384^2 (M=18464) & 512^2 (M=32800).
    info = patch_vos_mlp_nvfp4(
        ctx.model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=10000,
    )
    ctx.meta["nvfp4_mlp_m10k"] = info


def _apply_fused_rmsnorm_qkv_mxfp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
        patch_trunk_fused_rmsnorm_mxfp8,
    )

    info = patch_trunk_fused_rmsnorm_mxfp8(ctx.model, fuse_norm2=True)
    ctx.meta["fused_rmsnorm_qkv_mxfp8"] = info


def _apply_nvfp4_fused_rmsnorm(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import (
        patch_trunk_fused_nvfp4_rmsnorm,
    )

    info = patch_trunk_fused_nvfp4_rmsnorm(ctx.model, fuse_norm2=True)
    ctx.meta["nvfp4_fused_rmsnorm"] = info


def _apply_fa3d_fused_prep(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep

    info = patch_fa3d_fused_prep(ctx.model, prefer_bhld=False)
    ctx.meta["fa3d_fused_prep"] = info


def _apply_asymkv_fused_mxfp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8

    info = patch_asymkv_fused_mxfp8(
        ctx.model,
        min_hw=24,
        pool_mode="avg",
        prefer_bhld=False,
        convert_plain_fa3d=True,
        fuse_norm2=True,
    )
    ctx.meta["asymkv_fused_mxfp8"] = info


def _apply_nvfp4_fused_relu2_wave6(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        patch_nvfp4_fused_relu2_wave6,
    )

    info = patch_nvfp4_fused_relu2_wave6(
        ctx.model,
        use_delayed_amax=True,
        fuse_norm2=True,
    )
    ctx.meta["nvfp4_fused_relu2_wave6"] = info


def _apply_wave7_l2_crossblock(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
        patch_trunk_crossblock_l2_q1,
    )

    info = patch_trunk_crossblock_l2_q1(
        ctx.model,
        mode="l2",
        fuse_mixer_wo=True,
    )
    ctx.meta["wave7_l2_crossblock"] = info


def _apply_wave7_q1_nvfp4_qkv(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
        patch_trunk_crossblock_l2_q1,
    )

    info = patch_trunk_crossblock_l2_q1(
        ctx.model,
        mode="q1",
        nvfp4_skip_last_n=1,
        nvfp4_min_m=10000,
        use_rht=True,
        use_bwd_sr=True,
        use_delayed_amax=True,
        fuse_mixer_wo=True,
    )
    ctx.meta["wave7_q1_nvfp4_qkv"] = info


def _apply_cudnn_fp8_sdpa(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import patch_fa3d_cudnn_fp8

    info = patch_fa3d_cudnn_fp8(ctx.model)
    ctx.meta["cudnn_fp8_sdpa"] = info


def _apply_fa3d_fused_fp8_sdpa(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa

    info = patch_fa3d_fused_fp8_sdpa(ctx.model, use_delayed_amax=True)
    ctx.meta["fa3d_fused_fp8_sdpa"] = info


def _apply_triton_fp8_fa(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.fp8_trunk.triton_fp8_fa_sm103 import patch_fa3d_triton_fp8

    info = patch_fa3d_triton_fp8(ctx.model)
    ctx.meta["triton_fp8_fa"] = info


def _apply_gdn2_fast(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast

    n_patched = patch_gdn2_fast(ctx.model)
    ctx.meta["gdn2_fast"] = {"patched": n_patched}


def _apply_gdn2_core_wave6(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6

    rep = patch_gdn2_core_wave6(ctx.model)
    ctx.meta["gdn2_core_wave6"] = {
        "patched": rep.patched_gdn2_modules,
        "skipped_m3": rep.skipped_m3_modules,
        "skipped_head_dim": rep.skipped_non_d128_modules,
    }


def _apply_corr_hyena_fast(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast

    info = patch_corr_hyena_fast(ctx.model)
    ctx.meta["corr_hyena_fast"] = info


def _apply_hyena_wave3(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3

    n_patched = patch_hyena_wave3(ctx.model)
    ctx.meta["hyena_wave3"] = {"patched": n_patched}


def _apply_hyena_q3_wave7(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7

    rep = patch_hyena_q3_wave7(ctx.model)
    ctx.meta["hyena_q3_wave7"] = {
        "patched": rep.patched_modules,
        "total": rep.total_hyena_modules,
        "seam1_eligible": rep.seam1_eligible,
        "seam2_eligible": rep.seam2_eligible,
    }


def _apply_hyena_640_wave10(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
        patch_hyena_640_wave10,
    )

    rep = patch_hyena_640_wave10(ctx.model)
    ctx.meta["hyena_640_wave10"] = {
        "patched": rep.patched_modules,
        "skipped_already_patched": rep.skipped_already_patched,
        "total": rep.total_hyena_modules,
    }


def _apply_s17_stem_gdn2_640_fast(ctx: SpeedupContext) -> None:
    if ctx.has("rmsnorm2d_stem_decoder"):
        raise ValueError(
            "Cannot enable both 's17_stem_gdn2_640_fast' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'"
        )
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
        patch_s17_stem_gdn2_640_fast,
    )

    rep = patch_s17_stem_gdn2_640_fast(ctx.model)
    ctx.meta["s17_stem_gdn2_640_fast"] = {
        "patched_conv_gn_act": rep.patched_conv_gn_act,
        "patched_convnext_gn": rep.patched_convnext_gn,
        "patched_groupnorms": rep.patched_groupnorms,
        "patched_hyena_640": rep.patched_hyena_640,
        "skipped_already_patched": rep.skipped_already_patched,
    }


def _apply_s18_corr_loss_640_fast(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
        patch_s18_corr_loss_640_fast,
    )

    rep = patch_s18_corr_loss_640_fast(ctx.model)
    ctx.meta["s18_corr_loss_640_fast"] = {
        "patched_hyena_q3_pre_fft": rep.patched_hyena_q3_pre_fft,
        "eligible_hyena_modules": rep.eligible_hyena_modules,
        "patched_anchor_bwd_warp": rep.patched_anchor_bwd_warp,
        "patched_anchor_cv": rep.patched_anchor_cv,
        "skipped_already_patched": rep.skipped_already_patched,
    }


def _apply_s19_2tap_vosloss_fast(ctx: SpeedupContext) -> None:
    if ctx.has("rmsnorm2d_stem_decoder"):
        raise ValueError(
            "Cannot enable both 's19_2tap_vosloss_fast' (lossless GroupNorm) and 'rmsnorm2d_stem_decoder'"
        )
    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import (
        patch_s19_2tap_vosloss_fast,
    )

    rep = patch_s19_2tap_vosloss_fast(ctx.model)
    ctx.meta["s19_2tap_vosloss_fast"] = {
        "patched_patch_embed": rep.patched_patch_embed,
        "patched_conv1x1_c1": rep.patched_conv1x1_c1,
        "patched_convnext": rep.patched_convnext,
        "patched_conv_gn_act": rep.patched_conv_gn_act,
        "patched_groupnorms": rep.patched_groupnorms,
        "skipped_already_patched": rep.skipped_already_patched,
    }


def _apply_gluon_nvfp4_hyena_sm103(ctx: SpeedupContext) -> None:
    bad = [f for f in _LEGACY_TRUNK_FP8_CONFLICTS if ctx.has(f)]
    if bad:
        raise ValueError(f"Cannot mix 'gluon_nvfp4_hyena_sm103' with legacy trunk patches: {bad}")
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import (
        patch_trunk_gluon_sm103,
    )

    info = patch_trunk_gluon_sm103(
        ctx.model,
        enable_nvfp4_gluon=True,
        enable_hyena_fft64_gluon=True,
    )
    ctx.meta["gluon_nvfp4_hyena_sm103"] = info


def _apply_gluon_nvfp4_fp8_hpre_opt2(ctx: SpeedupContext) -> None:
    bad = [f for f in _LEGACY_TRUNK_FP8_CONFLICTS if ctx.has(f)]
    if bad:
        raise ValueError(f"Cannot mix 'gluon_nvfp4_fp8_hpre_opt2' with legacy trunk patches: {bad}")
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import (
        patch_trunk_gluon_opt2_fp8_hpre,
    )

    info = patch_trunk_gluon_opt2_fp8_hpre(ctx.model, save_hpre_fp8=True)
    ctx.meta["gluon_nvfp4_fp8_hpre_opt2"] = info


def _apply_mfbank_corr_q2_wave7(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
        patch_mfbank_corr_q2_wave7,
    )

    rep = patch_mfbank_corr_q2_wave7(
        ctx.model,
        compile_corr_in=False,
        compile_mid_corr=False,
    )
    ctx.meta["mfbank_corr_q2_wave7"] = {
        "patched_mf_bank": rep.patched_mf_bank,
        "patched_adj_corr": rep.patched_adj_corr,
        "patched_anchor_cv": rep.patched_anchor_cv,
        "patched_mid_corr_v3": rep.patched_mid_corr_v3,
        "patched_mid_corr_v2": rep.patched_mid_corr_v2,
    }


def _apply_mfbank_corr_q2_wave7_compile(ctx: SpeedupContext) -> None:
    if not ctx.has("regional_compile"):
        return
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
        patch_mfbank_corr_q2_wave7,
    )

    rep = patch_mfbank_corr_q2_wave7(
        ctx.model,
        compile_corr_in=True,
        compile_mid_corr=False,
    )
    ctx.meta.setdefault("mfbank_corr_q2_wave7", {})["compiled_corr_in_mods"] = (
        rep.compiled_corr_in_mods
    )


def _apply_vos_loss_wave3(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

    dev = next(ctx.model.parameters()).device
    ctx.criterion = patch_vos_loss_v2_wave3(
        ctx.criterion,
        lovasz_mode="hist_exact",
        use_cudagraph=True,
        max_graph_entries=2,
        device=dev,
    )
    ctx.meta["vos_loss_wave3"] = {"lovasz_mode": "hist_exact", "use_cudagraph": True}


def _apply_vos_loss_q4_wave7(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7

    dev = next(ctx.model.parameters()).device
    ctx.criterion = patch_vos_loss_q4_wave7(
        ctx.criterion,
        device=dev,
        compile_core=False,
    )
    ctx.meta["vos_loss_q4_wave7"] = {"compile_core": False}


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


def _apply_opt_wave2(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2

    applied = optimize_hybrid_optimizer_wave2(
        ctx.optimizer,
        enable_fast_ns=True,
        enable_aux_conv_cg=True,
        enable_fast_aux_adamw=True,
        enable_fast_okls=True,
        fast_wy_tf32=True,
        fast_syrk_cublas=True,
        schur_min_block=256,
        staggered_refresh=False,
        exact_cov_every=1,
    )
    ctx.meta["opt_wave2"] = applied


def _apply_opt_wave3_syrk_ns(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3

    info = enable_syrk_ns_wave3(ctx.optimizer, mode="auto", include_aux_conv=True)
    ctx.meta["opt_wave3_syrk_ns"] = info


def _apply_opt_wave3_syrk_ns_fp8(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3

    info = enable_syrk_ns_wave3(ctx.optimizer, mode="fp8_hybrid", include_aux_conv=True)
    ctx.meta["opt_wave3_syrk_ns_fp8"] = info


def _apply_opt_wave4_okls_tma_syrk(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4

    info = enable_okls_tma_syrk_wave4(ctx.optimizer)
    ctx.meta["opt_wave4_okls_tma_syrk"] = info


def _apply_opt_wave5_gen9_okls(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
        patch_okls_g9_s3_staggered_refresh,
    )

    rep = patch_okls_g9_s3_staggered_refresh(
        ctx.optimizer,
        max_chunks=8,
        refresh_freq=32,
        split_pole_streams=False,
        schur_min_block=256,
    )
    ctx.meta["opt_wave5_gen9_okls"] = {
        "patched_count": rep.patched_count,
        "patched_targets": list(rep.patched_targets),
        "max_chunks": rep.max_chunks,
        "refresh_freq": rep.refresh_freq,
    }


def _apply_opt_wave6_fused_step(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        patch_opt_wave6_fused_step,
    )

    rep = patch_opt_wave6_fused_step(
        ctx.optimizer,
        zclip=ctx.zclip,
    )
    ctx.meta["opt_wave6_fused_step"] = {
        "zclip_patched": rep.zclip_patched,
        "rings_upgraded_eager": rep.rings_upgraded_eager,
        "cadamw_upgraded": rep.cadamw_upgraded,
        "okls_targets": list(rep.okls_targets),
        "hybrid_overlap_patched": rep.hybrid_overlap_patched,
        "tma_poles_enabled": rep.tma_poles_enabled,
        "trtri_refresh_enabled": rep.trtri_refresh_enabled,
    }


def _apply_late_tail_swa(ctx: SpeedupContext) -> None:
    import torch

    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA, build_late_tail_swa

    old = ctx.ema
    if isinstance(old, LateTailSWA):
        ctx.meta["late_tail_swa"] = {
            "preset": getattr(old, "preset", "swa_90"),
            "total_steps": int(getattr(old, "total_steps", 5000)),
            "reused": True,
        }
        return

    # Release baseline 3x FP32 EMA shadows before installing lazy BF16 Late-Tail SWA (-4.43 GiB!)
    ctx.ema = None
    del old
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ctx.ema = build_late_tail_swa(
        ctx.model,
        preset="swa_90",
        total_steps=5000,
        sharding=ctx.sharding,
        shard_swa=True,
    )
    ctx.meta["late_tail_swa"] = {"preset": "swa_90", "total_steps": 5000}


_STACKED_LEAF_OWNER_SCALE: dict[int, tuple[Any, int]] = {}
_STACKED_MISSING = object()


class _ReleasableRef:
    """Weakref-first handle with releasable strong-ref fallback for slotted non-weakref objects."""

    __slots__ = ("_wref", "_strong")

    def __init__(self, obj: Any) -> None:
        import weakref

        try:
            self._wref: Any = weakref.ref(obj)
            self._strong: Any = None
        except TypeError:
            self._wref = None
            self._strong = obj

    def __call__(self) -> Any:
        if self._wref is not None:
            return self._wref()
        return self._strong

    def clear(self) -> None:
        self._wref = None
        self._strong = None


def _collect_zclip_leaf_optimizers(optimizer: Any) -> list[Any]:
    """Mirror `attach_clip_scale_to_optimizer`'s leaf traversal ONCE (safe for one-shot iterators)."""
    leaves: list[Any] = []
    visited: set[int] = set()
    _CHILD_ATTRS = (
        "matrix_opt",
        "aux_opt",
        "attn_opt",
        "mlp_opt",
        "aux_conv_opt",
        "pre_aux_conv_opt",
        "post_aux_conv_opt",
        "expert_opt",
        "base_opt",
        "aux_adam_opt",
        "adam_opt",
    )

    def _walk(obj: Any) -> None:
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        children: list[Any] = []
        for attr in _CHILD_ATTRS:
            sub = getattr(obj, attr, None)
            if sub is not None and id(sub) != id(obj):
                children.append(sub)
        sub_opts = getattr(obj, "sub_optimizers", None)
        if sub_opts is not None:
            for sub in sub_opts:
                if sub is not None and id(sub) != id(obj):
                    children.append(sub)
        if children:
            for ch in children:
                _walk(ch)
        else:
            leaves.append(obj)

    _walk(optimizer)
    return leaves


def _is_zclip_leaf_supported(leaf: Any) -> bool:
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import MuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer

    return callable(getattr(leaf, "set_fused_clip_scale", None)) or isinstance(
        leaf, (MuonOptimizer, CautiousAdamW, OKLSOptimizer)
    )


def _patch_native_fused_zclip_inplace(zclip: Any) -> None:
    """Patch a native `second_opt.vos.ema_clip.FusedGPUZClip` in place (#1088/#1117/#1136).

    Preserves object identity, `_clip_scale_buf` / `_total_sq_buf` tensor identity,
    `(block_size, max_ctas, ptr_ring_size)`, `clip(..., hook_state=...)`, and
    `finalize_from_hook_accum(...)` while adding lab's FP32-safe norms, guarded-nonfinite
    step preservation, FP32-safe low-precision grad scaling, and unaliased norm snapshots.
    """
    import types

    import torch

    if getattr(zclip, "_stacked_lab_safe_patched", False):
        return

    def _safe_grad_norms_fp32(grads: list[torch.Tensor]) -> list[torch.Tensor]:
        by_dev_lowp: dict[torch.device, list[torch.Tensor]] = {}
        by_dev_highp: dict[torch.device, list[torch.Tensor]] = {}
        for g in grads:
            if g.dtype in (torch.float16, torch.bfloat16):
                by_dev_lowp.setdefault(g.device, []).append(g)
            else:
                by_dev_highp.setdefault(g.device, []).append(g)
        out: list[torch.Tensor] = []
        for dev_grads in by_dev_lowp.values():
            out.extend(torch._foreach_norm(dev_grads, 2, torch.float32))
        for dev_grads in by_dev_highp.values():
            out.extend(n.float() for n in torch._foreach_norm(dev_grads))
        return out

    orig_compute = zclip.compute_clip_scale
    orig_apply_scale = zclip.apply_scale_inplace
    orig_finalize_hook = getattr(zclip, "finalize_from_hook_accum", None)

    def _snapshot_norm(norm_t: torch.Tensor, shared_buf: torch.Tensor) -> torch.Tensor:
        if norm_t.is_cuda and torch.cuda.is_current_stream_capturing():
            return norm_t
        if norm_t.data_ptr() == shared_buf.data_ptr():
            return norm_t.detach().clone()
        return norm_t

    @torch.no_grad()
    def _safe_compute_clip_scale(self_z: Any, parameters: Any) -> tuple[torch.Tensor, torch.Tensor]:
        params_list = list(parameters)
        grads = [p.grad for p in params_list if p.grad is not None]
        if not grads:
            self_z._total_norm_buf.zero_()
            self_z._clip_scale_buf.fill_(1.0)
            return _snapshot_norm(self_z._total_norm_buf, self_z._total_norm_buf), self_z._clip_scale_buf

        can_triton = bool(getattr(self_z, "use_triton", False) and self_z.device.type == "cuda")
        has_lowp = any(g.dtype in (torch.float16, torch.bfloat16) for g in grads)
        if (not can_triton) or has_lowp:
            per_norms = _safe_grad_norms_fp32(grads)
            total_norm = torch.linalg.vector_norm(
                torch.stack([n.float().to(device=self_z.device) for n in per_norms])
            )
            # #1136 [P2]: When `guard_nonfinite=True`, do not advance `_step`/`_step_buf` on non-finite grads.
            if self_z.guard_nonfinite and (not total_norm.is_cuda) and (not bool(torch.isfinite(total_norm).item())):
                self_z._total_norm_buf.copy_(total_norm)
                self_z._clip_scale_buf.zero_()
                return _snapshot_norm(self_z._total_norm_buf, self_z._total_norm_buf), self_z._clip_scale_buf
            n, s = self_z._finalize_pytorch(total_norm)
            return _snapshot_norm(n, self_z._total_norm_buf), s

        n, s = orig_compute(params_list)
        return _snapshot_norm(n, self_z._total_norm_buf), s

    @torch.no_grad()
    def _safe_apply_scale_inplace(self_z: Any, parameters: Any) -> None:
        params_list = list(parameters)
        grads = [p.grad for p in params_list if p.grad is not None]
        if not grads:
            return
        can_triton = bool(getattr(self_z, "use_triton", False) and self_z.device.type == "cuda")
        has_lowp = any(g.dtype in (torch.float16, torch.bfloat16) for g in grads)
        if (not can_triton) or has_lowp:
            for g in grads:
                s = self_z._clip_scale_buf.to(device=g.device, dtype=torch.float32)
                if g.dtype in (torch.float16, torch.bfloat16):
                    g.copy_(torch.where(s == 0.0, torch.zeros_like(g), (g.float() * s).to(g.dtype)))
                else:
                    g.copy_(torch.where(s == 0.0, torch.zeros_like(g), g * s.to(g.dtype)))
            return
        orig_apply_scale(params_list)

    zclip.compute_clip_scale = types.MethodType(_safe_compute_clip_scale, zclip)
    zclip.apply_scale_inplace = types.MethodType(_safe_apply_scale_inplace, zclip)

    if callable(orig_finalize_hook):

        @torch.no_grad()
        def _safe_finalize_from_hook_accum(self_z: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
            n, s = orig_finalize_hook(*args, **kwargs)
            return _snapshot_norm(n, self_z._total_norm_buf), s

        zclip.finalize_from_hook_accum = types.MethodType(_safe_finalize_from_hook_accum, zclip)

    zclip._stacked_lab_safe_patched = True


def _apply_fused_zclip(ctx: SpeedupContext) -> None:
    import weakref

    import torch

    from gb300_speedup_lab.opt_ema.fused_zclip import (
        FusedGPUZClip,
        attach_clip_scale_to_optimizer,
    )

    def _prune_dead_owners() -> None:
        dead = [k for k, (zref, _) in _STACKED_LEAF_OWNER_SCALE.items() if zref() is None]
        for k in dead:
            _STACKED_LEAF_OWNER_SCALE.pop(k, None)

    def _leaf_owned_by(leaf: Any, zobj: Any, scale_buf: Any) -> bool:
        cur_attr = getattr(leaf, "_fused_clip_scale", _STACKED_MISSING)
        if cur_attr is not _STACKED_MISSING:
            return cur_attr is scale_buf
        owner_entry = _STACKED_LEAF_OWNER_SCALE.get(id(leaf))
        return bool(
            owner_entry is not None
            and owner_entry[0]() is zobj
            and owner_entry[1] == id(scale_buf)
        )

    def _detach_leaf_if_owned(leaf: Any, zobj: Any, scale_buf: Any) -> None:
        if not _leaf_owned_by(leaf, zobj, scale_buf):
            return
        attach_clip_scale_to_optimizer(leaf, None)
        owner_entry = _STACKED_LEAF_OWNER_SCALE.get(id(leaf))
        if owner_entry is not None and owner_entry[0]() is zobj and owner_entry[1] == id(scale_buf):
            _STACKED_LEAF_OWNER_SCALE.pop(id(leaf), None)

    def _detach_prev_leaves(zobj: Any, keep_leaf_ids: set[int]) -> bool:
        prev_entries = list(getattr(zobj, "_stacked_bound_leaf_entries", ()))
        if not prev_entries:
            return False
        zobj._stacked_bound_leaf_entries = []
        for ref_box, prev_scale_buf in prev_entries:
            leaf = ref_box()
            ref_box.clear()
            if leaf is None or id(leaf) in keep_leaf_ids:
                continue
            _detach_leaf_if_owned(leaf, zobj, prev_scale_buf)
        return True

    def _bind_optimizer_to_zclip(zobj: Any, opt: Any, *, preserve_standalone_apply: bool) -> bool:
        _prune_dead_owners()
        if opt is None:
            had_prev = _detach_prev_leaves(zobj, set())
            if had_prev or not preserve_standalone_apply:
                if hasattr(zobj, "apply_scale"):
                    zobj.apply_scale = True
            return False

        # Traverse `opt` ONCE so one-shot `sub_optimizers` iterators are never consumed twice (#1136 [P2]).
        new_leaves = _collect_zclip_leaf_optimizers(opt)
        all_supported = bool(new_leaves) and all(_is_zclip_leaf_supported(lf) for lf in new_leaves)
        if not all_supported:
            # #1136 [P1]: On mixed/unsupported trees, detach ONLY leaves owned by THIS clipper — never
            # call `attach_clip_scale_to_optimizer(opt, zobj)` which would wipe another clipper's shared leaf!
            _detach_prev_leaves(zobj, set())
            scale_buf = zobj.clip_scale
            for lf in new_leaves:
                _detach_leaf_if_owned(lf, zobj, scale_buf)
            if hasattr(zobj, "apply_scale"):
                zobj.apply_scale = True
            return False

        # #1117 [P2] #29: Prepare safe leaf refs BEFORE binding so ref creation can never fail post-bind!
        new_leaf_ids = {id(lf) for lf in new_leaves}
        prepared_refs = [_ReleasableRef(lf) for lf in new_leaves]
        _detach_prev_leaves(zobj, new_leaf_ids)

        scale_buf = zobj.clip_scale
        z_wref = weakref.ref(zobj)
        all_attached = True
        for lf in new_leaves:
            if not bool(attach_clip_scale_to_optimizer(lf, zobj)):
                all_attached = False
                break
        if all_attached:
            entries: list[tuple[_ReleasableRef, Any]] = []
            for lf, rbox in zip(new_leaves, prepared_refs):
                entries.append((rbox, scale_buf))
                _STACKED_LEAF_OWNER_SCALE[id(lf)] = (z_wref, id(scale_buf))
            zobj._stacked_bound_leaf_entries = entries
            if hasattr(zobj, "apply_scale"):
                zobj.apply_scale = False
            return True

        for lf in new_leaves:
            _detach_leaf_if_owned(lf, zobj, scale_buf)
        for rbox in prepared_refs:
            rbox.clear()
        if hasattr(zobj, "apply_scale"):
            zobj.apply_scale = True
        return False

    old = ctx.zclip
    is_lab_fused = isinstance(old, FusedGPUZClip)
    is_native_fused = False
    if (not is_lab_fused) and old is not None:
        try:
            from second_opt.vos.ema_clip import FusedGPUZClip as _NativeFusedGPUZClip

            is_native_fused = isinstance(old, _NativeFusedGPUZClip)
        except Exception:
            is_native_fused = False

    if is_lab_fused or is_native_fused:
        # #1117 [P1] #6: Keep BOTH lab and native `FusedGPUZClip` in place (preserving object/buffer identity,
        # hook_state/finalize_from_hook_accum, and kernel/ring params); patch native in place for FP32-safe
        # norms & unaliased snapshots!
        if is_native_fused:
            _patch_native_fused_zclip_inplace(old)
        attached = _bind_optimizer_to_zclip(old, ctx.optimizer, preserve_standalone_apply=True)
        ctx.meta["fused_zclip"] = {
            "apply_scale": bool(getattr(old, "apply_scale", not attached)),
            "pass1_fused": attached,
            "reused": True,
        }
        return

    dev = getattr(old, "device", None) or next(ctx.model.parameters()).device
    ctor_kw: dict[str, Any] = {
        "zmax": float(getattr(old, "zmax", 2.5)),
        "alpha": float(getattr(old, "alpha", 0.97)),
        "max_norm": float(getattr(old, "max_norm", 5.0)),
        "min_norm": float(getattr(old, "min_norm", 0.5)),
        "warmup_steps": int(getattr(old, "warmup_steps", 20)),
        "apply_scale": bool(getattr(old, "apply_scale", True)) if (old is not None and ctx.optimizer is None) else False,
        "use_triton": bool(getattr(old, "use_triton", True)),
        "guard_nonfinite": bool(getattr(old, "guard_nonfinite", False)),
    }
    blk_sz = getattr(old, "_block_size", getattr(old, "block_size", None))
    if blk_sz is not None:
        ctor_kw["block_size"] = int(blk_sz)
    m_ctas = getattr(old, "_max_ctas", getattr(old, "max_ctas", None))
    if m_ctas is not None:
        ctor_kw["max_ctas"] = int(m_ctas)
    zclip = FusedGPUZClip(dev, **ctor_kw)
    if old is not None:
        ring_sz = getattr(old, "_ptr_ring_size", getattr(old, "ptr_ring_size", None))
        if ring_sz is not None:
            zclip._ptr_ring_size = int(ring_sz)
        with torch.no_grad():
            for nm in (
                "_mu",
                "_var",
                "_step_buf",
                "_clip_scale_buf",
                "_total_norm_buf",
                "_total_sq_buf",
                "_extra_sq_buf",
            ):
                src = getattr(old, nm, None)
                dst = getattr(zclip, nm, None)
                if isinstance(src, torch.Tensor) and isinstance(dst, torch.Tensor) and src.shape == dst.shape:
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            if hasattr(old, "_step"):
                zclip._step = int(old._step)
                if not isinstance(getattr(old, "_step_buf", None), torch.Tensor):
                    zclip._step_buf.fill_(int(old._step))
        _detach_prev_leaves(old, set())

    attached = _bind_optimizer_to_zclip(zclip, ctx.optimizer, preserve_standalone_apply=(old is not None))
    ctx.zclip = zclip
    meta_entry: dict[str, Any] = {
        "apply_scale": bool(getattr(zclip, "apply_scale", not attached)),
        "pass1_fused": attached,
    }
    if old is not None:
        meta_entry["migrated_from"] = type(old).__name__
    ctx.meta["fused_zclip"] = meta_entry


def _apply_ema_k4(ctx: SpeedupContext) -> None:
    # Handled via `eff_ema_k = 4` in bench_corrgdn2.py and propagated to ShardedPowerModelEMA.
    if ctx.ema is not None and hasattr(ctx.ema, "update_every"):
        ctx.ema.update_every = 4
    ctx.meta["ema_k4"] = {"update_every": 4}


def _apply_batched_sharded_ema(ctx: SpeedupContext) -> None:
    import torch

    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA

    old = ctx.ema
    if isinstance(old, ShardedPowerModelEMA):
        ctx.meta["batched_sharded_ema"] = {
            "sigmas": list(getattr(old, "sigmas", [0.025, 0.060, 0.105])),
            "update_every": int(getattr(old, "update_every", 1)),
            "sharded": bool(getattr(old, "shard_ema", True)),
            "reused": True,
        }
        return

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

    skip_loss_compile = ctx.has("vos_loss_q4_wave7") or ctx.has("vos_loss_wave3")
    res = apply_regional_compile(
        ctx.model,
        None if skip_loss_compile else ctx.criterion,
        mode="default",
        dynamic=False,
        fullgraph=True,
        compile_gdn2_prologue=True,
        patch_1x1_channels_last=False,
    )
    if skip_loss_compile:
        model = res
        crit = ctx.criterion
    else:
        model, crit = res
    ctx.model = model
    ctx.criterion = crit
    rep = getattr(model, "_regional_compile_report", None)
    ctx.meta["regional_compile"] = (
        {"regions": list(rep.compiled_regions), "gdn2_prologues": rep.compiled_gdn2_prologues}
        if rep is not None
        else {}
    )


def _apply_trunk_cudagraph(ctx: SpeedupContext) -> None:
    from gb300_speedup_lab.compile_stem.trunk_cudagraph import patch_trunk_cudagraph

    info = patch_trunk_cudagraph(ctx.model, num_warmup_iters=2, max_cached_stages=1)
    ctx.meta["trunk_cudagraph"] = info


_STAGE_HOOKS: dict[str, dict[str, Callable[[SpeedupContext], None]]] = {
    "pre_fp8": {
        "preset_2h4g2a": _apply_preset_2h4g2a,
        "preset_sprint_2h2g4a": _apply_preset_sprint_2h2g4a,
        "preset_sprint_2h4g2a": _apply_preset_sprint_2h4g2a,
        "rmsnorm2d_stem_decoder": _apply_rmsnorm2d_stem_decoder,
        "gaa_flat_concat": _apply_gaa_flat_concat,
        "sprint_vos": _apply_sprint_vos,
        "asymkv_fa3d": _apply_asymkv_fa3d,
        "native_asym_kv": _apply_native_asym_kv,
        "pixelshuffle4x": _apply_pixelshuffle4x,
        "two_tap_decoder": _apply_two_tap_decoder,
        "fused_gn_gelu": _apply_fused_gn_gelu,
        "stem_decoder_wave5": _apply_stem_decoder_wave5,
        "gen9_decoder_2tap_ic2_fast": _apply_gen9_decoder_2tap_ic2_fast,
    },
    "fp8": {
        # Canonical order: fused_relu2 -> nvfp4_mlp (sets _skip_fused_norm2_mxfp8) -> fused_rmsnorm_qkv -> nvfp4_fused_rmsnorm -> fa3d_fused_prep -> asymkv_fused_mxfp8 -> nvfp4_fused_relu2_wave6 -> gen9_{mxfp8_v2,q1_v2_hybrid} -> cudnn_fp8_sdpa -> fa3d_fused_fp8_sdpa -> triton_fp8_fa
        "fused_relu2_mxfp8": _apply_fused_relu2_mxfp8,
        "nvfp4_mlp": _apply_nvfp4_mlp,
        "nvfp4_mlp_m10k": _apply_nvfp4_mlp_m10k,
        "fused_rmsnorm_qkv_mxfp8": _apply_fused_rmsnorm_qkv_mxfp8,
        "nvfp4_fused_rmsnorm": _apply_nvfp4_fused_rmsnorm,
        "fa3d_fused_prep": _apply_fa3d_fused_prep,
        "asymkv_fused_mxfp8": _apply_asymkv_fused_mxfp8,
        "nvfp4_fused_relu2_wave6": _apply_nvfp4_fused_relu2_wave6,
        "gen9_mxfp8_v2": _apply_gen9_mxfp8_v2,
        "gen9_q1_v2_hybrid": _apply_gen9_q1_v2_hybrid,
        "cudnn_fp8_sdpa": _apply_cudnn_fp8_sdpa,
        "fa3d_fused_fp8_sdpa": _apply_fa3d_fused_fp8_sdpa,
        "triton_fp8_fa": _apply_triton_fp8_fa,
    },
    "post_fp8_pre_partition": {
        "gdn2_fast": _apply_gdn2_fast,
        "gdn2_core_wave6": _apply_gdn2_core_wave6,
        "corr_hyena_fast": _apply_corr_hyena_fast,
        "mfbank_corr_q2_wave7": _apply_mfbank_corr_q2_wave7,
        "hyena_wave3": _apply_hyena_wave3,
        "hyena_q3_wave7": _apply_hyena_q3_wave7,
        "hyena_640_wave10": _apply_hyena_640_wave10,
        "s17_stem_gdn2_640_fast": _apply_s17_stem_gdn2_640_fast,
        "s18_corr_loss_640_fast": _apply_s18_corr_loss_640_fast,
        "s19_2tap_vosloss_fast": _apply_s19_2tap_vosloss_fast,
        "gluon_nvfp4_hyena_sm103": _apply_gluon_nvfp4_hyena_sm103,
        "gluon_nvfp4_fp8_hpre_opt2": _apply_gluon_nvfp4_fp8_hpre_opt2,
        "wave7_l2_crossblock": _apply_wave7_l2_crossblock,
        "wave7_q1_nvfp4_qkv": _apply_wave7_q1_nvfp4_qkv,
    },
    "post_partition_pre_opt": {
        "channels_last_1x1": _apply_channels_last_1x1,
    },
    "post_opt_pre_compile": {
        # Canonical ordering: replace aux_opt -> M3 dual-stream CG -> Wave-2 opt -> attach fused clip_scale -> EMA/SWA -> loss
        "unified_aux_conv_normuon": _apply_unified_aux_conv_normuon,
        "dual_stream_cg_opt": _apply_dual_stream_cg_opt,
        "opt_wave2": _apply_opt_wave2,
        "opt_wave3_syrk_ns": _apply_opt_wave3_syrk_ns,
        "opt_wave3_syrk_ns_fp8": _apply_opt_wave3_syrk_ns_fp8,
        "opt_wave4_okls_tma_syrk": _apply_opt_wave4_okls_tma_syrk,
        "opt_wave5_gen9_okls": _apply_opt_wave5_gen9_okls,
        "fused_zclip": _apply_fused_zclip,
        "opt_wave6_fused_step": _apply_opt_wave6_fused_step,
        "ema_k4": _apply_ema_k4,
        "batched_sharded_ema": _apply_batched_sharded_ema,
        "late_tail_swa": _apply_late_tail_swa,
        "fused_vos_loss_v2": _apply_fused_vos_loss_v2,
    },
    "compile": {
        "regional_compile": _apply_regional_compile,
        "mfbank_corr_q2_wave7": _apply_mfbank_corr_q2_wave7_compile,
        "vos_loss_wave3": _apply_vos_loss_wave3,
        "vos_loss_q4_wave7": _apply_vos_loss_q4_wave7,
        "trunk_cudagraph": _apply_trunk_cudagraph,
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
