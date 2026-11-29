#!/usr/bin/env python3
"""Track 2 W3A — Controlled `180s` Iso-Time Dual-Val + Long-Horizon `T=16` `reappear_J` Showdown for `CorrYaad-ETTT`.

Executes the 3 controlled iso-time arms requested in `#155` uniformly accelerated by S7 Pure
Lossless (`gb300_speedup_lab` + `compile_yaad_inner_steps(fullgraph=True)`), keeping original
`GroupNorm` intact (`#143`), with zero checkpoints saved on `/home`:

  1. `yaad_arm1_ctrl_t8`: `corryaad_ettt_2048_l8` on exact `arm0_ctrl` recipe (`sqrtWSD(0.22,
     min=0.02)`, `384²(40%)->512²(60%) T=8`, `attn_wd=0.015`, `aux_lr=9e-4`, paired EMA+SWA,
     `R7-3A` visibility teacher forcing `0.70->0` over first `25%`) — direct 1:1 arch showdown
     vs `corrgdn2_v2_2048_l8` `arm0_ctrl`!
  2. `yaad_arm2_w1_asymkv`: `corryaad_ettt_2048_l8` (original `GroupNorm` intact!) + ALL proven
     W1 winners (`#143`: `AsymKV-FA3D` + `cosWSD(0.30, min=0.00)` + `attn_wd=0.008 / aux_lr=1.35e-3`
     + Guarded 3-stage `256²(15%)->384²(30%)->512²(55%) T=8` ProgRes + paired EMA+SWA).
  3. `yaad_arm3_synth_t16_stage3`: `corryaad_ettt_2048_l8` + `AsymKV-FA3D` + W1 winners +
     Stage-3 `Synthetic-T16` double-occlusion -> reappearance -> distractor-crossing curriculum
     (`r7_4stage_15_25_45_15_t16`: `256²(15%)->384²(25%)->512² T=8(45%)->512² T=16(15%)`, `mbs=4`,
     `G6` OKLS flush at `T=8->T=16` & Step-90% BF16 cooldown) — directly measuring `SA-V` &
     `LVOS_v2` `reappear_J` lift!

Every arm evaluates on BOTH:
  - Full `1,883`-clip Dual-Val (`Primary 598` + `Custom 1,285` / `26` domains; `Raw + Occ@0.50 +
    HMM-Bayes` across `live` + all EMA/SWA shadows), AND
  - Native `T=16` Long-Horizon `reappear_J` Stress Evaluator (`evaluate_long_horizon_t16` on
    `SA-V / LVOS_v2 / DAVIS17`: `gap1_reappear_J`, `gap2_reappear_J`, `reappear_first_frame_J`,
    `crossing_JF`, `absent_empty_acc`, `per_dataset_reappear_J_*`)!

Examples:
    # 0-GPU compliance, leakage, & MXFP8 geometry audit:
    "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/run_yaad_ablation.py --dry-run

    # Single iso-time arm (one arm per gpu_lock.sh hold!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/run_yaad_ablation.py \
      --arm yaad_arm1_ctrl_t8 --budget-s 180 \
      --out gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm1_ctrl_t8.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from gb300_frontier_archs.miras_yaad_ettt import (
    audit_yaad_param_routing,
    build_corryaad_training_stack,
    compile_yaad_inner_steps,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_cudagraph import (
    clear_corryaad_graphs,
    get_corryaad_cudagraph_stats,
    patch_corryaad_cudagraph,
)
from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import (
    patch_hyena_wave3,
    patch_vos_loss_v2_wave3,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    HorizonStage,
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
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    compute_lr_scale,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)


# =============================================================================
# 1. Declarative 3-Arm `CorrYaad-ETTT` Showdown Registry (`#155`)
# =============================================================================


_TWO_STAGE_40_60_T8 = HorizonCurriculum(
    name="two_stage_40_60_t8",
    stages=(
        HorizonStage(384, 8, 0.40, mbs=4, use_synth_t16=False),
        HorizonStage(512, 8, 0.60, mbs=4, use_synth_t16=False),
    ),
)

_THREE_STAGE_SAFE_T8 = HorizonCurriculum(
    name="three_stage_safe_t8",
    stages=(
        HorizonStage(256, 8, 0.15, mbs=4, use_synth_t16=False),
        HorizonStage(384, 8, 0.30, mbs=4, use_synth_t16=False),
        HorizonStage(512, 8, 0.55, mbs=4, use_synth_t16=False),
    ),
)


@dataclass(frozen=True)
class YaadAblationArm:
    """Declarative specification for one `corryaad_ettt_2048_l8` iso-time showdown arm."""

    name: str
    description: str
    curriculum: HorizonCurriculum
    schedule_name: str = "sqrt_wsd_22"
    averager_mode: str = "paired"
    use_asymkv_fa3d: bool = False
    use_rmsnorm2d_stem_decoder: bool = False  # LOCKED False per #143 bisect (keep GroupNorm!)
    use_s8_yaad_cg: bool = False
    use_s9_fused_gn_asymkv: bool = False
    attn_lr: float = 0.030
    attn_wd: float = 0.015
    aux_lr: float = 0.0009
    embed_wd: float = 0.020
    mlp_lr: float = 0.00105
    mlp_wd: float = 0.043
    aux_conv_lr: float = 0.001
    aux_conv_wd: float = 0.030
    aux_corr_lr_scale: float = 1.5
    nesterov_alpha: float = 0.5
    yaad_vis_tf_frac: float = 0.25
    yaad_vis_tf_alpha_max: float = 0.70


YAAD_ABLATION_ARMS: dict[str, YaadAblationArm] = {
    "yaad_arm1_ctrl_t8": YaadAblationArm(
        name="yaad_arm1_ctrl_t8",
        description=(
            "1:1 arch control vs corrgdn2_v2 arm0_ctrl: corryaad_ettt_2048_l8 (GroupNorm intact) + "
            "sqrtWSD(0.22, min=0.02) + 384^2(40%)->512^2(60%) T=8 + attn_wd=0.015 / aux_lr=9e-4 + "
            "R7-3A vis TF (0.70->0 @ 25%) + paired EMA/SWA"
        ),
        curriculum=_TWO_STAGE_40_60_T8,
        schedule_name="sqrt_wsd_22",
        averager_mode="paired",
        use_asymkv_fa3d=False,
        attn_wd=0.015,
        aux_lr=0.0009,
    ),
    "yaad_arm2_w1_asymkv": YaadAblationArm(
        name="yaad_arm2_w1_asymkv",
        description=(
            "Proven W1 winner stack on corryaad_ettt_2048_l8 (GroupNorm intact): AsymKV-FA3D + "
            "cosWSD(0.30, min=0.00) + attn_wd=0.008 / aux_lr=1.35e-3 + Guarded 3-stage "
            "256^2(15%)->384^2(30%)->512^2(55%) T=8 + R7-3A vis TF + paired EMA/SWA"
        ),
        curriculum=_THREE_STAGE_SAFE_T8,
        schedule_name="cos_wsd_30_d2z",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        attn_wd=0.008,
        aux_lr=0.00135,
    ),
    "yaad_arm3_synth_t16_stage3": YaadAblationArm(
        name="yaad_arm3_synth_t16_stage3",
        description=(
            "Long-horizon Stage-3 Synthetic-T16 on corryaad_ettt_2048_l8 (GroupNorm intact): "
            "AsymKV-FA3D + cosWSD(0.30, min=0.00) + attn_wd=0.008 / aux_lr=1.35e-3 + "
            "r7_4stage_15_25_45_15_t16 (256^2->384^2->512^2 T=8 -> 512^2 T=16 double-occ/reappear/"
            "crossing) + G6 OKLS flush + R7-3A vis TF + paired EMA/SWA"
        ),
        curriculum=HORIZON_PRESETS["r7_4stage_15_25_45_15_t16"],
        schedule_name="cos_wsd_30_d2z",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        attn_wd=0.008,
        aux_lr=0.00135,
    ),
    "yaad_arm4_cg_w1_asymkv": YaadAblationArm(
        name="yaad_arm4_cg_w1_asymkv",
        description=(
            "S8 + YaadCUDAGraph apples-to-apples T=8 champion on corryaad_ettt_2048_l8 (GroupNorm intact): "
            "S8 (hyena_wave3 + vos_loss_wave3 + YaadCUDAGraph 8/8 blocks) + AsymKV(min_hw=24) + "
            "cosWSD(0.30, min=0.00) + attn_wd=0.008 / aux_lr=1.35e-3 + 256^2->384^2->512^2 T=8 + "
            "R7-3A vis TF + paired EMA/SWA"
        ),
        curriculum=_THREE_STAGE_SAFE_T8,
        schedule_name="cos_wsd_30_d2z",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        use_s8_yaad_cg=True,
        attn_wd=0.008,
        aux_lr=0.00135,
    ),
    "yaad_arm5_cg_fwd_interleave_t16": YaadAblationArm(
        name="yaad_arm5_cg_fwd_interleave_t16",
        description=(
            "S8 + YaadCUDAGraph + Forward-Interleaved Stage-3 Synthetic-T16 (#178/#198) on corryaad_ettt_2048_l8 "
            "(GroupNorm intact): S8 + YaadCUDAGraph (max_cached_stages=2 in Stage 3) + AsymKV(min_hw=24) + "
            "cosWSD(0.30, min=0.00) + r7_4stage_15_25_45_15_fwd_interleave50 (50% native forward T=8 / "
            "50% Synthetic-T16 p_clean_long=0.15, zero late 0.95 OKLS flush) + R7-3A vis TF + paired EMA/SWA"
        ),
        curriculum=HORIZON_PRESETS["r7_4stage_15_25_45_15_fwd_interleave50"],
        schedule_name="cos_wsd_30_d2z",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        use_s8_yaad_cg=True,
        attn_wd=0.008,
        aux_lr=0.00135,
    ),
    "yaad_arm6_s9_fused_asymkv_gn": YaadAblationArm(
        name="yaad_arm6_s9_fused_asymkv_gn",
        description=(
            "Capstone S9 + YaadCUDAGraph + P1-K6 Lossless GroupNorm + FusedAsymKV(min_hw=24) on "
            "corryaad_ettt_2048_l8 (original GroupNorm intact, 0 RMSNorm2D): S8 + P1-K6 fused_gn_gelu + "
            "asymkv_fused_mxfp8(min_hw=24) + YaadCUDAGraph + cosWSD(0.30, min=0.00) + attn_wd=0.008 / "
            "aux_lr=1.35e-3 + 256^2->384^2->512^2 T=8 + R7-3A vis TF + paired EMA/SWA"
        ),
        curriculum=_THREE_STAGE_SAFE_T8,
        schedule_name="cos_wsd_30_d2z",
        averager_mode="paired",
        use_asymkv_fa3d=True,
        use_s8_yaad_cg=True,
        use_s9_fused_gn_asymkv=True,
        attn_wd=0.008,
        aux_lr=0.00135,
    ),
}


# =============================================================================
# 2. Prefetcher & Stack Builder Helpers
# =============================================================================


def _build_train_prefetcher(
    train_manifest: str | Path,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
    augment: bool = True,
) -> Any:
    from second_opt.vos.data import AsyncVOSBatchPrefetcher, DistributedVOSLoader, VOSMemmapDataset

    ds = VOSMemmapDataset(Path(train_manifest), verify_sha256=False)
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


def _guard_asymkv_min_grid_hw(raw_model: torch.nn.Module, *, min_hw: int = 24) -> int:
    """Prevent `AsymKV-FA3D` from pooling `256^2` (`16x16`) down to `8x8` (`#166` SA-V guard!).

    Keeps `Hp < min_hw` or `Wp < min_hw` (e.g. Stage-1 `256^2` `16x16`) on dense `FlashAttention3D`
    (`16x16` K/V), while activating full `AsymKV-FA3D` at `384^2` (`24x24 -> 12x12` K/V) and
    `512^2` (`32x32 -> 16x16` K/V) — preserving uniform `v0_resid` shapes across all 4 `A` blocks!
    """
    import types

    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D

    guarded = 0
    for mod in raw_model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, AsymKVFlashAttention3D):
            orig_fwd = orig.forward

            def _guarded_fwd(
                self_m: Any,
                x: torch.Tensor,
                *,
                grid_thw: tuple[int, int, int] | None = None,
                _orig: Any = orig_fwd,
                _min_hw: int = int(min_hw),
                **kw: Any,
            ) -> Any:
                thw = (
                    (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
                    if x.ndim == 5
                    else grid_thw
                )
                if thw is not None and (int(thw[1]) < _min_hw or int(thw[2]) < _min_hw):
                    return FlashAttention3D.forward(self_m, x, grid_thw=grid_thw, **kw)
                return _orig(x, grid_thw=grid_thw, **kw)

            orig.forward = types.MethodType(_guarded_fwd, orig)  # type: ignore[method-assign]
            guarded += 1
    return guarded


def _build_yaad_arm_stack(
    arm: YaadAblationArm,
    *,
    total_steps: int,
    device: torch.device,
    seed: int,
    use_s7_lossless: bool = True,
    fp8_enabled: bool = True,
) -> dict[str, Any]:
    sched = SCHEDULE_PRESETS[arm.schedule_name]
    arm.curriculum.validate_with_schedule(sched)
    geom = arm.curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
    progres_name = (
        "two_stage_40_60" if arm.curriculum.stages[0].img_size >= 384 else "three_stage_safe"
    )
    stack = build_corryaad_training_stack(
        total_steps=int(total_steps),
        batch_size=4,
        t_len=8,
        device=device,
        seed=int(seed),
        use_s7_lossless=bool(use_s7_lossless),
        use_rmsnorm2d_stem_decoder=bool(arm.use_rmsnorm2d_stem_decoder),
        use_asymkv_fa3d=bool(arm.use_asymkv_fa3d),
        fp8_enabled=bool(fp8_enabled),
        channels_last_2d=True,
        attn_lr=float(arm.attn_lr),
        attn_wd=float(arm.attn_wd),
        aux_lr=float(arm.aux_lr),
        embed_wd=float(arm.embed_wd),
        mlp_lr=float(arm.mlp_lr),
        mlp_wd=float(arm.mlp_wd),
        aux_conv_lr=float(arm.aux_conv_lr),
        aux_conv_wd=float(arm.aux_conv_wd),
        aux_corr_lr_scale=float(arm.aux_corr_lr_scale),
        nesterov_alpha=float(arm.nesterov_alpha),
        schedule_name=arm.schedule_name,
        progres_name=progres_name,
        averager_mode=arm.averager_mode,
        hyena_backend="triton",
        grad_checkpoint=False,
        compile_regions=(not arm.use_s9_fused_gn_asymkv),
    )
    if arm.use_s9_fused_gn_asymkv:
        gn_rep = patch_fused_groupnorm_stem_decoder(stack["raw_model"])
        asym_rep = patch_asymkv_fused_mxfp8(stack["raw_model"], min_hw=24, fuse_norm2=True)
        stack["asymkv_min24_guarded"] = int(asym_rep.get("mixers_patched", 0))
        assert int(gn_rep.patched_groupnorms) > 0, f"Expected fused_gn_gelu to patch GroupNorms, got {gn_rep}"
        stack["s9_info"] = {
            "fused_gn_gelu": asdict(gn_rep),
            "asymkv_fused_mxfp8": dict(asym_rep),
        }
        # Strict invariant: original nn.GroupNorm intact, ZERO RMSNorm2D!
        n_gn = sum(1 for m in stack["raw_model"].modules() if isinstance(m, torch.nn.GroupNorm))
        n_rms2d = sum(
            1 for m in stack["raw_model"].modules() if type(m).__name__ == "RMSNorm2D"
        )
        assert n_gn > 0 and n_rms2d == 0, f"GroupNorm invariant violated: n_gn={n_gn}, n_rms2d={n_rms2d}"
        stack["s9_info"]["n_groupnorm"] = n_gn
        stack["s9_info"]["n_rmsnorm2d"] = n_rms2d
    elif arm.use_asymkv_fa3d:
        stack["asymkv_min24_guarded"] = _guard_asymkv_min_grid_hw(stack["raw_model"], min_hw=24)
        stack["s9_info"] = None
    else:
        stack["asymkv_min24_guarded"] = 0
        stack["s9_info"] = None

    if arm.use_s8_yaad_cg:
        stack["hyena_wave3_patched"] = patch_hyena_wave3(stack["raw_model"])
        stack["criterion"] = patch_vos_loss_v2_wave3(
            stack["criterion"],
            lovasz_mode="hist_exact",
            use_cudagraph=True,
            max_graph_entries=2,
            device=device,
        )
        if arm.use_s9_fused_gn_asymkv:
            stack["model"], stack["criterion"] = apply_regional_compile(
                stack["raw_model"],
                stack["criterion"],
                mode="default",
                dynamic=False,
                fullgraph=True,
                compile_gdn2_prologue=False,
                patch_1x1_channels_last=False,
            )
            compile_yaad_inner_steps(stack["raw_model"], mode="default", fullgraph=True)
        stack["yaad_cg_info"] = patch_corryaad_cudagraph(
            stack["raw_model"],
            num_warmup_iters=2,
            max_cached_stages=1,
            checkpoint_yaad_blocks=False,
        )
    else:
        stack["hyena_wave3_patched"] = 0
        stack["yaad_cg_info"] = None
    stack["curriculum"] = arm.curriculum
    stack["horizon_geometry"] = geom
    # Extra defense-in-depth post-compile routing verification
    stack["yaad_routing"] = audit_yaad_param_routing(stack["optimizer"], stack["raw_model"])
    return stack


# =============================================================================
# 3. Iso-Time Calibration, Training Loop, Dual-Val, & Long-Horizon T=16 Eval
# =============================================================================


def run_yaad_arm(
    arm_name: str,
    *,
    steps: int | None = None,
    budget_s: float | None = None,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Run one controlled `CorrYaad-ETTT` iso-time arm + Full Dual-Val + Long-Horizon `T=16` Eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if arm_name not in YAAD_ABLATION_ARMS:
        raise ValueError(f"Unknown arm {arm_name!r}; choices={sorted(YAAD_ABLATION_ARMS)}")
    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    arm = YAAD_ABLATION_ARMS[arm_name]
    curriculum = arm.curriculum
    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Exact Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[int, int], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = _build_yaad_arm_stack(arm, total_steps=100, device=device, seed=seed)
        pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed + 777)
        adapter = SyntheticT16BatchAdapter(pref, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            accepts_corr_aux = "corr_aux_dict" in inspect.signature(probe["criterion"].forward).parameters
            has_step_async = hasattr(probe["optimizer"], "step_async")
            calib_ms = {}
            seen_keys: set[tuple[int, int]] = set()
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                times: list[float] = []
                for it in range(9):  # 4 warmup (incl. compile) + 5 timed steady steps
                    batch, meta = adapter.next_stage_batch(
                        st,
                        return_metadata=True,
                        force_synth=(True if st.use_synth_t16 else None),
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= 4:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"],
                        batch,
                        return_aux=True,
                        progress=0.0,
                        meta=meta,
                        yaad_vis_tf_frac=arm.yaad_vis_tf_frac,
                        yaad_vis_tf_alpha_max=arm.yaad_vis_tf_alpha_max,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra: dict[str, Any] = {}
                        if accepts_corr_aux and corr_aux:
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
                    loss.backward()
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    probe["averagers"].update(it + 1)
                    if it >= 4:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                calib_ms[key] = round(statistics.median(times), 3) if times else 200.0
        finally:
            pref.close()
            if arm.use_s8_yaad_cg:
                clear_corryaad_graphs(probe["raw_model"])
            del probe
            torch.cuda.empty_cache()
            gc.collect()

        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s), calib_ms, curriculum
        )

    # ---- Phase 2: Clean Seeded Training Run ----
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()
    stack = _build_yaad_arm_stack(arm, total_steps=total_steps, device=device, seed=seed)
    pref = _build_train_prefetcher(train_manifest, batch_size=4, device=device, seed=seed)
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    sched = stack["schedule"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    cd_steps_done = 0
    horizon_switches = 0
    stage3_t8_steps = 0
    stage3_t16_steps = 0
    prev_progress: float | None = None
    losses: list[float] = []
    stage_ms: dict[str, list[float]] = {}
    compiles_before_cd: int | None = None
    compiles_after_cd: int | None = None

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            # In interleaved Stage 3 (50% forward T=8 / 50% Synthetic-T16), hold BOTH T=8 & T=16
            # CUDA graph stages simultaneously (max_cached_stages=2 -> 0 graph thrashing!)
            if (
                arm.use_s8_yaad_cg
                and cur_st.use_synth_t16
                and 0.0 < float(cur_st.synth_interleave_prob) < 1.0
                and hasattr(raw_model, "_yaad_cg_mgr")
                and raw_model._yaad_cg_mgr.max_cached_stages < 2
            ):
                raw_model._yaad_cg_mgr.max_cached_stages = 2
            aug_p = curriculum.stage_aug_params(
                progress, R6_STAR_BASE_AUG, aug_cooldown_frac=sched.aug_cooldown_frac
            )
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if hasattr(pref, "set_aug_probs"):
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

            # G6 Guardrail: flush OKLS curvature at BOTH T=8->T=16 AND Step-90% MXFP8->BF16!
            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1
            if (not in_bf16_cooldown) and step >= cooldown_start:
                compiles_before_cd = dynamo_compile_count()
                set_cooldown_bf16(raw_model, enabled=False, optimizer=optimizer, flush_okls=True)
                if arm.use_s8_yaad_cg:
                    # Free all FP8 stage graphs immediately before capturing BF16 cooldown graphs!
                    clear_corryaad_graphs(raw_model)
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
            batch_t = int(batch.frames.shape[1])
            if cur_st.use_synth_t16:
                if batch_t == 8:
                    stage3_t8_steps += 1
                else:
                    stage3_t16_steps += 1
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(
                raw_model,
                batch,
                return_aux=True,
                progress=progress,
                meta=meta,
                yaad_vis_tf_frac=arm.yaad_vis_tf_frac,
                yaad_vis_tf_alpha_max=arm.yaad_vis_tf_alpha_max,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra = {}
                if accepts_corr_aux and corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                    extra["corr_aux_weight"] = float(sc["corr_aux_weight"])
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

            if in_bf16_cooldown:
                cd_steps_done += 1
                # Snapshot after 2 cooldown steps (covers BOTH T=8 & T=16 in interleaved Stage 3!)
                if cd_steps_done <= 2:
                    compiles_after_cd = dynamo_compile_count()

            skey = f"{cur_st.img_size}_T{batch_t}"
            stage_ms.setdefault(skey, []).append(float(ev0.elapsed_time(ev1)))
            losses.append(float(loss.detach().item()))
    finally:
        pref.close()

    train_s = time.perf_counter() - t_train0
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    cooldown_recompiles = (
        int(compiles_after_cd - compiles_before_cd)
        if (compiles_before_cd is not None and compiles_after_cd is not None)
        else 0
    )
    cg_stats_train = (
        {
            k: v
            for k, v in get_corryaad_cudagraph_stats(raw_model).items()
            if k != "stage_keys"
        }
        if arm.use_s8_yaad_cg
        else None
    )

    # ---- Phase 3: Full Dual-Val (`Primary 598` + `Custom 1,285`) + Long-Horizon `T=16` Eval ----
    dual_val_res = None
    t16_eval_res = None
    if not skip_val:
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

        # Native T=16 Long-Horizon Stress Eval (`SA-V / LVOS_v2 / DAVIS17` reappear_J & crossing_JF)
        t16_pri_split = (
            pri_split
            if t16_val_batch_size == val_batch_size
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

    cg_stats_after_val = (
        {
            k: v
            for k, v in get_corryaad_cudagraph_stats(raw_model).items()
            if k != "stage_keys"
        }
        if arm.use_s8_yaad_cg
        else None
    )
    if cg_stats_train is not None and cg_stats_after_val is not None:
        assert cg_stats_after_val["total_captures"] == cg_stats_train["total_captures"], (
            f"Eval triggered unexpected YaadCUDAGraph captures: {cg_stats_train} -> {cg_stats_after_val}"
        )
        assert cg_stats_after_val["total_replays"] == cg_stats_train["total_replays"], (
            f"Eval triggered unexpected YaadCUDAGraph replays: {cg_stats_train} -> {cg_stats_after_val}"
        )
        assert cg_stats_after_val["total_stage_evictions"] == cg_stats_train["total_stage_evictions"], (
            f"Eval triggered unexpected YaadCUDAGraph evictions: {cg_stats_train} -> {cg_stats_after_val}"
        )
        clear_corryaad_graphs(raw_model)

    return {
        "arm": arm.name,
        "description": arm.description,
        "model_name": "corryaad_ettt_2048_l8",
        "curriculum": curriculum.name,
        "schedule": arm.schedule_name,
        "use_asymkv_fa3d": arm.use_asymkv_fa3d,
        "use_rmsnorm2d_stem_decoder": arm.use_rmsnorm2d_stem_decoder,
        "use_s8_yaad_cg": arm.use_s8_yaad_cg,
        "use_s9_fused_gn_asymkv": arm.use_s9_fused_gn_asymkv,
        "s9_info": stack["s9_info"],
        "total_steps": total_steps,
        "train_s": round(train_s, 3),
        "wall_s": round(time.perf_counter() - t_wall0, 3),
        "peak_vram_gib": round(peak_gib, 3),
        "horizon_switches": horizon_switches,
        "stage3_t8_steps": stage3_t8_steps,
        "stage3_t16_steps": stage3_t16_steps,
        "cooldown_recompiles": cooldown_recompiles,
        "yaad_cg_stats": cg_stats_train,
        "fp8_info": stack["fp8_info"],
        "compliance": stack["compliance"],
        "yaad_routing": stack["yaad_routing"],
        "opt_hyperparams": stack["opt_hyperparams"],
        "zero_leakage": leak_report["zero_leakage_verified"],
        "calib_ms": {f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None,
        "blended_calib_ms": blended_calib_ms,
        "stage_steps": {k: len(v) for k, v in stage_ms.items() if v},
        "stage_median_ms": {k: round(statistics.median(v), 3) for k, v in stage_ms.items() if v},
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _dry_run() -> None:
    print("=== Track 2 W3A CorrYaad-ETTT Showdown Dry-Run Audit (0 GPU) ===")
    tr_p = Path(DEFAULT_TRAIN_MANIFEST)
    pri_p = Path(DEFAULT_PRIMARY_VAL_MANIFEST)
    cust_p = Path(DEFAULT_CUSTOM_VAL_MANIFEST)
    if tr_p.exists() and pri_p.exists() and cust_p.exists():
        rep = verify_zero_eval_leakage(tr_p, [pri_p, cust_p], raise_on_leak=True)
        print(
            f"[Leakage Audit] PASS: train={rep['train_clips']} clips ({rep['train_recordings']} recs), "
            f"total_leaks={rep['total_leaks']}"
        )
    for name, arm in YAAD_ABLATION_ARMS.items():
        assert arm.use_rmsnorm2d_stem_decoder is False, "GroupNorm MUST stay intact per #143!"
        sched = SCHEDULE_PRESETS[arm.schedule_name]
        arm.curriculum.validate_with_schedule(sched)
        geom = arm.curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)
        stages_s = " -> ".join(
            f"{r['img_size']}²(T={r['t_len']}, {int(round(r['frac']*100))}%, M={r['M_total']})"
            for r in geom
        )
        print(
            f"  [Arm] {name:32s} | s8_cg={str(arm.use_s8_yaad_cg):5s} | s9={str(arm.use_s9_fused_gn_asymkv):5s} | "
            f"asymkv={str(arm.use_asymkv_fa3d):5s} | {arm.schedule_name:15s} | wd={arm.attn_wd:.3f} aux_lr={arm.aux_lr:.5f} | {stages_s} [MXFP8 OK]"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 2 W3A CorrYaad-ETTT Iso-Time Dual-Val + T=16 Showdown")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arm", type=str, default="yaad_arm1_ctrl_t8", choices=sorted(YAAD_ABLATION_ARMS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.dry_run:
        _dry_run()
        return

    res = run_yaad_arm(
        args.arm,
        steps=args.steps,
        budget_s=(None if args.steps is not None else args.budget_s),
        seed=args.seed,
        val_batch_size=args.val_batch_size,
        t16_val_batch_size=args.t16_val_batch_size,
        val_max_batches=args.val_max_batches,
        skip_val=args.skip_val,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")


if __name__ == "__main__":
    main()
