"""Gen 9B `g9b_6` Exact 1-Variable Precision Gate for `e4f7ebb` Gluon Option-2 FP8 `h_pos` Save.

Matches committed `c56de53` (`g9_arm9b_chimera_s18_gluon_v2_iso1390`, `1,390` steps, `seed=42`,
`44.77%` Pri `Eval-v3 MS640+B4.2` / `45.22%` Pri `Eval-v3 B4.3` / `136.89 ms` `512_T8` /
`186.98 ms` `512_T16` / `74.974 GiB` peak VRAM) 1-for-1 across architecture, recipe, optimizer
(including committed `f05faa1` `FusedGPUZClip`), `S17`, `S18`, `79a303c` Gluon v2, `B1` aug,
`g9a_6` (`blocks[5]` GDN2 Freeze + `StrideAdaptiveSAMURAIMotionGate` + `CausalObjDistQ8Triton`),
`HexaPowerEMASWA gen9_cd10`, `empty_logit_cooldown_floor=None`, and Step-90% BF16 cooldown.

Strictly 1 variable differs vs `c56de53`:
  - `patch_trunk_gluon_opt2_fp8_hpre(raw_model, save_hpre_fp8=True)` (`e4f7ebb`) attached directly
    on top of `patch_trunk_gluon_sm103` (`79a303c`) — replacing BF16 `h_pre` activation saves in
    `NVFP4-MLP` with 1-byte delayed-scale `float8_e4m3fn` `h_pos = max(h_pre, 0)` (`40.0 KiB` FWD
    `opt2_relu2_triton_128` + `56.0 KiB` BWD `opt2_dh_fp8_dtma56k`, `0` spills, `SMEM <= 56 KiB`).

Zero edits to committed/peer files; zero `/home` checkpoints (scratch strictly inside
`/dev/shm/gb300_tmp/g9_arm10_gluon_opt2_precision_gate` cleaned in `try/finally`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import json
import math
from pathlib import Path
import shutil
import statistics
import time
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    snapshot_dynamic_caches,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import clear_cudnn_fp8_sdpa_cache
from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import unpatch_trunk_gen9_q1_v2
from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import (
    DEFAULT_HEADROOM_HPOS,
    _gluon_opt2_apply_norm2_mlp_pair,
    clear_gluon_opt2_caches,
    get_gluon_opt2_compiled_kernels,
    is_gluon_opt2_sm103_available,
    patch_trunk_gluon_opt2_fp8_hpre,
    set_gluon_opt2_enabled,
    unpatch_trunk_gluon_opt2_fp8_hpre,
)
from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import (
    _gluon_apply_norm2_mlp_pair,
    clear_gluon_caches,
    unpatch_trunk_gluon_sm103,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    unpatch_vos_loss_gen9_v2,
)
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import unpatch_vos_loss_q4_wave7
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
    unpatch_gen9_decoder_2tap_ic2_fast,
)
from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
    unpatch_ptr_distractor_mfbank_wave8,
)
from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import unpatch_s17_stem_gdn2_640_fast
from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
    reset_s18_compiled_kernels,
    unpatch_s18_corr_loss_640_fast,
)

from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    _check_ddp_grad_stride_parity,
    _cleanup_gen8a_runtime,
    _count_trunk_cudagraph_wrappers,
    _to_jsonable,
)
from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    compute_horizon_law_shrinkage,
    measure_optimizer_group_weight_rms,
)
from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    patch_siren_640_coord_step,
    unpatch_siren_640_coord_step,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import (
    evaluate_gen9_eval_v3_manifest,
)
from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    EvalV3B43Config,
    evaluate_eval_v3_b43_manifest,
)
from gb300_frontier_archs.gen9_frontier.eval_v35_t16_causal_memory import (
    EvalV35T16Config,
    evaluate_eval_v35_t16_comparator,
)
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import unpatch_g9a6_runtime_hooks
from gb300_frontier_archs.gen9_frontier.g9_arm9_chimera_s18_gluon_v2_unhold_runner import (
    ARM8_BASELINE_512_T8_MS,
    ARM8_BASELINE_512_T16_MS,
    ARM8_BASELINE_PRI_B42_JF,
    ARM8_BASELINE_PRI_B43_JF,
    ARM8_BASELINE_V35_ARM2_JF,
    ARM8_EXPECTED_POST_MID_GDN2_IDX,
    ARM8_EXPECTED_Q1V2_ACTIVE_BLOCKS,
    _audit_all_speed_registries as _audit_arm9_speed_registries,
    _audit_compiled_kernel_registry,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
    build_g9_arm9_unhold_stack,
    get_g9_arm9_unhold_spec,
)
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    compute_b1_cooldown_probs,
    unpatch_prefetcher_b1_aug,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
)
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON,
    DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON,
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
    Gen9LossV2ArmSpec,
    HexaAveragerAdapter,
    _apply_gen9_cooldown_bf16,
    _apply_gen9_staged_loss_weights,
    _build_r14_prefetcher,
    _compute_optional_q8_loss,
    _extract_focus_metrics,
    _extract_g9a6_learned_scalars,
    _next_stage_batch_upsample_safe,
    _reset_gen9_trunk_rings,
    build_b1_config_for_spec,
    build_comparison_vs_anchor,
    compute_stationary_r14_aug_params,
    resolve_arm_curriculum,
    validate_arm_curriculum_with_schedule,
)
from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    analyze_schedule_integrals,
    compute_lr_scale,
)

G9_ARM10_OPT2_NAME = "g9_arm10_gluon_opt2_precision_gate"
G9_ARM10_OPT2_SHORT = "g9_arm10_gluon_opt2"

# Exact `c56de53` (`g9_arm9b_chimera_s18_gluon_v2_iso1390`) iso-1390 baseline anchors
ARM9B_ISO1390_STEPS: int = 1390
ARM9B_BASELINE_512_T8_MS: float = 136.889
ARM9B_BASELINE_512_T16_MS: float = 186.977
ARM9B_BASELINE_PEAK_VRAM_GIB: float = 74.974
ARM9B_BASELINE_PRI_B42_JF: float = 0.447658
ARM9B_BASELINE_PRI_B43_JF: float = 0.452237
ARM9B_BASELINE_CUST_B43_JF: float = 0.678304
ARM9B_BASELINE_T16_TTA_JF: float = 0.439483
ARM9B_BASELINE_V35_ARM2_JF: float = 0.450508
ARM9B_BASELINE_V35_ARM3_REAPP_J: float = 0.288749
ARM9_SMOKE_PEAK_VRAM_GIB: float = 62.716

DEFAULT_G9_ARM9B_ANCHOR_JSON = (
    Path(__file__).resolve().parent / "results" / "g9_arm9b_chimera_s18_gluon_v2_iso1390.json"
)
DEFAULT_G9_ARM10_OPT2_TMP_ROOT = "/dev/shm/gb300_tmp/g9_arm10_gluon_opt2_precision_gate"
DEFAULT_G9_ARM10_OPT2_OUT_JSON = (
    Path(__file__).resolve().parent / "results" / "g9_arm10_gluon_opt2_precision_gate_iso1390.json"
)

OPT2_REQUIRED_KERNEL_TAGS: tuple[str, ...] = (
    "opt2_relu2_triton_128",
    "opt2_dh_fp8_dtma56k",
)
SPEED_REGISTRY_SMEM_LIMITS_KIB: dict[str, float] = {
    "s17": 99.0,
    "s18": 99.0,
    "gluon_v2": 128.0,
    "gluon_opt2": 56.5,
}


def get_g9_arm10_opt2_spec() -> Gen9LossV2ArmSpec:
    """Return 1:1 exact `Arm 8` / `Arm 9b` spec locked with zero recipe/arch confounders."""
    return replace(
        get_g9_arm9_unhold_spec(),
        name=G9_ARM10_OPT2_NAME,
        short=G9_ARM10_OPT2_SHORT,
        description=(
            "Gen 9B (`g9b_6` / `#779`) Exact 1-Variable Iso-1390 Precision Gate for `e4f7ebb` "
            "Gluon Option-2 FP8 E4M3 `max(h_pre, 0)` Save on exact `c56de53` (`Arm 8` + `S17` + "
            "`S18` + `79a303c` Gluon v2 + committed `f05faa1` `FusedGPUZClip`, `empty_floor=None`, "
            "`48/48` Tier-1, `1.0000x` ZeRO-1, `16/16` orig GroupNorm, `0` CUDAGraphs)."
        ),
    )


def audit_arm10_speed_registries() -> dict[str, dict[str, Any]]:
    """Audit S17, S18, `79a303c` Gluon v2, and `e4f7ebb` Gluon Option-2 kernel registries."""
    audits = _audit_arm9_speed_registries()
    audits["gluon_opt2"] = _audit_compiled_kernel_registry(get_gluon_opt2_compiled_kernels())
    return audits


def _unwrap_compiled_mod(mod: Any) -> Any:
    """Unwrap nested `torch.compile` `OptimizedModule` wrappers (`_orig_mod`) cleanly."""
    orig = mod
    while hasattr(orig, "_orig_mod"):
        orig = getattr(orig, "_orig_mod")
    return orig


def _count_nvfp4_mlp_active_blocks(raw_model: nn.Module) -> int:
    """Count trunk `VOSHybridBlock`s whose MLP currently satisfies NVFP4 activation guard at `512^2 B=4 T=8`."""
    probe_x = None
    for p in raw_model.parameters():
        probe_x = torch.empty((1, 2048), device=p.device, dtype=torch.bfloat16)
        break
    if probe_x is None:
        return 0
    active = 0
    for b_wrap in raw_model.blocks:  # type: ignore[attr-defined]
        blk = _unwrap_compiled_mod(b_wrap)
        if isinstance(blk, VOSHybridBlock) and _so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp(
            blk.norm2, blk.mlp, probe_x, M=32768
        ):
            active += 1
    return active


def _assert_speed_hw_audits_clean(audits: dict[str, dict[str, Any]], *, require_all_s18: bool = True) -> None:
    """Assert 0 spills, valid SMEM bounds, and expected active kernel tags across all 4 registries."""
    for reg, rep in audits.items():
        if int(rep["n_kernels"]) <= 0:
            raise AssertionError(f"Expected >0 compiled kernels in {reg}, got {rep}")
        if int(rep["max_spills"]) != 0:
            raise AssertionError(f"Register spill detected in {reg}: {rep}")
        limit_kib = float(SPEED_REGISTRY_SMEM_LIMITS_KIB[reg])
        if float(rep["max_smem_kib"]) > limit_kib:
            raise AssertionError(
                f"SMEM > {limit_kib:.1f} KiB in {reg}: {rep['max_smem_kib']} KiB"
            )

    s17_tags = set(audits["s17"]["kernel_tags"])
    if not any(t.startswith("s17_gn_") for t in s17_tags) or not any(
        t.startswith("s17_rfft1d_") for t in s17_tags
    ):
        raise AssertionError(f"Missing expected S17 GN/Hyena-640 tags: {sorted(s17_tags)}")

    s18_tags = set(audits["s18"]["kernel_tags"])
    if not any(t.startswith("s18_q3_") for t in s18_tags):
        raise AssertionError(f"Missing S18 Pillar 1 (Hyena pre-FFT) tags: {sorted(s18_tags)}")
    if not any(t.startswith("s18_bwd_warp_") for t in s18_tags):
        raise AssertionError(f"Missing S18 Pillar 2 (anchor bwd warp) tags: {sorted(s18_tags)}")
    if require_all_s18 and not any(t.startswith("s18_acv_") for t in s18_tags):
        raise AssertionError(f"Missing S18 Pillar 3 (AnchorCV2) tags: {sorted(s18_tags)}")

    g2_tags = set(audits["gluon_v2"]["kernel_tags"])
    for req_g2 in ("hnd_fft64_fwd", "hnd_fft64_bwd", "nv4_b3_tma40k", "rn_nv4_s2"):
        if req_g2 not in g2_tags:
            raise AssertionError(f"Missing expected Gluon v2 tag {req_g2!r}: {sorted(g2_tags)}")
    if "nv4_dtma72k" in g2_tags:
        raise AssertionError(
            f"Unexpected 79a303c nv4_dtma72k fallback (Option-2 should own MLP backward!): {sorted(g2_tags)}"
        )

    opt2_tags = set(audits["gluon_opt2"]["kernel_tags"])
    for req_opt2 in OPT2_REQUIRED_KERNEL_TAGS:
        if req_opt2 not in opt2_tags:
            raise AssertionError(f"Missing required Option-2 kernel tag {req_opt2!r}: {sorted(opt2_tags)}")


# =============================================================================
# 1. Exact 1-Variable Stack Builder (`c56de53` + `e4f7ebb` Option-2 FP8 `h_pos`)
# =============================================================================


def build_g9_arm10_opt2_stack(
    *,
    total_steps: int = ARM9B_ISO1390_STEPS,
    device: torch.device | str = "cuda",
    seed: int = 42,
    compile_regions: bool = True,
    headroom_hpos: float = DEFAULT_HEADROOM_HPOS,
) -> dict[str, Any]:
    """Build exact `c56de53` stack + strictly 1 extra layer (`patch_trunk_gluon_opt2_fp8_hpre`)."""
    dev = torch.device(device)
    stack: dict[str, Any] | None = None
    try:
        stack = build_g9_arm9_unhold_stack(
            total_steps=total_steps,
            device=dev,
            seed=seed,
            compile_regions=compile_regions,
        )
        raw_model: nn.Module = stack["raw_model"]
        pre_param_ids = [id(p) for p in raw_model.parameters()]

        opt2_rep = patch_trunk_gluon_opt2_fp8_hpre(
            raw_model,
            save_hpre_fp8=True,
            headroom_hpos=float(headroom_hpos),
        )
        if int(opt2_rep.get("blocks_patched", 0)) != 8:
            raise RuntimeError(
                f"{G9_ARM10_OPT2_NAME}: expected 8 Option-2 blocks patched, got {opt2_rep}"
            )

        # Verify strict stacking order: Option-2 -> 79a303c Gluon v2 -> inner trunk on all 8 blocks!
        for idx, b_wrap in enumerate(raw_model.blocks):  # type: ignore[attr-defined]
            blk = _unwrap_compiled_mod(b_wrap)
            if not getattr(blk, "_gluon_opt2_blk_patched", False):
                raise RuntimeError(f"{G9_ARM10_OPT2_NAME}: blocks[{idx}] missing _gluon_opt2_blk_patched")
            if getattr(blk._apply_norm2_mlp_pair, "__func__", None) is not _gluon_opt2_apply_norm2_mlp_pair:
                raise RuntimeError(f"{G9_ARM10_OPT2_NAME}: blocks[{idx}] _apply_norm2_mlp_pair not Option-2")
            inner = getattr(blk, "_orig_gluon_opt2_apply_norm2_mlp_pair", None)
            if getattr(inner, "__func__", None) is not _gluon_apply_norm2_mlp_pair:
                raise RuntimeError(
                    f"{G9_ARM10_OPT2_NAME}: blocks[{idx}] Option-2 does not wrap 79a303c Gluon v2 ({inner})"
                )

        if [id(p) for p in raw_model.parameters()] != pre_param_ids:
            raise RuntimeError(f"{G9_ARM10_OPT2_NAME}: Option-2 patch mutated nn.Parameter identities!")
        if _count_trunk_cudagraph_wrappers(raw_model) != 0:
            raise RuntimeError(f"{G9_ARM10_OPT2_NAME}: unexpected trunk CUDAGraph wrapper present!")

        spec = get_g9_arm10_opt2_spec()
        stack["spec"] = spec
        stack["stack_info"]["use_gluon_opt2_fp8_hpre"] = True
        stack["stack_info"]["gluon_opt2_fp8_hpre"] = _to_jsonable(opt2_rep)
        stack["stack_info"]["gluon_opt2_headroom_hpos"] = float(headroom_hpos)
        stack["stack_info"]["gluon_opt2_available"] = bool(
            is_gluon_opt2_sm103_available(dev if dev.type == "cuda" else None)
        )
        return stack
    except Exception:
        if stack is not None and "raw_model" in stack:
            try:
                unpatch_trunk_gluon_opt2_fp8_hpre(stack["raw_model"])
                unpatch_s18_corr_loss_640_fast(stack["raw_model"], restore_module_hooks=True)
            except Exception:
                pass
        raise


# =============================================================================
# 2. Zero-GPU Dry-Run Readiness Audit (1:1 Parity + Exact Reverse Unpatch)
# =============================================================================


def run_g9_arm10_opt2_dry_run_audit(*, seed: int = 42) -> dict[str, Any]:
    """Zero-GPU CPU readiness audit verifying 1-var lock, stacking order, and clean reverse unpatch."""
    spec = get_g9_arm10_opt2_spec()
    arm8_spec = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    arm9_spec = get_g9_arm9_unhold_spec()

    d10 = asdict(spec)
    d8 = asdict(arm8_spec)
    d9 = asdict(arm9_spec)
    diff_vs_arm8 = {k: (d8[k], d10[k]) for k in d8 if d8[k] != d10[k]}
    diff_vs_arm9 = {k: (d9[k], d10[k]) for k in d9 if d9[k] != d10[k]}
    allowed_meta = {"name", "short", "description"}
    if set(diff_vs_arm8.keys()) != allowed_meta:
        raise AssertionError(f"Spec drift vs Arm 8: {diff_vs_arm8}")
    if set(diff_vs_arm9.keys()) != allowed_meta:
        raise AssertionError(f"Spec drift vs Arm 9: {diff_vs_arm9}")

    stack: dict[str, Any] | None = None
    try:
        stack = build_g9_arm10_opt2_stack(
            total_steps=ARM9B_ISO1390_STEPS,
            device="cpu",
            seed=seed,
            compile_regions=False,
        )
        raw_model = stack["raw_model"]

        # Verify toggle API without unpatching
        toggled_off = int(set_gluon_opt2_enabled(raw_model, False))
        toggled_on = int(set_gluon_opt2_enabled(raw_model, True))
        if toggled_off != 8 or toggled_on != 8:
            raise AssertionError(f"Expected set_gluon_opt2_enabled toggle=8/8, got {toggled_off}/{toggled_on}")

        # Verify exact reverse unpatch round-trip (Option-2 -> Gluon v2 -> S18 -> S17 -> Q1-v2 -> inner)
        opt2_un = unpatch_trunk_gluon_opt2_fp8_hpre(raw_model)
        if int(opt2_un.get("blocks_unpatched", 0)) != 8:
            raise AssertionError(f"Expected 8 Option-2 blocks unpatched, got {opt2_un}")
        for idx, b_wrap in enumerate(raw_model.blocks):  # type: ignore[attr-defined]
            blk = _unwrap_compiled_mod(b_wrap)
            if getattr(blk._apply_norm2_mlp_pair, "__func__", None) is not _gluon_apply_norm2_mlp_pair:
                raise AssertionError(
                    f"After Option-2 unpatch, blocks[{idx}] did not cleanly restore 79a303c Gluon v2!"
                )
        gluon_un = unpatch_trunk_gluon_sm103(raw_model)
        s18_un = unpatch_s18_corr_loss_640_fast(raw_model, restore_module_hooks=True)
        s17_un = unpatch_s17_stem_gdn2_640_fast(raw_model)
        q1_un = unpatch_trunk_gen9_q1_v2(raw_model)
        dec_un = unpatch_gen9_decoder_2tap_ic2_fast(raw_model)
        ptr_un = unpatch_ptr_distractor_mfbank_wave8(raw_model)
        g9a6_un = unpatch_g9a6_runtime_hooks(raw_model)

        if int(gluon_un.get("blocks_unpatched", 0)) != 8 or int(gluon_un.get("hyena_unpatched", 0)) != 2:
            raise AssertionError(f"Unexpected Gluon v2 unpatch report: {gluon_un}")
        if int(s18_un) != 4:
            raise AssertionError(f"Unexpected S18 unpatch count: {s18_un}")
        if int(s17_un) != 34:
            raise AssertionError(f"Unexpected S17 unpatch count: {s17_un}")

        return _to_jsonable(
            {
                "mode": "dry_run_audit",
                "arm": G9_ARM10_OPT2_NAME,
                "spec_exact_1to1_arm8": True,
                "spec_exact_1to1_arm9": True,
                "compliance": stack["compliance"],
                "norm_counts": stack["norm_counts"],
                "stack_info": stack["stack_info"],
                "opt2_toggle_off_on": [toggled_off, toggled_on],
                "reverse_unpatch_roundtrip": {
                    "gluon_opt2": opt2_un,
                    "gluon_v2": gluon_un,
                    "s18": int(s18_un),
                    "s17": int(s17_un),
                    "q1_v2": _to_jsonable(q1_un),
                    "s16_decoder": _to_jsonable(dec_un),
                    "ptr_bank": _to_jsonable(ptr_un),
                    "g9a6_hooks": _to_jsonable(g9a6_un),
                },
                "ready": True,
            }
        )
    finally:
        if stack is not None and "raw_model" in stack:
            unpatch_s18_corr_loss_640_fast(stack["raw_model"], restore_module_hooks=True)
        del stack
        gc.collect()


# =============================================================================
# 3. Fast Live GB300 GPU Smoke (`<55s`: 4 Registries + VRAM + Cooldown + B1 + Eval)
# =============================================================================


def run_g9_arm10_opt2_gpu_smoke(*, seed: int = 42) -> dict[str, Any]:
    """Run live GB300 smoke verifying Option-2 kernels, 0 spills, VRAM drop, cooldown, & 0 recompiles."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm10_opt2_spec()
    dev = torch.device("cuda")
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    clear_gluon_caches()
    clear_gluon_opt2_caches()
    reset_s18_compiled_kernels()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    stack: dict[str, Any] | None = None
    eval_crit = None
    try:
        stack = build_g9_arm10_opt2_stack(
            total_steps=100,
            device=dev,
            seed=seed,
            compile_regions=True,
        )
        model = stack["model"]
        raw_model = stack["raw_model"]
        crit: VOSLossGen9V2 = stack["criterion"]
        opt = stack["optimizer"]
        zclip = stack["zclip"]
        averagers: HexaAveragerAdapter = stack["averagers"]
        has_step_async = hasattr(opt, "step_async")

        model.train()
        set_lr_scale(opt, 1.0)
        all_finite = True
        q8_aux_seen = False
        ddp_grad_stride_mismatches: list[Any] = []
        checked_g9a6_params = 0

        def _one_step(
            step_idx: int,
            progress: float,
            sz: int,
            t_len: int,
            *,
            include_dist: bool = True,
            check_strides: bool = False,
        ) -> float:
            nonlocal all_finite, q8_aux_seen, ddp_grad_stride_mismatches, checked_g9a6_params
            bs = 4
            frames = torch.randn((bs, t_len, 3, sz, sz), device=dev, dtype=torch.bfloat16)
            pm = torch.zeros((bs, 1, sz, sz), device=dev, dtype=torch.float32)
            pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
            tgt = pm.unsqueeze(1).expand(bs, t_len, 1, sz, sz).contiguous()
            dist = None
            if include_dist:
                dist = torch.zeros_like(tgt)
                dist[:, :, :, sz // 2 : (3 * sz) // 4, sz // 2 : (3 * sz) // 4] = 1.0
            vfm = torch.ones((bs, t_len), device=dev, dtype=torch.float32)
            sw = torch.ones((bs,), device=dev, dtype=torch.float32)

            apply_annealed_loss_scalars(crit.base_criterion, progress)
            cur_lw = _apply_gen9_staged_loss_weights(crit, spec, progress, sz)

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(frames, pm, return_aux=True)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tgt)
                extra: dict[str, Any] = {"distractor_mask": dist}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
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
                l_q8, _, q8_ok = _compute_optional_q8_loss(
                    spec=spec,
                    out=out,
                    target_masks=tgt,
                    distractor_mask=dist,
                    valid_frame_mask=vfm,
                    ignore_pixel_mask=None,
                    cur_ldist_w=cur_lw["ldist_w"],
                    return_metrics=False,
                )
                if l_q8 is not None:
                    loss = loss + l_q8
                    q8_aux_seen = q8_aux_seen or q8_ok
            loss.backward()
            if check_strides:
                ddp_grad_stride_mismatches = _check_ddp_grad_stride_parity(raw_model)
                cnt = 0
                for pname, p in raw_model.named_parameters():
                    if any(
                        tok in pname
                        for tok in ("obj_dist_q8", "gdn_freeze_gate", "motion_gate", "blocks.5.mixer")
                    ):
                        if p.grad is None or not torch.isfinite(p.grad).all():
                            raise RuntimeError(f"Missing or non-finite grad on {pname}")
                        cnt += 1
                checked_g9a6_params = cnt
            zclip.clip(raw_model.parameters())
            if has_step_async:
                opt.step_async()
            else:
                opt.step()
            averagers.update(step_idx, progress=progress)
            ev1.record()
            ev1.synchronize()
            lf = float(loss.detach().item())
            if not math.isfinite(lf):
                all_finite = False
            return float(ev0.elapsed_time(ev1))

        # 1. Sweep all 4 curriculum stages (`256_T8`, `384_T8`, `512_T8`, `512_T16`)
        step_ms: dict[str, float] = {}
        step_c = 1
        for sz, t_len, prog in ((256, 8, 0.05), (384, 8, 0.25), (512, 8, 0.55), (512, 16, 0.70)):
            _reset_gen9_trunk_rings(raw_model)
            n_it = 5 if (sz == 512 and t_len == 8) else 3
            last_ms = 0.0
            for it in range(n_it):
                last_ms = _one_step(
                    step_c,
                    prog,
                    sz,
                    t_len,
                    include_dist=(it != 1),
                    check_strides=(sz == 512 and t_len == 8 and it == 0),
                )
                step_c += 1
            step_ms[f"{sz}_T{t_len}"] = round(last_ms, 3)

        # 2. Verify 0 steady interleave recompiles (`512_T8 <-> 512_T16`)
        c_before_interleave = dynamo_compile_count()
        _one_step(step_c, 0.86, 512, 8)
        step_c += 1
        _one_step(step_c, 0.88, 512, 16)
        step_c += 1
        interleave_recompiles = int(dynamo_compile_count() - c_before_interleave)

        # 3. Verify Step-90% BF16 cooldown cleanly disables Option-2 NVFP4 MLP with 0 recompiles!
        opt2_active_pre_cd = _count_nvfp4_mlp_active_blocks(raw_model)
        assert opt2_active_pre_cd == 7, f"Expected 7 active NVFP4-MLP blocks pre-CD, got {opt2_active_pre_cd}"
        c_before_cd = dynamo_compile_count()
        cd_info = _apply_gen9_cooldown_bf16(raw_model, opt)
        opt2_active_post_cd = _count_nvfp4_mlp_active_blocks(raw_model)
        assert opt2_active_post_cd == 0, f"Expected 0 active NVFP4-MLP blocks post-CD, got {opt2_active_post_cd}"
        _one_step(step_c, 0.91, 512, 8)
        step_c += 1
        _one_step(step_c, 0.96, 512, 8)
        step_c += 1
        cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

        # 4. Verify HexaPowerEMASWA active tags + 0.0 exact restore diff
        active_tags = averagers.active_tags()
        live_snap = [p.detach().clone() for p in raw_model.parameters()]
        with averagers.swap_in_tag(averagers.blend_tag) as swapped:
            assert swapped is True
        max_restore_diff = max(
            float((p.detach() - orig).abs().max().item()) for p, orig in zip(raw_model.parameters(), live_snap)
        )
        del live_snap

        # 5. Odd-aspect + `640^2` eval_eager_guard + `B4.3` + `Eval-v3.5 T=16` smoke
        eval_crit = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(crit)).to(dev)
        _cleanup_gen8a_runtime(crit, clear_fp8_sdpa=True)
        c_before_eval = dynamo_compile_count()
        cache_before_eval, _ = snapshot_dynamic_caches(raw_model)
        raw_model.eval()
        patch_siren_640_coord_step(raw_model)
        try:
            with torch.no_grad(), eval_eager_guard(raw_model):
                for h_e, w_e in ((384, 512), (512, 384), (640, 640)):
                    fr = torch.randn((2, 4, 3, h_e, w_e), device=dev, dtype=torch.bfloat16)
                    pm = torch.zeros((2, 1, h_e, w_e), device=dev, dtype=torch.float32)
                    pm[:, :, 64:160, 64:160] = 1.0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        eo = raw_model(fr, pm, return_aux=False)
                        el, _ = eval_crit(eo["mask_logits"], pm.unsqueeze(1).expand(2, 4, 1, h_e, w_e))
                    assert torch.isfinite(eo["mask_logits"]).all() and torch.isfinite(el)

            b43_smoke = evaluate_eval_v3_b43_manifest(
                raw_model,
                DEFAULT_PRIMARY_VAL_MANIFEST,
                mode="production",
                device=dev,
                batch_size=4,
                max_batches=1,
                use_ms640=True,
                use_s2l=True,
            )
            assert math.isfinite(float(b43_smoke["eval_v3_b43_hmm_v2_jf"]))
            assert int(b43_smoke["eval_recompiles"]) == 0 and int(b43_smoke["cache_delta"]) == 0
        finally:
            unpatch_siren_640_coord_step(raw_model)

        v35_smoke = evaluate_eval_v35_t16_comparator(
            raw_model,
            val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
            val_batch_size=4,
            max_batches=1,
            synth_config="default_r7",
            target_t=16,
            seed=2026,
            device=dev,
        )
        assert math.isfinite(float(v35_smoke["arms"]["arm2_t16_e2a_b42_b43"]["jf"]))
        assert int(v35_smoke["eval_recompiles"]) == 0 and int(v35_smoke["cache_delta"]) == 0

        eval_recompiles = int(dynamo_compile_count() - c_before_eval)
        cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
        eval_cache_delta = int(cache_after_eval - cache_before_eval)
        g9a6_state_boxes_clean = bool(
            getattr(raw_model, "_gen9_q8_state_box", {}).get("q_state") is None
            and getattr(raw_model, "_g9a6_freeze_state_box", {}).get("occ_logit_mid") is None
        )

        # 6. Real-manifest `B1` prefetcher smoke (0 recompiles)
        b1_cfg = build_b1_config_for_spec(spec)
        assert b1_cfg is not None
        b1_pref = _build_r14_prefetcher(
            DEFAULT_TRAIN_MANIFEST,
            batch_size=4,
            device=dev,
            seed=seed,
            augment=True,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
            use_b1_longstride_aug=True,
            b1_cfg=b1_cfg,
            compile_gpu_aug=True,
        )
        try:
            b0 = b1_pref.next_batch()
            assert b0.frames.shape[-2:] == (512, 512) and torch.isfinite(b0.frames).all()
            c_b1_start = dynamo_compile_count()
            for prog_probe in (0.05, 0.55, 0.95):
                ap = compute_stationary_r14_aug_params(
                    stack["curriculum"],
                    prog_probe,
                    base_aug=GEN8B_BASE_AUG,
                    scale_jitter_prob=spec.scale_jitter_prob,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                )
                bp = compute_b1_cooldown_probs(
                    prog_probe,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                    mode=spec.b1_mode,
                    peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                )
                b1_pref.set_aug_probs(
                    occ_aug_prob=float(ap["occ_aug_prob"]),
                    copy_paste_prob=float(ap["copy_paste_prob"]),
                    tiny_zoom_prob=float(ap["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(ap["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(ap["aniso_ar_prob"]),
                    anchor_swap_prob=float(ap["anchor_swap_prob"]),
                    temporal_stride_prob=0.0,
                    prompt_jitter_prob=float(ap["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(ap["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(ap["prompt_part_drop_prob"]),
                    scale_jitter_prob=float(ap["scale_jitter_prob"]),
                    b1_longstride_prob=float(bp["b1_longstride_prob"]),
                    b1_occ_prob=float(bp["b1_occ_prob"]),
                    b1_dist_paste_prob=float(bp["b1_dist_paste_prob"]),
                )
                bb = b1_pref.next_batch()
                assert torch.isfinite(bb.frames).all() and torch.isfinite(bb.target_masks).all()
            b1_pref_recompiles = int(dynamo_compile_count() - c_b1_start)
            assert bool(unpatch_prefetcher_b1_aug(b1_pref))
        finally:
            b1_pref.close()

        # 7. Audit ALL 4 kernel registries (`s17`, `s18`, `gluon_v2`, `gluon_opt2`)
        speed_hw_audits = audit_arm10_speed_registries()
        _assert_speed_hw_audits_clean(speed_hw_audits, require_all_s18=True)
        peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

        assert all_finite, "Non-finite loss in smoke!"
        assert q8_aux_seen, "Q8 aux loss never active in smoke!"
        assert not ddp_grad_stride_mismatches, f"DDP grad stride mismatch: {ddp_grad_stride_mismatches}"
        assert checked_g9a6_params >= 10, f"Too few checked g9a_6 params: {checked_g9a6_params}"
        assert interleave_recompiles == 0, f"Interleave recompile: {interleave_recompiles}"
        assert cooldown_recompiles == 0, f"Cooldown recompile: {cooldown_recompiles}"
        assert eval_recompiles == 0 and eval_cache_delta == 0
        assert b1_pref_recompiles == 0, f"B1 prefetcher recompile: {b1_pref_recompiles}"
        assert max_restore_diff == 0.0, f"Non-zero Hexa restore diff: {max_restore_diff}"
        assert g9a6_state_boxes_clean, "g9a_6 state boxes leaked after eval!"

        return _to_jsonable(
            {
                "mode": "gpu_smoke",
                "arm": G9_ARM10_OPT2_NAME,
                "all_finite": all_finite,
                "step_ms": step_ms,
                "peak_vram_gib": peak_vram_gib,
                "smoke_vram_delta_vs_arm9_gib": round(peak_vram_gib - ARM9_SMOKE_PEAK_VRAM_GIB, 3),
                "opt2_active_blocks_pre_post_cd": [opt2_active_pre_cd, opt2_active_post_cd],
                "speed_hw_audits": speed_hw_audits,
                "compliance": stack["compliance"],
                "norm_counts": stack["norm_counts"],
                "cooldown_info": cd_info,
                "checked_g9a6_params": checked_g9a6_params,
                "g9a6_state_boxes_clean": g9a6_state_boxes_clean,
                "interleave_recompiles": interleave_recompiles,
                "cooldown_recompiles": cooldown_recompiles,
                "eval_recompiles": eval_recompiles,
                "eval_cache_delta": eval_cache_delta,
                "b1_pref_recompiles": b1_pref_recompiles,
                "hexa_active_tags": active_tags,
                "hexa_max_restore_diff": max_restore_diff,
                "ddp_grad_stride_mismatches": ddp_grad_stride_mismatches,
            }
        )
    finally:
        if stack is not None and "raw_model" in stack:
            unpatch_trunk_gluon_opt2_fp8_hpre(stack["raw_model"])
            unpatch_s18_corr_loss_640_fast(stack["raw_model"], restore_module_hooks=True)
        clear_gluon_opt2_caches()
        clear_gluon_caches()
        torch.cuda.synchronize(dev)
        del stack, eval_crit
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)


# =============================================================================
# 4. Exact Iso-1390 Precision Gate Runner (`c56de53` + `e4f7ebb` Option-2)
# =============================================================================


def run_g9_arm10_opt2_precision_gate(
    *,
    steps: int = ARM9B_ISO1390_STEPS,
    seed: int = 42,
    headroom_hpos: float = DEFAULT_HEADROOM_HPOS,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    tmp_dir: str | Path | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Run controlled iso-1390 GB300 1-variable precision gate for `e4f7ebb` Gluon Option-2."""
    tmp_root = Path(tmp_dir) if tmp_dir is not None else Path(DEFAULT_G9_ARM10_OPT2_TMP_ROOT)
    _ensure_clean_shm_tmp(tmp_root)
    try:
        return _run_g9_arm10_opt2_precision_gate_impl(
            steps=max(4, int(steps)),
            seed=int(seed),
            headroom_hpos=float(headroom_hpos),
            train_manifest=train_manifest,
            primary_val_manifest=primary_val_manifest,
            custom_val_manifest=custom_val_manifest,
            val_batch_size=val_batch_size,
            t16_val_batch_size=t16_val_batch_size,
            val_max_batches=val_max_batches,
            augment=augment,
            skip_val=skip_val,
        )
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def _run_g9_arm10_opt2_precision_gate_impl(
    *,
    steps: int,
    seed: int,
    headroom_hpos: float,
    train_manifest: str | Path,
    primary_val_manifest: str | Path,
    custom_val_manifest: str | Path,
    val_batch_size: int,
    t16_val_batch_size: int,
    val_max_batches: int | None,
    augment: bool,
    skip_val: bool,
) -> dict[str, Any]:
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    spec = get_g9_arm10_opt2_spec()
    b1_cfg = build_b1_config_for_spec(spec)
    device = torch.device("cuda")
    curriculum: HorizonCurriculum = resolve_arm_curriculum(spec.curriculum_name)
    sched = SCHEDULE_PRESETS[spec.schedule_name]
    validate_arm_curriculum_with_schedule(curriculum, sched)

    leak_report = verify_zero_eval_leakage(
        train_manifest, [primary_val_manifest, custom_val_manifest], raise_on_leak=True
    )

    total_steps = int(steps)
    torch._dynamo.reset()
    clear_cudnn_fp8_sdpa_cache()
    clear_gluon_caches()
    clear_gluon_opt2_caches()
    reset_s18_compiled_kernels()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack: dict[str, Any] | None = None
    eval_criterion = None
    try:
        stack = build_g9_arm10_opt2_stack(
            total_steps=total_steps,
            device=device,
            seed=seed,
            compile_regions=True,
            headroom_hpos=headroom_hpos,
        )
        model = stack["model"]
        raw_model = stack["raw_model"]
        criterion: VOSLossGen9V2 = stack["criterion"]
        optimizer = stack["optimizer"]
        zclip = stack["zclip"]
        averagers: HexaAveragerAdapter = stack["averagers"]
        has_step_async = hasattr(optimizer, "step_async")

        pref = _build_r14_prefetcher(
            train_manifest,
            batch_size=4,
            device=device,
            seed=seed,
            augment=augment,
            load_siblings=spec.load_siblings,
            scale_jitter_prob=spec.scale_jitter_prob,
            scale_jitter_range=spec.scale_jitter_range,
            zoom_out_mean_pad=spec.zoom_out_mean_pad,
            use_b1_longstride_aug=True,
            b1_cfg=b1_cfg,
            compile_gpu_aug=True,
        )
        b1_patch_report = getattr(pref, "_b1_patch_report", None)
        adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

        bf16_cooldown_start = (
            total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
            if sched.fp8_cooldown_frac > 0.0
            else total_steps + 1
        )
        mid_step = max(1, total_steps // 2)
        in_bf16_cooldown = False
        c_before_bf16_cd = 0
        bf16_cooldown_recompiles = 0
        cooldown_info: dict[str, int] | None = None
        opt2_active_pre_cd = _count_nvfp4_mlp_active_blocks(raw_model)
        opt2_active_post_cd: int | None = None

        horizon_switches = 0
        ring_reset_events: list[dict[str, int]] = []
        synth_t16_steps = 0
        stage3_native_t8_steps = 0
        ldist_active_steps = 0
        q8_active_steps = 0
        prev_progress: float | None = None
        prev_img_size: int | None = None

        stage_step_ms: dict[str, list[float]] = {}
        stage_steady_recompiles: dict[str, int] = {}
        stage_seen_steps: dict[str, int] = {}
        stage_lock_compile: dict[str, int] = {}
        losses: list[float] = []
        loss_spike_count = 0
        zclip_clipped_gpu = torch.zeros((), device=device, dtype=torch.int64)
        b1_dist_nonempty_gpu = torch.zeros((), device=device, dtype=torch.int64)

        weight_rms_start = measure_optimizer_group_weight_rms(optimizer)
        weight_rms_mid: dict[str, float] | None = None
        weight_rms_pre_cd: dict[str, float] | None = None

        model.train()
        torch.cuda.synchronize(device)
        t_train0 = time.perf_counter()

        try:
            for step in range(1, total_steps + 1):
                progress = float(step - 1) / float(max(1, total_steps))
                set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
                apply_annealed_loss_scalars(criterion.base_criterion, progress)
                _, cur_st = curriculum.stage_for_progress(progress)
                cur_lw = _apply_gen9_staged_loss_weights(criterion, spec, progress, int(cur_st.img_size))
                cur_ldist_w = cur_lw["ldist_w"]

                if prev_img_size is not None and int(cur_st.img_size) != prev_img_size:
                    ring_reset_events.append(_reset_gen9_trunk_rings(raw_model))
                prev_img_size = int(cur_st.img_size)

                aug_p = compute_stationary_r14_aug_params(
                    curriculum,
                    progress,
                    base_aug=GEN8B_BASE_AUG,
                    scale_jitter_prob=spec.scale_jitter_prob,
                    aug_cooldown_frac=spec.aug_cooldown_frac,
                    aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                    base_empty_max_logit_weight=float(spec.base_empty_max_logit_weight),
                    empty_logit_cooldown_floor=spec.empty_logit_cooldown_floor,
                )
                if hasattr(criterion.base_criterion, "set_empty_max_logit_weight"):
                    criterion.base_criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
                if augment and hasattr(pref, "set_aug_probs"):
                    b1_p = compute_b1_cooldown_probs(
                        progress,
                        aug_cooldown_frac=spec.aug_cooldown_frac,
                        aug_cooldown_end_frac=spec.aug_cooldown_end_frac,
                        mode=spec.b1_mode,
                        peaks={"b1_longstride_prob": float(spec.b1_longstride_prob)},
                    )
                    pref.set_aug_probs(
                        occ_aug_prob=float(aug_p["occ_aug_prob"]),
                        copy_paste_prob=float(aug_p["copy_paste_prob"]),
                        tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                        tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                        aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                        anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                        temporal_stride_prob=0.0,
                        prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                        prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                        prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                        scale_jitter_prob=float(aug_p["scale_jitter_prob"]),
                        b1_longstride_prob=float(b1_p["b1_longstride_prob"]),
                        b1_occ_prob=float(b1_p["b1_occ_prob"]),
                        b1_dist_paste_prob=float(b1_p["b1_dist_paste_prob"]),
                    )

                if curriculum.is_horizon_transition(prev_progress, progress):
                    if hasattr(optimizer, "on_precision_switch"):
                        optimizer.on_precision_switch()
                    horizon_switches += 1

                if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                    weight_rms_pre_cd = measure_optimizer_group_weight_rms(optimizer)
                    c_before_bf16_cd = dynamo_compile_count()
                    cooldown_info = _apply_gen9_cooldown_bf16(raw_model, optimizer)
                    opt2_active_post_cd = _count_nvfp4_mlp_active_blocks(raw_model)
                    in_bf16_cooldown = True
                prev_progress = progress

                batch, meta = _next_stage_batch_upsample_safe(adapter, cur_st, return_metadata=True)
                if cur_st.use_synth_t16:
                    if meta is not None:
                        synth_t16_steps += 1
                    else:
                        stage3_native_t8_steps += 1

                dist_m = getattr(batch, "distractor_mask", None)
                if dist_m is not None:
                    b1_dist_nonempty_gpu += (dist_m > 0.5).any().to(torch.int64)
                if cur_ldist_w > 0.0 and dist_m is not None:
                    ldist_active_steps += 1

                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                ev0.record()
                optimizer.zero_grad(set_to_none=True)
                fwd_kw = build_model_forward_kwargs(
                    raw_model, batch, return_aux=True, progress=progress, meta=meta
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                    corr_aux = out.get("corr_aux")
                    if corr_aux:
                        corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                    extra: dict[str, Any] = {"distractor_mask": dist_m}
                    if corr_aux:
                        extra["corr_aux_dict"] = corr_aux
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
                    l_q8_t, _, q8_ok = _compute_optional_q8_loss(
                        spec=spec,
                        out=out,
                        target_masks=batch.target_masks,
                        distractor_mask=dist_m,
                        valid_frame_mask=batch.valid_frame_mask,
                        ignore_pixel_mask=batch.ignore_pixel_mask,
                        cur_ldist_w=cur_ldist_w,
                        return_metrics=False,
                    )
                    if l_q8_t is not None:
                        loss = loss + l_q8_t
                        if q8_ok:
                            q8_active_steps += 1
                loss.backward()
                zclip.clip(raw_model.parameters())
                zclip_clipped_gpu += (zclip.clip_scale.reshape(()) < 0.999999).to(torch.int64)
                if has_step_async:
                    optimizer.step_async()
                else:
                    optimizer.step()
                averagers.update(step, progress=progress)

                ev1.record()
                ev1.synchronize()
                step_ms = float(ev0.elapsed_time(ev1))
                t_cur = int(batch.frames.shape[1])
                skey = f"{cur_st.img_size}_T{t_cur}"
                loss_f = float(loss.detach().item())
                if not math.isfinite(loss_f):
                    raise RuntimeError(
                        f"Non-finite loss on {G9_ARM10_OPT2_NAME} at step {step} ({skey}): {loss_f}"
                    )
                if step > 30 and len(losses) >= 20:
                    ref_med = statistics.median(losses[-20:])
                    if loss_f > 2.0 * max(ref_med, 0.1):
                        loss_spike_count += 1
                losses.append(loss_f)
                if step == mid_step:
                    weight_rms_mid = measure_optimizer_group_weight_rms(optimizer)

                stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
                seen = stage_seen_steps[skey]
                if seen == 2:
                    stage_lock_compile[skey] = dynamo_compile_count()
                    stage_steady_recompiles.setdefault(skey, 0)
                elif seen > 2 and not in_bf16_cooldown:
                    if (not cur_st.use_synth_t16) or (t_cur == 16):
                        stage_steady_recompiles[skey] = max(
                            stage_steady_recompiles.get(skey, 0),
                            int(dynamo_compile_count() - stage_lock_compile[skey]),
                        )
                    if seen > 3:
                        stage_step_ms.setdefault(skey, []).append(step_ms)
        finally:
            pref.close()

        torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t_train0
        if in_bf16_cooldown:
            bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
        peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
        weight_rms_end = measure_optimizer_group_weight_rms(optimizer)
        zclip_clip_count = int(zclip_clipped_gpu.item())
        zclip_clip_frac_pct = round(100.0 * float(zclip_clip_count) / float(max(1, total_steps)), 3)
        b1_distractor_nonempty_steps = int(b1_dist_nonempty_gpu.item())
        g9a6_learned_scalars = _extract_g9a6_learned_scalars(raw_model)

        cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
        cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

        # Clean eval prep: pure BF16 + plain eager VOSLoss
        _apply_gen9_cooldown_bf16(raw_model, optimizer=None)
        eval_criterion = unpatch_vos_loss_q4_wave7(unpatch_vos_loss_gen9_v2(criterion)).to(device)
        _cleanup_gen8a_runtime(criterion, clear_fp8_sdpa=True)
        torch.cuda.empty_cache()

        # ---- Phase 3: Full Dual-Val + Eval-v3 + aa34197 B4.3 + T=16 + fe9cae3 Eval-v3.5 T=16 ----
        dual_val_res = None
        eval_v3_res = None
        eval_v3_b43_res = None
        t16_eval_res = None
        t16_tta_eval_res = None
        eval_v35_t16_res = None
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
                criterion=eval_criterion,
                averagers=averagers,
                primary_split=pri_split,
                custom_split=cust_split,
                device=device,
            )
            best_pri_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
            best_cust_tag = str(dual_val_res["headline"]["best_cust_raw_tag"])
            active_tags = set(averagers.active_tags())

            def _run_with_tag(tag: str, fn: Any) -> Any:
                if tag != "live" and tag in active_tags:
                    with averagers.swap_in_tag(tag) as swapped:
                        if swapped:
                            return fn()
                return fn()

            b43_cfg = EvalV3B43Config()
            patch_siren_640_coord_step(raw_model)
            try:
                eval_v3_res = {
                    "best_pri_tag": best_pri_tag,
                    "best_cust_tag": best_cust_tag,
                    "primary": _run_with_tag(
                        best_pri_tag,
                        lambda: evaluate_gen9_eval_v3_manifest(
                            raw_model,
                            primary_val_manifest,
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            eval_v3_conf_tta=True,
                            eval_v3_ms640_tta=True,
                            enable_roi_guard4=True,
                            enable_chunk1_cache_share=True,
                        ),
                    ),
                    "custom": _run_with_tag(
                        best_cust_tag,
                        lambda: evaluate_gen9_eval_v3_manifest(
                            raw_model,
                            custom_val_manifest,
                            device=device,
                            batch_size=val_batch_size,
                            max_batches=val_max_batches,
                            eval_v3_conf_tta=True,
                            eval_v3_ms640_tta=True,
                            enable_roi_guard4=True,
                            enable_chunk1_cache_share=True,
                        ),
                    ),
                }

                pri_b43_512 = _run_with_tag(
                    best_pri_tag,
                    lambda: evaluate_eval_v3_b43_manifest(
                        raw_model,
                        primary_val_manifest,
                        mode="production",
                        device=device,
                        batch_size=val_batch_size,
                        max_batches=val_max_batches,
                        use_ms640=False,
                        use_s2l=True,
                        cfg=b43_cfg,
                    ),
                )
                pri_b43_ms640 = _run_with_tag(
                    best_pri_tag,
                    lambda: evaluate_eval_v3_b43_manifest(
                        raw_model,
                        primary_val_manifest,
                        mode="production",
                        device=device,
                        batch_size=val_batch_size,
                        max_batches=val_max_batches,
                        use_ms640=True,
                        use_s2l=True,
                        cfg=b43_cfg,
                    ),
                )
                cust_b43_ms640 = _run_with_tag(
                    best_cust_tag,
                    lambda: evaluate_eval_v3_b43_manifest(
                        raw_model,
                        custom_val_manifest,
                        mode="production",
                        device=device,
                        batch_size=val_batch_size,
                        max_batches=val_max_batches,
                        use_ms640=True,
                        use_s2l=True,
                        cfg=b43_cfg,
                    ),
                )
                pri_v3_512_jf = float(
                    eval_v3_res["primary"]["eval_v3_heads"]["eval_v3_conf_tta_full_hmm_v2"]["jf"]
                )
                pri_v3_ms640_jf = float(
                    eval_v3_res["primary"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"]
                )
                cust_v3_ms640_jf = float(
                    eval_v3_res["custom"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"]
                )
                eval_v3_b43_res = {
                    "best_pri_tag": best_pri_tag,
                    "best_cust_tag": best_cust_tag,
                    "primary_512": pri_b43_512,
                    "primary_ms640": pri_b43_ms640,
                    "custom_ms640": cust_b43_ms640,
                    "deltas_vs_eval_v3_b42_pp": {
                        "primary_512_b43_vs_rz2": round(
                            100.0 * (float(pri_b43_512["eval_v3_b43_hmm_v2_jf"]) - pri_v3_512_jf), 4
                        ),
                        "primary_ms640_b43_vs_rz2": round(
                            100.0 * (float(pri_b43_ms640["eval_v3_b43_hmm_v2_jf"]) - pri_v3_ms640_jf), 4
                        ),
                        "custom_ms640_b43_vs_rz2": round(
                            100.0 * (float(cust_b43_ms640["eval_v3_b43_hmm_v2_jf"]) - cust_v3_ms640_jf), 4
                        ),
                    },
                }
            finally:
                unpatch_siren_640_coord_step(raw_model)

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
            t16_tta_eval_res = {}
            tta_wrap = HFlipTTAModelWrapper(raw_model)
            tta_wrap.eval()
            if best_pri_tag != "live" and best_pri_tag in active_tags:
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
                        t16_tta_eval_res[best_pri_tag] = evaluate_long_horizon_t16(
                            tta_wrap,
                            val_split=t16_pri_split,
                            synth_config="default_r7",
                            target_t=16,
                            seed=2026,
                            device=device,
                        )
            else:
                t16_tta_eval_res["live"] = evaluate_long_horizon_t16(
                    tta_wrap,
                    val_split=t16_pri_split,
                    synth_config="default_r7",
                    target_t=16,
                    seed=2026,
                    device=device,
                )
            del tta_wrap

            eval_v35_t16_res = {
                "best_pri_tag": best_pri_tag,
                "primary": _run_with_tag(
                    best_pri_tag,
                    lambda: evaluate_eval_v35_t16_comparator(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                        cfg=EvalV35T16Config(),
                    ),
                ),
            }

            eval_recompiles = int(dynamo_compile_count() - c_before_eval)
            cache_after_eval, _ = snapshot_dynamic_caches(raw_model)
            eval_cache_delta = int(cache_after_eval - cache_before_eval)

        wall_s = time.perf_counter() - t_wall0
        stage_medians = {k: round(statistics.median(v), 3) for k, v in stage_step_ms.items() if v}
        tiny_summary = _extract_tiny_object_summary(dual_val_res) if dual_val_res is not None else None
        speed_hw_audits = audit_arm10_speed_registries()

        # Explicit `g9b_6` Option-2 Precision Gate Decision Summary vs `c56de53` (`Arm 9b` iso-1390)
        opt2_gate_summary: dict[str, Any] | None = None
        if eval_v3_res is not None and eval_v3_b43_res is not None and eval_v35_t16_res is not None:
            cur_b42 = float(eval_v3_res["primary"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"])
            cur_b43 = float(eval_v3_b43_res["primary_ms640"]["eval_v3_b43_hmm_v2_jf"])
            cur_cust_b43 = float(eval_v3_b43_res["custom_ms640"]["eval_v3_b43_hmm_v2_jf"])
            cur_v35_arm2 = float(eval_v35_t16_res["primary"]["arms"]["arm2_t16_e2a_b42_b43"]["jf"])
            cur_v35_arm3_reapp = float(
                eval_v35_t16_res["primary"]["arms"]["arm3_t8win_e2a_b42_b43"]["reappear_J"]
            )
            cur_512_ms = stage_medians.get("512_T8")
            cur_t16_ms = stage_medians.get("512_T16")
            vram_delta_gib = round(peak_vram_gib - ARM9B_BASELINE_PEAK_VRAM_GIB, 3)

            all_zero_spills = all(int(v["max_spills"]) == 0 for v in speed_hw_audits.values())
            opt2_tags = set(speed_hw_audits["gluon_opt2"]["kernel_tags"])
            opt2_both_active = all(t in opt2_tags for t in OPT2_REQUIRED_KERNEL_TAGS)
            opt2_smem_ok = float(speed_hw_audits["gluon_opt2"]["max_smem_kib"]) <= 56.5
            zero_rc = (
                eval_recompiles == 0
                and eval_cache_delta == 0
                and bf16_cooldown_recompiles == 0
                and all(int(v) == 0 for v in stage_steady_recompiles.values())
            )
            delta_b42_arm9b = round(100.0 * (cur_b42 - ARM9B_BASELINE_PRI_B42_JF), 4)
            delta_b43_arm9b = round(100.0 * (cur_b43 - ARM9B_BASELINE_PRI_B43_JF), 4)
            promote_opt2 = bool(
                all_zero_spills
                and opt2_both_active
                and opt2_smem_ok
                and zero_rc
                and vram_delta_gib < -0.5
                and delta_b42_arm9b >= -0.40
                and delta_b43_arm9b >= -0.40
                and cur_b42 >= ARM8_BASELINE_PRI_B42_JF
            )
            opt2_gate_summary = {
                "promote_gluon_opt2": promote_opt2,
                "pri_b42_jf": round(cur_b42, 6),
                "pri_b42_delta_vs_arm9b_pp": delta_b42_arm9b,
                "pri_b42_delta_vs_arm8_pp": round(100.0 * (cur_b42 - ARM8_BASELINE_PRI_B42_JF), 4),
                "pri_b43_jf": round(cur_b43, 6),
                "pri_b43_delta_vs_arm9b_pp": delta_b43_arm9b,
                "pri_b43_delta_vs_arm8_pp": round(100.0 * (cur_b43 - ARM8_BASELINE_PRI_B43_JF), 4),
                "cust_b43_jf": round(cur_cust_b43, 6),
                "cust_b43_delta_vs_arm9b_pp": round(100.0 * (cur_cust_b43 - ARM9B_BASELINE_CUST_B43_JF), 4),
                "v35_arm2_jf": round(cur_v35_arm2, 6),
                "v35_arm2_delta_vs_arm9b_pp": round(100.0 * (cur_v35_arm2 - ARM9B_BASELINE_V35_ARM2_JF), 4),
                "v35_arm2_delta_vs_arm8_pp": round(100.0 * (cur_v35_arm2 - ARM8_BASELINE_V35_ARM2_JF), 4),
                "v35_arm3_reappear_J": round(cur_v35_arm3_reapp, 6),
                "v35_arm3_reappear_delta_vs_arm9b_pp": round(
                    100.0 * (cur_v35_arm3_reapp - ARM9B_BASELINE_V35_ARM3_REAPP_J), 4
                ),
                "peak_vram_gib": peak_vram_gib,
                "peak_vram_delta_vs_arm9b_gib": vram_delta_gib,
                "stage_512_T8_ms": cur_512_ms,
                "stage_512_T8_delta_vs_arm9b_ms": (
                    round(cur_512_ms - ARM9B_BASELINE_512_T8_MS, 3) if cur_512_ms is not None else None
                ),
                "stage_512_T8_delta_vs_arm8_ms": (
                    round(cur_512_ms - ARM8_BASELINE_512_T8_MS, 3) if cur_512_ms is not None else None
                ),
                "stage_512_T16_ms": cur_t16_ms,
                "stage_512_T16_delta_vs_arm9b_ms": (
                    round(cur_t16_ms - ARM9B_BASELINE_512_T16_MS, 3) if cur_t16_ms is not None else None
                ),
                "stage_512_T16_delta_vs_arm8_ms": (
                    round(cur_t16_ms - ARM8_BASELINE_512_T16_MS, 3) if cur_t16_ms is not None else None
                ),
                "all_registries_zero_spills": all_zero_spills,
                "opt2_both_kernels_active": opt2_both_active,
                "opt2_smem_within_limit": opt2_smem_ok,
                "opt2_active_blocks_pre_post_cd": [opt2_active_pre_cd, opt2_active_post_cd],
            }

        result: dict[str, Any] = _to_jsonable(
            {
                "arm": G9_ARM10_OPT2_NAME,
                "short": spec.short,
                "description": spec.description,
                "preset": spec.preset,
                "d_model": 2048,
                "n_layers": 8,
                "d_ff": 7680,
                "layer_pattern": list(spec.layer_pattern),
                "trunk_mode": "gen9b_arm8_s17_s18_gluon_v2_79a303c_opt2_e4f7ebb_q1v2_skipA_s15b",
                "init_img_size": int(spec.init_img_size),
                "use_s17_pure_lossless": True,
                "use_s18_pure_lossless": True,
                "use_gluon_sm103": True,
                "gluon_version": "79a303c_direct_fp32_nvfp4",
                "use_gluon_opt2_fp8_hpre": True,
                "gluon_opt2_version": "e4f7ebb_fp8_e4m3_hpos_save",
                "gluon_opt2_headroom_hpos": float(headroom_hpos),
                "opt2_active_blocks_pre_post_cd": [opt2_active_pre_cd, opt2_active_post_cd],
                "speed_hw_audits": speed_hw_audits,
                "use_s16_decoder": True,
                "use_g9_s3_okls": True,
                "expect_ps4x": True,
                "use_b1_longstride_aug": True,
                "b1_config": _to_jsonable(b1_cfg),
                "b1_patch_report": _to_jsonable(b1_patch_report),
                "b1_distractor_nonempty_steps": int(b1_distractor_nonempty_steps),
                "use_g9a6_pillar": True,
                "gdn_freeze_block_idx": ARM8_EXPECTED_POST_MID_GDN2_IDX,
                "q8_aux_weight": float(spec.q8_aux_weight),
                "q8_dist_weight": float(spec.q8_dist_weight),
                "q8_active_steps": int(q8_active_steps),
                "g9a6_learned_scalars": _to_jsonable(g9a6_learned_scalars),
                "occ_brier_weight": 0.0,
                "occ_pos_weight": float(spec.occ_pos_weight),
                "base_empty_max_logit_weight": float(spec.base_empty_max_logit_weight),
                "empty_logit_cooldown_floor": spec.empty_logit_cooldown_floor,
                "loss_kernel": "vos_loss_gen9_v2_over_q4",
                "averager_mode": "hexa_power_ema_swa_gen9_cd10",
                "averager_summary": averagers.get_summary(),
                "ldist_active_steps": int(ldist_active_steps),
                "aug_cooldown_frac": float(spec.aug_cooldown_frac),
                "aug_cooldown_end_frac": float(spec.aug_cooldown_end_frac),
                "temporal_stride_prob": 0.0,
                "wd_regime_tag": spec.wd_regime_tag,
                "curriculum": str(spec.curriculum_name),
                "schedule": str(spec.schedule_name),
                "use_trunk_cudagraph": False,
                "trunk_cudagraph_wrappers": int(_count_trunk_cudagraph_wrappers(raw_model)),
                "norm_counts": stack["norm_counts"],
                "stack_info": stack["stack_info"],
                "compliance": stack["compliance"],
                "fp8_info": stack["fp8_info"],
                "opt_hyperparams": stack["opt_hyperparams"],
                "horizon_law": {
                    "actual_T": compute_horizon_law_shrinkage(
                        total_steps,
                        lr=spec.lr,
                        mlp_lr=spec.mlp_lr,
                        aux_conv_lr=spec.aux_conv_lr,
                        aux_lr=spec.aux_lr,
                        attn_wd=spec.attn_wd,
                        mlp_wd=spec.mlp_wd,
                        aux_conv_wd=spec.aux_conv_wd,
                        embed_wd=spec.embed_wd,
                    ),
                    "schedule_integrals": analyze_schedule_integrals(sched, total_steps=total_steps),
                },
                "weight_rms_trajectory": {
                    "start": weight_rms_start,
                    "mid": weight_rms_mid,
                    "pre_cd": weight_rms_pre_cd,
                    "end": weight_rms_end,
                },
                "stability": {
                    "all_finite": True,
                    "loss_spike_count": int(loss_spike_count),
                    "zclip_clip_count": int(zclip_clip_count),
                    "zclip_clip_frac_pct": float(zclip_clip_frac_pct),
                },
                "zero_leakage": bool(leak_report["zero_leakage_verified"]),
                "total_steps": int(total_steps),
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
                "stage_median_step_ms": stage_medians,
                "stage_steady_recompiles": stage_steady_recompiles,
                "final_loss": round(losses[-1], 5) if losses else None,
                "tail20_mean_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 5) if losses else None,
                "all_finite": True,
                "opt2_gate_summary": opt2_gate_summary,
                "dual_val": dual_val_res,
                "eval_v3": eval_v3_res,
                "eval_v3_b43": eval_v3_b43_res,
                "tiny_object_summary": tiny_summary,
                "t16_eval": t16_eval_res,
                "t16_tta_eval": t16_tta_eval_res,
                "eval_v35_t16": eval_v35_t16_res,
            }
        )
        result["domain_focus_summary"] = _extract_focus_metrics(result)
        if DEFAULT_G9_ARM9B_ANCHOR_JSON.exists():
            result["comparison_vs_g9_arm9b_iso1390"] = build_comparison_vs_anchor(
                result, DEFAULT_G9_ARM9B_ANCHOR_JSON
            )
        result["comparison_vs_g9_lossv2_arm8"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM8_ANCHOR_JSON
        )
        result["comparison_vs_g9_lossv2_arm11b"] = build_comparison_vs_anchor(
            result, DEFAULT_G9_LOSSV2_ARM11B_ANCHOR_JSON
        )
        return result
    finally:
        if stack is not None and "raw_model" in stack:
            unpatch_trunk_gluon_opt2_fp8_hpre(stack["raw_model"])
            unpatch_s18_corr_loss_640_fast(stack["raw_model"], restore_module_hooks=True)
        clear_gluon_opt2_caches()
        clear_gluon_caches()
        torch.cuda.synchronize(device)
        del stack, eval_criterion
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Gen 9B (`g9b_6` / `#779`): Exact 1-Variable Iso-1390 Precision Gate for `e4f7ebb` "
            "Gluon Option-2 FP8 E4M3 `max(h_pre, 0)` Save vs `c56de53` (`44.77%` B4.2 / `45.22%` B4.3)."
        )
    )
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU CPU readiness audit.")
    p.add_argument("--smoke", action="store_true", help="Fast GB300 smoke (4 registries + VRAM + CD + B1 + eval).")
    p.add_argument("--steps", type=int, default=ARM9B_ISO1390_STEPS, help="Exact step count (default: 1390).")
    p.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    p.add_argument("--headroom-hpos", type=float, default=DEFAULT_HEADROOM_HPOS, help="Option-2 h_pos headroom.")
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--t16-val-batch-size", type=int, default=8)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tmp-dir", type=str, default=None)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        res = run_g9_arm10_opt2_dry_run_audit(seed=args.seed)
    elif args.smoke:
        res = run_g9_arm10_opt2_gpu_smoke(seed=args.seed)
    else:
        res = run_g9_arm10_opt2_precision_gate(
            steps=args.steps,
            seed=args.seed,
            headroom_hpos=args.headroom_hpos,
            val_batch_size=args.val_batch_size,
            t16_val_batch_size=args.t16_val_batch_size,
            val_max_batches=args.val_max_batches,
            augment=not args.no_augment,
            tmp_dir=args.tmp_dir,
            skip_val=args.skip_val,
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
