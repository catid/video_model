"""End-to-end `train_vos.py` lifecycle & 1-call `walnut` drop-in verification suite.

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_dropin import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    PRE_OPT_MUTATING_FEATURES,
    WALNUT_PRESETS,
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
    build_walnut_training_stack,
    dynamo_compile_count,
    ema_or_swa_eval_context,
    evaluate_val_batches_eager,
    load_stratified_val_batches,
    reset_nvfp4_amax_rings,
    resize_vos_batch_hw,
    resolve_preset_features,
    run_full_lifecycle_verification,
    set_cooldown_bf16,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars, run_train_step

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_STAGED_DATA = Path(DEFAULT_TRAIN_MANIFEST).is_file() and Path(DEFAULT_VAL_MANIFEST).is_file()

requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")
requires_staged_data = pytest.mark.skipif(
    not (CUDA_AVAILABLE and HAS_STAGED_DATA),
    reason="Requires CUDA GB300 + staged /dev/shm/gb300_vos/manifests/*.json",
)


# =============================================================================
# 1. CPU Unit Tests (Presets, Safety Guards, Uniform EMA/SWA Context)
# =============================================================================


def test_presets_resolve_and_validate() -> None:
    legacy = ("baseline", "s6_lossless", "s6_lossless_k1", "s6_lossless_swa", "s6_rmsnorm2d", "a2_nvfp4", "a5_tier2_swa")
    gen7_s9 = (
        "s9_lossless",
        "s9_lossless_no_cg",
        "s9_lossless_swa",
        "s9_asymkv_champ",
        "s9_sprint_2h2g4a",
        "s9_sprint_2h4g2a",
        "s9_sprint_champ",
        "a12_sprint_ps4x_swa",
        "a12b_sprint_ps4x_swa",
        "s9_ult2_nvfp4_cudnn_fp8",
        "s9_ult2_nvfp4_cudnn_fp8_swa",
    )
    gen7_s10 = (
        "s10_lossless",
        "s10_lossless_no_cg",
        "s10_lossless_swa",
        "s10_ult3_nvfp4_dense_asymkv",
        "s10_ult3_nvfp4_dense_asymkv_swa",
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
    )
    gen8b_s14 = (
        "s14_lossless",
        "s14_q1_ult3",
        "s14_q1_ult5_t16",
        "gen8b_ddp_l2_nocg",
        "gen8b_ddp_q1_nocg",
    )
    gen9_s16 = (
        "s16_lossless_ddp",
        "s16_gen9_full_ddp",
        "s16_gen9_dense_cg",
        "s16_gen9_q1v2_cg",
        "s17_gen9_gluon_ddp",
        "s17_pure_gen9_ddp",
        "s17_pure_lossless_ddp",
        "s17_pure_gen9_q1v2_cg",
        "s18_pure_gen9_ddp",
        "s18_pure_lossless_ddp",
        "s18_pure_gen9_q1v2_cg",
        "s19_pure_gen9_ddp",
        "s19_pure_lossless_ddp",
        "s19_pure_gen9_q1v2_cg",
        "s19_gen9_gluon_ddp",
        "s19_gen9_gluon_opt2_ddp",
    )
    for name in legacy + gen7_s9 + gen7_s10 + gen8b_s14 + gen9_s16:
        assert name in WALNUT_PRESETS
        feats = resolve_preset_features(preset=name)
        assert isinstance(feats, list)
    assert resolve_preset_features("baseline") == []
    assert "opt_wave2" in resolve_preset_features("s6_lossless")
    assert "nvfp4_mlp" in resolve_preset_features("a2_nvfp4")
    assert "late_tail_swa" in resolve_preset_features("a5_tier2_swa")

    # Gen 7 Law #1: ALL S9 / S10 / A12 production presets MUST preserve original GroupNorm via `fused_gn_gelu`
    # and NEVER include `rmsnorm2d_stem_decoder`!
    for name in gen7_s9 + gen7_s10:
        feats = resolve_preset_features(preset=name)
        assert "fused_gn_gelu" in feats, f"{name} must include fused_gn_gelu"
        assert "rmsnorm2d_stem_decoder" not in feats, f"{name} must NEVER include rmsnorm2d_stem_decoder"
        assert "hyena_wave3" in feats and "vos_loss_wave3" in feats
        if name not in ("s9_lossless_no_cg", "s10_lossless_no_cg"):
            assert "trunk_cudagraph" in feats
        else:
            assert "trunk_cudagraph" not in feats

    # Gen 7 Wave-5 S10 invariants: `stem_decoder_wave5` + `opt_wave3_syrk_ns` + ZERO parameter-mutating features!
    for name in gen7_s10:
        feats = resolve_preset_features(preset=name)
        assert "stem_decoder_wave5" in feats, f"{name} must include stem_decoder_wave5"
        assert "opt_wave3_syrk_ns" in feats, f"{name} must include opt_wave3_syrk_ns"
        assert not (set(feats) & PRE_OPT_MUTATING_FEATURES), f"{name} must be a 1-line post-opt drop-in"

    for name in (
        "s10_ult3_nvfp4_dense_asymkv",
        "s10_ult3_nvfp4_dense_asymkv_swa",
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
    ):
        feats = resolve_preset_features(preset=name)
        assert {
            "asymkv_fused_mxfp8",
            "nvfp4_mlp",
            "nvfp4_fused_rmsnorm",
            "cudnn_fp8_sdpa",
            "fused_gn_gelu",
            "stem_decoder_wave5",
            "opt_wave3_syrk_ns",
            "trunk_cudagraph",
        }.issubset(feats)
        if name.endswith("_swa"):
            assert "late_tail_swa" in feats
        else:
            assert "batched_sharded_ema" in feats and "ema_k4" in feats

    assert "asymkv_fused_mxfp8" in resolve_preset_features("s9_asymkv_champ")
    assert "preset_sprint_2h2g4a" in resolve_preset_features("s9_sprint_2h2g4a")
    assert "preset_sprint_2h4g2a" in resolve_preset_features("s9_sprint_2h4g2a")
    assert resolve_preset_features("s9_sprint_champ") == resolve_preset_features("s9_sprint_2h4g2a")
    assert "pixelshuffle4x" in resolve_preset_features("a12_sprint_ps4x_swa")
    assert "late_tail_swa" in resolve_preset_features("a12b_sprint_ps4x_swa")
    ult2_feats = resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8")
    assert {"preset_sprint_2h4g2a", "sprint_vos", "nvfp4_mlp", "nvfp4_fused_rmsnorm", "cudnn_fp8_sdpa", "fused_gn_gelu", "trunk_cudagraph"}.issubset(ult2_feats)
    assert "late_tail_swa" in resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8_swa")

    # 1-line post-optimizer drop-ins MUST have zero parameter-mutating features
    for name in (
        ("s9_lossless", "s9_lossless_no_cg", "s9_lossless_swa", "s9_asymkv_champ", "s6_lossless")
        + gen7_s10
        + gen8b_s14
        + gen9_s16
    ):
        assert not (set(resolve_preset_features(name)) & PRE_OPT_MUTATING_FEATURES)

    # Gen 8B (`s14_*` & `gen8b_ddp_*_nocg`) invariants:
    # - ALL 5 are 1-line post-optimizer drop-ins with ZERO `RMSNorm2D`, `100%` original `GroupNorm`,
    #   full `S11 + Q2 + Q3 + Q4 (0-CG) + PS4x-W8 + PtrBank-W8 + OptW3/W4`!
    # - `gen8b_ddp_*_nocg` MUST have ZERO TrunkCUDAGraphs (`trunk_cudagraph` absent); `s14_*` MUST include it!
    for name in gen8b_s14:
        feats = resolve_preset_features(preset=name)
        assert "rmsnorm2d_stem_decoder" not in feats, f"{name} must NEVER include rmsnorm2d_stem_decoder"
        assert {
            "fused_gn_gelu",
            "stem_decoder_wave5",
            "ps4x_sobel_wave8",
            "gdn2_core_wave6",
            "mfbank_corr_q2_wave7",
            "ptr_distractor_mfbank_wave8",
            "hyena_q3_wave7",
            "vos_loss_q4_wave7",
            "opt_wave3_syrk_ns",
            "opt_wave4_okls_tma_syrk",
            "batched_sharded_ema",
            "ema_k4",
        }.issubset(feats), f"{name} missing core Gen 8B features"
        assert "vos_loss_wave3" not in feats, f"{name} uses Q4 eager loss, not vos_loss_wave3"
        if name.startswith("gen8b_ddp_"):
            assert "trunk_cudagraph" not in feats, f"{name} must NOT enable trunk_cudagraph on 8-GPU DDP"
        else:
            assert "trunk_cudagraph" in feats, f"{name} must enable trunk_cudagraph"

    for name in ("s14_lossless", "gen8b_ddp_l2_nocg"):
        feats = resolve_preset_features(preset=name)
        assert "wave7_l2_crossblock" in feats
        assert "wave7_q1_nvfp4_qkv" not in feats
        assert "nvfp4_mlp" not in feats and "nvfp4_mlp_m10k" not in feats
        assert "asymkv_fused_mxfp8" not in feats

    for name in ("s14_q1_ult3", "s14_q1_ult5_t16", "gen8b_ddp_q1_nocg"):
        feats = resolve_preset_features(preset=name)
        assert {
            "asymkv_fused_mxfp8",
            "nvfp4_mlp",
            "nvfp4_fused_rmsnorm",
            "nvfp4_fused_relu2_wave6",
            "cudnn_fp8_sdpa",
            "wave7_q1_nvfp4_qkv",
        }.issubset(feats)
        assert "wave7_l2_crossblock" not in feats

    with pytest.raises(ValueError, match="Unknown walnut preset"):
        resolve_preset_features(preset="nonexistent_preset")
    with pytest.raises(ValueError, match="fused_gn_gelu"):
        resolve_preset_features(preset="s9_lossless", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="stem_decoder_wave5"):
        resolve_preset_features(preset="s10_lossless", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="stem_decoder_wave5"):
        resolve_preset_features(preset=None, features=["stem_decoder_wave5", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="ps4x_sobel_wave8"):
        resolve_preset_features(preset=None, features=["ps4x_sobel_wave8", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="wave7_l2_crossblock"):
        resolve_preset_features(preset="s14_lossless", features=["wave7_q1_nvfp4_qkv"])
    with pytest.raises(ValueError, match="vos_loss_q4_wave7"):
        resolve_preset_features(preset="s14_lossless", features=["vos_loss_wave3"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_preset_features(preset="s9_sprint_2h2g4a", features=["preset_sprint_2h4g2a"])

    # Gen 9 `S16` preset invariants (ALL 4 are 1-line post-optimizer drop-ins, `0` RMSNorm2D, `S16 + G9-S3`!)
    for name in gen9_s16:
        feats = resolve_preset_features(preset=name)
        assert "rmsnorm2d_stem_decoder" not in feats
        assert {
            "fused_gn_gelu",
            "stem_decoder_wave5",
            "gen9_decoder_2tap_ic2_fast",
            "ptr_distractor_mfbank_wave8",
            "mfbank_corr_q2_wave7",
            "ps4x_sobel_wave8",
            "opt_wave3_syrk_ns",
            "opt_wave4_okls_tma_syrk",
            "opt_wave5_gen9_okls",
        }.issubset(feats), f"{name} missing core Gen 9 S16 features"
        if name.endswith("_ddp"):
            assert "trunk_cudagraph" not in feats
            assert "ddp_bf16_zclip_hook" in feats
        else:
            assert "trunk_cudagraph" in feats

    # `s16_lossless_ddp`: pure lossless MXFP8-v2 + hyena_640_wave10 + Q4 + G9-S3 + DDP BF16 ZClip (0 NVFP4, 0 FP8 SDPA, 0 CG!)
    s16_ll = resolve_preset_features("s16_lossless_ddp")
    assert {"gen9_mxfp8_v2", "hyena_640_wave10", "vos_loss_q4_wave7", "ddp_bf16_zclip_hook", "batched_sharded_ema", "ema_k4"}.issubset(s16_ll)
    assert not ({"gen9_q1_v2_hybrid", "nvfp4_mlp", "fa3d_fused_fp8_sdpa", "cudnn_fp8_sdpa", "native_asym_kv"} & set(s16_ll))

    # `s16_gen9_full_ddp`: full Gen 9A DDP flagship (`S16 + hyena_640_wave10 + Q1-v2 Hybrid + S15b + G9-S3 + VOSLossGen9V2 + HexaEMA + DDP ZClip`)
    s16_full = resolve_preset_features("s16_gen9_full_ddp")
    assert {
        "native_asym_kv",
        "gen9_q1_v2_hybrid",
        "fa3d_fused_fp8_sdpa",
        "hyena_640_wave10",
        "vos_loss_gen9_v2",
        "hexa_power_ema_swa",
        "ddp_bf16_zclip_hook",
    }.issubset(s16_full)
    assert "trunk_cudagraph" not in s16_full
    assert "gluon_nvfp4_hyena_sm103" not in s16_full

    # `s17_gen9_gluon_ddp`: Stage-2 Blackwell `sm_103` Gluon DDP preset (`HOLD` lifted: `79a303c` + `c56de53`)
    s17_gluon = resolve_preset_features("s17_gen9_gluon_ddp")
    assert set(s17_gluon) == set(s16_full) | {"gluon_nvfp4_hyena_sm103"}
    assert "trunk_cudagraph" not in s17_gluon
    assert s17_gluon.index("hyena_640_wave10") < s17_gluon.index("gluon_nvfp4_hyena_sm103")
    with pytest.raises(ValueError, match="legacy trunk patches"):
        resolve_preset_features(preset="s14_q1_ult3", features=["gluon_nvfp4_hyena_sm103"])
    with pytest.raises(ValueError, match="legacy trunk patches"):
        resolve_preset_features(preset="s17_gen9_gluon_ddp", features=["wave7_q1_nvfp4_qkv"])
    assert "hyena_640_wave10" in resolve_preset_features("s16_gen9_q1v2_cg")

    # `s17_pure_*`: Pure-Lossless `S17` Wave-11 (`5f39943` + `48ef101`, `0` broken Gluon `4c32638`!)
    s17_pure = resolve_preset_features("s17_pure_gen9_ddp")
    assert set(s17_pure) == set(s16_full) | {"s17_stem_gdn2_640_fast"}
    assert "gluon_nvfp4_hyena_sm103" not in s17_pure
    assert "trunk_cudagraph" not in s17_pure
    assert "hyena_q3_wave7" not in s17_pure
    assert s17_pure.index("hyena_640_wave10") < s17_pure.index("s17_stem_gdn2_640_fast")

    s17_pure_ll = resolve_preset_features("s17_pure_lossless_ddp")
    assert set(s17_pure_ll) == set(s16_ll) | {"s17_stem_gdn2_640_fast"}
    assert "gluon_nvfp4_hyena_sm103" not in s17_pure_ll
    assert "trunk_cudagraph" not in s17_pure_ll

    s17_pure_cg = resolve_preset_features("s17_pure_gen9_q1v2_cg")
    assert set(s17_pure_cg) == set(resolve_preset_features("s16_gen9_q1v2_cg")) | {"s17_stem_gdn2_640_fast"}
    assert "gluon_nvfp4_hyena_sm103" not in s17_pure_cg
    assert "trunk_cudagraph" in s17_pure_cg

    # `s18_pure_*`: Pure-Lossless `S17 + S18 + Opt Wave-6` (`2a665dc` + `f05faa1`, `0` HOLD Gluon!)
    s18_pure = resolve_preset_features("s18_pure_gen9_ddp")
    assert set(s18_pure) == set(s17_pure) | {"s18_corr_loss_640_fast", "opt_wave6_fused_step"}
    assert "gluon_nvfp4_hyena_sm103" not in s18_pure
    assert "trunk_cudagraph" not in s18_pure
    assert s18_pure.index("hyena_640_wave10") < s18_pure.index("s17_stem_gdn2_640_fast") < s18_pure.index("s18_corr_loss_640_fast")
    assert s18_pure.index("fused_zclip") < s18_pure.index("opt_wave6_fused_step")

    s18_pure_ll = resolve_preset_features("s18_pure_lossless_ddp")
    assert set(s18_pure_ll) == set(s17_pure_ll) | {"s18_corr_loss_640_fast", "opt_wave6_fused_step"}
    assert "gluon_nvfp4_hyena_sm103" not in s18_pure_ll
    assert "trunk_cudagraph" not in s18_pure_ll

    s18_pure_cg = resolve_preset_features("s18_pure_gen9_q1v2_cg")
    assert set(s18_pure_cg) == set(s17_pure_cg) | {"s18_corr_loss_640_fast", "opt_wave6_fused_step"}
    assert "gluon_nvfp4_hyena_sm103" not in s18_pure_cg
    assert "trunk_cudagraph" in s18_pure_cg

    # `s19_*`: `S18` flagships + `fad8eae` `S19` Wave-13 pure-lossless; Gluon v2 (`79a303c`) + Option-2 (`e4f7ebb`)
    for s18_name, s19_name in (
        ("s18_pure_gen9_ddp", "s19_pure_gen9_ddp"),
        ("s18_pure_lossless_ddp", "s19_pure_lossless_ddp"),
        ("s18_pure_gen9_q1v2_cg", "s19_pure_gen9_q1v2_cg"),
    ):
        s19_feats = resolve_preset_features(s19_name)
        assert s19_feats == resolve_preset_features(s18_name) + ["s19_2tap_vosloss_fast"]
        assert "gluon_nvfp4_hyena_sm103" not in s19_feats and "gluon_nvfp4_fp8_hpre_opt2" not in s19_feats
    s19_pure = resolve_preset_features("s19_pure_gen9_ddp")
    s19_gluon = resolve_preset_features("s19_gen9_gluon_ddp")
    assert s19_gluon == s19_pure + ["gluon_nvfp4_hyena_sm103"]
    assert "trunk_cudagraph" not in s19_gluon
    s19_opt2 = resolve_preset_features("s19_gen9_gluon_opt2_ddp")
    assert s19_opt2 == s19_gluon + ["gluon_nvfp4_fp8_hpre_opt2"]
    assert s19_opt2.index("gluon_nvfp4_hyena_sm103") < s19_opt2.index("gluon_nvfp4_fp8_hpre_opt2")
    with pytest.raises(ValueError, match="requires 'gluon_nvfp4_hyena_sm103'"):
        resolve_preset_features(preset="s19_pure_gen9_ddp", features=["gluon_nvfp4_fp8_hpre_opt2"])
    with pytest.raises(ValueError, match="legacy trunk patches"):
        resolve_preset_features(preset="s19_gen9_gluon_opt2_ddp", features=["nvfp4_mlp"])
    with pytest.raises(ValueError, match="s19_2tap_vosloss_fast"):
        resolve_preset_features(preset=None, features=["s19_2tap_vosloss_fast", "rmsnorm2d_stem_decoder"])

    # Gen 9 conflict guards
    with pytest.raises(ValueError, match="gen9_decoder_2tap_ic2_fast"):
        resolve_preset_features(preset=None, features=["gen9_decoder_2tap_ic2_fast", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="s17_stem_gdn2_640_fast"):
        resolve_preset_features(preset=None, features=["s17_stem_gdn2_640_fast", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="s17_stem_gdn2_640_fast"):
        resolve_preset_features(preset="s17_pure_gen9_ddp", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="s17_stem_gdn2_640_fast"):
        resolve_preset_features(preset="s18_pure_gen9_ddp", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="gen9_mxfp8_v2"):
        resolve_preset_features(preset="s16_lossless_ddp", features=["gen9_q1_v2_hybrid"])
    with pytest.raises(ValueError, match="legacy trunk"):
        resolve_preset_features(preset="s16_gen9_full_ddp", features=["nvfp4_mlp"])
    with pytest.raises(ValueError, match="VOSLoss kernels"):
        resolve_preset_features(preset="s16_gen9_full_ddp", features=["vos_loss_q4_wave7"])
    with pytest.raises(ValueError, match="EMA/SWA averagers"):
        resolve_preset_features(preset="s16_gen9_full_ddp", features=["batched_sharded_ema"])


def test_s10_nvfp4_min_m_cg_capacity_and_6c29c46_flush() -> None:
    """CPU unit test for S10/ult3/ult5 auto-config helpers + `6c29c46` `pre/post_aux_conv_opt` curvature flush."""
    from types import SimpleNamespace

    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        _flush_optimizer_curvature_on_precision_switch,
        _resolve_cg_capacities,
        _resolve_nvfp4_min_m,
    )

    # NVFP4 min_m defaults: 10000 for SPRINT, AsymKV, or nvfp4_mlp_m10k/Q1; 20000 for legacy a2_nvfp4
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult3_nvfp4_dense_asymkv"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult5_nvfp4_dense_asymkv_t16"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s14_q1_ult3"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s14_q1_ult5_t16"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("gen8b_ddp_q1_nocg"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("a2_nvfp4"), None) == 20000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult3_nvfp4_dense_asymkv"), 12345) == 12345

    # CG capacity defaults: (2, 4) for T=16 interleave presets or t_len>=16, (1, 2) for T=8 presets
    assert _resolve_cg_capacities("s10_ult5_nvfp4_dense_asymkv_t16", None, None) == (2, 4)
    assert _resolve_cg_capacities("s10_ult5_nvfp4_dense_asymkv_t16_swa", None, None) == (2, 4)
    assert _resolve_cg_capacities("s14_q1_ult5_t16", None, None) == (2, 4)
    assert _resolve_cg_capacities("s14_q1_ult3", None, None, t_len=16) == (2, 4)
    assert _resolve_cg_capacities("s14_lossless", None, None) == (1, 2)
    assert _resolve_cg_capacities("s10_ult3_nvfp4_dense_asymkv", None, None, t_len=16) == (2, 4)
    assert _resolve_cg_capacities("s10_ult3_nvfp4_dense_asymkv", None, None, t_len=8) == (1, 2)
    assert _resolve_cg_capacities("s10_lossless", None, None) == (1, 2)
    assert _resolve_cg_capacities("s10_lossless", 3, 6) == (3, 6)

    # `6c29c46` regression: `_flush_optimizer_curvature_on_precision_switch` must traverse split
    # `pre_aux_conv_opt` / `post_aux_conv_opt` + `attn_opt` / `mlp_opt` / `sub_optimizers` without double-counting!
    hits: list[str] = []

    class _MockOpt:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def on_precision_switch(self) -> int:
            hits.append(self.tag)
            return 1

    attn = _MockOpt("attn")
    mlp = _MockOpt("mlp")
    pre_conv = _MockOpt("pre_aux_conv")
    post_conv = _MockOpt("post_aux_conv")
    fake_hybrid = SimpleNamespace(
        matrix_opt=SimpleNamespace(attn_opt=attn, mlp_opt=mlp, sub_optimizers=[attn, mlp]),
        aux_opt=SimpleNamespace(
            pre_aux_conv_opt=pre_conv,
            post_aux_conv_opt=post_conv,
            sub_optimizers=[pre_conv, post_conv],
        ),
    )
    refreshed = _flush_optimizer_curvature_on_precision_switch(fake_hybrid)
    assert refreshed == 4
    assert set(hits) == {"attn", "mlp", "pre_aux_conv", "post_aux_conv"}


def test_reset_nvfp4_amax_rings_and_native_1716a62_qkv_cooldown() -> None:
    """CPU unit test verifying `reset_nvfp4_amax_rings` & `set_cooldown_bf16` handle BOTH lab Wave-6A/7A
    and native `1716a62` NVFP4 MLP + QKV+O rings/flags with zero double-counting, and clear
    `second_opt.vos.nvfp4_mlp._RING_SEEDED_MASK` on `False -> True` re-enable (`#474` Bug 1 regression).
    """
    from second_opt.vos.nvfp4_mlp import (
        _RING_SEEDED_MASK as NATIVE_RING_SEEDED_MASK,
        _ring_key as native_ring_key,
    )

    class _MockNativeBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._nvfp4_enabled = True
            self._nvfp4_active = True
            self._nvfp4_qkv_enabled = True
            self._nvfp4_qkv_active = True
            self.register_buffer("_nvfp4_amax_ring", torch.ones(8, 6, dtype=torch.int32), persistent=False)
            self.register_buffer("_nvfp4_qkv_amax_ring", torch.ones(16, 6, dtype=torch.int32), persistent=False)

    class _MockLabBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("_nvfp4_wave6_amax_ring", torch.ones(8, 6, dtype=torch.int32), persistent=False)
            self.register_buffer("_wave7_qkv_amax_ring", torch.ones(16, 6, dtype=torch.int32), persistent=False)

    root = nn.Module()
    root.native_blk = _MockNativeBlk()
    root.lab_blk = _MockLabBlk()

    mlp_k = native_ring_key(root.native_blk._nvfp4_amax_ring)
    qkv_k = native_ring_key(root.native_blk._nvfp4_qkv_amax_ring)
    NATIVE_RING_SEEDED_MASK[mlp_k] = 0x3F
    NATIVE_RING_SEEDED_MASK[qkv_k] = 0xFFFF

    res = reset_nvfp4_amax_rings(root)
    assert res == {"mlp_rings_reset": 2, "qkv_rings_reset": 2, "total": 4}
    assert int(root.native_blk._nvfp4_amax_ring.abs().sum().item()) == 0
    assert int(root.native_blk._nvfp4_qkv_amax_ring.abs().sum().item()) == 0
    assert int(root.lab_blk._nvfp4_wave6_amax_ring.abs().sum().item()) == 0
    assert int(root.lab_blk._wave7_qkv_amax_ring.abs().sum().item()) == 0
    assert mlp_k not in NATIVE_RING_SEEDED_MASK
    assert qkv_k not in NATIVE_RING_SEEDED_MASK

    cd_off = set_cooldown_bf16(root, enabled=False, flush_okls=False)
    assert cd_off["nvfp4_toggled"] == 2
    assert cd_off["nvfp4_qkv_toggled"] == 1
    assert root.native_blk._nvfp4_active is False
    assert root.lab_blk.nvfp4_active is False
    assert root.native_blk._nvfp4_qkv_active is False

    # Re-enabling (`False -> True`) must restore active flags, zero native & duck-typed lab rings, AND clear `_RING_SEEDED_MASK`!
    root.native_blk._nvfp4_amax_ring.fill_(7)
    root.native_blk._nvfp4_qkv_amax_ring.fill_(9)
    root.lab_blk._nvfp4_wave6_amax_ring.fill_(5)
    NATIVE_RING_SEEDED_MASK[mlp_k] = 0x3F
    NATIVE_RING_SEEDED_MASK[qkv_k] = 0xFFFF
    cd_on = set_cooldown_bf16(root, enabled=True, flush_okls=False)
    assert cd_on["nvfp4_toggled"] == 2
    assert cd_on["nvfp4_qkv_toggled"] == 1
    assert root.native_blk._nvfp4_active is True
    assert root.lab_blk.nvfp4_active is True
    assert root.native_blk._nvfp4_qkv_active is True
    assert int(root.native_blk._nvfp4_amax_ring.abs().sum().item()) == 0
    assert int(root.native_blk._nvfp4_qkv_amax_ring.abs().sum().item()) == 0
    assert int(root.lab_blk._nvfp4_wave6_amax_ring.abs().sum().item()) == 0
    assert mlp_k not in NATIVE_RING_SEEDED_MASK
    assert qkv_k not in NATIVE_RING_SEEDED_MASK

    # `#474` Bug 2 regression: `apply_walnut_pre_opt_stack` must dispatch `fa3d_fused_fp8_sdpa` (not silently drop it!)
    tiny = nn.Sequential(nn.Linear(8, 8))
    pre_meta = apply_walnut_pre_opt_stack(
        tiny, preset=None, features=["fa3d_fused_fp8_sdpa"], fp8_enabled=False
    )
    assert "fa3d_fused_fp8_sdpa" in pre_meta["applied_pre_opt"]
    assert "fa3d_fused_fp8_sdpa" in pre_meta


def test_guard_blocks_pre_opt_mutation_after_optimizer_created() -> None:
    tiny = nn.Sequential(nn.Linear(8, 8))
    opt = torch.optim.SGD(tiny.parameters(), lr=1e-2)
    for bad_preset in ("a2_nvfp4", "s9_sprint_2h2g4a", "s9_sprint_2h4g2a", "a12_sprint_ps4x_swa", "s9_ult2_nvfp4_cudnn_fp8"):
        with pytest.raises(ValueError, match="mutate nn.Parameters"):
            apply_walnut_speedup_stack(tiny, optimizer=opt, preset=bad_preset)
    for bad_feat in ("sprint_vos", "two_tap_decoder", "preset_sprint_2h2g4a", "preset_sprint_2h4g2a"):
        assert bad_feat in PRE_OPT_MUTATING_FEATURES
        with pytest.raises(ValueError, match="mutate nn.Parameters"):
            apply_walnut_speedup_stack(tiny, optimizer=opt, preset=None, features=[bad_feat])


def test_ema_or_swa_eval_context_handles_none_and_late_tail_swa() -> None:
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA

    with ema_or_swa_eval_context(None) as swapped:
        assert swapped is False

    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    swa = LateTailSWA(m, start_step=2, dtype=torch.float32, use_stochastic_rounding=False)
    assert swa.update(1) is False
    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is False

    assert swa.update(2) is True
    with torch.no_grad():
        m.weight.fill_(3.0)
    assert swa.update(3) is True  # SWA mean = 2.0, live = 3.0

    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is True
        assert torch.allclose(m.weight, torch.full_like(m.weight, 2.0))
    # Bit-exact live restore on exit
    assert torch.equal(m.weight, torch.full_like(m.weight, 3.0))


def test_run_train_step_keeps_sprint_cudnn_fp8_context_across_backward() -> None:
    """Regression test (`#263`): `run_train_step` MUST keep `sprint_cudnn_fp8_context()` active across
    BOTH `forward` AND `loss.backward()` so `grad_checkpoint=True` recomputation sees the exact same
    `_fa3d_sparse_post_qkv` dispatch as forward, then restore originals cleanly on exit.
    """
    from types import SimpleNamespace

    from torch.utils.checkpoint import checkpoint as grad_ckpt

    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        WalnutStackHandle,
        _fa3d_sparse_post_qkv_with_sdpa_override,
    )

    orig_sv = _sv_mod._fa3d_sparse_post_qkv
    orig_cg = _tcg_mod._fa3d_sparse_post_qkv
    seen: list[tuple[str, bool, bool]] = []

    class _CkptProbeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

        def _blk(self, x: torch.Tensor) -> torch.Tensor:
            phase = "recompute" if len(seen) > 0 else "forward"
            seen.append(
                (
                    phase,
                    _sv_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override,
                    _tcg_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override,
                )
            )
            return x @ self.w

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, *, return_aux: bool = True) -> dict[str, torch.Tensor]:
            y = grad_ckpt(self._blk, frames, use_reentrant=False)
            return {"mask_logits": y}

    class _DummyCrit(nn.Module):
        def forward(self, mask_logits: torch.Tensor, target_masks: torch.Tensor, **_kw: object) -> tuple[torch.Tensor, dict[str, float]]:
            return (mask_logits - target_masks).square().mean(), {}

    m = _CkptProbeModel()
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for g in opt.param_groups:
        g["base_lr"] = float(g["lr"])
    handle = WalnutStackHandle(
        model=m,
        raw_model=m,
        criterion=_DummyCrit(),
        optimizer=opt,
        features=["sprint_vos", "cudnn_fp8_sdpa"],
    )
    x = torch.randn(2, 4, requires_grad=True)
    batch = SimpleNamespace(
        frames=x,
        prompt_mask=torch.zeros(2, 4),
        target_masks=torch.zeros(2, 4),
        valid_frame_mask=None,
        ignore_pixel_mask=None,
        sample_weights=None,
    )
    lv = run_train_step(handle, batch, step=1, lr_scale=1.0)
    assert math.isfinite(lv)
    # Must have executed BOTH forward AND checkpoint backward recomputation under the active bridge!
    assert seen == [("forward", True, True), ("recompute", True, True)]
    # And MUST restore both module globals cleanly immediately upon exit!
    assert _sv_mod._fa3d_sparse_post_qkv is orig_sv
    assert _tcg_mod._fa3d_sparse_post_qkv is orig_cg


# =============================================================================
# 2. GB300 Real-Data Full `train_vos.py` Lifecycle Verification
# =============================================================================


@requires_staged_data
def test_s6_lossless_full_lifecycle_real_data() -> None:
    """Verify full S6 lossless lifecycle on real `/dev/shm/gb300_vos` clips:
    384^2 -> 512^2 ProgRes, annealed scalars, variable-aspect eval_eager_guard (0 cache growth,
    0 eval/post-val recompiles), Step-90% BF16 cooldown (0 recompiles), and ShardedEMA swap_in restore.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="s6_lossless",
        batch_size=4,
        stage1_steps=4,
        stage2_pre_eval_steps=4,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
    assert rep["ema_val_cache_delta"] == 0
    assert 0.0 <= rep["val_jf"] <= 1.0


@requires_staged_data
def test_a2_nvfp4_cooldown_and_zero_recompiles_real_data() -> None:
    """Verify A2 (`S6 + RMSNorm2D + NVFP4 blocks[0..6]`) activates NVFP4 at 512^2 (M=32800 >= 20000),
    toggles BOTH MXFP8 (48 layers) & NVFP4 (7 blocks) to pure BF16 with ZERO Dynamo recompiles,
    and executes variable-aspect eval_eager_guard cleanly.
    """
    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from second_opt.vos.fp8_linear import FP8Linear

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    batches_512 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=7
    )
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    handle = build_walnut_training_stack(
        preset="a2_nvfp4",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
        ema_mode="late_tail_swa",
        swa_start_step=5,
    )

    nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
    assert len(nvfp4_mods) == 7
    assert all(m.nvfp4_active for m in nvfp4_mods)

    # Steps 1..4 in NVFP4 + MXFP8 (SWA still lazy -> 0 B shadows!)
    for s in range(1, 5):
        sc = apply_annealed_loss_scalars(handle.criterion, float(s) / 10.0)
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert handle.ema.shadows is None  # Lazy LateTailSWA allocates 0 B before start_step!

    c_before_eval = dynamo_compile_count()
    v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
    assert v_res["cache_delta"] == 0
    assert v_res["eval_recompiles"] == 0
    assert dynamo_compile_count() == c_before_eval

    # Cooldown: toggle BOTH FP8 & NVFP4 -> BF16 cleanly with ZERO recompiles!
    c_before_cd = dynamo_compile_count()
    cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert all(not m.nvfp4_active for m in nvfp4_mods)
    assert all(not m.fp8_enabled for m in handle.raw_model.modules() if isinstance(m, FP8Linear))

    # Steps 5..7 in pure BF16 + LateTailSWA active!
    for s in range(5, 8):
        sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.03 * (s - 5))
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=0.3, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert dynamo_compile_count() == c_before_cd
    assert handle.ema.is_active is True
    assert handle.ema.n_avg == 3

    # Verify bit-exact live weight restore after LateTailSWA swap_in -> eval -> swap_out
    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    swa_v = evaluate_val_batches_eager(
        handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
    )
    assert swa_v["swapped_ema_or_swa"] is True
    assert swa_v["cache_delta"] == 0
    for p, orig in zip(handle.raw_model.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)


@requires_staged_data
def test_one_call_dropin_on_existing_train_vos_objects() -> None:
    """Verify literal 1-line `apply_walnut_speedup_stack(...)` on vanilla `train_vos.py`-style objects."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    # Vanilla `train_vos.py` setup
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(loss_version="v2", aux_weight=0.35, lovasz_weight=0.45, corr_aux_weight=0.10)
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]

    # Single-call drop-in upgrade to S6 full lossless!
    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s6_lossless",
    )
    assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
    assert isinstance(handle.zclip, FusedGPUZClip)
    assert isinstance(handle.ema, ShardedPowerModelEMA)
    assert handle.ema.update_every == 4

    batches = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=1, batch_size=4, img_size=512, device=dev, seed=11
    )
    for step in range(1, 4):
        lv = run_train_step(handle, batches[0], step=step, lr_scale=1.0)
        assert math.isfinite(lv)


@requires_cuda
def test_mock_8gpu_pipelined_bf16_allgather_dropin() -> None:
    """Verify 8-GPU `SplitPhaseShardingPlan` + `PipelinedHybridOptimizer` + `ShardedPowerModelEMA`
    + `opt_wave2` via `apply_walnut_speedup_stack(..., enable_pipelined_allgather=True)` on mock 8-rank setup.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.model import MatrixParamSpec, ParameterPartition
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    torch.cuda.empty_cache()
    dev = torch.device("cuda")
    world_size = 8

    class _MiniHybridVOS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "attn_q": nn.Linear(128, 128, bias=False),
                            "attn_o": nn.Linear(128, 128, bias=False),
                            "mlp_w1": nn.Linear(128, 256, bias=False),
                            "mlp_w2": nn.Linear(256, 128, bias=False),
                        }
                    )
                    for _ in range(4)
                ]
            )
            self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.norm = nn.LayerNorm(128)

    torch.manual_seed(123)
    base_state = _MiniHybridVOS().state_dict()
    mock_comm = MockCollectiveAllGather(world_size=world_size)

    handles = []
    for r in range(world_size):
        m = _MiniHybridVOS().to(dev)
        m.load_state_dict({k: v.to(dev) for k, v in base_state.items()})
        mat_specs = []
        emb_params = []
        norm_params = []
        for name, p in m.named_parameters():
            if name.startswith("blocks.") and p.ndim == 2 and min(p.shape) >= 128:
                parts = name.split(".")
                layer_idx = int(parts[1])
                role = parts[-2]
                mat_specs.append(MatrixParamSpec(name=name, param=p, layer_idx=layer_idx, role=role))
            elif p.ndim <= 1 or "norm" in name or name.endswith(".bias"):
                norm_params.append((name, p))
            else:
                emb_params.append((name, p))
        part = ParameterPartition(
            matrix_params=mat_specs,
            embedding_params=emb_params,
            norm_params=norm_params,
        )
        sharding = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=sharding,
            lr=0.02,
            aux_lr=1e-3,
            weight_decay=0.01,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs={"mlp_lr": 0.01, "mlp_wd": 0.01, "sketch_seed": 42},
        )
        zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
        h = apply_walnut_speedup_stack(
            m,
            optimizer=opt,
            zclip=zclip,
            partition=part,
            sharding=sharding,
            preset=None,
            features=["dual_stream_cg_opt", "opt_wave2", "fused_zclip", "batched_sharded_ema", "ema_k4"],
            enable_pipelined_allgather=True,
            comm_dtype=torch.bfloat16,
            all_gather_op=mock_comm.make_rank_op(r),
            fp8_enabled=False,
            channels_last_2d=False,
        )
        assert isinstance(h.sharding, SplitPhaseShardingPlan)
        assert isinstance(h.optimizer, PipelinedHybridOptimizer)
        assert h.ema.is_sharded is True
        handles.append(h)

    # Inject identical deterministic gradients across all 8 ranks and run 2 SPMD lockstep steps
    gen = torch.Generator(device=dev).manual_seed(999)
    for step in range(1, 3):
        grads_step = [
            torch.randn(p.shape, device=dev, dtype=p.dtype, generator=gen) * 0.05
            for p in handles[0].raw_model.parameters()
        ]
        for h in handles:
            for p, g in zip(h.raw_model.parameters(), grads_step):
                p.grad = g.clone()
            h.zclip.clip(h.raw_model.parameters())

        # Phase 1: MLP step + BF16 MLP all_gather across all 8 ranks
        mlp_handles = []
        for h in handles:
            mlp_opt = h.optimizer.matrix_opt.mlp_opt
            mlp_opt.step()
            mlp_handles.append(
                h.sharding.sync_mlp_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 2: Attn step + BF16 Attn all_gather across all 8 ranks
        attn_handles = []
        for h in handles:
            attn_opt = h.optimizer.matrix_opt.attn_opt
            attn_opt.step()
            attn_handles.append(
                h.sharding.sync_attn_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 3: aux_opt + MLP wait + ShardedEMA overlap + Attn wait
        for h, mh, ah in zip(handles, mlp_handles, attn_handles):
            if h.optimizer.aux_opt is not None:
                h.optimizer.aux_opt.step()
            mh.wait()
            h.ema.update(step)
            ah.wait()
        torch.cuda.synchronize(dev)

    # Exact 0-ULP BF16 bitwise parity across ALL 8 ranks (and 2.0x BF16 wire savings!)
    ref_params = list(handles[0].raw_model.parameters())
    for r in range(1, world_size):
        for p0, pr in zip(ref_params, handles[r].raw_model.parameters()):
            assert torch.equal(p0.detach().to(torch.bfloat16), pr.detach().to(torch.bfloat16))
    assert mock_comm.call_count >= 4  # 2 steps x (MLP + Attn split-phase all_gather!)


@requires_staged_data
def test_a5_tier2_swa_dropin_smoke_real_data() -> None:
    """Verify `a5_tier2_swa` (`preset_2h4g2a + rmsnorm2d + asymkv + pixelshuffle4x + nvfp4 + opt_wave2 + LateTailSWA`)
    runs finite 384^2 -> 512^2 + BF16 cooldown (0 recompiles) + LateTailSWA swap_in/out on real clips.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="a5_tier2_swa",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        swa_start_step=9,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0


@requires_staged_data
def test_one_call_s9_asymkv_champ_dropin_and_lifecycle_real_data() -> None:
    """Verify literal 1-line `apply_walnut_speedup_stack(..., preset='s9_asymkv_champ')` on vanilla
    `train_vos.py` objects:
      - 100% of `nn.Parameter` IDs & all 17 original `nn.GroupNorm` modules preserved in-place (`0` RMSNorm2D!),
      - `FusedAsymKVFlashAttention3D(min_hw=24)` active on `384^2`/`512^2` and dense `P0-K3` on `256^2`,
      - Stage-5 compile installs `regional_compile` + `FastVOSLossV2Wave3` + `TrunkCUDAGraph`,
      - `384^2 -> 512^2` ProgRes + variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval/post-val
        recompiles, `0` extra CG captures) + Step-90% BF16 cooldown (`0` recompiles) + `0.0` EMA restore.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        FusedAsymKVFlashAttention3D,
        FusedAsymKVHybridBlock,
    )
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    # Vanilla `train_vos.py` setup
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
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
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))
    assert orig_gn_count == 17

    # Literal 1-call drop-in upgrade to Gen-7 S9-CG+AsymKV(min_hw=24) Champion!
    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s9_asymkv_champ",
    )
    try:
        # 1. Exact in-place parameter & GroupNorm preservation + all Wave-3/4 hooks installed
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == orig_gn_count
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        asym_blocks = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVHybridBlock)]
        assert len(asym_mixers) == 4
        assert len(asym_blocks) == 4
        for mx in asym_mixers:
            assert int(getattr(mx, "_asymkv_min_hw", 0)) == 24
            assert mx._should_use_asym_kv((8, 16, 16), is_causal=None, attn_mask=None, external_kv=None) is False
            assert mx._should_use_asym_kv((8, 24, 24), is_causal=None, attn_mask=None, external_kv=None) is True
            assert mx._should_use_asym_kv((8, 32, 32), is_causal=None, attn_mask=None, external_kv=None) is True

        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.ema.update_every == 4
        assert handle.trunk_cg_stats()["enabled"] is True

        # 2. Verify 256^2 (`Hp=Wp=16 < min_hw=24`) dense P0-K3 fwd+bwd path under eager guard (0 recompiles)
        train_512 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=19
        )
        train_256 = resize_vos_batch_hw(train_512[0], 256, 256)
        train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

        c_before_256 = dynamo_compile_count()
        with handle.eval_guard():
            handle.model.train()
            handle.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_256 = handle.model(train_256.frames, train_256.prompt_mask.contiguous(), return_aux=False)
                loss_256 = out_256["mask_logits"].float().square().mean()
            loss_256.backward()
            assert math.isfinite(float(loss_256.detach().item()))
            handle.optimizer.zero_grad(set_to_none=True)
        assert dynamo_compile_count() == c_before_256
        assert handle.trunk_cg_stats()["total_captures"] == 0

        # 3. Stage-1 (384^2) -> Stage-2 (512^2) ProgRes + variable-aspect eval + BF16 cooldown + EMA restore
        step = 0
        c_s1_lock = 0
        for i in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
            lv = run_train_step(handle, train_384[i % len(train_384)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
            if i == 1:
                c_s1_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_s1_lock == 0

        c_s2_lock = 0
        for i in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
            lv = run_train_step(handle, train_512[i % len(train_512)], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
            if i == 1:
                c_s2_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_s2_lock == 0

        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        # Step-90% BF16 cooldown -> 0 Dynamo recompiles + clean TrunkCUDAGraph stage switch
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_512[i % len(train_512)], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        cg_stats = handle.trunk_cg_stats()
        assert cg_stats["active_stages"] == 1
        assert cg_stats["total_stage_evictions"] >= 2  # 384^2 -> 512^2 FP8 -> 512^2 BF16!
        assert cg_stats["total_replays"] > 0

        # Bit-exact EMA swap_in -> eval -> swap_out restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s9_sprint_2h4g2a_full_lifecycle_real_data() -> None:
    """Verify Gen-7 `s9_sprint_2h4g2a` (`corrgdn2_sprint_2h4g2a_2048_l8` + `SPRINT-VOS` + `fused_gn_gelu`
    + `TrunkCUDAGraph`, ZERO `RMSNorm2D`!) across 384^2 -> 512^2 -> variable-aspect eval ->
    SPRINT->Dense 20% cooldown -> Step-90% BF16 cooldown -> ShardedEMA bit-exact restore.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="s9_sprint_2h4g2a",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        sprint_dense_cooldown_steps=2,
        cooldown_steps=2,
        seed=42,
    )
    assert rep["model_preset"] == "corrgdn2_sprint_2h4g2a_2048_l8"
    assert rep["n_groupnorms"] == 17
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["val_eval_cg_captures_delta"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["sprint_was_active"] is True
    assert rep["sprint_cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_recompiles"] == 0
    assert rep["trunk_cg_stats"]["enabled"] is True
    assert rep["trunk_cg_stats"]["active_stages"] == 1
    assert rep["trunk_cg_stats"]["total_stage_evictions"] >= 3  # 384^2 -> 512^2 sparse -> 512^2 dense -> 512^2 BF16!
    assert rep["trunk_cg_stats"]["total_replays"] > 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0


@requires_staged_data
def test_s9_ult2_nvfp4_cudnn_fp8_full_lifecycle_real_data() -> None:
    """Verify #1 ALL-TIME CHAMPION `s9_ult2_nvfp4_cudnn_fp8` (`ec5f145`: `corrgdn2_sprint_2h4g2a_2048_l8`
    + `SPRINT-VOS` + `P1-K6` `fused_gn_gelu` + `NVFP4 blocks[0..6] (min_m=10000)` + `cuDNN 9.26 FP8 SDPA`
    + `TrunkCUDAGraph`, ZERO `RMSNorm2D`!) across 384^2 -> 512^2 -> variable-aspect eval ->
    SPRINT->Dense cooldown -> Step-90% FP8+NVFP4+cuDNN-FP8->BF16 cooldown -> ShardedEMA restore.
    """
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod

    torch.cuda.empty_cache()
    gc.collect()

    orig_sv_fn = _sv_mod._fa3d_sparse_post_qkv
    orig_cg_fn = _tcg_mod._fa3d_sparse_post_qkv

    rep = run_full_lifecycle_verification(
        preset="s9_ult2_nvfp4_cudnn_fp8",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        sprint_dense_cooldown_steps=2,
        cooldown_steps=2,
        seed=42,
    )
    assert rep["model_preset"] == "corrgdn2_sprint_2h4g2a_2048_l8"
    assert rep["n_groupnorms"] == 17
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["val_eval_cg_captures_delta"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["sprint_was_active"] is True
    assert rep["sprint_cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_info"]["cudnn_fp8_toggled"] == 2
    assert rep["cooldown_recompiles"] == 0
    assert rep["trunk_cg_stats"]["enabled"] is True
    assert rep["trunk_cg_stats"]["active_stages"] == 1
    assert rep["trunk_cg_stats"]["total_stage_evictions"] >= 3
    assert rep["trunk_cg_stats"]["total_replays"] > 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
    # Scoped SPRINT cuDNN FP8 bridge must restore module globals cleanly on exit!
    assert _sv_mod._fa3d_sparse_post_qkv is orig_sv_fn
    assert _tcg_mod._fa3d_sparse_post_qkv is orig_cg_fn


@requires_staged_data
def test_s10_lossless_one_line_dropin_and_opt_wave3_real_data() -> None:
    """Verify #1 ALL-TIME Pure-Lossless 1-line drop-in `preset='s10_lossless'` (`7285e23`+`bba28c3`+`b3e4db7`)
    on vanilla `train_vos.py` objects:
      - 100% of `nn.Parameter` IDs & all `17/17` `nn.GroupNorm` preserved in-place (`0` `RMSNorm2D`),
      - `stem_decoder_wave5` + `fused_gn_gelu` + `opt_wave3_syrk_ns` + `TrunkCUDAGraph` all active,
      - finite real `512^2` steps -> variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval
        recompiles, `0` extra CG captures) -> BF16 cooldown (`fp8_toggled == 48`, `0` recompiles) ->
        `0.0` bit-exact EMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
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
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))
    assert orig_gn_count == 17

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s10_lossless",
    )
    try:
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        assert handle.meta["stem_decoder_wave5"]["patched_sobel_convex_fused"] >= 1
        assert handle.meta["stem_decoder_wave5"]["patched_decoders_interp"] >= 1
        assert handle.meta["opt_wave3_syrk_ns"]["patched_count"] >= 1
        assert handle.meta["opt_wave3_syrk_ns"]["mode"] == "auto"
        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.trunk_cg_stats()["enabled"] is True

        train_512 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=23
        )
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

        c_lock = 0
        for s in range(1, 5):
            sc = apply_annealed_loss_scalars(handle.criterion, float(s - 1) / 10.0)
            lv = run_train_step(
                handle, train_512[s % len(train_512)], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(lv)
            if s == 2:
                c_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_lock == 0
        assert handle.trunk_cg_stats()["total_replays"] > 0

        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["okls_refreshed"] >= 1
        for s in range(5, 7):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * (s - 5))
            lv = run_train_step(
                handle, train_512[s % len(train_512)], step=s, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s10_ult3_and_ult5_t16_interleave_lifecycle_real_data() -> None:
    """Verify #1 ALL-TIME 5/5 `T=8` (`s10_ult3_nvfp4_dense_asymkv`) & #1 ALL-TIME Unified `T=8+T=16`
    (`s10_ult5_nvfp4_dense_asymkv_t16`) literal 1-line post-optimizer drop-in on vanilla `corrgdn2_v2_2048_l8`:
      - 100% `nn.Parameter` IDs & `17/17` `nn.GroupNorm` preserved (`0` `RMSNorm2D`),
      - `7` `NVFP4ReLU2MLP` (`min_m=10000`, `block 7` MXFP8), `4` `FusedAsymKVFlashAttention3D` (`min_hw=24`),
        `3` `_FusedAsymKVNorm2NVFP4HybridBlock` MRO upgrades (idempotent on repeated pre-opt calls!),
      - `4` `cuDNN 9.26 FP8 SDPA` mixers unlocking BOTH `(8200, 2824)` [`T=8`] AND `(16392, 4872)` [`T=16`],
      - `TrunkCUDAGraph(max_cached_stages=2)` + `FastVOSLossV2Wave3(max_graph_entries=4)`:
        interleaved `512^2 T=8 (B=4)` <-> `512^2 T=16 (B=2)` retains `active_stages == 2` with
        **`0` stage evictions** and **`0` Dynamo recompiles** during interleaving!
      - variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval recompiles, `0` extra CG captures),
      - Step-90% BF16 cooldown (`fp8=48, nvfp4=7, cudnn_fp8=4, okls>=1`, `0` recompiles),
      - `0.0` bit-exact ShardedEMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        FusedAsymKVFlashAttention3D,
        FusedAsymKVHybridBlock,
    )
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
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
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]

    # Verify idempotency when calling `apply_walnut_pre_opt_stack(..., preset="s10_ult3_nvfp4_dense_asymkv")`
    # followed by 1-line `apply_walnut_speedup_stack(..., preset="s10_ult5_nvfp4_dense_asymkv_t16")`!
    pre_meta = apply_walnut_pre_opt_stack(raw_model, preset="s10_ult3_nvfp4_dense_asymkv")
    assert pre_meta["asymkv_nvfp4_blocks_upgraded"] == 3

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s10_ult5_nvfp4_dense_asymkv_t16",
    )
    try:
        # 1. Exact param identity, GroupNorm, NVFP4, AsymKV MRO, cuDNN FP8 SDPA, S10, opt_wave3, & CG capacity!
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
        assert len(nvfp4_mods) == 7
        assert all(int(m.nvfp4_min_m) == 10000 for m in nvfp4_mods)

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        assert len(asym_mixers) == 4
        for mx in asym_mixers:
            assert int(getattr(mx, "_asymkv_min_hw", 0)) == 24
            assert getattr(mx, "cudnn_fp8_attn_active", False) is True
            kv_ls = getattr(mx, "_cudnn_fp8_static_kv_ls", frozenset())
            assert 2824 in kv_ls and 4872 in kv_ls

        mro_blocks = [
            m
            for m in handle.raw_model.modules()
            if isinstance(m, FusedAsymKVHybridBlock) and isinstance(m, FusedNorm2NVFP4HybridBlock)
        ]
        assert len(mro_blocks) == 3
        assert handle.meta["asymkv_nvfp4_blocks_upgraded"] == 3
        assert handle.meta["opt_wave3_syrk_ns"]["patched_count"] >= 1
        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert handle.meta["vos_loss_wave3"]["max_graph_entries"] == 4
        assert handle.raw_model._trunk_cg_mgr.max_cached_stages == 2  # type: ignore[attr-defined]

        # 2. Build real `512^2 T=8 (B=4)` AND real `512^2 T=16 (B=2)` batches
        train_t8 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=29
        )
        b0 = train_t8[0]
        train_t16 = VOSBatch(
            frames=torch.cat([b0.frames[:2], b0.frames[2:4]], dim=1).contiguous(),
            prompt_mask=b0.prompt_mask[:2].contiguous(),
            target_masks=torch.cat([b0.target_masks[:2], b0.target_masks[2:4]], dim=1).contiguous(),
            valid_frame_mask=torch.cat([b0.valid_frame_mask[:2], b0.valid_frame_mask[2:4]], dim=1).contiguous(),
            present_mask=torch.cat([b0.present_mask[:2], b0.present_mask[2:4]], dim=1).contiguous(),
            ignore_pixel_mask=(
                torch.cat([b0.ignore_pixel_mask[:2], b0.ignore_pixel_mask[2:4]], dim=1).contiguous()
                if b0.ignore_pixel_mask is not None
                else None
            ),
            sample_weights=b0.sample_weights[:2].contiguous(),
            dataset_ids=b0.dataset_ids[:2].contiguous(),
            is_pad=b0.is_pad[:2].contiguous() if b0.is_pad is not None else None,
        )

        # Warm up BOTH `512^2 T=8` (3 steps -> captured) AND `512^2 T=16` (3 steps -> captured)
        step = 0
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t8[step % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t16, step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_pre_interleave = handle.trunk_cg_stats()
        assert cg_pre_interleave["active_stages"] == 2
        evictions_before = int(cg_pre_interleave["total_stage_evictions"])
        captures_before = int(cg_pre_interleave["total_captures"])
        c_before_interleave = dynamo_compile_count()

        # Interleave T=8 -> T=16 -> T=8 -> T=16: MUST hit ZERO recompiles, ZERO new captures, ZERO evictions!
        for batch_cur in (train_t8[0], train_t16, train_t8[1], train_t16):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, batch_cur, step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_post_interleave = handle.trunk_cg_stats()
        assert dynamo_compile_count() == c_before_interleave
        assert cg_post_interleave["active_stages"] == 2
        assert int(cg_post_interleave["total_stage_evictions"]) == evictions_before
        assert int(cg_post_interleave["total_captures"]) == captures_before
        assert int(cg_post_interleave["total_replays"]) > int(cg_pre_interleave["total_replays"])

        # 3. Variable-aspect `eval_eager_guard` -> 0 cache delta, 0 recompiles, 0 extra CG captures
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]
        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        # 4. Step-90% BF16 cooldown -> toggles 48 FP8 + 7 NVFP4 + 4 cuDNN FP8 SDPA + OKLS flush, 0 recompiles!
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["cudnn_fp8_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_t8[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        # 5. Bit-exact ShardedEMA restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s14_lossless_and_q1_ult5_t16_one_line_dropin_real_data() -> None:
    """Verify Gen 8B `s14_lossless` (pure lossless `S14-CG L2 + Q4 + OptW4`) AND `s14_q1_ult5_t16`
    (1-line post-optimizer drop-in `S14-CG Q1 + Wave-6A + AsymKV + cuDNN FP8 + Q2/Q3/Q4 + S11 + OptW4`)
    on live `1716a62` `corrgdn2_v2_2048_l8` with real staged `/dev/shm/gb300_vos` clips:
      - 100% `nn.Parameter` IDs & `17/17` original `nn.GroupNorm` preserved (`0` `RMSNorm2D`),
      - `VOSLossQ4` active (`0` Loss CUDAGraphs!), `opt_wave4_okls_tma_syrk` active,
      - `s14_q1_ult5_t16`: `7` Wave-6A NVFP4 MLPs (`min_m=10k`, `block 7` MXFP8), `6` Q1 NVFP4 QKV/O
        interior blocks (`1..6`), `4` cuDNN FP8 SDPA (`2824` & `4872`), `TrunkCUDAGraph(max_cached_stages=2)`
        with `0` evictions & `0` recompiles across `T=8 <-> T=16` interleave,
      - `reset_nvfp4_amax_rings()` resets `mlp==7, qkv==6`, `eval_eager_guard` `0` cache delta / `0` recompiles,
      - Step-90% BF16 cooldown toggles `fp8=48, nvfp4=7, nvfp4_qkv=6, cudnn_fp8=4, okls>=1` (`0` recompiles),
      - bit-exact `0.0` ShardedEMA live weight restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    train_t8 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=31
    )
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    # --- Part A: Pure Lossless `s14_lossless` smoke & cooldown contract ---
    h_l2 = build_walnut_training_stack(
        preset="s14_lossless",
        model_preset="corrgdn2_v2_2048_l8",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
    )
    try:
        assert sum(1 for m in h_l2.raw_model.modules() if isinstance(m, nn.GroupNorm)) == 17
        assert not any(type(m).__name__ == "RMSNorm2D" for m in h_l2.raw_model.modules())
        assert not any(isinstance(m, NVFP4ReLU2MLP) for m in h_l2.raw_model.modules())
        assert isinstance(h_l2.criterion, VOSLossQ4)
        assert h_l2.meta["wave7_l2_crossblock"]["mode"] == "l2"
        assert h_l2.meta["wave7_l2_crossblock"]["q1_nvfp4_blocks"] == 0
        assert h_l2.meta["native_crossblock_l2_enabled"] is True
        assert h_l2.meta["opt_wave4_okls_tma_syrk"].patched_count >= 1
        assert h_l2.trunk_cg_stats()["enabled"] is True
        for s in range(1, 4):
            sc = apply_annealed_loss_scalars(h_l2.criterion, float(s - 1) / 10.0)
            lv = run_train_step(h_l2, train_t8[s % 2], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert h_l2.trunk_cg_stats()["total_replays"] > 0
        cd_l2 = h_l2.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd_l2["fp8_toggled"] == 48
        assert cd_l2["nvfp4_toggled"] == 0
        assert cd_l2["nvfp4_qkv_toggled"] == 0
    finally:
        h_l2.clear_trunk_graphs()
        del h_l2
        torch.cuda.empty_cache()
        gc.collect()

    # --- Part B: Literal 1-line post-optimizer drop-in `s14_q1_ult5_t16` (`T=8 <-> T=16` interleave) ---
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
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
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)
    orig_param_ids = [id(p) for p in raw_model.parameters()]

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s14_q1_ult5_t16",
    )
    try:
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
        assert len(nvfp4_mods) == 7
        assert all(int(m.nvfp4_min_m) == 10000 for m in nvfp4_mods)
        assert handle.meta["wave7_q1_nvfp4_qkv"]["mode"] == "q1"
        assert handle.meta["wave7_q1_nvfp4_qkv"]["q1_nvfp4_blocks"] == 6
        assert handle.meta["native_crossblock_l2_enabled"] is True

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        assert len(asym_mixers) == 4
        for mx in asym_mixers:
            assert getattr(mx, "cudnn_fp8_attn_active", False) is True
            kv_ls = getattr(mx, "_cudnn_fp8_static_kv_ls", frozenset())
            assert 2824 in kv_ls and 4872 in kv_ls

        assert isinstance(handle.criterion, VOSLossQ4)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.meta["opt_wave4_okls_tma_syrk"].patched_count >= 1
        assert handle.raw_model._trunk_cg_mgr.max_cached_stages == 2  # type: ignore[attr-defined]

        b0 = train_t8[0]
        train_t16 = VOSBatch(
            frames=torch.cat([b0.frames[:2], b0.frames[2:4]], dim=1).contiguous(),
            prompt_mask=b0.prompt_mask[:2].contiguous(),
            target_masks=torch.cat([b0.target_masks[:2], b0.target_masks[2:4]], dim=1).contiguous(),
            valid_frame_mask=torch.cat([b0.valid_frame_mask[:2], b0.valid_frame_mask[2:4]], dim=1).contiguous(),
            present_mask=torch.cat([b0.present_mask[:2], b0.present_mask[2:4]], dim=1).contiguous(),
            ignore_pixel_mask=(
                torch.cat([b0.ignore_pixel_mask[:2], b0.ignore_pixel_mask[2:4]], dim=1).contiguous()
                if b0.ignore_pixel_mask is not None
                else None
            ),
            sample_weights=b0.sample_weights[:2].contiguous(),
            dataset_ids=b0.dataset_ids[:2].contiguous(),
            is_pad=b0.is_pad[:2].contiguous() if b0.is_pad is not None else None,
        )

        # Warm up BOTH T=8 and T=16 stages, exercising `reset_nvfp4_amax_rings()` at the stage transition!
        step = 0
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t8[step % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        ring_info = handle.reset_nvfp4_amax_rings()
        assert ring_info["mlp_rings_reset"] == 7
        assert ring_info["qkv_rings_reset"] == 6

        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t16, step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_pre = handle.trunk_cg_stats()
        assert cg_pre["active_stages"] == 2
        ev_before = int(cg_pre["total_stage_evictions"])
        cap_before = int(cg_pre["total_captures"])
        c_before_il = dynamo_compile_count()

        # Interleave T=8 <-> T=16: ZERO recompiles, ZERO new captures, ZERO evictions!
        for batch_cur in (train_t8[0], train_t16, train_t8[1], train_t16):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, batch_cur, step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_post = handle.trunk_cg_stats()
        assert dynamo_compile_count() == c_before_il
        assert cg_post["active_stages"] == 2
        assert int(cg_post["total_stage_evictions"]) == ev_before
        assert int(cg_post["total_captures"]) == cap_before
        assert int(cg_post["total_replays"]) > int(cg_pre["total_replays"])

        # Variable-aspect eval_eager_guard: 0 cache delta, 0 recompiles, 0 extra CG captures
        cg_val_before = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_val_before

        # Step-90% BF16 cooldown: toggles 48 FP8 + 7 NVFP4 MLP + 6 NVFP4 QKV + 4 cuDNN FP8 SDPA, 0 recompiles!
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["cudnn_fp8_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_t8[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        # Bit-exact ShardedEMA restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_gen8b_ddp_nocg_presets_on_1716a62_ptrbank_ps4x_real_data() -> None:
    """Verify Gen 8B `8x B300` DDP-native zero-CUDAGraph presets (`gen8b_ddp_l2_nocg` & `gen8b_ddp_q1_nocg`)
    on live `1716a62` `PS4x` & `PtrBank+PS4x` (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`) models:
      - Literal 1-line post-optimizer drop-in (`100%` `nn.Parameter` IDs preserved),
      - ALL original `nn.GroupNorm` intact (`0` `RMSNorm2D`),
      - **ZERO TrunkCUDAGraphs (`enabled is False`) AND ZERO Loss CUDAGraphs (`VOSLossQ4`)**,
      - `ps4x_sobel_wave8` active with contiguous `weight_net[0].conv.weight` (`0` DDP `reducer.cpp:337` warnings!),
      - `ptr_distractor_mfbank_wave8` (`patched_native_ptr_banks == 1`, `0` added params) COMPOSING natively
        with `mfbank_corr_q2_wave7` (`patched_mf_bank == 1`, `patched_mid_corr_v3 == 1`),
      - `distractor_loss_weight=0.20` with live `distractor_mask` flowing through `VOSLossQ4`,
      - `384^2 -> 512^2` ProgRes + `reset_nvfp4_amax_rings()` + variable-aspect `eval_eager_guard`
        (`0` cache delta, `0` recompiles) + Step-90% BF16 cooldown (`0` recompiles) + `0.0` EMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SobelS4PixelShuffle4x, build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    train_512 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=37
    )
    train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    # --- Part A: `gen8b_ddp_l2_nocg` (Pure Lossless DDP-native on `PS4x + MFBank`) ---
    h_l2 = build_walnut_training_stack(
        preset="gen8b_ddp_l2_nocg",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
    )
    try:
        assert h_l2.trunk_cg_stats()["enabled"] is False
        assert isinstance(h_l2.criterion, VOSLossQ4)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in h_l2.raw_model.modules())
        assert not any(isinstance(m, NVFP4ReLU2MLP) for m in h_l2.raw_model.modules())
        assert h_l2.meta["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
        ps4x_mods = [m for m in h_l2.raw_model.modules() if isinstance(m, SobelS4PixelShuffle4x)]
        assert len(ps4x_mods) == 1
        assert ps4x_mods[0].weight_net[0].conv.weight.is_contiguous()
        for s in range(1, 3):
            sc = apply_annealed_loss_scalars(h_l2.criterion, float(s - 1) / 10.0)
            lv = run_train_step(h_l2, train_512[s % 2], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        cd_l2 = h_l2.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd_l2["fp8_toggled"] == 48
        assert cd_l2["nvfp4_toggled"] == 0
        assert cd_l2["nvfp4_qkv_toggled"] == 0
    finally:
        del h_l2
        torch.cuda.empty_cache()
        gc.collect()

    # --- Part B: Literal 1-line `gen8b_ddp_q1_nocg` on live `1716a62` `PtrBank + PS4x` + `L_dist_margin` ---
    raw_model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        fov_norm_rope=True,
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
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
        distractor_loss_weight=0.20,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)
    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="gen8b_ddp_q1_nocg",
    )
    assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
    gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
    assert len(gns) == orig_gn_count and orig_gn_count >= 16
    assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
    assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
    # ZERO CUDAGraphs in DDP-native preset!
    assert handle.trunk_cg_stats()["enabled"] is False
    assert isinstance(handle.criterion, VOSLossQ4)
    # Full PS4x-W8 (0 DDP stride warnings!) + PtrBank-W8 + Q2 composition!
    assert handle.meta["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
    ps4x_mods = [m for m in handle.raw_model.modules() if isinstance(m, SobelS4PixelShuffle4x)]
    assert len(ps4x_mods) == 1
    assert ps4x_mods[0].weight_net[0].conv.weight.is_contiguous()
    assert handle.meta["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
    assert handle.meta["ptr_distractor_mfbank_wave8"]["added_params"] == 0
    assert handle.meta["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 1
    q2_meta = handle.meta["mfbank_corr_q2_wave7"]
    # `bb0530a` Gen 10 multi-object V3 mid-corr forward stays native (fail-safe skip).
    assert q2_meta["patched_mid_corr_v3"] + q2_meta.get("skipped_mid_corr_v3_gen10", 0) == 1
    assert handle.meta["wave7_q1_nvfp4_qkv"]["q1_nvfp4_blocks"] == 6
    assert handle.meta["native_crossblock_l2_enabled"] is True

    # Attach non-trivial distractor_mask to verify `L_dist_margin` end-to-end through `run_train_step` + `VOSLossQ4`!
    for b_list in (train_384, train_512):
        for b in b_list:
            b.distractor_mask = (b.target_masks == 0) & (torch.rand_like(b.target_masks.float()) < 0.05)

    step = 0
    c_s1_lock = 0
    for i in range(3):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
        lv = run_train_step(handle, train_384[i % 2], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
        if i == 1:
            c_s1_lock = dynamo_compile_count()
    assert dynamo_compile_count() - c_s1_lock == 0

    ring_info = handle.reset_nvfp4_amax_rings()
    assert ring_info["mlp_rings_reset"] == 7
    assert ring_info["qkv_rings_reset"] == 6

    c_s2_lock = 0
    for i in range(3):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
        lv = run_train_step(handle, train_512[i % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
        if i == 1:
            c_s2_lock = dynamo_compile_count()
    assert dynamo_compile_count() - c_s2_lock == 0

    v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
    assert v_res["cache_delta"] == 0
    assert v_res["eval_recompiles"] == 0

    c_before_cd = dynamo_compile_count()
    cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert cd["nvfp4_qkv_toggled"] == 6
    assert cd["cudnn_fp8_toggled"] == 4
    assert cd["okls_refreshed"] >= 1
    for i in range(2):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
        lv = run_train_step(handle, train_512[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
    assert dynamo_compile_count() == c_before_cd

    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    ema_v = evaluate_val_batches_eager(
        handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
    )
    assert ema_v["swapped_ema_or_swa"] is True
    assert ema_v["cache_delta"] == 0
    for p, orig in zip(handle.raw_model.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)


def test_gen9_s16_helpers_and_hooks_cpu() -> None:
    """CPU unit test for Gen 9 `S16` drop-in helpers: `nvfp4_min_m=8000`, `S15b` cooldown/ring reset,
    `VOSLossGen9V2` base scalar annealing unwrap, `HexaPowerEMASWA` `ema_or_swa_eval_context`, and
    `WalnutStackHandle.attach_ddp_bf16_zclip_hook`.
    """
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa
    from gb300_speedup_lab.walnut_dropin import WalnutStackHandle
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import _resolve_nvfp4_min_m
    from second_opt.vos.metrics import VOSLoss

    # 1. Gen 9 Q1-v2 Hybrid defaults to `nvfp4_min_m=8000` (256^2 unlock); `s16_gen9_dense_cg` stays `10000`
    assert _resolve_nvfp4_min_m(resolve_preset_features("s18_pure_gen9_ddp"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s18_pure_gen9_q1v2_cg"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s17_pure_gen9_ddp"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s17_pure_gen9_q1v2_cg"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s17_gen9_gluon_ddp"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s16_gen9_full_ddp"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s16_gen9_q1v2_cg"), None) == 8000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s16_gen9_dense_cg"), None) == 10000

    # 2. `reset_nvfp4_amax_rings` & `set_cooldown_bf16` also reset/toggle S15b rings & active flags!
    class _MockS15Mixer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s15_fp8_sdpa_active = True
            self.register_buffer("_s15_fp8_sdpa_amax_ring", torch.ones(4, 4, dtype=torch.float32), persistent=False)

    root = nn.Module()
    root.m0 = _MockS15Mixer()
    root.m1 = _MockS15Mixer()
    r_info = reset_nvfp4_amax_rings(root)
    assert r_info["s15_rings_reset"] == 2
    assert r_info["total"] == 2
    assert float(root.m0._s15_fp8_sdpa_amax_ring.abs().sum().item()) == 0.0
    cd_off = set_cooldown_bf16(root, enabled=False, flush_okls=False)
    assert cd_off["s15_fp8_sdpa_toggled"] == 2
    assert root.m0.s15_fp8_sdpa_active is False and root.m1.s15_fp8_sdpa_active is False
    cd_on = set_cooldown_bf16(root, enabled=True, flush_okls=False)
    assert cd_on["s15_fp8_sdpa_toggled"] == 2
    assert root.m0.s15_fp8_sdpa_active is True and root.m1.s15_fp8_sdpa_active is True

    # 3. `apply_annealed_loss_scalars` unwraps `VOSLossGen9V2.base_criterion` cleanly
    base_crit = VOSLoss(loss_version="v2", distractor_loss_weight=0.15)
    g9_crit = VOSLossGen9V2(base_crit, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    sc = apply_annealed_loss_scalars(g9_crit, 0.90)
    assert abs(float(base_crit.ohem_top_frac) - sc["ohem_top_frac"]) < 1e-6
    assert abs(float(base_crit.aux_weight) - sc["aux_weight"]) < 1e-6

    # 4. `ema_or_swa_eval_context` works with `HexaPowerEMASWA` (pre-SWA yields False; post-SWA swaps & restores 0.0)
    tiny = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
    hexa = build_gen9_hexa_ema_swa(tiny, preset="gen9_cd10", shard_ema=False, update_every=1, lazy_swa=True)
    # `#547` P2 regression: pre-SWA `swa_95` and 3-tuple blend MUST yield `False` instead of raising RuntimeError!
    live_init = [p.detach().clone() for p in tiny.parameters()]
    with ema_or_swa_eval_context(hexa, sigma="swa_95") as sw_early:
        assert sw_early is False
    with ema_or_swa_eval_context(hexa, sigma=("ema_0.030", "swa_95", 0.5)) as sw_blend_early:
        assert sw_blend_early is False
    for p, orig in zip(tiny.parameters(), live_init):
        assert torch.equal(p.detach(), orig)

    with torch.no_grad():
        for p in tiny.parameters():
            p.add_(0.25)
    hexa.update(1, progress=0.96)
    with torch.no_grad():
        for p in tiny.parameters():
            p.add_(0.50)
    live_snap = [p.detach().clone() for p in tiny.parameters()]
    with ema_or_swa_eval_context(hexa) as swapped:
        assert swapped is True
        assert any(not torch.equal(p.detach(), orig) for p, orig in zip(tiny.parameters(), live_snap))
    for p, orig in zip(tiny.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)
    with ema_or_swa_eval_context(hexa, sigma=("ema_0.030", "swa_95", 0.5)) as swapped_b:
        assert swapped_b is True
        assert any(not torch.equal(p.detach(), orig) for p, orig in zip(tiny.parameters(), live_snap))
    for p, orig in zip(tiny.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)

    # 4b. `#547` P2 regression: `swa_total_steps` populates `HexaPowerEMASWA.swa_start_steps` so `update(step)` activates SWA with `progress=None`!
    from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import _install_configured_ema_or_swa

    ema_ctx = SpeedupContext(enabled=["hexa_power_ema_swa"], model=tiny)
    _install_configured_ema_or_swa(
        ema_ctx,
        tiny,
        ema_mode=None,
        ema_update_every=1,
        swa_preset="swa_85",
        swa_total_steps=100,
        swa_start_step=None,
        hexa_preset="gen9_cd10",
    )
    assert ema_ctx.ema.swa_start_steps["swa_85"] == 85
    assert ema_ctx.ema.swa_start_steps["swa_90"] == 90
    assert ema_ctx.ema.swa_start_steps["swa_95"] == 95
    ema_ctx.ema.update(96)  # progress=None (PipelinedHybridOptimizer.step_async path!)
    assert ema_ctx.ema.swa_counts["swa_95"] == 1
    assert ema_ctx.ema.swa_counts["swa_90"] == 1
    assert ema_ctx.ema.swa_counts["swa_85"] == 1

    # 4c. `#547` P1 regression: `gen9_q1_v2_hybrid` MUST NOT overwrite an already-seeded per-rank NVFP4 SR RNG!
    from second_opt.vos import nvfp4_mlp as _nvfp4_mlp_mod

    prev_seeded = bool(_nvfp4_mlp_mod._SR_RANK_SEEDED)
    prev_counter = int(_nvfp4_mlp_mod._SR_STEP_COUNTER)
    try:
        expected_counter = int(_nvfp4_mlp_mod.seed_nvfp4_sr_rank(5, 1337))
        apply_walnut_pre_opt_stack(
            nn.Sequential(nn.Linear(8, 8)),
            preset=None,
            features=["gen9_q1_v2_hybrid"],
            fp8_enabled=False,
        )
        assert bool(_nvfp4_mlp_mod._SR_RANK_SEEDED) is True
        assert int(_nvfp4_mlp_mod._SR_STEP_COUNTER) == expected_counter
    finally:
        _nvfp4_mlp_mod._SR_RANK_SEEDED = prev_seeded
        _nvfp4_mlp_mod._SR_STEP_COUNTER = prev_counter

    # 5. `WalnutStackHandle.attach_ddp_bf16_zclip_hook` registers comm hook cleanly on DDP-like wrapper
    class _MockDDP(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.module = mod
            self.registered_hook = None
            self.registered_state = None

        def register_comm_hook(self, state, hook) -> None:
            self.registered_state = state
            self.registered_hook = hook

    ddp_wrap = _MockDDP(tiny)
    h = WalnutStackHandle(model=tiny, raw_model=tiny)
    st = h.attach_ddp_bf16_zclip_hook(ddp_wrap, deterministic_norm=True)
    assert h.ddp_zclip_hook is st
    assert ddp_wrap.registered_state is st
    assert callable(ddp_wrap.registered_hook)
    assert h.meta["ddp_bf16_zclip_hook"]["attached"] is True
    assert h.meta["ddp_bf16_zclip_hook"]["expected_trainable_numel"] == sum(p.numel() for p in tiny.parameters())


    # 6. `apply_walnut_pre_opt_stack` must dispatch BOTH `hyena_640_wave10` and `gluon_nvfp4_hyena_sm103`,
    #    and ALWAYS wrap Gluon strictly ON TOP of Wave-10 (`512^2` -> Gluon, `640^2` -> Wave-10) even across 2 calls!
    from second_opt.vos.hyena_nd import HyenaND3D
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import _gluon_hyena_forward_from_qkv
    from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import _w10_hyena_forward_from_qkv

    h_one = HyenaND3D(d_model=64, kernel_groups=8, l_cache=(2, 8, 8), film_mode="none", backend="pytorch")
    pre_both = apply_walnut_pre_opt_stack(
        h_one,
        preset=None,
        features=["gluon_nvfp4_hyena_sm103", "hyena_640_wave10"],  # deliberately reversed input order!
        fp8_enabled=False,
    )
    assert "hyena_640_wave10" in pre_both["applied_pre_opt"]
    assert "gluon_nvfp4_hyena_sm103" in pre_both["applied_pre_opt"]
    assert pre_both["hyena_640_wave10"]["patched"] == 1
    assert pre_both["gluon_nvfp4_hyena_sm103"]["hyena_patched"] == 1
    assert h_one._forward_from_qkv.__func__ is _gluon_hyena_forward_from_qkv
    # `bb0530a` Gen 10: upstream absorbed Wave-10, so the lab patch delegates and Gluon wraps the native class method.
    w10_or_native = (_w10_hyena_forward_from_qkv, HyenaND3D._forward_from_qkv)
    assert h_one._orig_gluon_forward_from_qkv.__func__ in w10_or_native
    if getattr(h_one, "_hyena_delegated_upstream_native", False):
        assert h_one._orig_gluon_forward_from_qkv.__func__ is HyenaND3D._forward_from_qkv

    # Out-of-order 2-call safety: Gluon first, then Wave-10 -> MUST re-layer Gluon on top of Wave-10!
    h_two = HyenaND3D(d_model=64, kernel_groups=8, l_cache=(2, 8, 8), film_mode="none", backend="pytorch")
    apply_walnut_pre_opt_stack(h_two, preset=None, features=["gluon_nvfp4_hyena_sm103"], fp8_enabled=False)
    pre_two = apply_walnut_pre_opt_stack(h_two, preset=None, features=["hyena_640_wave10"], fp8_enabled=False)
    assert pre_two["hyena_640_wave10"]["patched"] == 1
    assert pre_two["gluon_nvfp4_hyena_sm103"]["hyena_patched"] == 1
    assert h_two._forward_from_qkv.__func__ is _gluon_hyena_forward_from_qkv
    assert h_two._orig_gluon_forward_from_qkv.__func__ in w10_or_native
    if getattr(h_two, "_hyena_delegated_upstream_native", False):
        assert h_two._orig_gluon_forward_from_qkv.__func__ is HyenaND3D._forward_from_qkv
    # Toggle helper on WalnutStackHandle
    h_gl = WalnutStackHandle(model=h_two, raw_model=h_two)
    assert h_gl.set_gluon_sm103_enabled(False) == 1
    assert h_two._gluon_hyena_fft64_enabled is False
    assert h_gl.set_gluon_sm103_enabled(True) == 1
    assert h_two._gluon_hyena_fft64_enabled is True


@requires_cuda
def test_gen9_s16_2tap_devos_ic2_ptrbank_ddp_presets() -> None:
    """Fast (`<30s` GPU lock) live-`1716a62` `2-Tap+DeVOS+IC2+PtrBank` integration verification for Gen 9 `S16` presets:
      1. `s16_gen9_full_ddp` (`S16` + `Q1-v2 Hybrid skipA` + `S15b` + `G9-S3` + `VOSLossGen9V2` [pure `L_dist v2`]
         + `HexaPowerEMASWA` + `DDP BF16 ZClip`, `0` CG):
         - Verifies all 5 `S16` decoder patches + native `PtrBank` + `22/22` original `GroupNorm` (`0` `RMSNorm2D`),
         - Step-0 / Step-1 / Step-2 finite loss & finite non-zero gradients, `0` steady Dynamo recompiles,
         - `channels_last` stride preservation & `0` DDP grad-stride mismatches (`p.grad.stride() == p.stride()`),
         - `DDP BF16 ZClip` hook registration + zero-read hook norm path,
         - `reset_nvfp4_amax_rings()` (`mlp=7, qkv=6, s15=4`) + Step-90% BF16 cooldown (`0` recompiles!),
         - Variable-aspect `eval_eager_guard` (`0` recompiles, `0` cache delta) + `HexaPowerEMASWA` `0.0` restore!
      2. `s16_lossless_ddp` (`S16` + `Gen9 MXFP8-v2` + `G9-S3` + `Q4` + `DDP BF16 ZClip`, `0` CG, `0` NVFP4):
         - Verifies step-0 / step-1 finite loss + gradients, `0` DDP grad-stride mismatches, and `0` custom_op drift!
    """
    from second_opt.vos.data import VOSBatch
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    def _make_synth_batch(B: int, T: int, H: int, W: int, *, with_distractor: bool = True) -> VOSBatch:
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
        tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        tgt[:, :, :, H // 4 : (3 * H) // 5, W // 4 : (3 * W) // 5] = 1.0
        prompt = tgt[:, 0].clone()
        valid = torch.ones((B, T), device=dev, dtype=torch.bool)
        present = torch.ones((B, T), device=dev, dtype=torch.bool)
        ign = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool)
        sw = torch.ones((B,), device=dev, dtype=torch.float32)
        ds_ids = torch.zeros((B,), device=dev, dtype=torch.int64)
        is_pad = torch.zeros((B,), device=dev, dtype=torch.bool)
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=tgt,
            valid_frame_mask=valid,
            present_mask=present,
            ignore_pixel_mask=ign,
            sample_weights=sw,
            dataset_ids=ds_ids,
            is_pad=is_pad,
        )
        if with_distractor:
            dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
            dist[:, :, :, (3 * H) // 5 + 8 : (7 * H) // 8, (3 * W) // 5 + 8 : (7 * W) // 8] = 1.0
            batch.distractor_mask = dist  # type: ignore[attr-defined]
        return batch

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    batch_512 = _make_synth_batch(2, 8, 512, 512, with_distractor=True)
    batch_640 = _make_synth_batch(4, 8, 640, 640, with_distractor=True)  # B=4,T=8,D=2048 -> N_frames=65,536 > 65,535!
    batch_var = _make_synth_batch(2, 8, 320, 448, with_distractor=False)

    # --- Part 1: `s16_gen9_full_ddp` on live `1716a62` `2-Tap+DeVOS+IC2+PtrBank` @ `512^2` AND `640^2` (`B=4, N_frames=65,536`!) ---
    handle = build_walnut_training_stack(
        preset="s16_gen9_full_ddp",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs=ptr_2tap_kwargs,
        img_size=640,
        t_len=8,
        device=dev,
        seed=42,
        distractor_loss_weight=0.15,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        # 1a. Verify every Gen 9 S16 + `hyena_640_wave10` component & invariant
        assert handle.trunk_cg_stats()["enabled"] is False
        assert isinstance(handle.criterion, VOSLossGen9V2)
        assert isinstance(handle.ema, HexaPowerEMASWA)
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        from second_opt.vos.models import DecoderIterCorr2Pass
        from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import gen11_ic2_is_fp32_proto

        _exp_ic2 = 0 if gen11_ic2_is_fp32_proto(DecoderIterCorr2Pass) else 1
        s16_meta = handle.meta["gen9_decoder_2tap_ic2_fast"]
        assert s16_meta["patched_fpn_decoder"] == 1
        assert s16_meta["patched_convnext_s2"] == 2
        assert s16_meta["patched_devos_skip"] == 1
        assert s16_meta["patched_iter_corr"] == _exp_ic2
        assert s16_meta["patched_sobel_up2x"] == 1
        assert handle.meta["hyena_640_wave10"]["patched"] == 2
        assert handle.meta["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
        assert handle.meta["gen9_q1_v2_hybrid"]["gen9_q1_v2"]["blocks_patched"] == 8
        assert handle.meta["fa3d_fused_fp8_sdpa"]["patched"] == 4
        assert handle.meta["opt_wave5_gen9_okls"]["patched_count"] >= 1
        assert handle.meta["opt_wave5_gen9_okls"]["refresh_freq"] == 32
        assert handle.meta["opt_wave5_gen9_okls"]["max_chunks"] == 8
        assert handle.meta["vos_loss_gen9_v2"]["proto_loss_weight"] == 0.0
        assert handle.meta["vos_loss_gen9_v2"]["flicker_mask_weight"] == 0.0
        assert handle.meta["ddp_bf16_zclip_hook"]["armed"] is True
        assert handle.meta["native_crossblock_l2_enabled"] is True

        # 1b. Attach DDP BF16 ZClip hook onto a mock DDP wrapper (verifies safe solo fallback when hook didn't fire)
        class _MockDDP(nn.Module):
            def __init__(self, mod: nn.Module) -> None:
                super().__init__()
                self.module = mod
                self.hooks: list[tuple[object, object]] = []

            def register_comm_hook(self, state, hook) -> None:
                self.hooks.append((state, hook))

        mock_ddp = _MockDDP(handle.model)
        hook_state = handle.attach_ddp_bf16_zclip_hook(mock_ddp, deterministic_norm=True)
        assert len(mock_ddp.hooks) == 1 and mock_ddp.hooks[0][0] is hook_state

        # 1c. `512^2` Step-0, Step-1, Step-2: finite loss + finite non-zero grads + channels_last & DDP grad-stride check + 0 steady recompiles
        c_lock = 0
        for step_idx in (1, 2, 3):
            sc = apply_annealed_loss_scalars(handle.criterion, float(step_idx - 1) / 10.0)
            lv = run_train_step(
                handle,
                batch_512,
                step=step_idx,
                lr_scale=0.5,
                corr_aux_weight=sc["corr_aux_weight"],
                progress=0.50,
            )
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                n_grad = 0
                n_cl_4d = 0
                stride_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
                for pname, p in handle.raw_model.named_parameters():
                    if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                        n_cl_4d += 1
                    if p.grad is not None:
                        n_grad += 1
                        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}"
                        if p.grad.stride() != p.stride():
                            stride_mismatches.append((pname, tuple(p.stride()), tuple(p.grad.stride())))
                assert n_grad > 100
                assert n_cl_4d >= 10, f"Expected channels_last 4D conv weights preserved, got {n_cl_4d}"
                assert stride_mismatches == [], f"DDP grad stride mismatches @ 512^2: {stride_mismatches[:5]}"
            if step_idx == 2:
                c_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_lock == 0, "Unexpected steady recompile @ 512^2 on s16_gen9_full_ddp!"

        # 1d. NVFP4 + S15b ring reset & `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`!) Step-0/Step-1/Step-2 (`0` steady recompiles!)
        rings = handle.reset_nvfp4_amax_rings()
        assert rings["mlp_rings_reset"] == 7
        assert rings["qkv_rings_reset"] == 6
        assert rings["s15_rings_reset"] == 4
        c_640_lock = 0
        for i_640, step_idx in enumerate((4, 5, 6)):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.70 + 0.05 * i_640)
            lv640 = run_train_step(
                handle,
                batch_640,
                step=step_idx,
                lr_scale=0.5,
                corr_aux_weight=sc["corr_aux_weight"],
                progress=(0.96 if i_640 == 2 else 0.75),
            )
            assert math.isfinite(lv640) and lv640 > 0.0
            if i_640 == 0:
                mismatches_640 = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches_640 == [], f"Grad non-finite/stride mismatch @ 640^2: {mismatches_640[:5]}"
            if i_640 == 1:
                c_640_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_640_lock == 0, "Unexpected steady recompile @ 640^2 on s16_gen9_full_ddp!"

        # 1e. Step-90% BF16 cooldown @ `640^2` (`0` recompiles!)
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["s15_fp8_sdpa_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        lv_cd = run_train_step(handle, batch_640, step=7, lr_scale=0.25, progress=0.98)
        assert math.isfinite(lv_cd)
        assert dynamo_compile_count() == c_before_cd

        # 1f. Variable-aspect `eval_eager_guard` (`0` cache delta, `0` recompiles) + `HexaPowerEMASWA` bit-exact restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ev = evaluate_val_batches_eager(
            handle,
            [batch_512, batch_var],
            ["synth"],
            use_ema_or_swa=True,
            check_cache_zero_growth=True,
        )
        assert ev["swapped_ema_or_swa"] is True
        assert ev["cache_delta"] == 0
        assert ev["eval_recompiles"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
        del live_snap
    finally:
        del handle
        torch.cuda.empty_cache()
        gc.collect()

    # --- Part 2: `s16_lossless_ddp` on live `1716a62` `2-Tap+DeVOS+IC2+PtrBank` (`hyena_640_wave10`, `0` NVFP4, `0` FP8 SDPA, `0` CG!) ---
    h_ll = build_walnut_training_stack(
        preset="s16_lossless_ddp",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs=ptr_2tap_kwargs,
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        assert h_ll.trunk_cg_stats()["enabled"] is False
        assert isinstance(h_ll.criterion, VOSLossQ4)
        assert h_ll.meta["gen9_decoder_2tap_ic2_fast"]["patched_devos_skip"] == 1
        assert h_ll.meta["gen9_decoder_2tap_ic2_fast"]["patched_iter_corr"] == _exp_ic2
        assert h_ll.meta["hyena_640_wave10"]["patched"] == 2
        assert h_ll.meta["gen9_mxfp8_v2"]["blocks_patched"] == 8
        assert h_ll.meta["opt_wave5_gen9_okls"]["patched_count"] >= 1
        c_ll_lock = 0
        for step_idx in (1, 2, 3):
            lv = run_train_step(h_ll, batch_512, step=step_idx, lr_scale=0.5)
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                ll_mismatches = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in h_ll.raw_model.named_parameters()
                    if p.grad is not None and p.grad.stride() != p.stride()
                ]
                assert ll_mismatches == [], f"DDP grad stride mismatches on s16_lossless_ddp: {ll_mismatches[:5]}"
            if step_idx == 2:
                c_ll_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_ll_lock == 0, "Unexpected steady recompile on s16_lossless_ddp!"
        cd_ll = h_ll.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd_ll["fp8_toggled"] == 48
        assert cd_ll["nvfp4_toggled"] == 0
        assert cd_ll["nvfp4_qkv_toggled"] == 0
        # `bb0530a` Gen 10: every upstream `FlashAttention3D` natively carries `s15_fp8_sdpa_active` (ctor flag), so the
        # cooldown toggle counts the native attention mixers even on the lossless (non-S15-patched) preset.
        n_native_s15 = len(
            {id(m) for m in h_ll.raw_model.modules() if "s15_fp8_sdpa_active" in vars(m) and not hasattr(m, "_orig_s15_use_fp8_sdpa")}
        )
        assert cd_ll["s15_fp8_sdpa_toggled"] == n_native_s15
    finally:
        del h_ll
        torch.cuda.empty_cache()
        gc.collect()


@requires_cuda
def test_gen9_s17_gluon_ddp_2tap_devos_ic2_ptrbank_gpu() -> None:
    """Fast (`<30s` GPU lock) live-`1716a62` `2-Tap+DeVOS+IC2+PtrBank` GB300 verification for `s17_gen9_gluon_ddp` (`4c32638`):
      - Proves `gluon_nvfp4_hyena_sm103` (`blocks_patched=8, hyena_patched=2`) wraps cleanly ON TOP of `hyena_640_wave10`,
        with `22/22` original `nn.GroupNorm` (`0` `RMSNorm2D`), `0` Trunk/Loss CG, `VOSLossGen9V2`, `HexaPowerEMASWA`,
      - At `512^2` (`B=2, T=8`): proves Gluon `hnd_fft64_fwd`, `hnd_fft64_bwd`, `nv4_dtma72k`, & `nv4_b3_tma40k` ACTUALLY
        execute (zero silent fallback!), finite loss/grads, `0` DDP grad-stride mismatches, `0` steady recompiles,
      - At `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`): proves `nv4_tma40k` (`40 KiB` TMA `Q64`) fires AND `640^2`
        Hyena cleanly delegates to `hyena_640_wave10`, `0` DDP grad-stride mismatches, `0` steady recompiles,
      - Step-90% BF16 cooldown at BOTH `512^2` and `640^2` (`0` recompiles, `fp8=48, nvfp4=7, nvfp4_qkv=6, s15=4, okls>=1`),
      - Variable-aspect `eval_eager_guard` (`512^2` + `320x448`): `cache_delta==0`, `eval_recompiles==0`, `0.0` Hexa EMA restore!
    """
    from second_opt.vos.data import VOSBatch
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as g_sm103
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.loss_corr import hyena_640_gridz_and_fft_wave10 as h640
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA

    if not g_sm103.is_gluon_sm103_available():
        pytest.skip("Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    def _make_synth_batch(B: int, T: int, H: int, W: int, *, with_distractor: bool = True) -> VOSBatch:
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
        tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        tgt[:, :, :, H // 4 : (3 * H) // 5, W // 4 : (3 * W) // 5] = 1.0
        prompt = tgt[:, 0].clone()
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=tgt,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            ignore_pixel_mask=torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool),
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=torch.zeros((B,), device=dev, dtype=torch.bool),
        )
        if with_distractor:
            dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
            dist[:, :, :, (3 * H) // 5 + 8 : (7 * H) // 8, (3 * W) // 5 + 8 : (7 * W) // 8] = 1.0
            batch.distractor_mask = dist  # type: ignore[attr-defined]
        return batch

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    batch_512 = _make_synth_batch(2, 8, 512, 512, with_distractor=True)
    batch_640 = _make_synth_batch(4, 8, 640, 640, with_distractor=True)  # N_frames=65,536 > 65,535!
    batch_var = _make_synth_batch(2, 8, 320, 448, with_distractor=False)

    handle = build_walnut_training_stack(
        preset="s17_gen9_gluon_ddp",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs=ptr_2tap_kwargs,
        img_size=640,
        t_len=8,
        device=dev,
        seed=42,
        distractor_loss_weight=0.15,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        # 1. Verify full S17 Gluon + S16 + Wave-10 composition & invariants
        assert handle.trunk_cg_stats()["enabled"] is False
        assert isinstance(handle.criterion, VOSLossGen9V2)
        assert isinstance(handle.ema, HexaPowerEMASWA)
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        assert handle.meta["hyena_640_wave10"]["patched"] == 2
        assert handle.meta["gluon_nvfp4_hyena_sm103"] == {"blocks_patched": 8, "hyena_patched": 2}
        assert handle.meta["gen9_q1_v2_hybrid"]["gen9_q1_v2"]["blocks_patched"] == 8
        assert handle.meta["fa3d_fused_fp8_sdpa"]["patched"] == 4
        assert handle.meta["native_crossblock_l2_enabled"] is True

        # 2. `512^2` (`B=2, T=8`): prove Gluon HyenaND 64x64 + Dual-TMA dh + 3-TMA dqkv actually execute, 0 recompiles, 0 stride mismatches!
        g_sm103.clear_gluon_caches()
        c_512_lock = 0
        for step_idx in (1, 2, 3):
            sc = apply_annealed_loss_scalars(handle.criterion, float(step_idx - 1) / 10.0)
            lv = run_train_step(
                handle, batch_512, step=step_idx, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"], progress=0.50
            )
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                mismatches = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches == [], f"Grad non-finite/stride mismatch @ 512^2 S17 Gluon: {mismatches[:5]}"
            if step_idx == 2:
                c_512_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_512_lock == 0, "Unexpected steady recompile @ 512^2 on s17_gen9_gluon_ddp!"

        ck_512 = list(g_sm103.get_gluon_compiled_kernels().keys())
        for req_tag in ("hnd_fft64_fwd", "hnd_fft64_bwd", "nv4_dtma72k", "nv4_b3_tma40k"):
            assert any(isinstance(k, tuple) and k[0] == req_tag for k in ck_512), (
                f"Expected Gluon kernel {req_tag!r} to execute @ 512^2; got {ck_512}"
            )

        # 3. Ring reset + `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`!): prove Gluon 40 KiB TMA (`nv4_tma40k`) AND Wave-10 640^2 delegation!
        rings = handle.reset_nvfp4_amax_rings()
        assert rings["mlp_rings_reset"] == 7 and rings["qkv_rings_reset"] == 6 and rings["s15_rings_reset"] == 4
        c_640_lock = 0
        for i_640, step_idx in enumerate((4, 5, 6)):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.70 + 0.05 * i_640)
            lv640 = run_train_step(
                handle,
                batch_640,
                step=step_idx,
                lr_scale=0.5,
                corr_aux_weight=sc["corr_aux_weight"],
                progress=(0.96 if i_640 == 2 else 0.75),
            )
            assert math.isfinite(lv640) and lv640 > 0.0
            if i_640 == 0:
                mismatches_640 = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches_640 == [], f"Grad non-finite/stride mismatch @ 640^2 S17 Gluon: {mismatches_640[:5]}"
            if i_640 == 1:
                c_640_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_640_lock == 0, "Unexpected steady recompile @ 640^2 on s17_gen9_gluon_ddp!"

        ck_640 = list(g_sm103.get_gluon_compiled_kernels().keys())
        assert any(isinstance(k, tuple) and k[0] == "nv4_tma40k" for k in ck_640), (
            f"Expected Gluon 40 KiB TMA kernel 'nv4_tma40k' to execute @ 640^2 B=4 T=8; got {ck_640}"
        )
        # `bb0530a` Gen 10 absorbed Wave-10 upstream (`_hyena640_*` / `toep_w10`): the lab patch delegates to the native
        # path, so the lab kernel cache stays empty and upstream's own W10 kernels run instead.
        hy_delegated = any(
            getattr(m, "_hyena_delegated_upstream_native", False) for m in handle.raw_model.modules()
        )
        assert hy_delegated or len(h640.get_hyena640_compiled_kernels()) > 0, "Expected 640^2 Hyena to delegate to Wave-10!"

        # 4. Step-90% BF16 cooldown @ BOTH `512^2` and `640^2` (`0` recompiles, NVFP4 off while lossless Gluon Hyena stays active!)
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["s15_fp8_sdpa_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        lv_cd512 = run_train_step(handle, batch_512, step=7, lr_scale=0.25, progress=0.97)
        lv_cd640 = run_train_step(handle, batch_640, step=8, lr_scale=0.25, progress=0.98)
        assert math.isfinite(lv_cd512) and math.isfinite(lv_cd640)
        assert dynamo_compile_count() == c_before_cd

        # 5. Variable-aspect `eval_eager_guard` (`512^2` + `320x448`): `0` cache delta, `0` recompiles, `0.0` Hexa EMA restore!
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ev = evaluate_val_batches_eager(
            handle,
            [batch_512, batch_var],
            ["synth"],
            use_ema_or_swa=True,
            check_cache_zero_growth=True,
        )
        assert ev["swapped_ema_or_swa"] is True
        assert ev["cache_delta"] == 0
        assert ev["eval_recompiles"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
        del live_snap
    finally:
        del handle
        torch.cuda.empty_cache()
        gc.collect()


def test_gen9_s17_pure_meta_pre_opt_and_idempotency_cpu() -> None:
    """CPU meta-device test proving `s17_pure_gen9_ddp` wires `5f39943` `s17_stem_gdn2_640_fast` cleanly (0 Gluon, idempotent)."""
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    with torch.device("meta"):
        model = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", **ptr_2tap_kwargs)
    pre_ids = [id(p) for p in model.parameters()]

    meta1 = apply_walnut_pre_opt_stack(model, preset="s17_pure_gen9_ddp", fp8_enabled=True)
    assert [id(p) for p in model.parameters()] == pre_ids
    assert "gluon_nvfp4_hyena_sm103" not in meta1
    assert "s17_stem_gdn2_640_fast" in meta1
    s17_m = meta1["s17_stem_gdn2_640_fast"]
    assert s17_m["patched_groupnorms"] == 22
    assert s17_m["patched_hyena_640"] == 2
    assert s17_m["patched_conv_gn_act"] >= 1
    assert s17_m["patched_convnext_gn"] >= 1
    assert meta1["hyena_640_wave10"]["patched"] == 2
    assert meta1["gen9_q1_v2_hybrid"]["gen9_q1_v2"]["blocks_patched"] == 8
    assert meta1["native_crossblock_l2_enabled"] is True

    gns = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
    assert len(gns) == 22 and all(getattr(m, "_s17_gn_patched", False) for m in gns)
    assert not any(type(m).__name__ == "RMSNorm2D" for m in model.modules())
    hyenas = [m for m in model.modules() if isinstance(m, HyenaND3D)]
    assert len(hyenas) == 2 and all(getattr(m, "_s17_hyena_640_patched", False) for m in hyenas)

    # Strict idempotency on repeat call (ZERO double-patch, preserved metadata!)
    meta2 = apply_walnut_pre_opt_stack(model, preset="s17_pure_gen9_ddp", fp8_enabled=True)
    assert meta2["s17_stem_gdn2_640_fast"] == s17_m
    assert [id(p) for p in model.parameters()] == pre_ids


@requires_cuda
def test_gen9_s17_pure_ddp_2tap_devos_ic2_ptrbank_gpu() -> None:
    """Fast (`<30s` GPU lock) live-`1716a62` `2-Tap+DeVOS+IC2+PtrBank` GB300 verification for `s17_pure_gen9_ddp` (`5f39943`):
      - Proves `s17_stem_gdn2_640_fast` (`22/22` orig `nn.GroupNorm`, `2/2` `HyenaND3D`, `0` `RMSNorm2D`, `0` Gluon!)
        composes cleanly with `S16 + Q1-v2 Hybrid skipA + S15b + G9-S3 + VOSLossGen9V2 + HexaPowerEMASWA` (`0` CG),
      - At `512^2` (`B=2, T=8`) and `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`): finite loss/grads,
        `0` DDP grad-stride mismatches, `0` steady recompiles,
      - Step-90% BF16 cooldown at BOTH `512^2` and `640^2` (`0` recompiles, `fp8=48, nvfp4=7, nvfp4_qkv=6, s15=4, okls>=1`),
      - Variable-aspect `eval_eager_guard` (`512^2` + `320x448`): `cache_delta==0`, `eval_recompiles==0`, `0.0` Hexa EMA restore!
    """
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.hyena_nd import HyenaND3D
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.loss_corr import s17_stem_gdn2_640_fast as s17_mod
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    def _make_synth_batch(B: int, T: int, H: int, W: int, *, with_distractor: bool = True) -> VOSBatch:
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
        tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        tgt[:, :, :, H // 4 : (3 * H) // 5, W // 4 : (3 * W) // 5] = 1.0
        prompt = tgt[:, 0].clone()
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=tgt,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            ignore_pixel_mask=torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool),
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=torch.zeros((B,), device=dev, dtype=torch.bool),
        )
        if with_distractor:
            dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
            dist[:, :, :, (3 * H) // 5 + 8 : (7 * H) // 8, (3 * W) // 5 + 8 : (7 * W) // 8] = 1.0
            batch.distractor_mask = dist  # type: ignore[attr-defined]
        return batch

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    batch_512 = _make_synth_batch(2, 8, 512, 512, with_distractor=True)
    batch_640 = _make_synth_batch(4, 8, 640, 640, with_distractor=True)  # N_frames=65,536 > 65,535!
    batch_var = _make_synth_batch(2, 8, 320, 448, with_distractor=False)

    handle = build_walnut_training_stack(
        preset="s17_pure_gen9_ddp",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs=ptr_2tap_kwargs,
        img_size=640,
        t_len=8,
        device=dev,
        seed=42,
        distractor_loss_weight=0.15,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        # 1. Verify full S17 Pure-Lossless + S16 + Q1-v2 + S15b composition & invariants (ZERO Gluon!)
        assert handle.trunk_cg_stats()["enabled"] is False
        assert isinstance(handle.criterion, VOSLossGen9V2)
        assert isinstance(handle.ema, HexaPowerEMASWA)
        assert "gluon_nvfp4_hyena_sm103" not in handle.meta
        assert handle.meta["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == 22
        assert handle.meta["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 2
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_s17_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        hyenas = [m for m in handle.raw_model.modules() if isinstance(m, HyenaND3D)]
        assert len(hyenas) == 2 and all(getattr(m, "_s17_hyena_640_patched", False) for m in hyenas)
        assert handle.meta["gen9_q1_v2_hybrid"]["gen9_q1_v2"]["blocks_patched"] == 8
        assert handle.meta["fa3d_fused_fp8_sdpa"]["patched"] == 4
        assert handle.meta["native_crossblock_l2_enabled"] is True

        # 2. `512^2` (`B=2, T=8`): finite loss/grads, `0` DDP grad-stride mismatches, `0` steady recompiles!
        c_512_lock = 0
        for step_idx in (1, 2, 3):
            sc = apply_annealed_loss_scalars(handle.criterion, float(step_idx - 1) / 10.0)
            lv = run_train_step(
                handle, batch_512, step=step_idx, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"], progress=0.50
            )
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                mismatches = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches == [], f"Grad non-finite/stride mismatch @ 512^2 s17_pure_gen9_ddp: {mismatches[:5]}"
            if step_idx == 2:
                c_512_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_512_lock == 0, "Unexpected steady recompile @ 512^2 on s17_pure_gen9_ddp!"
        ck_512 = s17_mod.get_s17_compiled_kernels()
        for req_tag in ("s17_gn_p1:", "s17_gn_p2:", "s17_gn_bp1:", "s17_gn_bp2:"):
            assert any(k.startswith(req_tag) for k in ck_512), f"Missing S17 GN kernel {req_tag!r} @ 512^2"

        # 3. Ring reset + `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`!): S17 fast 640^2 Hyena + S17 GN, `0` recompiles!
        rings = handle.reset_nvfp4_amax_rings()
        assert rings["mlp_rings_reset"] == 7 and rings["qkv_rings_reset"] == 6 and rings["s15_rings_reset"] == 4
        c_640_lock = 0
        for i_640, step_idx in enumerate((4, 5, 6)):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.70 + 0.05 * i_640)
            lv640 = run_train_step(
                handle,
                batch_640,
                step=step_idx,
                lr_scale=0.5,
                corr_aux_weight=sc["corr_aux_weight"],
                progress=(0.96 if i_640 == 2 else 0.75),
            )
            assert math.isfinite(lv640) and lv640 > 0.0
            if i_640 == 0:
                mismatches_640 = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches_640 == [], f"Grad non-finite/stride mismatch @ 640^2 s17_pure_gen9_ddp: {mismatches_640[:5]}"
            if i_640 == 1:
                c_640_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_640_lock == 0, "Unexpected steady recompile @ 640^2 on s17_pure_gen9_ddp!"
        ck_640 = s17_mod.get_s17_compiled_kernels()
        for req_tag in ("s17_rfft1d_pack:", "s17_toeplitz_bmm:", "s17_toeplitz_dk:", "s17_ds_reduce:"):
            assert any(k.startswith(req_tag) for k in ck_640), f"Missing S17 640^2 Hyena kernel {req_tag!r}"
        for kname, ck in ck_640.items():
            md = getattr(ck, "metadata", None)
            if md is not None:
                assert int(getattr(md, "shared", 0)) <= 99 * 1024, f"SMEM > 99 KiB on {kname}: {md.shared}"
            assert int(getattr(ck, "n_spills", 0)) == 0, f"Register spills > 0 on {kname}: {ck.n_spills}"

        # 4. Step-90% BF16 cooldown @ BOTH `512^2` and `640^2` (`0` recompiles!)
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["s15_fp8_sdpa_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        lv_cd512 = run_train_step(handle, batch_512, step=7, lr_scale=0.25, progress=0.97)
        lv_cd640 = run_train_step(handle, batch_640, step=8, lr_scale=0.25, progress=0.98)
        assert math.isfinite(lv_cd512) and math.isfinite(lv_cd640)
        assert dynamo_compile_count() == c_before_cd

        # 5. Variable-aspect `eval_eager_guard` (`512^2` + `320x448`): `0` cache delta, `0` recompiles, `0.0` Hexa EMA restore!
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ev = evaluate_val_batches_eager(
            handle,
            [batch_512, batch_var],
            ["synth"],
            use_ema_or_swa=True,
            check_cache_zero_growth=True,
        )
        assert ev["swapped_ema_or_swa"] is True
        assert ev["cache_delta"] == 0
        assert ev["eval_recompiles"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
        del live_snap
    finally:
        del handle
        torch.cuda.empty_cache()
        gc.collect()


def test_gen9_s18_pure_meta_pre_opt_and_idempotency_cpu() -> None:
    """CPU meta-device test proving `s18_pure_gen9_ddp` wires `5f39943` `S17` + `2a665dc` `S18` cleanly (0 Gluon, idempotent)."""
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import unpatch_s18_corr_loss_640_fast

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    with torch.device("meta"):
        model = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", **ptr_2tap_kwargs)
    pre_ids = [id(p) for p in model.parameters()]

    try:
        meta1 = apply_walnut_pre_opt_stack(model, preset="s18_pure_gen9_ddp", fp8_enabled=True)
        assert [id(p) for p in model.parameters()] == pre_ids
        assert "gluon_nvfp4_hyena_sm103" not in meta1
        assert "s17_stem_gdn2_640_fast" in meta1
        assert "s18_corr_loss_640_fast" in meta1
        s17_m = meta1["s17_stem_gdn2_640_fast"]
        s18_m = meta1["s18_corr_loss_640_fast"]
        assert s17_m["patched_groupnorms"] == 22
        assert s17_m["patched_hyena_640"] == 2
        assert s18_m["patched_hyena_q3_pre_fft"] == 1
        assert s18_m["patched_anchor_bwd_warp"] == 1
        assert s18_m["patched_anchor_cv"] == 2
        assert meta1["gen9_q1_v2_hybrid"]["gen9_q1_v2"]["blocks_patched"] == 8
        assert meta1["native_crossblock_l2_enabled"] is True

        gns = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_s17_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in model.modules())
        hyenas = [m for m in model.modules() if isinstance(m, HyenaND3D)]
        assert len(hyenas) == 2 and all(getattr(m, "_s17_hyena_640_patched", False) for m in hyenas)

        # Strict idempotency on repeat call (ZERO double-patch, preserved metadata!)
        meta2 = apply_walnut_pre_opt_stack(model, preset="s18_pure_gen9_ddp", fp8_enabled=True)
        assert meta2["s17_stem_gdn2_640_fast"] == s17_m
        assert meta2["s18_corr_loss_640_fast"] == s18_m
        assert [id(p) for p in model.parameters()] == pre_ids
    finally:
        unpatch_s18_corr_loss_640_fast(model, restore_module_hooks=True)


@requires_cuda
def test_gen9_s18_pure_ddp_2tap_devos_ic2_ptrbank_gpu() -> None:
    """Fast (`<40s` GPU lock) live GB300 verification for `s18_pure_gen9_ddp` (`S17 + S18 + Opt Wave-6`, `0` CG, `0` Gluon):
      - Proves `S17` (`22/22` orig `nn.GroupNorm`, `2/2` `HyenaND3D`), `S18` (all 3 pillars: `hyena_q3_pre_fft`,
        `anchor_bwd_warp`, `2/2` `AnchorCV2`), AND `Opt Wave-6` (all 4 pillars: 5.09 TB/s ZClip, NumPy rings + native
        `CautiousAdamW`, 2D-TMA `materialize_poles` + 1-warp `trtri`, `HybridOptimizer` overlap) compose cleanly
        on live `2-Tap + DeVOS + IC2 + PtrBank` at BOTH `512^2` and `640^2` (`N_frames=65,536`),
      - Verifies `0` spills & `SMEM <= 99 KiB` across ALL 3 kernel registries (`S17`, `S18`, `Opt Wave-6`),
        `0` DDP grad-stride mismatches, `0` steady/cooldown/eval recompiles, `cg_capture_count == 1` on `OKLS`
        & `CautiousAdamW`, `0.0` Hexa EMA restore, and clean teardown of `S18` + `Opt Wave-6`!
    """
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.hyena_nd import HyenaND3D
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.loss_corr import s17_stem_gdn2_640_fast as s17_mod
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18_mod
    from gb300_speedup_lab.opt_ema import opt_wave6_fused_step as opt_w6_mod
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    def _make_synth_batch(B: int, T: int, H: int, W: int, *, with_distractor: bool = True) -> VOSBatch:
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
        tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        tgt[:, :, :, H // 4 : (3 * H) // 5, W // 4 : (3 * W) // 5] = 1.0
        prompt = tgt[:, 0].clone()
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=tgt,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            ignore_pixel_mask=torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool),
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=torch.zeros((B,), device=dev, dtype=torch.bool),
        )
        if with_distractor:
            dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
            dist[:, :, :, (3 * H) // 5 + 8 : (7 * H) // 8, (3 * W) // 5 + 8 : (7 * W) // 8] = 1.0
            batch.distractor_mask = dist  # type: ignore[attr-defined]
        return batch

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    batch_512 = _make_synth_batch(2, 8, 512, 512, with_distractor=True)
    batch_640 = _make_synth_batch(4, 8, 640, 640, with_distractor=True)  # N_frames=65,536 > 65,535!
    batch_var = _make_synth_batch(2, 8, 320, 448, with_distractor=False)

    handle = build_walnut_training_stack(
        preset="s18_pure_gen9_ddp",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs=ptr_2tap_kwargs,
        img_size=640,
        t_len=8,
        device=dev,
        seed=42,
        distractor_loss_weight=0.15,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        # 1. Verify full S17 + S18 + Opt Wave-6 + S16 + Q1-v2 + S15b composition (ZERO Gluon, ZERO Trunk CG!)
        assert handle.trunk_cg_stats()["enabled"] is False
        assert isinstance(handle.criterion, VOSLossGen9V2)
        assert isinstance(handle.ema, HexaPowerEMASWA)
        assert "gluon_nvfp4_hyena_sm103" not in handle.meta
        assert handle.meta["s17_stem_gdn2_640_fast"]["patched_groupnorms"] == 22
        assert handle.meta["s17_stem_gdn2_640_fast"]["patched_hyena_640"] == 2
        assert handle.meta["s18_corr_loss_640_fast"]["patched_hyena_q3_pre_fft"] == 1
        assert handle.meta["s18_corr_loss_640_fast"]["patched_anchor_bwd_warp"] == 1
        assert handle.meta["s18_corr_loss_640_fast"]["patched_anchor_cv"] == 2
        w6_m = handle.meta["opt_wave6_fused_step"]
        assert w6_m["zclip_patched"] is True
        assert w6_m["cadamw_upgraded"] == 1
        assert len(w6_m["okls_targets"]) == 1
        assert w6_m["hybrid_overlap_patched"] is True
        assert handle.zclip.device.index is not None  # canonicalized cuda:0!

        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_s17_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        hyenas = [m for m in handle.raw_model.modules() if isinstance(m, HyenaND3D)]
        assert len(hyenas) == 2 and all(getattr(m, "_s17_hyena_640_patched", False) for m in hyenas)

        # 2. `512^2` (`B=2, T=8`): finite loss/grads, `0` DDP grad-stride mismatches, `0` steady recompiles!
        c_512_lock = 0
        for step_idx in (1, 2, 3):
            sc = apply_annealed_loss_scalars(handle.criterion, float(step_idx - 1) / 10.0)
            lv = run_train_step(
                handle, batch_512, step=step_idx, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"], progress=0.50
            )
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                mismatches = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches == [], f"Grad non-finite/stride mismatch @ 512^2 s18_pure_gen9_ddp: {mismatches[:5]}"
            if step_idx == 2:
                c_512_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_512_lock == 0, "Unexpected steady recompile @ 512^2 on s18_pure_gen9_ddp!"

        # 3. Ring reset + `640^2` (`B=4, T=8 -> N_frames=65,536 > 65,535`!): S17 + S18 + Opt Wave-6, `0` recompiles!
        rings = handle.reset_nvfp4_amax_rings()
        assert rings["mlp_rings_reset"] == 7 and rings["qkv_rings_reset"] == 6 and rings["s15_rings_reset"] == 4
        c_640_lock = 0
        for i_640, step_idx in enumerate((4, 5, 6)):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.70 + 0.05 * i_640)
            lv640 = run_train_step(
                handle,
                batch_640,
                step=step_idx,
                lr_scale=0.5,
                corr_aux_weight=sc["corr_aux_weight"],
                progress=(0.96 if i_640 == 2 else 0.75),
            )
            assert math.isfinite(lv640) and lv640 > 0.0
            if i_640 == 0:
                mismatches_640 = [
                    (pname, tuple(p.stride()), tuple(p.grad.stride()))
                    for pname, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert mismatches_640 == [], f"Grad non-finite/stride mismatch @ 640^2 s18_pure_gen9_ddp: {mismatches_640[:5]}"
            if i_640 == 1:
                c_640_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_640_lock == 0, "Unexpected steady recompile @ 640^2 on s18_pure_gen9_ddp!"

        # 4. Hardware Audit across ALL 3 registries (`S17`, `S18`, `Opt Wave-6`): 0 spills, SMEM <= 99 KiB!
        ck_s17 = s17_mod.get_s17_compiled_kernels()
        ck_s18 = s18_mod.get_s18_compiled_kernels()
        ck_w6 = dict(opt_w6_mod.get_opt_wave6_compiled_kernels())
        assert len(ck_s17) >= 8 and len(ck_s18) >= 3 and len(ck_w6) >= 2
        for reg_name, reg in (("s17", ck_s17), ("s18", ck_s18), ("opt_wave6", ck_w6)):
            for kname, ck in reg.items():
                md = getattr(ck, "metadata", None)
                if md is not None:
                    assert int(getattr(md, "shared", 0)) <= 99 * 1024, f"{reg_name} SMEM > 99 KiB on {kname}: {md.shared}"
                assert int(getattr(ck, "n_spills", 0)) == 0, f"{reg_name} spills > 0 on {kname}: {ck.n_spills}"

        # Verify OKLS & CautiousAdamW CUDAGraph capture counts == 1
        okls = handle.optimizer.matrix_opt.attn_opt
        okls_pl = next(iter(okls._group_plans.values()))
        assert (int(okls_pl.steady_mono_capture_count) + int(okls_pl.steady_phase_capture_count)) == 1
        cadamw = handle.optimizer.aux_opt.aux_adam_opt
        assert cadamw._fast_plan is not None and int(cadamw._fast_plan.cg_capture_count) == 1

        # 5. Step-90% BF16 cooldown @ BOTH `512^2` and `640^2` (`0` recompiles!)
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["s15_fp8_sdpa_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        lv_cd512 = run_train_step(handle, batch_512, step=7, lr_scale=0.25, progress=0.97)
        lv_cd640 = run_train_step(handle, batch_640, step=8, lr_scale=0.25, progress=0.98)
        assert math.isfinite(lv_cd512) and math.isfinite(lv_cd640)
        assert dynamo_compile_count() == c_before_cd

        # 6. Variable-aspect `eval_eager_guard` (`512^2` + `320x448`): `0` cache delta, `0` recompiles, `0.0` Hexa EMA restore!
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ev = evaluate_val_batches_eager(
            handle,
            [batch_512, batch_var],
            ["synth"],
            use_ema_or_swa=True,
            check_cache_zero_growth=True,
        )
        assert ev["swapped_ema_or_swa"] is True
        assert ev["cache_delta"] == 0
        assert ev["eval_recompiles"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
        del live_snap
    finally:
        s18_mod.unpatch_s18_corr_loss_640_fast(handle.raw_model, restore_module_hooks=True)
        opt_w6_mod.unpatch_opt_wave6_fused_step(handle.optimizer, zclip=handle.zclip)
        del handle
        torch.cuda.empty_cache()
        gc.collect()





def test_gen9_s19_gluon_opt2_meta_wiring_and_idempotency_cpu() -> None:
    """CPU meta-device wiring test for the `S19` / Gluon v2 / Option-2 presets.

    - `s19_gen9_gluon_opt2_ddp` pre-opt: Gluon v2 on `8/8` blocks + `2/2` Hyena, Option-2 on `8/8` blocks wrapping
      Gluon v2, `S19` deferred (NOT in `applied_pre_opt`), `0` `nn.Parameter` identity changes.
    - Option-2 is peeled off and re-wrapped on top of Gluon when `hyena_640_wave10` arrives in a later call.
    - `S19` is applied once by `apply_walnut_speedup_stack` Stage 4a with stable metadata on repeat calls.
    """
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import _gluon_opt2_apply_norm2_mlp_pair
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import _gluon_apply_norm2_mlp_pair
    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import unpatch_s19_2tap_vosloss_fast

    ptr_2tap_kwargs = {"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4}
    arch = "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8"

    def _assert_opt2_on_gluon(model: nn.Module) -> None:
        for blk in model.blocks:  # type: ignore[attr-defined]
            assert blk._apply_norm2_mlp_pair.__func__ is _gluon_opt2_apply_norm2_mlp_pair
            assert blk._orig_gluon_opt2_apply_norm2_mlp_pair.__func__ is _gluon_apply_norm2_mlp_pair

    # 1. Full preset pre-opt on meta.
    with torch.device("meta"):
        model = build_vos_model(arch, **ptr_2tap_kwargs)
    pre_ids = [id(p) for p in model.parameters()]
    meta1 = apply_walnut_pre_opt_stack(model, preset="s19_gen9_gluon_opt2_ddp", fp8_enabled=True)
    assert [id(p) for p in model.parameters()] == pre_ids
    assert "s19_2tap_vosloss_fast" not in meta1["applied_pre_opt"]
    assert meta1["gluon_nvfp4_hyena_sm103"]["blocks_patched"] == 8
    assert meta1["gluon_nvfp4_hyena_sm103"]["hyena_patched"] == 2
    assert meta1["gluon_nvfp4_fp8_hpre_opt2"]["blocks_patched"] == 8
    _assert_opt2_on_gluon(model)
    meta1b = apply_walnut_pre_opt_stack(model, preset="s19_gen9_gluon_opt2_ddp", fp8_enabled=True)
    assert meta1b["gluon_nvfp4_fp8_hpre_opt2"] == meta1["gluon_nvfp4_fp8_hpre_opt2"]
    _assert_opt2_on_gluon(model)

    # 2. Out-of-order: Gluon + Option-2 first, Wave-10 later -> Option-2 must still sit on top of Gluon.
    with torch.device("meta"):
        model2 = build_vos_model(arch, **ptr_2tap_kwargs)
    apply_walnut_pre_opt_stack(
        model2,
        preset=None,
        features=["gen9_q1_v2_hybrid", "gluon_nvfp4_hyena_sm103", "gluon_nvfp4_fp8_hpre_opt2"],
        fp8_enabled=True,
    )
    _assert_opt2_on_gluon(model2)
    meta2 = apply_walnut_pre_opt_stack(model2, preset=None, features=["hyena_640_wave10"], fp8_enabled=False)
    assert "gluon_nvfp4_fp8_hpre_opt2" in meta2["applied_pre_opt"]
    _assert_opt2_on_gluon(model2)

    # S18 installs process-global HyenaND hooks: restore them so later suites see a clean module.
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import unpatch_s18_corr_loss_640_fast

    unpatch_s18_corr_loss_640_fast(model, restore_module_hooks=True)
    unpatch_s18_corr_loss_640_fast(model2, restore_module_hooks=True)

    # 3. `S19` via `apply_walnut_speedup_stack` Stage 4a (applied once, idempotent metadata).
    with torch.device("meta"):
        model3 = build_vos_model(arch, **ptr_2tap_kwargs)
    try:
        h1 = apply_walnut_speedup_stack(model3, preset=None, features=["s19_2tap_vosloss_fast"], fp8_enabled=False)
        s19_m = h1.meta["s19_2tap_vosloss_fast"]
        assert s19_m["patched_patch_embed"] == 1
        assert s19_m["patched_conv1x1_c1"] >= 1
        assert s19_m["patched_groupnorms"] == 22
        assert s19_m["patched_convnext"] == 0  # P3 stays opt-in
        gns = [m for m in model3.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_s19_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in model3.modules())
        h2 = apply_walnut_speedup_stack(model3, preset=None, features=["s19_2tap_vosloss_fast"], fp8_enabled=False)
        assert h2.meta["s19_2tap_vosloss_fast"] == s19_m
    finally:
        unpatch_s19_2tap_vosloss_fast(model3)


@requires_cuda
@pytest.mark.parametrize("preset", ["s19_pure_gen9_ddp", "s19_gen9_gluon_opt2_ddp"])
def test_gen9_s19_ddp_presets_2tap_devos_ic2_ptrbank_gpu(preset: str) -> None:
    """Fast live GB300 check of the `S19` presets on `2-Tap + DeVOS + IC2 + PtrBank` (`512^2` + `640^2`):
    `S19` counts, `22/22` orig `GroupNorm`, finite loss/grads, exact DDP grad strides, `0` steady recompiles,
    `0` S19 spills / `SMEM <= 99 KiB`, variable-aspect eager eval with `0.0` EMA restore, clean teardown.
    """
    from second_opt.vos.data import VOSBatch
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import unpatch_trunk_gluon_opt2_fp8_hpre
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import unpatch_trunk_gluon_sm103
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18_mod
    from gb300_speedup_lab.loss_corr import s19_2tap_vosloss_fast as s19_mod
    from gb300_speedup_lab.opt_ema import opt_wave6_fused_step as opt_w6_mod

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    with_gluon = preset == "s19_gen9_gluon_opt2_ddp"

    def _make_synth_batch(B: int, T: int, H: int, W: int, *, with_distractor: bool = True) -> VOSBatch:
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.5
        tgt = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
        tgt[:, :, :, H // 4 : (3 * H) // 5, W // 4 : (3 * W) // 5] = 1.0
        batch = VOSBatch(
            frames=frames,
            prompt_mask=tgt[:, 0].clone(),
            target_masks=tgt,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            ignore_pixel_mask=torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.bool),
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=torch.zeros((B,), device=dev, dtype=torch.bool),
        )
        if with_distractor:
            dist = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
            dist[:, :, :, (3 * H) // 5 + 8 : (7 * H) // 8, (3 * W) // 5 + 8 : (7 * W) // 8] = 1.0
            batch.distractor_mask = dist  # type: ignore[attr-defined]
        return batch

    batch_512 = _make_synth_batch(2, 8, 512, 512)
    batch_640 = _make_synth_batch(2, 8, 640, 640)
    batch_var = _make_synth_batch(2, 8, 320, 448, with_distractor=False)

    handle = build_walnut_training_stack(
        preset=preset,
        model_preset="corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
        model_kwargs={"use_ptr_dist_bank": True, "ptr_dist_k_fg": 4, "ptr_dist_k_neg": 4},
        img_size=640,
        t_len=8,
        device=dev,
        seed=42,
        distractor_loss_weight=0.15,
        unc_weight=0.10,
        pass1_aux_weight=0.15,
    )
    try:
        # 1. Composition
        assert handle.trunk_cg_stats()["enabled"] is False
        s19_m = handle.meta["s19_2tap_vosloss_fast"]
        assert s19_m["patched_patch_embed"] == 1 and s19_m["patched_groupnorms"] == 22
        assert s19_m["patched_convnext"] == 0
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 22 and all(getattr(m, "_s19_gn_patched", False) for m in gns)
        assert all(getattr(m, "_s17_gn_patched", False) for m in gns)  # S19 wraps S17 (S17 kept as fallback)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        if with_gluon:
            assert handle.meta["gluon_nvfp4_hyena_sm103"]["blocks_patched"] == 8
            assert handle.meta["gluon_nvfp4_fp8_hpre_opt2"]["blocks_patched"] == 8
        else:
            assert "gluon_nvfp4_hyena_sm103" not in handle.meta

        # 2. `512^2`: finite loss/grads, exact grad strides, `0` steady recompiles
        c_lock = 0
        for step_idx in (1, 2, 3):
            sc = apply_annealed_loss_scalars(handle.criterion, float(step_idx - 1) / 10.0)
            lv = run_train_step(
                handle, batch_512, step=step_idx, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"], progress=0.50
            )
            assert math.isfinite(lv) and lv > 0.0
            if step_idx == 1:
                bad = [
                    (n, tuple(p.stride()), tuple(p.grad.stride()))
                    for n, p in handle.raw_model.named_parameters()
                    if p.grad is not None and (not torch.isfinite(p.grad).all() or p.grad.stride() != p.stride())
                ]
                assert bad == [], f"Grad non-finite/stride mismatch @ 512^2 {preset}: {bad[:5]}"
            if step_idx == 2:
                c_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_lock == 0, f"Unexpected steady recompile @ 512^2 on {preset}!"

        # 3. `640^2`: finite, `0` steady recompiles after the first step
        handle.reset_nvfp4_amax_rings()
        c_640 = 0
        for i, step_idx in enumerate((4, 5, 6)):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.70 + 0.05 * i)
            lv640 = run_train_step(
                handle, batch_640, step=step_idx, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"], progress=0.75
            )
            assert math.isfinite(lv640) and lv640 > 0.0
            if i == 1:
                c_640 = dynamo_compile_count()
        assert dynamo_compile_count() - c_640 == 0, f"Unexpected steady recompile @ 640^2 on {preset}!"

        # 4. S19 hardware audit
        ck_s19 = s19_mod.get_s19_compiled_kernels()
        assert len(ck_s19) >= 1
        for kname, ck in ck_s19.items():
            md = getattr(ck, "metadata", None)
            if md is not None:
                assert int(getattr(md, "shared", 0)) <= 99 * 1024, f"S19 SMEM > 99 KiB on {kname}"
            assert int(getattr(ck, "n_spills", 0)) == 0, f"S19 spills > 0 on {kname}"

        # 5. Variable-aspect eager eval (`0` cache delta, `0` recompiles, `0.0` EMA restore)
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ev = evaluate_val_batches_eager(
            handle, [batch_512, batch_var], ["synth"], use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ev["cache_delta"] == 0 and ev["eval_recompiles"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
        del live_snap
    finally:
        s19_mod.unpatch_s19_2tap_vosloss_fast(handle.raw_model)
        if with_gluon:
            unpatch_trunk_gluon_opt2_fp8_hpre(handle.raw_model)
            unpatch_trunk_gluon_sm103(handle.raw_model)
        s18_mod.unpatch_s18_corr_loss_640_fast(handle.raw_model, restore_module_hooks=True)
        opt_w6_mod.unpatch_opt_wave6_fused_step(handle.optimizer, zclip=handle.zclip)
        del handle
        torch.cuda.empty_cache()
        gc.collect()


@pytest.mark.parametrize("preset", ["s19_pure_lossless_ddp", "s19_pure_gen9_ddp"])
def test_a077ac9_chimera_walnut_preset_parity_and_grad_presence_cpu(preset: str) -> None:
    """`#919`: walnut Gen 9 presets on the post-`a077ac9` Chimera (`obj_dist_q8`, GDN2 occ-freeze, OccHead-v2,
    AsymKV-TopK salience) must match `baseline` exactly on CPU with ZERO extra `grad=None` params (DDP-safe)."""
    arch = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera"
    torch.manual_seed(0)
    h_base = build_walnut_training_stack(
        preset="baseline", model_preset=arch, img_size=64, t_len=4, device="cpu", fp8_enabled=False
    )
    with torch.no_grad():
        for p in h_base.raw_model.parameters():
            if p.abs().max().item() == 0.0:  # un-zero zero-init projections so disconnected params are visible
                p.normal_(0.0, 0.02)
    h = build_walnut_training_stack(preset=preset, model_preset=arch, img_size=64, t_len=4, device="cpu", fp8_enabled=False)
    try:
        _check_chimera_parity(preset, h_base, h)
    finally:
        from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import unpatch_s18_corr_loss_640_fast
        from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import unpatch_s19_2tap_vosloss_fast

        unpatch_s19_2tap_vosloss_fast(h.raw_model)
        unpatch_s18_corr_loss_640_fast(h.raw_model, restore_module_hooks=True)


def _check_chimera_parity(preset: str, h_base: "WalnutStackHandle", h: "WalnutStackHandle") -> None:
    h.raw_model.load_state_dict(h_base.raw_model.state_dict())

    frames = torch.randn(2, 4, 3, 64, 64)
    prompt = (torch.rand(2, 1, 64, 64) > 0.7).float()
    o_base = h_base.raw_model(frames, prompt, return_aux=True)
    o = h.raw_model(frames, prompt, return_aux=True)
    assert torch.allclose(o["mask_logits"], o_base["mask_logits"], atol=1e-5, rtol=0.0)
    assert torch.allclose(o["occ_logits"], o_base["occ_logits"], atol=1e-5, rtol=0.0)

    (o_base["mask_logits"].sum() + o_base["occ_logits"].sum()).backward()
    (o["mask_logits"].sum() + o["occ_logits"].sum()).backward()
    base_params = dict(h_base.raw_model.named_parameters())
    extra_none = sorted(
        n for n, p in h.raw_model.named_parameters()
        if p.requires_grad and p.grad is None and base_params[n].grad is not None
    )
    assert extra_none == [], f"{preset}: params disconnected vs baseline: {extra_none[:8]}"
    q8 = [n for n in base_params if n.startswith("mid_corr_block.obj_dist_q8.")]
    assert q8 and all(dict(h.raw_model.named_parameters())[n].grad is not None for n in q8)
    for n, p in h.raw_model.named_parameters():
        g0, g1 = base_params[n].grad, p.grad
        if g0 is None or g1 is None:
            continue
        tol = 1e-5 + 1e-3 * float(g0.abs().max())
        assert float((g0 - g1).abs().max()) <= tol, f"{preset}: grad mismatch on {n}"


def test_resize_vos_batch_keeps_distractor_mask_cpu() -> None:
    """`#933`: `resize_vos_batch_hw` must resize `distractor_mask` (not silently drop it)."""
    from second_opt.vos.data import VOSBatch

    B, T, H, W = 2, 3, 32, 48
    tgt = torch.zeros((B, T, 1, H, W))
    tgt[:, :, :, 8:20, 8:24] = 1.0
    dist = torch.zeros((B, T, 1, H, W), dtype=torch.bool)
    dist[:, :, :, 20:30, 30:44] = True
    batch = VOSBatch(
        frames=torch.randn(B, T, 3, H, W),
        prompt_mask=tgt[:, 0].clone(),
        target_masks=tgt,
        valid_frame_mask=torch.ones(B, T, dtype=torch.bool),
        present_mask=torch.ones(B, T, dtype=torch.bool),
        ignore_pixel_mask=None,
        sample_weights=torch.ones(B),
        dataset_ids=torch.zeros(B, dtype=torch.int64),
        is_pad=torch.zeros(B, dtype=torch.bool),
        distractor_mask=dist,
    )
    r = resize_vos_batch_hw(batch, 16, 24)
    assert r.distractor_mask is not None
    assert r.distractor_mask.shape == (B, T, 1, 16, 24) and r.distractor_mask.dtype == torch.bool
    assert torch.equal(r.distractor_mask, dist[..., ::2, ::2])
    assert resize_vos_batch_hw(batch, H, W) is batch


def test_native_train_vos_ema_adapter_hexa_and_late_tail_cpu() -> None:
    """`#933-1`: walnut averagers must satisfy native `train_vos.py`'s EMA contract via the adapter."""
    import inspect as _inspect

    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.walnut_dropin import NativeTrainVOSEMAAdapter, WalnutStackHandle, wrap_ema_for_native_train_vos

    assert wrap_ema_for_native_train_vos(None) is None

    # --- LateTailSWA: positional key accepted, context manager, empty decays (no prox) ---
    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    swa = LateTailSWA(m, start_step=2, dtype=torch.float32, use_stochastic_rounding=False)
    ad = wrap_ema_for_native_train_vos(swa)
    assert isinstance(ad, NativeTrainVOSEMAAdapter) and ad.wrapped is swa
    assert ad.decays == [] and ad.eval_keys == []
    assert "progress" in _inspect.signature(ad.update).parameters
    ad.update(1, progress=0.1)
    ad.update(2, progress=0.2)
    with torch.no_grad():
        m.weight.fill_(3.0)
    ad.update(3, progress=0.3)  # SWA mean = 2.0, live = 3.0
    assert ad.eval_keys == ["swa"]
    calls: list[int] = []
    with ad.swap_in("swa", invalidate_cache_fn=lambda: calls.append(1)) as swapped:
        assert swapped is True
        assert torch.allclose(m.weight, torch.full_like(m.weight, 2.0))
    assert torch.equal(m.weight, torch.full_like(m.weight, 3.0)) and len(calls) == 2
    with ad.swap_in("swa"):  # positional-only, no invalidate fn (checkpoint path)
        pass
    assert torch.equal(m.weight, torch.full_like(m.weight, 3.0))

    # --- HexaPowerEMASWA: float decays, eval keys, swap_in CM, prox pull, update(step, progress=) ---
    torch.manual_seed(0)
    m2 = nn.Linear(16, 8, bias=True)
    hexa = HexaPowerEMASWA(m2, sigmas=(0.05, 0.10), swa_tail_fracs=None, update_every=1, shard_ema=False)
    h = WalnutStackHandle(model=m2, raw_model=m2, ema=hexa)
    ad2 = h.native_train_vos_ema
    assert isinstance(ad2, NativeTrainVOSEMAAdapter) and h.ema is hexa
    assert ad2.decays == [0.05, 0.10] and ad2.eval_keys == [0.05, 0.10]
    for step in range(1, 6):
        with torch.no_grad():
            for p in m2.parameters():
                p.add_(0.1)
        ad2.update(step, progress=step / 10.0)
    live = [p.detach().clone() for p in m2.parameters()]
    with ad2.swap_in(0.05) as swapped:
        assert swapped is True
        shadow = [p.detach().clone() for p in m2.parameters()]
    assert all(torch.equal(p, q) for p, q in zip(m2.parameters(), live))
    assert any(not torch.equal(s, q) for s, q in zip(shadow, live))
    ad2.apply_ema_prox_(0.25)
    for p, q, s in zip(m2.parameters(), live, shadow):
        assert torch.allclose(p, q + 0.25 * (s - q), atol=1e-6, rtol=0.0)
    assert hexa._backup is None  # not left swapped in


def test_native_train_vos_ema_adapter_failed_swap_restores_live_weights_cpu() -> None:
    """#1054: a swap that fails part-way must call `swap_out()` before re-raising."""
    from gb300_speedup_lab.walnut_dropin import NativeTrainVOSEMAAdapter

    class _FailingSWA:
        is_active = True

        def __init__(self, partial: bool) -> None:
            self.partial = partial
            self.swapped_out = 0
            self._swapped_in = False

        def swap_in(self) -> bool:
            if self.partial:
                self._swapped_in = True  # shadow weights partially installed before the failure
            raise RuntimeError("simulated all_gather failure")

        def swap_out(self) -> None:
            self.swapped_out += 1
            self._swapped_in = False

        def update(self, step: int) -> bool:  # noqa: ARG002
            return True

    for partial, expected in ((True, 1), (False, 0)):
        swa = _FailingSWA(partial)
        ad = NativeTrainVOSEMAAdapter(swa)
        with pytest.raises(RuntimeError, match="simulated"):
            with ad.swap_in("swa"):
                pass
        assert swa.swapped_out == expected and swa._swapped_in is False


def test_native_train_vos_ema_adapter_nested_swap_prox_rollback_and_sharded_power_cpu() -> None:
    """#1148: nested rejected swap keeps the outer swap; failed prox restores owners; ShardedPowerModelEMA prox."""
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.walnut_dropin import NativeTrainVOSEMAAdapter, wrap_ema_for_native_train_vos

    def _train(m: nn.Module, ad: Any, steps: int = 5) -> None:
        for step in range(1, steps + 1):
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.1)
            ad.update(step, progress=step / 10.0)

    # --- Hexa: nested rejected swap must not undo the outer swap ---
    torch.manual_seed(0)
    m = nn.Linear(8, 4, bias=True)
    ad = wrap_ema_for_native_train_vos(
        HexaPowerEMASWA(m, sigmas=(0.05, 0.10), swa_tail_fracs=None, update_every=1, shard_ema=False)
    )
    _train(m, ad)
    live = [p.detach().clone() for p in m.parameters()]
    with ad.swap_in(0.05):
        shadow = [p.detach().clone() for p in m.parameters()]
        with pytest.raises(RuntimeError):
            with ad.swap_in(0.05):
                pass
        assert all(torch.equal(p, s) for p, s in zip(m.parameters(), shadow))  # outer swap still active
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), live))

    # --- Hexa: failed reconstruction rolls owned params back ---
    hexa = ad.wrapped

    def _boom() -> None:
        raise RuntimeError("simulated all_gather failure")

    orig_rec = hexa._reconstruct_sharded_matrices_
    hexa._reconstruct_sharded_matrices_ = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated"):
            ad.apply_ema_prox_(0.5)
    finally:
        hexa._reconstruct_sharded_matrices_ = orig_rec  # type: ignore[method-assign]
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), live))

    # --- ShardedPowerModelEMA: adapter adds a synced `apply_ema_prox_` ---
    torch.manual_seed(1)
    m2 = nn.Linear(8, 4, bias=True)
    spe = ShardedPowerModelEMA(m2, sigmas=(0.05, 0.10), update_every=1, shard_ema=False, use_triton=False)
    ad2 = wrap_ema_for_native_train_vos(spe)
    assert isinstance(ad2, NativeTrainVOSEMAAdapter) and ad2.decays == list(spe.decays)
    _train(m2, ad2)
    live2 = [p.detach().clone() for p in m2.parameters()]
    with ad2.swap_in(min(ad2.decays)):
        shadow2 = [p.detach().clone() for p in m2.parameters()]
    ad2.apply_ema_prox_(0.25)
    for p, q, s in zip(m2.parameters(), live2, shadow2):
        assert torch.allclose(p, q + 0.25 * (s - q), atol=1e-6, rtol=0.0)


def test_native_train_vos_ema_adapter_sharded_swap_guard_and_legacy_head_api_cpu() -> None:
    """#1177: prox pull inside a sharded swap must raise (even via a 2nd adapter); pre-#1153 API must work."""
    import contextlib as _ctx

    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.walnut_dropin import NativeTrainVOSEMAAdapter, wrap_ema_for_native_train_vos

    torch.manual_seed(2)
    m = nn.Linear(8, 4, bias=True)
    spe = ShardedPowerModelEMA(m, sigmas=(0.05, 0.10), update_every=1, shard_ema=False, use_triton=False)
    ad = wrap_ema_for_native_train_vos(spe)
    for step in range(1, 6):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.1)
        ad.update(step, progress=step / 10.0)
    live = [p.detach().clone() for p in m.parameters()]
    with ad.swap_in(0.05):
        assert ad._is_swapped()
        with pytest.raises(RuntimeError, match="swapped in"):
            ad.apply_ema_prox_(0.5)
        with pytest.raises(RuntimeError, match="swapped in"):
            wrap_ema_for_native_train_vos(spe).apply_ema_prox_(0.5)  # fresh adapter shares the depth
    assert not ad._is_swapped()
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), live))
    # Depth is restored when the swap body raises.
    with pytest.raises(ValueError):
        with ad.swap_in(0.05):
            raise ValueError("body")
    assert not ad._is_swapped()
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), live))

    # --- Legacy (pre-#1153 HEAD) API: swap_in(sigma), update(step), no eval_keys/_validate/_invalidate ---
    class _LegacySharded:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.decays = list(inner.decays)
            self.sigmas = list(inner.decays)
            self.shadows = inner.shadows
            self.shard_ema = False
            self.swa_shadow = None
            self._swa_count = 0
            self._local_params = inner._local_params
            self.updates: list[int] = []

        def _refresh_plan_ptrs_if_needed(self) -> bool:
            return False

        def _sync_sharded_params_fp32(self) -> None:
            return None

        def update(self, step: int) -> bool:
            self.updates.append(int(step))
            return True

        @_ctx.contextmanager
        def swap_in(self, sigma: Any):
            with self._inner.swap_in(sigma):
                yield

    torch.manual_seed(3)
    m3 = nn.Linear(8, 4, bias=True)
    inner = ShardedPowerModelEMA(m3, sigmas=(0.05, 0.10), update_every=1, shard_ema=False, use_triton=False)
    for step in range(1, 6):
        with torch.no_grad():
            for p in m3.parameters():
                p.add_(0.1)
        inner.update(step)
    calls: list[str] = []
    m3.invalidate_eval_filter_cache = lambda: calls.append("mod")  # type: ignore[attr-defined]
    leg = _LegacySharded(inner)
    ad3 = NativeTrainVOSEMAAdapter(leg, model=m3)
    assert ad3._kind == "sharded" and ad3.eval_keys == [0.05, 0.10]
    assert ad3.update(6, progress=0.6) is True and leg.updates == [6]
    live3 = [p.detach().clone() for p in m3.parameters()]
    with ad3.swap_in(0.05, invalidate_cache_fn=lambda: calls.append("fn")):
        shadow3 = [p.detach().clone() for p in m3.parameters()]
        with pytest.raises(RuntimeError, match="swapped in"):
            ad3.apply_ema_prox_(0.5)
    assert [c for c in calls if c == "fn"] == ["fn", "fn"]  # adapter invalidates before + after the legacy swap
    assert all(torch.equal(p, q) for p, q in zip(m3.parameters(), live3))
    calls.clear()
    ad3.apply_ema_prox_(0.25)
    assert "mod" in calls
    for p, q, s in zip(m3.parameters(), live3, shadow3):
        assert torch.allclose(p, q + 0.25 * (s - q), atol=1e-6, rtol=0.0)
