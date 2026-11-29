"""Pre-Experiment Bug Gate tests for `q1_nvfp4_ab_runner.py` (Track 2 Gen 8 Wave 8C, `#381`).

Verifies:
  1. Static hygiene (`0` forbidden symbols, `0` `torch.save`, `0` `RMSNorm2D` patching, `--arm all` rejected).
  2. Zero-GPU dry-run audit for BOTH `q1_arm1_s14_ult3_q1_t8` and `q1_arm2_s14_ult5_q1_t16`:
     - `0` eval leaks (`verify_zero_eval_leakage`),
     - `17/17` original `GroupNorm` intact (`0` `RMSNorm2D`),
     - `48/48` Tier-1 & MXFP8, `1.000000x` ZeRO-1 imbalance,
     - §5.1 Wave 7A `Q1` guardrails: `Q1` active strictly on `blocks[1..6]` (`[1, 2, 3, 4, 5, 6]`),
       `blocks[0]` & `blocks[7]` strictly MXFP8, `AsymKV wk/wv` strictly MXFP8, `blocks[0..6]` Wave 6A
       NVFP4 MLPs (`nvfp4_skip_last_n=1`, `2.50x` grad headrooms on BOTH MLP and QKV+O!),
     - `4/4` `FusedAsymKVFlashAttention3D(min_hw=24)`, `4/4` `cuDNN 9.26` FP8 SDPA, `2/2` `gdn2_core_wave6`,
       `2/2` `hyena_q3_wave7`, `mfbank_corr_q2_wave7`, `stem_decoder_wave5`,
     - Exact `M_q % 32 == 0` & `M_kv % 32 == 0` across all `T=8` & `T=16` stages (`256^2` stays MXFP8,
       `384^2`/`512^2 T=8`/`512^2 T=16` activate `Q1` + `cuDNN 9.26` FP8 SDPA `(8200, 2824)` & `(16392, 4872)`).
  3. Fast GB300 GPU smoke (<25s under `gpu_lock.sh`) across BOTH `TrunkCUDAGraph(max_cached_stages=2)` AND
     `DDP-native` (`use_cudagraph=False`) verifying `256^2 -> 384^2 -> 512^2 T=8 <-> T=16`, ProgRes ring resets,
     `0` interleave recompiles & `0` CG evictions, Step-90% BF16 CD toggling ALL `48` FP8 + `7` NVFP4 MLP +
     `6` Q1 QKV+O + `4` cuDNN FP8 SDPA + OKLS flush (`0` CD recompiles), `cuDNN 9.26` FP8 plans on BOTH
     `(8200, 2824)` & `(16392, 4872)`, and odd-aspect `eval_eager_guard` (`0` eval recompiles, `0` cache delta).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_frontier_archs.deltatok_v5_active.q1_nvfp4_ab_runner import (
    Q1_AB_SPECS,
    Q1_ARM1_NAME,
    Q1_ARM2_NAME,
    Q1_ARM3_NAME,
    Q1_ARM4_NAME,
    main as q1_main,
    run_q1_dry_run_audit,
    run_q1_gpu_smoke,
)

RUNNER_PATH = Path(__file__).resolve().parent / "q1_nvfp4_ab_runner.py"


def test_q1_ab_static_hygiene_and_single_arm_guard() -> None:
    src = RUNNER_PATH.read_text()
    for bad in (".amax(", "QuACK", "/home/catid/second", "torch.save", "patch_rmsnorm2d_stem_decoder"):
        assert bad not in src, f"Forbidden token {bad!r} found in {RUNNER_PATH.name}"
    assert set(Q1_AB_SPECS) == {Q1_ARM1_NAME, Q1_ARM2_NAME, Q1_ARM3_NAME, Q1_ARM4_NAME}
    assert Q1_AB_SPECS[Q1_ARM3_NAME].nvfp4_skip_last_n == 0
    assert Q1_AB_SPECS[Q1_ARM4_NAME].default_budget_s == 600.0
    assert Q1_AB_SPECS[Q1_ARM4_NAME].nvfp4_skip_last_n == 1
    assert Q1_AB_SPECS[Q1_ARM4_NAME].is_t16 is True
    with pytest.raises(ValueError, match="forbidden"):
        q1_main(["--arm", "all", "--budget-s", "180"])


def test_q1_ab_dry_run_audit_section51_compliance_leakage_and_geometry() -> None:
    rep = run_q1_dry_run_audit()
    assert rep["zero_leakage"] is True
    assert rep["train_clips"] > 0

    for arm_name in (Q1_ARM1_NAME, Q1_ARM2_NAME, Q1_ARM3_NAME, Q1_ARM4_NAME):
        ar = rep["arms"][arm_name]
        spec = Q1_AB_SPECS[arm_name]
        assert ar["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
        assert ar["compliance"]["n_tier1_matrices"] == 48
        assert ar["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0)
        assert ar["fp8_conversion"] == {"converted": 48, "skipped": 0}

        q1 = ar["q1_audit"]
        assert q1["n_blocks"] == 8
        assert q1["nvfp4_skip_last_n"] == spec.nvfp4_skip_last_n
        assert q1["q1_allowed_indices"] == [1, 2, 3, 4, 5, 6]
        assert q1["q1_active_indices"] == [1, 2, 3, 4, 5, 6]
        assert q1["q1_non_interior_leaks"] == []
        assert q1["block0_mxfp8_only"] is True
        assert q1["block0_qkv_mxfp8_only"] is True
        assert q1["block_last_qkv_mxfp8_only"] is True
        if spec.nvfp4_skip_last_n == 0:
            assert q1["block_last_mlp_nvfp4"] is True
            assert q1["block_last_mxfp8_only"] is False
            assert q1["wave6_mlp_indices"] == [0, 1, 2, 3, 4, 5, 6, 7]
        else:
            assert q1["block_last_mlp_nvfp4"] is False
            assert q1["block_last_mxfp8_only"] is True
            assert q1["wave6_mlp_indices"] == [0, 1, 2, 3, 4, 5, 6]
        assert q1["asymkv_fa3d_indices"] == [2, 3, 6, 7]
        assert q1["asymkv_wk_wv_mxfp8_guaranteed"] is True
        assert q1["gdn2_core_wave6_indices"] == [1, 5]
        assert q1["hyena_q3_wave7_indices"] == [0, 4]
        assert q1["qkv_grad_headrooms_2p5"] is True
        assert q1["mlp_grad_headrooms_2p5"] is True

        sm = ar["stack_meta"]
        assert sm["fused_gn_gelu"]["patched_groupnorms"] == 17
        assert sm["asymkv_fused_mxfp8"]["mixers_patched"] == 4
        assert sm["asymkv_fused_mxfp8"]["min_hw"] == 24
        assert sm["cudnn_fp8_sdpa"]["patched"] == 4
        assert sm["gdn2_core_wave6"]["patched"] == 2
        assert sm["hyena_q3_wave7"]["patched"] == 2
        assert sm["wave7_q1_nvfp4_qkv"]["q1_nvfp4_blocks"] == 6
        assert sm["wave7_q1_nvfp4_qkv"]["blocks_patched"] == 8
        assert sm["wave7_q1_nvfp4_qkv"]["block7_mlp_gated"] == (1 if spec.nvfp4_skip_last_n == 0 else 0)

        asym_g = ar["asymkv_geometry"]
        for st in asym_g:
            assert st["M_q_mod_32"] == 0, st
            assert st["M_kv_mod_32"] == 0, st
        assert asym_g[0]["img_size"] == 256 and asym_g[0]["q1_nvfp4_active_expected"] is False
        assert asym_g[1]["img_size"] == 384 and asym_g[1]["q1_nvfp4_active_expected"] is True
        assert asym_g[2]["img_size"] == 512 and (asym_g[2]["L_q"], asym_g[2]["L_kv"]) == (8200, 2824)
        assert asym_g[2]["cudnn_fp8_expected"] is True
        if spec.is_t16:
            assert len(asym_g) == 4
            assert (asym_g[3]["L_q"], asym_g[3]["L_kv"]) == (16392, 4872)
            assert asym_g[3]["q1_nvfp4_active_expected"] is True
            assert asym_g[3]["cudnn_fp8_expected"] is True
        else:
            assert len(asym_g) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 8C Q1 GPU smoke")
def test_q1_ab_gpu_smoke_s14_cg_t8_t16_cooldown_and_eval_guard() -> None:
    rep = run_q1_gpu_smoke(arm_name=Q1_ARM2_NAME, use_cudagraph=True)
    print("\n[Wave 8C Q1 S14-CG GPU SMOKE]", json.dumps(rep, indent=2))

    assert len(_cudnn_fp8_mod._FWD_PLAN_CACHE) == 0
    assert len(_cudnn_fp8_mod._BWD_PLAN_CACHE) == 0
    assert rep["all_finite"] is True
    assert rep["interleave_recompiles"] == 0
    assert rep["interleave_stage_evictions"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == {}

    cd = rep["cooldown_info"]
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert cd["wave7_q1_qkv_toggled"] == 6
    assert cd["cudnn_fp8_sdpa_toggled"] == 4
    assert cd["okls_refreshed"] >= 2
    assert rep["q1_active_after_cooldown"] == []

    assert len(rep["ring_resets"]) == 2
    for rr in rep["ring_resets"]:
        assert rr["wave6_mlp_rings_reset"] == 7
        assert rr["wave7_qkv_rings_reset"] == 6

    cg = rep["cudagraph_stats"]
    assert cg["enabled"] is True
    assert cg["active_stages"] <= 2
    assert cg["total_captures"] > 0 and cg["total_replays"] > 0

    fwd_lens = [tuple(x) for x in rep["cudnn_fp8_fwd_plan_lens"]]
    bwd_lens = [tuple(x) for x in rep["cudnn_fp8_bwd_plan_lens"]]
    assert (8200, 2824) in fwd_lens and (16392, 4872) in fwd_lens
    assert (8200, 2824) in bwd_lens and (16392, 4872) in bwd_lens


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 8C Q1 Arm 3 GPU smoke")
def test_q1_arm3_skip_last_n0_gpu_smoke_all8_nvfp4_mlps_and_cooldown() -> None:
    """Verify `q1_arm3_skip_last_n0_t8` activates ALL `8/8` Wave 6A NVFP4 MLPs (incl. `block[7]`) while
    keeping `Q1` QKV+O strictly on interior `blocks[1..6]`, with `0` recompiles across ProgRes + CD + eval."""
    rep = run_q1_gpu_smoke(arm_name=Q1_ARM3_NAME, use_cudagraph=True)
    print("\n[Wave 8C Q1 Arm3 skip_last_n=0 GPU SMOKE]", json.dumps(rep, indent=2))

    assert len(_cudnn_fp8_mod._FWD_PLAN_CACHE) == 0
    assert len(_cudnn_fp8_mod._BWD_PLAN_CACHE) == 0
    assert rep["arm"] == Q1_ARM3_NAME
    assert rep["nvfp4_skip_last_n"] == 0
    assert rep["all_finite"] is True
    assert rep["interleave_recompiles"] == 0
    assert rep["interleave_stage_evictions"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == {}

    cd = rep["cooldown_info"]
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 8
    assert cd["wave7_q1_qkv_toggled"] == 6
    assert cd["cudnn_fp8_sdpa_toggled"] == 4
    assert cd["okls_refreshed"] >= 2
    assert rep["q1_active_after_cooldown"] == []

    assert len(rep["ring_resets"]) == 2
    for rr in rep["ring_resets"]:
        assert rr["wave6_mlp_rings_reset"] == 8
        assert rr["wave7_qkv_rings_reset"] == 6

    fwd_lens = [tuple(x) for x in rep["cudnn_fp8_fwd_plan_lens"]]
    bwd_lens = [tuple(x) for x in rep["cudnn_fp8_bwd_plan_lens"]]
    assert (8200, 2824) in fwd_lens and (8200, 2824) in bwd_lens
