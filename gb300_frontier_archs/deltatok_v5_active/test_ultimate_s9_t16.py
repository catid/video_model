"""Pre-Experiment Bug Gate tests for `ultimate_s9_t16_runner.py` (`ult5`, `#273`).

Verifies:
  1. Zero-GPU dry-run leakage (`0` eval leaks), `17/17` original `GroupNorm` (`0` `RMSNorm2D`),
     `48/48` FP8, `1.0000x` ZeRO-1, `7` NVFP4 (`3` AsymKV MRO upgraded), `4` cuDNN FP8 SDPA,
     and `M_q % 32 == 0`, `M_kv % 32 == 0` across all 4 stages including `512^2 T=8 (8200, 2824)`
     and `512^2 T=16 (16392, 4872)`.
  2. Fast GPU smoke (<25s under `gpu_lock.sh`): `512^2 T=8` <-> `512^2 T=16` interleaving with
     `TrunkCUDAGraph(max_cached_stages=2)` has **ZERO stage evictions** and **ZERO Dynamo recompiles**,
     Step-90% BF16 cooldown toggles `48` FP8 + `7` NVFP4 + `4` cuDNN FP8 SDPA cleanly (`0` recompiles),
     and native `cuDNN 9.26` FP8 SDPA executes fwd+bwd on **BOTH `(8200, 2824)` (`T=8`) AND
     `(16392, 4872)` (`T=16`)** inside `TrunkCUDAGraph`!
"""

from __future__ import annotations

import json

import pytest
import torch

from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_t16_runner import (
    ULT5_ARM_NAME,
    run_ult5_dry_run_audit,
    run_ult5_gpu_smoke,
)


def test_ult5_dry_run_audit_compliance_leakage_and_t16_geometry() -> None:
    rep = run_ult5_dry_run_audit()
    assert rep["arm"] == ULT5_ARM_NAME
    assert rep["zero_leakage"] is True
    assert rep["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
    assert rep["fused_gn_gelu"]["patched_groupnorms"] == 17
    assert rep["fused_gn_gelu"]["patched_conv_gn_act"] == 10
    assert rep["compliance"]["n_tier1_matrices"] == 48
    assert rep["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0)
    assert rep["fp8_conversion"] == {"converted": 48, "skipped": 0}
    assert rep["asymkv_fused_mxfp8"]["mixers_patched"] == 4
    assert rep["asymkv_fused_mxfp8"]["min_hw"] == 24
    assert rep["asymkv_nvfp4_blocks_upgraded"] == 3
    assert rep["nvfp4_block_count"] == 7
    assert rep["fused_norm2_nvfp4_block_count"] == 7
    assert rep["cudnn_fp8_sdpa"]["patched"] == 4
    assert 2824 in rep["cudnn_fp8_static_kv_ls"]
    assert 4872 in rep["cudnn_fp8_static_kv_ls"]

    stages = rep["asymkv_t_geometry"]
    assert len(stages) == 4
    for st in stages:
        assert st["M_q_mod_32"] == 0, st
        assert st["M_kv_mod_32"] == 0, st
    # Stage 2: 512^2 T=8 (8200, 2824); Stage 3: 512^2 T=16 (16392, 4872)
    assert (stages[2]["L_q"], stages[2]["L_kv"]) == (8200, 2824)
    assert stages[2]["cudnn_fp8_expected"] is True
    assert (stages[3]["L_q"], stages[3]["L_kv"]) == (16392, 4872)
    assert stages[3]["cudnn_fp8_expected"] is True
    assert stages[3]["use_synth_t16"] is True
    assert stages[3]["synth_interleave_prob"] == pytest.approx(0.50)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ult5 T=8<->T=16 GPU smoke")
def test_ult5_gpu_smoke_t8_t16_interleave_zero_evictions_and_dual_fp8_sdpa() -> None:
    rep = run_ult5_gpu_smoke(use_cudagraph=True)
    print("\n[ULT5 T=8<->T=16 GPU SMOKE]", json.dumps(rep, indent=2))

    assert len(_cudnn_fp8_mod._FWD_PLAN_CACHE) == 0
    assert len(_cudnn_fp8_mod._BWD_PLAN_CACHE) == 0
    assert rep["all_finite"] is True
    assert rep["interleave_recompiles"] == 0
    assert rep["interleave_stage_evictions"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_info"]["cudnn_fp8_sdpa_toggled"] == 4
    assert rep["cudagraph_stats"]["active_stages"] <= 2
    assert rep["cudagraph_stats"]["total_captures"] > 0
    assert rep["cudagraph_stats"]["total_replays"] > 0

    fwd_lens = [tuple(x) for x in rep["cudnn_fp8_fwd_plan_lens"]]
    bwd_lens = [tuple(x) for x in rep["cudnn_fp8_bwd_plan_lens"]]
    assert (8200, 2824) in fwd_lens and (16392, 4872) in fwd_lens
    assert (8200, 2824) in bwd_lens and (16392, 4872) in bwd_lens
