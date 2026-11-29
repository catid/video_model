"""Verification suite for Track 2 Wave 4B Gen 8 `Y-128` Dual-Val + `T=16` Iso-Time Showdown (`#374`).

Tests both DDP-native (`0` `YaadCUDAGraph`, `0` `TrunkCUDAGraph`) Gen 8 `Y-128` flagship arms:
  - `yaad_arm8_y128_2h2y4a_s13_nvfp4_t16` (`H-Y-A-A-H-Y-A-A`, `398.19M`, `48/48` Tier-1, `1.0000x` ZeRO-1)
  - `yaad_arm9_y128_2h2g2y2a_s13_nvfp4_t16` (`H-G-Y-A-H-G-Y-A`, `398.40M`, `48/48` Tier-1, `1.0000x` ZeRO-1)

Verifies:
  1. Static hygiene (`0` `.amax(`, `0` `QuACK`, `0` `/home/catid/second`, `0` `YaadCUDAGraph`/`TrunkCUDAGraph`
     imports/calls, `0` `torch.save` checkpoints on `/home`).
  2. CLI guardrails (rejects `--arm all` on non-dry-run/non-smoke runs -> strictly 1 arm per `gpu_lock.sh`).
  3. Zero-GPU `meta` dry-run audit for BOTH arms (`17/17` `GroupNorm`, `0` `RMSNorm2D`, `48/48` Tier-1 &
     MXFP8, `1.0000x` ZeRO-1, `7/7` Wave 6A `NVFP4[0..6]`, `3`/`1` AsymKV+NVFP4 MRO blocks, `2`/`4`
     Norm2+NVFP4 blocks, `4`/`2` `cuDNN 9.26` FP8 SDPA, `0`/`2` `gdn2_core_wave6`, `2/2` `hyena_q3_wave7`,
     `2/2` `Y-128` mixers, `0` trunk CUDAGraph wrappers, `0` Yaad optimizer leaks, `0` eval leaks, exact
     `M_q % 32 == 0` & `M_kv % 32 == 0` with `cudnn_fp8_expected=True` on `(8200, 2824)` & `(16392, 4872)`).
  4. Fast GB300 GPU smoke tests for BOTH arms proving `256^2 -> 384^2 -> 512^2 T=8 <-> T=16` + Wave 6A
     `amax_ring` ProgRes resets + `on_precision_switch` + Step-90% BF16 CD + `eval_eager_guard` (`0`
     recompiles, `0` cache delta, `0` trunk CUDAGraph wrappers, `all_finite=True`, cuDNN FP8 SDPA active
     fwd+bwd on BOTH `T=8` and `T=16`).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.miras_yaad_ettt.yaad_y128_showdown_runner import (
    YAAD_ARM8_NAME,
    YAAD_ARM9_NAME,
    Y128_ARM_SPECS,
    build_yaad_y128_stack,
    main as runner_main,
    resolve_y128_arm_name,
    run_yaad_y128_dry_run_audit,
    run_yaad_y128_gpu_smoke,
)

RUNNER_PATH = Path(__file__).resolve().parents[1] / "miras_yaad_ettt" / "yaad_y128_showdown_runner.py"


def test_yaad_y128_showdown_static_hygiene() -> None:
    """Verify zero forbidden patterns, zero trunk/Yaad CUDAGraph imports, and zero /home checkpoint writes."""
    src = RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Zero forbidden calls/paths
    assert ".amax(" not in src
    assert "QuACK" not in src
    assert "/home/catid/second" not in src
    assert "torch.save" not in src

    # 2. Zero YaadCUDAGraph / TrunkCUDAGraph / RMSNorm2D imports or function calls!
    forbidden_syms = {
        "patch_corryaad_cudagraph",
        "patch_trunk_cudagraph",
        "YaadCUDAGraph",
        "TrunkCUDAGraph",
        "patch_rmsnorm2d_stem_decoder",
        "compile_yaad_inner_steps",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden_syms, f"Forbidden import {alias.name} in runner"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_syms, f"Forbidden symbol {node.id} in runner"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_syms, f"Forbidden attribute {node.attr} in runner"


def test_yaad_y128_cli_guards() -> None:
    """Verify alias resolution and 1-arm-per-gpu_lock.sh enforcement for full iso-time runs."""
    assert resolve_y128_arm_name("arm8") == YAAD_ARM8_NAME
    assert resolve_y128_arm_name("yaad_arm8") == YAAD_ARM8_NAME
    assert resolve_y128_arm_name("2h2y4a") == YAAD_ARM8_NAME
    assert resolve_y128_arm_name("arm9") == YAAD_ARM9_NAME
    assert resolve_y128_arm_name("yaad_arm9") == YAAD_ARM9_NAME
    assert resolve_y128_arm_name("2h2g2y2a") == YAAD_ARM9_NAME
    with pytest.raises(ValueError, match="Unknown Y-128 arm"):
        resolve_y128_arm_name("arm7")
    with pytest.raises(ValueError, match="Strictly 1 arm per gpu_lock.sh"):
        runner_main(["--arm", "all", "--budget-s", "180"])


@pytest.mark.parametrize("arm_name", [YAAD_ARM8_NAME, YAAD_ARM9_NAME])
def test_yaad_y128_dry_run_audit_cpu(arm_name: str) -> None:
    """Zero-GPU compliance, GroupNorm-intact S13, Wave 6A NVFP4[0..6], cuDNN FP8 SDPA, & 0-leak audit."""
    spec = Y128_ARM_SPECS[arm_name]
    rep = run_yaad_y128_dry_run_audit(arm_name)

    assert rep["arm"] == arm_name
    assert rep["model_name"] == spec["model_name"]
    assert rep["layer_pattern"] == spec["layer_pattern"]
    assert rep["zero_leakage"] is True
    assert int(rep["train_clips"]) > 0

    # Strict GroupNorm-intact invariant: 17/17 GroupNorm, 0 RMSNorm2D!
    assert rep["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
    s13 = rep["s13_nvfp4_info"]
    assert int(s13["fused_gn_gelu"]["patched_conv_gn_act"]) == 10
    assert int(s13["fused_gn_gelu"]["patched_groupnorms"]) == 17
    w5 = s13["stem_decoder_wave5"]
    assert int(w5["patched_stems_p4"]) == 1
    assert int(w5["patched_dual_path_s4"]) == 1
    assert int(w5["patched_decoders_interp"]) == 1
    assert int(w5["patched_sobel_edges_bf16"]) == 1
    assert int(w5["patched_sobel_convex_fused"]) == 1

    # 400M / 48 Tier-1 / 1.000000x 8-GPU ZeRO-1 compliance
    comp = rep["compliance"]
    assert 385.0 <= float(comp["params_m"]) <= 415.0
    assert int(comp["n_prefix"]) == 8
    assert int(comp["n_tier1_matrices"]) == 48
    assert float(comp["zero1_8gpu_imbalance"]) == 1.0

    # Yaad optimizer routing: 0 inner WD, 0 cautious inner, 0 Muon leaks!
    routing = rep["yaad_routing"]
    assert int(routing["n_yaad_tier1_params"]) == 8
    assert int(routing["n_yaad_inner_params"]) == 40
    assert routing["all_inner_wd_zero"] is True
    assert routing["all_inner_cautious_false"] is True
    assert routing["zero_muon_leaks"] is True

    # 48/48 MXFP8 (8 Yaad) + 7 Wave 6A NVFP4[0..6] + FusedAsymKV(min_hw=24) + cuDNN FP8 SDPA
    assert int(s13["fp8_info"]["converted"]) == 48
    assert int(s13["fp8_info"]["yaad_converted"]) == 8
    assert int(s13["wave6_nvfp4_mlp_count"]) == 7
    assert int(s13["wave6_asymkv_nvfp4_block_count"]) == spec["expected_asymkv_nvfp4_blocks"]
    assert int(s13["wave6_norm2_nvfp4_block_count"]) == spec["expected_norm2_nvfp4_blocks"]
    assert int(s13["asymkv_fused_mxfp8"]["mixers_patched"]) == spec["expected_a_blocks"]
    assert int(s13["asymkv_fused_mxfp8"]["min_hw"]) == 24
    assert int(s13["cudnn_fp8_sdpa"]["patched"]) == spec["expected_a_blocks"]
    assert s13["cudnn_fp8_static_kv_ls"] == [2824, 4872]

    # S13 mixer + correlation drop-ins + DDP-native Y-128 (0 trunk CUDAGraph wrappers!)
    assert int(s13["gdn2_core_wave6"]["patched"]) == spec["expected_g_blocks"]
    assert int(s13["gdn2_core_wave6"]["skipped_m3"]) == 0
    assert int(s13["gdn2_core_wave6"]["skipped_head_dim"]) == 0
    assert int(s13["corr_hyena_fast"]["hyena_fused_dw1d_gate"]) == spec["expected_h_blocks"]
    assert int(s13["mfbank_corr_q2_wave7"]["patched_adj_corr"]) == 2
    assert int(s13["mfbank_corr_q2_wave7"]["patched_anchor_cv"]) == 2
    assert int(s13["mfbank_corr_q2_wave7"]["patched_mid_corr_v2"]) == 1
    assert int(s13["hyena_wave3_patched"]) == spec["expected_h_blocks"]
    assert int(s13["hyena_q3_wave7"]["patched"]) == spec["expected_h_blocks"]
    assert int(s13["hyena_q3_wave7"]["seam1_eligible"]) == spec["expected_h_blocks"]
    assert int(s13["hyena_q3_wave7"]["seam2_eligible"]) == spec["expected_h_blocks"]
    assert int(s13["y128_triton_mixers"]) == spec["expected_y_blocks"]
    assert int(s13["trunk_cudagraph_wrappers"]) == 0

    # 4-stage T=8/T=16 geometry + cuDNN FP8 SDPA active on BOTH (8200,2824) & (16392,4872)
    t_geom = rep["asymkv_t_geometry"]
    assert len(t_geom) == 4
    assert all(int(g["M_q_mod_32"]) == 0 and int(g["M_kv_mod_32"]) == 0 for g in t_geom)
    fp8_pairs = {(int(g["L_q"]), int(g["L_kv"])) for g in t_geom if g["cudnn_fp8_expected"]}
    assert (8200, 2824) in fp8_pairs and (16392, 4872) in fp8_pairs

    # Strict JSON serializability of dry-run report AND full optimizer-accelerated stack metadata!
    assert json.loads(json.dumps(rep))["arm"] == arm_name
    with torch.device("meta"):
        stack = build_yaad_y128_stack(arm_name, total_steps=20, device="meta", compile_regions=False)
    for key in ("compliance", "fp8_info", "norm_counts", "yaad_routing", "opt_hyperparams", "s13_nvfp4_info"):
        assert json.loads(json.dumps(stack[key])) is not None
    assert isinstance(stack["s13_nvfp4_info"]["optimizer_stack"]["opt_wave4_okls_tma_syrk"], dict)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
@pytest.mark.parametrize("arm_name", [YAAD_ARM8_NAME, YAAD_ARM9_NAME])
def test_yaad_y128_gpu_smoke_interleave_t8_t16_and_cooldown(arm_name: str) -> None:
    """Fast GB300 smoke proving DDP-native Y-128 + S13 + Wave 6A NVFP4[0..6] + cuDNN FP8 + BF16 CD + eval."""
    spec = Y128_ARM_SPECS[arm_name]
    res = run_yaad_y128_gpu_smoke(arm_name, device="cuda")

    assert json.loads(json.dumps(res))["arm"] == arm_name
    assert res["arm"] == arm_name
    assert res["all_finite"] is True
    assert int(res["trunk_cudagraph_wrappers"]) == 0
    assert int(res["interleave_recompiles"]) == 0
    assert int(res["cooldown_recompiles"]) == 0
    assert int(res["eval_recompiles"]) == 0
    assert int(res["eval_cache_delta"]) == 0
    assert res["eval_shapes_ok"] is True

    # Both T=8 (8200,2824) and T=16 (16392,4872) cuDNN 9.26 FP8 SDPA plans fired fwd & bwd!
    assert res["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert res["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]

    cd = res["cooldown_info"]
    assert int(cd["fp8_toggled"]) == 48
    assert int(cd["nvfp4_toggled"]) == 7
    assert int(cd["cudnn_fp8_toggled"]) == spec["expected_a_blocks"]
    assert int(cd["okls_refreshed"]) >= 1

    print(
        f"\n[{arm_name} smoke] stage_ms={res['stage_median_ms']} "
        f"peak_vram_gib={res['peak_vram_gib']} cudnn_fwd={res['cudnn_fp8_fwd_plan_lens']} cd={cd}"
    )
