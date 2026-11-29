"""Verification suite for Track 2 Wave 4A `yaad_arm7_s10_nvfp4_cudnn_fp8_t16` (`#318`).

Tests:
  1. Zero-GPU dry-run audit (`run_yaad_arm7_dry_run_audit`): verifies `17/17` original `GroupNorm`
     (`0` `RMSNorm2D`), `S10` stem/decoder wave5 (`SobelBoundaryConvexUpsample2x` fused, `p4` slice-add,
     `17` `GroupNorm`), `48/48` FP8 (`8` Yaad), `7` `NVFP4[0..6]` (`2H+2Y+3A`), `3` AsymKV+NVFP4 MRO
     upgrades, `4` cuDNN 9.26 FP8 SDPA, `4` FusedAsymKV(`min_hw=24`), `1.0000x` 8-GPU ZeRO-1, `0` leaks,
     and `M_q % 32 == 0` & `M_kv % 32 == 0` with `cudnn_fp8_expected=True` on BOTH `(8200, 2824)` &
     `(16392, 4872)`.
  2. GB300 GPU smoke (`run_yaad_arm7_gpu_smoke`, ~20s): proves `256^2 -> 384^2 -> 512^2 T=8 <-> T=16`
     interleaving inside `YaadCUDAGraph(max_cached_stages=2)` (`all_finite=True`, `0` interleave
     recompiles, `0` interleave stage evictions, `active_stages=2`, `cudnn_fp8_{fwd,bwd} ==
     [[8200,2824],[16392,4872]]`, Step-90% BF16 CD `fp8=48, nvfp4=7, cudnn_fp8=4, okls>=1, 0` recompiles,
     and `eval_eager_guard` `T=8` & `T=16` `0` eval recompiles / `0` CG captures / `0` cache delta).
"""

from __future__ import annotations

import pytest
import torch

from gb300_frontier_archs.miras_yaad_ettt.yaad_arm7_s10_runner import (
    YAAD_ARM7_NAME,
    run_yaad_arm7_dry_run_audit,
    run_yaad_arm7_gpu_smoke,
)


def test_yaad_arm7_dry_run_audit_cpu() -> None:
    """Zero-GPU compliance, S10 GroupNorm-intact, NVFP4[0..6], cuDNN FP8 SDPA, & 4-stage T=8/T=16 audit."""
    rep = run_yaad_arm7_dry_run_audit()
    assert rep["arm"] == YAAD_ARM7_NAME
    assert rep["zero_leakage"] is True
    assert int(rep["train_clips"]) > 0

    # Strict S10 GroupNorm-intact invariant: 17/17 GroupNorm, 0 RMSNorm2D!
    assert rep["norm_counts"] == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
    s10 = rep["stem_decoder_wave5"]
    assert int(s10["patched_stems_p4"]) == 1
    assert int(s10["patched_dual_path_s4"]) == 1
    assert int(s10["patched_decoders_interp"]) == 1
    assert int(s10["patched_sobel_convex_fused"]) == 1
    assert int(s10["patched_fused_gn_gelu_conv"]) == 10
    assert int(s10["patched_fused_gn_gelu_gn"]) == 17

    # 400M / 48 Tier-1 / 1.0000x 8-GPU ZeRO-1 compliance
    comp = rep["compliance"]
    assert 385.0 <= float(comp["params_m"]) <= 415.0
    assert int(comp["n_prefix"]) == 8
    assert int(comp["n_tier1_matrices"]) == 48
    assert float(comp["zero1_8gpu_imbalance"]) == 1.0

    # 48/48 MXFP8 (8 Yaad) + 7 NVFP4[0..6] (2H+2Y+3A) + 3 AsymKV MRO + 4 cuDNN FP8 SDPA
    fp8 = rep["fp8_conversion"]
    assert int(fp8["converted"]) == 48
    assert int(fp8["yaad_converted"]) == 8
    assert int(rep["nvfp4_block_count"]) == 7
    assert int(rep["fused_norm2_nvfp4_hybrid_blocks"]) == 5  # 2H + 3A (2Y use YaadCUDAGraph fused NVFP4!)
    assert int(rep["asymkv_nvfp4_blocks_upgraded"]) == 3  # blocks[2, 3, 6]
    assert int(rep["asymkv_fused_mxfp8"]["mixers_patched"]) == 4
    assert int(rep["asymkv_fused_mxfp8"]["min_hw"]) == 24
    assert int(rep["cudnn_fp8_sdpa"]["patched"]) == 4

    # 4-stage T=8/T=16 geometry + cuDNN FP8 SDPA firing on BOTH (8200,2824) and (16392,4872)
    t_geom = rep["asymkv_t_geometry"]
    assert len(t_geom) == 4
    assert all(int(g["M_q_mod_32"]) == 0 and int(g["M_kv_mod_32"]) == 0 for g in t_geom)
    fp8_pairs = {(int(g["L_q"]), int(g["L_kv"])) for g in t_geom if g["cudnn_fp8_expected"]}
    assert (8200, 2824) in fp8_pairs and (16392, 4872) in fp8_pairs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
def test_yaad_arm7_gpu_smoke_interleave_t8_t16_and_cooldown() -> None:
    """~20s GB300 smoke test proving S10 + NVFP4[0..6] + cuDNN FP8 SDPA + YaadCG(2) + BF16 CD + eval."""
    res = run_yaad_arm7_gpu_smoke(device="cuda", use_cudagraph=True)
    assert res["all_finite"] is True
    assert res["interleave_recompiles"] == 0
    assert res["interleave_stage_evictions"] == 0
    assert res["cooldown_recompiles"] == 0
    assert res["eval_recompiles"] == 0
    assert res["eval_cache_delta"] == 0
    assert res["eval_cg_captures"] == 0
    assert res["eval_shapes_ok"] is True

    # Both T=8 (8200,2824) and T=16 (16392,4872) cuDNN 9.26 FP8 SDPA plans fired fwd & bwd inside YaadCG!
    assert res["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert res["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert int(res["yaad_cg_stats"]["active_stages"]) == 2

    cd = res["cooldown_info"]
    assert int(cd["fp8_toggled"]) == 48
    assert int(cd["nvfp4_toggled"]) == 7
    assert int(cd["cudnn_fp8_toggled"]) == 4
    assert int(cd["okls_refreshed"]) >= 1
    print(
        f"\n[yaad_arm7 smoke] stage_ms={res['stage_median_ms']} "
        f"peak_vram_gib={res['peak_vram_gib']} cg={res['yaad_cg_stats']} "
        f"cudnn_fwd={res['cudnn_fp8_fwd_plan_lens']} cd={cd}"
    )
