"""Verification suite for Track 2 Gen 8A Frontier (`#388`): `L=12 D=1536` Readiness & Showdown.

Tests:
  1. Static hygiene (`0` `.amax(`, `0` `QuACK`, `0` `/home/catid/second`, `0` `torch.save`,
     `0` `TrunkCUDAGraph`/`YaadCUDAGraph`/`RMSNorm2D`).
  2. CLI guardrails (alias resolution + `--arm all` rejected for full `180s` runs).
  3. Zero-GPU comprehensive Gen 8A readiness audit covering:
     - `g8a_arm1_l8_d2048_s14_t16` (`L=8 D=2048 d_ff=7680`, `48/48` Tier-1, `16/16` GN, `1.0000x` ZeRO-1)
     - `g8a_arm2_l12_d1536_s14_t16` (`L=12 D=1536 d_ff=7424`, `72/72` Tier-1, `16/16` GN, `1.0000x` ZeRO-1,
       `11/12 = 91.7%` NVFP4 MLP, `10/12 = 83.3%` Q1, `6x` cuDNN FP8 SDPA, `3x` GDN2-W6, `3x` Hyena-Q3 `G=6`,
       `Q2`, `S10-PS4x`, `OptW3`, `OptW4`, `0` TrunkCUDAGraph)
     - `PtrBank + L_dist` (`out_dim=160`, `gemini1` `79.96%` sibling coverage, `r=2` halo guard exactness)
     - `Y-128 @ D=1536` (`6+6` heads `d_h=128`) + native `eda7b58` `corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8`
     - `Composed S2L+RZ+HMM` API readiness + strict JSON round-trip.
  4. GB300 GPU smoke on `L=12 D=1536` (`mode="l2"` AND `mode="q1"`) + `L=8 D=2048` (`mode="l2"`):
     `256^2 -> 384^2 -> 512^2 T=8 <-> T=16`, `0` DDP grad-stride mismatches (`PS4x`), `0` recompiles,
     `0` eval cache delta, `0` TrunkCUDAGraph, `cudnn_fp8_{fwd,bwd} == [[8200,2824],[16392,4872]]`, and exact
     Step-90% BF16 cooldown toggles (`72/48` FP8, `11/7` MLP, `10/0` Q1, `6/4` cuDNN FP8 SDPA).
  5. GB300 GPU pillar smoke: native `Y-128` at `D=1536` fwd+bwd, `L_dist` GPU `r=2` contour guard, and
     `Composed S2L+RZ+HMM` 1-batch real validation pass (`0` recompiles, `0` cache delta).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
import torch

from gb300_frontier_archs.gen8a_frontier.gen8a_l12_runner import (
    G8A_L8_NAME,
    G8A_L12_NAME,
    GEN8A_ARM_SPECS,
    _evaluate_composed_s2l_rz_hmm_split,
    main as runner_main,
    resolve_gen8a_arm_name,
    run_gen8a_gpu_smoke,
    run_gen8a_readiness_audit,
)
from gb300_frontier_archs.transfer_ablations.dual_val import DEFAULT_PRIMARY_VAL_MANIFEST

RUNNER_PATH = Path(__file__).resolve().parents[1] / "gen8a_frontier" / "gen8a_l12_runner.py"


def test_gen8a_frontier_static_hygiene() -> None:
    """Verify zero forbidden patterns, zero trunk/Yaad CUDAGraphs, and zero /home checkpoint writes."""
    src = RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    assert ".amax(" not in src
    assert "QuACK" not in src
    assert "/home/catid/second" not in src
    assert "torch.save" not in src

    forbidden_syms = {
        "patch_trunk_cudagraph",
        "patch_corryaad_cudagraph",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "patch_rmsnorm2d_stem_decoder",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden_syms, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_syms, f"Forbidden symbol {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_syms, f"Forbidden attribute {node.attr}"


def test_gen8a_cli_guards() -> None:
    """Verify alias resolution and strictly 1-arm-per-gpu_lock.sh enforcement for full 180s runs."""
    assert resolve_gen8a_arm_name("l8") == G8A_L8_NAME
    assert resolve_gen8a_arm_name("arm1") == G8A_L8_NAME
    assert resolve_gen8a_arm_name("g8a_l8_d2048") == G8A_L8_NAME
    assert resolve_gen8a_arm_name("g8a_0") == G8A_L8_NAME
    assert resolve_gen8a_arm_name("l12") == G8A_L12_NAME
    assert resolve_gen8a_arm_name("arm2") == G8A_L12_NAME
    assert resolve_gen8a_arm_name("g8a_l12_d1536") == G8A_L12_NAME
    assert resolve_gen8a_arm_name("g8a_7") == G8A_L12_NAME
    with pytest.raises(ValueError, match="Unknown Gen 8A arm"):
        resolve_gen8a_arm_name("l16")
    with pytest.raises(ValueError, match="Strictly 1 arm per gpu_lock.sh"):
        runner_main(["--arm", "all", "--budget-s", "180"])


def test_eval_eager_guard_restores_ptr_grid_cache_cpu() -> None:
    """Verify `#392` #5: `eval_eager_guard` snapshots & restores `SelfBootstrappedMultiFrameBank._ptr_grid_cache`."""
    from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    bank = SelfBootstrappedMultiFrameBank(d_in=64, c_mf=32, use_ptr_dist_bank=True)
    _ = bank._get_ptr_grid_yx(8, 8, torch.device("cpu"))
    assert len(bank._ptr_grid_cache) == 1
    with eval_eager_guard(bank):
        _ = bank._get_ptr_grid_yx(11, 15, torch.device("cpu"))
        _ = bank._get_ptr_grid_yx(13, 9, torch.device("cpu"))
        assert len(bank._ptr_grid_cache) == 3
    assert len(bank._ptr_grid_cache) == 1
    assert (8, 8, "cpu", None) in bank._ptr_grid_cache


def test_gen8a_readiness_audit_cpu() -> None:
    """Zero-GPU comprehensive audit of L=12 D=1536, L=8 D=2048, PtrBank, L_dist, Y-128@1536, & Composed S2L+RZ."""
    rep = run_gen8a_readiness_audit("all")
    assert json.loads(json.dumps(rep))["zero_leakage"] is True
    assert rep["zero_leakage"] is True
    assert int(rep["train_clips"]) > 0

    for arm_name in (G8A_L8_NAME, G8A_L12_NAME):
        spec = GEN8A_ARM_SPECS[arm_name]
        for mode_key, cb_mode in (("mode_l2", "l2"), ("mode_q1", "q1")):
            a = rep["arms"][arm_name][mode_key]
            assert a["preset"] == spec["preset"]
            assert a["crossblock_mode"] == cb_mode
            assert a["layer_pattern"] == spec["layer_pattern"]
            da = a["dim_alignment"]
            assert da["d_model"] == spec["d_model"]
            assert da["d_model_mod_128"] == 0
            assert da["d_ff"] == spec["d_ff"]
            assert da["d_ff_mod_128"] == 0
            assert da["hyena_group_size"] == spec["hyena_group_size"]
            assert da["okls_split_half_mod_128"] == 0

            # Strict GroupNorm-intact invariant: 16/16 GroupNorm, 0 RMSNorm2D!
            assert a["norm_counts"] == {"groupnorm_count": spec["expected_gn"], "rmsnorm2d_count": 0}

            # Compliance: ~395M, 48 or 72 Tier-1, exact 1.000000x 8-GPU ZeRO-1!
            comp = a["compliance"]
            assert 385.0 <= float(comp["params_m"]) <= 410.0
            assert int(comp["n_prefix"]) == 8
            assert int(comp["n_tier1_matrices"]) == spec["expected_tier1"]
            assert float(comp["zero1_8gpu_imbalance"]) == 1.0

            # Full S14 kernel coverage
            s14 = a["s14_info"]
            assert int(s14["fp8_info"]["converted"]) == spec["expected_tier1"]
            assert int(s14["wave6_nvfp4_mlp_count"]) == spec["expected_nvfp4_mlps"]
            expected_q1 = list(range(1, spec["n_layers"] - 1)) if cb_mode == "q1" else []
            assert s14["q1_active_block_indices"] == expected_q1
            assert int(s14["cudnn_fp8_sdpa"]["patched"]) == spec["expected_a"]
            assert s14["cudnn_fp8_static_kv_ls"] == [2824, 4872]
            assert int(s14["gdn2_core_wave6"]["patched"]) == spec["expected_g"]
            assert int(s14["hyena_wave3_patched"]) == spec["expected_h"]
            assert int(s14["hyena_q3_wave7"]["patched"]) == spec["expected_h"]
            assert int(s14["hyena_q3_wave7"]["seam1_eligible"]) == spec["expected_h"]
            assert int(s14["hyena_q3_wave7"]["seam2_eligible"]) == spec["expected_h"]
            assert int(s14["mfbank_corr_q2_wave7"]["patched_mf_bank"]) == 1
            assert int(s14["mfbank_corr_q2_wave7"]["patched_mid_corr_v3"]) == 1
            assert int(s14["ps4x_sobel_wave8"]["patched_ps4x_modules"]) == 1
            assert int(s14["optimizer_stack"]["opt_wave3_syrk_ns"]["patched_count"]) == 2
            assert int(s14["optimizer_stack"]["opt_wave4_okls_tma_syrk"]["patched_count"]) == 1
            assert int(s14["trunk_cudagraph_wrappers"]) == 0

            # 4-stage T=8/T=16 geometry + cuDNN FP8 SDPA active on BOTH (8200,2824) & (16392,4872)
            t_geom = a["asymkv_t_geometry"]
            assert len(t_geom) == 4
            assert all(int(g["M_q_mod_32"]) == 0 and int(g["M_kv_mod_32"]) == 0 for g in t_geom)
            fp8_pairs = {(int(g["L_q"]), int(g["L_kv"])) for g in t_geom if g["cudnn_fp8_expected"]}
            assert (8200, 2824) in fp8_pairs and (16392, 4872) in fp8_pairs

    # Verify all eda7b58 pillars
    pil = rep["eda7b58_pillars"]
    assert int(pil["ptrbank"]["compliance"]["n_tier1_matrices"]) == 48
    assert float(pil["ptrbank"]["compliance"]["zero1_8gpu_imbalance"]) == 1.0
    assert pil["ptrbank"]["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert int(pil["ptrbank"]["mf_bank_out_dim"]) == 160
    assert pil["l_dist"]["loss_finite"] is True
    assert pil["l_dist"]["t0_grad_max"] == 0.0
    assert pil["l_dist"]["halo_r2_grad_max"] == 0.0
    assert pil["l_dist"]["far_sibling_grad_min"] > 0.0
    assert float(pil["l_dist"]["sibling_coverage"]["coverage_pct"]) > 50.0
    assert pil["y128_d1536"]["sram_d128_ready"] is True
    assert int(pil["native_corryaad_2h2y4a"]["fp8_native"]["converted"]) == 48
    assert pil["native_corryaad_2h2y4a"]["yaad_routing"]["all_inner_wd_zero"] is True
    assert pil["native_corryaad_2h2y4a"]["yaad_routing"]["zero_muon_leaks"] is True
    assert all(pil["composed_s2l_rz_hmm_api"].values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
@pytest.mark.parametrize(
    ("arm_name", "cb_mode"),
    [
        (G8A_L12_NAME, "l2"),
        (G8A_L12_NAME, "q1"),
        (G8A_L8_NAME, "l2"),
        (G8A_L8_NAME, "q1"),
    ],
)
def test_gen8a_gpu_smoke_l12_and_l8(arm_name: str, cb_mode: str) -> None:
    """GB300 smoke proving L=12 D=1536 (L2 & Q1) & L=8 D=2048 run 100% DDP-native w/ 0 recompiles & 0 stride issues."""
    spec = GEN8A_ARM_SPECS[arm_name]
    res = run_gen8a_gpu_smoke(arm_name, crossblock_mode=cb_mode, device="cuda")  # type: ignore[arg-type]

    assert json.loads(json.dumps(res))["arm"] == arm_name
    assert res["all_finite"] is True
    assert int(res["trunk_cudagraph_wrappers"]) == 0
    assert res["ddp_grad_stride_mismatches"] == []
    assert int(res["interleave_recompiles"]) == 0
    assert int(res["cooldown_recompiles"]) == 0
    assert int(res["eval_recompiles"]) == 0
    assert int(res["eval_cache_delta"]) == 0
    assert res["eval_shapes_ok"] is True
    assert res["q1_active_after_cooldown"] == []
    assert res["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert res["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]

    cd = res["cooldown_info"]
    assert int(cd["fp8_toggled"]) == spec["expected_tier1"]
    assert int(cd["nvfp4_toggled"]) == spec["expected_nvfp4_mlps"]
    assert int(cd["wave7_q1_qkv_toggled"]) == (spec["expected_q1_blocks"] if cb_mode == "q1" else 0)
    assert int(cd["cudnn_fp8_sdpa_toggled"]) == spec["expected_a"]
    assert int(cd["okls_refreshed"]) >= 1

    print(
        f"\n[{arm_name} ({cb_mode}) smoke] stage_ms={res['stage_median_ms']} "
        f"peak_vram_gib={res['peak_vram_gib']} cd={cd}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 pillar smoke")
def test_gen8a_gpu_pillars_y128_d1536_ldist_composed() -> None:
    """Verify native Y-128 @ D=1536, L_dist GPU halo guard, & Composed S2L+RZ+HMM 1-batch real val on GB300."""
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.yaad_ettt import YaadETTTMemoryBlock

    dev = torch.device("cuda")

    # 1. Native eda7b58 Y-128 at D=1536 (6+6 heads d_h=128) fwd+bwd under BF16 autocast
    y_blk = YaadETTTMemoryBlock(d_model=1536, yaad_heads=6, yaad_head_dim=128, ns_steps=3).to(dev)
    x = torch.randn(2, 8 + 4 * 16 * 16, 1536, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pm = torch.zeros(2, 1, 256, 256, device=dev, dtype=torch.bfloat16)
    pm[:, :, 64:128, 64:128] = 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_out = y_blk(x, grid_thw=(4, 16, 16), n_prefix_tokens=8, prompt_mask=pm)
    assert tuple(y_out.shape) == tuple(x.shape)
    assert bool(torch.isfinite(y_out).all().item())
    y_out.float().square().mean().backward()
    assert x.grad is not None and bool(torch.isfinite(x.grad).all().item())
    del y_blk, x, pm, y_out

    # 2. L_dist GPU BF16 contour-guard exactness
    zg = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    yg = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.float32)
    sg = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.float32)
    yg[:, :, :, 8:16, 8:16] = 1.0
    sg[:, :, :, 8:16, 16:28] = 1.0
    ld = compute_distractor_loss(zg, yg, sg, margin=0.5, gamma=1.0, guard_radius=2)
    ld.backward()
    assert math.isfinite(float(ld.detach().item())) and float(ld.detach().item()) > 0.0
    assert zg.grad is not None
    assert float(zg.grad[:, 1:, :, 8:16, 16:18].abs().max().item()) == 0.0
    assert float(zg.grad[:, 1:, :, 8:16, 18:28].min().item()) > 0.0
    del zg, yg, sg, ld

    # 3. Native Composed S2L+RZ+HMM 1-batch real val pass on L=12 D=1536 (0 recompiles, 0 cache delta!)
    m_l12 = build_vos_model(
        "corrgdn2_l12_1536_asym_mfbank_ps4x_2048", t_len=8, img_size=512, hyena_backend="triton"
    ).to(dev)
    m_l12.eval()
    comp_rep = _evaluate_composed_s2l_rz_hmm_split(
        m_l12, DEFAULT_PRIMARY_VAL_MANIFEST, device=dev, batch_size=4, max_batches=1
    )
    assert json.loads(json.dumps(comp_rep))["n_clips"] == 4
    assert int(comp_rep["eval_recompiles"]) == 0
    assert int(comp_rep["cache_delta"]) == 0
    assert math.isfinite(float(comp_rep["composed_s2l_rz_hmm_bayes_jf"]))
    print(f"\n[L=12 Composed S2L+RZ+HMM 1-batch smoke] {comp_rep}")
    del m_l12
    torch.cuda.empty_cache()
