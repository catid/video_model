"""Pre-gate CPU & GB300 GPU tests for Gen 9A `g9a5_hr64_asymtopk_180s_runner.py` (`#601`)."""

from __future__ import annotations

import pytest
import torch

from gb300_frontier_archs.synthetic_t16.g9a5_hr64_asymtopk_180s_runner import (
    G9A5_FP8_SDPA_KVLS,
    G9A5_FP8_SDPA_QLS,
    G9A5Spec,
    _audit_g9a5_phase1_normuon_zero_leaks,
    attach_g9a5_runtime_hooks,
    install_g9a5_hr64_module,
    reinstall_g9a5_compiled_forwards,
    run_g9a5_dry_run_audit,
    run_g9a5_gpu_smoke,
    unpatch_g9a5_runtime_hooks,
)
from gb300_speedup_lab.loss_corr.hr64_ridgelda_asymtopk_gen9 import compute_asymkv_topk_lkv
from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig


def _build_tiny_ps4x_2tap_model(*, asym_kv_min_hw: int = 8) -> CorrHyena4DV3:
    cfg = VOSModelConfig(
        d_model=128,
        d_ff=256,
        n_layers=8,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        head_dim=64,
        stem_c2=16,
        stem_c4=32,
        dec_dim=64,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_mid_requery=True,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_ptr_dist_bank=True,
        ptr_dist_k_fg=4,
        ptr_dist_k_neg=4,
        use_motion_gate=True,
        asym_kv_pool=True,
        asym_kv_min_hw=int(asym_kv_min_hw),
        two_tap_decoder=True,
        use_pixelshuffle_4x=True,
        use_s8_anchor_corr=False,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        num_registers=4,
        kernel_groups=8,
        kernel_hidden_dim=16,
        kernel_num_layers=2,
        num_blocks=2,
        stem_norm="gn",
    )
    return CorrHyena4DV3(cfg)


def test_g9a5_dry_run_meta_compliance_and_hygiene() -> None:
    assert G9A5Spec().name == "g9a5_v2_s15b_no_occ"
    assert G9A5Spec().inject_occ_residual is False
    rep = run_g9a5_dry_run_audit()
    assert rep["arm"] == "g9a5_v2_s15b_no_occ"
    assert rep["n_tier1_matrices"] == 48
    assert abs(float(rep["zero1_8gpu_imbalance"]) - 1.0) < 1e-6
    assert rep["norm_counts"]["groupnorm_count"] == 18
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["g9a5_routing"]["phase1_normuon_leaks"] == 0
    assert rep["g9a5_routing"]["phase2_normuon_params"] > 0
    assert rep["g9a5_runtime"]["asymkv_topk_layers"] == [6, 7]
    assert rep["g9a5_runtime"]["l_kv_512_t8"] == 3272
    assert rep["g9a5_runtime"]["l_kv_512_t16"] == 5832
    assert rep["g9a5_runtime"]["l_kv_640_t8"] == 5080
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["param_ids_preserved"] is True
    assert rep["unpatch_clean"] is True
    assert rep["zero_leakage_verified"] is True
    assert rep["arm4_anchor_present"] is True
    assert rep["hygiene_clean"] is True


def test_g9a5_fp8_sdpa_whitelist_geometry_alignment() -> None:
    assert compute_asymkv_topk_lkv((8, 32, 32), n_prefix_tokens=8, stride=2, k_per_frame=64) == 3272
    assert compute_asymkv_topk_lkv((16, 32, 32), n_prefix_tokens=8, stride=2, k_per_frame=64) == 5832
    assert compute_asymkv_topk_lkv((8, 40, 40), n_prefix_tokens=8, stride=2, k_per_frame=96) == 5080
    for q_l in (8200, 12808, 16392):
        assert q_l in G9A5_FP8_SDPA_QLS and q_l % 8 == 0
    for kv_l in (3272, 5080, 5832):
        assert kv_l in G9A5_FP8_SDPA_KVLS and kv_l % 8 == 0


def test_g9a5_live_ps4x_2tap_cpu_composition_identity_and_unpatch() -> None:
    torch.manual_seed(2026)
    model = _build_tiny_ps4x_2tap_model(asym_kv_min_hw=8).eval()
    B, T, H, W = 2, 4, 128, 128
    rgb = torch.randn(B, T, 3, H, W)
    pm = torch.zeros(B, 1, H, W)
    pm[:, :, 40:84, 40:84] = 1.0

    with torch.no_grad():
        base_out = model(rgb, pm)

    # 1. HR64-RidgeLDA alone (default inject_occ_residual=False) must preserve exact step-0 identity & occ_proj=None!
    spec_hr = G9A5Spec(enable_hr64_ridgelda=True, enable_asymkv_topk=False, d_lda=16, fuse_hidden=32)
    assert spec_hr.inject_occ_residual is False
    install_g9a5_hr64_module(model, spec_hr)
    assert model.decoder.s8_anchor_corr.hr64.occ_proj is None
    routing = _audit_g9a5_phase1_normuon_zero_leaks(model)
    assert routing["phase1_normuon_leaks"] == 0
    fwd_rep = reinstall_g9a5_compiled_forwards(model, spec_hr)
    assert fwd_rep["s16_hr64_decoder_ok"] is True
    with torch.no_grad():
        hr_out = model(rgb, pm)
    assert "hr64_lda_stats" in hr_out and hr_out["hr64_lda_stats"].shape == (B, T, 4)
    assert torch.allclose(hr_out["mask_logits"], base_out["mask_logits"], atol=1e-6)
    assert torch.equal(hr_out["occ_logits"], base_out["occ_logits"])
    assert unpatch_g9a5_runtime_hooks(model, restore_s8_module=True) >= 2

    # 2. Full g9a_5 composition (HR64-RidgeLDA + AsymKV-TopK on layers 6, 7) train fwd + bwd + 0 B drain!
    model.train()
    spec_full = G9A5Spec(enable_hr64_ridgelda=True, enable_asymkv_topk=True, d_lda=16, fuse_hidden=32, topk_layers=(6, 7))
    install_g9a5_hr64_module(model, spec_full)
    fwd_rep2 = reinstall_g9a5_compiled_forwards(model, spec_full)
    assert fwd_rep2["s16_hr64_decoder_ok"] and fwd_rep2["q2_mid_margin_ok"]
    rt_rep = attach_g9a5_runtime_hooks(model, spec_full)
    assert rt_rep["asymkv_topk_layers"] == [6, 7]

    out_train = model(rgb, pm, return_aux=True)
    assert "hr64_lda_stats" in out_train and torch.isfinite(out_train["hr64_lda_stats"]).all()
    assert model._g9a5_state_bus["topk_calls"] == 2
    assert model._g9a5_state_bus["topk_idx"] is None and model._g9a5_state_bus["topk_thw"] is None

    loss = out_train["mask_logits"].float().pow(2).mean() + out_train["occ_logits"].float().pow(2).mean()
    loss.backward()
    hr64_p = [p for n, p in model.named_parameters() if "s8_anchor_corr" in n]
    assert len(hr64_p) >= 9
    for p in hr64_p:
        assert p.grad is not None and torch.isfinite(p.grad).all()
    for li in (6, 7):
        for role in ("wq", "wk", "wv", "wo"):
            w = getattr(model.blocks[li].mixer, role).weight
            assert w.grad is not None and torch.isfinite(w.grad).all()

    # 3. Clean reversible unpatch restores exact pre-patch baseline forward
    assert unpatch_g9a5_runtime_hooks(model, restore_s8_module=True) >= 4
    model.eval()
    with torch.no_grad():
        restored_out = model(rgb, pm)
    assert "hr64_lda_stats" not in restored_out
    assert torch.allclose(restored_out["mask_logits"], base_out["mask_logits"], atol=1e-6)


def test_g9a5_cpu_edge_cases_min_hw_t1_and_nonsquare() -> None:
    torch.manual_seed(2027)
    # Set asym_kv_min_hw=10 so 128x128 (8x8 grid) falls back to dense (0 topk calls) while 160x192 (10x12) fires!
    model = _build_tiny_ps4x_2tap_model(asym_kv_min_hw=10).eval()
    spec = G9A5Spec(enable_hr64_ridgelda=True, enable_asymkv_topk=True, d_lda=16, fuse_hidden=32, topk_layers=(6, 7))
    install_g9a5_hr64_module(model, spec)
    reinstall_g9a5_compiled_forwards(model, spec)
    attach_g9a5_runtime_hooks(model, spec)

    with torch.no_grad():
        # Small 128x128 (grid 8x8 < min_hw=10) -> dense fallback (0 topk calls)
        o_small = model(torch.randn(1, 3, 3, 128, 128), torch.ones(1, 1, 128, 128))
        assert torch.isfinite(o_small["mask_logits"]).all()
        assert model._g9a5_state_bus["topk_calls"] == 0

        # Non-square 160x192 (grid 10x12 >= min_hw=10) -> AsymKV-TopK active (2 calls) + 0 B drain!
        pm_ns = torch.zeros(1, 1, 160, 192)
        pm_ns[:, :, 40:100, 50:120] = 1.0
        o_ns = model(torch.randn(1, 3, 3, 160, 192), pm_ns)
        assert o_ns["mask_logits"].shape == (1, 3, 1, 160, 192) and torch.isfinite(o_ns["mask_logits"]).all()
        assert model._g9a5_state_bus["topk_calls"] == 2
        assert model._g9a5_state_bus["topk_idx"] is None

        # T=1 single-frame edge case -> 0 topk calls, finite HR64!
        o_t1 = model(torch.randn(1, 1, 3, 160, 192), pm_ns)
        assert o_t1["mask_logits"].shape == (1, 1, 1, 160, 192) and torch.isfinite(o_t1["mask_logits"]).all()
        assert model._g9a5_state_bus["topk_calls"] == 0

    unpatch_g9a5_runtime_hooks(model, restore_s8_module=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 g9a_5 smoke test")
def test_g9a5_gb300_gpu_pregate_smoke() -> None:
    rep = run_g9a5_gpu_smoke(seed=42)
    assert rep["arm"] == "g9a5_v2_s15b_no_occ"
    assert rep["inject_occ_residual"] is False and rep["occ_proj_present"] is False
    assert rep["all_finite"] is True
    assert rep["q1_v2_active_blocks"] == [1, 4, 5]
    assert rep["hr64_stats_seen"] is True
    assert rep["stage_topk_calls"]["256_T8"] == 0
    assert rep["stage_topk_calls"]["384_T8"] == 2
    assert rep["stage_topk_calls"]["512_T8"] == 2
    assert rep["stage_topk_calls"]["512_T16"] == 2
    assert rep["a3d_fp8_plan_count"] == 0
    assert [8200, 3272] in rep["s15_fp8_fwd_plan_lens"] and [8200, 3272] in rep["s15_fp8_bwd_plan_lens"]
    assert [16392, 5832] in rep["s15_fp8_fwd_plan_lens"] and [16392, 5832] in rep["s15_fp8_bwd_plan_lens"]
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["state_bus_clean"] is True
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["norm_counts"]["groupnorm_count"] == 18 and rep["norm_counts"]["rmsnorm2d_count"] == 0
    print(
        f"\n[g9a_5 v2 GB300 Smoke] stage_ms={rep['stage_ms']} peak_vram={rep['peak_vram_gib']} GiB "
        f"s15_fp8_fwd={rep['s15_fp8_fwd_plan_lens']} a3d_fallback={rep['a3d_fp8_plan_count']}"
    )
