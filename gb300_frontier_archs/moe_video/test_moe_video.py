"""Comprehensive CPU & Optional CUDA Unit/Adversarial Test Suite for `gb300_frontier_archs/moe_video/`.

Covers:
  1. Exact `SPEC_VIDEO_MOE.md` (§2, §7, §8) parameter budgets & `17/17` orig `nn.GroupNorm` on all 9 arms.
  2. `#831` `[P0]` zero-confound optimizer partitioning (`0` trunk `.mlp.` leaks in `embedding_params`,
     `0` `.router` in `matrix_params`, `100%` identical AdamW routing for 2D LatentMoE & 3D GMoE routers,
     `100%` 3D `[E, m, n]` expert banks, `100%` parameter coverage).
  3. `BatchedExpertNorMuon` exact mathematical parity vs `second_opt.optimizers.muon.NorMuonOptimizer`
     across 10 steps (`m==n`, `m<n`, `m>n`, `polar_express+specnorm` & `polar_express_aol5+aol`,
     `adamc_wd`, `cautious_wd`, multi-chunk `chunk_size`), dead-expert zero-grad safety, `clip_scale`
     fusion, load-aware damping, ZeRO-1 8-rank equivalence, BF16 momentum, & checkpoint roundtrip.
  4. `VideoGroupedMoE`, `VideoLatentMoE`, `A1` (`GMoE-FS` strict causality & `M`-subset byte bound),
     `A2` (zero-expert exact 0-FLOP/0-output + target `8/12` bias + `fg/bg/boundary` diagnostic),
     `A3` (causal sticky-subset `K=4` & static-patch reuse), and FP64 `gradcheck`.
  5. End-to-end compact `CorrGDN2` forward/backward + `HybridMoEVOSOptimizer` smoke + static hygiene.
  6. Optional CUDA Triton parity, CUDAGraph capture, & `0`-spill / `<= 99 KiB` SMEM hardware audit.
"""

from __future__ import annotations

import contextlib
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from second_opt.optimizers.muon import NorMuonOptimizer
from second_opt.vos.models import build_vos_model

from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
    EXPECTED_ORIG_GROUPNORM,
    audit_expert_normuon_triton_kernels,
    audit_moe_model_and_partition,
    build_corrgdn2_128m_moe_model,
    run_dry_run_audit,
)
from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
    DEFAULT_SOFTMAX_BIAS_U128,
    VIDEO_MOE_ARMS,
    VideoGroupedMoE,
    VideoLatentMoE,
    VideoMoEArmSpec,
    clear_all_moe_pending_counts,
    collect_moe_aux_loss,
    collect_moe_routing_stats,
    compute_fg_vs_bg_zero_expert_stats,
    expert_relu2_reference,
    iter_moe_ffn_modules,
    patch_corrgdn2_with_moe_ffn,
    prepare_moe_for_bf16_inference,
    resolve_video_moe_arm,
    set_a3_eval_mode,
    softmax_calibrated_bias_rate,
    update_all_moe_biases,
    update_lossfree_bias_eligible,
    update_lossfree_bias_with_zero_target,
)
from gb300_frontier_archs.moe_video.expert_normuon import (
    BatchedExpertNorMuon,
    _is_trunk_block_mlp_leak,
    create_moe_vos_optimizer,
    partition_moe_vos_model,
)


# =============================================================================
# 1. All 9 Stage-2 Arms Meta-Device Budget, GroupNorm, & `#831` Partition Tests
# =============================================================================


@pytest.mark.parametrize("arm_name", list(VIDEO_MOE_ARMS.keys()))
def test_all_9_arms_meta_param_counts_and_groupnorm(arm_name: str) -> None:
    spec = resolve_video_moe_arm(arm_name)
    model, patch_info = build_corrgdn2_128m_moe_model(
        spec, img_size=512, device="meta", use_ptr_dist_bank=False
    )
    rep = audit_moe_model_and_partition(model, spec, check_spec_budget=True)
    assert rep["groupnorm_count"] == EXPECTED_ORIG_GROUPNORM
    assert rep["rmsnorm2d_count"] == 0
    assert rep["embedding_mlp_leaks"] == 0
    assert rep["matrix_router_leaks"] == 0
    if spec.arch_kind == "dense":
        assert patch_info["moe_blocks"] == []
        assert rep["partition"]["expert_bank_count"] == 0
        assert rep["partition"]["moe_router_count"] == 0
    else:
        assert patch_info["moe_blocks"] == [1, 2, 3, 4, 5, 6, 7]
        assert rep["partition"]["expert_bank_count"] == 14  # 7 MoE blocks * (w1, w2)
        assert rep["partition"]["moe_router_count"] == 7   # 7 MoE blocks * 1 router


def test_a1_gmoe_fs_matches_dense_roofline_parity() -> None:
    reports = {r["arm"]: r for r in run_dry_run_audit(["V0", "V3", "V3_n256", "A1", "A2"])}
    v0_512 = reports["V0"]["roofline"]["resolutions"]["512x512"]
    a1_512 = reports["A1"]["roofline"]["resolutions"]["512x512"]
    v3_256_512 = reports["V3_n256"]["roofline"]["resolutions"]["512x512"]
    # A1 (1.02B) must match Dense-128M latency parity at 512^2 while V3_n256 is >2x slower!
    assert a1_512["bf16_us"] == pytest.approx(v0_512["bf16_us"], rel=1e-3)
    assert a1_512["nvfp4_us"] == pytest.approx(v0_512["nvfp4_us"], rel=1e-3)
    assert v3_256_512["bf16_us"] > 2.0 * v0_512["bf16_us"]
    # A1 adds literally ZERO extra params over full-routing V3_n256
    assert reports["A1"]["params"]["total_params"] == reports["V3_n256"]["params"]["total_params"]
    assert reports["A1"]["roofline"]["l2_expert_working_set_nvfp4_mb"] <= 70.0


def test_router_optimizer_zero_confound_latent_vs_gmoe() -> None:
    """Prove LatentMoE 2D `router.weight` and GMoE 3D `router_w` land in the EXACT same AdamW group."""
    for arm_name in ("V2", "V2b", "V3", "A1", "A2"):
        spec = resolve_video_moe_arm(arm_name)
        # Compact model on CPU to actually instantiate full `create_moe_vos_optimizer`
        compact = VideoMoEArmSpec(
            name=spec.name,
            short=spec.short,
            description=spec.description,
            arch_kind=spec.arch_kind,
            d_model=128,
            d_ff_dense=256,
            first_k_dense=1,
            groups=spec.groups if spec.arch_kind == "gmoe" else 1,
            experts_per_group=8,
            top_k=2,
            latent_dim=32 if spec.arch_kind in ("latent", "gmoe") else 128,
            expert_ffn=32,
            shared_ffn=64,
            latent_norm=spec.latent_norm,
            latent_scale=spec.latent_scale,
            frame_subset_m=4 if spec.frame_subset_m is not None else None,
            num_zero_experts=4 if spec.num_zero_experts > 0 else 0,
            target_nonzero=1.5 if spec.num_zero_experts > 0 else None,
        )
        m = build_vos_model(
            compact.preset,
            img_size=64,
            d_model=compact.d_model,
            d_ff=compact.d_ff_dense,
            kernel_groups=32,
            head_dim=32,
            use_ptr_dist_bank=False,
        )
        patch_corrgdn2_with_moe_ffn(m, compact, expert_backend="reference")
        opt = create_moe_vos_optimizer(m, expert_opt_mode="expert_normuon", expert_use_cudagraph=False)

        router_groups = [g for g in opt.param_groups if g.get("group_name") == "aux_moe_router"]
        expert_groups = [g for g in opt.param_groups if g.get("group_name") == "expert_bank_normuon"]
        assert len(router_groups) == 1
        assert len(router_groups[0]["params"]) == 7
        assert float(router_groups[0]["weight_decay"]) == 0.0, (
            f"#967/#968: aux_moe_router weight_decay must default to 0.0, got {router_groups[0]['weight_decay']}"
        )
        assert len(expert_groups) == 1
        assert len(expert_groups[0]["params"]) == 14
        # Verify router params are in aux_opt (AdamW), NOT matrix_opt (NorMuon)!
        router_ids = {id(p) for p in router_groups[0]["params"]}
        mat_ids = {id(p) for g in opt.matrix_opt.param_groups for p in g["params"]}
        assert router_ids.isdisjoint(mat_ids)
        # Verify zero trunk block .mlp. leaks in embedding_params
        assert not any(_is_trunk_block_mlp_leak(nm) for nm, _ in opt.moe_partition.embedding_params)


# =============================================================================
# 2. `BatchedExpertNorMuon` Mathematical Parity & Adversarial Tests (CPU)
# =============================================================================


@pytest.mark.parametrize(
    "shape,ns_mode,ns_steps,ns_precond",
    [
        ((8, 32, 32), "polar_express", 6, "specnorm"),
        ((7, 24, 48), "polar_express", 6, "specnorm"),
        ((7, 48, 24), "polar_express_aol5", 5, "aol"),
        ((6, 32, 32), "jordan", 5, "none"),
    ],
)
def test_batched_expert_normuon_exact_parity_vs_normuon_optimizer(
    shape: tuple[int, int, int],
    ns_mode: str,
    ns_steps: int,
    ns_precond: str,
) -> None:
    """Bit-accurate 10-step parity vs independent per-expert `NorMuonOptimizer` across multi-chunk splits."""
    torch.manual_seed(123)
    E, m, n = shape
    w_init = torch.randn(E, m, n, dtype=torch.float32) * 0.05

    # Reference: E independent 2D parameters in upstream NorMuonOptimizer
    ref_params = [nn.Parameter(w_init[e].clone()) for e in range(E)]
    ref_opt = NorMuonOptimizer(
        ref_params,
        lr=1.5e-3,
        momentum=0.95,
        beta2=0.95,
        nesterov=True,
        nesterov_alpha=0.5,
        weight_decay=0.05,
        ns_mode=ns_mode,
        ns_steps=ns_steps,
        ns_precond=ns_precond,
        scale_mode="mup_okls",
        mup_gamma=0.5,
        normuon_eps=1e-10,
        normuon_axis="long",
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=False,
        use_triton=False,
        use_cudagraph=False,
    )

    # Candidate: 1 stacked 3D bank in BatchedExpertNorMuon with small chunk_size=3 forcing multi-chunk!
    cand_p = nn.Parameter(w_init.clone())
    cand_opt = BatchedExpertNorMuon(
        [cand_p],
        lr=1.5e-3,
        momentum=0.95,
        beta2=0.95,
        nesterov=True,
        nesterov_alpha=0.5,
        weight_decay=0.05,
        ns_mode=ns_mode,
        ns_steps=ns_steps,
        ns_precond=ns_precond,
        scale_mode="mup_okls",
        mup_gamma=0.5,
        normuon_eps=1e-10,
        normuon_axis="long",
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=False,
        chunk_size=3,
        use_triton=False,
        use_cudagraph=False,
    )

    for step in range(10):
        # Simulate cosine LR decay to also verify adamc_wd scaling
        lr_cur = 1.5e-3 * (0.2 + 0.8 * math.cos(step * 0.15))
        ref_opt.param_groups[0]["lr"] = lr_cur
        cand_opt.param_groups[0]["lr"] = lr_cur

        g_bank = torch.randn(E, m, n, dtype=torch.float32) * 0.1
        # Make expert 0 dead on step 0 to test zero-grad parity too!
        if step == 0:
            g_bank[0].zero_()
        cand_p.grad = g_bank.clone()
        for e in range(E):
            ref_params[e].grad = g_bank[e].clone()

        ref_opt.step()
        cand_opt.step()

    ref_stack = torch.stack([p.detach() for p in ref_params], dim=0)
    max_diff = float((cand_p.detach() - ref_stack).abs().max().item())
    assert max_diff < 1e-6, f"Parity drift {max_diff:.3e} for shape={shape}, mode={ns_mode}"


def test_batched_expert_normuon_dead_expert_clip_scale_and_load_damping() -> None:
    torch.manual_seed(7)
    E, m, n = 8, 16, 16
    w0 = torch.randn(E, m, n, dtype=torch.float32) * 0.1
    p = nn.Parameter(w0.clone())
    opt = BatchedExpertNorMuon(
        [p],
        lr=1e-2,
        weight_decay=0.1,
        cautious_wd=True,
        load_damping_power=0.5,
        load_damping_min=0.25,
        zero_count_freeze=True,
        use_triton=False,
        use_cudagraph=False,
    )

    # Expert 0: dead (grad==0); Expert 1: zero-count frozen; Expert 2: low load; Expert 3..7: normal/high load
    g = torch.randn(E, m, n) * 0.1
    g[0].zero_()
    p.grad = g
    counts = torch.tensor([0, 0, 10, 100, 100, 100, 100, 100], dtype=torch.int64)
    opt.set_expert_counts(p, counts)
    opt.step()

    assert torch.isfinite(p.data).all()
    # Expert 0 had grad=0 & m=0 -> u=0 -> strictly unchanged!
    assert float((p.data[0] - w0[0]).abs().max().item()) == 0.0
    # Expert 1 had count=0 with zero_count_freeze=True -> #903 [P2]: BOTH LR and CWD frozen -> strictly 0.0!
    delta_1 = float((p.data[1] - w0[1]).norm().item())
    delta_2 = float((p.data[2] - w0[2]).norm().item())
    delta_3 = float((p.data[3] - w0[3]).norm().item())
    assert delta_1 == 0.0
    assert delta_1 < delta_2 < delta_3

    # Test clip_scale = 0.0 safely zeroes NaN/Inf gradients (like FusedGPUZClip skip step!)
    w_before = p.data.clone()
    g_bad = torch.randn(E, m, n)
    g_bad[4, 0, 0] = float("inf")
    p.grad = g_bad
    opt.set_fused_clip_scale(torch.tensor(0.0, dtype=torch.float32))
    opt.step()
    assert torch.isfinite(p.data).all()
    # Expert 0 still strictly untouched (m was 0 and cs*g == 0)
    assert float((p.data[0] - w_before[0]).abs().max().item()) == 0.0


def test_batched_expert_normuon_zero1_8rank_exact_equivalence() -> None:
    """Mock 8-rank ZeRO-1 expert-dimension sharding must match unsharded `world_size=1` exactly."""
    torch.manual_seed(99)
    E, m, n = 16, 16, 16
    W = 8
    w_init = torch.randn(E, m, n) * 0.05

    p_full = nn.Parameter(w_init.clone())
    opt_full = BatchedExpertNorMuon([p_full], lr=2e-3, weight_decay=0.05, use_triton=False, use_cudagraph=False)

    rank_params = [nn.Parameter(w_init.clone()) for _ in range(W)]
    rank_opts = [
        BatchedExpertNorMuon(
            [rank_params[r]],
            lr=2e-3,
            weight_decay=0.05,
            shard_rank=r,
            shard_world_size=W,
            use_triton=False,
            use_cudagraph=False,
        )
        for r in range(W)
    ]

    for _step in range(5):
        g = torch.randn(E, m, n) * 0.1
        p_full.grad = g.clone()
        opt_full.step()

        for r in range(W):
            rank_params[r].grad = g.clone()
            rank_opts[r].step()

        # Mock all_gather across 8 ranks in FP32
        shards = [rank_params[r].data[r * (E // W) : (r + 1) * (E // W)].clone() for r in range(W)]
        gathered = torch.stack(shards, dim=0)
        for r in range(W):
            rank_opts[r].sync_sharded_experts(
                all_gather_op=lambda recv, _send, g_t=gathered: recv.copy_(g_t),
                comm_dtype=torch.float32,
            )

    for r in range(W):
        diff = float((rank_params[r].data - p_full.data).abs().max().item())
        assert diff < 1e-6, f"ZeRO-1 rank {r} drift {diff:.3e}"
    # Verify per-rank momentum/V state is strictly smaller than full
    assert rank_opts[0].state[rank_params[0]]["momentum_buffer"].shape == (E // W, m, n)


def test_batched_expert_normuon_state_dict_roundtrip_and_bf16_momentum() -> None:
    torch.manual_seed(11)
    p1 = nn.Parameter(torch.randn(8, 16, 16) * 0.05)
    p2 = nn.Parameter(p1.data.clone())
    opt1 = BatchedExpertNorMuon([p1], lr=2e-3, momentum_dtype=torch.bfloat16, use_triton=False, use_cudagraph=False)
    opt2 = BatchedExpertNorMuon([p2], lr=2e-3, momentum_dtype=torch.bfloat16, use_triton=False, use_cudagraph=False)

    for _ in range(3):
        g = torch.randn_like(p1) * 0.1
        p1.grad = g.clone()
        p2.grad = g.clone()
        opt1.step()
        opt2.step()

    # Save & reload opt1 state via deepcopy into fresh opt3 on cloned weights (no storage aliasing!)
    import copy

    p3 = nn.Parameter(p1.data.clone())
    opt3 = BatchedExpertNorMuon([p3], lr=2e-3, momentum_dtype=torch.bfloat16, use_triton=False, use_cudagraph=False)
    opt3.load_state_dict(copy.deepcopy(opt1.state_dict()))
    assert opt3.state[p3]["momentum_buffer"].data_ptr() != opt1.state[p1]["momentum_buffer"].data_ptr()
    assert opt3.state[p3]["second_momentum_buffer"].data_ptr() != opt1.state[p1]["second_momentum_buffer"].data_ptr()

    for _ in range(3):
        g = torch.randn_like(p1) * 0.1
        p1.grad = g.clone()
        p3.grad = g.clone()
        opt1.step()
        opt3.step()

    assert float((p1.data - p3.data).abs().max().item()) < 1e-5
    assert opt1.state[p1]["momentum_buffer"].dtype == torch.bfloat16
    assert opt3.state[p3]["momentum_buffer"].dtype == torch.bfloat16
    assert opt3.state[p3]["step"] == 6


# =============================================================================
# 3. ReLU^2 Gradcheck, `GMoE-FS` (`A1`), Zero-Experts (`A2`), & `A3` Eval Tests
# =============================================================================


def test_expert_relu2_fp64_gradcheck() -> None:
    torch.manual_seed(0)
    S, Din, Fdim, Dout, E, k = 6, 4, 5, 4, 4, 2
    x = torch.randn(S, Din, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(E, Fdim, Din, dtype=torch.float64, requires_grad=True) * 0.3
    w2 = torch.randn(E, Dout, Fdim, dtype=torch.float64, requires_grad=True) * 0.3
    gate = torch.softmax(torch.randn(S, k, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    # Include sentinel zero-expert slot `E` (=4) to verify exact 0-contribution & 0-grad on zero experts!
    idx = torch.tensor([[0, 4], [1, 2], [4, 4], [3, 0], [2, 4], [1, 3]], dtype=torch.int32)

    assert torch.autograd.gradcheck(
        lambda x_, g_, w1_, w2_: expert_relu2_reference(x_, idx, g_, w1_, w2_, num_real_experts=E),
        (x, gate, w1, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    # Row 2 picked ONLY zero experts [4, 4] -> output MUST be literally 0.0!
    y = expert_relu2_reference(x, idx, gate, w1, w2, num_real_experts=E)
    assert float(y[2].abs().max().item()) == 0.0


def test_gmoe_fs_strict_frame_causality_and_subset_bound() -> None:
    """Prove `GMoE-FS` (`A1`): (1) 0.0 future leakage across frames/prefix, (2) <= M experts/frame."""
    torch.manual_seed(42)
    B, T, N_frame, R, D = 2, 4, 16, 4, 32
    G, N_real, M, k = 4, 16, 4, 2

    mod = VideoGroupedMoE(
        d_model=D,
        groups=G,
        experts_per_group=N_real,
        top_k=k,
        expert_ffn=16,
        shared_ffn=16,
        frame_subset_m=M,
        frame_bias_rate=1e-2,
        bias_rate=1e-2,
        expert_backend="reference",
    )
    mod.train()

    x1 = torch.randn(B, R + T * N_frame, D)
    x2 = x1.clone()
    # Perturb frames 1, 2, 3 violently (leave prefix 0..R-1 and frame 0 untouched!)
    x2[:, R + N_frame :] = torch.randn_like(x2[:, R + N_frame :]) * 10.0

    y1 = mod(x1, num_frames=T, num_prefix=R)
    # Check frame_counts & subset_miss_rate populated cleanly
    assert mod.last_frame_counts is not None and mod.last_frame_counts.shape == (G, N_real)
    assert int(mod.last_frame_counts.sum().item()) == B * T * G * M
    assert mod.last_subset_miss_rate is not None
    assert 0.0 <= float(mod.last_subset_miss_rate.item()) <= 1.0

    # Verify update_bias updates BOTH route_bias AND frame_route_bias
    c_before = mod.frame_route_bias.clone()
    b_before = mod.route_bias.clone()
    mod.update_bias()
    assert not torch.equal(mod.frame_route_bias, c_before)
    assert not torch.equal(mod.route_bias, b_before)

    # Now freeze bias updates and test strict causality on x1 vs x2!
    mod.eval()
    y1_e = mod(x1, num_frames=T, num_prefix=R)
    y2_e = mod(x2, num_frames=T, num_prefix=R)
    # Prefix tokens (0..R-1) AND Frame 0 tokens (R..R+N_frame-1) must be BIT-EXACT (0.0 diff)!
    assert float((y1_e[:, : R + N_frame] - y2_e[:, : R + N_frame]).abs().max().item()) == 0.0
    # Future frames must differ
    assert float((y1_e[:, R + N_frame :] - y2_e[:, R + N_frame :]).abs().max().item()) > 1e-3

    # Verify exact M-subset cap per single frame (B=1, T=1): at most G * M experts touched!
    x_1f = torch.randn(1, R + 64, D)
    _ = mod(x_1f, num_frames=1, num_prefix=R)
    touched_per_group = (mod.last_real_counts > 0).sum(dim=-1)  # [G]
    assert int(touched_per_group.max().item()) <= M


def test_gmoe_fs_eligibility_normalized_bias_skips_unselected_experts() -> None:
    """Regression for #878 [P1]: under GMoE-FS, experts with E_i == 0 MUST NOT drift route_bias!"""
    torch.manual_seed(1234)
    # 1. Direct unit test of `update_lossfree_bias_eligible` including edge cases
    bias = torch.zeros(2, 4)
    counts = torch.tensor([[0, 60, 20, 40], [0, 0, 0, 0]], dtype=torch.int64)
    elig = torch.tensor([[0, 100, 100, 100], [0, 0, 0, 0]], dtype=torch.int64)
    update_lossfree_bias_eligible(bias, counts, elig, rate=0.01)
    # Expert 0 in group 0 (E_0 == 0) and ALL experts in group 1 (all E == 0) must stay strictly 0.0!
    assert float(bias[0, 0].item()) == 0.0
    assert float(bias[1].abs().max().item()) == 0.0
    # Group 0 eligible rates: [0.6, 0.2, 0.4] -> mean=0.4 -> signs [-1, +1, 0]
    assert float(bias[0, 1].item()) == pytest.approx(-0.01, abs=1e-6)
    assert float(bias[0, 2].item()) == pytest.approx(+0.01, abs=1e-6)
    assert float(bias[0, 3].item()) == pytest.approx(0.0, abs=1e-6)

    # 1b. Direct unit test with explicit `target_rate` (stacked A1+A2)
    bias_t = torch.zeros(1, 4)
    update_lossfree_bias_eligible(
        bias_t,
        torch.tensor([[0, 20, 60, 40]], dtype=torch.int64),
        torch.tensor([[0, 100, 100, 100]], dtype=torch.int64),
        rate=0.01,
        target_rate=0.5,
    )
    assert float(bias_t[0, 0].item()) == 0.0  # E_0 == 0 strictly skipped!
    assert float(bias_t[0, 1].item()) == pytest.approx(+0.01, abs=1e-6)  # 0.2 < 0.5
    assert float(bias_t[0, 2].item()) == pytest.approx(-0.01, abs=1e-6)  # 0.6 > 0.5
    assert float(bias_t[0, 3].item()) == pytest.approx(+0.01, abs=1e-6)  # 0.4 < 0.5

    # 2. Live VideoGroupedMoE (pure A1 AND stacked A1+A2) over 20 steps with Expert 0 excluded from A
    for n_zero in (0, 4):
        mod = VideoGroupedMoE(
            d_model=32,
            groups=4,
            experts_per_group=8,
            num_zero_experts=n_zero,
            top_k=2,
            target_nonzero=1.5 if n_zero > 0 else None,
            expert_ffn=16,
            shared_ffn=0,
            frame_subset_m=4,
            bias_rate=1e-3,
            frame_bias_rate=1e-9,  # active c_g lookup, tiny step so Expert 0 stays strictly excluded
            expert_backend="reference",
        )
        mod.train()
        mod.frame_route_bias[:, 0] = -100.0
        mod.frame_route_bias[:, 1:] = +10.0

        for _ in range(20):
            x = torch.randn(2, 4, 4, 4, 32)  # [B=2, T=4, Hp=4, Wp=4, D=32]
            _ = mod(x)
            assert mod.last_eligible_counts is not None
            assert int(mod.last_eligible_counts[:, 0].max().item()) == 0
            assert int(mod.last_counts[:, 0].max().item()) == 0
            mod.update_bias()

        # Expert 0 NEVER entered A -> its token route_bias MUST be strictly 0.0 after 20 updates!
        assert float(mod.route_bias[:, 0].abs().max().item()) == 0.0
        # Eligible real experts MUST have moved
        assert float(mod.route_bias[:, 1:8].abs().max().item()) > 0.0


def test_softmax_calibrated_bias_rate_and_routing_diagnostics() -> None:
    """Verify #874 softmax-calibrated bias_rate scaling across all MoE arms & #878 [P2] diagnostics."""
    for name, spec in VIDEO_MOE_ARMS.items():
        if spec.arch_kind == "dense":
            continue
        n_slots = spec.experts_per_group + spec.num_zero_experts
        expected_u = softmax_calibrated_bias_rate(n_slots, base_u_128=DEFAULT_SOFTMAX_BIAS_U128)
        assert spec.bias_rate == pytest.approx(expected_u, rel=1e-6), f"Arm {name} bias_rate mismatch"
        if spec.frame_subset_m is not None:
            expected_fc = softmax_calibrated_bias_rate(spec.experts_per_group, base_u_128=DEFAULT_SOFTMAX_BIAS_U128)
            assert spec.frame_bias_rate == pytest.approx(expected_fc, rel=1e-6), f"Arm {name} frame_bias_rate mismatch"

    # Verify #878 [P2] per-layer diagnostics (`mean_pmax`, `router_entropy`, `frame_max_vio`, `subset_churn`)
    torch.manual_seed(31)

    class _Wrap(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            blk = nn.Module()
            blk.mlp = m
            self.blocks = nn.ModuleList([blk])

    gmoe = VideoGroupedMoE(
        d_model=32, groups=4, experts_per_group=16, top_k=2, expert_ffn=16,
        frame_subset_m=4, expert_backend="reference",
    )
    _ = gmoe(torch.randn(2, 4, 4, 4, 32))
    rs_g = collect_moe_routing_stats(_Wrap(gmoe))
    assert rs_g["mean_frame_max_vio"] is not None and rs_g["mean_frame_max_vio"] >= 0.0
    assert rs_g["mean_pmax"] is not None and 0.0 < rs_g["mean_pmax"] <= 1.0
    assert rs_g["mean_router_entropy"] is not None and rs_g["mean_router_entropy"] > 0.0
    assert rs_g["mean_subset_churn"] is not None and 0.0 <= rs_g["mean_subset_churn"] <= 1.0

    lmoe = VideoLatentMoE(
        d_model=32, latent_dim=16, num_experts=16, top_k=2, expert_ffn=16, expert_backend="reference"
    )
    _ = lmoe(torch.randn(2, 16, 32))
    rs_l = collect_moe_routing_stats(_Wrap(lmoe))
    assert rs_l["mean_pmax"] is not None and 0.0 < rs_l["mean_pmax"] <= 1.0
    assert rs_l["mean_router_entropy"] is not None and rs_l["mean_router_entropy"] > 0.0
    assert rs_l["mean_frame_max_vio"] is None
    assert rs_l["mean_subset_churn"] is None


def test_a2_zero_experts_target_bias_and_fg_bg_stats() -> None:
    """Verify A2 zero-expert 0-output, target-aware 8/12 bias steering, & fg/bg/boundary diagnostic."""
    torch.manual_seed(5)
    # 1. Target-aware bias steering: starting from 50/50 split (6/12), bias must push toward 8/12 real!
    bias = torch.zeros(4, 256)
    counts_half = torch.zeros(4, 256, dtype=torch.int64)
    counts_half[:, :128] = 60   # 6/12 real (< target 8/12)
    counts_half[:, 128:] = 60   # 6/12 zero (> target 4/12)
    update_lossfree_bias_with_zero_target(
        bias, counts_half, num_real=128, num_zero=128, top_k=12, target_nonzero=8.0, rate=0.01
    )
    assert float(bias[:, :128].mean().item()) == pytest.approx(+0.01, abs=1e-6)
    assert float(bias[:, 128:].mean().item()) == pytest.approx(-0.01, abs=1e-6)

    # 2. Exact zero-output when router strongly prefers zero-experts
    mod = VideoGroupedMoE(
        d_model=32,
        groups=4,
        experts_per_group=8,
        num_zero_experts=8,
        top_k=4,
        target_nonzero=2.5,
        expert_ffn=16,
        shared_ffn=0,  # disable shared to verify pure routed output == 0.0!
        bias_rate=1e-3,
        expert_backend="reference",
    )
    # Force every token to select ONLY zero experts via route_bias
    mod.route_bias[:, :8] = -100.0
    mod.route_bias[:, 8:] = +100.0
    x = torch.randn(1, 2, 4, 4, 32)  # 5-D input [B=1, T=2, Hp=4, Wp=4, D=32]
    y = mod(x)
    assert float(y.abs().max().item()) == 0.0
    assert float(mod.last_zero_frac.item()) == pytest.approx(1.0, abs=1e-6)

    # 3. Verify compute_fg_vs_bg_zero_expert_stats on a tiny wrapper model
    class _DummyModel(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            blk = nn.Module()
            blk.mlp = m
            self.blocks = nn.ModuleList([blk])

    dummy = _DummyModel(mod)
    target_masks = torch.zeros(1, 2, 1, 16, 16)
    target_masks[:, :, :, 4:12, 4:12] = 1.0  # center square FG, outer ring BG
    stats = compute_fg_vs_bg_zero_expert_stats(dummy, target_masks)
    # 4. Also verify non-square val aspect ratio (e.g., 4x8 patch grid -> 16x32 mask)
    x_rect = torch.randn(1, 2, 4, 8, 32)
    _ = mod(x_rect)
    rect_masks = torch.zeros(1, 2, 1, 16, 32)
    rect_masks[:, :, :, 4:12, 8:24] = 1.0
    stats_rect = compute_fg_vs_bg_zero_expert_stats(dummy, rect_masks)
    assert stats_rect["fg_zero_frac"] == pytest.approx(1.0, abs=1e-5)
    assert stats_rect["bg_zero_frac"] == pytest.approx(1.0, abs=1e-5)


def test_a2_sentinel_tail_ieee754_nan_tail_adversarial_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial regression for #855 [P0]: poison `grouped_mm` tail `offs[-1]:` with NaN in BOTH fwd & bwd!"""
    import torch.nn.functional as _F
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import expert_relu2_grouped_mm_cuda

    class _NaNTailGroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b_ekn, offs):
            # b_ekn has shape [E, K, N]
            out = torch.full((a.shape[0], b_ekn.shape[2]), float("nan"), dtype=a.dtype, device=a.device)
            starts = [0] + offs.tolist()
            for e in range(b_ekn.shape[0]):
                s0, s1 = starts[e], starts[e + 1]
                if s1 > s0:
                    out[s0:s1] = a[s0:s1] @ b_ekn[e]
            ctx.save_for_backward(a, b_ekn, offs)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            a, b_ekn, offs = ctx.saved_tensors
            # Intentionally fill unvisited tail of grad_a with NaN to simulate uninitialized HBM!
            grad_a = torch.full_like(a, float("nan"))
            grad_b = torch.zeros_like(b_ekn)
            starts = [0] + offs.tolist()
            for e in range(b_ekn.shape[0]):
                s0, s1 = starts[e], starts[e + 1]
                if s1 > s0:
                    grad_a[s0:s1] = grad_out[s0:s1] @ b_ekn[e].T
                    grad_b[e] = a[s0:s1].T @ grad_out[s0:s1]
            return grad_a, grad_b, None

    monkeypatch.setattr(_F, "grouped_mm", lambda a, b, offs=None: _NaNTailGroupedMM.apply(a, b, offs))

    torch.manual_seed(3)
    S, Din, Fdim, Dout, E_real, k = 8, 6, 8, 6, 4, 2
    x = torch.randn(S, Din, requires_grad=True)
    w1 = (torch.randn(E_real, Fdim, Din) * 0.2).requires_grad_(True)
    w2 = (torch.randn(E_real, Dout, Fdim) * 0.2).requires_grad_(True)
    gate = torch.softmax(torch.randn(S, k), dim=-1).detach().requires_grad_(True)
    idx = torch.tensor([[0, 4], [4, 4], [1, 2], [3, 4], [4, 0], [2, 1], [4, 3], [0, 2]], dtype=torch.int32)

    y = expert_relu2_grouped_mm_cuda(x, idx, gate, w1, w2, has_zero_experts=True)
    assert torch.isfinite(y).all()
    assert float(y[1].abs().max().item()) == 0.0
    (y * torch.randn_like(y)).sum().backward()
    for t, nm in ((x.grad, "dx"), (w1.grad, "dw1"), (w2.grad, "dw2"), (gate.grad, "dgate")):
        assert t is not None and torch.isfinite(t).all(), f"NaN tail leaked into {nm}!"
    assert float(gate.grad[idx >= E_real].abs().max().item()) == 0.0
    # Also verify empty s==0 edge case
    y_empty = expert_relu2_grouped_mm_cuda(
        x[:0], idx[:0], gate[:0], w1, w2, has_zero_experts=True
    )
    assert y_empty.shape == (0, Dout)


def test_audit_triton_kernels_rejects_empty_and_walks_device_caches() -> None:
    """Regression for #851 [P0] #1: empty audit MUST fail; Triton 3.9 `device_caches` MUST be walked."""
    from gb300_frontier_archs.moe_video import expert_normuon as _en

    orig = dict(_en._COMPILED_EXPERT_NORMUON_KERNELS)
    try:
        _en._COMPILED_EXPERT_NORMUON_KERNELS.clear()
        hw_empty = audit_expert_normuon_triton_kernels()
        assert hw_empty["compiled_entries"] == 0
        assert hw_empty["passed_hw_gate"] is False

        class _FakeMeta:
            shared = 16384
            n_spills = 0

        class _FakeCompiled:
            def __init__(self) -> None:
                self.inited = False
                self.n_spills = 0
                self.n_regs = 40
                self.metadata = _FakeMeta()

            def _init_handles(self) -> None:
                self.inited = True

        ck = _FakeCompiled()

        class _FakeJit:
            device_caches = {0: ({("k",): ck}, None)}

        _en._COMPILED_EXPERT_NORMUON_KERNELS["_fake_kernel"] = _FakeJit()
        hw_ok = audit_expert_normuon_triton_kernels()
        assert ck.inited is True
        assert hw_ok["compiled_entries"] == 1
        assert hw_ok["max_spills"] == 0
        assert hw_ok["max_smem_kib"] == pytest.approx(16.0)
        assert hw_ok["passed_hw_gate"] is True

        # #903/#909 [P2]: Missing measurements or failed _init_handles MUST fail HW gate!
        class _BrokenCompiled:
            def _init_handles(self) -> None:
                raise RuntimeError("boom")

        class _BrokenJit:
            device_caches = {0: ({("bad",): _BrokenCompiled()}, None)}

        _en._COMPILED_EXPERT_NORMUON_KERNELS["_broken_kernel"] = _BrokenJit()
        hw_bad = audit_expert_normuon_triton_kernels()
        assert hw_bad["passed_hw_gate"] is False
    finally:
        _en._COMPILED_EXPERT_NORMUON_KERNELS.clear()
        _en._COMPILED_EXPERT_NORMUON_KERNELS.update(orig)


def test_stage2_train_runner_api_signatures_cpu() -> None:
    """Regression for #851 [P0] #2 + #903/#909: verify every external API called in `run_stage2_svos_train`."""
    import inspect
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
    from second_opt.vos.train_vos import VOSLoss
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_manifest
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import MoEHexaAveragerAdapter
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import CachedVOSValSplit, evaluate_full_dual_val
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale

    # FusedGPUZClip + opt.set_fused_clip_scale() binding check (#903 [P1] #2)
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8)
    zclip = FusedGPUZClip("cpu", zmax=2.5, max_norm=1.0, apply_scale=False, use_triton=False, guard_nonfinite=True)
    opt = BatchedExpertNorMuon([nn.Parameter(torch.randn(2, 4, 4))], use_triton=False, use_cudagraph=False)
    opt.set_fused_clip_scale(zclip.clip_scale)
    assert opt._fused_clip_scale is zclip.clip_scale
    _ = zclip.clip([p])

    # VOSLossGen9V2(VOSLoss(...)) accepts aux_mask_logits (list[Tensor]) & return_metrics=False (#909 [P1] #3 / [P2])
    crit = VOSLossGen9V2(VOSLoss(loss_version="v2"), device="cpu")
    logits = torch.randn(1, 2, 1, 16, 16)
    targets = (torch.rand(1, 2, 1, 16, 16) > 0.5).float()
    loss_val, metrics = crit(logits, targets, aux_mask_logits=[logits], return_metrics=False)
    assert isinstance(loss_val, torch.Tensor) and isinstance(metrics, dict)

    # compute_lr_scale(cfg, step_1based, total_steps)
    sched_cfg = SCHEDULE_PRESETS.get("cos_wsd_30_d2z", next(iter(SCHEDULE_PRESETS.values())))
    sc = compute_lr_scale(sched_cfg, 1, 100)
    assert 0.0 <= sc <= 1.0

    # Bind checks on data & eval constructors without touching disk/GPU
    inspect.signature(VOSMemmapDataset).bind("dummy.json", load_siblings=True)
    inspect.signature(DistributedVOSLoader).bind(object(), batch_size=4, rank=0, world_size=1, seed=42)
    inspect.signature(R14VOSBatchPrefetcher).bind(object(), "cpu", **dict(GEN8B_BASE_AUG))
    inspect.signature(CachedVOSValSplit).bind("dummy.json", batch_size=16)
    inspect.signature(MoEHexaAveragerAdapter).bind(object())
    inspect.signature(evaluate_full_dual_val).bind(
        object(), criterion=crit, primary_split=None, custom_split=None, averagers=None, device="cpu"
    )
    inspect.signature(evaluate_gen9_eval_v3_manifest).bind(object(), "dummy.json", device="cpu")
    inspect.signature(evaluate_long_horizon_t16).bind(object(), None, device="cpu")


def test_a3_sticky_subset_causality_and_static_patch_reuse() -> None:
    torch.manual_seed(17)
    B, T, Hp, Wp, D = 1, 4, 4, 4, 32
    mod = VideoGroupedMoE(
        d_model=D,
        groups=4,
        experts_per_group=16,
        top_k=2,
        expert_ffn=16,
        shared_ffn=16,
        frame_subset_m=4,
        sticky_subset_k=4,
        sticky_hysteresis=0.05,
        eval_static_patch_tau=0.05,
        expert_backend="reference",
    )
    mod.eval()
    # Identical repeated frames -> 100% static reuse on frames 1..3!
    f0 = torch.randn(B, 1, Hp, Wp, D)
    x_static = f0.expand(B, T, Hp, Wp, D).contiguous()
    y_static = mod(x_static)
    assert mod.last_static_reuse_frac is not None
    assert float(mod.last_static_reuse_frac.item()) == pytest.approx(1.0, abs=1e-6)
    # Causality check under sticky_subset_k=4: perturbing frames 1..3 leaves frame 0 bit-exact!
    x_pert = x_static.clone()
    x_pert[:, 1:] = torch.randn_like(x_pert[:, 1:]) * 5.0
    y_pert = mod(x_pert)
    assert float((y_static[:, 0] - y_pert[:, 0]).abs().max().item()) == 0.0


# =============================================================================
# 4. End-to-End Compact `CorrGDN2` CPU Smoke & Static Hygiene Checks
# =============================================================================


@pytest.mark.parametrize("arm_kind,opt_mode", [("A1", "expert_normuon"), ("A2", "expert_normuon"), ("V2b", "expert_adamw")])
def test_end_to_end_compact_corrgdn2_cpu_smoke(arm_kind: str, opt_mode: str) -> None:
    torch.manual_seed(42)
    base = resolve_video_moe_arm(arm_kind)
    compact = VideoMoEArmSpec(
        name=base.name,
        short=base.short,
        description=base.description,
        arch_kind=base.arch_kind,
        d_model=128,
        d_ff_dense=256,
        first_k_dense=1,
        groups=4 if base.arch_kind == "gmoe" else 1,
        experts_per_group=8,
        top_k=2,
        latent_dim=32,
        expert_ffn=32,
        shared_ffn=64,
        latent_norm=base.latent_norm,
        latent_scale=base.latent_scale,
        frame_subset_m=4 if base.frame_subset_m is not None else None,
        num_zero_experts=4 if base.num_zero_experts > 0 else 0,
        target_nonzero=1.5 if base.num_zero_experts > 0 else None,
    )
    model = build_vos_model(
        compact.preset,
        img_size=64,
        d_model=128,
        d_ff=256,
        kernel_groups=32,
        head_dim=32,
        use_ptr_dist_bank=False,
    )
    patch_corrgdn2_with_moe_ffn(model, compact, expert_backend="reference")
    opt = create_moe_vos_optimizer(
        model,
        expert_opt_mode=opt_mode,
        expert_use_cudagraph=False,
        expert_chunk_size=4,
    )

    model.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        frames = torch.randn(1, 2, 3, 64, 64)
        prompt = torch.zeros(1, 1, 64, 64)
        prompt[:, :, 16:48, 16:48] = 1.0
        target = prompt.unsqueeze(1).expand(1, 2, 1, 64, 64).contiguous()
        out = model(frames, prompt)
        logits = out["mask_logits"] if isinstance(out, dict) else out
        loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), target.float())
        aux = collect_moe_aux_loss(model)
        (loss + aux).backward()
        opt.update_expert_load_counts(model)
        opt.step()
        updated = update_all_moe_biases(model)
        assert updated == 7

    rs = collect_moe_routing_stats(model)
    assert rs["num_moe_layers"] == 7
    if compact.num_zero_experts > 0:
        fg_bg = compute_fg_vs_bg_zero_expert_stats(model, target)
        assert 0.0 <= fg_bg["overall_zero_frac"] <= 1.0
    if compact.frame_subset_m is not None:
        assert rs["mean_subset_miss_rate"] is not None
        assert set_a3_eval_mode(model, sticky_subset_k=2, sticky_hysteresis=0.05) == 7

    # State dict roundtrip
    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_astra_909_p0_grouped_t8_t16_prefix_geometry_and_a2_aux_grad() -> None:
    """Regressions for #909 [P0] #1 (`T=8`/`T=16` 8-prefix geometry) and #909 [P1] #2 (A2 aux grad)."""
    torch.manual_seed(909)
    # 1. Compact V3 & A1 on real T=8 and T=16 clips -> must count 4 anchors + 4 registers = 8 prefix tokens!
    for arm_name in ("V3", "A1"):
        base = resolve_video_moe_arm(arm_name)
        compact = VideoMoEArmSpec(
            name=base.name, short=base.short, description=base.description, arch_kind="gmoe",
            d_model=128, d_ff_dense=256, first_k_dense=1, groups=4, experts_per_group=8,
            top_k=2, latent_dim=32, expert_ffn=32, shared_ffn=64,
            frame_subset_m=4 if base.frame_subset_m is not None else None,
        )
        m = build_vos_model(
            compact.preset, img_size=64, d_model=128, d_ff=256,
            kernel_groups=32, head_dim=32, use_ptr_dist_bank=False,
        )
        patch_corrgdn2_with_moe_ffn(m, compact, expert_backend="reference")
        m.eval()
        for t_frames in (8, 16):
            frames = torch.randn(1, t_frames, 3, 64, 64)
            prompt = torch.zeros(1, 1, 64, 64)
            prompt[:, :, 16:48, 16:48] = 1.0
            with torch.no_grad():
                out = m(frames, prompt)
            logits = out["mask_logits"] if isinstance(out, dict) else out
            assert logits.shape == (1, t_frames, 1, 64, 64)
            for _bi, moe_m in iter_moe_ffn_modules(m):
                assert moe_m._ctx_num_prefix == 8

    # 2. A2 aux loss MUST have ZERO gradient pushing probability mass into zero-expert slots at uniform balance!
    mod = VideoGroupedMoE(
        d_model=16, groups=1, experts_per_group=4, num_zero_experts=4, top_k=2,
        target_nonzero=1.5, expert_ffn=8, shared_ffn=0, aux_coef_base=1.0,
        expert_backend="reference",
    )
    mod.train()
    # Set identical router rows within real & within zero so logits are uniform inside each subset
    with torch.no_grad():
        mod.router_w[:, :4, :].fill_(0.5)
        mod.router_w[:, 4:, :].fill_(0.0)
    x = torch.ones(1, 1, 2, 2, 16)
    _ = mod(x)
    assert mod.aux_loss is not None
    # Backprop aux_loss alone into router_w:
    # 1) Zero-expert rows MUST receive literally 0.0 gradient!
    # 2) Real-expert rows MUST sum to 0.0 (zero net gradient pushing probability mass out of real into zero slots!)
    mod.aux_loss.backward()
    assert mod.router_w.grad is not None
    assert float(mod.router_w.grad[:, 4:, :].abs().max().item()) == 0.0
    assert float(mod.router_w.grad[:, :4, :].sum(dim=1).abs().max().item()) < 1e-6


def test_astra_909_p1_pending_counts_grad_accum_eval_and_ddp_unwrap() -> None:
    """Regressions for #909 [P1] #8 (pending counts across grad-accum/eval/double-update) & #903/#909 DDP unwrap."""
    torch.manual_seed(910)
    mod = VideoGroupedMoE(
        d_model=16, groups=1, experts_per_group=2, top_k=1, expert_ffn=8,
        shared_ffn=0, bias_rate=0.1, expert_backend="reference",
    )
    mod.train()
    # Microbatch 1: force expert 0 (4 tokens); Microbatch 2: force expert 1 (1 token) -> sum [4, 1] -> sign [-1, +1]
    mod.route_bias.copy_(torch.tensor([[+10.0, -10.0]]))
    _ = mod(torch.randn(1, 4, 16))
    mod.route_bias.copy_(torch.tensor([[-10.0, +10.0]]))
    _ = mod(torch.randn(1, 1, 16))
    # Interleaved eval forward with expert 1 (10 tokens) MUST NOT clobber pending train counts!
    mod.eval()
    _ = mod(torch.randn(1, 10, 16))
    mod.train()
    mod.route_bias.zero_()
    mod.update_bias()
    assert float(mod.route_bias[0, 0].item()) == pytest.approx(-0.1, abs=1e-6)
    assert float(mod.route_bias[0, 1].item()) == pytest.approx(+0.1, abs=1e-6)
    # Second call with no new forward MUST be an exact no-op!
    b_snap = mod.route_bias.clone()
    mod.update_bias()
    assert torch.equal(mod.route_bias, b_snap)

    # Verify clear_all_moe_pending_counts clears pending counts cleanly
    class _FakeDDP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.module = inner

    base = resolve_video_moe_arm("V3")
    compact = VideoMoEArmSpec(
        name="V3", short="v3", description="v3", arch_kind="gmoe",
        d_model=128, d_ff_dense=256, first_k_dense=1, groups=4, experts_per_group=8,
        top_k=2, latent_dim=32, expert_ffn=32, shared_ffn=64,
    )
    raw = build_vos_model(
        compact.preset, img_size=64, d_model=128, d_ff=256,
        kernel_groups=32, head_dim=32, use_ptr_dist_bank=False,
    )
    patch_corrgdn2_with_moe_ffn(raw, compact, expert_backend="reference")
    ddp_wrapped = _FakeDDP(raw)
    part = partition_moe_vos_model(ddp_wrapped)
    assert len(part.expert_bank_params) == 14
    assert len(iter_moe_ffn_modules(ddp_wrapped)) == 7
    ddp_wrapped.train()
    frames = torch.randn(1, 2, 3, 64, 64)
    prompt = torch.zeros(1, 1, 64, 64)
    _ = ddp_wrapped.module(frames, prompt)
    assert float(collect_moe_aux_loss(ddp_wrapped).item()) > 0.0
    assert clear_all_moe_pending_counts(ddp_wrapped) == 7
    assert update_all_moe_biases(ddp_wrapped) == 0


def test_astra_909_p2_empty_all_sentinel_a3_skip_and_bf16_bias() -> None:
    """Regressions for #909 [P2]: empty A1/A2, all-sentinel autograd, A3 skip-compute, BF16 bias, CPU autocast."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import expert_relu2_grouped_mm_cuda

    # 1. Empty A1 + A2 sequence -> finite 0 diagnostics & frame_route_bias untouched
    mod = VideoGroupedMoE(
        d_model=16, groups=2, experts_per_group=4, num_zero_experts=2, top_k=2,
        target_nonzero=1.5, expert_ffn=8, shared_ffn=0, frame_subset_m=2,
        bias_rate=1e-2, frame_bias_rate=1e-2, expert_backend="reference",
    )
    mod.train()
    _ = mod(torch.empty(1, 0, 16))
    assert mod.last_frame_counts is not None and int(mod.last_frame_counts.sum().item()) == 0
    assert mod.last_subset_miss_rate is not None and torch.isfinite(mod.last_subset_miss_rate)
    assert mod.last_zero_frac is not None and torch.isfinite(mod.last_zero_frac)
    mod.update_bias()
    assert float(mod.frame_route_bias.abs().max().item()) == 0.0

    # 2. All-sentinel & S=0 autograd stays attached with exact 0 grads even when unused weights have NaN!
    x = torch.randn(1, 4, requires_grad=True)
    gate = torch.tensor([[0.5]], requires_grad=True)
    w1 = torch.full((1, 4, 4), float("nan"), requires_grad=True)
    w2 = torch.full((1, 4, 4), float("nan"), requires_grad=True)
    y = expert_relu2_reference(x, torch.tensor([[1]], dtype=torch.int32), gate, w1, w2, num_real_experts=1)
    assert y.requires_grad
    y.sum().backward()
    for t in (x.grad, gate.grad, w1.grad, w2.grad):
        assert t is not None and torch.isfinite(t).all() and float(t.abs().max().item()) == 0.0
    y0 = expert_relu2_grouped_mm_cuda(x[:0], torch.empty((0, 1), dtype=torch.int32), gate[:0], w1, w2)
    assert y0.requires_grad

    # 3. A3 static-patch reuse truly skips routed expert execution on static frames!
    a3 = VideoGroupedMoE(
        d_model=16, groups=1, experts_per_group=4, top_k=1, expert_ffn=8, shared_ffn=8,
        frame_subset_m=2, eval_static_patch_tau=0.05, expert_backend="reference",
    )
    a3.eval()
    seen_rows: list[int] = []
    a3.experts.register_forward_pre_hook(lambda _m, inp: seen_rows.append(int(inp[0].shape[0])))
    f0 = torch.randn(1, 1, 2, 3, 16)
    x_rep = f0.expand(1, 4, 2, 3, 16).contiguous()  # 4 identical frames * 6 patches = 24 rows total
    _ = a3(x_rep)
    assert seen_rows == [6], f"Expected A3 to execute only 6 active rows, got {seen_rows}"
    assert float(a3.last_static_reuse_frac.item()) == pytest.approx(1.0, abs=1e-6)

    # 4. BF16 model conversion preserves FP32 route_bias & frame_route_bias
    a3_bf16 = a3.to(torch.bfloat16)
    assert a3_bf16.route_bias.dtype == torch.float32
    assert a3_bf16.frame_route_bias.dtype == torch.float32
    assert a3_bf16.experts.w1.dtype == torch.bfloat16

    # 5. V1 CPU autocast parity returns BF16 matching dense VOSMLP
    v1 = VideoLatentMoE(d_model=16, latent_dim=16, num_experts=4, top_k=2, expert_ffn=8, shared_ffn=8, expert_backend="reference")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y_v1 = v1(torch.randn(2, 3, 16))
    assert y_v1.dtype == torch.bfloat16


def test_astra_903_p0_p1_zero1_hybrid_sync_zclip_resume_lr_and_shard_guards() -> None:
    """Regressions for #903 [P0] #1, [P1] #4/#5/#7/#8/#9, & [P2] validation/FP64-norm/BF16-clamp."""
    import copy
    import weakref

    # 1. #903 [P0] #1: HybridMoEVOSOptimizer.step() & step_async() sync ZeRO-1 sharded experts in exact p.dtype!
    base = resolve_video_moe_arm("V3")
    compact = VideoMoEArmSpec(
        name="V3", short="v3", description="v3", arch_kind="gmoe",
        d_model=128, d_ff_dense=256, first_k_dense=1, groups=4, experts_per_group=4,
        top_k=2, latent_dim=32, expert_ffn=32, shared_ffn=64,
    )
    m0 = build_vos_model(compact.preset, img_size=64, d_model=128, d_ff=256, kernel_groups=32, head_dim=32, use_ptr_dist_bank=False)
    patch_corrgdn2_with_moe_ffn(m0, compact, expert_backend="reference")
    m1 = copy.deepcopy(m0)

    # Plant exact FP32 value 1.001 in an untouched expert to verify zero BF16 truncation during sync!
    with torch.no_grad():
        m0.blocks[1].mlp.experts.w1[0].fill_(1.001)
        m1.blocks[1].mlp.experts.w1[0].fill_(1.001)

    opt0 = create_moe_vos_optimizer(m0, shard_rank=0, shard_world_size=2, expert_use_cudagraph=False)
    opt1 = create_moe_vos_optimizer(m1, shard_rank=1, shard_world_size=2, expert_use_cudagraph=False)
    assert isinstance(opt0.expert_opt, BatchedExpertNorMuon)
    opt0.expert_opt.use_triton = False
    opt1.expert_opt.use_triton = False

    # Assign identical grads (zero on expert 0 so 1.001 must survive bit-exact!)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        g = torch.randn_like(p0) * 0.01
        if p0 is m0.blocks[1].mlp.experts.w1:
            g[0].zero_()
        p0.grad = g.clone()
        p1.grad = g.clone()

    # Capture rank-0 and rank-1 sends via mock all_gather
    sends0: list[torch.Tensor] = []
    sends1: list[torch.Tensor] = []
    # Step expert opts via Hybrid step() with a mock 2-rank all-gather
    opt0.expert_opt.step()
    opt1.expert_opt.step()
    banks0 = [s.param for s in opt0.moe_partition.expert_bank_params]
    banks1 = [s.param for s in opt1.moe_partition.expert_bank_params]
    gathered_by_idx = [
        torch.stack([b0.data[: b0.shape[0] // 2].clone(), b1.data[b1.shape[0] // 2 :].clone()], dim=0)
        for b0, b1 in zip(banks0, banks1)
    ]
    idx_iter = iter(gathered_by_idx)
    opt0.expert_opt.sync_sharded_experts(all_gather_op=lambda recv, _s: recv.copy_(next(idx_iter)))
    assert float(m0.blocks[1].mlp.experts.w1[0, 0, 0].item()) == pytest.approx(1.001, abs=1e-6)

    # Also verify HybridMoEVOSOptimizer.step() invokes sync_sharded_experts automatically when world_size > 1!
    sync_calls = [0]
    opt0.step(expert_all_gather_op=lambda recv, send: (sync_calls.__setitem__(0, sync_calls[0] + 1), recv[0].copy_(send), recv[1].copy_(send)))
    assert sync_calls[0] == len(banks0)

    # 2. #903 [P1] #5 & #8 & #9: Checkpoint reload keeps LR scheduler live, zero_grad_aux_only clears expert grads,
    #    and extra_kwargs propagates to expert_opt!
    opt_ek = create_moe_vos_optimizer(
        m0,
        expert_use_cudagraph=False,
        extra_kwargs={"mlp_lr": 0.012, "mlp_wd": 0.075, "mlp_ns_mode": "jordan", "mlp_ns_steps": 3},
    )
    assert isinstance(opt_ek.expert_opt, BatchedExpertNorMuon)
    assert opt_ek.expert_opt.param_groups[0]["lr"] == pytest.approx(0.012)
    assert opt_ek.expert_opt.param_groups[0]["weight_decay"] == pytest.approx(0.075)
    assert opt_ek.expert_opt.ns_mode == "jordan" and opt_ek.expert_opt.ns_steps == 3

    sd = copy.deepcopy(opt_ek.state_dict())
    opt_ek.load_state_dict(sd)
    for g in opt_ek.param_groups:
        g["lr"] = 0.0
    assert opt_ek.expert_opt.param_groups[0]["lr"] == 0.0
    for g in opt_ek.matrix_opt.param_groups:
        assert g["lr"] == 0.0
    opt_ek.zero_grad_aux_only(set_to_none=True)
    assert all(s.param.grad is None for s in opt_ek.moe_partition.expert_bank_params)

    # 3. #903 [P1] #4: Scratch cache never frees earlier group's buffer!
    p_s = nn.Parameter(torch.randn(2, 8, 8))
    p_l = nn.Parameter(torch.randn(8, 8, 8))
    opt_sc = BatchedExpertNorMuon([{"params": [p_s]}, {"params": [p_l]}], chunk_size=8, use_triton=False, use_cudagraph=False)
    sc_small = opt_sc._get_scratch(p_s.device, 8, 8, 2)
    wref = weakref.ref(sc_small.X0_buf)
    del sc_small
    _ = opt_sc._get_scratch(p_l.device, 8, 8, 8)
    assert wref() is not None

    # 4. #903 [P1] #7 & #9: Sharded checkpoint mismatch rejected, BF16 param keeps FP32 moments, custom base_lr exact!
    pb = nn.Parameter(torch.ones(2, 4, 4, dtype=torch.bfloat16))
    pb.grad = torch.ones_like(pb)
    ob = BatchedExpertNorMuon([pb], lr=0.01, momentum_dtype=torch.float32, use_triton=False, use_cudagraph=False)
    ob.step()
    ob.step()
    m_orig = ob.state[pb]["momentum_buffer"].clone()
    v_orig = ob.state[pb]["second_momentum_buffer"].clone()
    ob2 = BatchedExpertNorMuon([nn.Parameter(pb.data.clone())], lr=0.01, momentum_dtype=torch.float32, use_triton=False, use_cudagraph=False)
    ob2.load_state_dict(copy.deepcopy(ob.state_dict()))
    p2 = ob2.param_groups[0]["params"][0]
    assert torch.equal(ob2.state[p2]["momentum_buffer"], m_orig)
    assert torch.equal(ob2.state[p2]["second_momentum_buffer"], v_orig)

    # Sharded mismatch rejected
    p_sh = nn.Parameter(torch.ones(4, 4, 4))
    os0 = BatchedExpertNorMuon([p_sh], shard_rank=0, shard_world_size=2, use_triton=False, use_cudagraph=False)
    os1 = BatchedExpertNorMuon([nn.Parameter(torch.ones(4, 4, 4))], shard_rank=1, shard_world_size=2, use_triton=False, use_cudagraph=False)
    with pytest.raises(ValueError, match="expert_shard"):
        os1.load_state_dict(copy.deepcopy(os0.state_dict()))

    # Custom group lr gets its own base_lr (AdamC WD = 1 - wd * lr)
    p_lr = nn.Parameter(torch.ones(1, 2, 2))
    p_lr.grad = torch.zeros_like(p_lr)
    olr = BatchedExpertNorMuon([{"params": [p_lr], "lr": 0.1}], lr=0.01, weight_decay=0.1, cautious_wd=False, use_triton=False, use_cudagraph=False)
    olr.step()
    assert float(p_lr.data[0, 0, 0].item()) == pytest.approx(0.99, abs=1e-6)

    # 5. #903 [P2]: FP64 norm doesn't vanish on 1e20 grads, BF16 mom clamps 3.4e38, E=0 safe, invalid args rejected!
    p_big = nn.Parameter(torch.ones(1, 2, 2))
    p_big.grad = torch.full((1, 2, 2), 1e20)
    obig = BatchedExpertNorMuon([p_big], lr=0.01, weight_decay=0.0, use_triton=False, use_cudagraph=False)
    obig.step()
    assert torch.isfinite(p_big.data).all() and float((p_big.data - 1.0).abs().max().item()) > 1e-4

    p_bfmax = nn.Parameter(torch.ones(1, 2, 2))
    p_bfmax.grad = torch.full((1, 2, 2), 3.4e38)
    obf = BatchedExpertNorMuon([p_bfmax], lr=0.01, nesterov=False, momentum_dtype=torch.bfloat16, use_triton=False, use_cudagraph=False)
    obf.step()
    assert torch.isfinite(obf.state[p_bfmax]["momentum_buffer"]).all()

    p_empty = nn.Parameter(torch.empty(0, 2, 3))
    p_empty.grad = torch.empty(0, 2, 3)
    oemp = BatchedExpertNorMuon([p_empty], use_triton=False, use_cudagraph=False)
    oemp.step()

    with pytest.raises(ValueError, match="beta2"):
        BatchedExpertNorMuon([nn.Parameter(torch.ones(1, 2, 2))], beta2=1.0)
    with pytest.raises(ValueError, match="normuon_eps"):
        BatchedExpertNorMuon([nn.Parameter(torch.ones(1, 2, 2))], normuon_eps=0.0)
    with pytest.raises(ValueError, match="syrk_block"):
        BatchedExpertNorMuon([nn.Parameter(torch.ones(1, 2, 2))], syrk_block=256)


def test_static_policy_hygiene() -> None:
    """Verify 0 `bincount` AST calls, 0 `/home/` checkpoint writes, 0 forbidden tokens in moe_video/."""
    import ast

    pkg_dir = Path(__file__).resolve().parent
    code_files = [
        p for p in pkg_dir.glob("*.py")
        if p.name != "test_moe_video.py"
    ]
    assert len(code_files) >= 3
    for fp in code_files:
        src = fp.read_text()
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "bincount":
                raise AssertionError(f"Forbidden host-sync .bincount call in {fp.name}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "bincount":
                raise AssertionError(f"Forbidden host-sync bincount ref in {fp.name}:{node.lineno}")
        assert "quack" not in src.lower(), f"Forbidden QuACK reference in {fp.name}"


# =============================================================================
# 5. Optional CUDA Triton Parity, CUDAGraph, & `0`-Spill / `<= 99 KiB` SMEM Gate
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton BatchedExpertNorMuon test")
@pytest.mark.parametrize(
    "shape,mom_dtype,norm_axis",
    [
        ((64, 256, 256), torch.float32, "long"),
        ((64, 256, 128), torch.float32, "long"),
        ((64, 128, 256), torch.float32, "long"),
        ((64, 128, 256), torch.float32, "row"),   # tests non-square v_len < max(r,c) contiguous view!
        ((64, 256, 128), torch.float32, "col"),   # tests transposed + col-wise NorMuon!
        ((64, 256, 256), torch.bfloat16, "long"),
    ],
)
def test_cuda_triton_vs_pytorch_parity_and_cudagraph_and_zero_spills(
    shape: tuple[int, int, int],
    mom_dtype: torch.dtype,
    norm_axis: str,
) -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda")
    w_init = torch.randn(shape, device=dev, dtype=torch.float32) * 0.05

    p_ref = nn.Parameter(w_init.clone())
    p_tri = nn.Parameter(w_init.clone())
    p_cg = nn.Parameter(w_init.clone())

    common_kw = dict(
        lr=1.5e-3,
        weight_decay=0.05,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="specnorm",
        momentum_dtype=mom_dtype,
        normuon_axis=norm_axis,
        chunk_size=32,
        use_bf16_ns=True,
        wave2_mode="off",
    )
    opt_ref = BatchedExpertNorMuon([p_ref], use_triton=False, use_cudagraph=False, **common_kw)
    opt_tri = BatchedExpertNorMuon([p_tri], use_triton=True, use_cudagraph=False, **common_kw)
    opt_cg = BatchedExpertNorMuon([p_cg], use_triton=True, use_cudagraph=True, **common_kw)

    cs = torch.tensor(0.75, device=dev, dtype=torch.float32)
    for o in (opt_ref, opt_tri, opt_cg):
        o.set_fused_clip_scale(cs)

    # Fixed grad buffers so CG captures cleanly on step 2 and replays on steps 3..5
    g_ref = torch.empty_like(w_init)
    g_tri = torch.empty_like(w_init)
    g_cg = torch.empty_like(w_init)
    p_ref.grad = g_ref
    p_tri.grad = g_tri
    p_cg.grad = g_cg

    for step in range(5):
        lr_cur = 1.5e-3 * (1.0 - 0.1 * step)
        for o in (opt_ref, opt_tri, opt_cg):
            o.param_groups[0]["lr"] = lr_cur
        g_new = torch.randn_like(w_init) * 0.1
        g_new[0].zero_()  # dead expert
        g_ref.copy_(g_new)
        g_tri.copy_(g_new)
        g_cg.copy_(g_new)
        opt_ref.step()
        opt_tri.step()
        opt_cg.step()

    torch.cuda.synchronize(dev)
    diff_tri = float((p_tri.data - p_ref.data).abs().max().item())
    diff_cg = float((p_cg.data - p_tri.data).abs().max().item())
    assert diff_tri < 2e-4, f"Triton vs PyTorch drift {diff_tri:.3e}"
    assert diff_cg < 1e-6, f"CUDAGraph vs Triton eager drift {diff_cg:.3e}"
    assert opt_cg._cg_capture_count == 1

    hw = audit_expert_normuon_triton_kernels()
    assert hw["compiled_entries"] >= 5, f"Expected >=5 compiled Triton kernels, got {hw}"
    assert hw["passed_hw_gate"], f"Triton HW gate failed: {hw}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for A2 zero-expert grouped_mm test")
def test_cuda_a2_zero_expert_grouped_mm_parity_and_grad() -> None:
    """Verify #851 [P1] #4: true zero-FLOP sentinel-tail `expert_relu2_grouped_mm_cuda` matches FP32 ref."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import expert_relu2_grouped_mm_cuda

    torch.manual_seed(2026)
    dev = torch.device("cuda")
    S, Din, Fdim, Dout, E_real, k = 32, 64, 64, 64, 16, 4
    x_base = torch.randn(S, Din, device=dev, dtype=torch.bfloat16) * 0.2
    w1_base = torch.randn(E_real, Fdim, Din, device=dev, dtype=torch.bfloat16) * 0.1
    w2_base = torch.randn(E_real, Dout, Fdim, device=dev, dtype=torch.bfloat16) * 0.1
    gate_base = torch.softmax(torch.randn(S, k, device=dev, dtype=torch.float32), dim=-1)
    # ~35% sentinel zero-expert slots (idx == E_real), including rows with ALL zero-experts!
    idx = torch.randint(0, E_real + 8, (S, k), device=dev, dtype=torch.int32)
    idx = torch.where(idx < E_real, idx, torch.full_like(idx, E_real))
    idx[0].fill_(E_real)

    x1 = x_base.clone().requires_grad_(True)
    w1_1 = w1_base.clone().requires_grad_(True)
    w2_1 = w2_base.clone().requires_grad_(True)
    g1 = gate_base.clone().requires_grad_(True)
    y_gmm = expert_relu2_grouped_mm_cuda(x1, idx, g1, w1_1, w2_1, has_zero_experts=True)
    assert float(y_gmm[0].abs().max().item()) == 0.0

    x2 = x_base.float().clone().requires_grad_(True)
    w1_2 = w1_base.float().clone().requires_grad_(True)
    w2_2 = w2_base.float().clone().requires_grad_(True)
    g2 = gate_base.clone().requires_grad_(True)
    y_ref = expert_relu2_reference(x2, idx, g2, w1_2, w2_2, num_real_experts=E_real)

    assert torch.isfinite(y_gmm).all()
    assert float((y_gmm.float() - y_ref).abs().max().item()) < 5e-2

    dout = torch.randn_like(y_gmm)
    (y_gmm * dout).sum().backward()
    (y_ref * dout.float()).sum().backward()
    for t_g, t_r, nm in ((x1.grad, x2.grad, "dx"), (w1_1.grad, w1_2.grad, "dw1"), (w2_1.grad, w2_2.grad, "dw2"), (g1.grad, g2.grad, "dgate")):
        assert t_g is not None and torch.isfinite(t_g).all(), f"Non-finite {nm}"
        cos = float(torch.nn.functional.cosine_similarity(t_g.float().reshape(-1), t_r.float().reshape(-1), dim=0).item())
        assert cos > 0.99, f"Low grad cos {cos:.4f} on {nm}"
    # Zero-expert slots MUST have strictly 0 dgate!
    assert float(g1.grad[idx >= E_real].abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-2 BatchedExpertNorMuon test")
@pytest.mark.parametrize(
    "w2_mode,ns_mode,ns_steps,ns_precond,mom_dtype",
    [
        ("bmm_poly", "polar_express", 6, "specnorm", torch.float32),
        ("bmm_poly", "polar_express_aol5", 5, "aol", torch.bfloat16),
        ("bmm_w3poly", "polar_express_aol5", 5, "aol", torch.bfloat16),
        ("bf16_syrk", "polar_express_aol5", 5, "aol", torch.bfloat16),
        ("bmm", "polar_express_aol5", 5, "aol", torch.bfloat16),
        ("fp8_syrk", "polar_express_aol5", 5, "aol", torch.bfloat16),
    ],
)
def test_cuda_wave2_superbatch_parity_cudagraph_and_zero_spills(
    w2_mode: str,
    ns_mode: str,
    ns_steps: int,
    ns_precond: str,
    mom_dtype: torch.dtype,
) -> None:
    """Verify Wave-2 cross-bank super-batching (incl. transposed+non-transposed merge), CG parity, & 0-spill HW gate."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    # 4 banks exercising BOTH same-shape super-batching (2x 256x256) AND mixed transposed/contig merge (256x128 + 128x256)!
    shapes = [(64, 256, 256), (64, 256, 256), (64, 256, 128), (64, 128, 256)]
    inits = [torch.randn(s, device=dev, dtype=torch.float32) * 0.05 for s in shapes]

    ps_ref = [nn.Parameter(w.clone()) for w in inits]
    ps_w2 = [nn.Parameter(w.clone()) for w in inits]
    ps_cg = [nn.Parameter(w.clone()) for w in inits]

    common_kw = dict(
        lr=1.5e-3,
        weight_decay=0.05,
        ns_mode=ns_mode,
        ns_steps=ns_steps,
        ns_precond=ns_precond,
        momentum_dtype=mom_dtype,
        chunk_size=128,  # Packs 2 banks per canonical super-batch!
        use_bf16_ns=True,
    )
    opt_ref = BatchedExpertNorMuon(ps_ref, use_triton=False, use_cudagraph=False, wave2_mode="off", **common_kw)
    opt_w2 = BatchedExpertNorMuon(ps_w2, use_triton=True, use_cudagraph=False, wave2_mode=w2_mode, **common_kw)
    opt_cg = BatchedExpertNorMuon(ps_cg, use_triton=True, use_cudagraph=True, wave2_mode=w2_mode, **common_kw)

    cs = torch.tensor(0.75, device=dev, dtype=torch.float32)
    for o in (opt_ref, opt_w2, opt_cg):
        o.set_fused_clip_scale(cs)

    gs_ref = [torch.empty_like(w) for w in inits]
    gs_w2 = [torch.empty_like(w) for w in inits]
    gs_cg = [torch.empty_like(w) for w in inits]
    for p, g in zip(ps_ref, gs_ref):
        p.grad = g
    for p, g in zip(ps_w2, gs_w2):
        p.grad = g
    for p, g in zip(ps_cg, gs_cg):
        p.grad = g

    for step in range(5):
        lr_cur = 1.5e-3 * (1.0 - 0.1 * step)
        for o in (opt_ref, opt_w2, opt_cg):
            o.param_groups[0]["lr"] = lr_cur
        for i, s in enumerate(shapes):
            g_new = torch.randn(s, device=dev, dtype=torch.float32) * 0.1
            g_new[0].zero_()  # dead expert
            gs_ref[i].copy_(g_new)
            gs_w2[i].copy_(g_new)
            gs_cg[i].copy_(g_new)
        opt_ref.step()
        opt_w2.step()
        opt_cg.step()

    torch.cuda.synchronize(dev)
    tol_ref = 2.5e-4  # fp8_syrk safely remaps high-gain PE-6/AOL-5 to exact BF16 (#903 [P1] #3)!
    for i, (pr, pw, pc) in enumerate(zip(ps_ref, ps_w2, ps_cg)):
        assert torch.isfinite(pw.data).all() and torch.isfinite(pc.data).all()
        diff_ref = float((pw.data - pr.data).abs().max().item())
        diff_cg = float((pc.data - pw.data).abs().max().item())
        assert diff_ref < tol_ref, f"Wave-2 ({w2_mode}) bank {i} ({shapes[i]}) vs ref drift {diff_ref:.3e}"
        assert diff_cg < 1e-6, f"Wave-2 ({w2_mode}) bank {i} ({shapes[i]}) CG vs eager drift {diff_cg:.3e}"
    assert opt_cg._cg_capture_count == 1

    hw = audit_expert_normuon_triton_kernels()
    assert hw["compiled_entries"] >= 5, f"Expected >=5 compiled Triton kernels, got {hw}"
    assert hw["passed_hw_gate"], f"Wave-2 ({w2_mode}) Triton HW gate failed: {hw}"


def test_carbon_984_stage2_runner_cli_bf16_device_and_averager_siren_wiring() -> None:
    """#984 Part B: CLI --expert-momentum-bf16 defaults True (--no-expert-momentum-bf16 disables), device forwarded, eval_v3/t16/a3 use best EMA tags + SIREN 640 patch."""
    import inspect
    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
        parse_args,
        run_stage2_svos_train,
    )

    # 1. CLI --expert-momentum-bf16 defaults True & supports --no-expert-momentum-bf16
    ns_default = parse_args(["--train", "--arm", "A1"])
    assert ns_default.expert_momentum_bf16 is True
    ns_no = parse_args(["--train", "--arm", "A1", "--no-expert-momentum-bf16"])
    assert ns_no.expert_momentum_bf16 is False
    ns_yes = parse_args(["--train", "--arm", "A1", "--expert-momentum-bf16"])
    assert ns_yes.expert_momentum_bf16 is True

    # 2. run_stage2_svos_train accepts `device` and rejects non-CUDA cleanly
    sig = inspect.signature(run_stage2_svos_train)
    assert "device" in sig.parameters
    with pytest.raises(ValueError, match="CUDA"):
        run_stage2_svos_train("A1", device="cpu", max_steps=1)

    # 3. Source-level contract: eval_v3/t16 swap in best_pri_tag/best_cust_tag, SIREN 640 patch/unpatch around eval_v3, and A3 passes averagers
    src = inspect.getsource(run_stage2_svos_train)
    assert "best_pri_tag" in src and "best_cust_tag" in src
    assert "averagers.swap_in_tag(tag)" in src
    assert "patch_siren_640_coord_step(model)" in src
    assert "unpatch_siren_640_coord_step(model)" in src
    assert "eval_v3_ms640_tta=bool(siren_patched)" in src
    assert src.count("averagers=averagers") >= 2


def test_astra_988_p1_update_expert_load_counts_and_sync_ema_progress() -> None:
    """#988 [P1] #1 / #990: `opt.update_expert_load_counts(model)` must NOT crash on VOSHybridBlock, and sync `step_async` must forward `ema_progress`."""
    from second_opt.vos.models import build_vos_model

    spec = resolve_video_moe_arm("A1")
    compact = VideoMoEArmSpec(
        name=spec.name,
        short=spec.short,
        description=spec.description,
        arch_kind=spec.arch_kind,
        d_model=128,
        d_ff_dense=256,
        first_k_dense=1,
        groups=2,
        experts_per_group=8,
        top_k=2,
        latent_dim=32,
        expert_ffn=32,
        shared_ffn=64,
        latent_norm=spec.latent_norm,
        latent_scale=spec.latent_scale,
        frame_subset_m=4,
    )
    m = build_vos_model(
        compact.preset,
        img_size=64,
        d_model=compact.d_model,
        d_ff=compact.d_ff_dense,
        kernel_groups=32,
        head_dim=32,
        use_ptr_dist_bank=False,
    )
    patch_corrgdn2_with_moe_ffn(m, compact, expert_backend="reference")

    opt = create_moe_vos_optimizer(
        m,
        expert_opt_mode="expert_normuon",
        expert_use_cudagraph=False,
        expert_load_damping_power=0.5,
        expert_zero_count_freeze=True,
    )
    x = torch.randn(1, 2, 3, 64, 64)
    pm = torch.zeros(1, 1, 64, 64)
    pm[:, :, 16:32, 16:32] = 1.0
    out = m(x, pm)
    out["mask_logits"].square().mean().backward()

    # Must NOT raise TypeError("Expected BaseVOSModel after unwrapping, got VOSHybridBlock")!
    opt.update_expert_load_counts(m)
    assert isinstance(opt.expert_opt, BatchedExpertNorMuon)
    assert opt.expert_opt._has_load_scales_active is True
    plans = opt.expert_opt._get_or_build_plans(0)
    assert len(plans) == 14
    assert any(float(pl.load_scale_buf.min().item()) < 1.0 for pl in plans)
    opt.step()

    # Also test sync fallback ema_progress forwarding
    seen_prog: list[tuple[int, float | None]] = []

    class _DummyBase:
        param_groups: list[Any] = []
        matrix_opt = None
        aux_opt = None

        def step(self) -> dict[str, float]:
            return {}

    class _DummyEMA:
        def update(self, step: int, *, progress: float | None = None) -> None:
            seen_prog.append((step, progress))

    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer

    hyb = HybridMoEVOSOptimizer(_DummyBase(), expert_opt=None, moe_partition=opt.moe_partition)
    resolve = hyb.step_async(ema=_DummyEMA(), ema_step=7, ema_progress=0.875)
    resolve()
    assert seen_prog == [(7, 0.875)]


def test_coordinator_1009_norm_affine_default_false_locks_zrms_and_prevents_gain_collapse() -> None:
    """#1009 regression: VideoGroupedMoE & VideoLatentMoE default `norm_affine=False` (locks RMS at sqrt(G))."""
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import parse_args
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        VIDEO_MOE_ARMS,
        VideoGroupedMoE,
        VideoLatentMoE,
        build_moe_ffn_module,
        collect_moe_routing_stats,
    )

    torch.manual_seed(1009)
    # 1. VideoGroupedMoE defaults norm_affine=False -> parameter-free inner_norm, z̃_g RMS locked at sqrt(G)=2.0
    gmoe = VideoGroupedMoE(
        d_model=64,
        groups=4,
        experts_per_group=8,
        top_k=2,
        expert_ffn=16,
        shared_ffn=16,
        expert_backend="reference",
    )
    assert gmoe.norm_affine is False
    assert gmoe.inner_norm is not None and gmoe.inner_norm.weight is None
    assert not any("inner_norm" in n for n, _ in gmoe.named_parameters())

    opt = torch.optim.AdamW(gmoe.parameters(), lr=1e-2)
    x = torch.randn(2, 16, 64)
    for _ in range(5):
        opt.zero_grad()
        y = gmoe(x)
        y.pow(2).mean().backward()
        opt.step()

    assert gmoe.last_zrms_groups is not None and gmoe.last_zrms_groups.shape == (4,)
    # Overall RMS of z̃ across groups is mathematically sqrt(G) == 2.0000 (mean of group mean-squares == G)
    overall_rms = float(gmoe.last_zrms_groups.pow(2).mean().sqrt().item())
    assert abs(overall_rms - 2.0) < 1e-3, f"z̃ RMS drifted from sqrt(G)=2.0: {overall_rms}"

    # 2. Opt-in norm_affine=True restores trainable inner_norm.weight
    gmoe_aff = VideoGroupedMoE(
        d_model=64,
        groups=4,
        experts_per_group=8,
        top_k=2,
        expert_ffn=16,
        norm_affine=True,
        expert_backend="reference",
    )
    assert gmoe_aff.norm_affine is True
    assert gmoe_aff.inner_norm is not None and gmoe_aff.inner_norm.weight is not None
    assert gmoe_aff.inner_norm.weight.requires_grad is True
    _ = gmoe_aff(x)
    assert gmoe_aff.last_zrms_groups is not None

    # 3. VideoLatentMoE (V2b aligned) defaults latent_norm_affine=False -> latent RMS locked at latent_scale=2.0
    lmoe = VideoLatentMoE(
        d_model=64,
        latent_dim=16,
        num_experts=8,
        top_k=2,
        expert_ffn=16,
        latent_norm=True,
        latent_scale=2.0,
        expert_backend="reference",
    )
    assert lmoe.latent_norm_affine is False
    assert lmoe.latent_norm is not None and lmoe.latent_norm.weight is None
    _ = lmoe(x)
    assert lmoe.last_latent_rms is not None
    assert abs(float(lmoe.last_latent_rms.item()) - 2.0) < 1e-3

    # 4. Arm specs + collect_moe_routing_stats + CLI default --no-norm-affine
    for arm_k in ("V3", "A1", "A2", "V5_g8"):
        assert VIDEO_MOE_ARMS[arm_k].norm_affine is False
        mod = build_moe_ffn_module(VIDEO_MOE_ARMS[arm_k], expert_backend="reference")
        assert isinstance(mod, VideoGroupedMoE) and mod.norm_affine is False
        assert mod.inner_norm is not None and mod.inner_norm.weight is None
    assert VIDEO_MOE_ARMS["V2b"].latent_norm_affine is False

    # Wrap in dummy blocks container to verify collect_moe_routing_stats telemetry
    dummy_m = nn.Module()
    b0 = nn.Module()
    b0.mlp = gmoe
    b1 = nn.Module()
    b1.mlp = lmoe
    dummy_m.blocks = nn.ModuleList([b0, b1])
    stats = collect_moe_routing_stats(dummy_m)
    assert stats["mean_zrms"] is not None and abs(stats["mean_zrms"] - 2.0) < 0.25
    assert stats["mean_latent_rms"] is not None and abs(stats["mean_latent_rms"] - 2.0) < 1e-2
    assert "zrms_groups" in stats["layers"][0]
    assert "latent_rms" in stats["layers"][1]

    a_def = parse_args(["--train", "--arm", "A1"])
    assert a_def.norm_affine is False
    a_on = parse_args(["--train", "--arm", "A1", "--norm-affine"])
    assert a_on.norm_affine is True


def test_coordinator_1076_tf32_routers_fp64_gradcheck_and_precision_restore() -> None:
    """#1076: Scoped TF32 router autograd Functions pass FP64 gradcheck, match FP32 ref, handle S=0, & restore precision."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        _scoped_tf32_matmul,
        tf32_grouped_router,
        tf32_router_linear,
    )

    torch.manual_seed(1076)
    # 1. FP64 gradcheck on tf32_router_linear & tf32_grouped_router (incl. non-contiguous input!)
    x64 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(tf32_router_linear, (x64, w64), eps=1e-6, atol=1e-6, rtol=1e-5)

    zg64 = torch.randn(5, 3, 4, dtype=torch.float64, requires_grad=True)
    rw64 = torch.randn(3, 7, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(tf32_grouped_router, (zg64, rw64), eps=1e-6, atol=1e-6, rtol=1e-5)

    # 2. Exact FP32 fwd + bwd parity vs F.linear / einsum (plus non-contiguous strided inputs & S=0 empty)
    x32 = torch.randn(12, 16, requires_grad=True)
    w32 = torch.randn(8, 16, requires_grad=True)
    x32_ref = x32.detach().clone().requires_grad_(True)
    w32_ref = w32.detach().clone().requires_grad_(True)
    go_l = torch.randn(12, 8)
    y_l = tf32_router_linear(x32, w32)
    y_l_ref = torch.nn.functional.linear(x32_ref, w32_ref)
    assert float((y_l - y_l_ref).abs().max().item()) < 1e-6
    (y_l * go_l).sum().backward()
    (y_l_ref * go_l).sum().backward()
    assert float((x32.grad - x32_ref.grad).abs().max().item()) < 1e-6
    assert float((w32.grad - w32_ref.grad).abs().max().item()) < 1e-6

    zg32 = torch.randn(10, 4, 8, requires_grad=True)
    rw32 = torch.randn(4, 12, 8, requires_grad=True)
    zg32_ref = zg32.detach().clone().requires_grad_(True)
    rw32_ref = rw32.detach().clone().requires_grad_(True)
    go_g = torch.randn(10, 4, 12)
    y_g = tf32_grouped_router(zg32, rw32)
    y_g_ref = torch.einsum("tgd,gnd->tgn", zg32_ref, rw32_ref)
    assert float((y_g - y_g_ref).abs().max().item()) < 1e-6
    (y_g * go_g).sum().backward()
    (y_g_ref * go_g).sum().backward()
    assert float((zg32.grad - zg32_ref.grad).abs().max().item()) < 1e-6
    assert float((rw32.grad - rw32_ref.grad).abs().max().item()) < 1e-6

    # Empty S=0 / T=0 fwd + bwd stays finite with zero dw
    x0 = torch.empty(0, 16, requires_grad=True)
    w0 = torch.randn(8, 16, requires_grad=True)
    y0 = tf32_router_linear(x0, w0)
    assert y0.shape == (0, 8)
    y0.sum().backward()
    assert w0.grad is not None and float(w0.grad.abs().max().item()) == 0.0

    zg0 = torch.empty(0, 4, 8, requires_grad=True)
    rw0 = torch.randn(4, 12, 8, requires_grad=True)
    yg0 = tf32_grouped_router(zg0, rw0)
    assert yg0.shape == (0, 4, 12)
    yg0.sum().backward()
    assert rw0.grad is not None and float(rw0.grad.abs().max().item()) == 0.0

    # 3. _scoped_tf32_matmul restores global fp32_precision even on exception
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        orig = torch.backends.cuda.matmul.fp32_precision
        try:
            with pytest.raises(RuntimeError, match="boom"):
                with _scoped_tf32_matmul(True):
                    raise RuntimeError("boom")
            assert torch.backends.cuda.matmul.fp32_precision == orig
        finally:
            torch.backends.cuda.matmul.fp32_precision = orig


def test_coordinator_1076_a2_aux_denominator_invariant_to_zero_frac() -> None:
    """#988 [P2] / #1075 / #1076: A2 real-only aux loss stays invariant to zero-expert pick fraction & finite at 100% zero."""
    torch.manual_seed(988)
    mod = VideoGroupedMoE(
        d_model=32,
        groups=2,
        experts_per_group=8,
        num_zero_experts=8,
        top_k=4,
        target_nonzero=2.5,
        expert_ffn=16,
        shared_ffn=0,
        aux_coef_base=1.0,
        bias_rate=1e-3,
        expert_backend="reference",
    )
    mod.train()
    # Uniform real logits so p_real == 1/8 for every real expert; aux_raw == sum_g (8 * sum_i f_i * 1/8) == G * top_k
    with torch.no_grad():
        mod.router_w[:, :8, :].zero_()
        mod.router_w[:, 8:, :].zero_()

    x = torch.randn(2, 16, 32)

    # Case 1: 0% zero-expert picks (all top_k=4 picks go to real experts)
    with torch.no_grad():
        mod.route_bias[:, :8] = +10.0
        mod.route_bias[:, 8:] = -10.0
    _ = mod(x)
    aux_0_zero = float(mod.aux_loss.item())
    expected_aux = mod.aux_coef * float(mod.groups * mod.top_k)
    assert aux_0_zero == pytest.approx(expected_aux, rel=1e-5)

    # Case 2: 50% zero-expert picks (2 real + 2 zero per token!) -> MUST match Case 1 scale identically!
    with torch.no_grad():
        mod.route_bias[:, :2] = +20.0
        mod.route_bias[:, 2:8] = -20.0
        mod.route_bias[:, 8:10] = +20.0
        mod.route_bias[:, 10:] = -20.0
    _ = mod(x)
    aux_50_zero = float(mod.aux_loss.item())
    assert float(mod.last_zero_frac.item()) == pytest.approx(0.5, abs=1e-5)
    assert aux_50_zero == pytest.approx(expected_aux, rel=1e-5)

    # Zero-expert rows still receive literally 0.0 gradient from aux_loss!
    mod.zero_grad(set_to_none=True)
    mod.aux_loss.backward()
    assert mod.router_w.grad is not None
    assert float(mod.router_w.grad[:, 8:, :].abs().max().item()) == 0.0

    # Case 3: 100% zero-expert picks -> finite 0.0 aux_loss (no 0/0 NaN!)
    with torch.no_grad():
        mod.route_bias[:, :8] = -20.0
        mod.route_bias[:, 8:] = +20.0
    _ = mod(x)
    assert torch.isfinite(mod.aux_loss) and float(mod.aux_loss.item()) == 0.0


def test_coordinator_1076_branchless_bias_and_1054_p2_hygiene() -> None:
    """#1076 + #1054 [P2]: branchless zero-sync update_bias, dataclass field order, --dry-run --norm-affine, legacy ckpt compat, channels_last."""
    import dataclasses
    import inspect
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import run_stage2_svos_train

    # 1. VideoMoEArmSpec preserves legacy positional fields (new affine + Wave-2 fields appended at END!)
    field_names = [f.name for f in dataclasses.fields(VideoMoEArmSpec)]
    assert field_names[-8:] == [
        "latent_norm_affine",
        "norm_affine",
        "bias_mode",
        "fs_selector",
        "fs_fg_slots",
        "zero_expert_mode",
        "routed_scale",
        "router_zloss",
    ]

    # 2. run_dry_run_audit forwards norm_affine cleanly & reports exact parameter delta
    rep_off = {r["arm"]: r for r in run_dry_run_audit(["V3", "V2b"], norm_affine=False)}
    rep_on = {r["arm"]: r for r in run_dry_run_audit(["V3", "V2b"], norm_affine=True)}
    assert rep_on["V3"]["params"]["total_params"] - rep_off["V3"]["params"]["total_params"] == 7 * 1024
    assert rep_on["V2b"]["params"]["total_params"] - rep_off["V2b"]["params"]["total_params"] == 7 * 256

    # 3. Branchless update_bias leaves biases bit-identical on all-zero counts (even with nonzero eligible!) & has 0 host syncs
    src_ub = inspect.getsource(VideoGroupedMoE.update_bias)
    assert "bool(" not in src_ub and ".item(" not in src_ub
    mod = VideoGroupedMoE(
        d_model=32, groups=2, experts_per_group=4, num_zero_experts=2, top_k=2,
        target_nonzero=1.5, expert_ffn=8, shared_ffn=0, frame_subset_m=2,
        bias_rate=0.05, frame_bias_rate=0.05, expert_backend="reference",
    )
    with torch.no_grad():
        mod.route_bias.fill_(0.125)
        mod.frame_route_bias.fill_(-0.25)
    b0 = mod.route_bias.clone()
    fb0 = mod.frame_route_bias.clone()
    mod.update_bias(
        counts=torch.zeros(2, 6, dtype=torch.int64),
        frame_counts=torch.zeros(2, 4, dtype=torch.int64),
        eligible_counts=torch.ones(2, 6, dtype=torch.int64) * 10,
    )
    assert torch.equal(mod.route_bias, b0)
    assert torch.equal(mod.frame_route_bias, fb0)

    # 4. Legacy unit-valued inner_norm.weight / latent_norm.weight loads cleanly into norm_affine=False (nested prefix!),
    #    while trained non-unit weights are cleanly rejected under strict=True!
    class _Parent(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.mlp = m

    g_legacy = _Parent(VideoGroupedMoE(d_model=32, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, norm_affine=True, expert_backend="reference"))
    g_new = _Parent(VideoGroupedMoE(d_model=32, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, norm_affine=False, expert_backend="reference"))
    sd_unit = g_legacy.state_dict()
    assert "mlp.inner_norm.weight" in sd_unit
    g_new.load_state_dict(sd_unit, strict=True)
    assert "mlp.inner_norm.weight" in sd_unit  # caller's dict NOT mutated!
    sd_trained = dict(sd_unit)
    sd_trained["mlp.inner_norm.weight"] = torch.full_like(sd_unit["mlp.inner_norm.weight"], 0.5)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        g_new.load_state_dict(sd_trained, strict=True)

    l_legacy = _Parent(VideoLatentMoE(d_model=32, latent_dim=16, num_experts=4, top_k=2, expert_ffn=8, latent_norm=True, latent_norm_affine=True, expert_backend="reference"))
    l_new = _Parent(VideoLatentMoE(d_model=32, latent_dim=16, num_experts=4, top_k=2, expert_ffn=8, latent_norm=True, latent_norm_affine=False, expert_backend="reference"))
    sd_l_unit = l_legacy.state_dict()
    assert "mlp.latent_norm.weight" in sd_l_unit
    l_new.load_state_dict(sd_l_unit, strict=True)
    assert "mlp.latent_norm.weight" in sd_l_unit
    sd_l_trained = dict(sd_l_unit)
    sd_l_trained["mlp.latent_norm.weight"] = torch.full_like(sd_l_unit["mlp.latent_norm.weight"], 0.5)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        l_new.load_state_dict(sd_l_trained, strict=True)

    # 5. Stage-2 training runner enables channels_last_conv
    assert "enable_channels_last_conv()" in inspect.getsource(run_stage2_svos_train)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for #1076 TF32/topk/zero-sync/A2-sm103 test")
def test_cuda_coordinator_1076_tf32_topk_zero_sync_and_a2_sm103_sentinel() -> None:
    """#1076 + #1077 CUDA gate: 0 D2H host syncs across fwd+bwd+update_bias, Triton topk_select parity, TF32 restore, & A2 moe_sm103 sentinel parity."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        _fast_topk_indices,
        _try_get_moe_sm103_relu2,
        _try_get_topk_select,
        expert_relu2_dispatch,
    )

    torch.manual_seed(1076)
    dev = torch.device("cuda")

    # 1. Verify Triton topk_select EXACT index-ID parity (incl. ties, NaNs, & BF16+FP32 bias!) vs unified fallback
    assert _try_get_topk_select() is not None, "Expected moe_bench.kernels.topk_select to be available"
    for shape, groups, k in (
        ((64, 512), 1, 48),          # V2b LatentMoE
        ((32, 4, 128), 4, 12),       # V3 GMoE-G4
        ((32, 4, 256), 4, 12),       # A2 GMoE-G4+Zero
        ((2, 4, 16, 4, 32), 1, 12),  # A1 GMoE-FS inner M=32
    ):
        scores = torch.randn(shape, device=dev, dtype=torch.float32)
        bias = torch.randn((groups, shape[-1]), device=dev, dtype=torch.float32) * 0.1 if groups > 1 else None
        idx_fast = _fast_topk_indices(scores, k, bias=bias, groups=groups, as_long=True)
        idx_cpu = _fast_topk_indices(scores.cpu(), k, bias=None if bias is None else bias.cpu(), groups=groups, as_long=True)
        assert torch.equal(idx_fast.cpu(), idx_cpu)
    # Adversarial tie / NaN / BF16+FP32-bias exact ID parity between CUDA Triton and CPU fallback
    tie_s = torch.zeros((4, 8), device=dev, dtype=torch.float32)
    assert torch.equal(_fast_topk_indices(tie_s, 3, as_long=True).cpu(), _fast_topk_indices(tie_s.cpu(), 3, as_long=True))
    nan_s = torch.tensor([[float("nan"), 1.0, 2.0, 3.0]], device=dev, dtype=torch.float32)
    assert torch.equal(_fast_topk_indices(nan_s, 2, as_long=True).cpu(), torch.tensor([[3, 2]]))
    bf_s = torch.ones((1, 4), device=dev, dtype=torch.bfloat16)
    bf_b = torch.tensor([0.002, 0.003, 0.0, 0.001], device=dev, dtype=torch.float32)
    assert torch.equal(_fast_topk_indices(bf_s, 1, bias=bf_b, as_long=True).cpu(), torch.tensor([[1]]))

    # 2. Verify A2 zero-expert sentinel dispatch routes via #1077/#1080 moe_sm103::expert_relu2 with exact parity & 0 dgate on sentinels!
    assert _try_get_moe_sm103_relu2(require_zero_sentinel=True) is not None, (
        "Expected #1077/#1080 sentinel-aware moe_sm103::expert_relu2"
    )
    S, Din, Fdim, Dout, E_real, k = 32, 64, 64, 64, 16, 4
    x_b = torch.randn(S, Din, device=dev, dtype=torch.bfloat16) * 0.2
    w1_b = torch.randn(E_real, Fdim, Din, device=dev, dtype=torch.bfloat16) * 0.1
    w2_b = torch.randn(E_real, Dout, Fdim, device=dev, dtype=torch.bfloat16) * 0.1
    g_b = torch.softmax(torch.randn(S, k, device=dev, dtype=torch.float32), dim=-1)
    idx = torch.randint(0, E_real + 8, (S, k), device=dev, dtype=torch.int32)
    idx[0].fill_(E_real + 5)  # out-of-range sentinel (> E_real) + all-sentinel row!
    idx[1, 0] = -1            # negative sentinel (< 0) normalized cleanly to E_real!

    x1, w1_1, w2_1, g1 = (
        x_b.clone().requires_grad_(True),
        w1_b.clone().requires_grad_(True),
        w2_b.clone().requires_grad_(True),
        g_b.clone().requires_grad_(True),
    )
    y_sm103 = expert_relu2_dispatch(x1, idx, g1, w1_1, w2_1, has_zero_experts=True, backend="moe_sm103")
    assert float(y_sm103[0].abs().max().item()) == 0.0

    x2, w1_2, w2_2, g2 = (
        x_b.float().clone().requires_grad_(True),
        w1_b.float().clone().requires_grad_(True),
        w2_b.float().clone().requires_grad_(True),
        g_b.clone().requires_grad_(True),
    )
    y_ref = expert_relu2_reference(x2, idx, g2, w1_2, w2_2, num_real_experts=E_real)
    assert float((y_sm103.float() - y_ref).abs().max().item()) < 5e-2
    dout = torch.randn_like(y_sm103)
    (y_sm103 * dout).sum().backward()
    (y_ref * dout.float()).sum().backward()
    for tg, tr, nm in ((x1.grad, x2.grad, "dx"), (w1_1.grad, w1_2.grad, "dw1"), (w2_1.grad, w2_2.grad, "dw2"), (g1.grad, g2.grad, "dgate")):
        assert tg is not None and torch.isfinite(tg).all(), f"Non-finite {nm}"
        cos = float(torch.nn.functional.cosine_similarity(tg.float().reshape(-1), tr.float().reshape(-1), dim=0).item())
        assert cos > 0.99, f"Low cos {cos:.4f} on {nm}"
        rel_l2 = float((tg.float() - tr.float()).norm().item() / max(float(tr.float().norm().item()), 1e-6))
        assert rel_l2 < 0.08, f"High elementwise rel_l2 {rel_l2:.4f} on {nm}"
    sentinel_mask = (idx < 0) | (idx >= E_real)
    assert float(g1.grad[sentinel_mask].abs().max().item()) == 0.0

    # 3. ZERO D2H host syncs across fwd + bwd + update_bias on V2b, V3, A1, and A2 under sync_debug_mode="error"!
    #    Also verify global fp32_precision is untouched across fwd + bwd!
    mods = [
        VideoLatentMoE(d_model=128, latent_dim=64, num_experts=32, top_k=4, expert_ffn=64, shared_ffn=64, latent_norm=True, latent_scale=2.0).to(dev),
        VideoGroupedMoE(d_model=128, groups=4, experts_per_group=16, top_k=4, expert_ffn=64, shared_ffn=64).to(dev),
        VideoGroupedMoE(d_model=128, groups=4, experts_per_group=32, top_k=4, expert_ffn=64, shared_ffn=64, frame_subset_m=8).to(dev),
        VideoGroupedMoE(d_model=128, groups=4, experts_per_group=16, num_zero_experts=16, top_k=4, target_nonzero=2.5, expert_ffn=64, shared_ffn=64).to(dev),
    ]
    x_vid = torch.randn(2, 2, 4, 4, 128, device=dev, dtype=torch.bfloat16)
    # Warm up Triton compilation outside strict sync-debug mode (JIT compile/load may sync on first launch!)
    for m in mods:
        m.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_w = m(x_vid)
            (y_w.float().square().mean() + m.aux_loss).backward()
        m.update_bias()
        m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)

    prev_prec = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    if prev_prec is not None:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for m in mods:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(x_vid)
                loss = y.float().square().mean() + m.aux_loss
            loss.backward()
            m.update_bias()
            m.zero_grad(set_to_none=True)
        if prev_prec is not None:
            assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
        if prev_prec is not None:
            torch.backends.cuda.matmul.fp32_precision = prev_prec
    torch.cuda.synchronize(dev)


def test_astra_1100_p0_p1_p2_quarantine_topk_clock_and_prop_bias() -> None:
    """Astra #1100 [P0] + [P1] #1/#2 + all moe_video [P2]s + #1103 LongCat-Flash proportional bias controller."""
    import inspect
    import numpy as np
    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
        _apply_arm_overrides,
        parse_args,
        quarantine_vos_train_dataset,
        run_stage2_svos_train,
    )
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        DEFAULT_PROP_BIAS_RATE,
        _fast_topk_indices,
        tf32_grouped_router,
        tf32_router_linear,
        update_lossfree_bias_prop,
        update_lossfree_bias_prop_with_zero_target,
    )

    # 1. #1100 [P0]: Hard cross-dataset leak quarantine drops blocked clips & sibling edges completely!
    class _MockVOSDS:
        def __init__(self) -> None:
            self.manifest_path = None
            self.dataset_names = ["vidor", "davis"]
            self.shard_ids = np.array([0, 0, 0], dtype=np.int32)
            self.local_ids = np.array([0, 1, 2], dtype=np.int32)
            self.dataset_ids = np.array([0, 1, 1], dtype=np.int32)
            self.sample_weights = np.array([1.0, 1.0, 0.8], dtype=np.float32)
            self.clip_ids = [
                "train_v2:vidor__0029__5839594215__f000285_n19:tr1:f0",
                "train_v2:davis__clean_vid__f000000_n10:tr0:f0",
                "train_v2:davis__clean_vid__f000000_n10:tr1:f0",
            ]
            self.recording_keys = ["vidor:0029/5839594215", "davis:clean_vid", "davis:clean_vid"]
            # Clip 1 has siblings [0 (blocked!), 2 (clean)]; clip 2 has sibling [1]
            self._sib_offsets = np.array([0, 0, 2, 3], dtype=np.int32)
            self._sib_indices = np.array([0, 2, 1], dtype=np.int32)
            self._num_clips_with_siblings = 2

        def __len__(self) -> int:
            return int(len(self.shard_ids))

    ds_mock = _MockVOSDS()
    q_info = quarantine_vos_train_dataset(ds_mock)
    assert q_info["orig_clips"] == 3 and q_info["quarantined_clips"] == 1 and q_info["remaining_clips"] == 2
    assert len(ds_mock) == 2 and all("5839594215" not in c for c in ds_mock.clip_ids)
    # Sibling indices remapped cleanly: old 1->0 (sibling old 2->1; blocked 0 dropped!), old 2->1 (sibling old 1->0)
    assert ds_mock._sib_offsets.tolist() == [0, 1, 2]
    assert ds_mock._sib_indices.tolist() == [1, 0]

    # Also verify live on DEFAULT_TRAIN_MANIFEST if staged on /dev/shm!
    live_manifest = Path("/dev/shm/gb300_vos/manifests/train_manifest_v4_local_subset.json")
    if live_manifest.exists():
        from second_opt.vos.data import VOSMemmapDataset

        ds_live = VOSMemmapDataset(live_manifest, load_siblings=True, eager_open_mmaps=False)
        assert len(ds_live) == 2750
        q_live = quarantine_vos_train_dataset(ds_live, manifest_path=live_manifest)
        assert q_live["quarantined_clips"] == 4 and q_live["remaining_clips"] == 2746 and len(ds_live) == 2746
        assert not any("359003f8" in rk or "5839594215" in rk for rk in ds_live.recording_keys)

    # 2. #1100 [P1] #1: Iso-time training loop prewarms BEFORE t_start and runs A2 stats strictly AFTER loop!
    src_tr = inspect.getsource(run_stage2_svos_train)
    assert "quarantine_vos_train_dataset(" in src_tr
    idx_prewarm = src_tr.index("if int(prewarm_steps) > 0:")
    idx_tstart = src_tr.index("t_start = time.perf_counter()")
    idx_wall = src_tr.index("train_wall_s = time.perf_counter() - t_start")
    idx_fgbg = src_tr.index("compute_fg_vs_bg_zero_expert_stats(")
    assert idx_prewarm < idx_tstart < idx_wall < idx_fgbg

    # 3. #1100 [P1] #2: Unified _fast_topk_indices fallback contract (ties -> lowest id, NaN -> -inf, BF16+FP32 bias, FP64)
    assert torch.equal(_fast_topk_indices(torch.zeros((1, 4)), 2), torch.tensor([[0, 1]]))
    assert torch.equal(_fast_topk_indices(torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]), 2), torch.tensor([[3, 2]]))
    assert torch.equal(
        _fast_topk_indices(
            torch.ones((1, 4), dtype=torch.bfloat16),
            1,
            bias=torch.tensor([0.002, 0.003, 0.0, 0.001], dtype=torch.float32),
        ),
        torch.tensor([[1]]),
    )
    f64_s = torch.tensor([[1.0, 1.0 + 1e-12, 1.0 - 1e-12]], dtype=torch.float64)
    assert torch.equal(_fast_topk_indices(f64_s, 2), torch.tensor([[1, 0]]))

    # 4. #1100 [P2]s:
    # (a) .bfloat16() preserves EXACT FP32 1.001 in route_bias & frame_route_bias (zero BF16 rounding!)
    g_bf = VideoGroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, frame_subset_m=2, expert_backend="reference")
    g_bf.route_bias.fill_(1.001)
    g_bf.frame_route_bias.fill_(1.001)
    g_bf.bfloat16()
    assert g_bf.route_bias.dtype == torch.float32 and abs(float(g_bf.route_bias[0, 0].item()) - 1.001) < 1e-7
    assert g_bf.frame_route_bias.dtype == torch.float32 and abs(float(g_bf.frame_route_bias[0, 0].item()) - 1.001) < 1e-7

    l_bf = VideoLatentMoE(d_model=16, latent_dim=8, num_experts=4, top_k=2, expert_ffn=8, expert_backend="reference")
    l_bf.route_bias.fill_(1.001)
    l_bf.bfloat16()
    assert l_bf.route_bias.dtype == torch.float32 and abs(float(l_bf.route_bias[0].item()) - 1.001) < 1e-7

    # (b) Balanced 7x (5/7) + 1 excluded eligible rates produce exact 0.0 bias drift!
    b_bal = torch.zeros(1, 8, dtype=torch.float32)
    c_bal = torch.tensor([[5, 5, 5, 5, 5, 5, 5, 0]], dtype=torch.int64)
    e_bal = torch.tensor([[7, 7, 7, 7, 7, 7, 7, 0]], dtype=torch.int64)
    update_lossfree_bias_eligible(b_bal, c_bal, e_bal, rate=0.01)
    assert float(b_bal.abs().max().item()) == 0.0

    # (c) Strict checkpoint migration rejects near-unit 1.00004995 trained gain under strict=True!
    g_src = VideoGroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, norm_affine=True, expert_backend="reference")
    g_dst = VideoGroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, norm_affine=False, expert_backend="reference")
    sd_near = g_src.state_dict()
    sd_near["inner_norm.weight"] = torch.full_like(sd_near["inner_norm.weight"], 1.00004995)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        g_dst.load_state_dict(sd_near, strict=True)

    # (d) Direct router helpers stay FP32 under CPU BF16 autocast + strided FP64 mixed 2nd derivative matches einsum!
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        yl_ac = tf32_router_linear(torch.tensor([[1.003]]), torch.tensor([[1.003]]))
        yg_ac = tf32_grouped_router(torch.tensor([[[1.003]]]), torch.tensor([[[1.003]]]))
    assert yl_ac.dtype == torch.float32 and abs(float(yl_ac.item()) - 1.003 * 1.003) < 1e-6
    assert yg_ac.dtype == torch.float32 and abs(float(yg_ac.item()) - 1.003 * 1.003) < 1e-6

    a_st = torch.ones((3, 1, 4), dtype=torch.float64, requires_grad=True)
    b_st = torch.ones((1, 2, 2), dtype=torch.float64, requires_grad=True)
    y_st = tf32_grouped_router(a_st[..., ::2], b_st)
    db_st = torch.autograd.grad(y_st.sum(), b_st, create_graph=True)[0]
    d2a = torch.autograd.grad(db_st.sum(), a_st)[0]
    assert d2a is not None and torch.allclose(d2a[..., ::2], torch.full((3, 1, 2), 2.0, dtype=torch.float64))

    # (e) All-zero-expert (E_real=0, E_zero=2) routing stats succeed cleanly retaining zero_frac==1.0!
    g_z0 = VideoGroupedMoE(d_model=16, groups=1, experts_per_group=0, num_zero_experts=2, top_k=1, expert_ffn=8, shared_ffn=0, expert_backend="reference")
    y_z0 = g_z0(torch.randn(1, 4, 16))
    assert float(y_z0.abs().max().item()) == 0.0
    wrap_z0 = nn.Module()
    b_z0 = nn.Module()
    b_z0.mlp = g_z0
    wrap_z0.blocks = nn.ModuleList([b_z0])
    rs_z0 = collect_moe_routing_stats(wrap_z0)
    assert rs_z0["mean_zero_frac"] == pytest.approx(1.0, abs=1e-6)

    # (f) Fixed-slot accumulation order in expert_relu2_reference genuinely rejects expert-order reducer!
    # With w2=[+L, 1, -L] and slot order [0, 2, 1, 3]: slot order is (+L + (-L)) + 1 == 1.0, whereas old
    # expert-id order (0 -> 1 -> 2) computes (+L + 1) - L == 0.0 in FP32!
    L_val = float(2**24)
    x_ord = torch.tensor([[1.0]], dtype=torch.float32)
    w1_ord = torch.tensor([[[1.0]], [[1.0]], [[1.0]]], dtype=torch.float32)
    w2_ord = torch.tensor([[[L_val]], [[1.0]], [[-L_val]]], dtype=torch.float32)  # exp0=+L, exp1=1, exp2=-L
    idx_ord = torch.tensor([[0, 2, 1, 3]], dtype=torch.int32)  # slot order: (+L - L) + 1 == 1.0 in FP32!
    gate_ord = torch.ones((1, 4), dtype=torch.float32)
    y_ord = expert_relu2_reference(x_ord, idx_ord, gate_ord, w1_ord, w2_ord, num_real_experts=3)
    assert float(y_ord.item()) == 1.0

    # 5. #1103 LongCat-Flash (#1098) proportional bias controller: exact sum==0, A2 leaves zero-slots untouched, CLI + validation!
    bp = torch.zeros(2, 4)
    cp = torch.tensor([[10, 2, 4, 4], [0, 0, 0, 0]], dtype=torch.int64)
    update_lossfree_bias_prop(bp, cp, rate=0.01)
    assert abs(float(bp[0].sum().item())) < 1e-7 and float(bp[1].abs().max().item()) == 0.0
    assert float(bp[0, 0].item()) == pytest.approx(0.01 * (0.25 - 0.5), abs=1e-7)

    bp_z = torch.zeros(1, 6)
    cp_z = torch.tensor([[6, 2, 0, 0, 8, 8]], dtype=torch.int64)  # K*T=24, K=4, K_e=2 -> target_real=(2/4)/4=0.125
    update_lossfree_bias_prop_with_zero_target(bp_z, cp_z, num_real=4, top_k=4, target_nonzero=2.0, rate=0.01)
    assert float(bp_z[0, 4:].abs().max().item()) == 0.0  # ZERO slots strictly untouched!
    assert float(bp_z[0, 0].item()) == pytest.approx(0.01 * (0.125 - 6.0 / 24.0), abs=1e-7)

    with pytest.raises(ValueError, match="bias_mode"):
        VideoGroupedMoE(d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, bias_mode="proportional")
    with pytest.raises(ValueError, match="bias_mode"):
        VideoMoEArmSpec(name="BAD", short="bad", description="bad", arch_kind="gmoe", bias_mode="proportional")
    sp_prop = _apply_arm_overrides(resolve_video_moe_arm("V3"), bias_mode="prop")
    assert sp_prop.bias_mode == "prop" and sp_prop.bias_rate == pytest.approx(DEFAULT_PROP_BIAS_RATE)
    a_prop = parse_args(["--train", "--arm", "V3", "--bias-mode", "prop"])
    assert a_prop.bias_mode == "prop" and a_prop.bias_rate is None

    # 6. #1147 [P1] #2/#3 + [P2] regressions:
    # (a) A1 GMoE-FS breaks tied token scores by lowest expert ID (not frame-affinity order!) in spatial & prefix paths!
    fs_tie = VideoGroupedMoE(
        d_model=8, groups=1, experts_per_group=4, top_k=1, expert_ffn=4, shared_ffn=0,
        frame_subset_m=2, bias_rate=0.0, frame_bias_rate=0.0, expert_backend="reference",
    )
    # Build probs_all [B=1, L=3 (R=1 prefix + T=1 * N_frame=2 spatial), G=1, N=4]:
    # Spatial token 0 prefers exp 2 (0.8) so frame affinity is exp2 > exp0 -> unsorted cand_A=[2, 0]!
    # Spatial token 1 and prefix token 0 BOTH tie exp0 == exp2 == 0.5 -> MUST choose lowest ID 0 (not 2)!
    probs_tie = torch.tensor(
        [[[[0.5, 0.0, 0.5, 0.0]], [[0.2, 0.0, 0.8, 0.0]], [[0.5, 0.0, 0.5, 0.0]]]],
        dtype=torch.float32,
    )
    loc_tie, _, _, _, _, _ = fs_tie._route_frame_subset(probs_tie, B=1, T=1, N_frame=2, R=1)
    assert int(loc_tie[0, 0, 0, 0].item()) == 0, f"Prefix tie chose {loc_tie[0, 0, 0, 0].item()} instead of 0!"
    assert int(loc_tie[0, 1, 0, 0].item()) == 2, f"Un-tied spatial tok0 chose {loc_tie[0, 1, 0, 0].item()}!"
    assert int(loc_tie[0, 2, 0, 0].item()) == 0, f"Spatial tie chose {loc_tie[0, 2, 0, 0].item()} instead of 0!"

    # (b) Inline manifest quarantine with empty/renamed recording_key STILL drops blocked (dataset, video),
    #     AND missing shard meta.json FAILS CLOSED (raises FileNotFoundError)!
    import json as _json
    import tempfile as _tf
    with _tf.TemporaryDirectory(prefix="moe_q1147_") as td_q:
        mp_inline = Path(td_q) / "inline_manifest.json"
        mp_inline.write_text(
            _json.dumps(
                {
                    "shards": [
                        {
                            "num_clips": 3,
                            "clips": [
                                {"clip_id": "safe_0", "dataset": "ytvis", "video": "safe_v", "recording_key": "ytvis:safe_v"},
                                {"clip_id": "leak_empty_rk", "dataset": "mosev2", "video": "359003f8", "recording_key": ""},
                                {"clip_id": "leak_renamed_rk", "dataset": "mosev2", "video": "359003f8", "recording_key": "archive:alternate"},
                            ],
                        }
                    ]
                }
            )
        )
        class _InlineMockDS:
            def __init__(self, cids: list[str], rks: list[str], dids: list[int], dnames: list[str]) -> None:
                n = len(cids)
                self.shard_ids = np.zeros(n, dtype=np.int32)
                self.local_ids = np.arange(n, dtype=np.int32)
                self.dataset_ids = np.asarray(dids, dtype=np.int32)
                self.dataset_names = list(dnames)
                self.sample_weights = np.ones(n, dtype=np.float32)
                self.clip_ids = list(cids)
                self.recording_keys = list(rks)

            def __len__(self) -> int:
                return int(len(self.shard_ids))

        ds_inl = _InlineMockDS(
            ["safe_0", "leak_empty_rk", "leak_renamed_rk"],
            ["ytvis:safe_v", "", "archive:alternate"],
            [0, 1, 1],
            ["ytvis", "mosev2"],
        )
        q_inl = quarantine_vos_train_dataset(ds_inl, manifest_path=mp_inline)
        assert q_inl["quarantined_clips"] == 2 and ds_inl.clip_ids == ["safe_0"]

        mp_missing_meta = Path(td_q) / "missing_meta.json"
        mp_missing_meta.write_text(_json.dumps({"shards": [{"path": "nonexistent_shard", "num_clips": 1}]}))
        ds_miss = _InlineMockDS(["c0"], [""], [0], ["mosev2"])
        with pytest.raises(FileNotFoundError):
            quarantine_vos_train_dataset(ds_miss, manifest_path=mp_missing_meta)

    # (c) `_fast_topk_indices` k-range validation & FP64 bias promotion; `update_lossfree_bias_eligible`
    #     derives active_mask=None safely; `compute_fg_vs_bg_zero_expert_stats` respects snapshotted `token_zero_fracs`!
    with pytest.raises(ValueError, match="out of range"):
        _fast_topk_indices(torch.zeros(2, 4), 0)
    with pytest.raises(ValueError, match="out of range"):
        _fast_topk_indices(torch.zeros(2, 4), 5)
    b_f64 = torch.tensor([0.0, 1e-12, 0.0, 0.0], dtype=torch.float64)
    idx_f64 = _fast_topk_indices(torch.ones(1, 4, dtype=torch.float32), 1, bias=b_f64)
    assert int(idx_f64[0, 0].item()) == 1, "FP64 bias lost sub-FP32 precision!"

    be_zero = torch.zeros(1, 4)
    update_lossfree_bias_eligible(
        be_zero,
        torch.zeros(1, 4, dtype=torch.int64),
        torch.ones(1, 4, dtype=torch.int64),
        rate=0.05,
        active_mask=None,
    )
    assert float(be_zero.abs().max().item()) == 0.0

    snap_tz = [torch.tensor([[[0.25, 0.75, 0.25, 0.75]]])]
    tm_snap = torch.tensor([[[[[1.0, 0.0], [1.0, 0.0]]]]])  # left col FG (0.25), right col BG (0.75)
    fg_bg_snap = compute_fg_vs_bg_zero_expert_stats(nn.Module(), tm_snap, token_zero_fracs=snap_tz)
    assert fg_bg_snap["fg_zero_frac"] == pytest.approx(0.25, abs=1e-4)
    assert fg_bg_snap["bg_zero_frac"] == pytest.approx(0.75, abs=1e-4)


# =============================================================================
# Wave-2 Stage-2 sVOS MoE Tests (#1197 / #1198 / #1223 / #1225 / #1231)
# =============================================================================


def test_wave2_1197_distributed_sync_owner_fp32_and_global_load_counts() -> None:
    """#1197/#1225: `sync_sharded_experts(comm_dtype=bf16)` preserves owner FP32 slice bit-exact & awaits async work;
    `update_expert_load_counts` & `update_all_moe_biases` use accumulated counts + ONE packed int64 all_reduce!"""
    from second_opt.vos.models import build_vos_model

    # 1. Owner FP32 master slice MUST stay bit-exact under BF16 all_gather!
    torch.manual_seed(0)
    w_init = torch.randn(8, 16, 16, dtype=torch.float32) * 0.1 + 1.0001234  # non-BF16-representable values!
    ranks_p = [nn.Parameter(w_init.clone()) for _ in range(4)]
    opts = [
        BatchedExpertNorMuon(
            [ranks_p[r]],
            lr=1e-2,
            use_triton=False,
            use_cudagraph=False,
            shard_rank=r,
            shard_world_size=4,
        )
        for r in range(4)
    ]
    g = torch.randn_like(w_init)
    for r in range(4):
        ranks_p[r].grad = g.clone()
        opts[r].step()

    owner_before = [ranks_p[r].data[2 * r : 2 * (r + 1)].clone() for r in range(4)]
    # Verify values actually lose precision if cast through BF16 (so bit-exact check is non-vacuous!)
    assert not torch.equal(owner_before[0], owner_before[0].to(torch.bfloat16).to(torch.float32))

    # Simulated 4-rank async BF16 all_gather
    waited = [0]

    class _MockWork:
        def wait(self) -> None:
            waited[0] += 1

    sends: list[torch.Tensor] = [ranks_p[r].data[2 * r : 2 * (r + 1)].to(torch.bfloat16).contiguous() for r in range(4)]
    for r in range(4):
        def _ag(recv: torch.Tensor, send: torch.Tensor, _r: int = r) -> _MockWork:
            assert send.dtype == torch.bfloat16 and recv.dtype == torch.bfloat16
            for src_r in range(4):
                recv[src_r].copy_(sends[src_r])
            return _MockWork()

        opts[r].sync_sharded_experts(all_gather_op=_ag, comm_dtype=torch.bfloat16)

    assert waited[0] == 4
    for r in range(4):
        # Owning rank's FP32 master slice is BIT-EXACT (zero BF16 rounding!)
        assert torch.equal(ranks_p[r].data[2 * r : 2 * (r + 1)], owner_before[r])
        # Remote slices match BF16-gathered values cleanly
        for src_r in range(4):
            if src_r != r:
                assert torch.equal(
                    ranks_p[r].data[2 * src_r : 2 * (src_r + 1)],
                    owner_before[src_r].to(torch.bfloat16).to(torch.float32),
                )

    # 2. `update_expert_load_counts` reads accumulated `_pending_counts` (2 microbatches!) + 1 packed all_reduce
    #    WITHOUT clearing `_pending_counts`, then `update_all_moe_biases` runs 1 packed all_reduce!
    compact = VideoMoEArmSpec(
        name="A1_fg_tiny",
        short="tiny",
        description="tiny",
        arch_kind="gmoe",
        d_model=128,
        d_ff_dense=256,
        first_k_dense=1,
        groups=2,
        experts_per_group=8,
        top_k=2,
        latent_dim=64,
        expert_ffn=32,
        shared_ffn=64,
        frame_subset_m=4,
        fs_selector="prompt_p95_union",
        fs_fg_slots=1,
    )
    m = build_vos_model(
        compact.preset,
        img_size=64,
        d_model=compact.d_model,
        d_ff=compact.d_ff_dense,
        kernel_groups=32,
        head_dim=32,
        use_ptr_dist_bank=False,
    )
    patch_corrgdn2_with_moe_ffn(m, compact, expert_backend="reference")
    opt = create_moe_vos_optimizer(
        m,
        expert_opt_mode="expert_normuon",
        expert_use_cudagraph=False,
        expert_load_damping_power=0.5,
        expert_zero_count_freeze=True,
    )
    x = torch.randn(1, 2, 3, 64, 64)
    pm = torch.zeros(1, 1, 64, 64)
    pm[:, :, 16:32, 16:32] = 1.0
    # Two microbatches accumulate into `_pending_counts`
    out1 = m(x, pm)
    c_mb1 = iter_moe_ffn_modules(m)[0][1].last_real_counts.clone()
    out2 = m(x * 1.1, pm)
    c_mb2 = iter_moe_ffn_modules(m)[0][1].last_real_counts.clone()
    assert torch.equal(iter_moe_ffn_modules(m)[0][1]._pending_counts, c_mb1 + c_mb2)

    ar_load_calls = [0]

    def _ar_double(t: torch.Tensor) -> None:
        ar_load_calls[0] += 1
        t.mul_(2)  # simulate 2 identical DDP ranks

    opt.update_expert_load_counts(m, all_reduce_fn=_ar_double)
    assert ar_load_calls[0] == 1, "Expected ONE packed int64 all_reduce across all 7 MoE layers!"
    moe0 = iter_moe_ffn_modules(m)[0][1]
    assert torch.equal(moe0.last_global_real_counts, 2 * (c_mb1 + c_mb2))
    assert moe0._pending_counts is not None, "update_expert_load_counts must NOT clear _pending_counts!"

    ar_bias_calls = [0]

    def _ar_bias(t: torch.Tensor) -> None:
        ar_bias_calls[0] += 1
        t.mul_(2)

    updated = update_all_moe_biases(m, all_reduce_fn=_ar_bias)
    assert updated == 7 and ar_bias_calls[0] == 1, "Expected ONE packed all_reduce for ALL biases!"
    assert moe0._pending_counts is None and moe0._pending_fg_frame_counts is None


def test_wave2_1225_router_wakeup_routed_scale_and_router_eps() -> None:
    """#1223/#1225/#1231: `routed_scale` scales routed outputs & router grads linearly in BOTH Latent & GMoE;
    `router_lr`/`router_eps` land in `aux_moe_router`; `--router-wakeup` & overrides work cleanly."""
    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
        DEFAULT_WAKEUP_ROUTER_EPS,
        DEFAULT_WAKEUP_ROUTER_LR,
        _apply_arm_overrides,
        _resolve_router_opt_hparams,
        parse_args,
    )
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import recommended_routed_scale

    # 1. `routed_scale` linearity in forward + router backward (both LatentMoE and GroupedMoE)
    torch.manual_seed(7)
    x = torch.randn(2, 8, 32)
    for ctor in (
        lambda sc: VideoLatentMoE(32, 16, 16, 4, 16, shared_ffn=0, routed_scale=sc, expert_backend="reference"),
        lambda sc: VideoGroupedMoE(32, 2, 8, 2, 16, shared_ffn=0, routed_scale=sc, expert_backend="reference"),
    ):
        torch.manual_seed(11)
        m1 = ctor(1.0)
        torch.manual_seed(11)
        m4 = ctor(4.0)
        y1 = m1(x)
        y4 = m4(x)
        assert torch.allclose(y4, 4.0 * y1, atol=1e-5, rtol=1e-5)
        u = torch.randn_like(y1)
        (y1 * u).sum().backward()
        (y4 * u).sum().backward()
        g1 = m1.router.weight.grad if isinstance(m1, VideoLatentMoE) else m1.router_w.grad
        g4 = m4.router.weight.grad if isinstance(m4, VideoLatentMoE) else m4.router_w.grad
        assert torch.allclose(g4, 4.0 * g1, atol=1e-5, rtol=1e-5)

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="routed_scale"):
            VideoLatentMoE(32, 16, 8, 2, 16, routed_scale=bad)
        with pytest.raises(ValueError, match="routed_scale"):
            VideoGroupedMoE(32, 2, 8, 2, 16, routed_scale=bad)

    # 2. Equal `recommended_routed_scale` across iso-sparsity arms (FG, Latent, GMoE)
    assert recommended_routed_scale(resolve_video_moe_arm("V1")) == pytest.approx(128.0 / 12.0)
    assert recommended_routed_scale(resolve_video_moe_arm("V2b")) == pytest.approx(512.0 / 48.0)
    assert recommended_routed_scale(resolve_video_moe_arm("V3")) == pytest.approx(128.0 / 12.0)
    assert recommended_routed_scale(resolve_video_moe_arm("A1")) == pytest.approx(256.0 / 12.0)
    assert recommended_routed_scale(resolve_video_moe_arm("A1_latent_fs")) == pytest.approx(1024.0 / 48.0)
    assert recommended_routed_scale(resolve_video_moe_arm("A2_id")) == pytest.approx(256.0 / 12.0)

    # 3. CLI `--router-wakeup` & explicit overrides (#1275: default `routed_scale=1.0`, NOT `N/k`; #1259/#1312: omit `--bias-mode` stays None!)
    ns_plain = parse_args(["--train", "--arm", "V2b"])
    assert ns_plain.router_wakeup is False and ns_plain.bias_mode is None
    ns_w = parse_args(["--train", "--arm", "V2b", "--router-wakeup"])
    assert ns_w.router_wakeup is True and ns_w.bias_mode is None
    sp_w = _apply_arm_overrides(resolve_video_moe_arm("V2b"), router_wakeup=True)
    assert sp_w.bias_mode == "prop" and sp_w.bias_rate == pytest.approx(0.01)
    assert sp_w.aux_coef_base == 0.0 and sp_w.routed_scale == pytest.approx(1.0)
    sp_opt_in = _apply_arm_overrides(
        resolve_video_moe_arm("V2b"), router_wakeup=True, routed_scale=recommended_routed_scale(resolve_video_moe_arm("V2b"))
    )
    assert sp_opt_in.routed_scale == pytest.approx(512.0 / 48.0) and sp_opt_in.aux_coef_base == 0.0
    r_lr, r_eps = _resolve_router_opt_hparams(router_wakeup=True)
    assert r_lr == pytest.approx(DEFAULT_WAKEUP_ROUTER_LR) and r_eps == pytest.approx(DEFAULT_WAKEUP_ROUTER_EPS)

    # 4. `create_moe_vos_optimizer` applies `router_lr=3e-3, router_eps=1e-16` to `aux_moe_router` for BOTH Latent & GMoE
    from second_opt.vos.models import build_vos_model

    for kind, g, e, k, ld in (("latent", 1, 16, 4, 32), ("gmoe", 2, 8, 2, 64)):
        sp_c = VideoMoEArmSpec(
            name=f"c_{kind}",
            short="c",
            description="c",
            arch_kind=kind,
            d_model=128,
            d_ff_dense=256,
            first_k_dense=1,
            groups=g,
            experts_per_group=e,
            top_k=k,
            latent_dim=ld,
            expert_ffn=32,
            shared_ffn=64,
        )
        m_c = build_vos_model(
            sp_c.preset, img_size=64, d_model=128, d_ff=256, kernel_groups=32, head_dim=32, use_ptr_dist_bank=False
        )
        patch_corrgdn2_with_moe_ffn(m_c, sp_c, expert_backend="reference")
        opt_c = create_moe_vos_optimizer(
            m_c,
            expert_opt_mode="expert_normuon",
            expert_use_cudagraph=False,
            router_lr=3.0e-3,
            router_eps=1.0e-16,
        )
        r_grps = [grp for grp in opt_c.param_groups if grp.get("group_name") == "aux_moe_router"]
        assert len(r_grps) == 1
        assert r_grps[0]["lr"] == pytest.approx(3.0e-3)
        assert r_grps[0]["eps"] == pytest.approx(1.0e-16)
        assert r_grps[0]["weight_decay"] == 0.0
        # Live optimizer step executes cleanly with eps=1e-16!
        x_c = torch.randn(1, 2, 3, 64, 64)
        pm_c = torch.zeros(1, 1, 64, 64)
        pm_c[:, :, 16:32, 16:32] = 1.0
        out_c = m_c(x_c, pm_c)
        out_c["mask_logits"].square().mean().backward()
        opt_c.step()


def test_wave2_1225_a2_id_identity_zero_experts_exact_math_and_grad() -> None:
    """#1223/#1225/#1226: `A2_id` (`zero_expert_mode='identity'`) implements LongCat Eq. 1 / GMoE App. D
    `E_i(z) = z` (0 GEMM FLOPs, exact `<dy_g, zg>` router grad on zero-expert picks, works with `routed_scale` & A3)."""
    torch.manual_seed(13)
    m_zero = VideoGroupedMoE(
        d_model=16,
        groups=2,
        experts_per_group=4,
        top_k=2,
        expert_ffn=8,
        shared_ffn=0,
        num_zero_experts=4,
        zero_expert_mode="zero",
        routed_scale=2.0,
        aux_coef_base=0.0,
        bias_rate=0.0,
        expert_backend="reference",
    )
    m_id = VideoGroupedMoE(
        d_model=16,
        groups=2,
        experts_per_group=4,
        top_k=2,
        expert_ffn=8,
        shared_ffn=0,
        num_zero_experts=4,
        zero_expert_mode="identity",
        routed_scale=2.0,
        aux_coef_base=0.0,
        bias_rate=0.0,
        expert_backend="reference",
    )
    m_id.load_state_dict(m_zero.state_dict())

    # Force router to pick ONLY zero-expert slots `[4..7]` (identity proj guarantees zg > 0!)
    with torch.no_grad():
        m_zero.proj.weight.copy_(torch.eye(16))
        m_id.proj.weight.copy_(torch.eye(16))
        m_zero.router_w[:, 4:, :].fill_(5.0)
        m_zero.router_w[:, :4, :].fill_(-5.0)
        m_id.router_w.copy_(m_zero.router_w)
        x = torch.ones(1, 2, 4, 16) * 0.5 + torch.randn(1, 2, 4, 16) * 0.05
    x_z = x.view(1, 8, 16).clone().requires_grad_(True)
    x_i = x.view(1, 8, 16).clone().requires_grad_(True)

    y_z = m_zero(x_z, num_frames=2, num_prefix=0)
    y_i = m_id(x_i, num_frames=2, num_prefix=0)
    assert float(m_zero.last_zero_frac.item()) == pytest.approx(1.0)
    assert float(m_id.last_zero_frac.item()) == pytest.approx(1.0)
    # Zero-mode produces strictly 0 output when all picks are zero experts; identity-mode produces nonzero skip!
    assert float(y_z.abs().max().item()) == 0.0
    assert float(y_i.abs().max().item()) > 0.1

    # Exact closed-form verification: y_id == merge((gamma * sum(g_zero)) * zg)
    with torch.no_grad():
        flat = x_i.detach().reshape(-1, 16)
        z = m_id.proj(flat)
        z = torch.nn.functional.rms_norm(z.float(), (16,), None, m_id.inner_norm.eps) * m_id.scale
        zg = z.reshape(-1, 2, 8)
        probs = torch.softmax(torch.einsum("tgd,gnd->tgn", zg, m_id.router_w.float()), dim=-1)
        top2 = torch.topk(probs, 2, dim=-1).values.sum(dim=-1, keepdim=True) * 2.0  # routed_scale=2.0
        expected = m_id.merge((top2 * zg).reshape(-1, 16)).view_as(y_i)
    assert torch.allclose(y_i, expected, atol=1e-5, rtol=1e-5)

    # Gradient check: under identity mode, zero-expert router columns receive NONZERO direct task gradient!
    u = torch.randn_like(y_i)
    (y_z * u).sum().backward()
    (y_i * u).sum().backward()
    assert float(m_zero.router_w.grad.abs().max().item()) == 0.0
    assert float(m_id.router_w.grad[:, 4:, :].abs().max().item()) > 1e-4
    assert float(x_i.grad.abs().max().item()) > 1e-4

    # A3 static-patch reuse eval mode also preserves identity zero-experts cleanly!
    m_id.eval()
    m_id.set_a3_eval_options(eval_static_patch_tau=0.05)
    x_rep = torch.cat([x[:, 0:1], x[:, 0:1]], dim=1).reshape(1, 8, 16)  # frame 1 identical to frame 0
    with torch.no_grad():
        y_rep = m_id(x_rep, num_frames=2, num_prefix=0)
    assert float(m_id.last_static_reuse_frac.item()) == pytest.approx(1.0)
    assert torch.allclose(y_rep[:, :4], y_rep[:, 4:], atol=1e-6)


def test_wave2_1197_1225_a1_fg_reserved_slot_union_and_prompt_cue_hook() -> None:
    """#1197/#1198/#1223/#1225: Controlled 5%/10%/20% FG-patch test proving `A1_fg` (`prompt_p95_union`, `M=24+8`,
    separate `c_fg`) & `A1_fg_blend` beat uniform `mean`, catch unprompted distractors when `q_t == 0`,
    guarantee exact `M` unique experts even under `NaN`, and wire CorrGDN2 `anchor_cv_in` hook with 0 extra params."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        _select_frame_subset_indices,
        compute_fg_vs_bg_subset_miss_stats,
    )
    from second_opt.vos.models import build_vos_model

    # 1. Exact reproduction of Astra's controlled 5%/10%/20% FG-patch test (N=256, M=32, 32 BG 2x, 12 FG 8x)
    N_sp, E, M = 1024, 256, 32
    bg_ids = set(range(0, 32))
    fg_ids = set(range(32, 44))  # 12 FG specialists

    for n_fg in (51, 102, 205):
        probs = torch.ones(1, 1, N_sp, 1, E, dtype=torch.float32)
        # BG patches [n_fg:] prefer 32 BG specialists (2x)
        probs[:, :, n_fg:, :, :32] = 2.0
        # FG patches [:n_fg] strongly prefer 12 FG specialists (8x)
        probs[:, :, :n_fg, :, 32:44] = 8.0
        probs = probs / probs.sum(dim=-1, keepdim=True)
        q_cue = torch.zeros(1, 1, N_sp, dtype=torch.float32)
        q_cue[:, :, :n_fg] = 1.0

        A_mean, _, _ = _select_frame_subset_indices(probs, M, c_bias_2d=None, fs_selector="mean")
        A_blend, _, _ = _select_frame_subset_indices(
            probs, M, c_bias_2d=None, fs_selector="prompt_blend", prompt_cue=q_cue
        )
        A_union, A_bg, A_fg = _select_frame_subset_indices(
            probs, M, c_bias_2d=None, fs_selector="prompt_p95_union", fs_fg_slots=8, prompt_cue=q_cue
        )

        # Exact M unique experts guaranteed!
        assert len(set(A_union[0, 0, 0].tolist())) == M
        assert A_bg is not None and A_bg.shape[-1] == 24 and A_fg is not None and A_fg.shape[-1] == 8
        assert len(set(A_bg[0, 0, 0].tolist()) & set(A_fg[0, 0, 0].tolist())) == 0

        mean_fg_hits = len(set(A_mean[0, 0, 0].tolist()) & fg_ids)
        blend_fg_hits = len(set(A_blend[0, 0, 0].tolist()) & fg_ids)
        union_fg_hits = len(set(A_union[0, 0, 0].tolist()) & fg_ids)
        if n_fg in (51, 102):
            assert mean_fg_hits == 0, f"Expected uniform mean to miss FG at n_fg={n_fg}, got {mean_fg_hits}"
        assert blend_fg_hits == 12, f"prompt_blend must admit 12/12 FG specialists at n_fg={n_fg}"
        assert union_fg_hits >= 8, f"prompt_p95_union (M=24+8) must admit >=8 FG specialists at n_fg={n_fg}"

    # 2. Unprompted 6% distractor test (`q_t == 0` everywhere!): `prompt_p95_union` STILL catches distractor specialists!
    probs_dist = torch.ones(1, 1, N_sp, 1, E, dtype=torch.float32)
    probs_dist[:, :, 60:, :, :32] = 2.0
    probs_dist[:, :, :60, :, 44:52] = 10.0  # 8 unprompted distractor specialists on 6% of frame
    probs_dist = probs_dist / probs_dist.sum(dim=-1, keepdim=True)
    q_zero = torch.zeros(1, 1, N_sp, dtype=torch.float32)
    A_dist_blend, _, _ = _select_frame_subset_indices(
        probs_dist, M, c_bias_2d=None, fs_selector="prompt_blend", prompt_cue=q_zero
    )
    A_dist_p95, _, _ = _select_frame_subset_indices(
        probs_dist, M, c_bias_2d=None, fs_selector="prompt_p95_union", fs_fg_slots=8, prompt_cue=q_zero
    )
    assert len(set(A_dist_blend[0, 0, 0].tolist()) & set(range(44, 52))) == 0
    assert len(set(A_dist_p95[0, 0, 0].tolist()) & set(range(44, 52))) == 8

    # 3. Adversarial NaN-resilience: union selector STILL returns M strictly unique indices!
    probs_nan = torch.full((1, 1, 16, 2, 16), float("nan"))
    A_nan, _, _ = _select_frame_subset_indices(
        probs_nan, 8, c_bias_2d=None, fs_selector="prompt_p95_union", fs_fg_slots=2
    )
    for g_i in range(2):
        assert len(set(A_nan[0, 0, g_i].tolist())) == 8

    # 4. Separate `c_fg` (`fg_frame_route_bias`) updates independently & stays FP32 on `.bfloat16()`!
    gm_u = VideoGroupedMoE(
        d_model=16,
        groups=2,
        experts_per_group=16,
        top_k=2,
        expert_ffn=8,
        frame_subset_m=8,
        frame_bias_rate=1e-3,
        fs_selector="prompt_p95_union",
        fs_fg_slots=2,
        expert_backend="reference",
    )
    assert gm_u.fg_frame_route_bias is not None and gm_u.fg_frame_route_bias.dtype == torch.float32
    gm_u.bfloat16()
    assert gm_u.frame_route_bias.dtype == torch.float32 and gm_u.fg_frame_route_bias.dtype == torch.float32
    gm_u.float()
    gm_u.set_prompt_cue(torch.ones(1, 2, 8))
    _ = gm_u(torch.randn(1, 2, 2, 4, 16))
    assert gm_u._pending_fg_frame_counts is not None and int(gm_u._pending_fg_frame_counts.sum().item()) == 2 * 2 * 2
    assert gm_u._pending_frame_counts is not None and int(gm_u._pending_frame_counts.sum().item()) == 2 * 2 * 6
    gm_u.update_bias()
    assert float(gm_u.fg_frame_route_bias.abs().max().item()) > 0.0

    # 5. End-to-end compact CorrGDN2 `anchor_cv_in` forward hook (0 upstream edits, 0 extra params, K=1 & K=2)!
    sp_fg = VideoMoEArmSpec(
        name="A1_fg_c",
        short="c",
        description="c",
        arch_kind="gmoe",
        d_model=128,
        d_ff_dense=256,
        first_k_dense=1,
        groups=2,
        experts_per_group=8,
        top_k=2,
        latent_dim=64,
        expert_ffn=32,
        shared_ffn=64,
        frame_subset_m=4,
        fs_selector="prompt_p95_union",
        fs_fg_slots=1,
    )
    m_fg = build_vos_model(
        sp_fg.preset, img_size=64, d_model=128, d_ff=256, kernel_groups=32, head_dim=32, use_ptr_dist_bank=False
    )
    pinfo = patch_corrgdn2_with_moe_ffn(m_fg, sp_fg, expert_backend="reference")
    assert pinfo["has_prompt_cue_hook"] is True
    frames = torch.randn(1, 2, 3, 64, 64)
    pm = torch.zeros(1, 1, 64, 64)
    pm[:, :, 16:48, 16:48] = 1.0
    _ = m_fg(frames, pm)
    moe_first = iter_moe_ffn_modules(m_fg)[0][1]
    assert moe_first._ctx_prompt_cue is not None and tuple(moe_first._ctx_prompt_cue.shape) == (1, 2, 16)
    assert not moe_first._ctx_prompt_cue.requires_grad
    assert moe_first.last_token_subset_miss is not None and tuple(moe_first.last_token_subset_miss.shape) == (1, 2, 16)
    rs = collect_moe_routing_stats(m_fg)
    assert rs["mean_subset_miss_rate"] is not None
    # Disjoint FG-core / boundary / BG subset-miss stats check
    tgt = torch.zeros(1, 2, 1, 64, 64)
    tgt[:, :, :, :16, :16] = 1.0   # patch (0,0) = 1.0 -> fg_core
    tgt[:, :, :, :4, 16:32] = 1.0  # patch (0,1) = 0.25 -> boundary (strictly disjoint from fg_core!)
    miss_stats = compute_fg_vs_bg_subset_miss_stats(m_fg, tgt)
    assert all(
        k in miss_stats
        for k in ("overall_subset_miss", "fg_core_subset_miss", "boundary_subset_miss", "fg_any_subset_miss", "bg_subset_miss")
    )
    assert not math.isnan(miss_stats["fg_core_subset_miss"])
    assert not math.isnan(miss_stats["boundary_subset_miss"])
    assert not math.isnan(miss_stats["bg_subset_miss"])


def test_wave2_1197_1225_a1_latent_fs_exact_budget_causality_and_bias() -> None:
    """#1197/#1225: `A1_latent_fs` & `V2b_n1024` match `A1` at exact `1,023,716,022 / 128,232,118` params &
    `63.0 MiB` NVFP4 L2 working set; strict frame + frame-0 prefix causality, eligibility bias, & A3 eval."""
    # 1. Exact meta param equality across ALL 1.02B Wave-1 & Wave-2 arms!
    reps = {r["arm"]: r for r in run_dry_run_audit(["V0", "A1", "A1_fg", "A1_fg_blend", "V2b_n1024", "A1_latent_fs", "A1_latent_fg", "A2_id"])}
    for arm_1b in ("A1", "A1_fg", "A1_fg_blend", "V2b_n1024", "A1_latent_fs", "A1_latent_fg"):
        assert reps[arm_1b]["params"]["total_params"] == 1_023_716_022, f"{arm_1b} total mismatch!"
        assert reps[arm_1b]["params"]["active_params"] == 128_232_118, f"{arm_1b} active mismatch!"
    # A1_latent_fs matches V0 512^2 roofline parity & 63.0 MiB NVFP4 L2 working set (while V2b_n1024 is >2x slower!)
    v0_512 = reps["V0"]["roofline"]["resolutions"]["512x512"]
    lfs_512 = reps["A1_latent_fs"]["roofline"]["resolutions"]["512x512"]
    v2b_1024_512 = reps["V2b_n1024"]["roofline"]["resolutions"]["512x512"]
    assert lfs_512["bf16_us"] == pytest.approx(v0_512["bf16_us"], rel=1e-3)
    assert lfs_512["nvfp4_us"] == pytest.approx(v0_512["nvfp4_us"], rel=1e-3)
    assert v2b_1024_512["bf16_us"] > 2.0 * v0_512["bf16_us"]
    assert reps["A1_latent_fs"]["roofline"]["l2_expert_working_set_nvfp4_mb"] == pytest.approx(63.0, abs=0.2)

    # 2. Strict frame causality + frame-0 prefix causality + exact <= M unique experts + lowest-ID tie-break
    torch.manual_seed(21)
    lm = VideoLatentMoE(
        d_model=32,
        latent_dim=16,
        num_experts=32,
        top_k=4,
        expert_ffn=16,
        shared_ffn=16,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=1e-3,
        frame_subset_m=8,
        frame_bias_rate=1e-3,
        expert_backend="reference",
    )
    lm.eval()
    R, T, N_sp = 4, 3, 12
    x_a = torch.randn(1, R + T * N_sp, 32)
    x_b = x_a.clone()
    x_b[:, R + N_sp :, :] = torch.randn_like(x_b[:, R + N_sp :, :]) * 5.0  # perturb future frames 1 & 2!
    with torch.no_grad():
        y_a = lm(x_a, num_frames=T, num_prefix=R)
        y_b = lm(x_b, num_frames=T, num_prefix=R)
    # Prefix tokens [0:R] AND Frame 0 tokens [R:R+N_sp] MUST be bit-exact invariant to future frames!
    assert torch.allclose(y_a[:, : R + N_sp], y_b[:, : R + N_sp], atol=0.0, rtol=0.0)
    # Single-frame unique experts <= M
    with torch.no_grad():
        _ = lm(x_a[:, R : R + N_sp], num_frames=1, num_prefix=0)
    assert int((lm.last_counts > 0).sum().item()) <= 8

    # 3. Eligibility-normalized bias skips unselected experts (0.0 drift!) & frame_route_bias stays FP32 on .bfloat16()
    lm.train()
    lm.clear_pending_bias_counts()
    lm.route_bias.zero_()
    lm.frame_route_bias.zero_()
    lm.bfloat16()
    assert lm.route_bias.dtype == torch.float32 and lm.frame_route_bias.dtype == torch.float32
    lm.float()
    _ = lm(x_a[:, R : R + N_sp], num_frames=1, num_prefix=0)
    elig = lm.last_eligible_counts.clone()
    inelig_mask = elig == 0
    assert bool(inelig_mask.any())
    lm.update_bias()
    assert float(lm.route_bias[inelig_mask].abs().max().item()) == 0.0, "Ineligible experts drifted!"
    assert float(lm.frame_route_bias.abs().max().item()) > 0.0

    # 4. A3 sticky-K & static-patch reuse work cleanly on VideoLatentMoE!
    lm.eval()
    lm.set_a3_eval_options(sticky_subset_k=2, sticky_hysteresis=0.05, eval_static_patch_tau=0.05)
    x_st = torch.cat([x_a[:, :R], x_a[:, R : R + N_sp], x_a[:, R : R + N_sp]], dim=1)
    with torch.no_grad():
        y_st = lm(x_st, num_frames=2, num_prefix=R)
    assert float(lm.last_static_reuse_frac.item()) == pytest.approx(1.0)
    assert torch.allclose(y_st[:, R : R + N_sp], y_st[:, R + N_sp :], atol=1e-6)
    assert float(lm.last_subset_churn.item()) == pytest.approx(0.0)

    # 5. End-to-end compact CorrGDN2 CPU training smoke on A1_fg, A2_id, and A1_latent_fs with router_wakeup!
    from second_opt.vos.models import build_vos_model

    for arm_tag, kind, g, e, k, ld, fsm, fsel, fg_s, nz, zmode in (
        ("A1_fg", "gmoe", 2, 8, 2, 64, 4, "prompt_p95_union", 1, 0, "zero"),
        ("A2_id", "gmoe", 2, 8, 2, 64, None, "mean", None, 4, "identity"),
        ("A1_latent_fs", "latent", 1, 16, 4, 32, 8, "mean", None, 0, "zero"),
    ):
        sp_s = VideoMoEArmSpec(
            name=f"{arm_tag}_smoke",
            short=arm_tag.lower(),
            description=arm_tag,
            arch_kind=kind,
            d_model=128,
            d_ff_dense=256,
            first_k_dense=1,
            groups=g,
            experts_per_group=e,
            top_k=k,
            latent_dim=ld,
            expert_ffn=32,
            shared_ffn=64,
            latent_norm=(kind == "latent"),
            latent_scale=(2.0 if kind == "latent" else 1.0),
            aux_coef_base=0.0,
            bias_mode="prop",
            bias_rate=0.01,
            frame_subset_m=fsm,
            frame_bias_rate=0.01,
            fs_selector=fsel,
            fs_fg_slots=fg_s,
            num_zero_experts=nz,
            target_nonzero=(1.5 if nz > 0 else None),
            zero_expert_mode=zmode,
            routed_scale=float(e + nz) / float(k),
        )
        m_s = build_vos_model(
            sp_s.preset, img_size=64, d_model=128, d_ff=256, kernel_groups=32, head_dim=32, use_ptr_dist_bank=False
        )
        patch_corrgdn2_with_moe_ffn(m_s, sp_s, expert_backend="reference")
        opt_s = create_moe_vos_optimizer(
            m_s,
            expert_opt_mode="expert_normuon",
            expert_use_cudagraph=False,
            router_lr=3e-3,
            router_eps=1e-16,
        )
        frames_s = torch.randn(1, 2, 3, 64, 64)
        pm_s = torch.zeros(1, 1, 64, 64)
        pm_s[:, :, 16:48, 16:48] = 1.0
        for _ in range(2):
            opt_s.zero_grad(set_to_none=True)
            out_s = m_s(frames_s, pm_s)
            loss_s = out_s["mask_logits"].square().mean() + collect_moe_aux_loss(m_s)
            assert torch.isfinite(loss_s)
            loss_s.backward()
            opt_s.step()
            update_all_moe_biases(m_s, ddp_all_reduce=False)
        rs_s = collect_moe_routing_stats(m_s)
        assert rs_s["num_moe_layers"] == 7
        if fsm is not None:
            assert rs_s["mean_frame_max_vio"] is not None
            assert rs_s["mean_subset_miss_rate"] is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-2 GB300 zero-sync & BF16 verify")
def test_cuda_wave2_a1_fg_a2_id_a1_latent_fs_wakeup_parity_and_zero_sync() -> None:
    """Live GB300 BF16 autocast verify for Wave-2 `A1_fg`, `A2_id`, `A1_latent_fs`, Router Wakeup (`eps=1e-16`),
    and CUDA bit-exact owner FP32 `sync_sharded_experts(comm_dtype=bf16)` with ZERO host syncs."""
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1. `A1_fg` (M=24+8 reserved-slot union, separate c_fg) + `A2_id` (identity zero-experts) + `A1_latent_fs` (N=1024, M=128, k=48)
    #    run BF16 autocast forward + backward + update_bias cleanly with ZERO host syncs!
    m_fg = VideoGroupedMoE(
        d_model=256,
        groups=4,
        experts_per_group=64,
        top_k=4,
        expert_ffn=64,
        shared_ffn=64,
        aux_coef_base=0.0,
        bias_mode="prop",
        bias_rate=0.01,
        frame_subset_m=16,
        frame_bias_rate=0.01,
        fs_selector="prompt_p95_union",
        fs_fg_slots=4,
        routed_scale=16.0,
        expert_backend="auto",
    ).to(dev)
    m_id = VideoGroupedMoE(
        d_model=256,
        groups=4,
        experts_per_group=32,
        top_k=4,
        expert_ffn=64,
        shared_ffn=64,
        aux_coef_base=0.0,
        bias_mode="prop",
        bias_rate=0.01,
        num_zero_experts=32,
        target_nonzero=2.5,
        zero_expert_mode="identity",
        routed_scale=16.0,
        expert_backend="auto",
    ).to(dev)
    m_lfs = VideoLatentMoE(
        d_model=256,
        latent_dim=64,
        num_experts=128,
        top_k=8,
        expert_ffn=64,
        shared_ffn=64,
        latent_norm=True,
        latent_scale=2.0,
        aux_coef=0.0,
        bias_mode="prop",
        bias_rate=0.01,
        frame_subset_m=32,
        frame_bias_rate=0.01,
        fs_selector="prompt_p95_union",
        fs_fg_slots=8,
        routed_scale=16.0,
        expert_backend="auto",
    ).to(dev)

    x_g = torch.randn(2, 8 + 2 * 64, 256, device=dev, dtype=torch.bfloat16)
    q_g = torch.zeros(2, 2, 64, device=dev, dtype=torch.float32)
    q_g[:, :, :4] = 1.0
    m_fg.set_frame_context(num_frames=2, num_prefix=8)
    m_fg.set_prompt_cue(q_g)
    m_id.set_frame_context(num_frames=2, num_prefix=8)
    m_lfs.set_frame_context(num_frames=2, num_prefix=8)
    m_lfs.set_prompt_cue(q_g)

    # Warmup once so Triton JIT / cuBLAS plans compile before strict sync-error check
    for mod in (m_fg, m_id, m_lfs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_w = mod(x_g)
        y_w.float().square().mean().backward()
        mod.update_bias()
        mod.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)

    # Strict ZERO host sync gate on live GB300 steady-state forward + update_bias!
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mod in (m_fg, m_id, m_lfs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_s = mod(x_g)
            y_s.float().square().mean().backward()
            mod.update_bias()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize(dev)

    assert torch.isfinite(m_fg.router_w.grad).all()
    assert torch.isfinite(m_id.router_w.grad).all() and float(m_id.router_w.grad[:, 32:, :].abs().max().item()) > 0.0
    assert torch.isfinite(m_lfs.router.weight.grad).all()
    assert float(m_fg.fg_frame_route_bias.abs().max().item()) > 0.0
    assert float(m_lfs.fg_frame_route_bias.abs().max().item()) > 0.0

    # 1b. #1262 [P2] #10: Numerical parity check vs identically initialized `expert_backend="reference"` oracle
    #     (both same-autocast exact kernel parity `rel < 2e-2` AND pure-FP32 oracle parity — a 2x bug fails!).
    for name_p, live_mod in (("A1_fg", m_fg), ("A2_id", m_id), ("A1_latent_fs", m_lfs)):
        live_mod.zero_grad(set_to_none=True)
        ref_bf = copy.deepcopy(live_mod)
        ref_bf.expert_backend = "reference"
        ref_bf.experts.backend = "reference"
        ref_fp = copy.deepcopy(live_mod)
        ref_fp.expert_backend = "reference"
        ref_fp.experts.backend = "reference"
        x_l = x_g.detach().clone().requires_grad_(True)
        x_rb = x_g.detach().clone().requires_grad_(True)
        x_rf = x_g.detach().float().clone().requires_grad_(True)
        for mm in (live_mod, ref_bf, ref_fp):
            mm.set_frame_context(num_frames=2, num_prefix=8)
            if name_p != "A2_id":
                mm.set_prompt_cue(q_g)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_l = live_mod(x_l)
            y_rb = ref_bf(x_rb)
        y_rf = ref_fp(x_rf)
        dy_p = torch.randn_like(y_rf)
        (y_l.float() * dy_p).sum().backward()
        (y_rb.float() * dy_p).sum().backward()
        (y_rf * dy_p).sum().backward()
        r_l = live_mod.router_w.grad if hasattr(live_mod, "router_w") else live_mod.router.weight.grad
        r_rb = ref_bf.router_w.grad if hasattr(ref_bf, "router_w") else ref_bf.router.weight.grad
        r_rf = ref_fp.router_w.grad if hasattr(ref_fp, "router_w") else ref_fp.router.weight.grad
        # Tight kernel-level parity (identical BF16 router inputs -> identical top-k indices!)
        assert float((y_l.float() - y_rb.float()).norm().item()) / max(float(y_rb.float().norm().item()), 1e-6) < 2e-2
        assert float((x_l.grad.float() - x_rb.grad.float()).norm().item()) / max(float(x_rb.grad.float().norm().item()), 1e-6) < 2e-2
        assert float((r_l.float() - r_rb.float()).norm().item()) / max(float(r_rb.float().norm().item()), 1e-6) < 2e-2
        # End-to-end pure-FP32 oracle parity (tolerating <1% BF16-vs-FP32 discrete top-k boundary flips!)
        y_rel = float((y_l.float() - y_rf).norm().item()) / max(float(y_rf.norm().item()), 1e-6)
        xg_rel = float((x_l.grad.float() - x_rf.grad).norm().item()) / max(float(x_rf.grad.norm().item()), 1e-6)
        rg_cos = float(torch.nn.functional.cosine_similarity(r_l.float().reshape(-1), r_rf.float().reshape(-1), dim=0).item())
        rg_ratio = float(r_l.float().norm().item()) / max(float(r_rf.float().norm().item()), 1e-6)
        assert y_rel < 5e-2, f"{name_p} CUDA auto vs FP32 reference output drift too high: rel={y_rel:.4f}"
        assert xg_rel < 8e-2, f"{name_p} CUDA auto vs FP32 reference x.grad drift too high: rel={xg_rel:.4f}"
        assert rg_cos > 0.99 and 0.90 <= rg_ratio <= 1.10, (
            f"{name_p} CUDA auto vs FP32 reference router.grad mismatch: cos={rg_cos:.4f}, ratio={rg_ratio:.4f}"
        )

    # 2. CUDA `sync_sharded_experts(comm_dtype=torch.bfloat16)` preserves owner FP32 slice bit-exact!
    w_cu = torch.randn(8, 32, 32, device=dev, dtype=torch.float32) * 0.1 + 1.0001234
    p0 = nn.Parameter(w_cu.clone())
    p1 = nn.Parameter(w_cu.clone())
    o0 = BatchedExpertNorMuon([p0], lr=1e-2, use_cudagraph=False, shard_rank=0, shard_world_size=2)
    o1 = BatchedExpertNorMuon([p1], lr=1e-2, use_cudagraph=False, shard_rank=1, shard_world_size=2)
    g_cu = torch.randn_like(w_cu)
    p0.grad = g_cu.clone()
    p1.grad = g_cu.clone()
    o0.step()
    o1.step()
    own0 = p0.data[:4].clone()
    own1 = p1.data[4:].clone()
    s0 = own0.to(torch.bfloat16).contiguous()
    s1 = own1.to(torch.bfloat16).contiguous()

    def _ag_cu(recv: torch.Tensor, send: torch.Tensor) -> None:
        recv[0].copy_(s0)
        recv[1].copy_(s1)

    o0.sync_sharded_experts(all_gather_op=_ag_cu, comm_dtype=torch.bfloat16)
    o1.sync_sharded_experts(all_gather_op=_ag_cu, comm_dtype=torch.bfloat16)
    assert torch.equal(p0.data[:4], own0) and torch.equal(p1.data[4:], own1)
    assert torch.equal(p0.data[4:], s1.to(torch.float32)) and torch.equal(p1.data[:4], s0.to(torch.float32))


def test_astra_1262_and_1254_1259_wave2_moe_regressions(tmp_path: Path) -> None:
    """Comprehensive regression suite covering 100% of `#1262` (`1 P0 + 6 P1 + 11 P2`), `#1254`, `#1259`, & `#1275`!"""
    import copy as _copy
    import json as _json
    from types import SimpleNamespace as _NS
    from unittest import mock as _mock
    from torch.utils.checkpoint import checkpoint as _ckpt

    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
        MoEHexaAveragerAdapter,
        _apply_arm_overrides,
        audit_expert_normuon_triton_kernels,
        parse_args,
        quarantine_vos_train_dataset,
        run_dry_run_audit,
    )
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        _select_frame_subset_indices,
        clear_moe_bf16_eval_banks,
        compute_fg_vs_bg_subset_miss_stats,
        compute_fg_vs_bg_zero_expert_stats,
        iter_moe_ffn_modules,
        refresh_moe_bf16_eval_banks,
        set_a3_eval_mode,
        update_all_moe_biases,
    )

    # ------------------------------------------------------------------
    # 1. #1262 [P0] + [P1] #1: Dual blocklist (`eval_blocklist.json`) + prefiltered physical row quarantine!
    # ------------------------------------------------------------------
    bl_cross = tmp_path / "cross_bl.json"
    bl_cross.write_text(
        _json.dumps(
            {
                "schema": "cross_dataset_leak_blocklist.v1",
                "blocked_train_videos": [],
                "blocked_train_windows": [],
            }
        )
    )
    bl_eval = tmp_path / "eval_bl.json"
    bl_eval.write_text(
        _json.dumps(
            {
                "version": 1,
                "blocked_videos": {"mose": ["vid_leaked_pair_001"]},
                "blocked_stems": {"sav": ["sav_123456"], "uuid": ["abcdef0123456789abcdef0123456789"]},
            }
        )
    )
    shard0_dir = tmp_path / "shard0"
    shard0_dir.mkdir()
    (shard0_dir / "meta.json").write_text(
        _json.dumps(
            {
                "clips": [
                    # Row 0: clean (will be prefiltered out via exclude_recording_keys simulation!)
                    {"clip_id": "c_prefiltered", "dataset": "clean_ds", "video": "ok_0", "recording_key": "clean_ds:ok_0"},
                    # Row 1: blocked by eval_blocklist pair, but dataset row has renamed clip_id & empty recording_key!
                    {"clip_id": "orig_leaked_1", "dataset": "mose", "video": "vid_leaked_pair_001.mp4", "recording_key": "mose:vid_leaked_pair_001"},
                    # Row 2: blocked by eval_blocklist SAV stem
                    {"clip_id": "orig_leaked_2", "dataset": "sav_train", "video": "path/sav_123456_clip0.mp4", "recording_key": "sav_train:sav_123456"},
                    # Row 3: genuinely clean surviving clip
                    {"clip_id": "c_clean_keep", "dataset": "clean_ds", "video": "ok_3", "recording_key": "clean_ds:ok_3"},
                ]
            }
        )
    )
    man_path = tmp_path / "train_manifest.json"
    man_path.write_text(_json.dumps({"cache_root": str(tmp_path), "shards": [{"path": "shard0", "num_clips": 4}]}))

    # Prefiltered dataset (only rows 1, 2, 3 remain -> len=3 < manifest_total_clips=4!)
    class _MockPrefilteredDS:
        def __init__(self) -> None:
            self.shards = [_NS(shard_dir=shard0_dir)]
            self.shard_ids = np.array([0, 0, 0], dtype=np.int64)
            self.local_ids = np.array([1, 2, 3], dtype=np.int64)
            self.dataset_ids = np.array([0, 0, 0], dtype=np.int64)
            self.dataset_names = ["clean_ds"]
            self.sample_weights = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            # Row 1 has renamed clip_id & empty recording_key -> ONLY physical `(shard_dir, local_id=1)` catches it!
            self.clip_ids = ["renamed_alias_1", "renamed_alias_2", "c_clean_keep"]
            self.recording_keys = ["", "", "clean_ds:ok_3"]

        def __len__(self) -> int:
            return len(self.clip_ids)

    ds_pf = _MockPrefilteredDS()
    q_rep = quarantine_vos_train_dataset(
        ds_pf, manifest_path=man_path, blocklist_path=bl_cross, eval_blocklist_path=bl_eval
    )
    assert q_rep["quarantined_clips"] == 2 and q_rep["remaining_clips"] == 1
    assert ds_pf.clip_ids == ["c_clean_keep"]

    # #1312 [P1] #3: SAV `pairs_lower` (`sav:nested/sav_000092-view.mp4`) + suffixed UUID (`ArgoVerse/<uuid>-camera-1`) + non-list reject!
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import _is_eval_blocklisted, _load_eval_blocklist

    bl_alias = tmp_path / "eval_bl_alias.json"
    bl_alias.write_text(
        _json.dumps(
            {
                "version": 1,
                "blocked_videos": {"sav": ["sav_000/sav_000092"]},
                "blocked_stems": {"argoverse_uuids": ["00c561b9-2057-358d-82c6-5b06d76cebcf"]},
            }
        )
    )
    eb_a = _load_eval_blocklist(bl_alias)
    assert _is_eval_blocklisted(eb_a, "sav", "nested/sav_000092-view.mp4", "", "")
    assert _is_eval_blocklisted(eb_a, "burst", "ArgoVerse/00c561b9-2057-358d-82c6-5b06d76cebcf-camera-1", "", "")
    bad_eb_list = tmp_path / "bad_eval_bl_list.json"
    bad_eb_list.write_text(_json.dumps({"version": 1, "blocked_videos": {"sav": "not_a_list"}, "blocked_stems": {}}))
    with pytest.raises(ValueError, match="must be a list"):
        _load_eval_blocklist(bad_eb_list)

    # Missing/malformed eval_blocklist must FAIL CLOSED!
    with pytest.raises(FileNotFoundError):
        quarantine_vos_train_dataset(
            _MockPrefilteredDS(),
            manifest_path=man_path,
            blocklist_path=bl_cross,
            eval_blocklist_path=tmp_path / "nonexistent_eval_bl.json",
        )
    bad_eb = tmp_path / "bad_eval_bl.json"
    bad_eb.write_text(_json.dumps({"version": 1}))
    with pytest.raises(ValueError):
        quarantine_vos_train_dataset(
            _MockPrefilteredDS(),
            manifest_path=man_path,
            blocklist_path=bl_cross,
            eval_blocklist_path=bad_eb,
        )

    # ------------------------------------------------------------------
    # 2. #1262 [P1] #2 + #1254 [P2] #4: Rank-invariant packed all_reduce + NO eval-forward fallback!
    # ------------------------------------------------------------------
    torch.manual_seed(7)
    m_cnt = VideoGroupedMoE(
        32, 2, 4, 2, 16, shared_ffn=16, frame_subset_m=3, fs_selector="prompt_p95_union", fs_fg_slots=1, expert_backend="reference"
    )
    # Simulate an eval forward setting `last_real_counts` while `_pending_counts` stays None!
    m_cnt.eval()
    m_cnt.set_frame_context(num_frames=2, num_prefix=2)
    m_cnt.set_prompt_cue(torch.ones(1, 2, 4))
    with torch.no_grad():
        _ = m_cnt(torch.randn(1, 2 + 2 * 4, 32))
    assert m_cnt._pending_counts is None and m_cnt.last_real_counts is not None

    w_dummy = _NS(blocks=[_NS(mlp=m_cnt)])
    # Single-rank update_all_moe_biases must NOT apply stale eval counts!
    b_before = m_cnt.route_bias.clone()
    assert update_all_moe_biases(w_dummy, ddp_all_reduce=False) == 0  # type: ignore[arg-type]
    assert torch.equal(m_cnt.route_bias, b_before)

    # Distributed update_all_moe_biases & update_expert_load_counts MUST pack deterministic static length even when `_pending_counts is None`!
    seen_bias_lens: list[int] = []
    update_all_moe_biases(
        w_dummy,  # type: ignore[arg-type]
        ddp_all_reduce=True,
        all_reduce_fn=lambda buf: (seen_bias_lens.append(int(buf.numel())), buf.add_(1)),
    )
    # 2*4 (token) + 2*4 (bg frame) + 2*4 (eligible) + 2*4 (fg frame) = 32
    assert seen_bias_lens == [32]

    opt_ld = BatchedExpertNorMuon([m_cnt.experts.w1, m_cnt.experts.w2], lr=1e-2, use_cudagraph=False, load_damping_power=0.5)
    hyb_ld = HybridMoEVOSOptimizer(
        base_opt=_NS(param_groups=[]),
        expert_opt=opt_ld,
        moe_partition=_NS(base_partition=None),  # type: ignore[arg-type]
    )
    seen_ld_lens: list[int] = []
    hyb_ld.update_expert_load_counts(
        w_dummy,  # type: ignore[arg-type]
        ddp_all_reduce=True,
        all_reduce_fn=lambda buf: (seen_ld_lens.append(int(buf.numel())), buf.add_(2)),
    )
    assert seen_ld_lens == [8]
    # Single-rank non-aliasing (#1254 [P2] #4)
    m_cnt.train()
    _ = m_cnt(torch.randn(1, 2 + 2 * 4, 32, requires_grad=True))
    hyb_ld.update_expert_load_counts(w_dummy, ddp_all_reduce=False)  # type: ignore[arg-type]
    assert m_cnt.last_global_real_counts is not m_cnt._pending_counts
    assert m_cnt.last_global_real_counts.untyped_storage().data_ptr() != m_cnt._pending_counts.untyped_storage().data_ptr()

    # ------------------------------------------------------------------
    # 3. #1262 [P1] #3 + #1311 [P1] #3 + #1312 [P1] #5/#6/#7:
    #    Checkpoint recompute counts 1x, `no_grad` with `x.requires_grad=True` counts 0x,
    #    reent=True rejects aux/zloss > 0, no ptr collision & 0 retained cue tensors after GC!
    # ------------------------------------------------------------------
    import gc as _gc

    for use_reent in (False, True):
        m_ck = VideoGroupedMoE(
            32, 2, 6, 2, 16, shared_ffn=16, aux_coef_base=0.0, frame_subset_m=4, fs_selector="prompt_p95_union", fs_fg_slots=1, expert_backend="reference"
        )
        m_ck.train()
        x_ck = torch.randn(1, 2 + 2 * 4, 32, requires_grad=True)
        q_ck = torch.zeros(1, 2, 4)
        q_ck[:, :, 0] = 1.0
        m_ck.set_frame_context(num_frames=2, num_prefix=2)
        m_ck.set_prompt_cue(q_ck)
        y_ck = _ckpt(m_ck, x_ck, use_reentrant=use_reent)
        assert m_ck._pending_counts is not None
        fwd_counts = m_ck._pending_counts.clone()
        fwd_fcounts = m_ck._pending_frame_counts.clone()
        y_ck.sum().backward()
        assert torch.equal(m_ck._pending_counts, fwd_counts), f"reent={use_reent} double-counted _pending_counts!"
        assert torch.equal(m_ck._pending_frame_counts, fwd_fcounts), f"reent={use_reent} double-counted _pending_frame_counts!"
        # #1312 [P1] #5: Plain `torch.no_grad()` in `train()` with `x.requires_grad=True` must accumulate 0 counts!
        m_ck.clear_pending_bias_counts()
        with torch.no_grad():
            _ = m_ck(torch.randn(1, 2 + 2 * 4, 32, requires_grad=True))
        assert m_ck._pending_counts is None
        del x_ck, y_ck
        _gc.collect()
        assert len(m_ck._ckpt_ctx_cache) == 0, f"weakref finalizer leaked {len(m_ck._ckpt_ctx_cache)} cached cues!"

    # #1312 [P1] #7: Reentrant checkpoint with `router_zloss > 0` or `aux_coef > 0` fails loudly instead of silent 0 grad!
    m_reent_z = VideoGroupedMoE(32, 2, 6, 2, 16, shared_ffn=16, aux_coef_base=0.0, router_zloss=1e-2, expert_backend="reference")
    m_reent_z.train()
    with pytest.raises(RuntimeError, match="use_reentrant=False"):
        _ = _ckpt(m_reent_z, torch.randn(1, 4, 32, requires_grad=True), use_reentrant=True)

    # Interleaved T=2 then T=3 forward, then backward on T=2 loss under use_reentrant=False!
    m_il = VideoLatentMoE(
        32, 16, 8, 2, 16, shared_ffn=16, frame_subset_m=4, fs_selector="prompt_p95_union", fs_fg_slots=1, expert_backend="reference"
    )
    m_il.train()
    x_t2 = torch.randn(1, 2 + 2 * 4, 32, requires_grad=True)
    x_t3 = torch.randn(1, 2 + 3 * 4, 32, requires_grad=True)
    m_il.set_frame_context(num_frames=2, num_prefix=2)
    m_il.set_prompt_cue(torch.ones(1, 2, 4))
    y_t2 = _ckpt(m_il, x_t2, use_reentrant=False)
    m_il.set_frame_context(num_frames=3, num_prefix=2)
    m_il.set_prompt_cue(torch.ones(1, 3, 4))
    y_t3 = _ckpt(m_il, x_t3, use_reentrant=False)
    # Backward on T=2 AFTER T=3 mutated active context must replay with T=2 context cleanly!
    y_t2.sum().backward()
    (y_t3.sum() + m_il.aux_loss).backward()
    m_il.aux_loss = None
    assert x_t2.grad is not None and x_t3.grad is not None
    del x_t2, x_t3, y_t2, y_t3
    _gc.collect()
    assert len(m_il._ckpt_ctx_cache) == 0, "Completed checkpoint cue tensors must be freed by weakref finalizer!"

    # #1311 [P1] #3 + #1312 [P1] #6: Block `forward_flat_registers_pending` interleaving (same-shape q1 vs q2 & T=2 vs T=3)!
    from second_opt.vos.models import build_vos_model as _build_vos_ckpt

    sp_ck_blk = VideoMoEArmSpec(
        name="ck_g", short="ckg", description="ckg", arch_kind="gmoe", d_model=64, d_ff_dense=128,
        first_k_dense=1, groups=2, experts_per_group=4, top_k=2, latent_dim=32, expert_ffn=16, shared_ffn=32,
        frame_subset_m=3, fs_selector="prompt_p95_union", fs_fg_slots=1,
    )
    m_blk_ck = _build_vos_ckpt(sp_ck_blk.preset, img_size=64, d_model=64, d_ff=128, kernel_groups=16, head_dim=16, use_ptr_dist_bank=False)
    patch_corrgdn2_with_moe_ffn(m_blk_ck, sp_ck_blk, expert_backend="reference")
    m_blk_ck.train()
    # #1315 [P1] #2: Zero PyTorch hooks on every MoE VOSHybridBlock so `has_blk_hooks == False`
    # and `S14` L2 deferred-residual + `S5b` persistent `x_cat` stay 100% active!
    for b_moe in m_blk_ck.blocks[1:]:
        assert not b_moe._forward_pre_hooks and not b_moe._forward_hooks, "MoE block hooks disable S14/S5b fast path!"
    # Pick a G/A block with `forward_flat_registers_pending` and test interleaved T=2 vs T=3 under `use_reentrant=False`
    # through BOTH `forward_flat_registers` (`forward_flat_registers_pending`) AND `blk(x_5d)` (`forward_5d_pending`)!
    blk_g = next(b for b in m_blk_ck.blocks[1:] if hasattr(b, "forward_flat_registers_pending") and getattr(b, "kind", "") != "H")
    mlp_g = blk_g.mlp
    h_t2 = torch.randn(1, 8 + 2 * 16, 64, requires_grad=True)
    h_t3 = torch.randn(1, 8 + 3 * 16, 64, requires_grad=True)
    mlp_g.set_frame_context(num_frames=2, num_prefix=8)
    mlp_g.set_prompt_cue(torch.ones(1, 2, 16))
    o_t2 = _ckpt(lambda t: blk_g.forward_flat_registers(t, grid_thw=(2, 4, 4), n_prefix_tokens=8), h_t2, use_reentrant=False)
    mlp_g.set_frame_context(num_frames=3, num_prefix=8)
    mlp_g.set_prompt_cue(torch.zeros(1, 3, 16))
    o_t3 = _ckpt(lambda t: blk_g.forward_flat_registers(t, grid_thw=(3, 4, 4), n_prefix_tokens=8), h_t3, use_reentrant=False)
    o_t2.sum().backward()
    o_t3.sum().backward()
    assert h_t2.grad is not None and h_t3.grad is not None and len(mlp_g._ckpt_ctx_cache) == 0
    del h_t2, h_t3, o_t2, o_t3
    # Interleaved T=2 vs T=3 via 5D `blk(x_5d)` (`forward_5d_pending`) + `deepcopy` isolation check!
    x5_t2 = torch.randn(1, 2, 4, 4, 64, requires_grad=True)
    x5_t3 = torch.randn(1, 3, 4, 4, 64, requires_grad=True)
    mlp_g.set_frame_context(num_frames=2, num_prefix=0)
    mlp_g.set_prompt_cue(torch.ones(1, 2, 16))
    y5_t2 = _ckpt(lambda t: blk_g(t), x5_t2, use_reentrant=False)
    mlp_g.set_frame_context(num_frames=3, num_prefix=0)
    mlp_g.set_prompt_cue(torch.zeros(1, 3, 16))
    y5_t3 = _ckpt(lambda t: blk_g(t), x5_t3, use_reentrant=False)
    y5_t2.sum().backward()
    y5_t3.sum().backward()
    mlp_g.aux_loss = None
    assert x5_t2.grad is not None and x5_t3.grad is not None and len(mlp_g._ckpt_ctx_cache) == 0
    del x5_t2, x5_t3, y5_t2, y5_t3
    _gc.collect()
    assert len(blk_g._moe_blk_ckpt_ctx) == 0
    import copy as _copy
    m_blk_clone = _copy.deepcopy(m_blk_ck)
    for b_cl in m_blk_clone.blocks[1:]:
        assert not b_cl._forward_pre_hooks and not b_cl._forward_hooks
        assert getattr(b_cl.forward_5d_pending, "__self__", None) is b_cl
        assert getattr(b_cl.forward_flat_registers_pending, "__self__", None) is b_cl

    # #1312 [P1] #4: Empty frame-subset batch `(0, L, D)` keeps `router.grad` connected (non-None!) for DDP!
    for m_emp in (
        VideoGroupedMoE(32, 2, 6, 2, 16, shared_ffn=16, frame_subset_m=4, expert_backend="reference"),
        VideoLatentMoE(32, 16, 8, 2, 16, shared_ffn=16, frame_subset_m=4, expert_backend="reference"),
    ):
        m_emp.train()
        m_emp.set_frame_context(num_frames=1, num_prefix=0)
        x_emp = torch.empty(0, 6, 32, requires_grad=True)
        y_emp = m_emp(x_emp)
        (y_emp.sum() + m_emp.aux_loss).backward()
        r_p = m_emp.router_w if hasattr(m_emp, "router_w") else m_emp.router.weight
        assert r_p.grad is not None, f"{type(m_emp).__name__} disconnected router grad on empty batch!"

    # ------------------------------------------------------------------
    # 4. #1262 [P1] #5 + #1311/#1312 [P1] #1: Eval BF16 cache + `.data.copy_()` Hexa swap force-refresh & auto-invalidate!
    # ------------------------------------------------------------------
    m_bf = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, expert_backend="reference")
    m_bf.eval()
    x_bf = torch.randn(1, 4, 32, dtype=torch.float32)
    refresh_moe_bf16_eval_banks(m_bf)
    assert m_bf.experts._eval_bf16_cache is not None
    w1_c1, w2_c1 = m_bf.experts._eval_bf16_cache[1], m_bf.experts._eval_bf16_cache[2]
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _ = m_bf(x_bf)
    assert m_bf.experts._eval_bf16_cache[1] is w1_c1 and m_bf.experts._eval_bf16_cache[2] is w2_c1, "Eval BF16 bank cache must reuse cached tensors!"
    # #1311/#1312 [P1] #1: Even when Hexa swaps via `.data.copy_()` (NO `_version` bump!),
    # `refresh_moe_bf16_eval_banks(m_bf)` (force=True) AND `invalidate_eval_filter_cache()` MUST recast!
    v_before = int(m_bf.experts.w1._version)
    m_bf.experts.w1.data.fill_(2.0)
    assert int(m_bf.experts.w1._version) == v_before
    refresh_moe_bf16_eval_banks(m_bf)
    assert torch.allclose(m_bf.experts._eval_bf16_cache[1].float(), torch.full_like(m_bf.experts.w1, 2.0))
    m_bf.experts.invalidate_eval_filter_cache()
    assert m_bf.experts._eval_bf16_cache is None
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        m_bf.experts.w1.add_(0.25)
        _ = m_bf(x_bf)
    w1_c3 = m_bf.experts._eval_bf16_cache[1]
    assert w1_c3 is not w1_c1 and torch.equal(w1_c3, m_bf.experts.w1.detach().to(torch.bfloat16))
    # Switching back to train() clears eval BF16 cache
    m_bf.train()
    assert m_bf.experts._eval_bf16_cache is None
    m_bf.eval()

    class _FakeHexa:
        def available_keys(self) -> list[str]:
            return ["ema_0.030"]

        @contextlib.contextmanager
        def eval_context(self, tag: str):
            with torch.no_grad():
                old = m_bf.experts.w1.clone()
                m_bf.experts.w1.fill_(0.5)
            try:
                yield
            finally:
                with torch.no_grad():
                    m_bf.experts.w1.copy_(old)

    av = MoEHexaAveragerAdapter(_FakeHexa(), model=m_bf)
    with av.swap_in_tag("ema_0.030") as ok:
        assert ok is True and m_bf.experts._eval_bf16_cache is not None
        assert torch.allclose(m_bf.experts._eval_bf16_cache[1].float(), torch.full_like(m_bf.experts.w1, 0.5))
    assert m_bf.experts._eval_bf16_cache is None
    clear_moe_bf16_eval_banks(m_bf)

    # ------------------------------------------------------------------
    # 5. #1262 [P1] #6 + [P2] #1: Uneven sharding (`E=5, W=2`, `E=8, W=3`) + owned_weights FP32 checkpoint resume!
    # ------------------------------------------------------------------
    for E_u, W_u in ((5, 2), (8, 3)):
        torch.manual_seed(11 + E_u)
        w_init = torch.randn(E_u, 12, 8, dtype=torch.float32) * 0.1 + 1.0001234
        p_ref = nn.Parameter(w_init.clone())
        o_ref = BatchedExpertNorMuon([p_ref], lr=1e-2, use_triton=False, use_cudagraph=False)
        ps_sh = [nn.Parameter(w_init.clone()) for _ in range(W_u)]
        os_sh = [
            BatchedExpertNorMuon([ps_sh[r]], lr=1e-2, use_triton=False, use_cudagraph=False, shard_rank=r, shard_world_size=W_u)
            for r in range(W_u)
        ]
        for _step in range(2):
            g_u = torch.randn_like(w_init)
            p_ref.grad = g_u.clone()
            o_ref.step()
            for r in range(W_u):
                ps_sh[r].grad = g_u.clone()
                os_sh[r].step()
            # Simulate uneven all_gather in BF16 (preserving each rank's exact owned FP32 master!)
            max_o = (E_u + W_u - 1) // W_u
            sends = []
            for r in range(W_u):
                pl = os_sh[r]._get_or_build_plans(0)[0]
                s_r = torch.zeros((max_o, 12, 8), dtype=torch.bfloat16)
                if pl.owned_experts > 0:
                    s_r[: pl.owned_experts].copy_(ps_sh[r].data[pl.shard_start : pl.shard_end].to(torch.bfloat16))
                sends.append(s_r)

            def _ag_u(recv: torch.Tensor, send: torch.Tensor) -> None:
                for rr in range(W_u):
                    recv[rr].copy_(sends[rr])

            for r in range(W_u):
                os_sh[r].sync_sharded_experts(all_gather_op=_ag_u, comm_dtype=torch.bfloat16)
        # Verify each rank owns bit-exact FP32 match to unsharded reference, AND checkpoint resume restores it!
        r0_model_bf16_copy = ps_sh[0].data.clone()  # Rank 0 holds BF16-rounded remote slices!
        for r in range(W_u):
            pl = os_sh[r]._get_or_build_plans(0)[0]
            assert torch.allclose(ps_sh[r].data[pl.shard_start : pl.shard_end], p_ref.data[pl.shard_start : pl.shard_end], atol=1e-6)
            sd_r = os_sh[r].state_dict()
            assert "owned_weights" in sd_r
            # Resume rank `r` starting from rank-0's BF16-degraded model copy + rank `r`'s optimizer state_dict!
            p_res = nn.Parameter(r0_model_bf16_copy.clone())
            o_res = BatchedExpertNorMuon([p_res], lr=1e-2, use_triton=False, use_cudagraph=False, shard_rank=r, shard_world_size=W_u)
            o_res.load_state_dict(sd_r)
            assert torch.equal(p_res.data[pl.shard_start : pl.shard_end], ps_sh[r].data[pl.shard_start : pl.shard_end])
            # #1312 [P2]: Empty/partial `owned_weights` dict must be rejected!
            sd_empty_ow = _copy.deepcopy(sd_r)
            sd_empty_ow["owned_weights"] = {}
            with pytest.raises(ValueError, match="owned_weights"):
                o_res.load_state_dict(sd_empty_ow)

    # ------------------------------------------------------------------
    # 6. #1262 [P2] #2, #3, #4, #5, #6, #7, #8, #9, #11 + #1254 [P2] #1-#3 + #1259 [P2] #2 + #1275
    # ------------------------------------------------------------------
    # [P2] #2: Eligible-only `fg_frame_route_bias` controller
    m_fg_b = VideoGroupedMoE(
        32, 1, 6, 2, 16, shared_ffn=0, frame_subset_m=4, fs_selector="prompt_p95_union", fs_fg_slots=2,
        bias_mode="prop", frame_bias_rate=0.1, expert_backend="reference"
    )
    # Suppose experts 0,1 were ALWAYS picked by BG (`bg_sel = [4, 4, 0, 0, 0, 0]` across 4 frames),
    # and experts 2,3 were ALWAYS picked by FG (`fg_sel = [0, 0, 4, 4, 0, 0]`).
    # Eligible frames for 0,1 = 0 -> their fg_bias must NOT move! Experts 2,3 are overloaded (4 vs target 2) -> negative, 4,5 underloaded -> positive!
    m_fg_b._pending_frame_counts = torch.tensor([[4, 4, 0, 0, 0, 0]], dtype=torch.int64)
    m_fg_b._pending_fg_frame_counts = torch.tensor([[0, 0, 4, 4, 0, 0]], dtype=torch.int64)
    m_fg_b.update_bias()
    assert float(m_fg_b.fg_frame_route_bias[0, 0].item()) == 0.0
    assert float(m_fg_b.fg_frame_route_bias[0, 1].item()) == 0.0
    assert float(m_fg_b.fg_frame_route_bias[0, 2].item()) < 0.0
    assert float(m_fg_b.fg_frame_route_bias[0, 4].item()) > 0.0
    # #1311 [P1] #4: Verify `fg_frame_route_bias` proportional delta normalizes by `m_fg` (NOT `1` -> 32x smaller!)
    m_fg_sc = VideoLatentMoE(
        32, 16, 16, 2, 16, shared_ffn=0, frame_subset_m=8, fs_selector="prompt_p95_union", fs_fg_slots=4,
        bias_mode="prop", frame_bias_rate=0.01, expert_backend="reference"
    )
    bg_c = torch.zeros(16, dtype=torch.int64)
    bg_c[:4] = 4  # 4 frames, BG always picks 0..3
    fg_c = torch.zeros(16, dtype=torch.int64)
    fg_c[4:8] = 4  # 4 frames, FG always picks 4..7 (m_fg=4)
    m_fg_sc._pending_frame_counts = bg_c
    m_fg_sc._pending_fg_frame_counts = fg_c
    m_fg_sc.update_bias()
    # Target per eligible expert (12 eligible) = 4*4 / 12 = 4/3 -> error = (4/3 - 4) / (4*4) = -1/6 -> delta = -0.01/6 = -0.001667
    assert abs(float(m_fg_sc.fg_frame_route_bias[4].item()) - (-0.01 / 6.0)) < 1e-5

    # [P2] #3 + #1254 [P2] #3 + [P2] #4: deepcopy cue isolation + valid_objects cleared + MoE->V0 repatch rejected!
    from second_opt.vos.models import build_vos_model

    sp_tiny = VideoMoEArmSpec(
        name="tiny_g", short="tg", description="tg", arch_kind="gmoe", d_model=64, d_ff_dense=128,
        first_k_dense=1, groups=2, experts_per_group=4, top_k=2, latent_dim=32, expert_ffn=16, shared_ffn=32,
        frame_subset_m=3, fs_selector="prompt_p95_union", fs_fg_slots=1,
    )
    m_orig = build_vos_model(sp_tiny.preset, img_size=64, d_model=64, d_ff=128, kernel_groups=16, head_dim=16, use_ptr_dist_bank=False)
    patch_corrgdn2_with_moe_ffn(m_orig, sp_tiny, expert_backend="reference")
    with pytest.raises(ValueError, match="Cannot repatch"):
        patch_corrgdn2_with_moe_ffn(m_orig, resolve_video_moe_arm("V0"))
    m_clone = _copy.deepcopy(m_orig)
    assert m_clone._moe_ctx_state is not m_orig._moe_ctx_state
    m_orig._moe_ctx_state["cue"] = None
    _ = m_clone(torch.randn(1, 2, 3, 64, 64), torch.ones(1, 1, 64, 64))
    assert m_orig._moe_ctx_state["cue"] is None, "deepcopy clone forward leaked prompt cue into original model!"
    assert m_clone._moe_ctx_state["valid_objects"] is None, "post-hook must clear valid_objects!"

        # [P2] #5 + #1312 [P2]: Eager `router_eps` & `router_lr` validation on V0, `parse_args`, and `run_dry_run_audit`
    m_v0 = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", img_size=64, d_model=64, d_ff=128, kernel_groups=16, head_dim=16, use_ptr_dist_bank=False)
    with pytest.raises(ValueError, match="router_lr"):
        create_moe_vos_optimizer(m_v0, router_lr=-1e-3)
    for bad_eps in (0.0, -1e-8, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="router_eps"):
            create_moe_vos_optimizer(m_v0, router_eps=bad_eps)
        with pytest.raises(ValueError, match="router_eps"):
            run_dry_run_audit(["V0"], router_eps=bad_eps)
    with pytest.raises(ValueError, match="router_eps"):
        parse_args(["--dry-run", "--arm", "V0", "--router-eps", "nan"])

    # [P2] #6: Atomic `HybridMoEVOSOptimizer.load_state_dict` never mutates `base_opt` on rejected `expert_opt`!
    opt_h = create_moe_vos_optimizer(m_orig, expert_opt_mode="expert_normuon", expert_use_cudagraph=False)
    sd_h = opt_h.state_dict()
    live_base_lr = float(opt_h.base_opt.param_groups[0]["lr"])
    sd_h_bad = _copy.deepcopy(sd_h)

    def _bump_saved_lrs(obj: Any) -> None:
        if isinstance(obj, dict):
            if "param_groups" in obj and isinstance(obj["param_groups"], list):
                for g_d in obj["param_groups"]:
                    if isinstance(g_d, dict) and "lr" in g_d:
                        g_d["lr"] = 999.0
            for v in obj.values():
                _bump_saved_lrs(v)
        elif isinstance(obj, list):
            for v in obj:
                _bump_saved_lrs(v)

    _bump_saved_lrs(sd_h_bad["base_opt"])
    sd_h_bad["expert_opt"]["expert_shard"] = (1, 2)  # mismatched shard!
    with pytest.raises(ValueError, match="expert_shard"):
        opt_h.load_state_dict(sd_h_bad)
    assert float(opt_h.base_opt.param_groups[0]["lr"]) == pytest.approx(live_base_lr)

    # [P2] #7 + #1312 [P2]: Static-shape `eval_static_patch_tau > 0` under `FakeTensorMode` with REAL `ReLU2RoutedExperts`!
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        m_st_g = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, frame_subset_m=3, expert_backend="reference")
        m_st_g.eval()
        m_st_g.eval_static_patch_tau = 0.05
        m_st_g.set_frame_context(num_frames=3, num_prefix=2)
        y_fg = m_st_g(torch.randn(1, 2 + 3 * 4, 32))
        assert tuple(y_fg.shape) == (1, 2 + 3 * 4, 32)

        m_st_l = VideoLatentMoE(32, 16, 8, 2, 16, shared_ffn=16, frame_subset_m=4, expert_backend="reference")
        m_st_l.eval()
        m_st_l.eval_static_patch_tau = 0.05
        m_st_l.set_frame_context(num_frames=3, num_prefix=2)
        y_fl = m_st_l(torch.randn(1, 2 + 3 * 4, 32))
        assert tuple(y_fl.shape) == (1, 2 + 3 * 4, 32)

    # [P2] #8 + #1254 [P2] #2: Non-divisible 1080p-aspect mask pooling (exact avg_pool2d crop) + None for empty bins!
    # 108x192 -> patch16 exact grid is 6x12 (96x192 crop, dropping bottom 12px!)
    # Put FG strictly in the dropped bottom 12 rows -> exact crop sees ZERO FG (returns None, NOT stretched FG)!
    m_1080 = VideoGroupedMoE(32, 2, 4, 2, 16, num_zero_experts=4, frame_subset_m=3, expert_backend="reference")
    m_1080.last_token_zero_frac = torch.full((1, 1, 6 * 12), 0.75)
    m_1080.last_token_subset_miss = torch.full((1, 1, 6 * 12), 0.25)
    mask_1080 = torch.zeros(1, 1, 1, 108, 192)
    mask_1080[:, :, :, 96:, :] = 1.0  # strictly in cropped-out bottom 12 rows!
    st_z = compute_fg_vs_bg_zero_expert_stats(_NS(blocks=[_NS(mlp=m_1080)]), mask_1080)  # type: ignore[arg-type]
    st_m = compute_fg_vs_bg_subset_miss_stats(_NS(blocks=[_NS(mlp=m_1080)]), mask_1080)  # type: ignore[arg-type]
    assert st_z["fg_zero_frac"] is None and st_z["bg_zero_frac"] == pytest.approx(0.75)
    assert st_m["fg_core_subset_miss"] is None and st_m["fg_any_subset_miss"] is None
    assert st_m["bg_subset_miss"] == pytest.approx(0.25)

    # [P2] #9: `audit_expert_normuon_triton_kernels` rejects negative spills/smem & unmeasured empty kernels!
    with _mock.patch(
        "gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner.get_expert_normuon_compiled_kernels",
        return_value={"k_neg": _NS(device_caches={0: ({0: _NS(n_spills=-1, n_regs=32, metadata=_NS(shared=0))},)})},
    ):
        aud_neg = audit_expert_normuon_triton_kernels()
        assert aud_neg["passed_hw_gate"] is False
    with _mock.patch(
        "gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner.get_expert_normuon_compiled_kernels",
        return_value={"k_empty": _NS(device_caches={})},
    ):
        aud_emp = audit_expert_normuon_triton_kernels()
        assert aud_emp["passed_hw_gate"] is False and aud_emp["unmeasured_kernels"] == ["k_empty"]

    # [P2] #11: Near-FP32-max (`3.4e38`) finite gradient stays 100% finite across 2 Nesterov steps!
    p_big = nn.Parameter(torch.randn(2, 8, 8, dtype=torch.float32) * 0.01)
    o_big = BatchedExpertNorMuon([p_big], lr=1e-3, use_triton=False, use_cudagraph=False, nesterov=True)
    for _ in range(2):
        p_big.grad = torch.full_like(p_big, 3.4e38)
        o_big.step()
        assert torch.isfinite(p_big.data).all(), "Near-FP32-max finite grad produced NaN/Inf!"

    # #1254 [P2] #1: Identity zero-expert preserves FP64 precision!
    m_fp64 = VideoGroupedMoE(
        16, 2, 4, 2, 8, shared_ffn=0, num_zero_experts=4, zero_expert_mode="identity", expert_backend="reference"
    ).double()
    y_64 = m_fp64(torch.randn(1, 4, 16, dtype=torch.float64))
    assert y_64.dtype == torch.float64 and torch.isfinite(y_64).all()

    # #1259 [P2] #2: Separate sticky hysteresis on `prev_bg -> bg_s` and `prev_fg -> fg_s`!
    # With `sticky_subset_k=2`, frame 0 picks BG=[0], FG=[2]; frame 1 reuses; frame 2 refreshes:
    # BG mean score slightly favors [1] (+0.05) and [2] (prev_fg, +0.01!), FG favors [3] (+0.05).
    # Independent hysteresis=0.20 keeps BG=[0] (prev_fg=[2] does NOT bleed into BG!) and FG=[2]!
    logits_h = torch.zeros(1, 3, 2, 1, 4)
    logits_h[0, 0, 0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # frame 0 bg -> 0
    logits_h[0, 0, 1, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # frame 0 fg -> 2
    logits_h[0, 1] = logits_h[0, 0]
    logits_h[0, 2, 0, 0] = torch.tensor([0.95, 1.0, 0.0, 0.0])  # frame 2 bg -> 1 by +0.05 (hyst 0.20 keeps 0!)
    logits_h[0, 2, 1, 0] = torch.tensor([0.0, 0.0, 0.95, 1.0])  # frame 2 fg -> 3 by +0.05 (hyst 0.20 keeps 2!)
    cue_h = torch.tensor([[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]])
    sub_h, bg_h, fg_h = _select_frame_subset_indices(
        logits_h,
        2,
        c_bias_2d=torch.zeros(1, 4),
        c_fg_bias_2d=torch.zeros(1, 4),
        fs_selector="prompt_union",
        fs_fg_slots=1,
        prompt_cue=cue_h,
        sticky_subset_k=2,
        sticky_hysteresis=0.20,
        training=False,
    )
    assert bg_h is not None and fg_h is not None
    assert int(bg_h[0, 2, 0, 0].item()) == 0 and int(fg_h[0, 2, 0, 0].item()) == 2

    # #1278/#1292/#1319/#1321: N-centered ST-MoE optional `router_zloss = coef * mean((lse - ln(N_router))^2)`
    # (zero at uniform logits across any router width, training-only, empty-batch safe, rejects bool/<0/nan)
    for bad_z in (True, False, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="router_zloss"):
            VideoLatentMoE(16, 8, 4, 2, 8, router_zloss=bad_z)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="router_zloss"):
            VideoGroupedMoE(16, 2, 4, 2, 8, router_zloss=bad_z)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="routed_scale"):
        VideoLatentMoE(16, 8, 4, 2, 8, routed_scale=True)  # type: ignore[arg-type]

    m_zl = VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=0, aux_coef=0.0, router_zloss=1e-2, expert_backend="reference")
    m_zg = VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=0, aux_coef_base=0.0, router_zloss=1e-2, expert_backend="reference")
    x_z = torch.randn(2, 5, 16, requires_grad=True)
    # Zero/uniform logits -> exact 0.0 N-centered z-loss on both LatentMoE & GroupedMoE!
    m_zl.train()
    m_zg.train()
    _ = m_zl(torch.zeros(2, 5, 16))
    _ = m_zg(torch.zeros(2, 5, 16))
    assert float(m_zl.aux_loss.item()) == pytest.approx(0.0, abs=1e-7)
    assert float(m_zg.aux_loss.item()) == pytest.approx(0.0, abs=1e-7)
    _ = m_zl(x_z)
    l_ref = torch.nn.functional.linear(x_z.reshape(-1, 16).float(), m_zl.router.weight.float())
    z_exp_l = 1e-2 * (torch.logsumexp(l_ref, dim=-1) - math.log(4.0)).square().mean()
    assert m_zl.aux_loss is not None and torch.allclose(m_zl.aux_loss, z_exp_l, rtol=1e-5, atol=1e-6)
    m_zl.aux_loss.backward()
    assert m_zl.router.weight.grad is not None and float(m_zl.router.weight.grad.abs().max().item()) > 0.0
    m_zl.eval()
    _ = m_zl(x_z.detach())
    assert float(m_zl.aux_loss.item()) == 0.0
    # GroupedMoE exact N-centered formula + empty batch safety
    x_zg = x_z.detach().requires_grad_(True)
    _ = m_zg(x_zg)
    assert m_zg.aux_loss is not None and float(m_zg.aux_loss.item()) > 0.0
    m_zg.aux_loss.backward()
    assert m_zg.router_w.grad is not None and float(m_zg.router_w.grad.abs().max().item()) > 0.0
    _ = m_zg(torch.randn(0, 5, 16))
    assert float(m_zg.aux_loss.item()) == 0.0 and torch.isfinite(m_zg.aux_loss)
    sp_z = _apply_arm_overrides(resolve_video_moe_arm("V3"), router_wakeup=True, routed_scale=4.0, router_zloss=1e-3)
    assert sp_z.routed_scale == pytest.approx(4.0) and sp_z.router_zloss == pytest.approx(1e-3) and sp_z.aux_coef_base == 0.0


def test_audit_1359_p0_p1_p2_regressions(tmp_path: Path) -> None:
    """Comprehensive CPU regression suite closing 100% of `#1359` (`4 [P0] + 7 [P1] + 3 [P2]`)."""
    import copy as _copy
    import gc as _gc
    import inspect as _inspect
    import json as _json
    from types import SimpleNamespace as _NS
    from torch.utils.checkpoint import checkpoint as _ckpt

    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import (
        _is_eval_blocklisted,
        _load_eval_blocklist,
        _resolve_router_opt_hparams,
        quarantine_vos_train_dataset,
    )
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        ReLU2RoutedExperts,
        expert_relu2_reference,
        patch_corrgdn2_with_moe_ffn,
        set_all_moe_valid_frame_mask,
    )
    from gb300_frontier_archs.moe_video.expert_normuon import (
        BatchedExpertNorMuon,
        create_moe_vos_optimizer,
    )

    # ------------------------------------------------------------------
    # [P0] #1: `expert_relu2_reference` under `torch.compile(fullgraph=True)` matches eager fwd + grads!
    # ------------------------------------------------------------------
    torch.manual_seed(1359)
    x_e = torch.randn(6, 8, requires_grad=True)
    idx_e = torch.tensor([[0, 2], [1, 4], [2, 3], [0, 5], [3, 1], [4, 5]], dtype=torch.int32)  # >=4 = zero-expert sentinel!
    gate_e = torch.rand(6, 2, requires_grad=True)
    w1_e = torch.randn(4, 12, 8, requires_grad=True)
    w2_e = torch.randn(4, 8, 12, requires_grad=True)

    y_eager = expert_relu2_reference(x_e, idx_e, gate_e, w1_e, w2_e, num_real_experts=4)
    assert float(y_eager.abs().max().item()) > 1e-2, "Sanity: eager output must be non-zero"
    (y_eager * torch.linspace(0.5, 1.5, y_eager.numel()).view_as(y_eager)).sum().backward()
    ge_x, ge_g, ge_w1, ge_w2 = (
        x_e.grad.clone(),
        gate_e.grad.clone(),
        w1_e.grad.clone(),
        w2_e.grad.clone(),
    )

    x_c = x_e.detach().clone().requires_grad_(True)
    gate_c = gate_e.detach().clone().requires_grad_(True)
    w1_c = w1_e.detach().clone().requires_grad_(True)
    w2_c = w2_e.detach().clone().requires_grad_(True)
    c_ref = torch.compile(
        lambda a, b, c, d, e: expert_relu2_reference(a, b, c, d, e, num_real_experts=4),
        fullgraph=True,
        backend="aot_eager",
    )
    y_comp = c_ref(x_c, idx_e, gate_c, w1_c, w2_c)
    assert float(y_comp.abs().max().item()) > 1e-2, "[P0] #1 regression: compiled expert_relu2_reference returned 0!"
    (y_comp * torch.linspace(0.5, 1.5, y_comp.numel()).view_as(y_comp)).sum().backward()
    assert torch.allclose(y_comp, y_eager, rtol=1e-4, atol=1e-5)
    assert torch.allclose(x_c.grad, ge_x, rtol=1e-4, atol=1e-5)
    assert torch.allclose(gate_c.grad, ge_g, rtol=1e-4, atol=1e-5)
    assert torch.allclose(w1_c.grad, ge_w1, rtol=1e-4, atol=1e-5)
    assert torch.allclose(w2_c.grad, ge_w2, rtol=1e-4, atol=1e-5)
    # Zero-expert sentinel slots must get exact 0.0 gate gradient!
    assert float(gate_c.grad[1, 1].item()) == 0.0
    assert float(gate_c.grad[5, 0].item()) == 0.0 and float(gate_c.grad[5, 1].item()) == 0.0

    # ------------------------------------------------------------------
    # [P0] #2 + [P1] #7a: Full BlocklistIndex parity + case-insensitive cross-list + compacted shard fail-closed!
    # ------------------------------------------------------------------
    eb_path = tmp_path / "eval_bl_1359.json"
    eb_path.write_text(
        _json.dumps(
            {
                "version": 1,
                "forbidden_datasets": ["ytvos2019", "ego4d", "epic_kitchens"],
                "blocked_videos": {
                    "argoverse_hd": ["00c561b9-2057-358d-82c6-5b06d76cebcf"],
                    "trackingnet": ["TEST/-Dz7OIf54b0_0"],
                    "bdd100k_mot": ["b1c9c847-3bda4659"],
                },
                "blocked_stems": {
                    "trackingnet_youtube_ids": ["-Dz7OIf54b0"],
                    "argoverse_uuids": [],
                },
            }
        )
    )
    eb = _load_eval_blocklist(eb_path)
    assert _is_eval_blocklisted(eb, "ytvos2019", "held_out", "", "")
    assert _is_eval_blocklisted(eb, "YTVOS2019", "held_out", "", "")
    assert _is_eval_blocklisted(eb, "vost", "any_vid", "", "")  # enforced via 16-dataset floor!
    assert _is_eval_blocklisted(eb, "trackingnet_b2", "-Dz7OIf54b0_1", "", "")
    assert _is_eval_blocklisted(eb, "openvid_hd", "v_-Dz7OIf54b0_001", "", "")
    assert _is_eval_blocklisted(eb, "lvos_v2", "0qiJ95fE", "", "")
    assert _is_eval_blocklisted(eb, "pvsg", "ego4d/clip0", "", "")
    assert _is_eval_blocklisted(eb, "burst", "AVA/clip0", "", "")
    assert _is_eval_blocklisted(eb, "burst", "BDD/b1c9c847-3bda4659", "", "")
    # `clip_id` UUID matched against `pairs_lower` even when `blocked_stems.argoverse_uuids` is empty!
    assert _is_eval_blocklisted(
        eb, "argoverse_hd", "", "", "train_v2:argoverse_hd__00c561b9-2057-358d-82c6-5b06d76cebcf:tr0:f0"
    )
    assert not _is_eval_blocklisted(eb, "clean_ds", "ok_vid_001", "clean_ds:ok_vid_001", "c_clean_001")

    # Cross-dataset quarantine: case-insensitive dataset match (`BURST` == `burst`) + inner-dict validation!
    cb_path = tmp_path / "cross_bl_1359.json"
    cb_path.write_text(
        _json.dumps(
            {
                "schema": "cross_dataset_leak_blocklist.v1",
                "blocked_train_videos": [
                    {"dataset": "burst", "video": "Charades/7P0JX", "recording_key": "burst:Charades/7P0JX"}
                ],
                "blocked_train_windows": [],
            }
        )
    )

    class _CaseDS:
        def __init__(self) -> None:
            self.shard_ids = np.array([0, 0], dtype=np.int64)
            self.local_ids = np.array([0, 1], dtype=np.int64)
            self.dataset_ids = np.array([0, 1], dtype=np.int64)
            self.dataset_names = ["BURST", "clean_ds"]
            self.sample_weights = np.array([1.0, 1.0], dtype=np.float32)
            self.clip_ids = ["c_burst_case", "c_clean_ok"]
            self.recording_keys = ["BURST:Charades/7P0JX", "clean_ds:ok_1"]

        def __len__(self) -> int:
            return len(self.clip_ids)

    ds_case = _CaseDS()
    q_case = quarantine_vos_train_dataset(ds_case, blocklist_path=cb_path, eval_blocklist_path=eb_path)
    assert q_case["quarantined_clips"] == 1 and ds_case.clip_ids == ["c_clean_ok"]

    # Malformed inner dict in cross_dataset_leak_blocklist.json must fail closed!
    cb_bad = tmp_path / "cross_bl_bad.json"
    cb_bad.write_text(
        _json.dumps(
            {
                "schema": "cross_dataset_leak_blocklist.v1",
                "blocked_train_videos": [{"dataset": 123, "video": "x", "recording_key": "x"}],
                "blocked_train_windows": [],
            }
        )
    )
    with pytest.raises(ValueError, match="must be str"):
        quarantine_vos_train_dataset(_CaseDS(), blocklist_path=cb_bad, eval_blocklist_path=eb_path)

    # [P1] #7a: Compacted/prefiltered shard without `shards[*].shard_dir` & `len(ds) != manifest_total_clips` MUST fail closed!
    sh_c = tmp_path / "sh_compact"
    sh_c.mkdir()
    (sh_c / "meta.json").write_text(
        _json.dumps(
            {
                "clips": [
                    {"clip_id": "c0", "dataset": "clean_ds", "video": "v0", "recording_key": "clean_ds:v0"},
                    {"clip_id": "c1", "dataset": "clean_ds", "video": "v1", "recording_key": "clean_ds:v1"},
                    {"clip_id": "c2", "dataset": "clean_ds", "video": "v2", "recording_key": "clean_ds:v2"},
                ]
            }
        )
    )
    man_c = tmp_path / "man_compact.json"
    man_c.write_text(_json.dumps({"cache_root": str(tmp_path), "shards": [{"path": "sh_compact", "num_clips": 3}]}))
    with pytest.raises(ValueError, match="prefiltered/compacted"):
        quarantine_vos_train_dataset(_CaseDS(), manifest_path=man_c, blocklist_path=cb_path, eval_blocklist_path=eb_path)

    # ------------------------------------------------------------------
    # [P0] #3: Per-invocation checkpoint binding (same tensor reused T=2 then T=3) + SPRINT rejection!
    # ------------------------------------------------------------------
    for use_re in (False, True):
        torch.manual_seed(77)
        m_ck = VideoGroupedMoE(
            16, 2, 4, 2, 8, shared_ffn=8, frame_subset_m=3, aux_coef_base=0.0, router_zloss=0.0, expert_backend="reference"
        )
        m_ck.train()
        x_same = torch.randn(1, 6, 16, requires_grad=True)  # 6 tokens = T=2*3 OR T=3*2!
        # Reference eager grads (separate uncheckpointed forwards)
        m_ref = _copy.deepcopy(m_ck)
        x_r = x_same.detach().clone().requires_grad_(True)
        m_ref.set_frame_context(num_frames=2, num_prefix=0)
        yr1 = m_ref(x_r)
        m_ref.set_frame_context(num_frames=3, num_prefix=0)
        yr2 = m_ref(x_r)
        (yr1.sum() + yr2.sum()).backward()

        # Checkpointed forwards reusing the EXACT SAME `x_same` tensor!
        m_ck.set_frame_context(num_frames=2, num_prefix=0)
        yc1 = _ckpt(lambda t: m_ck(t), x_same, use_reentrant=use_re)
        m_ck.set_frame_context(num_frames=3, num_prefix=0)
        yc2 = _ckpt(lambda t: m_ck(t), x_same, use_reentrant=use_re)
        m_ck.set_frame_context(num_frames=6, num_prefix=0)  # poison live context before backward!
        (yc1.sum() + yc2.sum()).backward()
        assert torch.allclose(m_ck.router_w.grad, m_ref.router_w.grad, rtol=1e-4, atol=1e-5), (
            f"Same-tensor checkpoint replay mismatch (use_reentrant={use_re})!"
        )
        del yc1, yc2
        _gc.collect()
        assert len(m_ck._ckpt_ctx_cache) == 0, "WeakKeyDictionary checkpoint store leaked!"

    # SPRINT sparse blocks must fail closed at patch time!
    sprint_mock = _NS(
        config=_NS(use_sprint_vos=True),
        sprint_fusion=nn.Identity(),
        blocks=[_NS(mlp=nn.Identity()) for _ in range(4)],
        parameters=lambda: iter([nn.Parameter(torch.zeros(1))]),
    )
    with pytest.raises(ValueError, match="SPRINT"):
        patch_corrgdn2_with_moe_ffn(sprint_mock, resolve_video_moe_arm("V3"))  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # [P1] #3: `copy.deepcopy(model)` works cleanly right after training forward with aux/z-loss!
    # ------------------------------------------------------------------
    for mod_dc in (
        VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=8, aux_coef=1e-2, router_zloss=1e-2, expert_backend="reference"),
        VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=8, aux_coef_base=1e-2, router_zloss=1e-2, expert_backend="reference"),
    ):
        mod_dc.train()
        _ = mod_dc(torch.randn(1, 4, 16, requires_grad=True))
        assert mod_dc.aux_loss is not None and mod_dc.aux_loss.requires_grad
        cloned = _copy.deepcopy(mod_dc)
        assert cloned.aux_loss is None and mod_dc.aux_loss is not None

    # ------------------------------------------------------------------
    # [P1] #4: Rejected reentrant checkpoint MUST NOT mutate `_pending_counts`!
    # ------------------------------------------------------------------
    for mod_re in (
        VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=8, aux_coef=1e-2, expert_backend="reference"),
        VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=8, router_zloss=1e-2, expert_backend="reference"),
    ):
        mod_re.train()
        with pytest.raises(RuntimeError, match="use_reentrant=False"):
            _ckpt(lambda t: mod_re(t), torch.randn(1, 4, 16, requires_grad=True), use_reentrant=True)
        assert mod_re._pending_counts is None, "[P1] #4 regression: rejected reentrant forward mutated _pending_counts!"

    # ------------------------------------------------------------------
    # [P1] #5: Disabled load-scaling optimizer ignores saved `load_scale_buf=[0, 1]` on PyTorch path!
    # ------------------------------------------------------------------
    torch.manual_seed(55)
    p_ls1 = nn.Parameter(torch.randn(2, 8, 8))
    o_ls1 = BatchedExpertNorMuon([p_ls1], lr=1e-2, zero_count_freeze=True, use_triton=False, use_cudagraph=False)
    o_ls1.set_expert_counts(p_ls1, torch.tensor([0.0, 10.0]))
    p_ls1.grad = torch.randn_like(p_ls1)
    o_ls1.step()
    sd_ls = o_ls1.state_dict()

    p_ls2 = nn.Parameter(p_ls1.detach().clone())
    o_ls2 = BatchedExpertNorMuon([p_ls2], lr=1e-2, load_damping_power=0.0, zero_count_freeze=False, use_triton=False, use_cudagraph=False)
    o_ls2.load_state_dict(sd_ls)
    w0_before = p_ls2.detach()[0].clone()
    p_ls2.grad = torch.randn_like(p_ls2)
    o_ls2.step()
    assert not torch.equal(p_ls2.detach()[0], w0_before), "[P1] #5 regression: saved load_scale_buf=0 froze expert 0!"
    # Also verify exact match vs fresh disabled optimizer with identical state (except load_scale_buf=[1,1])!
    p_ls3 = nn.Parameter(p_ls1.detach().clone())
    o_ls3 = BatchedExpertNorMuon([p_ls3], lr=1e-2, load_damping_power=0.0, zero_count_freeze=False, use_triton=False, use_cudagraph=False)
    sd_ls_clean = _copy.deepcopy(sd_ls)
    for st_v in sd_ls_clean["state"].values():
        if isinstance(st_v, dict) and "load_scale_buf" in st_v:
            st_v["load_scale_buf"] = torch.ones_like(st_v["load_scale_buf"])
    o_ls3.load_state_dict(sd_ls_clean)
    p_ls3.grad = p_ls2.grad.clone()
    o_ls3.step()
    assert torch.allclose(p_ls2.detach(), p_ls3.detach(), rtol=0.0, atol=0.0)

    # ------------------------------------------------------------------
    # [P1] #6: Sharded `load_state_dict` (`world=2`) rejects missing `owned_weights` & BF16 dtype downcast!
    # ------------------------------------------------------------------
    p_sh = nn.Parameter(torch.randn(4, 8, 8, dtype=torch.float32))
    o_sh = BatchedExpertNorMuon([p_sh], lr=1e-2, shard_rank=0, shard_world_size=2, use_triton=False, use_cudagraph=False)
    p_sh.grad = torch.randn_like(p_sh)
    o_sh.step()
    sd_sh_missing = o_sh.state_dict()
    sd_sh_missing.pop("owned_weights")
    with pytest.raises(ValueError, match="owned_weights"):
        o_sh.load_state_dict(sd_sh_missing)
    # Explicit legacy opt-in still succeeds!
    o_sh.load_state_dict(sd_sh_missing, allow_legacy_missing_owned_weights=True)

    sd_sh_bf16 = o_sh.state_dict()
    for k_ow in list(sd_sh_bf16["owned_weights"].keys()):
        sd_sh_bf16["owned_weights"][k_ow] = sd_sh_bf16["owned_weights"][k_ow].to(torch.bfloat16)
    with pytest.raises(ValueError, match="master dtype"):
        o_sh.load_state_dict(sd_sh_bf16)

    # ------------------------------------------------------------------
    # [P1] #7b: `valid_frame_mask` masks padded frames in `router_zloss` & `aux_loss`!
    # ------------------------------------------------------------------
    for mod_vf in (
        VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=0, aux_coef=1e-2, router_zloss=1e-2, expert_backend="reference"),
        VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=0, aux_coef_base=1e-2, router_zloss=1e-2, expert_backend="reference"),
    ):
        mod_vf.train()
        mod_vf.set_frame_context(num_frames=2, num_prefix=0)
        x_a = torch.randn(1, 2, 2, 2, 16)
        x_b = x_a.clone()
        x_b[:, 1] = torch.randn_like(x_b[:, 1]) * 10.0  # huge perturbation ONLY on padded frame 1!
        vfm = torch.tensor([[True, False]], dtype=torch.bool)
        mod_vf.set_valid_frame_mask(vfm)
        _ = mod_vf(x_a)
        loss_a = mod_vf.aux_loss.detach().clone()
        _ = mod_vf(x_b)
        loss_b = mod_vf.aux_loss.detach().clone()
        assert torch.allclose(loss_a, loss_b, rtol=1e-5, atol=1e-6), (
            "[P1] #7b regression: padded frame mutated aux_loss/router_zloss!"
        )
        # All-invalid frames -> finite 0.0!
        mod_vf.set_valid_frame_mask(torch.tensor([[False, False]], dtype=torch.bool))
        _ = mod_vf(x_b)
        assert float(mod_vf.aux_loss.item()) == 0.0 and torch.isfinite(mod_vf.aux_loss)
        mod_vf.set_valid_frame_mask(None)

    # ------------------------------------------------------------------
    # [P2]: Return annotation fix, `always_call=True` hook cleanup on exception, `np.bool_`/`torch.bool` reject!
    # ------------------------------------------------------------------
    assert _inspect.signature(ReLU2RoutedExperts.train).return_annotation == "ReLU2RoutedExperts"

    for bad_b in (np.bool_(True), torch.tensor(True, dtype=torch.bool)):
        with pytest.raises(ValueError, match="bool"):
            VideoLatentMoE(16, 8, 4, 2, 8, routed_scale=bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            VideoGroupedMoE(16, 2, 4, 2, 8, router_zloss=bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            _resolve_router_opt_hparams(router_lr=bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            _resolve_router_opt_hparams(router_eps=bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            create_moe_vos_optimizer(nn.Linear(4, 4), router_lr=bad_b)  # type: ignore[arg-type]

    # Top-level post-hook registered with `always_call=True` clears `valid_objects` & `valid_frame_mask` on exception!
    class _FailVOS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(16, 16)), _NS_Blk()])

        def forward(self, frames_rgb: torch.Tensor, prompt_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            raise RuntimeError("deliberate forward failure")

    class _NS_Blk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    fv = _FailVOS()
    spec_small = VideoMoEArmSpec(
        name="t_fail",
        short="tf",
        description="t",
        arch_kind="gmoe",
        d_model=16,
        first_k_dense=1,
        groups=2,
        experts_per_group=4,
        top_k=2,
        expert_ffn=8,
        shared_ffn=0,
    )
    patch_corrgdn2_with_moe_ffn(fv, spec_small, expert_backend="reference")
    set_all_moe_valid_frame_mask(fv, torch.tensor([[True, False]]))
    with pytest.raises(RuntimeError, match="deliberate forward failure"):
        fv(torch.randn(1, 2, 3, 16, 16), torch.zeros(1, 1, 16, 16), valid_objects=torch.ones(1, 1))
    assert fv._moe_ctx_state["valid_objects"] is None
    assert fv._moe_ctx_state["valid_frame_mask"] is None
    assert fv.blocks[1].mlp._ctx_valid_frame_mask is None

    # ------------------------------------------------------------------
    # #1392 + #1398 Follow-Up Regressions (ALL 2+1 [P0] + 3+1 [P1]!)
    # ------------------------------------------------------------------
    # 1. #1392 [P0] #1: `_bump_param_versions` bumps each 3D bank by exact +1 (NOT +E = +64)!
    p_v = nn.Parameter(torch.randn(64, 4, 4))
    p_v.grad = torch.ones_like(p_v)
    v0_b = int(p_v._version)
    BatchedExpertNorMuon._bump_param_versions([_NS(param=p_v, owned_experts=64)])  # type: ignore[list-item]
    assert int(p_v._version) == v0_b + 1, f"Expected +1 bump, got +{int(p_v._version) - v0_b}!"

    # 2. #1392 [P0] #2a & #2b: Wrapper dataset + forbidden recording_key namespace AND explicit non-"train" split!
    assert _is_eval_blocklisted(eb, "burst", "clip17", "ava_videos:clip17", "c1")
    assert _is_eval_blocklisted(eb, "clean_ds", "ok", "clean_ds:ok", "c1", split="val")
    assert not _is_eval_blocklisted(eb, "clean_ds", "ok", "clean_ds:ok", "c1", split="train")

    sh_sp = tmp_path / "sh_split"
    sh_sp.mkdir()
    (sh_sp / "meta.json").write_text(
        _json.dumps(
            {
                "clips": [
                    {"clip_id": "c_val_row", "dataset": "clean_ds", "video": "v0", "recording_key": "clean_ds:v0", "split": "val"},
                    {"clip_id": "c_tr_row", "dataset": "clean_ds", "video": "v1", "recording_key": "clean_ds:v1", "split": "train"},
                ]
            }
        )
    )
    man_sp = tmp_path / "man_split.json"
    man_sp.write_text(_json.dumps({"cache_root": str(tmp_path), "shards": [{"path": "sh_split", "num_clips": 2}]}))

    class _SplitDS:
        def __init__(self, splits: list[str] | None = None) -> None:
            self.shards = [_NS(shard_dir=sh_sp)]
            self.shard_ids = np.array([0, 0], dtype=np.int64)
            self.local_ids = np.array([0, 1], dtype=np.int64)
            self.dataset_ids = np.array([0, 0], dtype=np.int64)
            self.dataset_names = ["clean_ds"]
            self.sample_weights = np.array([1.0, 1.0], dtype=np.float32)
            self.clip_ids = ["c_val_row", "c_tr_row"]
            self.recording_keys = ["clean_ds:v0", "clean_ds:v1"]
            if splits is not None:
                self.splits = list(splits)

        def __len__(self) -> int:
            return len(self.clip_ids)

    ds_sp = _SplitDS()
    q_sp = quarantine_vos_train_dataset(ds_sp, manifest_path=man_sp, blocklist_path=cb_path, eval_blocklist_path=eb_path)
    assert q_sp["quarantined_clips"] == 1 and ds_sp.clip_ids == ["c_tr_row"]

    ds_sp2 = _SplitDS(splits=["val", "train"])
    q_sp2 = quarantine_vos_train_dataset(ds_sp2, blocklist_path=cb_path, eval_blocklist_path=eb_path)
    assert q_sp2["quarantined_clips"] == 1 and ds_sp2.clip_ids == ["c_tr_row"] and ds_sp2.splits == ["train"]

    man_top_val = tmp_path / "man_top_val.json"
    man_top_val.write_text(_json.dumps({"split": "val", "cache_root": str(tmp_path), "shards": [{"path": "sh_split", "num_clips": 2}]}))
    with pytest.raises(ValueError, match="non-train manifest split"):
        quarantine_vos_train_dataset(_SplitDS(), manifest_path=man_top_val, blocklist_path=cb_path, eval_blocklist_path=eb_path)

    # 3. #1392 [P1] #3: Compiled `expert_relu2_reference` sentinel route with `x=1e20, w1=1e20, w2=NaN` -> 0 NaNs!
    x_nan = torch.tensor([[1.0], [1e20]], dtype=torch.float32, requires_grad=True)
    idx_nan = torch.tensor([[0], [2]], dtype=torch.int32)
    g_nan = torch.tensor([[1.0], [1.0]], dtype=torch.float32, requires_grad=True)
    w1_nan = torch.tensor([[[1.0]], [[1e20]]], dtype=torch.float32, requires_grad=True)
    w2_nan = torch.tensor([[[1.0]], [[float("nan")]]], dtype=torch.float32, requires_grad=True)
    y_e_nan = expert_relu2_reference(x_nan, idx_nan, g_nan, w1_nan, w2_nan, num_real_experts=2)
    y_e_nan.sum().backward()

    x_nc = x_nan.detach().clone().requires_grad_(True)
    g_nc = g_nan.detach().clone().requires_grad_(True)
    w1_nc = w1_nan.detach().clone().requires_grad_(True)
    w2_nc = w2_nan.detach().clone().requires_grad_(True)
    c_nan = torch.compile(
        lambda a, b, c, d, e: expert_relu2_reference(a, b, c, d, e, num_real_experts=2),
        fullgraph=True,
        backend="aot_eager",
    )
    y_c_nan = c_nan(x_nc, idx_nan, g_nc, w1_nc, w2_nc)
    y_c_nan.sum().backward()
    assert torch.equal(y_c_nan, y_e_nan) and torch.isfinite(y_c_nan).all()
    assert torch.equal(x_nc.grad, x_nan.grad) and torch.isfinite(x_nc.grad).all()
    assert torch.equal(w1_nc.grad, w1_nan.grad) and torch.isfinite(w1_nc.grad).all()
    assert torch.equal(w2_nc.grad, w2_nan.grad) and torch.isfinite(w2_nc.grad).all()

    # 4. #1392 [P1] #4a (PyTorch path): Frozen expert (`l_sc == 0.0`) with NaN grad preserves `V_buf`!
    p_vf = nn.Parameter(torch.ones(2, 8, 8))
    o_vf = BatchedExpertNorMuon([p_vf], lr=1e-2, zero_count_freeze=True, use_triton=False, use_cudagraph=False)
    o_vf.set_expert_counts(p_vf, torch.tensor([0.0, 10.0]))
    p_vf.grad = torch.ones_like(p_vf)
    p_vf.grad[0] = float("nan")
    o_vf.step()
    v_buf_vf = o_vf.state[p_vf]["second_momentum_buffer"]
    assert torch.isfinite(v_buf_vf[0]).all() and torch.equal(v_buf_vf[0], torch.zeros_like(v_buf_vf[0]))
    assert torch.equal(p_vf.detach()[0], torch.ones_like(p_vf[0]))

    # 5. #1392 [P1] #5a: Prefix register validity tied to Frame 0 + NaN on masked-out frame yields finite router grads!
    for mod_m5 in (
        VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=0, aux_coef=1e-2, router_zloss=1e-2, expert_backend="reference"),
        VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=0, aux_coef_base=1e-2, router_zloss=1e-2, expert_backend="reference"),
    ):
        mod_m5.train()
        mod_m5.set_frame_context(num_frames=2, num_prefix=2)
        # B=1, R=2 prefix + T=2 * N_frame=2 = 6 tokens; Frame 0 is INVALID (`False`), Frame 1 is VALID (`True`)!
        x_p1 = torch.randn(1, 6, 16)
        x_p2 = x_p1.clone()
        x_p2[:, :4] = float("nan")  # BOTH prefix (0..2) AND Frame 0 (2..4) are NaN!
        mod_m5.set_valid_frame_mask(torch.tensor([[False, True]], dtype=torch.bool))
        mod_m5.zero_grad(set_to_none=True)
        _ = mod_m5(x_p1)
        l_p1 = mod_m5.aux_loss.detach().clone()
        mod_m5.zero_grad(set_to_none=True)
        _ = mod_m5(x_p2)
        l_p2 = mod_m5.aux_loss
        assert torch.isfinite(l_p2) and torch.allclose(l_p2.detach(), l_p1, rtol=1e-5, atol=1e-6)
        l_p2.backward()
        r_param = mod_m5.router.weight if hasattr(mod_m5, "router") else mod_m5.router_w
        assert r_param.grad is not None and torch.isfinite(r_param.grad).all()
        mod_m5.set_valid_frame_mask(None)

    # 6. #1392 [P1] #5b: `HybridMoEVOSOptimizer.load_state_dict` on sharded `world > 1` rejects `expert_opt=None` BEFORE mutating `base_opt`!
    from gb300_frontier_archs.moe_video.expert_normuon import HybridMoEVOSOptimizer

    p_b_hyb = nn.Parameter(torch.ones(4, 4))
    p_e_hyb = nn.Parameter(torch.ones(4, 8, 8))
    base_hyb = torch.optim.AdamW([p_b_hyb], lr=1e-3)
    exp_hyb = BatchedExpertNorMuon([p_e_hyb], lr=1e-2, shard_rank=0, shard_world_size=2, use_triton=False, use_cudagraph=False)
    hyb = HybridMoEVOSOptimizer(
        base_hyb,
        exp_hyb,
        _NS(base_partition=None, expert_bank_params=[], moe_router_params=[]),  # type: ignore[arg-type]
        expert_opt_mode="expert_normuon",
    )
    sd_hyb_bad = hyb.state_dict()
    sd_hyb_bad["base_opt"]["param_groups"][0]["lr"] = 9.9e-1
    sd_hyb_bad["expert_opt"] = None
    with pytest.raises(ValueError, match="missing/non-dict 'expert_opt'"):
        hyb.load_state_dict(sd_hyb_bad)
    assert base_hyb.param_groups[0]["lr"] == pytest.approx(1e-3), "base_opt was mutated before rejecting missing expert_opt!"
    sd_hyb_omit = hyb.state_dict()
    sd_hyb_omit["base_opt"]["param_groups"][0]["lr"] = 8.8e-1
    sd_hyb_omit.pop("expert_opt")
    with pytest.raises(ValueError, match="missing/non-dict 'expert_opt'"):
        hyb.load_state_dict(sd_hyb_omit)
    assert base_hyb.param_groups[0]["lr"] == pytest.approx(1e-3), "base_opt was mutated before rejecting omitted expert_opt!"

    # 7. #1398 [P1] #2: `torch.compile(fullgraph=True, backend="aot_eager")` passes cleanly on BOTH LatentMoE & GroupedMoE (train + eval)!
    for mod_tc in (
        VideoLatentMoE(16, 8, 4, 2, 8, shared_ffn=8, aux_coef=1e-2, router_zloss=1e-2, expert_backend="reference"),
        VideoGroupedMoE(16, 2, 4, 2, 8, shared_ffn=8, aux_coef_base=1e-2, router_zloss=1e-2, expert_backend="reference"),
    ):
        c_mod = torch.compile(mod_tc, fullgraph=True, backend="aot_eager")
        mod_tc.train()
        x_tr = torch.randn(1, 4, 16, requires_grad=True)
        y_tr = c_mod(x_tr)
        (y_tr.sum() + mod_tc.aux_loss).backward()
        assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()
        mod_tc.eval()
        with torch.no_grad():
            y_ev = c_mod(torch.randn(1, 4, 16))
        assert torch.isfinite(y_ev).all()

    # 8. #1409 [P1] #1: `valid_frame_mask` excludes padded frames from `_pending_counts`, `_pending_frame_counts`,
    # `_pending_eligible_counts`, `route_bias` updates (`--router-wakeup`), AND dead-expert freezing!
    torch.manual_seed(1409)
    # 8a. VideoGroupedMoE with GMoE-FS (`M=4`, `R=2`, `B=1, T=8, N_frame=4`, ONLY frames 0..1 valid!)
    m_cnt_g = VideoGroupedMoE(
        16, 2, 8, 2, 8, shared_ffn=0, frame_subset_m=4, aux_coef_base=0.0, bias_mode="prop", bias_rate=0.01,
        frame_bias_rate=0.01, expert_backend="reference",
    )
    m_cnt_g.train()
    m_cnt_g.set_frame_context(num_frames=8, num_prefix=2)
    vfm_8 = torch.tensor([[True, True, False, False, False, False, False, False]], dtype=torch.bool)
    m_cnt_g.set_valid_frame_mask(vfm_8)
    x_8 = torch.randn(1, 2 + 8 * 4, 16)
    _ = m_cnt_g(x_8)
    # Valid tokens = R (2, since Frame 0 is valid!) + 2 valid frames * 4 = 10 tokens -> 10 * top_k(2) = 20 picks/group!
    assert m_cnt_g._pending_counts is not None
    assert m_cnt_g._pending_counts.sum(dim=-1).tolist() == [20, 20], f"Got {m_cnt_g._pending_counts.sum(dim=-1).tolist()}"
    # Valid frame subset picks = 2 valid frames * M(4) = 8 per group!
    assert m_cnt_g._pending_frame_counts is not None
    assert m_cnt_g._pending_frame_counts.sum(dim=-1).tolist() == [8, 8]
    # Valid eligible counts sum = (2 valid frames * 4 * M=4) + (R=2 * M=4) = 32 + 8 = 40 per group!
    assert m_cnt_g._pending_eligible_counts is not None
    assert m_cnt_g._pending_eligible_counts.sum(dim=-1).tolist() == [40, 40]
    m_cnt_g.set_valid_frame_mask(None)

    # 8b. VideoLatentMoE `--router-wakeup` `route_bias` on (2 valid + 6 padded) == unpadded 2-frame clip bit-exact!
    m_lat_pad = VideoLatentMoE(
        16, 8, 8, 2, 8, shared_ffn=0, aux_coef=0.0, bias_mode="prop", bias_rate=0.01, expert_backend="reference"
    )
    m_lat_clean = _copy.deepcopy(m_lat_pad)
    m_lat_pad.train()
    m_lat_clean.train()
    x_2f = torch.randn(1, 2, 2, 2, 16)
    x_8f = torch.cat([x_2f, torch.zeros(1, 6, 2, 2, 16)], dim=1)
    m_lat_clean.set_frame_context(num_frames=2, num_prefix=0)
    _ = m_lat_clean(x_2f)
    m_lat_clean.update_bias()
    m_lat_pad.set_frame_context(num_frames=8, num_prefix=0)
    m_lat_pad.set_valid_frame_mask(vfm_8)
    _ = m_lat_pad(x_8f)
    m_lat_pad.update_bias()
    assert torch.allclose(m_lat_pad.route_bias, m_lat_clean.route_bias, rtol=0.0, atol=1e-6), (
        f"#1409 [P1] #1 regression: padded frames corrupted route_bias! max_diff={(m_lat_pad.route_bias - m_lat_clean.route_bias).abs().max().item()}"
    )
    m_lat_pad.set_valid_frame_mask(None)

    # 9. #1423 [P1]: Masked-out invalid frames containing `NaN` MUST NOT leak `NaN` gradients into ANY parameter
    # (`router`, `down`, `up`, `proj`, `merge`, `experts.{w1,w2}`, `shared.{fc1,fc2}`) when loss sums valid frames!
    for mod_n9 in (
        VideoLatentMoE(
            16, 8, 8, 2, 8, shared_ffn=8, frame_subset_m=4, aux_coef=1e-2, router_zloss=1e-2, expert_backend="reference"
        ),
        VideoGroupedMoE(
            16, 2, 8, 2, 8, shared_ffn=8, frame_subset_m=4, aux_coef_base=1e-2, router_zloss=1e-2, expert_backend="reference"
        ),
    ):
        mod_n9.train()
        mod_n9.set_frame_context(num_frames=2, num_prefix=2)
        mod_n9.set_valid_frame_mask(torch.tensor([[False, True]], dtype=torch.bool))
        # B=1, R=2 + T=2 * N_frame=4 = 10 tokens; prefix [0:2] + Frame 0 [2:6] are INVALID (`NaN`), Frame 1 [6:10] valid!
        x_n9 = torch.randn(1, 10, 16)
        x_n9[:, :6] = float("nan")
        x_n9.requires_grad_(True)
        mod_n9.zero_grad(set_to_none=True)
        y_n9 = mod_n9(x_n9)
        assert torch.isfinite(y_n9[:, 6:]).all()
        (y_n9[:, 6:].sum() + mod_n9.aux_loss).backward()
        for pname, pval in mod_n9.named_parameters():
            assert pval.grad is not None and torch.isfinite(pval.grad).all(), (
                f"#1423 [P1] regression: {type(mod_n9).__name__}.{pname}.grad is non-finite on NaN masked frame!"
            )
        assert x_n9.grad is not None and torch.isfinite(x_n9.grad).all()
        mod_n9.set_valid_frame_mask(None)

    # 10. #1424: Manifest shard supplying BOTH `path` (physical `meta.json` w/ `split="test"`) AND inline `clips`
    # (omitting `split`) MUST still inspect physical `meta.json` and quarantine the non-train row!
    sh_dual = tmp_path / "sh_dual_split"
    sh_dual.mkdir()
    (sh_dual / "meta.json").write_text(
        _json.dumps(
            {
                "clips": [
                    {"clip_id": "c_phys_test", "dataset": "clean_ds", "video": "v0", "recording_key": "clean_ds:v0", "split": "test"},
                    {"clip_id": "c_phys_tr", "dataset": "clean_ds", "video": "v1", "recording_key": "clean_ds:v1", "split": "train"},
                ]
            }
        )
    )
    man_dual = tmp_path / "man_dual_split.json"
    man_dual.write_text(
        _json.dumps(
            {
                "cache_root": str(tmp_path),
                "shards": [
                    {
                        "path": "sh_dual_split",
                        "num_clips": 2,
                        "clips": [
                            {"clip_id": "c_phys_test", "dataset": "clean_ds", "video": "v0", "recording_key": "clean_ds:v0"},
                            {"clip_id": "c_phys_tr", "dataset": "clean_ds", "video": "v1", "recording_key": "clean_ds:v1"},
                        ],
                    }
                ],
            }
        )
    )
    ds_dual = _SplitDS()
    ds_dual.shards = [_NS(shard_dir=sh_dual)]
    ds_dual.clip_ids = ["c_phys_test", "c_phys_tr"]
    q_dual = quarantine_vos_train_dataset(ds_dual, manifest_path=man_dual, blocklist_path=cb_path, eval_blocklist_path=eb_path)
    assert q_dual["quarantined_clips"] == 1 and ds_dual.clip_ids == ["c_phys_tr"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for #1359 Triton/CG audit regressions")
def test_audit_1359_cuda_triton_regressions() -> None:
    """Live GB300 CUDA verification for `#1359` `[P0] #1, #4` & `[P1] #1, #2` (Triton + CUDAGraph)."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
        ReLU2RoutedExperts,
        expert_relu2_reference,
    )
    from gb300_frontier_archs.moe_video.expert_normuon import (
        BatchedExpertNorMuon,
        _expert_apply_contig_kernel,
        _expert_apply_trans_kernel,
    )
    from gb300_frontier_archs.moe_video.expert_normuon_wave2 import (
        _w2_normuon_apply_fused_contig_col_kernel,
        _w2_normuon_apply_fused_contig_row_kernel,
        _w2_normuon_apply_fused_trans_row_kernel,
    )

    dev = torch.device("cuda")
    torch.manual_seed(1359)

    # 1. [P0] #4: Triton eager + CUDAGraph replay MUST bump `pl.param._version` so BF16 eval cache refreshes!
    exp = ReLU2RoutedExperts(8, 32, 32, 32, backend="reference").to(dev)
    opt = BatchedExpertNorMuon(
        [exp.w1, exp.w2], lr=5e-2, momentum=0.9, wave2_mode="bmm", use_triton=True, use_cudagraph=True
    )
    x_ev = torch.randn(4, 32, device=dev, dtype=torch.bfloat16)
    idx_ev = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], device=dev, dtype=torch.int32)
    g_ev = torch.full((4, 2), 0.5, device=dev, dtype=torch.float32)

    exp.eval()
    with torch.no_grad():
        y0 = exp(x_ev, idx_ev, g_ev)
    assert exp._eval_bf16_cache is not None
    # #1392 [P2] #1 + [P0] #1: Reuse persistent `.grad` buffers across 4 steps so CG capture AND replay execute,
    # and assert exact +1 version bump per bank (not +E)!
    exp.w1.grad = torch.empty_like(exp.w1)
    exp.w2.grad = torch.empty_like(exp.w2)
    for step_i in range(4):
        v1_before, v2_before = int(exp.w1._version), int(exp.w2._version)
        exp.w1.grad.normal_()
        exp.w2.grad.normal_()
        opt.step()
        assert int(exp.w1._version) == v1_before + 1, f"Step {step_i}: expected w1._version +1, got +{int(exp.w1._version) - v1_before}!"
        assert int(exp.w2._version) == v2_before + 1, f"Step {step_i}: expected w2._version +1, got +{int(exp.w2._version) - v2_before}!"
        with torch.no_grad():
            y_cached = exp(x_ev, idx_ev, g_ev)
            y_live = expert_relu2_reference(x_ev, idx_ev, g_ev, exp.w1.to(torch.bfloat16), exp.w2.to(torch.bfloat16))
        assert torch.allclose(y_cached, y_live, rtol=1e-3, atol=1e-3), (
            f"Step {step_i}: stale BF16 eval cache served outdated weights!"
        )
    assert opt._cg_capture_count >= 1, "CUDA Graph capture was not exercised!"
    assert not torch.allclose(y_cached, y0, rtol=1e-2, atol=1e-2)

    # 2. [P1] #1 + #1392 [P1] #4a: All 5 Triton apply kernels (+ Wave-1 V-EMA) preserve BOTH `W[0]` AND `V_buf[0]` bit-for-bit when `l_sc[0] == 0.0` AND `U[0] = NaN`!
    sc_dev = torch.tensor([1e-2, 0.99, 1.0], device=dev, dtype=torch.float32)
    ls = torch.tensor([0.0, 1.0], device=dev, dtype=torch.float32)
    # Wave-2 contig_row (m=32, n=64, norm_row=True)
    w_cr = torch.ones((2, 32, 64), device=dev, dtype=torch.float32)
    u_cr = torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16)
    u_cr[0] = float("nan")
    v_cr = torch.ones((2, 32), device=dev, dtype=torch.float32)
    _w2_normuon_apply_fused_contig_row_kernel[(2,)](
        w_cr, u_cr, v_cr, ls, sc_dev, 32, 64, 1.0, 0.95, 1e-10,
        HAS_LOAD_SCALE=True, CAUTIOUS_WD=True, BLOCK_M=32, BLOCK_N=32, num_warps=4,
    )
    assert torch.equal(w_cr[0], torch.ones_like(w_cr[0])) and torch.isfinite(w_cr).all()
    assert torch.equal(v_cr[0], torch.ones_like(v_cr[0])) and torch.isfinite(v_cr).all()

    # Wave-2 contig_col (m=32, n=64, norm_row=False)
    w_cc = torch.ones((2, 32, 64), device=dev, dtype=torch.float32)
    u_cc = torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16)
    u_cc[0] = float("nan")
    v_cc = torch.ones((2, 64), device=dev, dtype=torch.float32)
    _w2_normuon_apply_fused_contig_col_kernel[(2,)](
        w_cc, u_cc, v_cc, ls, sc_dev, 32, 64, 1.0, 0.95, 1e-10,
        HAS_LOAD_SCALE=True, CAUTIOUS_WD=True, BLOCK_M=32, BLOCK_N=64, num_warps=4,
    )
    assert torch.equal(w_cc[0], torch.ones_like(w_cc[0])) and torch.isfinite(w_cc).all()
    assert torch.equal(v_cc[0], torch.ones_like(v_cc[0])) and torch.isfinite(v_cc).all()

    # Wave-2 trans_row (m=64, n=32, U is (2, 32, 64))
    w_tr = torch.ones((2, 64, 32), device=dev, dtype=torch.float32)
    u_tr = torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16)
    u_tr[0] = float("nan")
    v_tr = torch.ones((2, 64), device=dev, dtype=torch.float32)
    _w2_normuon_apply_fused_trans_row_kernel[(2,)](
        w_tr, u_tr, v_tr, ls, sc_dev, 64, 32, 1.0, 0.95, 1e-10,
        HAS_LOAD_SCALE=True, CAUTIOUS_WD=True, BLOCK_M=64, BLOCK_N=32, num_warps=4,
    )
    assert torch.equal(w_tr[0], torch.ones_like(w_tr[0])) and torch.isfinite(w_tr).all()
    assert torch.equal(v_tr[0], torch.ones_like(v_tr[0])) and torch.isfinite(v_tr).all()

    # Wave-1 V-EMA + contig & trans apply
    from gb300_frontier_archs.moe_video.expert_normuon import _expert_vema_scale_kernel

    vm_w1 = torch.ones((2, 32), device=dev, dtype=torch.float32)
    vm_w1[0] = float("nan")
    vb_w1 = torch.ones((2, 32), device=dev, dtype=torch.float32)
    s_w1c = torch.ones((2, 32), device=dev, dtype=torch.float32)
    _expert_vema_scale_kernel[(2,)](
        vm_w1, vb_w1, s_w1c, ls, sc_dev, 32, 0.95, 1e-10, HAS_LOAD_SCALE=True, BLOCK_V=64, num_warps=4,
    )
    assert torch.equal(vb_w1[0], torch.ones_like(vb_w1[0])) and torch.isfinite(vb_w1).all()

    w_w1c = torch.ones((2, 32, 64), device=dev, dtype=torch.float32)
    u_w1c = torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16)
    u_w1c[0] = float("nan")
    _expert_apply_contig_kernel[(2, 2)](
        w_w1c, u_w1c, s_w1c, ls, sc_dev, 32, 64, 32 * 64, 1.0,
        HAS_NORMUON=True, NORM_ROW=True, HAS_LOAD_SCALE=True, CAUTIOUS_WD=True, BLOCK=1024, num_warps=8,
    )
    assert torch.equal(w_w1c[0], torch.ones_like(w_w1c[0])) and torch.isfinite(w_w1c).all()

    w_w1t = torch.ones((2, 64, 32), device=dev, dtype=torch.float32)
    u_w1t = torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16)
    u_w1t[0] = float("nan")
    s_w1t = torch.ones((2, 64), device=dev, dtype=torch.float32)
    _expert_apply_trans_kernel[(1, 1, 2)](
        w_w1t, u_w1t, s_w1t, ls, sc_dev, 64, 32, 64 * 32, 1.0,
        HAS_NORMUON=True, NORM_ROW=True, HAS_LOAD_SCALE=True, CAUTIOUS_WD=True, BLOCK_M=64, BLOCK_N=64, num_warps=8,
    )
    assert torch.equal(w_w1t[0], torch.ones_like(w_w1t[0])) and torch.isfinite(w_w1t).all()

    # 3. [P1] #2 + #1392 [P1] #4b: Wave-1 & Wave-2 Triton Pass-1 match FP64 oracle on `G = 3.4e38` (incl. NESTEROV=False, M_BF16=False)!
    for w2_mode in ("off", "bmm"):
        for shape in ((2, 32, 64), (2, 64, 32)):
            for m_dt in (torch.float32, torch.bfloat16):
                for nest in (True, False):
                    p_huge = nn.Parameter(torch.randn(shape, device=dev, dtype=torch.float32) * 0.01)
                    p_huge_ref = nn.Parameter(p_huge.detach().clone())
                    o_huge = BatchedExpertNorMuon(
                        [p_huge], lr=1e-3, momentum=0.95, nesterov=nest, momentum_dtype=m_dt,
                        wave2_mode=w2_mode, use_triton=True, use_cudagraph=False,
                    )
                    o_ref = BatchedExpertNorMuon(
                        [p_huge_ref], lr=1e-3, momentum=0.95, nesterov=nest, momentum_dtype=m_dt,
                        wave2_mode="off", use_triton=False, use_cudagraph=False,
                    )
                    for _ in range(2):
                        g_h = torch.full_like(p_huge, 3.4e38)
                        p_huge.grad = g_h
                        p_huge_ref.grad = g_h.clone()
                        o_huge.step()
                        o_ref.step()
                        assert torch.isfinite(p_huge.data).all(), (
                            f"[P1] #2 regression: NaN/Inf on 3.4e38 grad (w2={w2_mode}, shape={shape}, m_dt={m_dt}, nest={nest})"
                        )
                        assert torch.allclose(p_huge.data, p_huge_ref.data, rtol=1e-2, atol=1e-4), (
                            f"#1392 [P1] #4b mismatch vs FP64 oracle (w2={w2_mode}, shape={shape}, m_dt={m_dt}, nest={nest})"
                        )

    # 4. [P0] #1: `expert_relu2_reference` inside a real CUDA Graph capture matches eager non-zero output!
    x_cg = torch.randn(4, 16, device=dev, dtype=torch.float32)
    idx_cg = torch.tensor([[0, 2], [1, 4], [2, 3], [0, 1]], device=dev, dtype=torch.int32)
    g_cg = torch.rand(4, 2, device=dev, dtype=torch.float32)
    w1_cg = torch.randn(4, 16, 16, device=dev, dtype=torch.float32)
    w2_cg = torch.randn(4, 16, 16, device=dev, dtype=torch.float32)
    y_cg_ref = expert_relu2_reference(x_cg, idx_cg, g_cg, w1_cg, w2_cg, num_real_experts=4)
    assert float(y_cg_ref.abs().max().item()) > 1e-2
    y_cg_out = torch.empty_like(y_cg_ref)
    # Warmup + capture + replay
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        _ = expert_relu2_reference(x_cg, idx_cg, g_cg, w1_cg, w2_cg, num_real_experts=4)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            y_cg_out.copy_(expert_relu2_reference(x_cg, idx_cg, g_cg, w1_cg, w2_cg, num_real_experts=4))
        cg.replay()
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    torch.cuda.synchronize(dev)
    assert torch.allclose(y_cg_out, y_cg_ref, rtol=1e-4, atol=1e-5)


