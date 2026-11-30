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

import math
from pathlib import Path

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

    # 1. VideoMoEArmSpec preserves legacy positional fields (new affine + bias_mode fields appended at END!)
    field_names = [f.name for f in dataclasses.fields(VideoMoEArmSpec)]
    assert field_names[-3:] == ["latent_norm_affine", "norm_affine", "bias_mode"]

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






