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
    VIDEO_MOE_ARMS,
    VideoGroupedMoE,
    VideoLatentMoE,
    VideoMoEArmSpec,
    collect_moe_aux_loss,
    collect_moe_routing_stats,
    compute_fg_vs_bg_zero_expert_stats,
    expert_relu2_reference,
    patch_corrgdn2_with_moe_ffn,
    resolve_video_moe_arm,
    set_a3_eval_mode,
    update_all_moe_biases,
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
    # Expert 0 had grad=0 & m=0 -> u=0 -> under cautious_wd, eff_wd=1.0 -> strictly unchanged!
    assert float((p.data[0] - w0[0]).abs().max().item()) == 0.0
    # Expert 1 had count=0 -> load_scale=0 -> eff_lr=0 (only possible CWD); let's check step norm < active experts
    delta_1 = float((p.data[1] - w0[1]).norm().item())
    delta_2 = float((p.data[2] - w0[2]).norm().item())
    delta_3 = float((p.data[3] - w0[3]).norm().item())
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

    # Save & reload opt1 state into fresh opt3 on cloned weights
    p3 = nn.Parameter(p1.data.clone())
    opt3 = BatchedExpertNorMuon([p3], lr=2e-3, momentum_dtype=torch.bfloat16, use_triton=False, use_cudagraph=False)
    opt3.load_state_dict(opt1.state_dict())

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
    finally:
        _en._COMPILED_EXPERT_NORMUON_KERNELS.clear()
        _en._COMPILED_EXPERT_NORMUON_KERNELS.update(orig)


def test_stage2_train_runner_api_signatures_cpu() -> None:
    """Regression for #851 [P0] #2: verify every external API called in `run_stage2_svos_train` matches signature."""
    import inspect
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
    from second_opt.vos.train_vos import VOSLoss
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.transfer_ablations.dual_val import CachedVOSValSplit, evaluate_full_dual_val
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale

    # FusedGPUZClip + attach_clip_scale_to_optimizer + clip() on CPU
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8)
    zclip = FusedGPUZClip("cpu", zmax=2.5, max_norm=1.0, apply_scale=False, use_triton=False)
    opt = BatchedExpertNorMuon([nn.Parameter(torch.randn(2, 4, 4))], use_triton=False, use_cudagraph=False)
    attach_clip_scale_to_optimizer(opt, zclip)
    _ = zclip.clip([p])

    # VOSLossGen9V2(VOSLoss(...)) returns 2-tuple (loss, metrics)
    crit = VOSLossGen9V2(VOSLoss(loss_version="v2"), device="cpu")
    logits = torch.randn(1, 2, 1, 16, 16)
    targets = (torch.rand(1, 2, 1, 16, 16) > 0.5).float()
    loss_val, metrics = crit(logits, targets)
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
    inspect.signature(evaluate_full_dual_val).bind(
        object(), criterion=crit, primary_split=None, custom_split=None, device="cpu"
    )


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
