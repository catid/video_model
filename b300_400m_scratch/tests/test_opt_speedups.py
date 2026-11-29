"""Comprehensive GPU + CPU verification tests for B300 optimizer, sharding, EMA, SWA, and ZClip speedups."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import (
    MockCollectiveAllGather,
    SplitPhaseShardingPlan,
    build_sharding_plan,
)
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers import (
    CompositeMatrixOptimizer,
    _is_mlp_matrix_spec,
    _is_normuon_matrix_spec,
    enable_optimizer_speedups,
)
from second_opt.optimizers.common import CautiousAdamW
from second_opt.optimizers.it_cancels import (
    batched_cholesky_inv_refresh,
    schur_chol_inv_static_ws,
)
from second_opt.optimizers.muon import NorMuonOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import create_optimizer, set_lr_scale
from second_opt.vos.ema_clip import (
    FusedGPUZClip,
    ShardedPowerModelEMA,
    attach_clip_scale_to_optimizer,
    edm2_sigma_to_gamma,
    mock_all_gather_models_fp32,
    parse_swa_tail_fracs,
)


class _ToyVOSModel(nn.Module):
    """Minimal model with attn (square), MLP (wide/tall), 4D convs (incl. corr_enc), and 1D norms."""

    def __init__(self, d: int = 128, d_ff: int = 256, n_layers: int = 4) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=True)
        self.dec_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.dec_conv2 = nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False)
        self.corr_enc = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.ModuleDict(
                {
                    "wq": nn.Linear(d, d, bias=False),
                    "wk": nn.Linear(d, d, bias=False),
                    "wv": nn.Linear(d, d, bias=False),
                    "wo": nn.Linear(d, d, bias=False),
                    "w1": nn.Linear(d, d_ff, bias=False),
                    "w2": nn.Linear(d_ff, d, bias=False),
                }
            )
            self.blocks.append(blk)
        self.invalidate_calls: int = 0

    def invalidate_eval_filter_cache(self) -> int:
        self.invalidate_calls += 1
        return self.invalidate_calls


def _partition_toy_model(model: _ToyVOSModel) -> ParameterPartition:
    matrix_params: list[MatrixParamSpec] = []
    embedding_params: list[tuple[str, nn.Parameter]] = []
    norm_params: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            parts = name.split(".")
            layer_idx = int(parts[1])
            role = parts[2]
            matrix_params.append(
                MatrixParamSpec(
                    name=name,
                    param=p,
                    layer_idx=layer_idx,
                    role=role,
                )
            )
        elif p.ndim <= 1 or "norm" in name:
            norm_params.append((name, p))
        else:
            embedding_params.append((name, p))
    return ParameterPartition(
        matrix_params=matrix_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
    )


def _reference_zclip_step(
    grads: list[torch.Tensor],
    state: dict[str, Any],
    *,
    zmax: float = 2.5,
    alpha: float = 0.97,
    max_norm: float = 5.0,
    min_norm: float = 0.5,
    warmup_steps: int = 20,
) -> tuple[float, float]:
    per = [g.float().norm() for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(per))
    state["step"] += 1
    st = state["step"]
    is_nf = not bool(torch.isfinite(total_norm).item())
    log_gn = torch.log(total_norm.clamp_min(1e-8))
    warmup_clip = min(max_norm, 2.5)
    if st == 1:
        mu_new = log_gn
        var_new = state["var"]
        dyn_clip = torch.full((), warmup_clip, device=total_norm.device, dtype=torch.float32)
    elif st <= warmup_steps:
        dyn_clip = torch.full((), warmup_clip, device=total_norm.device, dtype=torch.float32)
        diff = log_gn - state["mu"]
        mu_new = state["mu"] + (1.0 - alpha) * diff
        var_new = alpha * state["var"] + (1.0 - alpha) * diff * diff
    else:
        std = torch.sqrt(state["var"].clamp_min(1e-6))
        dyn_clip = torch.exp(state["mu"] + zmax * std).clamp(min=min_norm, max=max_norm)
        capped = torch.minimum(log_gn, torch.log(dyn_clip.clamp_min(1e-8)))
        diff = capped - state["mu"]
        mu_new = state["mu"] + (1.0 - alpha) * diff
        var_new = alpha * state["var"] + (1.0 - alpha) * diff * diff
    scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
    if is_nf:
        scale_val = 0.0
    else:
        state["mu"] = mu_new
        state["var"] = var_new
        scale_val = float(scale.item())
    return float(total_norm.item()), scale_val


# =============================================================================
# 1. ShardedPowerModelEMA + Late-Tail SWA_85/90/95 Tests
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sharded_ema_and_late_tail_swa_parity_and_channels_last() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    # Put 4D convs into channels_last to verify flat-contiguous stride preservation!
    model.dec_conv1.weight.data = model.dec_conv1.weight.data.to(memory_format=torch.channels_last)
    model.corr_enc.weight.data = model.corr_enc.weight.data.to(memory_format=torch.channels_last)

    sigmas = [0.025, 0.060, 0.105]
    tail_fracs = parse_swa_tail_fracs("0.05,0.10,0.15")
    assert tail_fracs == (0.05, 0.10, 0.15)

    ema = ShardedPowerModelEMA(
        model,
        sigmas,
        update_every=4,
        shard_ema=False,
        swa_tail_fracs=tail_fracs,
        swa_update_every=1,
    )
    assert ema.swa_keys == ["swa_85", "swa_90", "swa_95"]
    assert ema.active_swa_keys == []
    assert ema.eval_keys == sigmas

    # Exact PyTorch references
    params = list(model.parameters())
    ref_edm2 = {s: [p.detach().clone() for p in params] for s in sigmas}
    ref_swa_sums: dict[str, list[torch.Tensor] | None] = {k: None for k in ema.swa_keys}
    ref_swa_cnt: dict[str, int] = {k: 0 for k in ema.swa_keys}
    starts = {"swa_85": 0.85, "swa_90": 0.90, "swa_95": 0.95}
    gammas = {s: edm2_sigma_to_gamma(s) for s in sigmas}

    total_steps = 40
    for step in range(1, total_steps + 1):
        progress = float(step) / float(total_steps)
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p) * 0.05)

        ran = ema.update(step, progress=progress)
        edm2_due = (step % 4) == 0
        swa_due = any(progress >= sf for sf in starts.values())
        assert ran == (edm2_due or swa_due)

        if edm2_due:
            for s in sigmas:
                beta = 0.0 if step <= 4 else (1.0 - 4.0 / float(step)) ** (gammas[s] + 1.0)
                w = 1.0 - beta
                for rs, p in zip(ref_edm2[s], params):
                    if w >= 1.0 - 1e-12:
                        rs.copy_(p)
                    else:
                        rs.lerp_(p, w)

        for k, sf in starts.items():
            if progress >= sf:
                ref_swa_cnt[k] += 1
                if ref_swa_sums[k] is None:
                    ref_swa_sums[k] = [p.detach().clone() for p in params]
                else:
                    for acc, p in zip(ref_swa_sums[k], params):  # type: ignore[arg-type]
                        acc.add_(p)

        if progress < 0.85:
            assert ema.active_swa_keys == []
        elif progress < 0.90:
            assert ema.active_swa_keys == ["swa_85"]
        elif progress < 0.95:
            assert ema.active_swa_keys == ["swa_85", "swa_90"]
        else:
            assert ema.active_swa_keys == ["swa_85", "swa_90", "swa_95"]

    assert ema.eval_keys == [0.025, 0.060, 0.105, "swa_85", "swa_90", "swa_95"]

    # Check bit-level parity of all 3 EDM2 + all 3 Late-Tail SWA shadows!
    for s in sigmas:
        for got, exp in zip(ema.shadows[s], ref_edm2[s]):
            assert got.stride() == exp.stride()
            assert torch.max(torch.abs(got - exp)).item() < 1e-5

    for k in ema.swa_keys:
        assert ema.swa_counts[k] == ref_swa_cnt[k]
        assert ref_swa_sums[k] is not None
        for got, acc in zip(ema.swa_shadows[k], ref_swa_sums[k]):
            exp = acc / float(ref_swa_cnt[k])
            assert torch.max(torch.abs(got - exp)).item() < 1e-5

    # Verify swap_in works for BOTH float sigma and "swa_95" and auto-invalidates cache!
    orig_w = model.blocks[0]["wq"].weight.detach().clone()
    calls_before = model.invalidate_calls
    with ema.swap_in("swa_95"):
        assert model.invalidate_calls == calls_before + 1
        swapped = model.blocks[0]["wq"].weight.detach().clone()
        assert not torch.equal(swapped, orig_w)
    assert model.invalidate_calls == calls_before + 2
    assert torch.equal(model.blocks[0]["wq"].weight, orig_w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sharded_ema_4rank_zero1_reconstruction_and_vram_savings() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    world_size = 4
    base_model = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    models = [copy.deepcopy(base_model) for _ in range(world_size)]
    plans = [
        build_sharding_plan(_partition_toy_model(m).matrix_params, rank=r, world_size=world_size)
        for r, m in enumerate(models)
    ]

    def _mock_gather(_sharding: Any) -> None:
        mock_all_gather_models_fp32(list(zip(models, plans)))

    emas = [
        ShardedPowerModelEMA(
            m,
            [0.025, 0.060, 0.105],
            update_every=2,
            sharding=pl,
            shard_ema=True,
            swa_tail_fracs=(0.05, 0.15),
            swa_update_every=1,
            all_gather_fn=_mock_gather,
        )
        for m, pl in zip(models, plans)
    ]
    ref_ema = ShardedPowerModelEMA(
        base_model,
        [0.025, 0.060, 0.105],
        update_every=2,
        shard_ema=False,
        swa_tail_fracs=(0.05, 0.15),
        swa_update_every=1,
    )

    # Confirm sharded shadow parameter count is strictly smaller than full replicated EMA
    sharded_elems = sum(t.numel() for t in emas[0].shadows[0.025])
    full_elems = sum(t.numel() for t in ref_ema.shadows[0.025])
    assert sharded_elems < full_elems * 0.55

    # Confirm ema_prox safety helper
    assert emas[0].is_ema_prox_safe_for_overlap(0.0) is True
    assert emas[0].is_ema_prox_safe_for_overlap(0.02) is False

    for step in range(1, 13):
        progress = step / 12.0
        deltas = [torch.randn_like(p) * 0.03 for p in base_model.parameters()]
        with torch.no_grad():
            for p, d in zip(base_model.parameters(), deltas):
                p.add_(d)
            for m in models:
                for p, d in zip(m.parameters(), deltas):
                    p.add_(d)
        ref_ema.update(step, progress=progress)
        for e in emas:
            e.update(step, progress=progress)

    # Swap in both an EDM2 sigma AND "swa_95" across all 4 ranks via FP32 mock all_gather
    for key in (0.060, "swa_85", "swa_95"):
        with ref_ema.swap_in(key):
            expected = [p.detach().clone() for p in base_model.parameters()]
        # Enter all 4 ranks' swap_in context (mock_all_gather copies each rank's owned into all)
        ctxs = [e.swap_in(key) for e in emas]
        for c in ctxs:
            c.__enter__()
        # Trigger final gather once all 4 ranks have copied their local shadows in
        _mock_gather(plans[0])
        try:
            for r, m in enumerate(models):
                for p, exp in zip(m.parameters(), expected):
                    assert torch.max(torch.abs(p - exp)).item() < 1e-5, f"rank {r} key {key}"
        finally:
            for c in ctxs:
                c.__exit__(None, None, None)


# =============================================================================
# 2. FusedGPUZClip + Native Pass-1 Register Fusion Across All Optimizers
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_zclip_parity_and_ring_stress_with_nonfinite_guard() -> None:
    torch.manual_seed(11)
    device = torch.device("cuda")
    params = [
        nn.Parameter(torch.randn(128, 256, device=device)),
        nn.Parameter(torch.randn(64, 64, 3, 3, device=device).to(memory_format=torch.channels_last)),
        nn.Parameter(torch.randn(128, device=device)),
    ]
    zc = FusedGPUZClip(device, zmax=2.5, alpha=0.97, max_norm=5.0, warmup_steps=5, apply_scale=False)
    ref_state = {
        "step": 0,
        "mu": torch.zeros((), device=device),
        "var": torch.full((), 0.25, device=device),
    }

    # Run 75 steps (> 64-slot ring wrap!) with fresh grad allocations each step
    for step in range(1, 76):
        scale_g = 0.05 if step % 7 != 0 else 2.0  # trigger both unclipped & clipped steps
        for p in params:
            g = torch.randn_like(p) * scale_g
            if step == 33:
                g[(0,) * g.ndim] = float("inf")
            elif step == 51:
                g[(0,) * g.ndim] = float("nan")
            p.grad = g

        tot, cs = zc.compute_clip_scale(params)
        if step == 1:
            # Verify unindexed torch.device("cuda") still hits the fast Triton path (not other_grads)!
            assert zc._total_blocks > 0, "FusedGPUZClip missed Triton fast path on torch.device('cuda')!"
            assert zc._fast_all_ptrs is not None, "FusedGPUZClip fell back to other_grads!"
        exp_norm, exp_scale = _reference_zclip_step(
            [p.grad for p in params if p.grad is not None], ref_state, warmup_steps=5
        )
        if step in (33, 51):
            assert float(cs.item()) == 0.0
        else:
            assert abs(float(tot.item()) - exp_norm) < 1e-3 * max(1.0, exp_norm)
            assert abs(float(cs.item()) - exp_scale) < 1e-4

        for p in params:
            p.grad = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pass1_fused_clip_scale_parity_all_optimizers_and_nonfinite_zero() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    m_ref = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    m_fused = copy.deepcopy(m_ref)

    part_ref = _partition_toy_model(m_ref)
    part_fused = _partition_toy_model(m_fused)

    opt_kw = dict(
        aux_opt_mode="cautious_adamw",
        aux_conv_normuon=True,
        aux_corr_lr_scale=1.5,
        mlp_ns_mode="polar_express",
        mlp_ns_steps=6,
        mlp_ns_precond="aol",
        nesterov_alpha=0.5,
        use_cudagraph=True,
        mlp_use_cudagraph=True,
    )
    opt_ref = create_optimizer(
        "hyb_norokls_normuon_v3",
        part_ref,
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )
    opt_fused = create_optimizer(
        "hyb_norokls_normuon_v3",
        part_fused,
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )

    zc_fused = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    attached = attach_clip_scale_to_optimizer(opt_fused, zc_fused)
    assert attached is True
    assert zc_fused.apply_scale is False

    # Run 6 steps: normal, clipped, CUDAGraph capture & replay, cosine LR change, and clip_scale==0.0 w/ inf!
    for step in range(1, 7):
        lr_sc = 1.0 - 0.1 * (step - 1)
        set_lr_scale(opt_ref, lr_sc)
        set_lr_scale(opt_fused, lr_sc)

        mult = 0.05 if step in (1, 3) else 0.8
        for p_r, p_f in zip(m_ref.parameters(), m_fused.parameters()):
            g = torch.randn_like(p_r) * mult
            if step == 5:
                # Non-finite spike! Fused path MUST zero grads cleanly via clip_scale == 0.0 without NaN!
                g_inf = g.clone()
                g_inf.view(-1)[0] = float("inf")
                p_f.grad = g_inf
                p_r.grad = torch.zeros_like(g)
            else:
                p_f.grad = g.clone()
                p_r.grad = g.clone()

        zc_fused.clip(m_fused.parameters())
        sc_val = float(zc_fused.clip_scale.item())
        if step == 5:
            assert sc_val == 0.0
        else:
            for p_r in m_ref.parameters():
                assert p_r.grad is not None
                p_r.grad.mul_(sc_val)

        opt_ref.step()
        opt_fused.step()

        for (name, p_r), (_, p_f) in zip(m_ref.named_parameters(), m_fused.named_parameters()):
            assert torch.isfinite(p_f).all(), f"Non-finite param {name} at step {step}"
            diff = float(torch.max(torch.abs(p_r - p_f)).item())
            assert diff < 2e-4, f"Mismatch on {name} at step {step}: max_diff={diff}"

        opt_ref.zero_grad(set_to_none=True)
        opt_fused.zero_grad(set_to_none=True)


def test_attach_clip_scale_safe_fallback_for_plain_adamw() -> None:
    p = nn.Parameter(torch.randn(8, 8))
    opt = torch.optim.AdamW([p], lr=1e-3)
    zc = FusedGPUZClip(torch.device("cpu"), apply_scale=False)
    attached = attach_clip_scale_to_optimizer(opt, zc)
    assert attached is False
    assert zc.apply_scale is True


# =============================================================================
# 3. Unified Multi-Group Super-Bucket + Canonical CG (Zero Ptr Recapture!)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unified_multigroup_superbucket_parity_and_zero_ptr_recapture() -> None:
    torch.manual_seed(99)
    device = torch.device("cuda")
    shapes_g0 = [(64, 64, 3, 3), (96, 64, 3, 3)]
    shapes_g1 = [(64, 64, 3, 3), (128, 64, 3, 3)]

    p0_u = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes_g0]
    p1_u = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes_g1]
    p0_ref = [nn.Parameter(p.detach().clone()) for p in p0_u]
    p1_ref = [nn.Parameter(p.detach().clone()) for p in p1_u]

    opt_u = NorMuonOptimizer(
        [
            {"params": p0_u, "lr": 1.0e-3, "base_lr": 1.0e-3, "weight_decay": 0.04},
            {"params": p1_u, "lr": 1.5e-3, "base_lr": 1.5e-3, "weight_decay": 0.02},
        ],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=True,
        profile_timings=False,
    )
    opt_r0 = NorMuonOptimizer(
        [{"params": p0_ref, "lr": 1.0e-3, "base_lr": 1.0e-3, "weight_decay": 0.04}],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=False,
        profile_timings=False,
    )
    opt_r1 = NorMuonOptimizer(
        [{"params": p1_ref, "lr": 1.5e-3, "base_lr": 1.5e-3, "weight_decay": 0.02}],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=False,
        profile_timings=False,
    )

    # Reallocate fresh grad tensors every step (zero_grad(set_to_none=True))!
    for step in range(1, 10):
        sc = 1.0 - 0.08 * (step - 1)
        opt_u.param_groups[0]["lr"] = 1.0e-3 * sc
        opt_u.param_groups[1]["lr"] = 1.5e-3 * sc
        opt_r0.param_groups[0]["lr"] = 1.0e-3 * sc
        opt_r1.param_groups[0]["lr"] = 1.5e-3 * sc

        for pu, pr in zip(p0_u + p1_u, p0_ref + p1_ref):
            g = torch.randn_like(pu) * 0.1
            pu.grad = g.clone()
            pr.grad = g.clone()

        opt_u.step()
        opt_r0.step()
        opt_r1.step()

        opt_u.zero_grad(set_to_none=True)
        opt_r0.zero_grad(set_to_none=True)
        opt_r1.zero_grad(set_to_none=True)

    # Verify Trap #4 fixed: captured ONCE despite changing grad pointers every step!
    uplan = opt_u._group_plans[-1]
    assert uplan.is_unified_multigroup is True
    assert uplan.cg_graph is not None
    assert uplan.cg_capture_count == 1

    for idx, (pu, pr) in enumerate(zip(p0_u + p1_u, p0_ref + p1_ref)):
        diff = float(torch.max(torch.abs(pu - pr)).item())
        assert diff < 5e-4, f"Param {idx} diverged in BF16 NS: {diff}"

    # Also verify exact FP32 NS (< 1e-5) to confirm bit-exact multi-group LR/WD math!
    p0_f = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes_g0]
    p1_f = [nn.Parameter(torch.randn(*s, device=device)) for s in shapes_g1]
    p0_fr = [nn.Parameter(p.detach().clone()) for p in p0_f]
    p1_fr = [nn.Parameter(p.detach().clone()) for p in p1_f]
    opt_uf = NorMuonOptimizer(
        [
            {"params": p0_f, "lr": 1.0e-3, "base_lr": 1.0e-3, "weight_decay": 0.04},
            {"params": p1_f, "lr": 1.5e-3, "base_lr": 1.5e-3, "weight_decay": 0.02},
        ],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=True,
        use_bf16_ns=False,
        profile_timings=False,
    )
    opt_rf0 = NorMuonOptimizer(
        [{"params": p0_fr, "lr": 1.0e-3, "base_lr": 1.0e-3, "weight_decay": 0.04}],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=False,
        use_bf16_ns=False,
        profile_timings=False,
    )
    opt_rf1 = NorMuonOptimizer(
        [{"params": p1_fr, "lr": 1.5e-3, "base_lr": 1.5e-3, "weight_decay": 0.02}],
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        max_padded_buckets=4,
        use_cudagraph=False,
        use_bf16_ns=False,
        profile_timings=False,
    )
    for step in range(1, 6):
        sc = 1.0 - 0.1 * (step - 1)
        opt_uf.param_groups[0]["lr"] = 1.0e-3 * sc
        opt_uf.param_groups[1]["lr"] = 1.5e-3 * sc
        opt_rf0.param_groups[0]["lr"] = 1.0e-3 * sc
        opt_rf1.param_groups[0]["lr"] = 1.5e-3 * sc
        for pu, pr in zip(p0_f + p1_f, p0_fr + p1_fr):
            g = torch.randn_like(pu) * 0.1
            pu.grad = g.clone()
            pr.grad = g.clone()
        opt_uf.step()
        opt_rf0.step()
        opt_rf1.step()
    for idx, (pu, pr) in enumerate(zip(p0_f + p1_f, p0_fr + p1_fr)):
        diff = float(torch.max(torch.abs(pu - pr)).item())
        assert diff < 1e-5, f"Param {idx} diverged in FP32 NS: {diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_canonical_normuon_cudagraph_zero_alloc_vmean_parity() -> None:
    torch.manual_seed(55)
    device = torch.device("cuda")
    p_cg = [
        nn.Parameter(torch.randn(128, 384, device=device)),
        nn.Parameter(torch.randn(384, 128, device=device)),
        nn.Parameter(torch.randn(128, 384, device=device)),
    ]
    p_eager = [nn.Parameter(p.detach().clone()) for p in p_cg]

    opt_cg = NorMuonOptimizer(
        p_cg,
        lr=1e-3,
        weight_decay=0.03,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_cudagraph=True,
        profile_timings=True,
    )
    opt_eager = NorMuonOptimizer(
        p_eager,
        lr=1e-3,
        weight_decay=0.03,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_cudagraph=False,
        profile_timings=False,
    )

    side = torch.cuda.Stream(device=device)
    for step in range(1, 8):
        for a, b in zip(p_cg, p_eager):
            g = torch.randn_like(a) * 0.1
            a.grad = g.clone()
            b.grad = g.clone()
        with torch.cuda.stream(side):
            opt_cg.step()
        torch.cuda.current_stream(device).wait_stream(side)
        opt_eager.step()
        opt_cg.zero_grad(set_to_none=True)
        opt_eager.zero_grad(set_to_none=True)

    plan = opt_cg._group_plans[0]
    assert plan.cg_phase_graphs is not None
    assert plan.cg_capture_count == 1
    for a, b in zip(p_cg, p_eager):
        assert float(torch.max(torch.abs(a - b)).item()) < 5e-5


# =============================================================================
# 4. Schur min_block=512 Static WS & OKLS on_precision_switch
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_schur_chol_inv_min_block_512_accuracy() -> None:
    from second_opt.optimizers.it_cancels import no_tf32

    torch.manual_seed(3)
    device = torch.device("cuda")
    for r in (1024, 2048):
        B = 4 if r == 1024 else 2
        with no_tf32():
            A = torch.randn((B, r, r), device=device, dtype=torch.float32) / math.sqrt(r)
            S = torch.bmm(A, A.mT)
            S = 0.5 * (S + S.mT)
            S.diagonal(dim1=-2, dim2=-1).add_(0.05)

            P512, info512 = schur_chol_inv_static_ws(S, min_block=512)
            assert int(info512.abs().sum().item()) == 0
            P_ref = batched_cholesky_inv_refresh(S, min_block=256)
            rel_err = float(torch.linalg.norm(P512 - P_ref) / torch.linalg.norm(P_ref))
            assert rel_err < 5e-5, f"r={r} rel_err={rel_err}"
            eye = torch.eye(r, device=device).unsqueeze(0).expand(B, r, r)
            whitened = torch.bmm(torch.bmm(P512, S), P512.mT)
            assert float(torch.max(torch.abs(whitened - eye)).item()) < 5e-4


# =============================================================================
# 5. Split-Phase Dual-Stream + Pipelined BF16 AllGather + Transient FP32 Sync
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_4rank_split_phase_dual_stream_pipelined_bf16_and_transient_fp32_sync() -> None:
    torch.manual_seed(77)
    device = torch.device("cuda")
    world_size = 4
    base_model = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    models = [copy.deepcopy(base_model) for _ in range(world_size)]
    mock_ag = MockCollectiveAllGather(world_size)

    opts = []
    shardings: list[SplitPhaseShardingPlan] = []
    emas = []
    zclips = []

    for r, m in enumerate(models):
        part = _partition_toy_model(m)
        base_sharding = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        # Multi-threaded 1-process mock shares 1 CUDA context (global capture mode forbids concurrent
        # CUDA ops from other threads during capture); full triple-CG capture is verified in the
        # dedicated single-context test right below.
        use_cg = False
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            part,
            sharding=base_sharding,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=dict(
                aux_opt_mode="cautious_adamw",
                aux_conv_normuon=True,
                aux_corr_lr_scale=1.5,
                mlp_ns_mode="polar_express",
                mlp_ns_steps=6,
                mlp_ns_precond="aol",
                nesterov_alpha=0.5,
                use_cudagraph=use_cg,
                mlp_use_cudagraph=use_cg,
                aux_conv_use_cudagraph=use_cg,
            ),
        )
        split_sh = enable_optimizer_speedups(
            opt,
            base_sharding,
            enable_mlp_cudagraph=use_cg,
            enable_dual_stream=True,
            enable_bf16_pipelined_sync=True,
            schur_min_block=512,
            all_gather_op=mock_ag.make_rank_op(r),
        )
        assert isinstance(split_sh, SplitPhaseShardingPlan)
        assert split_sh.has_split is True

        ema = ShardedPowerModelEMA(
            m,
            [0.025, 0.060, 0.105],
            update_every=2,
            sharding=split_sh,
            shard_ema=True,
            swa_tail_fracs=(0.05, 0.15),
            swa_update_every=1,
        )
        zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
        assert attach_clip_scale_to_optimizer(opt, zc) is True

        opts.append(opt)
        shardings.append(split_sh)
        emas.append(ema)
        zclips.append(zc)

    # Run 6 steps concurrently across all 4 ranks (real multi-threaded collective semantics!)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        for step in range(1, 7):
            progress = 0.70 + 0.05 * step  # 0.75, 0.80, 0.85, 0.90, 0.95, 1.00
            if step == 4:
                for opt in opts:
                    assert opt.on_precision_switch() > 0

            # Identical grads on all 4 ranks (post-DDP allreduce)
            shared_grads = [torch.randn_like(p) * 0.1 for p in models[0].parameters()]
            for m, zc in zip(models, zclips):
                for p, g in zip(m.parameters(), shared_grads):
                    p.grad = g.clone()
                zc.clip(m.parameters())

            def _run_rank_step(r_idx: int) -> dict[str, float]:
                res_fn = opts[r_idx].step_async(
                    ema=emas[r_idx],
                    ema_step=step,
                    ema_progress=progress,
                    ema_prox_gamma=0.0,
                )
                torch.cuda.synchronize()
                return res_fn()

            t_dicts = list(pool.map(_run_rank_step, range(world_size)))
            for r, t_dict in enumerate(t_dicts):
                assert "ema_ms" in t_dict
                mat_opt = opts[r].matrix_opt
                assert isinstance(mat_opt, CompositeMatrixOptimizer)
                assert mat_opt.mlp_opt._sendbuf_packed_this_step is True  # type: ignore[union-attr]
                assert mat_opt.attn_opt._sendbuf_packed_this_step is True  # type: ignore[union-attr]

            for opt in opts:
                opt.zero_grad(set_to_none=True)

        # Verify BF16 collective ran 2 phases per step (6 steps * 2 phases = 12 collectives!)
        assert mock_ag.call_count == 12

        # Verify owned weights are FP32 and remote weights match owner's BF16-rounded weight bit-exact!
        for r_owner in range(world_size):
            for spec in shardings[r_owner].owned_specs:
                owner_bf16 = spec.param.data.to(torch.bfloat16).to(torch.float32)
                for r_other in range(world_size):
                    if r_other == r_owner:
                        continue
                    other_p = dict(models[r_other].named_parameters())[spec.name]
                    assert torch.equal(other_p.data, owner_bf16), (
                        f"Rank {r_other} remote {spec.name} did not match owner {r_owner} BF16!"
                    )

        # Verify Trap #2 FIXED: FP32 sync inside swap_in does NOT retain permanent FP32 buffers!
        prev_calls = mock_ag.call_count

        def _run_rank_fp32_sync(r_idx: int) -> None:
            shardings[r_idx].sync_parameters(comm_dtype=torch.float32)

        list(pool.map(_run_rank_fp32_sync, range(world_size)))
        torch.cuda.synchronize()
        assert mock_ag.call_count == prev_calls + 2

        # All 4 ranks now match bit-exact in FP32, and ZERO FP32 plans were permanently cached!
        for r_owner in range(world_size):
            for spec in shardings[r_owner].owned_specs:
                for r_other in range(world_size):
                    other_p = dict(models[r_other].named_parameters())[spec.name]
                    assert torch.equal(other_p.data, spec.param.data)
        for sh in shardings:
            assert set(sh._bf16_phase_plans.keys()).issubset({"mlp", "attn", "full"})
            for pl in sh._bf16_phase_plans.values():
                if pl is not None:
                    assert pl.comm_dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dual_stream_split_phase_triple_cudagraph_end_to_end() -> None:
    """Verify full triple CUDAGraph (MLP side-stream + OKLS main-stream + unified aux-conv)
    together with fused BF16 send_buf, Pass-1 clip_scale, on_precision_switch, and ShardedEMA."""
    torch.manual_seed(101)
    device = torch.device("cuda")
    model = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    part = _partition_toy_model(model)
    base_sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=2)

    # Single-rank mock collective (copies rank 0 send_buf into recv_buf[:chunk])
    ag_calls = [0]

    def _single_rank_ag(recv_buf: torch.Tensor, send_buf: torch.Tensor, _g: Any, _async: bool) -> Any:
        ag_calls[0] += 1
        chunk = send_buf.numel()
        recv_buf[:chunk].copy_(send_buf)
        recv_buf[chunk : 2 * chunk].copy_(send_buf)

        class _W:
            def wait(self) -> None:
                pass

        return _W()

    opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        part,
        sharding=base_sharding,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs=dict(
            aux_opt_mode="cautious_adamw",
            aux_conv_normuon=True,
            aux_corr_lr_scale=1.5,
            mlp_ns_mode="polar_express",
            mlp_ns_steps=6,
            mlp_ns_precond="aol",
            nesterov_alpha=0.5,
            use_cudagraph=True,
            mlp_use_cudagraph=True,
            aux_conv_use_cudagraph=True,
        ),
    )
    split_sh = enable_optimizer_speedups(
        opt,
        base_sharding,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        enable_bf16_pipelined_sync=True,
        all_gather_op=_single_rank_ag,
    )
    assert isinstance(split_sh, SplitPhaseShardingPlan) and split_sh.has_split
    assert opt.matrix_opt.attn_opt.schur_min_block == 256

    ema = ShardedPowerModelEMA(
        model,
        [0.025, 0.060, 0.105],
        update_every=2,
        sharding=split_sh,
        shard_ema=True,
        swa_tail_fracs=(0.05, 0.10, 0.15),
        swa_update_every=1,
    )
    zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    assert attach_clip_scale_to_optimizer(opt, zc) is True

    for step in range(1, 8):
        if step == 5:
            assert opt.on_precision_switch() > 0
        for p in model.parameters():
            p.grad = torch.randn_like(p) * 0.1
        zc.clip(model.parameters())
        res = opt.step_async(ema=ema, ema_step=step, ema_progress=0.70 + 0.04 * step)
        torch.cuda.synchronize()
        timings = res()
        assert "ema_ms" in timings
        assert opt.matrix_opt.mlp_opt._sendbuf_packed_this_step is True
        assert opt.matrix_opt.attn_opt._sendbuf_packed_this_step is True
        opt.zero_grad(set_to_none=True)

    # Confirm all 4 CUDAGraphs captured cleanly on their respective streams + W3-1b 3-phase sync!
    assert split_sh.has_aux_conv is True
    assert opt.matrix_opt.mlp_opt._group_plans[0].cg_capture_count == 1
    assert opt.matrix_opt.attn_opt._group_plans[0].steady_graphs is not None
    aux_cadamw = opt.aux_opt.sub_optimizers[0]
    aux_conv = opt.aux_opt.sub_optimizers[1]
    assert aux_cadamw._fast_plan is not None
    assert aux_cadamw._fast_plan.cg_capture_count == 1
    aux_conv_plan = next(iter(aux_conv._group_plans.values()))
    assert aux_conv_plan.cg_graph is not None
    assert aux_conv_plan.cg_capture_count == 1
    # 7 steps * 3 phases (#1 aux_conv -> #2 mlp -> #3 attn) = 21 collectives!
    assert ag_calls[0] == 21
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_split_phase_routing_v1_v2_and_standalone() -> None:
    model = _ToyVOSModel(d=64, d_ff=128, n_layers=4)
    part = _partition_toy_model(model)
    base = build_sharding_plan(part.matrix_params, rank=0, world_size=2)

    # Standalone NorMuon -> has_split=False (uses "full" phase cleanly!)
    opt_solo = create_optimizer(
        "normuon_v3",
        part,
        sharding=base,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={},
    )
    sp_solo = SplitPhaseShardingPlan.from_optimizer(base, opt_solo)
    assert sp_solo.has_split is False

    # v1 routing (_is_mlp_matrix_spec) vs v3 routing (_is_normuon_matrix_spec)
    opt_v1 = create_optimizer(
        "hyb_norokls_normuon",
        part,
        sharding=base,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={},
    )
    assert opt_v1.matrix_opt.route_fn is _is_mlp_matrix_spec
    sp_v1 = SplitPhaseShardingPlan.from_optimizer(base, opt_v1)
    assert sp_v1.has_split is True

    opt_v3 = create_optimizer(
        "hyb_norokls_normuon_v3",
        part,
        sharding=base,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={},
    )
    assert opt_v3.matrix_opt.route_fn is _is_normuon_matrix_spec
    sp_v3 = SplitPhaseShardingPlan.from_optimizer(base, opt_v3)
    assert sp_v3.has_split is True


# =============================================================================
# 6. Gen 6E S6 Wave-2 Parity, CUDAGraph & GDN2-M3 Routing Tests
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave2_flat_cadamw_1cg_parity_dynamic_grads_and_nonfinite_clip() -> None:
    from second_opt.optimizers.common import CautiousAdamW

    torch.manual_seed(77)
    device = torch.device("cuda")

    def _make_groups():
        p_norm = nn.Parameter(torch.randn(128, device=device))
        p_gate = nn.Parameter(torch.randn(64, 128, device=device))
        p_lrsc = nn.Parameter(torch.randn(32, 64, device=device))
        p_emb = nn.Parameter(torch.randn(96, 128, device=device))
        p_conv = nn.Parameter(
            torch.randn(32, 16, 3, 3, device=device).to(memory_format=torch.channels_last)
        )
        p_bias = nn.Parameter(torch.randn(32, device=device))
        groups = [
            {"params": [p_norm, p_gate], "lr": 1.0e-3, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
            {"params": [p_lrsc], "lr": 5.0e-4, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
            {"params": [p_emb, p_conv, p_bias], "lr": 1.0e-3, "weight_decay": 0.02, "cautious": True, "cautious_wd": True},
        ]
        return groups, [p_norm, p_gate, p_lrsc, p_emb, p_conv, p_bias]

    g_ref, ps_ref = _make_groups()
    g_fast, ps_fast = _make_groups()
    for pr, pf in zip(ps_ref, ps_fast):
        pf.data.copy_(pr.data)

    opt_ref = CautiousAdamW(g_ref, lr=1.0e-3, betas=(0.9, 0.95), eps=1e-8, use_triton=False, use_cudagraph=False)
    opt_fast = CautiousAdamW(g_fast, lr=1.0e-3, betas=(0.9, 0.95), eps=1e-8, use_triton=True, use_cudagraph=True)
    assert opt_fast._supports_native_clip_scale is True

    # Partial grad=None on Step 0 must NOT prematurely create optimizer state for missing params
    ps_fast[0].grad = torch.randn_like(ps_fast[0]) * 0.01
    opt_fast.step()
    assert len(opt_fast.state[ps_fast[1]]) == 0
    opt_fast.zero_grad(set_to_none=True)
    # Reset ps_fast[0] & state for clean parity run
    ps_fast[0].data.copy_(ps_ref[0].data)
    opt_fast.state.clear()
    opt_fast._fast_plan = None

    cs_buf = torch.ones((), device=device, dtype=torch.float32)
    opt_fast.set_fused_clip_scale(cs_buf)
    opt_ref.set_fused_clip_scale(cs_buf)

    for step in range(1, 9):
        lr_mult = 1.0 - 0.08 * (step - 1)
        for gr, gf, base_lr in zip(opt_ref.param_groups, opt_fast.param_groups, (1e-3, 5e-4, 1e-3)):
            gr["lr"] = base_lr * lr_mult
            gf["lr"] = base_lr * lr_mult

        if step == 6:
            cs_buf.fill_(0.0)
        elif step % 2 == 0:
            cs_buf.fill_(0.42)
        else:
            cs_buf.fill_(1.0)

        for pr, pf in zip(ps_ref, ps_fast):
            g = torch.randn_like(pr) * 0.25
            if step == 6:
                g_bad = g.clone()
                g_bad[(0,) * g_bad.ndim] = float("nan") if pr.ndim == 1 else float("inf")
                pf.grad = g_bad
                pr.grad = g_bad.clone()
            else:
                pf.grad = g.clone()
                pr.grad = g.clone()

        opt_ref.step()
        opt_fast.step()
        for idx, (pr, pf) in enumerate(zip(ps_ref, ps_fast)):
            assert torch.isfinite(pf).all(), f"Non-finite param {idx} at step {step}"
            diff = float(torch.max(torch.abs(pr - pf)).item())
            assert diff < 1e-6, f"CautiousAdamW 1-CG mismatch on param {idx} step {step}: {diff}"

        opt_ref.zero_grad(set_to_none=True)
        opt_fast.zero_grad(set_to_none=True)

    assert opt_fast._fast_plan is not None
    assert opt_fast._fast_plan.cg_capture_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave2_muon_triton_aol_and_fast_bmm_parity() -> None:
    from second_opt.optimizers.muon import NorMuonOptimizer

    torch.manual_seed(88)
    device = torch.device("cuda")

    # 1. Canonical buckets (mlp-style AOL + PE-6 + CG)
    ps_ref = [nn.Parameter(torch.randn(256, 512, device=device)) for _ in range(3)]
    ps_fast = [nn.Parameter(p.detach().clone()) for p in ps_ref]
    opt_ref = NorMuonOptimizer(
        ps_ref,
        lr=1e-3,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_cudagraph=False,
        fast_ns=False,
    )
    opt_fast = NorMuonOptimizer(
        ps_fast,
        lr=1e-3,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_cudagraph=True,
        fast_ns=True,
    )
    for step in range(1, 5):
        for pr, pf in zip(ps_ref, ps_fast):
            g = torch.randn_like(pr) * 0.1
            pr.grad = g.clone()
            pf.grad = g.clone()
        opt_ref.step()
        opt_fast.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_fast.zero_grad(set_to_none=True)

    assert opt_fast._group_plans[0].cg_capture_count == 1
    for idx, (pr, pf) in enumerate(zip(ps_ref, ps_fast)):
        cos = float(torch.nn.functional.cosine_similarity(pr.flatten(), pf.flatten(), dim=0).item())
        assert cos >= 0.9999, f"Canonical fast_ns cos mismatch on p{idx}: {cos}"

    # 2. Zero-padded multi-group super-bucket (aux_conv-style heterogeneous 4D/2D + AOL + PE-6 + CG)
    sb_ref = [
        nn.Parameter(torch.randn(128, 64, 3, 3, device=device).to(memory_format=torch.channels_last)),
        nn.Parameter(torch.randn(96, 64, 3, 3, device=device)),
        nn.Parameter(torch.randn(192, 128, device=device)),
    ]
    sb_fast = [nn.Parameter(p.detach().clone()) for p in sb_ref]
    g_ref = [
        {"params": sb_ref[:2], "lr": 1e-3, "weight_decay": 0.03},
        {"params": sb_ref[2:], "lr": 1.5e-3, "weight_decay": 0.03},
    ]
    g_fast = [
        {"params": sb_fast[:2], "lr": 1e-3, "weight_decay": 0.03},
        {"params": sb_fast[2:], "lr": 1.5e-3, "weight_decay": 0.03},
    ]
    sopt_ref = NorMuonOptimizer(
        g_ref,
        lr=1e-3,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        max_padded_buckets=2,
        use_cudagraph=False,
        fast_ns=False,
    )
    sopt_fast = NorMuonOptimizer(
        g_fast,
        lr=1e-3,
        ns_mode="polar_express",
        ns_steps=6,
        ns_precond="aol",
        max_padded_buckets=2,
        use_cudagraph=True,
        fast_ns=True,
    )
    for _ in range(4):
        for pr, pf in zip(sb_ref, sb_fast):
            g = torch.randn_like(pr) * 0.1
            pr.grad = g.clone()
            pf.grad = g.clone()
        sopt_ref.step()
        sopt_fast.step()
        sopt_ref.zero_grad(set_to_none=True)
        sopt_fast.zero_grad(set_to_none=True)

    assert sopt_fast._group_plans[-1].cg_capture_count == 1
    for idx, (pr, pf) in enumerate(zip(sb_ref, sb_fast)):
        cos = float(torch.nn.functional.cosine_similarity(pr.flatten(), pf.flatten(), dim=0).item())
        assert cos >= 0.9999, f"Super-bucket fast_ns cos mismatch on p{idx}: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave2_okls_tf32_wy_ubuf_syrk_and_schur256_parity() -> None:
    from second_opt.optimizers.common import no_tf32
    from second_opt.optimizers.it_cancels import (
        batched_cholesky_inv_rankk_update_,
        schur_chol_inv_static_ws,
    )
    from second_opt.optimizers.okls import OKLSOptimizer

    torch.manual_seed(99)
    device = torch.device("cuda")

    # 1. TF32 rank-k WY parity vs exact IEEE WY (< 5e-4 rel err)
    M, q, r, k = 4, 4, 256, 8
    A = torch.randn(M, r, r, device=device) / math.sqrt(r)
    S = A @ A.mT + 0.25 * torch.eye(r, device=device)
    shifts = torch.tensor([0.05, 0.2, 0.8, 2.5], device=device)
    with no_tf32():
        G = S.unsqueeze(1) + shifts.view(1, q, 1, 1) * torch.eye(r, device=device)
        L = torch.linalg.cholesky(G)
        P_base = torch.linalg.solve_triangular(
            L, torch.eye(r, device=device).expand_as(L), upper=False
        ).tril_().contiguous()

    P_ieee = P_base.clone()
    P_tf32 = P_base.clone()
    P_bf_ieee = torch.empty_like(P_base, dtype=torch.bfloat16)
    P_bf_tf32 = torch.empty_like(P_base, dtype=torch.bfloat16)
    Z = torch.randn(M, r, k, device=device) * 0.15
    batched_cholesky_inv_rankk_update_(P_ieee, Z, out_bf16=P_bf_ieee, use_tf32_wy=False)
    batched_cholesky_inv_rankk_update_(P_tf32, Z, out_bf16=P_bf_tf32, use_tf32_wy=True)
    rel_err = float((P_tf32 - P_ieee).norm().item() / P_ieee.norm().item())
    # TF32 10-bit mantissa (~9.8e-4 ULP), ~10x tighter than downstream BF16 P_bf16
    assert rel_err < 1.5e-3, f"TF32 WY rel err too large: {rel_err}"

    # 2. Block-Schur min_block=256 strictly under no_tf32()
    r_big = 1024
    B_big = torch.randn(4, r_big, r_big, device=device) / math.sqrt(r_big)
    G_big = B_big @ B_big.mT + 0.1 * torch.eye(r_big, device=device)
    with no_tf32():
        P_256, info = schur_chol_inv_static_ws(G_big, min_block=256)
        assert int(info.max().item()) == 0
        eye = torch.eye(r_big, device=device).expand(4, r_big, r_big)
        resid = float((P_256 @ G_big @ P_256.mT - eye).norm().item() / eye.norm().item())
        assert resid < 2e-3, f"Schur-256 residual too large: {resid}"

    # 3a. Isolated dead-U_buf cuBLAS SYRK+EMA exactness (fast_wy_tf32=False -> < 1e-5 exact covariance match!)
    ps_syrk_ref = [nn.Parameter(torch.randn(256, 256, device=device)) for _ in range(4)]
    ps_syrk_fast = [nn.Parameter(p.detach().clone()) for p in ps_syrk_ref]
    common_kw = dict(
        lr=1e-2,
        beta1=0.9,
        beta2=0.95,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_bf16_apply=True,
        normuon_norm=True,
        cautious_wd=True,
        nesterov_alpha=0.5,
        use_cudagraph=True,
    )
    opt_s_ref = OKLSOptimizer(
        ps_syrk_ref, schur_min_block=512, fast_wy_tf32=False, fast_syrk_cublas=False, **common_kw
    )
    opt_s_fast = OKLSOptimizer(
        ps_syrk_fast, schur_min_block=256, fast_wy_tf32=False, fast_syrk_cublas=True, **common_kw
    )
    for _ in range(4):
        for pr, pf in zip(ps_syrk_ref, ps_syrk_fast):
            g = torch.randn_like(pr) * 0.05
            pr.grad = g.clone()
            pf.grad = g.clone()
        opt_s_ref.step()
        opt_s_fast.step()
        opt_s_ref.zero_grad(set_to_none=True)
        opt_s_fast.zero_grad(set_to_none=True)
    db_sr = opt_s_ref._group_plans[0].dim_buckets[0]
    db_sf = opt_s_fast._group_plans[0].dim_buckets[0]
    s_rel_iso = float((db_sf.S - db_sr.S).norm().item() / db_sr.S.norm().item())
    assert s_rel_iso < 1e-5, f"Isolated U_buf cuBLAS SYRK mismatch: {s_rel_iso}"

    # 3b. Combined Wave-2 OKLS (dead U_buf cuBLAS SYRK + TF32 WY + Schur-256 + CG)
    ps_ref = [nn.Parameter(torch.randn(256, 256, device=device)) for _ in range(4)]
    ps_fast = [nn.Parameter(p.detach().clone()) for p in ps_ref]
    opt_ref = OKLSOptimizer(
        ps_ref, schur_min_block=512, fast_wy_tf32=False, fast_syrk_cublas=False, **common_kw
    )
    opt_fast = OKLSOptimizer(
        ps_fast, schur_min_block=256, fast_wy_tf32=True, fast_syrk_cublas=True, **common_kw
    )
    assert opt_fast.schur_min_block == 256
    assert opt_fast._supports_native_clip_scale is True

    for _ in range(6):
        for pr, pf in zip(ps_ref, ps_fast):
            g = torch.randn_like(pr) * 0.05
            pr.grad = g.clone()
            pf.grad = g.clone()
        opt_ref.step()
        opt_fast.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_fast.zero_grad(set_to_none=True)

    assert opt_fast._group_plans[0].steady_graphs is not None
    for idx, (pr, pf) in enumerate(zip(ps_ref, ps_fast)):
        diff = float(torch.max(torch.abs(pr - pf)).item())
        cos = float(torch.nn.functional.cosine_similarity(pr.flatten(), pf.flatten(), dim=0).item())
        assert diff < 2e-3 and cos >= 0.9999, f"OKLS Wave-2 param mismatch on p{idx}: diff={diff}, cos={cos}"
    db_r = opt_ref._group_plans[0].dim_buckets[0]
    db_f = opt_fast._group_plans[0].dim_buckets[0]
    s_rel = float((db_f.S - db_r.S).norm().item() / db_r.S.norm().item())
    assert s_rel < 1e-3, f"OKLS Wave-2 combined covariance mismatch: {s_rel}"


def test_gdn2_m3_no_wd_and_lr_scale_aux_routing() -> None:
    from second_opt.optimizers.common import (
        build_aux_param_groups,
        build_hybrid_matrix_optimizer,
        _is_aux_conv_normuon_eligible,
    )

    # Test ALL 9 GDN2/M3 dynamic gate/M3 projections (both tagged & untagged!)
    p_conv_ok = nn.Parameter(torch.randn(128, 128, 3, 3))
    p_embed_ok = nn.Parameter(torch.randn(64, 64))
    p_gate_up = nn.Parameter(torch.randn(128, 128))
    p_gate_down = nn.Parameter(torch.randn(128, 128))
    p_sal = nn.Parameter(torch.randn(64, 128))
    p_vis = nn.Parameter(torch.randn(64, 128))
    p_tau = nn.Parameter(torch.randn(16, 128))
    p_tau._no_weight_decay = True  # type: ignore[attr-defined]
    p_tau._lr_scale = 0.5  # type: ignore[attr-defined]
    p_theta = nn.Parameter(torch.randn(64, 128))
    p_theta._no_weight_decay = True  # type: ignore[attr-defined]
    p_theta._lr_scale = 0.5  # type: ignore[attr-defined]
    p_mimo = nn.Parameter(torch.randn(16, 128))
    p_mimo_mix = nn.Parameter(torch.randn(16, 128))
    p_mimo_v = nn.Parameter(torch.randn(16, 128))
    p_custom_nowd = nn.Parameter(torch.randn(128, 128))
    p_custom_nowd._no_weight_decay = True  # type: ignore[attr-defined]

    emb_named = [
        ("decoder.fuse_conv.weight", p_conv_ok),
        ("stem.rgb_proj.weight", p_embed_ok),
        # Deliberately pass untagged GDN2/M3 gates in embedding_params to verify name-based protection!
        ("blocks.1.mixer.gate_up.weight", p_gate_up),
        ("blocks.1.mixer.gate_down.weight", p_gate_down),
        ("blocks.1.mixer.salience_proj.weight", p_sal),
        ("blocks.1.mixer.vis_proj.weight", p_vis),
        ("blocks.1.mixer.tau_proj.weight", p_tau),
        ("blocks.1.mixer.theta_proj.0.weight", p_theta),
        ("blocks.1.mixer.mimo_proj.weight", p_mimo),
        ("blocks.1.mixer.mimo_mix_proj.weight", p_mimo_mix),
        ("blocks.1.mixer.mimo_v_scale", p_mimo_v),
        ("blocks.1.mixer.custom_tagged.weight", p_custom_nowd),
    ]
    part = ParameterPartition(matrix_params=[], embedding_params=emb_named, norm_params=[])

    # None of the 9 GDN2/M3 gates or _no_weight_decay params may promote to aux_conv_normuon!
    assert _is_aux_conv_normuon_eligible("decoder.fuse_conv.weight", p_conv_ok) is True
    for nm, prm in emb_named[2:]:
        assert _is_aux_conv_normuon_eligible(nm, prm) is False, f"{nm} must not promote to aux_conv_normuon"

    groups = build_aux_param_groups(part, lr=1.2e-3, embed_weight_decay=0.02)
    param_to_grp = {id(p): g for g in groups for p in g["params"]}
    assert param_to_grp[id(p_embed_ok)]["weight_decay"] == pytest.approx(0.02)
    for prm in (p_gate_up, p_gate_down, p_sal, p_vis, p_mimo, p_mimo_mix, p_mimo_v, p_custom_nowd):
        g = param_to_grp[id(prm)]
        assert g["weight_decay"] == 0.0
        assert g["lr"] == pytest.approx(1.2e-3)
        assert g["group_name"] == "aux_norms"
    for prm in (p_tau, p_theta):
        g = param_to_grp[id(prm)]
        assert g["weight_decay"] == 0.0
        assert g["lr"] == pytest.approx(0.6e-3)
        assert g["group_name"] == "aux_lr_scaled"

    # Also verify full build_hybrid_matrix_optimizer sets cautious=False, cautious_wd=False on them!
    hyb = build_hybrid_matrix_optimizer(
        matrix_opt=None,
        partition=part,
        sharding=None,
        aux_lr=1.2e-3,
        embed_weight_decay=0.02,
        aux_opt_mode="cautious_adamw",
        aux_conv_normuon=True,
    )
    cadamw = hyb.aux_opt.sub_optimizers[0]
    c_map = {id(p): g for g in cadamw.param_groups for p in g["params"]}
    assert c_map[id(p_embed_ok)]["cautious"] is True
    for prm in (p_gate_up, p_gate_down, p_sal, p_vis, p_tau, p_theta, p_mimo, p_mimo_mix, p_mimo_v, p_custom_nowd):
        assert c_map[id(prm)]["weight_decay"] == 0.0
        assert c_map[id(prm)]["cautious"] is False
        assert c_map[id(prm)]["cautious_wd"] is False


# =============================================================================
# 7. Gen 6E Wave-3 (`W3-1a` Dual-Slot 1-CG, `W3-1b` Concurrent Sharded Aux, `W3-4` Overlap)
# =============================================================================


class _ToyRichAuxVOSModel(nn.Module):
    """VOS-like model with >=8 eligible 4D convs (incl. channels_last + corr_enc) + runnable stem->trunk."""

    def __init__(self, d: int = 128, d_ff: int = 256, n_layers: int = 4) -> None:
        super().__init__()
        self.stem_in = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=True)
        self.stem_c1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.stem_c2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.stem_c3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.corr_enc1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.corr_enc2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.corr_to_trunk = nn.Linear(64, d, bias=False)
        self.dec_c1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.dec_c2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.dec_c3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.ModuleDict(
                {
                    "wq": nn.Linear(d, d, bias=False),
                    "wk": nn.Linear(d, d, bias=False),
                    "wv": nn.Linear(d, d, bias=False),
                    "wo": nn.Linear(d, d, bias=False),
                    "w1": nn.Linear(d, d_ff, bias=False),
                    "w2": nn.Linear(d_ff, d, bias=False),
                }
            )
            self.blocks.append(blk)
        self.head = nn.Linear(d, 4, bias=True)
        self._pre_trunk_wait_fn: Any = None
        self.pre_trunk_wait_calls: int = 0

    def set_pre_trunk_wait_fn(self, fn: Any) -> None:
        self._pre_trunk_wait_fn = fn

    def forward(self, x: torch.Tensor, *, extra_stem_iters: int = 1) -> torch.Tensor:
        # Phase A: aux-only stem + corr_enc (touches ZERO trunk matrix weights!)
        h = torch.relu(self.stem_in(x))
        for _ in range(extra_stem_iters):
            h = h + 0.1 * torch.relu(self.stem_c1(h))
            h = h + 0.1 * torch.relu(self.stem_c2(h))
            h = h + 0.1 * torch.relu(self.stem_c3(h))
        c = torch.relu(self.corr_enc2(torch.relu(self.corr_enc1(h))))
        d_feat = torch.relu(self.dec_c3(torch.relu(self.dec_c2(torch.relu(self.dec_c1(c))))))
        tokens = d_feat.flatten(2).transpose(1, 2)  # (B, H*W, 64)
        z = self.norm1(self.corr_to_trunk(tokens))

        # Exact pre-trunk boundary (mirrors CorrHyena4DV2/V3 before blocks[0]!)
        if self._pre_trunk_wait_fn is not None:
            self.pre_trunk_wait_calls += 1
            self._pre_trunk_wait_fn()

        # Phase B: trunk blocks (touches Tier-1 attn/MLP matrices!)
        for blk in self.blocks:
            q = blk["wq"](z)
            k = blk["wk"](z)
            v = blk["wv"](z)
            z = z + 0.1 * blk["wo"](torch.tanh(q + k) * v)
            z = z + 0.1 * blk["w2"](torch.relu(blk["w1"](z)))
        return self.head(z)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_1a_dual_slot_1cg_no_thrash_and_okls_ingraph_grad_gather() -> None:
    torch.manual_seed(301)
    device = torch.device("cuda")
    m_ref = _ToyVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    m_tog = copy.deepcopy(m_ref)

    opt_kw = dict(
        aux_opt_mode="cautious_adamw",
        aux_conv_normuon=True,
        aux_corr_lr_scale=1.5,
        mlp_ns_mode="polar_express",
        mlp_ns_steps=6,
        mlp_ns_precond="aol",
        nesterov_alpha=0.5,
        use_cudagraph=True,
        mlp_use_cudagraph=True,
        aux_conv_use_cudagraph=True,
        aux_use_cudagraph=True,
        profile_timings=True,
    )
    opt_ref = create_optimizer(
        "hyb_norokls_normuon_v3",
        _partition_toy_model(m_ref),
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )
    opt_tog = create_optimizer(
        "hyb_norokls_normuon_v3",
        _partition_toy_model(m_tog),
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )
    enable_optimizer_speedups(opt_ref, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
    enable_optimizer_speedups(opt_tog, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)

    zc_ref = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    zc_tog = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    assert attach_clip_scale_to_optimizer(opt_ref, zc_ref) is True
    assert attach_clip_scale_to_optimizer(opt_tog, zc_tog) is True

    # Toggle set_profile_timings(step % 3 == 0) across 15 steps with fresh grad allocations!
    for step in range(1, 16):
        is_log = (step % 3 == 0)
        opt_tog.set_profile_timings(is_log)
        lr_sc = 1.0 - 0.03 * (step - 1)
        set_lr_scale(opt_ref, lr_sc)
        set_lr_scale(opt_tog, lr_sc)

        for pr, pt in zip(m_ref.parameters(), m_tog.parameters()):
            g = torch.randn_like(pr) * (0.2 if step % 4 else 0.9)
            pr.grad = g.clone()
            pt.grad = g.clone()

        zc_ref.clip(m_ref.parameters())
        # Copy exact clip_scale bits so FusedGPUZClip atomic_add ULP doesn't mask dual-slot 0.0 exactness!
        zc_tog._clip_scale_buf.copy_(zc_ref.clip_scale)
        res_r = opt_ref.step_async()
        res_t = opt_tog.step_async()
        torch.cuda.synchronize()
        _ = res_r()
        t_tog = res_t()
        if is_log and step >= 3:
            assert t_tog["stats_ms"] > 0.0 and t_tog["decomp_ms"] > 0.0 and t_tog["apply_ms"] > 0.0
        elif not is_log and step >= 3:
            assert t_tog["stats_ms"] == 0.0 and t_tog["decomp_ms"] == 0.0 and t_tog["apply_ms"] == 0.0

        opt_ref.zero_grad(set_to_none=True)
        opt_tog.zero_grad(set_to_none=True)

    # Zero graph thrashing: each slot captured EXACTLY ONCE across 15 toggled steps!
    mlp_plan = opt_tog.matrix_opt.mlp_opt._group_plans[0]
    attn_plan = opt_tog.matrix_opt.attn_opt._group_plans[0]
    assert mlp_plan.cg_graph is not None and mlp_plan.cg_phase_graphs is not None
    assert mlp_plan.cg_mono_capture_count == 1
    assert mlp_plan.cg_phase_capture_count == 1
    assert mlp_plan.cg_capture_count == 2
    assert attn_plan.steady_mono_graph is not None and attn_plan.steady_graphs is not None
    assert attn_plan.steady_mono_capture_count == 1
    assert attn_plan.steady_phase_capture_count == 1

    # Bit-exact parity on trunk (mlp + attn) toggled dual-slot 1-CG vs always-profiled 3-phase CG!
    # (aux_conv super-bucket uses FP32 atomic_add NormSq + BF16 NS -> ~1e-5 ULP; trunk is 0.0 exact!)
    for (name, pr), (_, pt) in zip(m_ref.named_parameters(), m_tog.named_parameters()):
        diff = float(torch.max(torch.abs(pr - pt)).item())
        if name.startswith("blocks."):
            assert diff < 1e-6, f"W3-1a trunk dual-slot mismatch on {name}: {diff}"
        else:
            assert diff < 5e-5, f"W3-1a aux mismatch on {name}: {diff}"

    # Also verify OKLS in-graph grad gather WITHOUT clip_scale (_okls_stack_copy_kernel)
    ps_a = [nn.Parameter(torch.randn(128, 128, device=device)) for _ in range(3)]
    ps_b = [nn.Parameter(p.detach().clone()) for p in ps_a]
    ok_a = OKLSOptimizer(
        ps_a,
        lr=1e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_cudagraph=True,
        profile_timings=True,
    )
    ok_b = OKLSOptimizer(
        ps_b,
        lr=1e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_cudagraph=True,
        profile_timings=False,
    )
    for step in range(1, 8):
        ok_b.set_profile_timings(step % 3 == 0)
        for pa, pb in zip(ps_a, ps_b):
            g = torch.randn_like(pa) * 0.1
            pa.grad = g.clone()
            pb.grad = g.clone()
        ok_a.step()
        ok_b.step()
        ok_a.zero_grad(set_to_none=True)
        ok_b.zero_grad(set_to_none=True)

    pb_plan = ok_b._group_plans[0]
    assert pb_plan.steady_mono_capture_count == 1 and pb_plan.steady_phase_capture_count == 1
    for idx, (pa, pb) in enumerate(zip(ps_a, ps_b)):
        assert float(torch.max(torch.abs(pa - pb)).item()) < 1e-6, f"No-clip OKLS mismatch p{idx}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_1b_concurrent_cadamw_and_sharded_aux_conv_4rank_parity() -> None:
    from concurrent.futures import ThreadPoolExecutor

    torch.manual_seed(302)
    device = torch.device("cuda")
    world_size = 4
    base_model = _ToyRichAuxVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    # Put 4D convs into channels_last to verify channels_last-safe Triton BF16 & FP32 sync!
    for mod in (base_model.stem_c1, base_model.corr_enc1, base_model.dec_c1, base_model.dec_c2):
        mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)

    models = [copy.deepcopy(base_model) for _ in range(world_size)]
    ref_model = copy.deepcopy(base_model)
    mock_ag = MockCollectiveAllGather(world_size)

    opt_kw = dict(
        aux_opt_mode="cautious_adamw",
        aux_conv_normuon=True,
        aux_corr_lr_scale=1.5,
        mlp_ns_mode="polar_express",
        mlp_ns_steps=6,
        mlp_ns_precond="aol",
        nesterov_alpha=0.5,
        # Single-context 4-thread mock forbids concurrent global graph capture across threads
        use_cudagraph=False,
        mlp_use_cudagraph=False,
        aux_conv_use_cudagraph=False,
        aux_use_cudagraph=False,
        shard_aux_conv=True,
    )

    ref_opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        _partition_toy_model(ref_model),
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )
    ref_ema = ShardedPowerModelEMA(
        ref_model, [0.025, 0.060], update_every=2, shard_ema=False, swa_tail_fracs=(0.15,)
    )
    ref_zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    assert attach_clip_scale_to_optimizer(ref_opt, ref_zc) is True

    opts = []
    shardings: list[SplitPhaseShardingPlan] = []
    emas = []
    zclips = []
    for r, m in enumerate(models):
        part = _partition_toy_model(m)
        base_sh = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            part,
            sharding=base_sh,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=opt_kw,
        )
        split_sh = enable_optimizer_speedups(
            opt,
            base_sh,
            enable_mlp_cudagraph=False,
            enable_dual_stream=True,
            enable_bf16_pipelined_sync=True,
            schur_min_block=256,
            all_gather_op=mock_ag.make_rank_op(r),
        )
        assert isinstance(split_sh, SplitPhaseShardingPlan)
        assert split_sh.has_split is True
        assert split_sh.has_aux_conv is True
        assert len(split_sh.aux_conv_owned_param_ids) < len(split_sh.aux_conv_all_param_ids)

        ema = ShardedPowerModelEMA(
            m,
            [0.025, 0.060],
            update_every=2,
            sharding=split_sh,
            shard_ema=True,
            swa_tail_fracs=(0.15,),
            swa_update_every=1,
        )
        zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
        assert attach_clip_scale_to_optimizer(opt, zc) is True
        opts.append(opt)
        shardings.append(split_sh)
        emas.append(ema)
        zclips.append(zc)

    # Confirm ShardedPowerModelEMA sharded aux_conv shadows too!
    sharded_ema_elems = sum(t.numel() for t in emas[0].shadows[0.025])
    ref_ema_elems = sum(t.numel() for t in ref_ema.shadows[0.025])
    assert sharded_ema_elems < ref_ema_elems * 0.45

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        for step in range(1, 7):
            progress = 0.70 + 0.05 * step
            if step == 4:
                ref_opt.on_precision_switch()
                for opt in opts:
                    opt.on_precision_switch()

            shared_grads = [torch.randn_like(p) * 0.08 for p in ref_model.parameters()]
            for p, g in zip(ref_model.parameters(), shared_grads):
                p.grad = g.clone()
            ref_zc.clip(ref_model.parameters())
            ref_res = ref_opt.step_async(ema=ref_ema, ema_step=step, ema_progress=progress)
            torch.cuda.synchronize()
            _ = ref_res()
            ref_opt.zero_grad(set_to_none=True)

            for m, zc in zip(models, zclips):
                for p, g in zip(m.parameters(), shared_grads):
                    p.grad = g.clone()
                zc.clip(m.parameters())

            def _run_rank(r_idx: int) -> dict[str, float]:
                res = opts[r_idx].step_async(
                    ema=emas[r_idx], ema_step=step, ema_progress=progress, ema_prox_gamma=0.0
                )
                torch.cuda.synchronize()
                return res()

            list(pool.map(_run_rank, range(world_size)))
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            # Confirm non-owned aux_conv grads were cleared cleanly!
            for m in models:
                for p in m.parameters():
                    assert p.grad is None

        # 6 steps * 3 phases (#1 aux_conv -> #2 mlp -> #3 attn) = 18 collectives!
        assert mock_ag.call_count == 18

        # Verify all 4 ranks match bit-exact on BF16-synced aux_conv (incl. channels_last!) & parity vs ref
        for r_owner in range(world_size):
            aux_sh = shardings[r_owner].aux_conv_sharding
            assert aux_sh is not None
            for spec in aux_sh.owned_specs:
                owner_bf16 = spec.param.data.to(torch.bfloat16).to(torch.float32)
                for r_other in range(world_size):
                    other_p = dict(models[r_other].named_parameters())[spec.name]
                    assert other_p.stride() == spec.param.stride()
                    if r_other != r_owner:
                        assert torch.equal(other_p.data, owner_bf16), (
                            f"Rank {r_other} aux_conv {spec.name} != owner {r_owner} BF16!"
                        )
        for (name, p_ref), (_, p0) in zip(ref_model.named_parameters(), models[0].named_parameters()):
            diff = float(torch.max(torch.abs(p_ref - p0)).item())
            assert diff < 1.5e-3, f"4-rank W3-1b parity mismatch on {name}: {diff}"

        # Verify ShardedPowerModelEMA.swap_in() FP32 syncs ALL 3 phases (mlp, attn, aux_conv)!
        prev_calls = mock_ag.call_count

        def _run_fp32_sync(r_idx: int) -> None:
            shardings[r_idx].sync_parameters(comm_dtype=torch.float32)

        list(pool.map(_run_fp32_sync, range(world_size)))
        torch.cuda.synchronize()
        assert mock_ag.call_count == prev_calls + 3

        # Exact FP32 equality across all 4 ranks on ALL sharded params (mlp, attn, AND aux_conv!),
        # and <1e-6 on replicated CautiousAdamW params (FusedGPUZClip atomic_add ULP); 0 cached FP32 plans!
        sharded_names = {s.name for s in shardings[0].all_specs}
        assert shardings[0].aux_conv_sharding is not None
        sharded_names.update(s.name for s in shardings[0].aux_conv_sharding.all_specs)
        for name, p0 in models[0].named_parameters():
            for r in range(1, world_size):
                pr = dict(models[r].named_parameters())[name]
                if name in sharded_names:
                    assert torch.equal(pr.data, p0.data), f"FP32 sync mismatch on sharded {name} rank {r}"
                else:
                    assert float(torch.max(torch.abs(pr.data - p0.data)).item()) < 1e-6, (
                        f"Replicated aux mismatch on {name} rank {r}"
                    )
        for sh in shardings:
            assert set(sh._bf16_phase_plans.keys()).issubset({"mlp", "attn", "aux_conv", "full"})
            for pl in sh._bf16_phase_plans.values():
                if pl is not None:
                    assert pl.comm_dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_4_stem_overlap_bit_exact_parity_all_boundaries() -> None:
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.manual_seed(303)
        device = torch.device("cuda")
        m_sync = _ToyRichAuxVOSModel(d=512, d_ff=1024, n_layers=4).to(device)
        m_ovl = copy.deepcopy(m_sync)

        # Deterministic canonical aux_conv proves true 0.0 bit-exactness across all 12 steps & boundaries!
        opt_kw = dict(
            aux_opt_mode="cautious_adamw",
            aux_conv_normuon=True,
            aux_conv_max_padded_buckets=0,
            aux_corr_lr_scale=1.5,
            mlp_ns_mode="polar_express",
            mlp_ns_steps=6,
            mlp_ns_precond="aol",
            nesterov_alpha=0.5,
            use_cudagraph=True,
            mlp_use_cudagraph=True,
            aux_conv_use_cudagraph=True,
            aux_use_cudagraph=True,
        )
        opt_sync = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_sync),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        opt_ovl = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_ovl),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        enable_optimizer_speedups(opt_sync, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
        enable_optimizer_speedups(opt_ovl, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)

        ema_sync = ShardedPowerModelEMA(
            m_sync, [0.025, 0.060], update_every=2, shard_ema=False, swa_tail_fracs=(0.25,)
        )
        ema_ovl = ShardedPowerModelEMA(
            m_ovl, [0.025, 0.060], update_every=2, shard_ema=False, swa_tail_fracs=(0.25,)
        )
        # Shared deterministic static clip_scale buffer removes atomic_add ULP so we verify exact 0.0 parity!
        cs_sync = torch.ones((), device=device, dtype=torch.float32)
        cs_ovl = torch.ones((), device=device, dtype=torch.float32)
        assert attach_clip_scale_to_optimizer(opt_sync, cs_sync) is True
        assert attach_clip_scale_to_optimizer(opt_ovl, cs_ovl) is True

        pre_trunk_wait_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        def _pre_trunk_hook() -> None:
            w0 = torch.cuda.Event(enable_timing=True)
            w1 = torch.cuda.Event(enable_timing=True)
            w0.record()
            opt_ovl.wait_trunk_ready(zero_matrix_grads=True)
            # Idempotent second call must be a zero-cost no-op!
            opt_ovl.wait_trunk_ready(zero_matrix_grads=True)
            w1.record()
            pre_trunk_wait_evs.append((w0, w1))

        m_ovl.set_pre_trunk_wait_fn(_pre_trunk_hook)

        exposed_sync_ms: list[float] = []
        exposed_ovl_ms: list[float] = []
        pending_ovl: list[Any] = []

        for step in range(1, 13):
            progress = float(step) / 12.0
            # Exercise ALL runtime boundaries: warmup (1-2), deferred overlap (3-5,7,9,11),
            # is_log_step flush (6), on_precision_switch flush (8), ProgRes resolution switch (10), final eval (12)
            is_log = step in (6, 12)
            do_prec_switch = (step == 8)
            do_res_switch = (step == 10)
            should_flush = is_log or do_prec_switch or do_res_switch
            defer_ok = (step >= 3) and (not should_flush)

            if do_prec_switch:
                opt_ovl.wait_trunk_ready(zero_matrix_grads=True)
                assert opt_sync.on_precision_switch() > 0
                assert opt_ovl.on_precision_switch() > 0
            if do_res_switch:
                opt_ovl.wait_trunk_ready(zero_matrix_grads=True)

            hw = 16 if step < 10 else 20
            x = torch.randn(2, 3, hw, hw, device=device)
            sc_v = 0.75 if step % 3 == 0 else 1.0

            # --- Sync baseline step ---
            opt_sync.zero_grad(set_to_none=True)
            opt_sync.set_profile_timings(is_log)
            loss_s = m_sync(x, extra_stem_iters=4).square().mean()
            loss_s.backward()
            cs_sync.fill_(sc_v)
            s0 = torch.cuda.Event(enable_timing=True)
            s1 = torch.cuda.Event(enable_timing=True)
            s0.record()
            res_s = opt_sync.step_async(
                ema=ema_sync, ema_step=step, ema_progress=progress, defer_trunk_wait=False
            )
            s1.record()
            torch.cuda.synchronize()
            _ = res_s()
            if defer_ok:
                exposed_sync_ms.append(float(s0.elapsed_time(s1)))

            # --- W3-4 overlapped step ---
            if opt_ovl._trunk_pending:
                opt_ovl.zero_grad_aux_only(set_to_none=True)
            else:
                opt_ovl.zero_grad(set_to_none=True)
            opt_ovl.set_profile_timings(is_log)
            loss_o = m_ovl(x, extra_stem_iters=4).square().mean()
            loss_o.backward()
            cs_ovl.fill_(sc_v)
            o0 = torch.cuda.Event(enable_timing=True)
            o1 = torch.cuda.Event(enable_timing=True)
            o0.record()
            res_o = opt_ovl.step_async(
                ema=ema_ovl, ema_step=step, ema_progress=progress, defer_trunk_wait=defer_ok
            )
            o1.record()
            assert opt_ovl._trunk_pending is defer_ok
            pending_ovl.append((step, defer_ok, res_o, o0, o1))

            if should_flush:
                torch.cuda.synchronize()
                for _, was_def, fn_r, ev0, ev1 in pending_ovl:
                    td = fn_r()
                    if was_def:
                        assert "trunk_bg_ms" in td
                        exposed_ovl_ms.append(float(ev0.elapsed_time(ev1)))
                pending_ovl.clear()

        opt_ovl.wait_trunk_ready(zero_matrix_grads=True)
        m_ovl.set_pre_trunk_wait_fn(None)
        assert opt_ovl._trunk_pending is False
        assert m_ovl.pre_trunk_wait_calls == 12

        # 1. Exact 0.0 bit-exact trajectory parity across ALL params and ALL EMA/SWA shadows!
        for (name, ps), (_, po) in zip(m_sync.named_parameters(), m_ovl.named_parameters()):
            diff = float(torch.max(torch.abs(ps - po)).item())
            assert diff == 0.0, f"W3-4 overlap mismatch on {name}: {diff}"
        for key in ema_sync.eval_keys:
            with ema_sync.swap_in(key), ema_ovl.swap_in(key):
                for (name, ps), (_, po) in zip(m_sync.named_parameters(), m_ovl.named_parameters()):
                    diff = float(torch.max(torch.abs(ps - po)).item())
                    assert diff == 0.0, f"W3-4 EMA[{key}] mismatch on {name}: {diff}"

        # 2. Verify production super-bucket 1-CG W3-4 cuts exposed opt_ms dramatically (> 50%)!
        m_prod = _ToyRichAuxVOSModel(d=1024, d_ff=2048, n_layers=4).to(device)
        prod_kw = dict(opt_kw)
        prod_kw["aux_conv_max_padded_buckets"] = 4
        opt_prod = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_prod),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=prod_kw,
        )
        enable_optimizer_speedups(opt_prod, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
        opt_prod.set_profile_timings(False)
        for p in m_prod.parameters():
            p.grad = torch.randn_like(p) * 0.05
        # Warmup + capture all 4 CUDAGraphs
        for _ in range(4):
            res = opt_prod.step_async(defer_trunk_wait=False)
            torch.cuda.synchronize()
            _ = res()
        prod_sync_ms: list[float] = []
        prod_ovl_ms: list[float] = []
        for _ in range(5):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            r = opt_prod.step_async(defer_trunk_wait=False)
            e1.record()
            torch.cuda.synchronize()
            _ = r()
            prod_sync_ms.append(float(e0.elapsed_time(e1)))
        for _ in range(5):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            r = opt_prod.step_async(defer_trunk_wait=True)
            e1.record()
            opt_prod.wait_trunk_ready(zero_matrix_grads=False)
            torch.cuda.synchronize()
            _ = r()
            prod_ovl_ms.append(float(e0.elapsed_time(e1)))
        med_sync = sorted(prod_sync_ms)[len(prod_sync_ms) // 2]
        med_ovl = sorted(prod_ovl_ms)[len(prod_ovl_ms) // 2]
        assert med_ovl < med_sync * 0.55, (
            f"Expected W3-4 exposed opt_ms ({med_ovl:.3f} ms) << sync ({med_sync:.3f} ms)"
        )
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_4_solo_gpu_grad_memory_safety_under_zero_grad() -> None:
    """Adversarial 1-GPU caching-allocator stress test verifying exact 0.0 grad use-after-free safety."""
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.manual_seed(304)
        device = torch.device("cuda")
        m_ref = _ToyRichAuxVOSModel(d=128, d_ff=256, n_layers=4).to(device)
        m_tst = copy.deepcopy(m_ref)

        opt_kw = dict(
            aux_opt_mode="cautious_adamw",
            aux_conv_normuon=True,
            aux_conv_max_padded_buckets=0,
            mlp_ns_mode="polar_express",
            mlp_ns_steps=6,
            mlp_ns_precond="aol",
            use_cudagraph=True,
            mlp_use_cudagraph=True,
        )
        opt_ref = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_ref),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        opt_tst = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_tst),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        enable_optimizer_speedups(opt_ref, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
        enable_optimizer_speedups(opt_tst, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)

        m_tst.set_pre_trunk_wait_fn(lambda: opt_tst.wait_trunk_ready(zero_matrix_grads=True))

        for step in range(1, 9):
            x = torch.randn(2, 3, 16, 16, device=device)

            # Reference (non-deferred)
            opt_ref.zero_grad(set_to_none=True)
            m_ref(x, extra_stem_iters=2).square().mean().backward()
            res_r = opt_ref.step_async(defer_trunk_wait=False)
            torch.cuda.synchronize()
            _ = res_r()

            # Test: on step 5 deliberately call full zero_grad() while _trunk_pending=True (must auto-join safely!)
            if step == 5 and opt_tst._trunk_pending:
                opt_tst.zero_grad(set_to_none=True)
                assert opt_tst._trunk_pending is False
            elif opt_tst._trunk_pending:
                opt_tst.zero_grad_aux_only(set_to_none=True)
                # Adversarial memory churn on main_stream right while opt_stream is reading trunk grads!
                junk = [torch.full((256, 256), 999.0, device=device) for _ in range(12)]
                del junk
            else:
                opt_tst.zero_grad(set_to_none=True)

            m_tst(x, extra_stem_iters=2).square().mean().backward()
            defer = step >= 2 and step < 8
            _ = opt_tst.step_async(defer_trunk_wait=defer)

        opt_tst.wait_trunk_ready(zero_matrix_grads=True)
        torch.cuda.synchronize()

        for (name, pr), (_, pt) in zip(m_ref.named_parameters(), m_tst.named_parameters()):
            diff = float(torch.max(torch.abs(pr - pt)).item())
            assert diff == 0.0, f"Solo-GPU W3-4 memory-safety drift on {name}: {diff}"
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


# =============================================================================
# 8. Gen 7 Opt Wave-3 Part 2 (`W3-1c`, `W3-2a`, `W3-2b`, `W3-3a/b`)
# =============================================================================


class _ToySplitPrePostVOSModel(nn.Module):
    """Realistic VOS hierarchy with Pre-Trunk (`stem.*/corr_enc.*`), Trunk (`blocks.*`),
    and Post-Trunk (`mid_corr_block.*`, `decoder.*`, `decoder.iter_corr.*`, `decoder.unc_head`)
    read strictly in forward order across the `_pre_trunk_wait_fn` boundary."""

    def __init__(self, d: int = 128, d_ff: int = 256, n_layers: int = 4) -> None:
        super().__init__()
        self.stem = nn.ModuleDict(
            {
                "rgb": nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=True),
                "c1": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                "c2": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            }
        )
        self.corr_enc = nn.ModuleDict(
            {
                "c1": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                "c2": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            }
        )
        self.corr_to_trunk = nn.Linear(64, d, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "wq": nn.Linear(d, d, bias=False),
                        "wk": nn.Linear(d, d, bias=False),
                        "wv": nn.Linear(d, d, bias=False),
                        "wo": nn.Linear(d, d, bias=False),
                        "w1": nn.Linear(d, d_ff, bias=False),
                        "w2": nn.Linear(d_ff, d, bias=False),
                    }
                )
            )
        self.mid_corr_block = nn.ModuleDict(
            {
                "c1": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                "proj_back": nn.Linear(64, d, bias=False),
            }
        )
        self.decoder = nn.ModuleDict(
            {
                "up16_8": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                "fuse_s4": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                "iter_corr": nn.ModuleDict(
                    {
                        "s8_sem_proj": nn.Conv2d(64, 64, kernel_size=1, bias=False),
                        "iter_fb_s4": nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                    }
                ),
                "unc_head": nn.Conv2d(64, 64, kernel_size=1, bias=True),
                "pass1_mask_head": nn.Conv2d(64, 64, kernel_size=1, bias=True),
                "coarse_head": nn.Conv2d(64, 64, kernel_size=1, bias=True),
                "out_proj": nn.Linear(d, 4, bias=True),
            }
        )
        self._pre_trunk_wait_fn: Any = None
        self.pre_trunk_wait_calls: int = 0

    def set_pre_trunk_wait_fn(self, fn: Any) -> None:
        self._pre_trunk_wait_fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Phase A (Pre-Trunk ONLY: stem + corr_enc + corr_to_trunk)
        h = torch.relu(self.stem["rgb"](x))
        h = h + 0.1 * torch.relu(self.stem["c1"](h))
        h = h + 0.1 * torch.relu(self.stem["c2"](h))
        c = torch.relu(self.corr_enc["c2"](torch.relu(self.corr_enc["c1"](h))))
        tokens = c.flatten(2).transpose(1, 2)
        z = self.norm1(self.corr_to_trunk(tokens))

        # Exact pre-trunk boundary (blocks + mid_corr_block + decoder run strictly AFTER!)
        if self._pre_trunk_wait_fn is not None:
            self.pre_trunk_wait_calls += 1
            self._pre_trunk_wait_fn()

        for blk in self.blocks:
            q = blk["wq"](z)
            k = blk["wk"](z)
            v = blk["wv"](z)
            z = z + 0.1 * blk["wo"](torch.tanh(q + k) * v)
            z = z + 0.1 * blk["w2"](torch.relu(blk["w1"](z)))

        m = torch.relu(self.mid_corr_block["c1"](c))
        z = z + 0.1 * self.mid_corr_block["proj_back"](m.flatten(2).transpose(1, 2))

        d_f = torch.relu(self.decoder["fuse_s4"](torch.relu(self.decoder["up16_8"](m))))
        ic = self.decoder["iter_corr"]
        d_f = d_f + 0.1 * torch.relu(ic["iter_fb_s4"](torch.relu(ic["s8_sem_proj"](d_f))))
        aux_heads = (
            self.decoder["unc_head"](d_f)
            + self.decoder["pass1_mask_head"](d_f)
            + self.decoder["coarse_head"](d_f)
        )
        return self.decoder["out_proj"](z) + 0.01 * aux_heads.mean(dim=(1, 2, 3), keepdim=False).view(-1, 1, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_1c_pre_post_aux_conv_split_4rank_and_zero_mainstream_collectives() -> None:
    from concurrent.futures import ThreadPoolExecutor

    torch.manual_seed(701)
    device = torch.device("cuda")
    world_size = 4
    base_model = _ToySplitPrePostVOSModel(d=128, d_ff=256, n_layers=4).to(device)
    # Put 4D convs across both pre-trunk and post-trunk into channels_last
    for mod in (
        base_model.stem["c1"],
        base_model.corr_enc["c1"],
        base_model.mid_corr_block["c1"],
        base_model.decoder["up16_8"],
        base_model.decoder["iter_corr"]["iter_fb_s4"],
    ):
        mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)

    models = [copy.deepcopy(base_model) for _ in range(world_size)]
    ref_model = copy.deepcopy(base_model)
    mock_ag = MockCollectiveAllGather(world_size)

    opt_kw = dict(
        aux_opt_mode="cautious_adamw",
        aux_conv_normuon=True,
        aux_conv_ns_mode="polar_express",
        aux_conv_ns_steps=6,
        aux_conv_ns_precond="aol",
        aux_corr_lr_scale=1.5,
        mlp_ns_mode="polar_express",
        mlp_ns_steps=6,
        mlp_ns_precond="aol",
        nesterov_alpha=0.5,
        use_cudagraph=False,
        mlp_use_cudagraph=False,
        aux_conv_use_cudagraph=False,
        aux_use_cudagraph=False,
        shard_aux_conv=True,
        split_aux_conv_pre_post=True,
    )

    ref_opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        _partition_toy_model(ref_model),
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )
    # Verify Pre/Post split & #667 routing tokens on reference model!
    assert ref_opt.aux_opt.has_post_trunk is True
    assert ref_opt.aux_opt.pre_aux_conv_opt.ns_mode == "polar_express_aol5"
    assert ref_opt.aux_opt.pre_aux_conv_opt.ns_steps == 5
    assert ref_opt.aux_opt.post_aux_conv_opt.ns_mode == "polar_express"
    assert ref_opt.aux_opt.post_aux_conv_opt.ns_steps == 6

    post_p_to_grp = {
        id(p): g for g in ref_opt.aux_opt.post_aux_conv_opt.param_groups for p in g["params"]
    }
    adam_p_ids = {id(p) for g in ref_opt.aux_opt.aux_adam_opt.param_groups for p in g["params"]}
    # #667: iter_corr weights get 1.5x corr LR in post_aux_conv_opt; unc/pass1/coarse heads stay in C-AdamW!
    for ic_name in ("s8_sem_proj", "iter_fb_s4"):
        p_ic = ref_model.decoder["iter_corr"][ic_name].weight
        assert id(p_ic) in post_p_to_grp
        assert post_p_to_grp[id(p_ic)]["group_name"] == "aux_corr_normuon"
        assert post_p_to_grp[id(p_ic)]["lr"] == pytest.approx(1.5e-3)
    for hd_name in ("unc_head", "pass1_mask_head", "coarse_head"):
        assert id(ref_model.decoder[hd_name].weight) in adam_p_ids
        assert id(ref_model.decoder[hd_name].weight) not in post_p_to_grp

    ref_ema = ShardedPowerModelEMA(
        ref_model, [0.025, 0.060], update_every=2, shard_ema=False, swa_tail_fracs=(0.15,)
    )
    ref_zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
    assert attach_clip_scale_to_optimizer(ref_opt, ref_zc) is True

    opts = []
    shardings: list[SplitPhaseShardingPlan] = []
    emas = []
    zclips = []
    for r, m in enumerate(models):
        part = _partition_toy_model(m)
        base_sh = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            part,
            sharding=base_sh,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=opt_kw,
        )
        split_sh = enable_optimizer_speedups(
            opt,
            base_sh,
            enable_mlp_cudagraph=False,
            enable_dual_stream=True,
            enable_bf16_pipelined_sync=True,
            schur_min_block=256,
            all_gather_op=mock_ag.make_rank_op(r),
        )
        assert isinstance(split_sh, SplitPhaseShardingPlan)
        assert split_sh.has_split is True
        assert split_sh.has_aux_conv is True
        # ONLY the 6 post-trunk convs (mid_corr_block + decoder) are in aux_conv_sharding!
        sharded_aux_names = {s.name for s in split_sh.aux_conv_sharding.all_specs}  # type: ignore[union-attr]
        assert len(sharded_aux_names) == 6
        assert all(n.startswith(("mid_corr_block.", "decoder.")) for n in sharded_aux_names)

        ema = ShardedPowerModelEMA(
            m,
            [0.025, 0.060],
            update_every=2,
            sharding=split_sh,
            shard_ema=True,
            swa_tail_fracs=(0.15,),
            swa_update_every=1,
        )
        zc = FusedGPUZClip(device, warmup_steps=2, apply_scale=False)
        assert attach_clip_scale_to_optimizer(opt, zc) is True
        opts.append(opt)
        shardings.append(split_sh)
        emas.append(ema)
        zclips.append(zc)

    # Prove Phase 1 (`step_pre_trunk`) launches ZERO collectives on main_stream!
    for m in models:
        for p in m.parameters():
            p.grad = torch.randn_like(p) * 0.01
    for r in range(world_size):
        opts[r].aux_opt.step_pre_trunk(sharding=shardings[r], do_sync=True)
    torch.cuda.synchronize()
    assert mock_ag.call_count == 0, f"Expected 0 collectives in Phase 1, got {mock_ag.call_count}"
    # Reset models cleanly before full 6-step parity test
    for r in range(world_size):
        models[r].load_state_dict(ref_model.state_dict())
        opts[r].zero_grad(set_to_none=True)
        for sub in opts[r].aux_opt.sub_optimizers:
            sub.state.clear()
            if hasattr(sub, "_group_plans"):
                sub._group_plans.clear()
            if hasattr(sub, "_fast_plan"):
                sub._fast_plan = None
        emas[r] = ShardedPowerModelEMA(
            models[r],
            [0.025, 0.060],
            update_every=2,
            sharding=shardings[r],
            shard_ema=True,
            swa_tail_fracs=(0.15,),
            swa_update_every=1,
        )

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        for step in range(1, 7):
            progress = 0.70 + 0.05 * step
            if step == 4:
                ref_opt.on_precision_switch()
                for opt in opts:
                    opt.on_precision_switch()

            shared_grads = [torch.randn_like(p) * 0.08 for p in ref_model.parameters()]
            for p, g in zip(ref_model.parameters(), shared_grads):
                p.grad = g.clone()
            ref_zc.clip(ref_model.parameters())
            ref_res = ref_opt.step_async(ema=ref_ema, ema_step=step, ema_progress=progress)
            torch.cuda.synchronize()
            _ = ref_res()
            ref_opt.zero_grad(set_to_none=True)

            for m, zc in zip(models, zclips):
                for p, g in zip(m.parameters(), shared_grads):
                    p.grad = g.clone()
                zc.clip(m.parameters())

            defer = step in (2, 3, 5)

            def _run_rank(r_idx: int) -> dict[str, float]:
                res = opts[r_idx].step_async(
                    ema=emas[r_idx],
                    ema_step=step,
                    ema_progress=progress,
                    ema_prox_gamma=0.0,
                    defer_trunk_wait=defer,
                )
                if defer:
                    opts[r_idx].zero_grad_aux_only(set_to_none=True)
                    opts[r_idx].wait_trunk_ready(zero_matrix_grads=True)
                else:
                    opts[r_idx].zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                return res()

            list(pool.map(_run_rank, range(world_size)))
            for m in models:
                for p in m.parameters():
                    assert p.grad is None

        # 6 steps * 3 phases (#1 post_aux_conv -> #2 mlp -> #3 attn) = 18 collectives!
        assert mock_ag.call_count == 18

        # Exact BF16 equality across all 4 ranks on sharded post_aux_conv (incl. channels_last!)
        for r_owner in range(world_size):
            aux_sh = shardings[r_owner].aux_conv_sharding
            assert aux_sh is not None
            for spec in aux_sh.owned_specs:
                owner_bf16 = spec.param.data.to(torch.bfloat16).to(torch.float32)
                for r_other in range(world_size):
                    other_p = dict(models[r_other].named_parameters())[spec.name]
                    assert other_p.stride() == spec.param.stride()
                    if r_other != r_owner:
                        assert torch.equal(other_p.data, owner_bf16)

        for (name, p_ref), (_, p0) in zip(ref_model.named_parameters(), models[0].named_parameters()):
            diff = float(torch.max(torch.abs(p_ref - p0)).item())
            assert diff < 1.5e-3, f"4-rank W3-1c parity mismatch on {name}: {diff}"

        # Transient FP32 swap_in syncs all 3 sharded phases cleanly
        prev_calls = mock_ag.call_count
        list(pool.map(lambda r_idx: shardings[r_idx].sync_parameters(comm_dtype=torch.float32), range(world_size)))
        torch.cuda.synchronize()
        assert mock_ag.call_count == prev_calls + 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_1c_cadamw_ddp_fastpath_and_ev_aux_done_parity() -> None:
    from second_opt.optimizers.common import CautiousAdamW

    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.manual_seed(702)
        device = torch.device("cuda")

        # 1. CautiousAdamW steady DDP fixed-ptr fast path: exact 0.0 parity vs eager fallback
        p_ref = [
            nn.Parameter(torch.randn(128, 64, device=device)),
            nn.Parameter(torch.randn(64, 32, 3, 3, device=device).to(memory_format=torch.channels_last)),
            nn.Parameter(torch.randn(128, device=device)),
        ]
        p_fast = [nn.Parameter(p.detach().clone()) for p in p_ref]
        g_ref_grps = [
            {"params": p_ref[:2], "lr": 1e-3, "weight_decay": 0.02, "cautious": True, "cautious_wd": True},
            {"params": p_ref[2:], "lr": 1e-3, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
        ]
        g_fast_grps = [
            {"params": p_fast[:2], "lr": 1e-3, "weight_decay": 0.02, "cautious": True, "cautious_wd": True},
            {"params": p_fast[2:], "lr": 1e-3, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
        ]
        opt_r = CautiousAdamW(g_ref_grps, use_triton=True, use_cudagraph=False)
        opt_f = CautiousAdamW(g_fast_grps, use_triton=True, use_cudagraph=True)
        # Persistent DDP-style static grad buffers (same data_ptr across steps!)
        static_grads = [torch.empty_like(p) for p in p_fast]
        for step in range(1, 9):
            for pr, pf, sg in zip(p_ref, p_fast, static_grads):
                g_val = torch.randn_like(pr) * 0.1
                pr.grad = g_val.clone()
                if step == 6:
                    # Mid-run dynamic grad pointer reallocation must fallback cleanly & re-cache!
                    pf.grad = g_val.clone()
                else:
                    sg.copy_(g_val)
                    pf.grad = sg
            opt_r.step()
            opt_f.step()
        assert opt_f._fast_plan is not None
        assert bool(opt_f._fast_plan.cached_all_g_ptrs)
        assert opt_f._fast_plan.cached_group_steps == [8, 8]
        for pr, pf in zip(p_ref, p_fast):
            assert int(opt_f.state[pf]["step"]) == 8
            assert float(torch.max(torch.abs(pr - pf)).item()) == 0.0

        # 2. W3-1c ev_aux_done Phase-2 gating + zero-alloc non-profiled events: 0.0 exact trajectory parity!
        m_sync = _ToySplitPrePostVOSModel(d=128, d_ff=256, n_layers=4).to(device)
        m_ovl = copy.deepcopy(m_sync)
        opt_kw = dict(
            aux_opt_mode="cautious_adamw",
            aux_conv_normuon=True,
            aux_conv_max_padded_buckets=0,
            aux_conv_ns_mode="polar_express",
            aux_conv_ns_steps=6,
            aux_conv_ns_precond="aol",
            aux_corr_lr_scale=1.5,
            mlp_ns_mode="polar_express",
            mlp_ns_steps=6,
            mlp_ns_precond="aol",
            use_cudagraph=True,
            mlp_use_cudagraph=True,
            aux_conv_use_cudagraph=True,
            aux_use_cudagraph=True,
            split_aux_conv_pre_post=True,
        )
        o_sync = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_sync),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        o_ovl = create_optimizer(
            "hyb_norokls_normuon_v3",
            _partition_toy_model(m_ovl),
            sharding=None,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs=opt_kw,
        )
        enable_optimizer_speedups(o_sync, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
        enable_optimizer_speedups(o_ovl, None, enable_dual_stream=True, enable_bf16_pipelined_sync=False)
        m_ovl.set_pre_trunk_wait_fn(lambda: o_ovl.wait_trunk_ready(zero_matrix_grads=True))

        for step in range(1, 9):
            is_log = step in (4, 8)
            o_sync.set_profile_timings(is_log)
            o_ovl.set_profile_timings(is_log)
            x = torch.randn(2, 3, 12, 12, device=device)

            o_sync.zero_grad(set_to_none=True)
            m_sync(x).square().mean().backward()
            rs = o_sync.step_async(defer_trunk_wait=False)
            torch.cuda.synchronize()
            _ = rs()

            if o_ovl._trunk_pending:
                o_ovl.zero_grad_aux_only(set_to_none=True)
            else:
                o_ovl.zero_grad(set_to_none=True)
            m_ovl(x).square().mean().backward()
            defer = step >= 3 and not is_log
            ro = o_ovl.step_async(defer_trunk_wait=defer)
            if not defer:
                torch.cuda.synchronize()
                td = ro()
                assert "trunk_bg_ms" not in td
            else:
                td = ro()
                assert "trunk_bg_ms" in td and td["trunk_bg_ms"] == 0.0

        o_ovl.wait_trunk_ready(zero_matrix_grads=True)
        torch.cuda.synchronize()
        for (name, ps), (_, po) in zip(m_sync.named_parameters(), m_ovl.named_parameters()):
            assert float(torch.max(torch.abs(ps - po)).item()) == 0.0, f"W3-1c ev_aux_done drift on {name}"
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_2a_okls_fused_zscale_nbf16_and_nw8_materialize_parity() -> None:
    from second_opt.optimizers.common import fused_okls_nesterov_, no_tf32
    from second_opt.optimizers.it_cancels import (
        batched_cholesky_inv_rankk_update_,
        compute_rational_poles,
        materialize_poles,
    )
    from second_opt.optimizers.okls import _CachedOKLSGradStackScaler

    torch.manual_seed(703)
    device = torch.device("cuda")

    # 1. materialize_poles (nw=8 on r=256) parity vs exact FP32 reference
    M, q, r, k = 4, 4, 256, 8
    A = torch.randn(M, r, r, device=device) / math.sqrt(r)
    S = A @ A.mT + 0.2 * torch.eye(r, device=device)
    sigmas, weights, c0 = compute_rational_poles(alpha=0.5, lmin=1e-4, lmax=4.0, q=q)
    sigmas, weights = sigmas.to(device), weights.to(device)
    with no_tf32():
        G = S.unsqueeze(1) + sigmas.view(1, q, 1, 1) * torch.eye(r, device=device)
        L = torch.linalg.cholesky(G)
        P_base = torch.linalg.solve_triangular(
            L, torch.eye(r, device=device).expand_as(L), upper=False
        ).tril_().contiguous()
    P_bf = P_base.to(torch.bfloat16)
    Q_nw8 = materialize_poles(P_base, weights, c0, use_bf16_bmm=True, P_bf16=P_bf, out_dtype=torch.bfloat16)
    Q_ref = materialize_poles(P_base, weights, c0, use_bf16_bmm=False, out_dtype=torch.float32)
    cos_q = float(torch.nn.functional.cosine_similarity(Q_nw8.float().flatten(), Q_ref.flatten(), dim=0).item())
    assert cos_q >= 0.9999, f"materialize_poles nw=8 cos too low: {cos_q}"

    # 2. Fused (gamma_dt, s0) scaling inside _wave2_pz_gemm_tf32_kernel (scalar AND vector w/ zero identity-WY!)
    Z = torch.randn(M, r, k, device=device) * 0.12
    s0 = torch.tensor([1.5, 2.2, 0.9, 3.1], device=device, dtype=torch.float32)
    gamma_vec = torch.tensor([0.08, 0.0, 0.14, 0.05], device=device, dtype=torch.float32)
    z_sc = torch.where(gamma_vec > 0.0, torch.sqrt(gamma_vec / s0), torch.zeros_like(s0)).view(M, 1, 1)
    Z_scaled = Z * z_sc

    for use_tf32 in (False, True):
        P_ref = P_base.clone()
        P_fus = P_base.clone()
        P_bf_r = torch.empty_like(P_base, dtype=torch.bfloat16)
        P_bf_f = torch.empty_like(P_base, dtype=torch.bfloat16)
        batched_cholesky_inv_rankk_update_(P_ref, Z_scaled, out_bf16=P_bf_r, use_tf32_wy=use_tf32)
        batched_cholesky_inv_rankk_update_(
            P_fus, Z, out_bf16=P_bf_f, use_tf32_wy=use_tf32, gamma_dt=gamma_vec, s0=s0
        )
        # Slice 1 has gamma_dt == 0.0 -> EXACT 0.0 bit-exact identity-WY!
        assert torch.equal(P_fus[1], P_base[1]), f"Zero gamma_dt failed identity-WY (tf32={use_tf32})"
        rel = float((P_fus - P_ref).norm().item() / P_ref.norm().item())
        assert rel < (5e-4 if use_tf32 else 1e-5), f"Fused z_scale mismatch (tf32={use_tf32}): {rel}"

    # 3. fused_okls_nesterov_ direct BF16 register write (bit-exact == FP32 + .copy_())
    G_n = torch.randn(4, 128, 128, device=device)
    M_r = torch.randn_like(G_n)
    M_f = M_r.clone()
    N_r = torch.empty_like(G_n)
    N_f_unused = torch.full_like(G_n, -999.0)
    N_bf_r = torch.empty_like(G_n, dtype=torch.bfloat16)
    N_bf_f = torch.empty_like(G_n, dtype=torch.bfloat16)
    fused_okls_nesterov_(G_n, M_r, N_r, beta1=0.95, nesterov_alpha=0.5)
    N_bf_r.copy_(N_r)
    fused_okls_nesterov_(
        G_n, M_f, N_f_unused, beta1=0.95, nesterov_alpha=0.5, N_bf16_out=N_bf_f, write_fp32_n=False
    )
    assert torch.equal(M_f, M_r)
    assert torch.equal(N_bf_f, N_bf_r)
    assert float(N_f_unused[0, 0, 0].item()) == -999.0  # FP32 N_buf write skipped!

    # 4. _CachedOKLSGradStackScaler dual FP32+BF16 write (with and without clip_scale)
    srcs = [torch.randn(128, 128, device=device) for _ in range(3)]
    dst_f32 = [torch.empty_like(s) for s in srcs]
    dst_bf16 = [torch.empty_like(s, dtype=torch.bfloat16) for s in srcs]
    scaler = _CachedOKLSGradStackScaler(device)
    for cs in (None, torch.tensor(0.37, device=device, dtype=torch.float32)):
        assert scaler.prepare_ptrs(dst_f32, srcs, cs, dst_bf16_list=dst_bf16) is True
        scaler.launch(cs)
        for s, df, db in zip(srcs, dst_f32, dst_bf16):
            exp = s * cs if cs is not None else s
            assert torch.equal(df, exp)
            assert torch.equal(db, exp.to(torch.bfloat16))
    # Toggling dst_bf16_list=None (refresh step) -> dst_bf16 (steady step) must NEVER reallocate!
    gen_before = scaler._alloc_gen
    assert scaler.prepare_ptrs(dst_f32, srcs, None, dst_bf16_list=None) is True
    assert scaler.prepare_ptrs(dst_f32, srcs, None, dst_bf16_list=dst_bf16) is True
    assert scaler._alloc_gen == gen_before

    # Regression: toggling profile_timings across refresh_freq boundary must NEVER invalidate CG or crash!
    from second_opt.optimizers.okls import OKLSOptimizer

    ps_ref_cg = [nn.Parameter(torch.randn(128, 128, device=device)) for _ in range(2)]
    opt_ref_cg = OKLSOptimizer(
        ps_ref_cg,
        lr=1e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=5,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_cudagraph=True,
        profile_timings=True,
    )
    cs_buf = torch.ones((), device=device, dtype=torch.float32)
    opt_ref_cg.set_fused_clip_scale(cs_buf)
    for st in range(1, 13):
        opt_ref_cg.set_profile_timings(st in (3, 11))
        for p in ps_ref_cg:
            p.grad = torch.randn_like(p) * 0.05
        opt_ref_cg.step()
    torch.cuda.synchronize()
    pl_cg = opt_ref_cg._group_plans[0]
    assert pl_cg.steady_mono_capture_count == 1 and pl_cg.steady_phase_capture_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_2b_okls_exact_cov_every2_and_staggered_refresh_parity() -> None:
    from second_opt.optimizers.okls import OKLSOptimizer

    torch.manual_seed(704)
    device = torch.device("cuda")
    ps_ref = [nn.Parameter(torch.randn(256, 256, device=device)) for _ in range(4)]
    ps_w3 = [nn.Parameter(p.detach().clone()) for p in ps_ref]

    base_kw = dict(
        lr=1e-2,
        beta1=0.9,
        beta2=0.95,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=16,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_bf16_apply=True,
        normuon_norm=True,
        cautious_wd=True,
        nesterov_alpha=0.5,
        use_cudagraph=True,
        profile_timings=False,
    )
    opt_ref = OKLSOptimizer(ps_ref, exact_cov_every=1, staggered_refresh=False, **base_kw)
    opt_w3 = OKLSOptimizer(ps_w3, exact_cov_every=2, staggered_refresh=True, **base_kw)

    for step in range(1, 27):
        if step == 20:
            assert opt_ref.on_precision_switch() > 0
            assert opt_w3.on_precision_switch() > 0
        for pr, pw in zip(ps_ref, ps_w3):
            g = torch.randn_like(pr) * 0.04
            pr.grad = g.clone()
            pw.grad = g.clone()
        opt_ref.step()
        opt_w3.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_w3.zero_grad(set_to_none=True)

    plan_w3 = opt_w3._group_plans[0]
    # Dual-key even/odd CUDAGraph cache: captured EXACTLY ONCE for even (True) & ONCE for odd (False)!
    assert len(plan_w3.steady_mono_graphs) == 2
    assert plan_w3.steady_mono_capture_count == 2
    # Staggered slice refreshes ran >= 4 times across 26 steps; full refresh ONLY on step 0 + precision switch (2)!
    assert plan_w3.staggered_refresh_count >= 4
    assert plan_w3.refresh_count == 2

    # Covariance tracking & parameter trajectory match baseline closely
    s_ref = opt_ref._group_plans[0].dim_buckets[0].S
    s_w3 = plan_w3.dim_buckets[0].S
    cos_s = float(torch.nn.functional.cosine_similarity(s_ref.flatten(), s_w3.flatten(), dim=0).item())
    assert cos_s >= 0.985, f"W3-2b covariance cosine too low: {cos_s}"
    for idx, (pr, pw) in enumerate(zip(ps_ref, ps_w3)):
        cos_p = float(torch.nn.functional.cosine_similarity(pr.flatten(), pw.flatten(), dim=0).item())
        assert cos_p >= 0.999, f"W3-2b param p{idx} cosine too low: {cos_p}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w3_3_polar_express_aol5_and_widened_vmean_parity() -> None:
    from second_opt.optimizers.muon import (
        POLAR_EXPRESS_AOL5_COEFFICIENTS,
        NorMuonOptimizer,
        _canon_normuon_vmean_kernel,
        newton_schulz_orthogonalize,
        resolve_ns_coefficients,
    )

    torch.manual_seed(705)
    device = torch.device("cuda")

    # 1. polar_express_aol5 schedule resolution & spectral conditioning vs raw PE-5
    coeffs, sf = resolve_ns_coefficients("polar_express_aol5", ns_steps=6)
    assert len(coeffs) == 5
    assert coeffs == POLAR_EXPRESS_AOL5_COEFFICIENTS
    assert sf == pytest.approx(1.02)

    for kappa in (10.0, 100.0):
        U, _ = torch.linalg.qr(torch.randn(256, 256, device=device))
        V, _ = torch.linalg.qr(torch.randn(512, 256, device=device))
        s = torch.logspace(0.0, -math.log10(kappa), 256, device=device)
        G = (U * s.unsqueeze(0)) @ V.T
        O_aol5 = newton_schulz_orthogonalize(
            G, ns_steps=5, ns_mode="polar_express_aol5", ns_precond="aol"
        ).float()
        O_pe5 = newton_schulz_orthogonalize(
            G, ns_steps=5, ns_mode="polar_express", ns_precond="aol"
        ).float()
        eye = torch.eye(256, device=device)
        err_aol5 = float(torch.sqrt(torch.mean((O_aol5 @ O_aol5.T - eye) ** 2)).item())
        err_pe5 = float(torch.sqrt(torch.mean((O_pe5 @ O_pe5.T - eye) ** 2)).item())
        assert err_aol5 < 0.015, f"polar_express_aol5 err too high at kappa={kappa}: {err_aol5}"
        assert err_aol5 < err_pe5 * 0.1, (
            f"Expected polar_express_aol5 ({err_aol5:.4f}) << raw PE-5 ({err_pe5:.4f})"
        )

    # 2. Widened _canon_normuon_vmean_kernel (BLOCK_V=32, BLOCK_J=256, nw=8) exactness on both dims
    for (K, R, C, red_dim) in ((2, 2048, 7680, 1), (2, 2048, 7680, 2), (3, 192, 576, 1), (3, 192, 576, 2)):
        u = torch.randn(K, R, C, device=device, dtype=torch.bfloat16)
        v_len = C if red_dim == 1 else R
        out = torch.empty((K, v_len), device=device, dtype=torch.float32)
        import triton

        _canon_normuon_vmean_kernel[(triton.cdiv(v_len, 32), K)](
            u,
            out,
            R,
            C,
            REDUCE_DIM1=(red_dim == 1),
            BLOCK_V=32,
            BLOCK_J=256,
            num_warps=8,
        )
        ref = u.float().square().mean(dim=red_dim)
        assert float(torch.max(torch.abs(out - ref)).item()) < 1e-5

    # 3. End-to-end NorMuonOptimizer with polar_express_aol5 + widened vmean + 1-CG
    ps_a = [nn.Parameter(torch.randn(256, 512, device=device)) for _ in range(2)]
    ps_b = [nn.Parameter(p.detach().clone()) for p in ps_a]
    opt_a = NorMuonOptimizer(
        ps_a, lr=1e-3, ns_mode="polar_express_aol5", ns_precond="aol", use_cudagraph=False
    )
    opt_b = NorMuonOptimizer(
        ps_b, lr=1e-3, ns_mode="polar_express_aol5", ns_precond="aol", use_cudagraph=True
    )
    for _ in range(4):
        for pa, pb in zip(ps_a, ps_b):
            g = torch.randn_like(pa) * 0.1
            pa.grad = g.clone()
            pb.grad = g.clone()
        opt_a.step()
        opt_b.step()
    assert opt_b._group_plans[0].cg_capture_count == 1
    for pa, pb in zip(ps_a, ps_b):
        assert float(torch.max(torch.abs(pa - pb)).item()) < 1e-6


# =============================================================================
# 8. Gen 8 Wave 6C-2 (OKLS 2D-TMA SYRK+EMA) & Wave 5B (Muon Pure-BF16 SYRK+Poly)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen8_okls_2dtma_syrk_ema_parity_smem_and_no_bleed() -> None:
    from second_opt.optimizers.common import (
        _okls_syrk_ema_bf16_2dtma_kernel,
        _supports_host_tma,
        fused_bf16_syrk_ema_,
    )

    device = torch.device("cuda")
    # 1. Parity, 0.0 bitwise symmetry, & cross-batch bleed traps (incl. K=80 w/ transpose_a=True!)
    cases = [
        (4, 2048, 2048, False, True, True, True, None),
        (4, 2048, 2048, True, True, True, True, None),
        (2, 512, 1024, False, False, True, True, 128),
        (2, 512, 1024, True, False, True, True, 128),
        (4, 256, 80, False, False, True, True, 128),   # K%8==0, K%64!=0: TMA safe for !T
        (4, 256, 80, True, False, True, True, 128),    # K%64!=0: ptr fallback prevents bleed for T
        (3, 192, 137, False, False, False, True, 128),
        (3, 192, 137, True, False, False, True, 128),
        (2, 48, 40, False, False, True, True, None),
        (2, 16, 32, True, False, True, True, None),
    ]
    for B, R, K, ta, asym, use_av, use_tma, bm in cases:
        g = torch.Generator(device=device).manual_seed(8000 + B * 31 + R + K + int(ta))
        scales = torch.arange(1, B + 1, device=device, dtype=torch.float32).view(B, 1, 1) / math.sqrt(K)
        A_shape = (B, K, R) if ta else (B, R, K)
        A = (torch.randn(A_shape, device=device, dtype=torch.float32, generator=g) * scales).to(
            torch.bfloat16
        ).contiguous()
        S0 = torch.randn((B, R, R), device=device, dtype=torch.float32, generator=g) * 0.1
        if asym:
            S0 = 0.5 * (S0 + S0.mT)
        av = torch.linspace(0.02, 0.08, B, device=device, dtype=torch.float32) if use_av else None

        A_w = A.float()
        dS = torch.bmm(A_w.mT, A_w) if ta else torch.bmm(A_w, A_w.mT)
        S_sym = 0.5 * (S0 + S0.mT)
        expected = 0.95 * S_sym + (dS * av.view(B, 1, 1) if av is not None else 0.05 * dS)
        expected = 0.5 * (expected + expected.mT)
        expected.diagonal(dim1=-2, dim2=-1).add_(1e-5)

        S_out = S0.clone()
        fused_bf16_syrk_ema_(
            S_out,
            A,
            beta=0.95,
            alpha=0.05,
            alpha_vec=av,
            diag_add=1e-5,
            transpose_a=ta,
            assume_symmetric_s=asym,
            use_tma=use_tma,
            block_m=bm,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(S_out).all()
        assert float((S_out - S_out.mT).abs().max().item()) == 0.0
        scale_ref = float(expected.abs().max().item()) + 1.0
        max_abs = float((S_out - expected).abs().max().item())
        assert max_abs < 5e-4 * scale_ref, f"SYRK+EMA drift {max_abs:.4e} on {(B, R, K, ta)}"

    # 2. SMEM <= 99 KB & 0 B temporary allocation check on Blackwell/Hopper 2D-TMA
    if _supports_host_tma(device):
        A_big = torch.randn((4, 2048, 2048), device=device, dtype=torch.bfloat16).contiguous()
        S_big = torch.zeros((4, 2048, 2048), device=device, dtype=torch.float32).contiguous()
        av_big = torch.full((4,), 0.05, device=device, dtype=torch.float32)
        for ta in (False, True):
            fused_bf16_syrk_ema_(
                S_big, A_big, beta=0.95, alpha_vec=av_big, diag_add=1e-6,
                transpose_a=ta, assume_symmetric_s=True, use_tma=True,
            )
        torch.cuda.synchronize(device)
        checked = 0
        for entry in getattr(_okls_syrk_ema_bf16_2dtma_kernel, "device_caches", {}).values():
            kcache = entry[0] if isinstance(entry, tuple) and entry else entry
            if isinstance(kcache, dict):
                for compiled in kcache.values():
                    md = getattr(compiled, "metadata", None)
                    if md is not None and hasattr(md, "shared"):
                        assert int(md.shared) <= 99 * 1024, f"SMEM {md.shared} B > 99 KB"
                        checked += 1
        assert checked >= 2

        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        fused_bf16_syrk_ema_(
            S_big, A_big, beta=0.95, alpha_vec=av_big, diag_add=1e-6,
            transpose_a=False, assume_symmetric_s=True, use_tma=True,
        )
        fused_bf16_syrk_ema_(
            S_big, A_big, beta=0.95, alpha_vec=av_big, diag_add=1e-6,
            transpose_a=True, assume_symmetric_s=True, use_tma=True,
        )
        torch.cuda.synchronize(device)
        assert torch.cuda.max_memory_allocated(device) == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen8_muon_bf16_syrk_poly_parity_zero_pad_and_1cg() -> None:
    from second_opt.optimizers.muon import (
        VALID_SYRK_NS_MODES,
        resolve_syrk_ns_dispatch,
        triton_batched_ns_poly_from_A,
        triton_batched_syrk_bf16,
    )

    device = torch.device("cuda")
    assert VALID_SYRK_NS_MODES == {"auto", "bf16_tma", "bf16_triton", "cublas"}
    with pytest.raises(ValueError, match="Unknown syrk_ns_mode"):
        resolve_syrk_ns_dispatch(2, 2048, 7680, mode="fp8_hybrid")
    cfg_small = resolve_syrk_ns_dispatch(4, 256, 512, mode="auto", device=device)
    assert not cfg_small.use_syrk and not cfg_small.use_poly

    # 1. Kernel parity, 0.0 symmetry, & zero-padded invariance across aligned, odd, and padded shapes
    for shape in ((2, 2048, 7680), (4, 512, 2048), (3, 300, 500), (2, 512, 1024)):
        K, R, C = shape
        g = torch.Generator(device=device).manual_seed(8100 + R + C)
        X_f = torch.randn((K, R, C), device=device, dtype=torch.float32, generator=g)
        X_f = X_f / (torch.linalg.vector_norm(X_f, dim=(1, 2), keepdim=True) + 1e-7)
        is_zpad = shape == (2, 512, 1024)
        if is_zpad:
            X_f[:, 317:, :] = 0.0
        X = X_f.to(torch.bfloat16).contiguous()

        A_ref = torch.bmm(X, X.mT)
        A_out = triton_batched_syrk_bf16(X, use_tma=True)
        B_ref = torch.baddbmm(A_out, A_out, A_out, beta=-4.7750, alpha=2.0315)
        torch.diagonal(B_ref, dim1=-2, dim2=-1).add_(3.4445)
        B_out = triton_batched_ns_poly_from_A(A_out, 3.4445, -4.7750, 2.0315, use_tma=True)
        torch.cuda.synchronize(device)

        assert torch.equal(A_out, A_out.mT) and torch.equal(B_out, B_out.mT)
        cos_a = float(torch.nn.functional.cosine_similarity(A_out.float().flatten()[None], A_ref.float().flatten()[None]).item())
        cos_b = float(torch.nn.functional.cosine_similarity(B_out.float().flatten()[None], B_ref.float().flatten()[None]).item())
        assert cos_a > 0.99999 and cos_b > 0.99999
        if is_zpad:
            assert torch.all(A_out[:, 317:, :] == 0.0) and torch.all(A_out[:, :, 317:] == 0.0)
            X_next = torch.bmm(B_out, X)
            assert torch.all(X_next[:, 317:, :] == 0.0)

    # 2. End-to-end NorMuonOptimizer auto (TMA SYRK+Poly) vs cublas: 1-CG + tight 12-step weight parity
    torch.manual_seed(8150)
    ps_ref = [
        nn.Parameter(torch.randn(1024, 2048, device=device) * 0.02),
        nn.Parameter(torch.randn(2048, 1024, device=device) * 0.02),
    ]
    ps_auto = [nn.Parameter(p.detach().clone()) for p in ps_ref]
    opt_kw = dict(
        lr=1.05e-3,
        weight_decay=0.025,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="aol",
        nesterov_alpha=0.5,
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_cudagraph=True,
        profile_timings=False,
    )
    opt_ref = NorMuonOptimizer(ps_ref, syrk_ns_mode="cublas", **opt_kw)
    opt_auto = NorMuonOptimizer(ps_auto, syrk_ns_mode="auto", **opt_kw)
    for step in range(1, 13):
        for o in (opt_ref, opt_auto):
            o.param_groups[0]["lr"] = 1.05e-3 * (1.0 - 0.03 * step)
        for pr, pa in zip(ps_ref, ps_auto):
            g = torch.randn_like(pr) * 0.015
            pr.grad = g.clone()
            pa.grad = g.clone()
        opt_ref.step()
        opt_auto.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_auto.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    assert opt_auto._group_plans[0].cg_capture_count == 1
    for pr, pa in zip(ps_ref, ps_auto):
        assert float((pr - pa).abs().max().item()) < 5e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("profile_timings", [False, True])
def test_gen8_okls_tma_staggered_ev1_refresh_and_precision_switch_1cg(profile_timings: bool) -> None:
    torch.manual_seed(8200)
    device = torch.device("cuda")
    # 4 square matrices -> 8 factors in 1 dim bucket -> n_chunks=4 staggered slices of 2 every 6 steps!
    ps_ref = [nn.Parameter(torch.randn(512, 512, device=device) * 0.02) for _ in range(4)]
    ps_g8 = [nn.Parameter(p.detach().clone()) for p in ps_ref]

    base_kw = dict(
        lr=0.02,
        weight_decay=0.015,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        exact_cov_every=1,
        sketch_mode="ortho",
        use_bf16_apply=True,
        normuon_norm=True,
        cautious_wd=True,
        nesterov_alpha=0.5,
        use_cudagraph=True,
        profile_timings=profile_timings,
        sketch_seed=8200,
    )
    opt_ref = OKLSOptimizer(ps_ref, use_tma_syrk=False, staggered_refresh=False, **base_kw)
    opt_g8 = OKLSOptimizer(ps_g8, use_tma_syrk=True, staggered_refresh=True, **base_kw)

    for step in range(1, 29):
        lr_now = 0.02 * (1.0 - 0.015 * step)
        for o in (opt_ref, opt_g8):
            o.param_groups[0]["lr"] = lr_now
        if step == 21:
            assert opt_ref.on_precision_switch() > 0
            assert opt_g8.on_precision_switch() > 0
        for pr, pg in zip(ps_ref, ps_g8):
            g = torch.randn_like(pr) * 0.02
            pr.grad = g.clone()
            pg.grad = g.clone()
        opt_ref.step()
        opt_g8.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_g8.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)

    pl = opt_g8._group_plans[0]
    # exact_cov_every=1 + staggered_refresh=True -> SINGLE CG slot (NOT 2!) even across refreshes + BF16 CD!
    if profile_timings:
        assert pl.steady_phase_capture_count == 1
        assert len(pl.steady_phase_graphs) == 1
    else:
        assert pl.steady_mono_capture_count == 1
        assert len(pl.steady_mono_graphs) == 1
    assert pl.staggered_refresh_count >= 4
    assert pl.refresh_count == 2  # Step 0 warm-start + Step 21 precision-switch flush ONLY
    for db in pl.dim_buckets:
        assert float((db.S - db.S.mT).abs().max().item()) == 0.0

    # High trajectory parity vs non-staggered cuBLAS reference (cos > 0.999)
    for pr, pg in zip(ps_ref, ps_g8):
        cos = float(torch.nn.functional.cosine_similarity(pr.flatten()[None], pg.flatten()[None]).item())
        assert cos >= 0.999, f"Gen8 OKLS TMA+staggered(ev=1) param cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen8_hybrid_w31c_w34_wave4_wave5b_4rank_20step_parity() -> None:
    from concurrent.futures import ThreadPoolExecutor

    torch.manual_seed(8300)
    device = torch.device("cuda")
    world_size = 4

    base_model = _ToySplitPrePostVOSModel(d=512, d_ff=1024, n_layers=4).to(device)
    for p in base_model.parameters():
        if p.ndim == 4:
            p.data = p.data.to(memory_format=torch.channels_last)

    models_ref = [copy.deepcopy(base_model) for _ in range(world_size)]
    models_g8 = [copy.deepcopy(base_model) for _ in range(world_size)]
    for ms in (models_ref, models_g8):
        for m in ms:
            for p_src, p_dst in zip(base_model.parameters(), m.parameters()):
                if p_src.ndim == 4:
                    p_dst.data = p_dst.data.to(memory_format=torch.channels_last)

    def _build_rank_opts(models: list[nn.Module], *, use_g8: bool) -> list[Any]:
        coll = MockCollectiveAllGather(world_size)
        opts = []
        for rank, m in enumerate(models):
            part = _partition_toy_model(m)
            sh = build_sharding_plan(part.matrix_params, rank=rank, world_size=world_size)
            opt = create_optimizer(
                "hyb_norokls_normuon_v3",
                part,
                sharding=sh,
                lr=0.02,
                aux_lr=1e-3,
                weight_decay=0.015,
                embed_weight_decay=0.01,
                betas=(0.9, 0.95),
                eps=1e-8,
                shard_optimizer=True,
                kwargs={
                    "mlp_lr": 1.05e-3,
                    "mlp_wd": 0.025,
                    "mlp_ns_precond": "aol",
                    "aux_conv_lr": 1e-3,
                    "aux_conv_wd": 0.02,
                    "aux_conv_ns_precond": "aol",
                    "aux_corr_lr_scale": 1.5,
                    "nesterov_alpha": 0.5,
                    "sketch_seed": 8300 + rank,
                    "refresh_freq": 16,
                    "exact_cov_every": 1,
                    "staggered_refresh": False,
                    "use_tma_syrk": use_g8,
                    "mlp_syrk_ns_mode": "auto" if use_g8 else "cublas",
                    "split_aux_conv_pre_post": True,
                    "use_cudagraph": False,
                    "mlp_use_cudagraph": False,
                    "aux_conv_use_cudagraph": False,
                    "aux_use_cudagraph": False,
                    "profile_timings": False,
                },
            )
            sp = enable_optimizer_speedups(
                opt,
                sh,
                enable_mlp_cudagraph=False,
                enable_dual_stream=True,
                enable_bf16_pipelined_sync=True,
                default_comm_dtype=torch.bfloat16,
                all_gather_op=coll.make_rank_op(rank),
            )
            opt.sharding = sp
            opts.append(opt)
        return opts

    opts_ref = _build_rank_opts(models_ref, use_g8=False)
    opts_g8 = _build_rank_opts(models_g8, use_g8=True)

    def _run_rank_step(opt: Any, model: nn.Module, grads: list[torch.Tensor]) -> None:
        for p, g in zip(model.parameters(), grads):
            p.grad = g.clone()
        resolve = opt.step_async(defer_trunk_wait=True)
        opt.wait_trunk_ready(zero_matrix_grads=True)
        opt.zero_grad_aux_only()
        resolve()

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        for _step in range(1, 21):
            grads = [torch.randn_like(p) * 0.015 for p in base_model.parameters()]
            for opts, ms in ((opts_ref, models_ref), (opts_g8, models_g8)):
                futs = [pool.submit(_run_rank_step, o, m, grads) for o, m in zip(opts, ms)]
                for f in futs:
                    f.result()
    torch.cuda.synchronize(device)

    # All 4 ranks stay tightly synced (< 5e-4; exact BF16 match on all sharded trunk + post-trunk params),
    # AND Gen 8 matches cuBLAS baseline to < 5e-4!
    sharded_names = {s.name for s in opts_g8[0].sharding.all_specs}
    if opts_g8[0].sharding.aux_conv_sharding is not None:
        sharded_names |= {s.name for s in opts_g8[0].sharding.aux_conv_sharding.all_specs}
    for r in range(1, world_size):
        for (n0, p0), (_, pr) in zip(models_g8[0].named_parameters(), models_g8[r].named_parameters()):
            if n0 in sharded_names:
                assert torch.equal(p0.data.bfloat16(), pr.data.bfloat16()), (
                    f"Sharded param {n0} rank 0 vs rank {r} BF16 mismatch after BF16 all_gather"
                )
            assert float((p0.data - pr.data).abs().max().item()) < 5e-4, (
                f"Param {n0} rank 0 vs rank {r} drifted > 5e-4"
            )
    max_diff = max(
        float((pr.data - pg.data).abs().max().item())
        for pr, pg in zip(models_ref[0].parameters(), models_g8[0].parameters())
    )
    assert max_diff < 5e-4, f"4-rank Hybrid Gen8 Wave4+Wave5B drift too high: {max_diff:.6g}"
    for o in opts_g8:
        for pl in o.matrix_opt.attn_opt._group_plans.values():
            for db in pl.dim_buckets:
                assert float((db.S - db.S.mT).abs().max().item()) == 0.0

    # Also verify full HybridOptimizer W3-1c + W3-4 + Wave4 + Wave5B + staggered(ev=1) single-CG capture!
    class _NoOpHandle:
        def wait(self) -> None:
            return None

    m_cg = copy.deepcopy(base_model)
    for p_src, p_dst in zip(base_model.parameters(), m_cg.parameters()):
        if p_src.ndim == 4:
            p_dst.data = p_dst.data.to(memory_format=torch.channels_last)
    part_cg = _partition_toy_model(m_cg)
    sh_cg = build_sharding_plan(part_cg.matrix_params, rank=0, world_size=world_size)
    opt_cg = create_optimizer(
        "hyb_norokls_normuon_v3",
        part_cg,
        sharding=sh_cg,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.015,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={
            "mlp_lr": 1.05e-3,
            "mlp_wd": 0.025,
            "mlp_ns_precond": "aol",
            "aux_conv_lr": 1e-3,
            "aux_conv_wd": 0.02,
            "aux_conv_ns_precond": "aol",
            "aux_corr_lr_scale": 1.5,
            "nesterov_alpha": 0.5,
            "sketch_seed": 8300,
            "refresh_freq": 16,
            "exact_cov_every": 1,
            "staggered_refresh": True,
            "use_tma_syrk": True,
            "mlp_syrk_ns_mode": "auto",
            "split_aux_conv_pre_post": True,
            "use_cudagraph": True,
            "profile_timings": False,
        },
    )
    sp_cg = enable_optimizer_speedups(
        opt_cg,
        sh_cg,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        enable_bf16_pipelined_sync=True,
        default_comm_dtype=torch.bfloat16,
    )
    sp_cg.sync_phase_async = lambda *a, **k: _NoOpHandle()  # type: ignore[method-assign]
    sp_cg.sync_parameters_async = lambda *a, **k: _NoOpHandle()  # type: ignore[method-assign]
    opt_cg.sharding = sp_cg
    for _step in range(1, 15):
        for p in m_cg.parameters():
            p.grad = torch.randn_like(p) * 0.015
        res = opt_cg.step_async(defer_trunk_wait=True)
        opt_cg.wait_trunk_ready(zero_matrix_grads=True)
        opt_cg.zero_grad_aux_only()
        res()
    torch.cuda.synchronize(device)
    for pl in opt_cg.matrix_opt.attn_opt._group_plans.values():
        assert pl.steady_mono_capture_count == 1
        assert pl.staggered_refresh_count >= 2
        for db in pl.dim_buckets:
            assert float((db.S - db.S.mT).abs().max().item()) == 0.0
    for pl in opt_cg.matrix_opt.mlp_opt._group_plans.values():
        assert pl.cg_capture_count == 1
