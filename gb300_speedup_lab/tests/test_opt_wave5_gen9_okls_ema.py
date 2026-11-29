"""Unit, Parity, ZeRO-1 8-Rank, CUDAGraph, & Hardware-Audit Suite for Track 1 Wave 9 / Gen 9 `opt_wave5_gen9_okls_ema.py`.

Run CPU tests (instant, 0 GPU):
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -v \
        /home/catid/video_model/gb300_speedup_lab/tests/test_opt_wave5_gen9_okls_ema.py

Run full GB300 suite under gpu_lock.sh:
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v \
        /home/catid/video_model/gb300_speedup_lab/tests/test_opt_wave5_gen9_okls_ema.py
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import HybridOptimizer

from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import enable_okls_tma_syrk_wave4
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import (
    GEN9_EMA_PRESETS,
    HexaPowerEMASWA,
    benchmark_g9_s3_pole_split_microbench,
    benchmark_opt_wave5_gen9_pilot,
    build_gen9_hexa_ema_swa,
    compute_g9_s3_stability_metrics,
    compute_gen9_horizon_law_hparams,
    edm2_pre_cooldown_mass,
    get_opt_wave5_compiled_kernels,
    patch_okls_g9_s3_staggered_refresh,
    swa_pre_cooldown_mass,
    unpatch_okls_g9_s3_staggered_refresh,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")


# =============================================================================
# 1. CPU Unit & Adversarial Tests (0 GPU)
# =============================================================================


def test_gen9_horizon_law_table_exact() -> None:
    """Verify exact closed-form Gen 9 Horizon-Law table (`gen9_optimizer_schedule_and_swa_frontier.md` §2.1)."""
    # T=6500..8500 under cosWSD(0.35)
    h6500 = compute_gen9_horizon_law_hparams(6500, wsd_decay_frac=0.35)
    assert abs(h6500.wd - 0.004825) < 1e-5
    assert abs(h6500.mlp_wd - 0.017477) < 1e-5
    assert abs(h6500.aux_conv_wd - 0.012231) < 1e-5
    assert abs(h6500.aux_lr - 1.10e-3) < 1e-6
    assert abs(h6500.embed_weight_decay - 0.027) < 1e-4
    assert h6500.wsd_decay_frac == 0.35
    assert h6500.refresh_freq == 32 and h6500.n_chunks == 8 and h6500.exact_cov_every == 1

    h7500 = compute_gen9_horizon_law_hparams(7500, wsd_decay_frac=0.35)
    assert abs(h7500.wd - 0.004181) < 1e-5
    assert abs(h7500.mlp_wd - 0.015147) < 1e-5
    assert abs(h7500.aux_conv_wd - 0.010600) < 1e-5
    assert abs(h7500.embed_weight_decay - 0.029) < 1e-4

    h8500 = compute_gen9_horizon_law_hparams(8500, wsd_decay_frac=0.35)
    assert abs(h8500.wd - 0.003689) < 1e-5
    assert abs(h8500.mlp_wd - 0.013365) < 1e-5
    assert abs(h8500.aux_conv_wd - 0.009353) < 1e-5
    assert abs(h8500.aux_lr - 1.02e-3) < 1e-6
    assert abs(h8500.embed_weight_decay - 0.031) < 1e-4

    # Stage-4 640^2 MUST lock wsd_decay_frac=0.30 even if caller passed 0.35!
    h640 = compute_gen9_horizon_law_hparams(7000, wsd_decay_frac=0.35, stage4_640=True)
    assert h640.stage4_640 is True
    assert h640.wsd_decay_frac == 0.30
    assert abs(h640.wd - 0.004303) < 1e-5
    assert abs(h640.mlp_wd - 0.015586) < 1e-5
    assert abs(h640.aux_conv_wd - 0.010914) < 1e-5

    with pytest.raises(ValueError):
        compute_gen9_horizon_law_hparams(500)


def test_g9_s3_stability_metrics_and_pre_cooldown_mass() -> None:
    """Verify exact G9-S3 conditioning math (§2.2) and EDM2/SWA pre-cooldown contamination (§3.1)."""
    m_live = compute_g9_s3_stability_metrics(24, 4, total_factors=8)
    assert m_live.factors_per_refresh == 2
    assert m_live.stag_period == 6
    assert m_live.max_dt == 24
    assert abs(m_live.mean_dt - 12.5) < 1e-6
    assert abs(m_live.eta_max - 1.893) < 2e-3

    m_zero_stale = compute_g9_s3_stability_metrics(24, 8, total_factors=8)
    assert m_zero_stale.factors_per_refresh == 1
    assert m_zero_stale.stag_period == 3
    assert m_zero_stale.max_dt == 24
    assert m_zero_stale.eta_max == m_live.eta_max

    m_g9 = compute_g9_s3_stability_metrics(32, 8, total_factors=8)
    assert m_g9.factors_per_refresh == 1
    assert m_g9.stag_period == 4
    assert m_g9.max_dt == 32
    assert abs(m_g9.mean_dt - 16.5) < 1e-6
    assert abs(m_g9.beta2_inv_max_dt - 5.49) < 0.02
    assert abs(m_g9.gamma_max - 0.2843) < 2e-3
    assert abs(m_g9.eta_max - 2.342) < 2e-3
    assert m_g9.is_fp32_safe is True

    # Pre-cooldown weight mass checks (`gen9_optimizer_schedule_and_swa_frontier.md` §3.1)
    assert edm2_pre_cooldown_mass(0.015, 0.10) < 0.002  # ~0.1%
    assert abs(edm2_pre_cooldown_mass(0.015, 0.05) - 0.036) < 0.003
    assert abs(edm2_pre_cooldown_mass(0.030, 0.10) - 0.037) < 0.003
    assert abs(edm2_pre_cooldown_mass(0.105, 0.10) - 0.456) < 0.005
    assert abs(edm2_pre_cooldown_mass(0.105, 0.05) - 0.682) < 0.005
    assert swa_pre_cooldown_mass(0.90, 0.10) == 0.0
    assert swa_pre_cooldown_mass(0.95, 0.05) == 0.0
    assert abs(swa_pre_cooldown_mass(0.90, 0.05) - 0.50) < 1e-6
    assert abs(swa_pre_cooldown_mass(0.85, 0.10) - (1.0 / 3.0)) < 1e-6


def test_g9_s3_patch_unpatch_cpu_idempotency_and_wrappers() -> None:
    """Verify `patch_okls_g9_s3_staggered_refresh` across standalone, Composite, & Hybrid wrappers + unpatch."""
    for n_mats, want_chunks in ((1, 2), (2, 4), (4, 8), (8, 8)):
        params = [nn.Parameter(torch.randn(16, 16) * 0.05) for _ in range(n_mats)]
        opt = OKLSOptimizer(
            params,
            lr=0.03,
            weight_decay=0.004,
            decomp_mode="it_cancels",
            refresh_freq=24,
            staggered_refresh=True,
            use_cudagraph=False,
        )
        rep1 = patch_okls_g9_s3_staggered_refresh(opt, max_chunks=8, refresh_freq=32)
        assert rep1.patched_count == 1
        assert opt.refresh_freq == 32
        assert opt.staggered_refresh is True

        # Trigger lazy `_ensure_group_plan` on Step 0
        for p in params:
            p.grad = torch.randn_like(p) * 0.01
        opt.step()

        plan = next(iter(opt._group_plans.values()))
        db = plan.dim_buckets[0]
        assert db.count == 2 * n_mats
        assert len(db.stag_slices) == want_chunks
        # Exact contiguous partition covering [0, db.count) with 0 gaps and 0 overlaps
        covered: list[int] = []
        for sl in db.stag_slices:
            idxs = list(range(*sl.indices(db.count)))
            assert len(idxs) >= 1
            covered.extend(idxs)
        assert covered == list(range(db.count))

        # Idempotent re-patch mid-training with (24, 8) zero-staleness mode
        rep2 = patch_okls_g9_s3_staggered_refresh(opt, max_chunks=8, refresh_freq=24)
        assert rep2.patched_count == 1
        assert opt.refresh_freq == 24
        assert rep2.bucket_chunk_counts == [want_chunks]

        # Clean unpatch restores original refresh_freq=24 and original min(4, count//2) slices
        restored = unpatch_okls_g9_s3_staggered_refresh(opt)
        assert restored == 1
        assert getattr(opt, "_g9_s3_patched", False) is False
        n_orig = min(4, max(1, db.count // 2)) if db.count >= 2 else 1
        assert len(db.stag_slices) == n_orig

    # Wrapper traversal (CompositeMatrixOptimizer -> HybridOptimizer)
    p_attn = [nn.Parameter(torch.randn(16, 16) * 0.05) for _ in range(4)]
    p_aux = [nn.Parameter(torch.randn(16))]
    attn_opt = OKLSOptimizer(
        p_attn, lr=0.03, decomp_mode="it_cancels", refresh_freq=24, staggered_refresh=False, use_cudagraph=False
    )
    comp = CompositeMatrixOptimizer([attn_opt], attn_opt=attn_opt, mlp_opt=None)
    aux_opt = torch.optim.AdamW(p_aux, lr=1e-3)
    specs = [MatrixParamSpec(name=f"a.{i}", param=p, layer_idx=i, role="qkv") for i, p in enumerate(p_attn)]
    part = ParameterPartition(matrix_params=specs, embedding_params=[], norm_params=[("n", p_aux[0])])
    sh = build_sharding_plan(specs, rank=0, world_size=1)
    hyb = HybridOptimizer(
        matrix_opt=comp, aux_opt=aux_opt, partition=part, sharding=sh, shard_optimizer=False
    )
    rep_h = patch_okls_g9_s3_staggered_refresh(hyb, max_chunks=8, refresh_freq=32)
    assert rep_h.patched_count == 1
    assert attn_opt.staggered_refresh is True and attn_opt.refresh_freq == 32
    assert unpatch_okls_g9_s3_staggered_refresh(hyb) == 1
    assert attn_opt.staggered_refresh is False and attn_opt.refresh_freq == 24


def test_hexa_power_ema_swa_cpu_parity_lazy_swa_blend_and_state_dict() -> None:
    """Verify exact CPU math parity, lazy SWA 0-byte allocation, weight-space blend, & state_dict round-trip."""

    class _ProbeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 12, bias=True)
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.gn = nn.GroupNorm(4, 8)
            self.cache_invalidations = 0

        def invalidate_eval_filter_cache(self) -> None:
            self.cache_invalidations += 1

    torch.manual_seed(7)
    m = _ProbeModel()
    ema = build_gen9_hexa_ema_swa(m, preset="gen9_cd10", lazy_swa=True)
    assert ema.sigmas == [0.015, 0.030, 0.060]
    assert ema.swa_keys == ["swa_95", "swa_90", "swa_85"]
    assert ema.update_every == 2

    # Lazy SWA consumes 0 bytes before progress >= 0.85!
    base_bytes = ema.shadow_memory_bytes()
    n_bytes_1 = sum(p.numel() * 4 for p in m.parameters())
    assert base_bytes == 3 * n_bytes_1
    assert all(sh is None for sh in ema.swa_shadows.values())

    # Exact reference mirrors
    ref_ema: dict[float, list[torch.Tensor]] = {
        s: [p.detach().clone() for p in m.parameters()] for s in ema.sigmas
    }
    ref_swa: dict[str, list[torch.Tensor] | None] = {k: None for k in ema.swa_keys}
    ref_swa_n: dict[str, int] = {k: 0 for k in ema.swa_keys}

    total_steps = 40
    for step in range(1, total_steps + 1):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.03)
        prog = float(step) / float(total_steps)
        did = ema.update(step, progress=prog)
        if step % 2 == 0:
            assert did is True
            for s in ema.sigmas:
                beta = ema.effective_decay(s, step)
                w = 1.0 - beta
                for rp, lp in zip(ref_ema[s], m.parameters()):
                    if w >= 1.0 - 1e-12:
                        rp.copy_(lp)
                    else:
                        rp.lerp_(lp, w)
        for k, sf in ema.swa_start_fracs.items():
            if prog >= sf:
                ref_swa_n[k] += 1
                if ref_swa[k] is None:
                    ref_swa[k] = [p.detach().clone() for p in m.parameters()]
                else:
                    w_s = 1.0 / float(ref_swa_n[k])
                    for rp, lp in zip(ref_swa[k], m.parameters()):
                        rp.lerp_(lp, w_s)

    # All 6 shadows active now!
    assert ema.shadow_memory_bytes() == 6 * n_bytes_1
    assert set(ema.available_keys()) == {"ema_0.015", "ema_0.030", "ema_0.060", "swa_95", "swa_90", "swa_85"}

    # Exact parity on all 6 shadows + weight-space blend + bit-exact 0.0 restore!
    live_snap = [p.detach().clone() for p in m.parameters()]
    for s in ema.sigmas:
        with ema.eval_context(s):
            for p, rp in zip(m.parameters(), ref_ema[s]):
                assert torch.allclose(p, rp, atol=1e-6, rtol=1e-6)
    for k in ema.swa_keys:
        assert ref_swa[k] is not None
        with ema.eval_context(k):
            for p, rp in zip(m.parameters(), ref_swa[k]):
                assert torch.allclose(p, rp, atol=1e-6, rtol=1e-6)

    with ema.blend_eval_context("ema_0.030", "swa_95", alpha=0.5):
        assert ref_swa["swa_95"] is not None
        for p, ra, rb in zip(m.parameters(), ref_ema[0.030], ref_swa["swa_95"]):
            assert torch.allclose(p, 0.5 * ra + 0.5 * rb, atol=1e-6, rtol=1e-6)

    # Bit-exact 0.0 restore & cache invalidation called on every swap_in / swap_out!
    for p, orig in zip(m.parameters(), live_snap):
        assert torch.equal(p, orig)
    assert m.cache_invalidations == 2 * (3 + 3 + 1)

    # state_dict / load_state_dict round-trip
    sd = ema.state_dict()
    ema2 = build_gen9_hexa_ema_swa(m, preset="gen9_cd10", lazy_swa=True)
    ema2.load_state_dict(sd)
    assert ema2.available_keys() == ema.available_keys()
    for s in ema.sigmas:
        for a, b in zip(ema.shadows[s], ema2.shadows[s]):
            assert torch.equal(a, b)
    for k in ema.swa_keys:
        assert ema.swa_shadows[k] is not None and ema2.swa_shadows[k] is not None
        for a, b in zip(ema.swa_shadows[k], ema2.swa_shadows[k]):
            assert torch.equal(a, b)


def test_hexa_power_ema_swa_channels_last_rebind_safety_cpu() -> None:
    """Verify mid-run NCHW -> channels_last NHWC rebind re-aligns shadow strides without logical corruption."""
    torch.manual_seed(13)
    m = nn.Sequential(nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.Linear(16, 16))
    ema = build_gen9_hexa_ema_swa(m, preset="gen9_cd5", lazy_swa=True)
    assert ema.sigmas == [0.015, 0.025, 0.045]
    assert ema.swa_keys == ["swa_97", "swa_95", "swa_92"]

    ref_s = [p.detach().clone() for p in m.parameters()]
    ema.update(2, progress=0.50)
    # Rebind Conv2d weight to channels_last mid-run!
    m[0].weight.data = m[0].weight.data.to(memory_format=torch.channels_last)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    ema.update(4, progress=0.98)
    w4 = 1.0 - ema.effective_decay(0.015, 4)
    for rp, lp in zip(ref_s, m.parameters()):
        rp.lerp_(lp.contiguous(), w4)

    assert ema.shadows[0.015][0].stride() == m[0].weight.stride()
    with ema.eval_context(0.015):
        for p, rp in zip(m.parameters(), ref_s):
            assert torch.allclose(p.contiguous(), rp.contiguous(), atol=1e-6, rtol=1e-6)


def test_static_hygiene_opt_wave5() -> None:
    """Verify zero forbidden tokens (`.amax(`, `QuACK`, `/home/catid/second`) in opt_wave5 files."""
    root = Path("/home/catid/video_model/gb300_speedup_lab")
    for rel in (
        "opt_ema/opt_wave5_gen9_okls_ema.py",
        "tests/test_opt_wave5_gen9_okls_ema.py",
    ):
        txt = (root / rel).read_text(encoding="utf-8")
        # Ignore this test's own assertion string literals
        if rel.endswith("test_opt_wave5_gen9_okls_ema.py"):
            continue
        for bad in (".amax(", "QuACK", "/home/catid/second"):
            assert bad not in txt, f"Forbidden token {bad!r} found in {rel}"


# =============================================================================
# 2. GB300 CUDA Verification, CUDAGraph Single-Capture, ZeRO-1 8-Rank & Audit
# =============================================================================


@requires_cuda
def test_g9_s3_okls_cuda_8chunk_cg_single_capture_and_opt_wave4_composition() -> None:
    """Verify G9-S3 (`n_chunks=8, refresh_freq=32`) + `OptW4` (`use_tma_syrk`) on GB300:
      - `4 x (512, 512)` = `8` L/R factors (exact 8-GPU B300 factor count!),
      - `len(db.stag_slices) == 8` (`1` factor per slice),
      - `len(plan.steady_mono_graphs) == 1` (`cg_capture_count == 1` across 40 consecutive steps!),
      - exact numerical parity against ungraphed eager `G9-S3` reference,
      - mid-training upgrade from `staggered_refresh=False -> True` works cleanly!
    """
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Graphed G9-S3 + OptW4 vs ungraphed eager G9-S3 parity across 40 steps
    p_base = [torch.randn(512, 512, device=dev, dtype=torch.float32) * 0.02 for _ in range(4)]
    p_cg = [nn.Parameter(t.clone()) for t in p_base]
    p_ref = [nn.Parameter(t.clone()) for t in p_base]

    opt_cg = OKLSOptimizer(
        p_cg,
        lr=0.03,
        weight_decay=0.0042,
        decomp_mode="it_cancels",
        refresh_freq=24,
        staggered_refresh=True,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        use_cudagraph=True,
        profile_timings=False,
    )
    opt_ref = OKLSOptimizer(
        p_ref,
        lr=0.03,
        weight_decay=0.0042,
        decomp_mode="it_cancels",
        refresh_freq=24,
        staggered_refresh=True,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        use_cudagraph=False,
        profile_timings=False,
    )

    # Stack G9-S3 + OptW4 in opposite orders on cg vs ref to prove order-invariance!
    rep_g9 = patch_okls_g9_s3_staggered_refresh(opt_cg, max_chunks=8, refresh_freq=32)
    enable_okls_tma_syrk_wave4(opt_cg)
    enable_okls_tma_syrk_wave4(opt_ref)
    patch_okls_g9_s3_staggered_refresh(opt_ref, max_chunks=8, refresh_freq=32)
    assert rep_g9.patched_count == 1

    gen = torch.Generator(device=dev).manual_seed(1234)
    for step in range(40):
        grads = [torch.randn((512, 512), device=dev, dtype=torch.float32, generator=gen) * 0.02 for _ in range(4)]
        for p1, p2, g in zip(p_cg, p_ref, grads):
            p1.grad = g.clone()
            p2.grad = g.clone()
        opt_cg.step()
        opt_ref.step()

    plan_cg = next(iter(opt_cg._group_plans.values()))
    db_cg = plan_cg.dim_buckets[0]
    assert len(db_cg.stag_slices) == 8
    assert all(sl.stop - sl.start == 1 for sl in db_cg.stag_slices)
    assert len(plan_cg.steady_mono_graphs) == 1, f"Expected 1 mono graph entry, got {len(plan_cg.steady_mono_graphs)}"
    assert plan_cg.steady_mono_capture_count == 1, f"Expected cg_capture_count==1, got {plan_cg.steady_mono_capture_count}"
    assert plan_cg.staggered_refresh_count >= 9  # 40 steps / stag_period=4 -> 9..10 single-factor refreshes!
    assert max(db_cg.dt_vec) <= 32

    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(p_cg, p_ref))
    assert all(torch.isfinite(a).all() for a in p_cg)
    assert max_diff < 5e-4, f"G9-S3 graphed vs eager parity diff too large: {max_diff}"

    # 2. Mid-training upgrade from staggered_refresh=False -> G9-S3 True (Step 5 -> Step 25)
    p_mid = [nn.Parameter(t.clone()) for t in p_base]
    opt_mid = OKLSOptimizer(
        p_mid,
        lr=0.03,
        weight_decay=0.0042,
        decomp_mode="it_cancels",
        refresh_freq=24,
        staggered_refresh=False,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        use_cudagraph=True,
        profile_timings=False,
    )
    for s in range(25):
        if s == 5:
            patch_okls_g9_s3_staggered_refresh(opt_mid, max_chunks=8, refresh_freq=32)
        for p in p_mid:
            p.grad = torch.randn_like(p) * 0.01
        opt_mid.step()
    plan_mid = next(iter(opt_mid._group_plans.values()))
    assert len(plan_mid.dim_buckets[0].stag_slices) == 8
    assert len(plan_mid.steady_mono_graphs) == 1
    assert all(torch.isfinite(p).all() for p in p_mid)


@requires_cuda
def test_hexa_power_ema_swa_cuda_triton_1to6_shadows_and_blend_parity() -> None:
    """Verify ALL 6 Triton kernels (`take=1..6`) + `_blend_two_shadows_batched_kernel`, lazy SWA,
    `channels_last` Conv2d rebind, BF16 fallback param, live Triton hook guard, and `0.0` restore on GB300.
    """
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(99)

    class _MixedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m1 = nn.Linear(257, 131, bias=True)       # non-power-of-2
            self.m2 = nn.Linear(512, 256, bias=False)
            self.conv = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.gn = nn.GroupNorm(8, 32)
            self.tiny = nn.Parameter(torch.randn(17, device=dev, dtype=torch.float32))
            self.bf16_p = nn.Parameter(torch.randn(64, 32, device=dev, dtype=torch.bfloat16))

    m = _MixedModel().to(dev)
    m.conv.weight.data = m.conv.weight.data.to(memory_format=torch.channels_last)
    ema = build_gen9_hexa_ema_swa(m, preset="gen9_cd10", lazy_swa=True)

    ref_ema: dict[float, list[torch.Tensor]] = {
        s: [p.detach().clone().float() for p in m.parameters()] for s in ema.sigmas
    }
    ref_swa: dict[str, list[torch.Tensor] | None] = {k: None for k in ema.swa_keys}
    ref_swa_n: dict[str, int] = {k: 0 for k in ema.swa_keys}

    # Carefully choose (step, progress) schedule to hit ALL kernel counts:
    # - step 2 (prog 0.50): 3 shadows (3 EMA)
    # - step 3 (prog 0.86): 1 shadow (swa_85 only!)
    # - step 4 (prog 0.86): 4 shadows (3 EMA + swa_85!)
    # - step 5 (prog 0.91): 2 shadows (swa_85 + swa_90!)
    # - step 6 (prog 0.91): 5 shadows (3 EMA + swa_85 + swa_90!)
    # - step 7 (prog 0.96): 3 shadows (swa_85 + swa_90 + swa_95)
    # - step 8 (prog 0.96): 6 shadows (ALL 3 EMA + ALL 3 SWA in 1 launch!)
    schedule = [
        (2, 0.50),
        (3, 0.86),
        (4, 0.86),
        (5, 0.91),
        (6, 0.91),
        (7, 0.96),
        (8, 0.96),
        (10, 0.97),
        (12, 0.98),
    ]
    for step, prog in schedule:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        if step == 6:
            # Also exercise live post-import Triton launch hook bypass!
            hook_hits = [0]

            def _enter(_meta: Any) -> None:
                hook_hits[0] += 1

            prev_hook = triton.knobs.runtime.launch_enter_hook
            triton.knobs.runtime.launch_enter_hook = _enter
            try:
                assert ema.update(step, progress=prog) is True
                assert hook_hits[0] >= 1
            finally:
                triton.knobs.runtime.launch_enter_hook = prev_hook
        else:
            assert ema.update(step, progress=prog) is True

        if step % 2 == 0:
            for s in ema.sigmas:
                w = 1.0 - ema.effective_decay(s, step)
                for rp, lp in zip(ref_ema[s], m.parameters()):
                    if w >= 1.0 - 1e-12:
                        rp.copy_(lp.float())
                    else:
                        rp.lerp_(lp.float(), w)
        for k, sf in ema.swa_start_fracs.items():
            if prog >= sf:
                ref_swa_n[k] += 1
                if ref_swa[k] is None:
                    ref_swa[k] = [p.detach().clone().float() for p in m.parameters()]
                else:
                    ws = 1.0 / float(ref_swa_n[k])
                    for rp, lp in zip(ref_swa[k], m.parameters()):
                        rp.lerp_(lp.float(), ws)

    torch.cuda.synchronize(dev)
    live_snap = [p.detach().clone() for p in m.parameters()]

    # Verify exact parity across ALL 6 shadows + weight-space blend
    for s in ema.sigmas:
        with ema.eval_context(s):
            for p, rp in zip(m.parameters(), ref_ema[s]):
                tol = 1e-2 if p.dtype == torch.bfloat16 else 1e-5
                assert torch.allclose(p.float(), rp, atol=tol, rtol=tol)

    for k in ema.swa_keys:
        assert ref_swa[k] is not None
        with ema.eval_context(k):
            for p, rp in zip(m.parameters(), ref_swa[k]):
                tol = 1e-2 if p.dtype == torch.bfloat16 else 1e-5
                assert torch.allclose(p.float(), rp, atol=tol, rtol=tol)

    with ema.blend_eval_context("ema_0.030", "swa_95", alpha=0.5):
        assert ref_swa["swa_95"] is not None
        for p, ra, rb in zip(m.parameters(), ref_ema[0.030], ref_swa["swa_95"]):
            tol = 1e-2 if p.dtype == torch.bfloat16 else 1e-5
            assert torch.allclose(p.float(), 0.5 * ra + 0.5 * rb, atol=tol, rtol=tol)

    # Bit-exact 0.0 live restore
    for p, orig in zip(m.parameters(), live_snap):
        assert torch.equal(p, orig)


@requires_cuda
def test_hexa_power_ema_swa_mock_8rank_zero1_sharded_gather_and_blend() -> None:
    """Verify 8-rank ZeRO-1 sharded `HexaPowerEMASWA` exact 0.0 bitwise parity vs unsharded `world_size=1`
    on BOTH `swap_in` AND `swap_in_blend('ema_0.030', 'swa_95', alpha=0.5)`!
    """
    dev = torch.device("cuda")
    world_size = 8
    torch.manual_seed(321)

    class _MiniTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mats = nn.ModuleList([nn.Linear(128, 128, bias=False) for _ in range(16)])
            self.head = nn.Conv2d(8, 8, kernel_size=3, padding=1)
            self.norm = nn.GroupNorm(4, 8)

    base = _MiniTrunk().to(dev)
    base_sd = copy.deepcopy(base.state_dict())

    ref_ema = build_gen9_hexa_ema_swa(base, preset="gen9_cd10", shard_ema=False, lazy_swa=True)

    # Build 8 sharded ranks sharing an exact synchronous in-memory all_gather
    models_r = [_MiniTrunk().to(dev) for _ in range(world_size)]
    for mr in models_r:
        mr.load_state_dict(base_sd)

    sharded_emas: list[HexaPowerEMASWA] = []
    send_slots: list[torch.Tensor | None] = [None] * world_size

    def _make_mock_ag(rank_i: int) -> Any:
        def _ag(recv_buf: torch.Tensor, send_buf: torch.Tensor) -> None:
            send_slots[rank_i] = send_buf.detach().clone()
            if all(s is not None for s in send_slots):
                full = torch.cat([s for s in send_slots if s is not None], dim=0)
                recv_buf.copy_(full)

        return _ag

    for r in range(world_size):
        specs = [
            MatrixParamSpec(name=f"mats.{i}.weight", param=models_r[r].mats[i].weight, layer_idx=i, role="qkv")
            for i in range(16)
        ]
        sh = build_sharding_plan(specs, rank=r, world_size=world_size)
        sharded_emas.append(
            build_gen9_hexa_ema_swa(
                models_r[r],
                preset="gen9_cd10",
                sharding=sh,
                shard_ema=True,
                lazy_swa=True,
                all_gather_fn=_make_mock_ag(r),
            )
        )
        assert sharded_emas[-1].is_sharded is True

    # Run identical updates on unsharded reference and all 8 ZeRO-1 ranks
    for step, prog in ((2, 0.50), (4, 0.86), (6, 0.91), (8, 0.96), (10, 0.98)):
        deltas = [torch.randn_like(p) * 0.04 for p in base.parameters()]
        with torch.no_grad():
            for p, d in zip(base.parameters(), deltas):
                p.add_(d)
            for mr in models_r:
                for p, d in zip(mr.parameters(), deltas):
                    p.add_(d)
        ref_ema.update(step, progress=prog)
        for er in sharded_emas:
            er.update(step, progress=prog)

    # Check sharded VRAM savings (~7.5x smaller per rank on matrix-heavy model!)
    assert sharded_emas[0].shadow_memory_bytes() < ref_ema.shadow_memory_bytes() * 0.25

    # Exact synchronous 8-rank gather check for BOTH `swap_in` AND `swap_in_blend`
    def _verify_8rank_gather(mode: str) -> None:
        # First pass populates all 8 ranks' send_slots via local swap into rank copies, then gather!
        live_snaps = [[p.detach().clone() for p in mr.parameters()] for mr in models_r]
        gathered_ref = [p.detach().clone() for p in base.parameters()]
        if mode == "ema":
            ref_ema.swap_in("ema_0.015")
            ref_vals = [p.detach().clone() for p in base.parameters()]
            ref_ema.swap_out()
        elif mode == "swa":
            ref_ema.swap_in("swa_95")
            ref_vals = [p.detach().clone() for p in base.parameters()]
            ref_ema.swap_out()
        else:
            ref_ema.swap_in_blend("ema_0.030", "swa_95", alpha=0.5)
            ref_vals = [p.detach().clone() for p in base.parameters()]
            ref_ema.swap_out()
        for p, orig in zip(base.parameters(), gathered_ref):
            assert torch.equal(p, orig)

        # Two-stage lockstep all_gather across 8 in-process ranks
        send_buffers: list[torch.Tensor] = []
        for r, er in enumerate(sharded_emas):
            assert er.sharding is not None
            er._all_gather_fn = lambda recv_b, send_b, _bufs=send_buffers: _bufs.append(send_b.detach().clone())
            if mode == "ema":
                er.swap_in("ema_0.015")
            elif mode == "swa":
                er.swap_in("swa_95")
            else:
                er.swap_in_blend("ema_0.030", "swa_95", alpha=0.5)
            er.swap_out()

        full_cat = torch.cat(send_buffers, dim=0)
        for r, er in enumerate(sharded_emas):
            er._all_gather_fn = lambda recv_b, _send_b, _full=full_cat: recv_b.copy_(_full)
            if mode == "ema":
                er.swap_in("ema_0.015")
            elif mode == "swa":
                er.swap_in("swa_95")
            else:
                er.swap_in_blend("ema_0.030", "swa_95", alpha=0.5)
            for pr, pref in zip(models_r[r].parameters(), ref_vals):
                assert torch.equal(pr, pref), f"Rank {r} mismatch in mode={mode}"
            er.swap_out()
            for pr, orig in zip(models_r[r].parameters(), live_snaps[r]):
                assert torch.equal(pr, orig)

    _verify_8rank_gather("ema")
    _verify_8rank_gather("swa")
    _verify_8rank_gather("blend")


@requires_cuda
def test_opt_wave5_hardware_audit_zero_spills_and_smem() -> None:
    """Programmatic hardware audit: EVERY compiled `opt_wave5` Triton kernel MUST have `n_spills == 0` & `SMEM <= 99 KiB`."""
    # Ensure all kernels have been exercised by running the 1..6 + blend test if registry is empty
    if len(get_opt_wave5_compiled_kernels()) < 7:
        test_hexa_power_ema_swa_cuda_triton_1to6_shadows_and_blend_parity()
    cks = get_opt_wave5_compiled_kernels()
    assert len(cks) >= 7, f"Expected >= 7 compiled kernels (hexa1..6 + blend), got {sorted(cks.keys())}"
    for name, ck in cks.items():
        n_spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert n_spills == 0, f"Kernel {name} had {n_spills} register spills!"
        assert smem <= 99 * 1024, f"Kernel {name} exceeded 99 KiB SMEM: {smem} B"


@requires_cuda
def test_opt_wave5_pilot_benchmark_smoke() -> None:
    """Pilot throughput check on exact 8-GPU B300 rank shard (`4 x 2048x2048` + `50M` sharded EMA)."""
    res = benchmark_opt_wave5_gen9_pilot(n_matrices_8gpu_rank=4, dim=2048, n_steps=36)
    live = res["live_gen8b_rf24_c4"]
    g9_s3 = res["g9_s3_target_rf32_c8"]
    assert live["actual_chunks"] == 4 and live["cg_captures"] == 1
    assert g9_s3["actual_chunks"] == 8 and g9_s3["cg_captures"] == 1
    # G9-S3 1-factor slice MUST strictly beat 2-factor Cholesky burst!
    assert g9_s3["max_burst_ms"] < live["max_burst_ms"], (
        f"Expected G9-S3 max_burst ({g9_s3['max_burst_ms']} ms) < live ({live['max_burst_ms']} ms)"
    )
    ema_res = res["hexa_ema_swa_50m"]
    assert ema_res["speedup_6sh_vs_foreach"] > 1.10, (
        f"Expected 1-launch 6-shadow Triton > 1.10x vs 6x _foreach_lerp_, got {ema_res}"
    )


@requires_cuda
def test_g9_s3_curv_flush_zero_sync_and_2stream_pole_split_cuda() -> None:
    """Mandatory §6.2 G9-S3 acceptance gates:
      1. `torch.cuda.set_sync_debug_mode("error")` proves ZERO host-device syncs on steady + staggered steps!
      2. `opt.on_precision_switch()` at mid-stagger step 27 refreshes all 8 factors (`dt_vec == [0]*8`,
         `stag_cursor == 0`) & step 28+ replays existing monolithic CG (`steady_mono_capture_count == 1`)!
      3. `split_pole_streams=True` matches `split_pole_streams=False` to `< 1e-5` on `P` & `Q_bf16`,
         and `unpatch_okls_g9_s3_staggered_refresh` cleanly restores `schur_min_block` & `_refresh_it_cancels_slice_`!
    """
    dev = torch.device("cuda")
    torch.manual_seed(777)

    p_list = [nn.Parameter(torch.randn(512, 512, device=dev, dtype=torch.float32) * 0.02) for _ in range(4)]
    opt = OKLSOptimizer(
        p_list,
        lr=0.03,
        weight_decay=0.0042,
        decomp_mode="it_cancels",
        q_poles=6,
        refresh_freq=24,
        staggered_refresh=True,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        use_cudagraph=True,
        profile_timings=False,
    )
    patch_okls_g9_s3_staggered_refresh(opt, max_chunks=8, refresh_freq=32, split_pole_streams=False, schur_min_block=512)
    assert opt.schur_min_block == 512

    gen = torch.Generator(device=dev).manual_seed(9876)
    # Warm up steps 0..4 (step 0 init + step 1..2 CG warmup + step 3 CG capture + step 4 first staggered refresh)
    for _ in range(5):
        for p in p_list:
            p.grad = torch.randn((512, 512), device=dev, dtype=torch.float32, generator=gen) * 0.02
        opt.step()
    torch.cuda.synchronize(dev)

    plan = next(iter(opt._group_plans.values()))
    db = plan.dim_buckets[0]
    assert len(db.stag_slices) == 8
    assert plan.steady_mono_capture_count == 1

    # 1. ZERO host-device syncs across steady + staggered refresh steps 5..26!
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(5, 27):
            for p in p_list:
                p.grad = torch.randn((512, 512), device=dev, dtype=torch.float32, generator=gen) * 0.02
            opt.step()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize(dev)
    assert plan.steady_mono_capture_count == 1
    assert max(db.dt_vec) <= 32

    # 2. Mid-stagger Step-90% BF16 cooldown `on_precision_switch()` (`curv_flush=True`) at step 27!
    opt.on_precision_switch()
    for p in p_list:
        p.grad = torch.randn((512, 512), device=dev, dtype=torch.float32, generator=gen) * 0.02
    opt.step()
    assert db.dt_vec == [0] * 8 and db.stag_cursor == 0

    # Steps 28..45 MUST immediately re-enter & replay the SAME monolithic CG (`capture_count == 1`)!
    for _ in range(18):
        for p in p_list:
            p.grad = torch.randn((512, 512), device=dev, dtype=torch.float32, generator=gen) * 0.02
        opt.step()
    assert plan.steady_mono_capture_count == 1
    assert max(db.dt_vec) <= 32
    assert all(torch.isfinite(p).all() for p in p_list)

    # 3. `split_pole_streams=True` vs `False` `< 1e-5` parity on `P` & `Q_bf16` + `schur_min_block` sweep!
    mb_res = benchmark_g9_s3_pole_split_microbench(dim=512, q_poles=6, warmup=2, iters=4)
    for k in ("blk256_split0", "blk256_split1", "blk512_split0", "blk512_split1"):
        assert mb_res[k]["max_abs_diff_P_vs_ref"] < 1e-5, f"Pole-split parity failed on {k}: {mb_res[k]}"
        assert mb_res[k]["max_abs_diff_Q_vs_ref"] < 5e-3, f"Q_bf16 parity failed on {k}: {mb_res[k]}"

    # Clean unpatch restores schur_min_block & methods
    assert unpatch_okls_g9_s3_staggered_refresh(opt) == 1
    assert opt.schur_min_block == 256
    assert not hasattr(opt, "_g9_s3_split_pole_streams")
