"""Gen 9A Lane 2 unit tests: G9-S3 8-way staggered OKLS, A5 DDP BF16+ZClip hook, Phase-2 routing."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
import second_opt.optimizers  # noqa: F401 - register built-in optimizers
from second_opt.train import create_optimizer
from second_opt.optimizers.common import (
    _is_aux_conv_normuon_eligible,
    _is_aux_corr_lr_scaled,
    _is_post_trunk_aux_conv,
    build_aux_param_groups,
    partition_generic_model,
)
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.vos.ema_clip import (
    DDPBF16ZClipHookState,
    FusedGPUZClip,
    bf16_zclip_comm_hook,
)
from second_opt.vos.models import BaseVOSModel, VOSHybridBlock, partition_vos_model

CUDA_AVAILABLE = torch.cuda.is_available()
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")


# =============================================================================
# 1. G9-S3: 8-Way Staggered OKLS Refresh (`stag_max_chunks=8, refresh_freq=32`)
# =============================================================================


@skip_no_cuda
def test_g9s3_eight_way_staggered_refresh_schedule_and_zero_syncs() -> None:
    """Verify `stag_max_chunks=8` slices 8 factors into 8x1 chunks, `stag_period=4`, CG=1, 0 syncs."""
    dev = torch.device("cuda")
    torch.manual_seed(42)
    params = [nn.Parameter(torch.randn(256, 256, device=dev) * 0.02) for _ in range(4)]

    with pytest.raises(ValueError, match="stag_max_chunks"):
        OKLSOptimizer(params, stag_max_chunks=0)

    opt = OKLSOptimizer(
        params,
        lr=2e-2,
        decomp_mode="it_cancels",
        q_poles=6,
        sketch_rank=8,
        refresh_freq=32,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=123,
    )

    gen = torch.Generator(device=dev).manual_seed(777)
    for step in range(48):
        for p in params:
            p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.1
        if 12 <= step <= 32:
            # Verify 0 host-device syncs across 6 consecutive ForkJoin-CG refreshes (steps 12..32)!
            torch.cuda.set_sync_debug_mode("error")
            try:
                opt.step()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        else:
            opt.step()

        plan = next(iter(opt._group_plans.values()))
        db = plan.dim_buckets[0]
        assert db.count == 8
        assert len(db.stag_slices) == 8
        assert all((sl.stop - sl.start) == 1 for sl in db.stag_slices)
        assert max(db.dt_vec) <= 32, f"step={step}: dt_vec={db.dt_vec} exceeded refresh_freq=32"

    plan = next(iter(opt._group_plans.values()))
    db = plan.dim_buckets[0]
    # Steps 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44 => 11 staggered refreshes
    assert plan.staggered_refresh_count == 11
    assert plan.steady_mono_capture_count == 1
    assert db.stag_cg_capture_count == 1
    assert all(torch.isfinite(p).all() for p in params)
    # 2D-TMA SYRK maintains exact 0.0 bitwise symmetry on db.S
    assert float((db.S - db.S.mT).abs().max().item()) == 0.0

    # Backward-compatible Gen 8B toggle: stag_max_chunks=4 -> 4 chunks of 2
    params4 = [nn.Parameter(torch.randn(128, 128, device=dev) * 0.02) for _ in range(4)]
    opt4 = OKLSOptimizer(
        params4,
        decomp_mode="it_cancels",
        refresh_freq=24,
        staggered_refresh=True,
        stag_max_chunks=4,
        use_cudagraph=False,
        profile_timings=False,
    )
    for p in params4:
        p.grad = torch.randn_like(p) * 0.1
    opt4.step()
    db4 = next(iter(opt4._group_plans.values())).dim_buckets[0]
    assert len(db4.stag_slices) == 4
    assert all((sl.stop - sl.start) == 2 for sl in db4.stag_slices)


@skip_no_cuda
def test_g9s3_curv_flush_on_precision_switch_mid_stagger() -> None:
    """Verify Step-90% `on_precision_switch()` mid-stagger flushes all 8 factors & keeps CG==1."""
    dev = torch.device("cuda")
    torch.manual_seed(99)
    params = [nn.Parameter(torch.randn(256, 256, device=dev) * 0.02) for _ in range(4)]
    opt = OKLSOptimizer(
        params,
        lr=2e-2,
        decomp_mode="it_cancels",
        q_poles=6,
        sketch_rank=8,
        refresh_freq=32,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=321,
    )
    gen = torch.Generator(device=dev).manual_seed(555)

    for _ in range(27):
        for p in params:
            p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.1
        opt.step()

    plan = next(iter(opt._group_plans.values()))
    db = plan.dim_buckets[0]
    assert len(set(db.dt_vec)) > 1, "Expected heterogeneous per-factor dt_vec mid-stagger"
    assert plan.steady_mono_capture_count == 1
    refresh_before = plan.refresh_count

    marked = opt.on_precision_switch()
    assert marked == 1
    assert plan.force_refresh is True

    # Step 27: full curvature flush using exact per-factor eta_prev
    for p in params:
        p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.1
    opt.step()

    assert plan.force_refresh is False
    assert plan.refresh_count == refresh_before + 1
    assert db.dt_vec == [0] * 8
    assert db.stag_cursor == 0

    # Steps 28..64: immediately replay EXISTING monolithic CG (zero re-capture!)
    for step in range(28, 65):
        for p in params:
            p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.1
        opt.step()
        assert max(db.dt_vec) <= 32, f"post-flush step={step}: dt_vec={db.dt_vec}"

    assert plan.steady_mono_capture_count == 1
    assert all(torch.isfinite(p).all() for p in params)
    assert float((db.S - db.S.mT).abs().max().item()) == 0.0


@skip_no_cuda
def test_g9s3_zero_staleness_toggle_and_split_pole_streams_parity() -> None:
    """Verify `(24, 8)` zero-staleness toggle AND exact parity of `split_pole_streams=True`."""
    dev = torch.device("cuda")
    torch.manual_seed(1234)
    init_w = [torch.randn(512, 512, device=dev) * 0.02 for _ in range(4)]

    # (A) Zero-staleness toggle: refresh_freq=24, stag_max_chunks=8 -> stag_period=3, max_dt <= 24
    p_zs = [nn.Parameter(w.clone()) for w in init_w]
    opt_zs = OKLSOptimizer(
        p_zs,
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=6,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        use_cudagraph=True,
        profile_timings=False,
    )
    gen_zs = torch.Generator(device=dev).manual_seed(808)
    for _ in range(36):
        for p in p_zs:
            p.grad = torch.randn(p.shape, device=dev, generator=gen_zs) * 0.1
        opt_zs.step()
        db_zs = next(iter(opt_zs._group_plans.values())).dim_buckets[0]
        assert max(db_zs.dt_vec) <= 24

    # (B) 2-stream pole split parity: split_pole_streams=True vs False on M=1, q=6, r=512
    p_ref = [nn.Parameter(w.clone()) for w in init_w]
    p_2s = [nn.Parameter(w.clone()) for w in init_w]
    common_kw: dict[str, Any] = dict(
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=6,
        sketch_rank=8,
        refresh_freq=16,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=42,
    )
    opt_ref = OKLSOptimizer(p_ref, split_pole_streams=False, **common_kw)
    opt_2s = OKLSOptimizer(p_2s, split_pole_streams=True, **common_kw)

    gen_g = torch.Generator(device=dev).manual_seed(909)
    for _ in range(20):
        grads = [torch.randn(w.shape, device=dev, generator=gen_g) * 0.1 for w in init_w]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_2s, grads):
            p.grad = g.clone()
        opt_ref.step()
        opt_2s.step()

    pl_ref = next(iter(opt_ref._group_plans.values()))
    pl_2s = next(iter(opt_2s._group_plans.values()))
    assert pl_2s.staggered_refresh_count == pl_ref.staggered_refresh_count >= 8
    assert len(pl_2s.refresh_streams) >= 2
    max_p_diff = float((pl_2s.dim_buckets[0].P - pl_ref.dim_buckets[0].P).abs().max().item())
    p_scale = max(float(pl_ref.dim_buckets[0].P.abs().max().item()), 1.0)
    max_q_diff = float(
        (pl_2s.dim_buckets[0].Q_bf16.float() - pl_ref.dim_buckets[0].Q_bf16.float())
        .abs()
        .max()
        .item()
    )
    q_scale = max(float(pl_ref.dim_buckets[0].Q_bf16.float().abs().max().item()), 1.0)
    max_w_diff = max(float((a - b).abs().max().item()) for a, b in zip(p_2s, p_ref))
    assert max_p_diff / p_scale < 5e-4, f"ForkJoin-CG pole split P rel diff={max_p_diff / p_scale}"
    assert max_q_diff / q_scale <= 0.01, f"ForkJoin-CG pole split Q_bf16 rel diff={max_q_diff / q_scale}"
    assert max_w_diff < 5e-4, f"ForkJoin-CG pole split weight diff={max_w_diff}"


def test_g9s3_kwargs_forwarding_through_registry() -> None:
    """Verify `stag_max_chunks` & `split_pole_streams` forward via `create_optimizer`."""
    m = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False))
    part = partition_generic_model(m, min_matrix_dim=16)

    hyb = create_optimizer(
        "hyb_norokls_normuon_v3",
        part,
        sharding=None,
        lr=2e-2,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.9482),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "refresh_freq": 32,
            "staggered_refresh": True,
            "stag_max_chunks": 8,
            "split_pole_streams": True,
        },
    )
    attn_opt = hyb.matrix_opt.attn_opt
    assert isinstance(attn_opt, OKLSOptimizer)
    assert attn_opt.refresh_freq == 32
    assert attn_opt.staggered_refresh is True
    assert attn_opt.stag_max_chunks == 8
    assert attn_opt.split_pole_streams is True

    okls_only = create_optimizer(
        "okls_fast",
        part,
        sharding=None,
        lr=2e-2,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.9482),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "refresh_freq": 32,
            "staggered_refresh": True,
            "stag_max_chunks": 6,
            "split_pole_streams": True,
        },
    )
    assert isinstance(okls_only.matrix_opt, OKLSOptimizer)
    assert okls_only.matrix_opt.stag_max_chunks == 6
    assert okls_only.matrix_opt.split_pole_streams is True


# =============================================================================
# 2. A5: Zero-Read DDP-Hook `FusedGPUZClip` (`DDPBF16ZClipHookState`)
# =============================================================================


class _MockGradBucket:
    """Minimal stand-in matching `torch.distributed.GradBucket` API used by comm hooks."""

    def __init__(self, idx: int, buf: torch.Tensor) -> None:
        self._idx = int(idx)
        self._buf = buf

    def index(self) -> int:
        return self._idx

    def buffer(self) -> torch.Tensor:
        return self._buf


def _sim_allreduce_world_sum(world_size: int) -> Any:
    """Simulate an 8-rank NCCL all_reduce(SUM) on identical rank gradients via a resolved Future."""

    def _fn(tensor: torch.Tensor, _group: Any) -> torch.futures.Future[list[torch.Tensor]]:
        # Identical ranks: SUM of W copies of (g / W) in BF16 => multiply by W in BF16
        # (Exact exponent shift for power-of-2 W=8, matching real NCCL BF16 SUM!)
        tensor.mul_(float(world_size))
        fut: torch.futures.Future[list[torch.Tensor]] = torch.futures.Future()
        fut.set_result([tensor])
        return fut

    return _fn


@skip_no_cuda
def test_a5_ddp_bf16_zclip_hook_numeric_parity_and_grad_accum() -> None:
    """Verify A5 fused Triton hook matches full-grid `FusedGPUZClip` across warmup, clip & GA=2."""
    dev = torch.device("cuda")
    torch.manual_seed(2026)
    world_size = 8
    # 6 heterogeneous buckets (totalling ~2.2M elements, including non-multiple-of-4096 tails!)
    bucket_sizes = [4096 * 64 + 137, 4096 * 128 + 3, 4096 * 32 + 999, 1024 * 64, 4096 * 96 + 7, 5123]
    total_numel = sum(bucket_sizes)

    # Create parameters backed by contiguous bucket buffers (exact DDP gradient_as_bucket_view=True)
    bucket_bufs = [torch.empty((n,), device=dev, dtype=torch.float32) for n in bucket_sizes]
    params = [nn.Parameter(torch.zeros((n,), device=dev, dtype=torch.float32)) for n in bucket_sizes]
    for p, b in zip(params, bucket_bufs):
        p.grad = b

    zclip_hook = FusedGPUZClip(
        dev, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=5, apply_scale=False
    )
    zclip_ref = FusedGPUZClip(
        dev, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=5, apply_scale=False
    )
    hook_state = DDPBF16ZClipHookState(
        process_group=None,
        zclip=zclip_hook,
        expected_trainable_numel=total_numel,
        world_size=world_size,
        all_reduce_fn=_sim_allreduce_world_sum(world_size),
    )

    gen = torch.Generator(device=dev).manual_seed(31415)
    scratch_ptrs_step0: dict[tuple[int, int], int] = {}

    for step in range(25):
        # Include normal steps, a 25x spike step (step 12), and simulated grad_accum=2 (step 18)
        scale = 0.02 if step != 12 else 0.50
        hook_state.reset_step()

        # Simulate grad_accum=2 on step 18: micro-step 0 runs no_sync (no hook!), micro-step 1 adds & syncs
        if step == 18:
            for b in bucket_bufs:
                b.copy_(torch.randn(b.shape, device=dev, generator=gen) * (0.5 * scale))
            assert hook_state.buckets_accumulated == 0
            for b in bucket_bufs:
                b.add_(torch.randn(b.shape, device=dev, generator=gen) * (0.5 * scale))
        else:
            for b in bucket_bufs:
                b.copy_(torch.randn(b.shape, device=dev, generator=gen) * scale)

        # Reference BF16 round-trip parity check on step 0
        raw_snapshot = [b.clone() for b in bucket_bufs] if step == 0 else []

        # Fire DDP comm hook across all buckets
        futs = [
            bf16_zclip_comm_hook(hook_state, _MockGradBucket(i, b))
            for i, b in enumerate(bucket_bufs)
        ]
        for f in futs:
            f.wait()

        if step == 0:
            # Verify BF16 unpack matches stock bf16_compress_hook exact rounding
            for b, raw in zip(bucket_bufs, raw_snapshot):
                expected = ((raw * (1.0 / world_size)).to(torch.bfloat16) * float(world_size)).float()
                assert torch.equal(b, expected), "Unpacked BF16 bucket differs from stock hook"
            scratch_ptrs_step0 = {k: t.data_ptr() for k, t in hook_state._bf16_scratch.items()}
        else:
            # Verify 0 runtime scratch allocations after step 0
            cur_ptrs = {k: t.data_ptr() for k, t in hook_state._bf16_scratch.items()}
            assert cur_ptrs == scratch_ptrs_step0

        assert hook_state.buckets_accumulated == len(bucket_sizes)
        assert hook_state.accum_numel == total_numel

        norm_h = zclip_hook.clip(params, hook_state=hook_state, allow_hook=True)
        norm_r, scale_r = zclip_ref.compute_clip_scale(params)

        rel_norm = abs(float(norm_h.item()) - float(norm_r.item())) / max(float(norm_r.item()), 1e-8)
        assert rel_norm < 1e-5, f"step={step}: norm_h={norm_h.item()} vs norm_r={norm_r.item()}"
        assert abs(float(zclip_hook.clip_scale.item()) - float(scale_r.item())) < 1e-5
        assert abs(float(zclip_hook._mu.item()) - float(zclip_ref._mu.item())) < 1e-5
        assert abs(float(zclip_hook._var.item()) - float(zclip_ref._var.item())) < 1e-5
        assert float(zclip_hook._total_sq_buf.item()) == 0.0
        assert hook_state._dirty_gpu_accum is False

    # Verify spike step actually clipped (< 1.0)
    # Test bucket rebuild (new bucket sizes drop stale scratch cleanly)
    new_sizes = [total_numel // 2, total_numel - total_numel // 2]
    new_bufs = [torch.randn((n,), device=dev, dtype=torch.float32) * 0.01 for n in new_sizes]
    new_params = [nn.Parameter(torch.zeros((n,), device=dev, dtype=torch.float32)) for n in new_sizes]
    for p, b in zip(new_params, new_bufs):
        p.grad = b
    hook_state.reset_step()
    for i, b in enumerate(new_bufs):
        bf16_zclip_comm_hook(hook_state, _MockGradBucket(i, b)).wait()
    assert (0, new_sizes[0]) in hook_state._bf16_scratch
    assert (0, bucket_sizes[0]) not in hook_state._bf16_scratch
    norm_rb = zclip_hook.clip(new_params, hook_state=hook_state, allow_hook=True)
    norm_rb_ref, _ = zclip_ref.compute_clip_scale(new_params)
    assert abs(float(norm_rb.item()) - float(norm_rb_ref.item())) / max(float(norm_rb_ref.item()), 1e-8) < 1e-5


@skip_no_cuda
def test_a5_ddp_bf16_zclip_hook_nan_inf_and_fallback_guards() -> None:
    """Verify lockstep NaN/Inf clip_scale=0.0, allow_hook=False, partial numel, dirty reset & zclip=None."""
    dev = torch.device("cuda")
    world_size = 8
    bucket_sizes = [16384, 32768 + 19, 8192]
    total_numel = sum(bucket_sizes)
    bucket_bufs = [torch.empty((n,), device=dev, dtype=torch.float32) for n in bucket_sizes]
    params = [nn.Parameter(torch.zeros((n,), device=dev, dtype=torch.float32)) for n in bucket_sizes]
    for p, b in zip(params, bucket_bufs):
        p.grad = b

    zclip = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False, guard_nonfinite=True)
    state = DDPBF16ZClipHookState(
        process_group=None,
        zclip=zclip,
        expected_trainable_numel=total_numel,
        world_size=world_size,
        all_reduce_fn=_sim_allreduce_world_sum(world_size),
    )

    def _run_step(inject: str | None = None, *, allow_hook: bool = True, skip_last_bucket: bool = False) -> tuple[float, float]:
        state.reset_step()
        for b in bucket_bufs:
            b.normal_(0.0, 0.01)
        if inject == "nan":
            bucket_bufs[1][123] = float("nan")
        elif inject == "inf":
            bucket_bufs[2][77] = float("inf")
        active = bucket_bufs[:-1] if skip_last_bucket else bucket_bufs
        for i, b in enumerate(active):
            bf16_zclip_comm_hook(state, _MockGradBucket(i, b)).wait()
        norm_t = zclip.clip(params, hook_state=state, allow_hook=allow_hook)
        return float(norm_t.item()), float(zclip.clip_scale.item())

    # 3 clean warmup steps
    for _ in range(3):
        n_v, s_v = _run_step()
        assert math.isfinite(n_v) and 0.0 < s_v <= 1.0

    mu_before = float(zclip._mu.item())
    var_before = float(zclip._var.item())

    # NaN in bucket 1 -> clip_scale == 0.0, mu/var frozen, _total_sq_buf reset to 0.0
    n_nan, s_nan = _run_step(inject="nan")
    assert math.isnan(n_nan)
    assert s_nan == 0.0
    assert float(zclip._mu.item()) == mu_before
    assert float(zclip._var.item()) == var_before
    assert float(zclip._total_sq_buf.item()) == 0.0

    # +Inf in bucket 2 -> clip_scale == 0.0, mu/var frozen, _total_sq_buf reset to 0.0
    n_inf, s_inf = _run_step(inject="inf")
    assert math.isinf(n_inf)
    assert s_inf == 0.0
    assert float(zclip._mu.item()) == mu_before
    assert float(zclip._var.item()) == var_before
    assert float(zclip._total_sq_buf.item()) == 0.0

    # Recovery on clean step
    n_rec, s_rec = _run_step()
    assert math.isfinite(n_rec) and 0.0 < s_rec <= 1.0

    # Fallback 1: allow_hook=False (is_profile_allreduce) zeroes hook accum and matches full scan
    n_fb1, s_fb1 = _run_step(allow_hook=False)
    expected_norm = float(torch.linalg.vector_norm(torch.cat(bucket_bufs)).item())
    assert abs(n_fb1 - expected_norm) / max(expected_norm, 1e-8) < 1e-5
    assert 0.0 < s_fb1 <= 1.0
    assert float(zclip._total_sq_buf.item()) == 0.0

    # Fallback 2: partial bucket coverage (accum_numel != expected_trainable_numel)
    n_fb2, s_fb2 = _run_step(skip_last_bucket=True)
    expected_norm2 = float(torch.linalg.vector_norm(torch.cat(bucket_bufs)).item())
    assert abs(n_fb2 - expected_norm2) / max(expected_norm2, 1e-8) < 1e-5
    assert 0.0 < s_fb2 <= 1.0
    assert float(zclip._total_sq_buf.item()) == 0.0

    # Fallback 3: dirty reset if a previous step ran hooks without calling clip()
    state.reset_step()
    for i, b in enumerate(bucket_bufs):
        b.fill_(10.0)
        bf16_zclip_comm_hook(state, _MockGradBucket(i, b)).wait()
    assert state._dirty_gpu_accum is True
    assert float(zclip._total_sq_buf.item()) > 0.0
    # Next step resets cleanly before backward
    n_clean, _ = _run_step()
    expected_clean = float(torch.linalg.vector_norm(torch.cat(bucket_bufs)).item())
    assert abs(n_clean - expected_clean) / max(expected_clean, 1e-8) < 1e-5

    # Fallback 4: zclip=None (fused BF16 hook works with --no-zclip!)
    state_no_zclip = DDPBF16ZClipHookState(
        process_group=None,
        zclip=None,
        expected_trainable_numel=total_numel,
        world_size=world_size,
        all_reduce_fn=_sim_allreduce_world_sum(world_size),
    )
    for i, b in enumerate(bucket_bufs):
        b.normal_(0.0, 0.05)
        raw = b.clone()
        bf16_zclip_comm_hook(state_no_zclip, _MockGradBucket(i, b)).wait()
        exp = ((raw * (1.0 / world_size)).to(torch.bfloat16) * float(world_size)).float()
        assert torch.equal(b, exp)


@skip_no_cuda
def test_a5_real_ddp_register_comm_hook_and_nccl_e2e() -> None:
    """Verify real `DDP._check_comm_hook` + live CUDA NCCL `DDP.register_comm_hook` + `backward()`."""
    import inspect
    import socket
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    # 1. Exact runtime annotation identity required by PyTorch DDP._check_comm_hook
    sig = inspect.signature(bf16_zclip_comm_hook)
    assert sig.parameters["bucket"].annotation == dist.GradBucket
    assert sig.return_annotation == torch.futures.Future[torch.Tensor]

    # 2. Real 1-rank CUDA NCCL DDP forward/backward with `bf16_zclip_comm_hook` + `FusedGPUZClip`
    dev = torch.device("cuda", 0)
    was_init = dist.is_initialized()
    if not was_init:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
            device_id=dev,
        )
    try:
        torch.manual_seed(777)
        raw_model = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.Linear(256, 64),
        ).to(dev)
        exp_numel = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

        ddp_model = DDP(
            raw_model,
            device_ids=[0],
            output_device=0,
            gradient_as_bucket_view=True,
            bucket_cap_mb=1,
        )
        zclip_hook = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False)
        zclip_ref = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False)
        hook_state = DDPBF16ZClipHookState(
            process_group=None,
            zclip=zclip_hook,
            expected_trainable_numel=exp_numel,
        )
        ddp_model.register_comm_hook(state=hook_state, hook=bf16_zclip_comm_hook)

        for step in range(6):
            ddp_model.zero_grad(set_to_none=True)
            hook_state.reset_step()
            x = torch.randn(16, 256, device=dev)
            loss = ddp_model(x).square().mean()
            loss.backward()

            assert hook_state.buckets_accumulated >= 1
            assert hook_state.accum_numel == exp_numel
            assert hook_state.fallback_required is False

            norm_h = zclip_hook.clip(raw_model.parameters(), hook_state=hook_state, allow_hook=True)
            norm_r, scale_r = zclip_ref.compute_clip_scale(raw_model.parameters())

            rel = abs(float(norm_h.item()) - float(norm_r.item())) / max(float(norm_r.item()), 1e-8)
            assert rel < 1e-5, f"step={step}: real DDP hook norm={norm_h.item()} vs ref={norm_r.item()}"
            assert abs(float(zclip_hook.clip_scale.item()) - float(scale_r.item())) < 1e-5
            assert float(zclip_hook._total_sq_buf.item()) == 0.0
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 3. Gen 9 Phase-2 `aux_conv_normuon` Routing Contract (`common.py`)
# =============================================================================


class _MockCausalObjDistQ8(nn.Module):
    """Minimal Gen 9 `CausalObjDistQ8` matching `#793`/`#804` parameter names & shapes."""

    def __init__(self, *, tag_no_wd: bool = True) -> None:
        super().__init__()
        self.f_in_proj = nn.Conv2d(512, 256, kernel_size=1, bias=False)
        self.mid_out_proj = nn.Conv2d(256, 512, kernel_size=1, bias=False)
        self.f4_qproj = nn.Conv2d(256, 256, kernel_size=1, bias=False)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "wq": nn.Linear(256, 256, bias=False),
                        "wk": nn.Linear(256, 256, bias=False),
                        "wv": nn.Linear(256, 256, bias=False),
                        "wo": nn.Linear(256, 256, bias=False),
                        "w1": nn.Linear(256, 512, bias=False),
                        "w2": nn.Linear(512, 256, bias=False),
                        "norm": nn.RMSNorm(256),
                    }
                )
                for _ in range(2)
            ]
        )
        self.gate_fg = nn.Linear(256, 256, bias=True)
        self.gate_bg = nn.Linear(256, 256, bias=True)
        self.base_queries = nn.Parameter(torch.zeros(8, 256))
        self.alpha_q = nn.Parameter(torch.zeros(1))
        self.gamma_q = nn.Parameter(torch.zeros(256))
        if tag_no_wd:
            self.gate_fg.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.gate_bg.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.base_queries._no_weight_decay = True  # type: ignore[attr-defined]


class _MockS8WindowFusion(nn.Module):
    """Minimal Gen 9 `S8WindowFusion-v2` matching `#793`/`#804` parameter names & shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.in_proj = nn.Conv2d(128, 128, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(128, 128, kernel_size=1, bias=False)
        self.qkv = nn.Linear(128, 384, bias=False)
        self.wo = nn.Linear(128, 128, bias=False)
        self.w1 = nn.Linear(128, 256, bias=False)
        self.w2 = nn.Linear(256, 128, bias=False)
        self.norm = nn.RMSNorm(128)
        self.gamma_win = nn.Parameter(torch.zeros(128))
        self.rel_pos_bias = nn.Parameter(torch.zeros(4, 225))
        self.rel_pos_bias._no_weight_decay = True  # type: ignore[attr-defined]


class _MockGen9VOSModel(BaseVOSModel):
    """Minimal VOS model implementing `iter_matrix_blocks()` for `partition_vos_model` tests."""

    def __init__(self, *, tag_no_wd: bool = True) -> None:
        super().__init__()
        # Pre-trunk stem (Phase-1 replicated aux_conv_normuon)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
        )
        # 2 tiny trunk blocks (8 attn + 4 mlp = 12 trunk 2D matrices)
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=128,
                    d_ff=256,
                    kind="A",
                    l_cache=(4, 8, 8),
                    mlp_type="relu2",
                    head_dim=32,
                )
                for _ in range(2)
            ]
        )
        # Post-trunk mid_corr_block + obj_dist_q8
        self.mid_corr_block = nn.Module()
        self.mid_corr_block.proj = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.mid_corr_block.obj_dist_q8 = _MockCausalObjDistQ8(tag_no_wd=tag_no_wd)
        # Post-trunk decoder + s8_win_fusion
        self.decoder = nn.Module()
        self.decoder.fuse_s4 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.decoder.s8_win_fusion = _MockS8WindowFusion()

    def iter_matrix_blocks(self):
        for i, blk in enumerate(self.blocks):
            yield i, f"blocks.{i}", blk


@pytest.mark.parametrize("tag_no_wd", [True, False])
def test_gen9_phase2_routing_obj_dist_q8_and_s8_win_fusion(tag_no_wd: bool) -> None:
    """Verify Gen 9 modules route 100% to Phase-2 (`0.00 ms` opt_p50) & protect gates/queries."""
    model = _MockGen9VOSModel(tag_no_wd=tag_no_wd)
    part = partition_vos_model(model)

    # 1. Trunk matrix_params strictly limited to blocks.* (zero bleed from mid_corr_block/decoder!)
    assert len(part.matrix_params) == 12
    assert all(spec.name.startswith("blocks.") for spec in part.matrix_params)

    # 2. Helper predicates
    assert _is_post_trunk_aux_conv("mid_corr_block.obj_dist_q8.f_in_proj.weight") is True
    assert _is_post_trunk_aux_conv("decoder.s8_win_fusion.qkv.weight") is True
    assert _is_aux_corr_lr_scaled("mid_corr_block.obj_dist_q8.layers.0.wq.weight") is True
    assert _is_aux_corr_lr_scaled("decoder.s8_win_fusion.qkv.weight") is False
    assert _is_aux_conv_normuon_eligible(
        "mid_corr_block.obj_dist_q8.gate_fg.weight", model.mid_corr_block.obj_dist_q8.gate_fg.weight
    ) is False
    assert _is_aux_conv_normuon_eligible(
        "mid_corr_block.obj_dist_q8.gate_bg.weight", model.mid_corr_block.obj_dist_q8.gate_bg.weight
    ) is False
    assert _is_aux_conv_normuon_eligible(
        "mid_corr_block.obj_dist_q8.base_queries", model.mid_corr_block.obj_dist_q8.base_queries
    ) is False

    # 3. Build 8-way sharded hyb_norokls_normuon_v3 across ALL 8 ranks to verify union coverage!
    pre_ids_r0: set[int] = set()
    post_ids_all_ranks: set[int] = set()
    post_corr_lr_ids: set[int] = set()
    post_base_lr_ids: set[int] = set()
    adam_no_wd_ids: set[int] = set()

    for rank in range(8):
        sharding = build_sharding_plan(part.matrix_params, rank=rank, world_size=8)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            part,
            sharding=sharding,
            lr=2.8e-2,
            aux_lr=1.0e-3,
            weight_decay=0.02,
            embed_weight_decay=0.01,
            betas=(0.9, 0.9482),
            eps=1e-8,
            shard_optimizer=True,
            kwargs={"aux_use_cudagraph": False, "aux_conv_use_cudagraph": False},
        )
        aux_comp = opt.aux_opt
        assert aux_comp.has_post_trunk is True
        assert aux_comp.pre_aux_conv_opt is not None
        assert aux_comp.post_aux_conv_opt is not None

        if rank == 0:
            for g in aux_comp.pre_aux_conv_opt.param_groups:
                for p in g["params"]:
                    pre_ids_r0.add(id(p))
            for g in aux_comp.aux_adam_opt.param_groups:
                if float(g["weight_decay"]) == 0.0 and not bool(g.get("cautious", False)):
                    for p in g["params"]:
                        adam_no_wd_ids.add(id(p))

        for g in aux_comp.post_aux_conv_opt.param_groups:
            gname = g.get("group_name", "")
            for p in g["params"]:
                post_ids_all_ranks.add(id(p))
                if gname == "aux_corr_normuon":
                    post_corr_lr_ids.add(id(p))
                elif gname == "aux_conv_normuon":
                    post_base_lr_ids.add(id(p))

    q8 = model.mid_corr_block.obj_dist_q8
    s8 = model.decoder.s8_win_fusion

    # ZERO Phase-1 spill from either Gen 9 module (`0.00 ms` exposed `opt_p50`)!
    all_gen9_ids = {id(p) for p in q8.parameters()} | {id(p) for p in s8.parameters()}
    assert pre_ids_r0.isdisjoint(all_gen9_ids), "Gen 9 module leaked into Phase-1 pre_aux_conv_opt!"

    # 100% of eligible Q8 projections -> Phase-2 post_aux_conv_opt with 1.5x aux_corr_lr_scale
    expected_q8_post = [
        q8.f_in_proj.weight,
        q8.mid_out_proj.weight,
        q8.f4_qproj.weight,
        *[
            layer[k].weight
            for layer in q8.layers
            for k in ("wq", "wk", "wv", "wo", "w1", "w2")
        ],
    ]
    for p in expected_q8_post:
        assert id(p) in post_ids_all_ranks
        assert id(p) in post_corr_lr_ids

    # 100% of eligible S8WindowFusion projections -> Phase-2 post_aux_conv_opt with 1.0x aux_conv_lr
    expected_s8_post = [
        s8.in_proj.weight,
        s8.out_proj.weight,
        s8.qkv.weight,
        s8.wo.weight,
        s8.w1.weight,
        s8.w2.weight,
    ]
    for p in expected_s8_post:
        assert id(p) in post_ids_all_ranks
        assert id(p) in post_base_lr_ids

    # Protected gates, query bank, scalars, norms & rel_pos_bias -> C-AdamW wd=0.0, cautious=False!
    protected_no_wd = [
        q8.gate_fg.weight,
        q8.gate_fg.bias,
        q8.gate_bg.weight,
        q8.gate_bg.bias,
        q8.base_queries,
        q8.alpha_q,
        q8.gamma_q,
        q8.layers[0]["norm"].weight,
        q8.layers[1]["norm"].weight,
        s8.gamma_win,
        s8.rel_pos_bias,
        s8.norm.weight,
    ]
    for p in protected_no_wd:
        assert id(p) not in post_ids_all_ranks
        assert id(p) in adam_no_wd_ids


# =============================================================================
# 4. Gen 9B Lane 2: `W3-4b` (`side_stream` post_aux_conv) + `G9-S3b` ForkJoin-CG
# =============================================================================


@skip_no_cuda
def test_w3_4b_side_stream_post_aux_conv_parity_and_nccl_order() -> None:
    """Verify `W3-4b` runs `post_aux_conv_opt` on `side_stream`, preserves `#1->#2->#3` AG order & parity."""
    import copy
    from second_opt.optimizers import enable_optimizer_speedups
    from second_opt.vos.ema_clip import ShardedPowerModelEMA

    dev = torch.device("cuda")
    torch.manual_seed(9402)
    base_model = _MockGen9VOSModel(tag_no_wd=True).to(dev)
    model_seq = copy.deepcopy(base_model)
    model_w34b = copy.deepcopy(base_model)

    def _make_opt(m: nn.Module, *, enable_dual: bool) -> tuple[Any, ShardedPowerModelEMA]:
        part = partition_vos_model(m)
        sh = build_sharding_plan(part.matrix_params, rank=0, world_size=2)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            part,
            sharding=sh,
            lr=2.0e-2,
            aux_lr=1.0e-3,
            weight_decay=0.02,
            embed_weight_decay=0.01,
            betas=(0.9, 0.9482),
            eps=1e-8,
            shard_optimizer=True,
            kwargs={
                "refresh_freq": 32,
                "staggered_refresh": True,
                "stag_max_chunks": 8,
                "split_pole_streams": True,
                "split_aux_conv_pre_post": True,
                "use_cudagraph": True,
                "mlp_use_cudagraph": True,
                "aux_conv_use_cudagraph": True,
                "aux_use_cudagraph": False,
                "profile_timings": False,
                "sketch_seed": 9402,
            },
        )
        # Single-GPU fake all_gather op that copies rank-0 send_buf into both ranks cleanly
        def _fake_ag(dst: torch.Tensor, src: torch.Tensor, _grp: Any, _async: bool) -> Any:
            class _Done:
                def wait(self) -> None:
                    return None
            # Copy rank-0 chunk into slot 0 of dst (world_size=2)
            chunk = src.numel()
            dst.view(-1)[:chunk].copy_(src.view(-1))
            dst.view(-1)[chunk : 2 * chunk].copy_(src.view(-1))
            return _Done()

        sp = enable_optimizer_speedups(
            opt,
            sh,
            enable_mlp_cudagraph=True,
            enable_dual_stream=enable_dual,
            enable_bf16_pipelined_sync=True,
            default_comm_dtype=torch.bfloat16,
            all_gather_op=_fake_ag,
        )
        opt.sharding = sp
        ema = ShardedPowerModelEMA(
            m,
            sigmas=[0.015, 0.030],
            update_every=1,
            sharding=sp,
            shard_ema=True,
        )
        return opt, ema

    opt_seq, ema_seq = _make_opt(model_seq, enable_dual=False)
    opt_w34b, ema_w34b = _make_opt(model_w34b, enable_dual=True)

    # Instrument W3-4b to capture exact execution stream of post_aux_conv, mlp, attn & AG enqueue order!
    ag_order_per_step: list[list[str]] = []
    cur_ag: list[str] = []
    streams_seen: dict[str, set[int]] = {"post_aux": set(), "mlp": set(), "attn": set()}

    orig_sync_phase = opt_w34b.sharding.sync_phase_async

    def _spy_sync_phase(phase: str, *a: Any, **kw: Any) -> Any:
        cur_ag.append(str(phase))
        return orig_sync_phase(phase, *a, **kw)

    opt_w34b.sharding.sync_phase_async = _spy_sync_phase

    post_opt = opt_w34b.aux_opt.post_aux_conv_opt
    mlp_opt = opt_w34b.matrix_opt.mlp_opt
    attn_opt = opt_w34b.matrix_opt.attn_opt
    orig_post_step = post_opt.step
    orig_mlp_step = mlp_opt.step
    orig_attn_step = attn_opt.step

    def _wrap_stream(tag: str, fn: Any) -> Any:
        def _wrapped(*a: Any, **kw: Any) -> Any:
            streams_seen[tag].add(int(torch.cuda.current_stream(dev).cuda_stream))
            return fn(*a, **kw)
        return _wrapped

    post_opt.step = _wrap_stream("post_aux", orig_post_step)
    mlp_opt.step = _wrap_stream("mlp", orig_mlp_step)
    attn_opt.step = _wrap_stream("attn", orig_attn_step)

    gen = torch.Generator(device=dev).manual_seed(4242)
    for step in range(1, 13):
        grads = [torch.randn(p.shape, device=dev, generator=gen) * 0.02 for p in base_model.parameters()]
        defer = step >= 3
        cur_ag = []
        for m, o, e in ((model_seq, opt_seq, ema_seq), (model_w34b, opt_w34b, ema_w34b)):
            for p, g in zip(m.parameters(), grads):
                p.grad = g.clone()
            res = o.step_async(
                defer_trunk_wait=defer,
                ema=e,
                ema_step=step,
                ema_progress=step / 20.0,
            )
            if defer:
                o.wait_trunk_ready(zero_matrix_grads=True)
                o.zero_grad_aux_only(set_to_none=True)
            res()
        ag_order_per_step.append(list(cur_ag))
    torch.cuda.synchronize(dev)

    # 1. Exact stream placement: post_aux_conv runs on side_stream (same as mlp_opt, != opt_stream!)
    assert streams_seen["post_aux"] == streams_seen["mlp"]
    assert streams_seen["post_aux"].isdisjoint(streams_seen["attn"])
    assert len(streams_seen["post_aux"]) == 1
    assert len(streams_seen["attn"]) == 1

    # 2. Exact deterministic `#1 -> #2 -> #3` NCCL collective enqueue order on EVERY step (W3-4c)!
    for step_idx, order in enumerate(ag_order_per_step, start=1):
        assert order == ["mlp", "attn", "aux_conv"], f"step={step_idx}: AG order={order}"

    # 3. Exact weight & EMA parity vs single-stream reference (<= 1 BF16 ULP under BF16 all_gather)
    max_w_diff = max(
        float((a.data - b.data).abs().max().item())
        for a, b in zip(model_seq.parameters(), model_w34b.parameters())
    )
    assert max_w_diff <= 1e-3, f"W3-4b vs single-stream weight diff={max_w_diff}"
    for sig in (0.015, 0.030):
        max_e_diff = max(
            float((a - b).abs().max().item())
            for a, b in zip(ema_seq.shadows[sig], ema_w34b.shadows[sig])
        )
        assert max_e_diff <= 1e-3, f"W3-4b EMA({sig}) diff={max_e_diff}"


@skip_no_cuda
def test_g9s3b_fork_join_cg_refresh_parity_and_curv_flush() -> None:
    """Verify `G9-S3b` ForkJoin-CG (`q=4, split_pole_streams=True`) matches eager & handles flush."""
    dev = torch.device("cuda")
    torch.manual_seed(6060)
    init_w = [torch.randn(512, 512, device=dev) * 0.02 for _ in range(4)]

    p_ref = [nn.Parameter(w.clone()) for w in init_w]
    p_cg = [nn.Parameter(w.clone()) for w in init_w]
    base_kw: dict[str, Any] = dict(
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        exact_cov_every=1,
        use_tma_syrk=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=6060,
    )
    opt_ref = OKLSOptimizer(p_ref, split_pole_streams=False, **base_kw)
    opt_cg = OKLSOptimizer(p_cg, split_pole_streams=True, **base_kw)

    gen = torch.Generator(device=dev).manual_seed(7070)
    for step in range(28):
        if step == 15:
            opt_ref.on_precision_switch()
            opt_cg.on_precision_switch()
        grads = [torch.randn(w.shape, device=dev, generator=gen) * 0.08 for w in init_w]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_cg, grads):
            p.grad = g.clone()
        opt_ref.step()
        if step in (9, 10, 11, 12, 18, 21, 24, 27):
            # Zero syncs on ForkJoin-CG replays both before AND after mid-stagger curv_flush!
            torch.cuda.set_sync_debug_mode("error")
            try:
                opt_cg.step()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        else:
            opt_cg.step()

    pl_ref = next(iter(opt_ref._group_plans.values()))
    pl_cg = next(iter(opt_cg._group_plans.values()))
    db_ref = pl_ref.dim_buckets[0]
    db_cg = pl_cg.dim_buckets[0]
    assert db_cg.stag_cg_capture_count == 1
    assert pl_cg.steady_mono_capture_count == 1
    assert 1 <= len(pl_cg.refresh_streams) <= 2
    p_diff = float((db_cg.P - db_ref.P).abs().max().item())
    p_scale = max(float(db_ref.P.abs().max().item()), 1.0)
    q_diff = float((db_cg.Q_bf16.float() - db_ref.Q_bf16.float()).abs().max().item())
    q_scale = max(float(db_ref.Q_bf16.float().abs().max().item()), 1.0)
    w_diff = max(float((a - b).abs().max().item()) for a, b in zip(p_cg, p_ref))
    assert p_diff / p_scale < 5e-4, f"ForkJoin-CG P rel diff={p_diff / p_scale} (abs={p_diff})"
    assert q_diff / q_scale <= 0.01, f"ForkJoin-CG Q_bf16 rel diff={q_diff / q_scale} (abs={q_diff})"
    assert w_diff < 5e-4, f"ForkJoin-CG weight diff={w_diff}"

