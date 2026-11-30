"""Gen 10A Lane 2 unit tests: G9-S3c zero-lag BG refresh, G9-S3b-fix, rf=24->32->48, W3-4c, A5-cpp."""

from __future__ import annotations

import copy
import math
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from second_opt.distributed import build_sharding_plan
import second_opt.optimizers  # noqa: F401 - register built-in optimizers
from second_opt.optimizers import enable_optimizer_speedups
from second_opt.optimizers.common import partition_generic_model
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import create_optimizer
from second_opt.vos.ema_clip import (
    DDPBF16ZClipCppHookState,
    DDPBF16ZClipHookState,
    FusedGPUZClip,
    ShardedPowerModelEMA,
    bf16_zclip_comm_hook,
    register_bf16_zclip_comm_hook,
)
from second_opt.vos.models import BaseVOSModel, VOSHybridBlock, partition_vos_model

CUDA_AVAILABLE = torch.cuda.is_available()
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")


# =============================================================================
# 1. G9-S3c Zero-Lag BG Pre-Refresh, Hyper-Q Cap & #888 rf=24->32->48 Annealing
# =============================================================================


@skip_no_cuda
def test_g9_s3c_zero_lag_parity_vs_inline_and_zero_syncs() -> None:
    """Verify G9-S3c post-replay snapshot + BG Cholesky matches inline refresh with 0-step lag & 0 syncs."""
    dev = torch.device("cuda")
    torch.manual_seed(10101)
    init_w = [torch.randn(512, 512, device=dev) * 0.02 for _ in range(4)]

    p_ref = [nn.Parameter(w.clone()) for w in init_w]
    p_bg = [nn.Parameter(w.clone()) for w in init_w]
    common_kw: dict[str, Any] = dict(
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
        split_pole_streams=True,
        max_refresh_streams=1,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=10101,
    )
    opt_ref = OKLSOptimizer(p_ref, bg_staggered_refresh=False, **common_kw)
    opt_bg = OKLSOptimizer(p_bg, bg_staggered_refresh=True, **common_kw)

    gen = torch.Generator(device=dev).manual_seed(20202)
    ev_pre_trunk = torch.cuda.Event()

    for step in range(28):
        grads = [torch.randn(w.shape, device=dev, generator=gen) * 0.08 for w in init_w]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_bg, grads):
            p.grad = g.clone()

        opt_ref.step()

        # Simulate _on_pre_trunk() launching queued G9-S3c refresh BEFORE Step `step` optimizer runs
        ev_pre_trunk.record(torch.cuda.current_stream(dev))
        if 10 <= step <= 26:
            torch.cuda.set_sync_debug_mode("error")
            try:
                opt_bg.launch_pending_bg_refresh(after_event=ev_pre_trunk)
                opt_bg.step()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        else:
            opt_bg.launch_pending_bg_refresh(after_event=ev_pre_trunk)
            opt_bg.step()

    torch.cuda.synchronize(dev)
    pl_ref = next(iter(opt_ref._group_plans.values()))
    pl_bg = next(iter(opt_bg._group_plans.values()))
    db_ref = pl_ref.dim_buckets[0]
    db_bg = pl_bg.dim_buckets[0]

    assert pl_bg.bg_refresh_count == pl_ref.staggered_refresh_count >= 9
    assert pl_bg.staggered_refresh_count == pl_ref.staggered_refresh_count
    assert pl_bg.steady_mono_capture_count == 1
    assert db_bg.stag_bg_cg_capture_count == 1
    assert db_bg.stag_cg_capture_count == 0  # inline stag CG never needed!
    assert pl_bg.bg_refresh_stream is not None
    assert len(pl_bg.refresh_streams) == 0  # single low-priority bg stream only!
    assert db_bg.dt_vec == db_ref.dt_vec

    # Exact 0-step lag numerical parity!
    p_diff = float((db_bg.P - db_ref.P).abs().max().item())
    p_scale = max(float(db_ref.P.abs().max().item()), 1.0)
    w_diff = max(float((a - b).abs().max().item()) for a, b in zip(p_bg, p_ref))
    assert p_diff / p_scale < 1e-5, f"G9-S3c P rel diff={p_diff / p_scale}"
    assert w_diff < 1e-5, f"G9-S3c weight diff={w_diff}"
    opt_bg.close()


@skip_no_cuda
def test_g9_s3c_standalone_fallback_and_precision_switch_mid_bg() -> None:
    """Verify standalone auto-fallback without pre_trunk hook AND safe mid-BG `on_precision_switch()`."""
    dev = torch.device("cuda")
    torch.manual_seed(30303)
    init_w = [torch.randn(256, 256, device=dev) * 0.02 for _ in range(4)]

    # (A) Standalone fallback when launch_pending_bg_refresh() is NEVER called
    p_ref = [nn.Parameter(w.clone()) for w in init_w]
    p_fb = [nn.Parameter(w.clone()) for w in init_w]
    kw = dict(
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        split_pole_streams=True,
        max_refresh_streams=2,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=30303,
    )
    opt_ref = OKLSOptimizer(p_ref, bg_staggered_refresh=False, **kw)
    opt_fb = OKLSOptimizer(p_fb, bg_staggered_refresh=True, **kw)

    gen = torch.Generator(device=dev).manual_seed(40404)
    for _ in range(16):
        grads = [torch.randn(w.shape, device=dev, generator=gen) * 0.08 for w in init_w]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_fb, grads):
            p.grad = g.clone()
        opt_ref.step()
        opt_fb.step()  # never calls launch_pending_bg_refresh!

    pl_fb = next(iter(opt_fb._group_plans.values()))
    pl_ref = next(iter(opt_ref._group_plans.values()))
    assert pl_fb.bg_refresh_count == 0
    assert pl_fb.staggered_refresh_count == pl_ref.staggered_refresh_count >= 5
    w_diff = max(float((a - b).abs().max().item()) for a, b in zip(p_fb, p_ref))
    assert w_diff < 5e-4, f"Standalone BG fallback diff={w_diff}"

    # (B) Mid-BG-refresh on_precision_switch() cleanly discards in-flight slice & preserves CG==1
    p_sw = [nn.Parameter(w.clone()) for w in init_w]
    opt_sw = OKLSOptimizer(p_sw, bg_staggered_refresh=True, **kw)
    gen_sw = torch.Generator(device=dev).manual_seed(50505)
    for step in range(36):
        opt_sw.launch_pending_bg_refresh()
        if step == 15:
            # Step 14 enqueued for step 15 (15 % 3 == 0), launch just fired -> now force full flush!
            pl_sw = next(iter(opt_sw._group_plans.values()))
            assert pl_sw.dim_buckets[0].stag_bg_pending is not None
            assert pl_sw.dim_buckets[0].stag_bg_pending.launched is True
            marked = opt_sw.on_precision_switch()
            assert marked == 1
            assert pl_sw.dim_buckets[0].stag_bg_pending.discard is True
        for p in p_sw:
            p.grad = torch.randn(p.shape, device=dev, generator=gen_sw) * 0.08
        opt_sw.step()
        if step == 15:
            pl_sw = next(iter(opt_sw._group_plans.values()))
            assert pl_sw.force_refresh is False
            assert pl_sw.dim_buckets[0].dt_vec == [0] * 8
            assert pl_sw.dim_buckets[0].stag_cursor == 0

    pl_sw = next(iter(opt_sw._group_plans.values()))
    assert pl_sw.steady_mono_capture_count == 1
    assert all(torch.isfinite(p).all() for p in p_sw)
    opt_sw.close()


@skip_no_cuda
def test_g9_s3c_rf_anneal_24_32_48_zero_recapture_and_hyperq_cap() -> None:
    """Verify #888 `set_refresh_freq(24->32->48)` keeps CG==1, zero double-triggers & caps streams <= 2."""
    dev = torch.device("cuda")
    torch.manual_seed(60606)
    params = [nn.Parameter(torch.randn(256, 256, device=dev) * 0.02) for _ in range(4)]

    # (A) Hyper-Q stream cap on q_poles=6 inline refresh
    opt_cap = OKLSOptimizer(
        [nn.Parameter(torch.randn(256, 256, device=dev) * 0.02) for _ in range(4)],
        decomp_mode="it_cancels",
        q_poles=6,
        refresh_freq=16,
        staggered_refresh=True,
        stag_max_chunks=8,
        split_pole_streams=True,
        max_refresh_streams=2,
        bg_staggered_refresh=False,
        use_cudagraph=True,
        profile_timings=False,
    )
    for _ in range(8):
        for p in opt_cap.param_groups[0]["params"]:
            p.grad = torch.randn_like(p) * 0.05
        opt_cap.step()
    pl_cap = next(iter(opt_cap._group_plans.values()))
    assert len(pl_cap.refresh_streams) == 2

    # (B) Dynamic rf=24 -> 32 -> 48 annealing under G9-S3c with CG==1
    opt = OKLSOptimizer(
        params,
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        staggered_refresh=True,
        stag_max_chunks=8,
        bg_staggered_refresh=True,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=60606,
    )
    gen = torch.Generator(device=dev).manual_seed(70707)
    for step in range(60):
        if step == 20:
            old_rf = opt.set_refresh_freq(32)
            assert old_rf == 24
        elif step == 40:
            old_rf = opt.set_refresh_freq(48)
            assert old_rf == 32
        opt.launch_pending_bg_refresh()
        for p in params:
            p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.08
        opt.step()
        db = next(iter(opt._group_plans.values())).dim_buckets[0]
        assert max(db.dt_vec) <= opt.refresh_freq + 8

    pl = next(iter(opt._group_plans.values()))
    db = pl.dim_buckets[0]
    assert pl.steady_mono_capture_count == 1, "set_refresh_freq must NOT recapture steady_mono_graph!"
    assert db.stag_bg_cg_capture_count == 1
    assert pl.bg_refresh_count >= 12
    assert all(torch.isfinite(p).all() for p in params)
    opt.close()


def test_gen10_okls_kwargs_and_hybrid_forwarding() -> None:
    """Verify `max_refresh_streams`, `bg_staggered_refresh`, `set_refresh_freq`, `launch_pending_bg_refresh`."""
    m = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False))
    part = partition_generic_model(m, min_matrix_dim=16)

    with pytest.raises(ValueError, match="max_refresh_streams"):
        OKLSOptimizer(list(m.parameters()), max_refresh_streams=0)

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
            "refresh_freq": 24,
            "staggered_refresh": True,
            "stag_max_chunks": 8,
            "max_refresh_streams": 2,
            "bg_staggered_refresh": True,
        },
    )
    attn_opt = hyb.matrix_opt.attn_opt
    assert isinstance(attn_opt, OKLSOptimizer)
    assert attn_opt.max_refresh_streams == 2
    assert attn_opt.bg_staggered_refresh is True

    hyb.set_refresh_freq(32)
    assert attn_opt.refresh_freq == 32
    hyb.set_okls_refresh_freq(48)
    assert attn_opt.refresh_freq == 48
    assert hyb.launch_pending_bg_refresh() == 0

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
            "refresh_freq": 24,
            "staggered_refresh": True,
            "max_refresh_streams": 1,
            "bg_staggered_refresh": True,
        },
    )
    assert isinstance(okls_only.matrix_opt, OKLSOptimizer)
    assert okls_only.matrix_opt.max_refresh_streams == 1
    assert okls_only.matrix_opt.bg_staggered_refresh is True


# =============================================================================
# 2. W3-4c Deterministic `mlp -> attn -> aux_conv` Phase-2 Reorder
# =============================================================================


class _TinyVOSForW34c(BaseVOSModel):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        )
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(
                    d_model=128, d_ff=256, kind="A", l_cache=(4, 8, 8), mlp_type="relu2", head_dim=32
                )
                for _ in range(2)
            ]
        )
        self.mid_corr_block = nn.Module()
        self.mid_corr_block.proj = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.decoder = nn.Module()
        self.decoder.fuse_s4 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)

    def iter_matrix_blocks(self):
        for i, blk in enumerate(self.blocks):
            yield i, f"blocks.{i}", blk


@skip_no_cuda
def test_w3_4c_dual_and_single_stream_mlp_attn_aux_order_and_parity() -> None:
    """Verify W3-4c enqueues `["mlp", "attn", "aux_conv"]` in BOTH dual & single-stream modes."""
    dev = torch.device("cuda")
    torch.manual_seed(10401)
    base_model = _TinyVOSForW34c().to(dev)
    m_seq = copy.deepcopy(base_model)
    m_dual = copy.deepcopy(base_model)

    def _build(m: nn.Module, *, dual: bool) -> tuple[Any, ShardedPowerModelEMA, list[list[str]]]:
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
                "refresh_freq": 24,
                "staggered_refresh": True,
                "stag_max_chunks": 8,
                "bg_staggered_refresh": True,
                "split_aux_conv_pre_post": True,
                "use_cudagraph": True,
                "mlp_use_cudagraph": True,
                "aux_conv_use_cudagraph": True,
                "aux_use_cudagraph": False,
                "profile_timings": False,
                "sketch_seed": 10401,
            },
        )

        def _fake_ag(dst: torch.Tensor, src: torch.Tensor, _grp: Any, _async: bool) -> Any:
            class _Done:
                def wait(self) -> None:
                    return None

            chunk = src.numel()
            dst.view(-1)[:chunk].copy_(src.view(-1))
            dst.view(-1)[chunk : 2 * chunk].copy_(src.view(-1))
            return _Done()

        sp = enable_optimizer_speedups(
            opt,
            sh,
            enable_mlp_cudagraph=True,
            enable_dual_stream=dual,
            enable_bf16_pipelined_sync=True,
            default_comm_dtype=torch.bfloat16,
            all_gather_op=_fake_ag,
        )
        opt.sharding = sp
        orders: list[list[str]] = []
        orig_sync = sp.sync_phase_async

        def _spy(phase: str, *a: Any, **kw: Any) -> Any:
            orders[-1].append(str(phase))
            return orig_sync(phase, *a, **kw)

        sp.sync_phase_async = _spy  # type: ignore[method-assign]
        ema = ShardedPowerModelEMA(m, sigmas=[0.015], update_every=1, sharding=sp, shard_ema=True)
        return opt, ema, orders

    opt_seq, ema_seq, orders_seq = _build(m_seq, dual=False)
    opt_dual, ema_dual, orders_dual = _build(m_dual, dual=True)

    gen = torch.Generator(device=dev).manual_seed(10402)
    for step in range(1, 13):
        grads = [torch.randn(p.shape, device=dev, generator=gen) * 0.02 for p in base_model.parameters()]
        defer = step >= 3
        for m, o, e, ords in (
            (m_seq, opt_seq, ema_seq, orders_seq),
            (m_dual, opt_dual, ema_dual, orders_dual),
        ):
            ords.append([])
            o.launch_pending_bg_refresh()
            for p, g in zip(m.parameters(), grads):
                p.grad = g.clone()
            res = o.step_async(defer_trunk_wait=defer, ema=e, ema_step=step, ema_progress=step / 20.0)
            if defer:
                o.wait_trunk_ready(zero_matrix_grads=True)
                o.zero_grad_aux_only(set_to_none=True)
            res()

    torch.cuda.synchronize(dev)
    for step_i, (osq, odu) in enumerate(zip(orders_seq, orders_dual), start=1):
        assert osq == ["mlp", "attn", "aux_conv"], f"single-stream step={step_i}: {osq}"
        assert odu == ["mlp", "attn", "aux_conv"], f"dual-stream step={step_i}: {odu}"

    max_w_diff = max(
        float((a.data - b.data).abs().max().item()) for a, b in zip(m_seq.parameters(), m_dual.parameters())
    )
    max_e_diff = max(
        float((a - b).abs().max().item())
        for a, b in zip(ema_seq.shadows[0.015], ema_dual.shadows[0.015])
    )
    assert max_w_diff <= 1e-3, f"W3-4c weight diff={max_w_diff}"
    assert max_e_diff <= 1e-3, f"W3-4c EMA diff={max_e_diff}"
    opt_seq.close()
    opt_dual.close()


# =============================================================================
# 3. A5-cpp Zero-GIL `c10d::CppCommHookInterface` BF16+ZClip C++/CUDA Extension
# =============================================================================


@skip_no_cuda
def test_a5_cpp_ddp_nccl_e2e_parity_nan_inf_grad_accum_and_fallback() -> None:
    """Verify A5-cpp compiles, registers zero-GIL on live CUDA NCCL DDP & matches Triton/full ZClip."""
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
        # Include odd non-multiple-of-8 dimensions to test scalar tail handling in CUDA kernels!
        torch.manual_seed(10501)

        def _make_model() -> nn.Module:
            return nn.Sequential(
                nn.Linear(257, 513),
                nn.GELU(),
                nn.Linear(513, 259),
                nn.LayerNorm(259),
                nn.Linear(259, 67),
            ).to(dev)

        raw_cpp = _make_model()
        raw_py = copy.deepcopy(raw_cpp)
        exp_numel = sum(p.numel() for p in raw_cpp.parameters() if p.requires_grad)

        ddp_cpp = DDP(
            raw_cpp,
            device_ids=[0],
            output_device=0,
            gradient_as_bucket_view=True,
            bucket_cap_mb=1,
        )
        ddp_py = DDP(
            raw_py,
            device_ids=[0],
            output_device=0,
            gradient_as_bucket_view=True,
            bucket_cap_mb=1,
        )

        # Test late zclip attachment (matching train_vos.py init order!)
        state_cpp = register_bf16_zclip_comm_hook(
            ddp_cpp,
            expected_trainable_numel=exp_numel,
            zclip=None,
            prefer_cpp=True,
        )
        assert isinstance(state_cpp, DDPBF16ZClipCppHookState)
        assert state_cpp.is_cpp_hook is True
        assert state_cpp.uses_bucket_sq_buf is True

        state_py = register_bf16_zclip_comm_hook(
            ddp_py,
            expected_trainable_numel=exp_numel,
            zclip=None,
            prefer_cpp=False,
        )
        assert isinstance(state_py, DDPBF16ZClipHookState)

        zclip_cpp = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False, guard_nonfinite=True)
        zclip_py = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False, guard_nonfinite=True)
        zclip_ref = FusedGPUZClip(dev, warmup_steps=3, apply_scale=False, guard_nonfinite=True)
        state_cpp.zclip = zclip_cpp
        state_py.zclip = zclip_py

        gen = torch.Generator(device=dev).manual_seed(10502)

        # 1. Multi-step parity (normal + grad_accum=2 no_sync + spike step)
        for step in range(10):
            scale = 20.0 if step == 6 else 1.0
            ddp_cpp.zero_grad(set_to_none=True)
            ddp_py.zero_grad(set_to_none=True)
            state_cpp.reset_step()
            state_py.reset_step()

            if step == 4:
                # Simulated grad_accum=2 with no_sync on micro-step 0
                x0 = torch.randn(16, 257, device=dev, generator=gen)
                x1 = torch.randn(16, 257, device=dev, generator=gen)
                with ddp_cpp.no_sync(), ddp_py.no_sync():
                    (ddp_cpp(x0).square().mean() * 0.5).backward()
                    (ddp_py(x0).square().mean() * 0.5).backward()
                assert state_cpp.buckets_accumulated == 0
                (ddp_cpp(x1).square().mean() * 0.5).backward()
                (ddp_py(x1).square().mean() * 0.5).backward()
            else:
                x = torch.randn(16, 257, device=dev, generator=gen) * scale
                ddp_cpp(x).square().mean().backward()
                ddp_py(x).square().mean().backward()

            assert state_cpp.buckets_accumulated >= 1
            assert state_cpp.accum_numel == exp_numel
            assert state_cpp.fallback_required is False

            # Bitwise exact gradient parity between C++ CUDA kernels and Triton hook!
            for p_c, p_p in zip(raw_cpp.parameters(), raw_py.parameters()):
                assert p_c.grad is not None and p_p.grad is not None
                assert torch.equal(p_c.grad, p_p.grad), f"step={step}: C++ vs Triton grad mismatch!"

            if step >= 2:
                # Zero host-device syncs during A5-cpp ZClip finalize!
                torch.cuda.set_sync_debug_mode("error")
                try:
                    norm_c = zclip_cpp.clip(raw_cpp.parameters(), hook_state=state_cpp, allow_hook=True)
                finally:
                    torch.cuda.set_sync_debug_mode(0)
            else:
                norm_c = zclip_cpp.clip(raw_cpp.parameters(), hook_state=state_cpp, allow_hook=True)

            norm_p = zclip_py.clip(raw_py.parameters(), hook_state=state_py, allow_hook=True)
            norm_r, scale_r = zclip_ref.compute_clip_scale(raw_cpp.parameters())

            rel_c = abs(float(norm_c.item()) - float(norm_r.item())) / max(float(norm_r.item()), 1e-8)
            rel_cp = abs(float(norm_c.item()) - float(norm_p.item())) / max(float(norm_p.item()), 1e-8)
            assert rel_c < 1e-5, f"step={step}: cpp norm={norm_c.item()} vs ref={norm_r.item()}"
            assert rel_cp < 1e-5, f"step={step}: cpp norm={norm_c.item()} vs py={norm_p.item()}"
            assert abs(float(zclip_cpp.clip_scale.item()) - float(scale_r.item())) < 1e-5
            assert float(zclip_cpp._bucket_sq_buf.abs().max().item()) == 0.0
            assert state_cpp._dirty_gpu_accum is False

        # 2. IEEE-exact NaN and +Inf propagation -> clip_scale == 0.0, mu/var frozen!
        # Inject directly into the final layer's gradient so LayerNorm doesn't turn +Inf into NaN.
        mu_before = float(zclip_cpp._mu.item())
        var_before = float(zclip_cpp._var.item())
        for bad_val, check_fn in ((float("nan"), math.isnan), (float("inf"), math.isinf)):
            ddp_cpp.zero_grad(set_to_none=True)
            state_cpp.reset_step()

            def _inject_bad(grad: torch.Tensor, _v: float = bad_val) -> torch.Tensor:
                out = grad.clone()
                out.view(-1)[7] = _v
                return out

            h_inj = raw_cpp[-1].weight.register_hook(_inject_bad)
            try:
                x_ok_bad = torch.randn(8, 257, device=dev)
                ddp_cpp(x_ok_bad).square().mean().backward()
            finally:
                h_inj.remove()
            norm_bad = zclip_cpp.clip(raw_cpp.parameters(), hook_state=state_cpp, allow_hook=True)
            assert check_fn(float(norm_bad.item())), f"Expected {bad_val}, got {norm_bad.item()}"
            assert float(zclip_cpp.clip_scale.item()) == 0.0
            assert float(zclip_cpp._mu.item()) == mu_before
            assert float(zclip_cpp._var.item()) == var_before
            assert float(zclip_cpp._bucket_sq_buf.abs().max().item()) == 0.0

        # 3. Clean recovery + allow_hook=False (`is_profile_allreduce`) fallback resets dirty bucket_sq
        ddp_cpp.zero_grad(set_to_none=True)
        state_cpp.reset_step()
        x_ok = torch.randn(8, 257, device=dev)
        ddp_cpp(x_ok).square().mean().backward()
        norm_fb = zclip_cpp.clip(raw_cpp.parameters(), hook_state=state_cpp, allow_hook=False)
        exp_norm = float(torch.linalg.vector_norm(torch.cat([p.grad.reshape(-1) for p in raw_cpp.parameters()])).item())
        assert abs(float(norm_fb.item()) - exp_norm) / max(exp_norm, 1e-8) < 1e-5
        assert float(zclip_cpp._bucket_sq_buf.abs().max().item()) == 0.0

        # 4. Dirty reset guard + zclip=None mode (no ZClip attached)
        ddp_cpp.zero_grad(set_to_none=True)
        state_cpp.reset_step()
        ddp_cpp(torch.randn(8, 257, device=dev)).square().mean().backward()
        assert state_cpp._dirty_gpu_accum is True
        assert float(zclip_cpp._bucket_sq_buf.abs().max().item()) > 0.0
        state_cpp.reset_step()
        assert state_cpp._dirty_gpu_accum is False
        assert float(zclip_cpp._bucket_sq_buf.abs().max().item()) == 0.0

        state_cpp.zclip = None
        ddp_cpp.zero_grad(set_to_none=True)
        state_cpp.reset_step()
        ddp_cpp(torch.randn(8, 257, device=dev)).square().mean().backward()
        assert state_cpp.fallback_required is True
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in raw_cpp.parameters())
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 4. #938 P0 Regression: Stream-Scoped _EYE_CACHE/_WORKSPACE_CACHE + Deferred rf
#    + #933 Bonus Speedups: W3-4d Early Unpack, post_aux Fused send_buf, BLOCK=8192
# =============================================================================


@skip_no_cuda
def test_it_cancels_multistream_eye_and_workspace_cache_race_free() -> None:
    """#938 P0 regression: poisoned allocator + cold 2-stream eff_mb=512 refresh must be 100% race-free."""
    from second_opt.optimizers.it_cancels import (
        _EYE_CACHE,
        _WORKSPACE_CACHE,
        _get_eye,
        _get_workspace,
        batched_cholesky_inv_refresh,
        clear_workspace_cache,
        compute_rational_poles,
    )

    dev = torch.device("cuda", 0)
    torch.manual_seed(93801)
    dim = 2048
    A = torch.randn(1, dim, 256, device=dev, dtype=torch.float32) * 0.05
    S = torch.bmm(A, A.mT)
    S = 0.5 * (S + S.mT)
    S.diagonal(dim1=-2, dim2=-1).add_(1.0)
    sigmas, _, _ = compute_rational_poles(0.5, lmin=1e-4, lmax=4.0, q=4, device=dev)

    # Single-stream FP32 reference (exact ground truth)
    clear_workspace_cache()
    P_ref = batched_cholesky_inv_refresh(
        S, shifts=sigmas, already_sym=True, min_block=512, check_info=False
    )
    torch.cuda.synchronize(dev)

    # Verify _get_workspace and _get_eye isolate distinct CUDA streams
    clear_workspace_cache()
    s_a = torch.cuda.Stream(device=dev)
    s_b = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_a):
        eye_a = _get_eye(512, dev, torch.float32)
        ws_a = _get_workspace("race_probe", (1, dim), dev, torch.float32)
    with torch.cuda.stream(s_b):
        eye_b = _get_eye(512, dev, torch.float32)
        ws_b = _get_workspace("race_probe", (1, dim), dev, torch.float32)
    assert eye_a.data_ptr() != eye_b.data_ptr(), "_EYE_CACHE must not alias across CUDA streams!"
    assert ws_a.data_ptr() != ws_b.data_ptr(), "_WORKSPACE_CACHE must not alias across CUDA streams!"
    assert len(_EYE_CACHE) >= 2 and len(_WORKSPACE_CACHE) >= 2
    torch.cuda.synchronize(dev)

    # Hammer 12 cold-cache trials with allocator memory poisoned with 1e5 values right before fork-join!
    for trial in range(12):
        clear_workspace_cache()
        # Fill & release 1 MiB..4 MiB blocks with huge finite garbage so torch.eye(512) reuses dirty memory
        poison = [torch.full((512, 512), 1.0e5 * (trial + 1), device=dev, dtype=torch.float32) for _ in range(8)]
        torch.cuda.synchronize(dev)
        del poison

        P_out = torch.empty((1, 4, dim, dim), device=dev, dtype=torch.float32)
        st0 = torch.cuda.Stream(device=dev)
        st1 = torch.cuda.Stream(device=dev)
        cur_s = torch.cuda.current_stream(dev)
        ev_start = torch.cuda.Event()
        ev_start.record(cur_s)

        for st, sl in ((st0, slice(0, 2)), (st1, slice(2, 4))):
            st.wait_event(ev_start)
            S.record_stream(st)
            with torch.cuda.stream(st):
                batched_cholesky_inv_refresh(
                    S,
                    shifts=sigmas[sl],
                    out=P_out[:, sl],
                    already_sym=True,
                    min_block=512,
                    check_info=False,
                )
        ev0, ev1 = torch.cuda.Event(), torch.cuda.Event()
        ev0.record(st0)
        ev1.record(st1)
        cur_s.wait_event(ev0)
        cur_s.wait_event(ev1)
        torch.cuda.synchronize(dev)

        assert torch.isfinite(P_out).all(), f"trial={trial}: non-finite P_out!"
        rel_err = float((P_out - P_ref).abs().max().item()) / max(float(P_ref.abs().max().item()), 1.0)
        assert rel_err < 1e-4, f"trial={trial}: 2-stream eff_mb=512 rel_err={rel_err:.3e}"


@skip_no_cuda
def test_g9_s3c_set_refresh_freq_exact_step369_transition_zero_inline_fallback() -> None:
    """#938 regression: rf=24->32->48 on cur_step%3!=0 & cur_step%4==0 triggers 0 inline fallback & 0 VRAM jump."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(93802)
    params = [nn.Parameter(torch.randn(512, 512, device=dev) * 0.02) for _ in range(4)]

    opt = OKLSOptimizer(
        params,
        lr=1.5e-2,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=24,
        exact_cov_tracking=True,
        exact_cov_every=1,
        staggered_refresh=True,
        stag_max_chunks=8,
        schur_min_block=256,
        split_pole_streams=True,
        max_refresh_streams=2,
        bg_staggered_refresh=True,
        use_cudagraph=True,
        profile_timings=False,
        sketch_seed=93802,
    )
    gen = torch.Generator(device=dev).manual_seed(93803)
    ev_pre = torch.cuda.Event()

    vram_before_transition = 0
    for step in range(1, 60):
        # cur_step = step - 1:
        #   step=21 -> cur_step=20: 20%3==2 != 0 (no BG queued under rf=24!) AND 20%4==0 (EXACT step=369 mod-12 class!)
        #   step=37 -> cur_step=36: 36%4==0 (BG ALREADY queued under rf=32!) AND 36%6==0 -> rf=48
        #   step=45 -> cur_step=44: 44%6==2 != 0 (no BG queued under rf=48!) AND 44%4==0 -> rf=32
        if step == 20:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            vram_before_transition = torch.cuda.memory_allocated(dev)
        if step == 21:
            old_rf = opt.set_refresh_freq(32)
            assert old_rf == 24
            assert opt.refresh_freq == 24  # deferred until end of step!
        elif step == 37:
            old_rf = opt.set_refresh_freq(48)
            assert old_rf == 32
        elif step == 45:
            old_rf = opt.set_refresh_freq(32)
            assert old_rf == 48

        ev_pre.record(torch.cuda.current_stream(dev))
        opt.launch_pending_bg_refresh(after_event=ev_pre)
        for p in params:
            p.grad = torch.randn(p.shape, device=dev, generator=gen) * 0.08
        opt.step()

        if step == 21:
            assert opt.refresh_freq == 32  # applied cleanly before post-step enqueue!
            assert opt._pending_refresh_freq is None
        elif step == 37:
            assert opt.refresh_freq == 48
        elif step == 45:
            assert opt.refresh_freq == 32

    torch.cuda.synchronize(dev)
    vram_after_transitions = torch.cuda.memory_allocated(dev)
    pl = next(iter(opt._group_plans.values()))
    db = pl.dim_buckets[0]

    assert pl.bg_refresh_count == pl.staggered_refresh_count >= 12, (
        f"Unexpected inline fallback! bg={pl.bg_refresh_count} vs total={pl.staggered_refresh_count}"
    )
    assert db.stag_cg_S_buf is None, "stag_cg_*_buf must NEVER allocate under G9-S3c!"
    assert db.stag_cg_capture_count == 0
    assert len(pl.refresh_streams) == 0, "Extra refresh_streams must NEVER spawn under G9-S3c!"
    assert pl.steady_mono_capture_count == 1
    assert db.stag_bg_cg_capture_count == 1
    assert vram_after_transitions - vram_before_transition < 4 * 1024 * 1024, (
        f"Unexpected steady VRAM growth across rf transitions: {vram_after_transitions - vram_before_transition} B"
    )
    assert all(torch.isfinite(p).all() for p in params)
    opt.close()


@skip_no_cuda
def test_w3_4d_early_unpack_post_aux_fused_sendbuf_channels_last_and_block8192() -> None:
    """Verify #933 W3-4d early unpack, post_aux_conv_opt fused send_buf (channels_last!), & BLOCK=8192 C-launcher."""
    from second_opt.distributed import _DIST_TRITON_CK_CACHE

    dev = torch.device("cuda", 0)
    torch.manual_seed(93301)
    base_model = _TinyVOSForW34c().to(dev)
    # Put Conv2d weights into channels_last (matching train_vos.py --channels-last-2d!)
    for m in base_model.modules():
        if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    m_seq = copy.deepcopy(base_model)
    m_dual = copy.deepcopy(base_model)
    for m_sub in (m_seq, m_dual):
        for mod in m_sub.modules():
            if isinstance(mod, nn.Conv2d) and mod.weight.ndim == 4:
                mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)

    def _build(m: nn.Module, *, dual: bool) -> tuple[Any, Any, ShardedPowerModelEMA, list[list[str]]]:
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
                "refresh_freq": 24,
                "staggered_refresh": True,
                "stag_max_chunks": 8,
                "bg_staggered_refresh": True,
                "split_aux_conv_pre_post": True,
                "use_cudagraph": True,
                "mlp_use_cudagraph": True,
                "aux_conv_use_cudagraph": True,
                "aux_use_cudagraph": False,
                "profile_timings": False,
                "sketch_seed": 93301,
            },
        )

        def _fake_ag(dst: torch.Tensor, src: torch.Tensor, _grp: Any, _async: bool) -> Any:
            class _Done:
                def wait(self) -> None:
                    return None

            chunk = src.numel()
            dst.view(-1)[:chunk].copy_(src.view(-1))
            dst.view(-1)[chunk : 2 * chunk].copy_(src.view(-1))
            return _Done()

        sp = enable_optimizer_speedups(
            opt,
            sh,
            enable_mlp_cudagraph=True,
            enable_dual_stream=dual,
            enable_bf16_pipelined_sync=True,
            default_comm_dtype=torch.bfloat16,
            all_gather_op=_fake_ag,
        )
        opt.sharding = sp
        orders: list[list[str]] = []
        orig_sync = sp.sync_phase_async

        def _spy(phase: str, *a: Any, **kw: Any) -> Any:
            orders[-1].append(str(phase))
            return orig_sync(phase, *a, **kw)

        sp.sync_phase_async = _spy  # type: ignore[method-assign]
        ema = ShardedPowerModelEMA(m, sigmas=[0.015], update_every=1, sharding=sp, shard_ema=True)
        return opt, sp, ema, orders

    opt_seq, sp_seq, ema_seq, orders_seq = _build(m_seq, dual=False)
    opt_dual, sp_dual, ema_dual, orders_dual = _build(m_dual, dual=True)

    # Verify live missing-wire bug is fixed: post_aux_conv_opt is bound to phase="aux_conv"!
    post_aux_dual = opt_dual.aux_opt.post_aux_conv_opt
    assert post_aux_dual is not None
    assert post_aux_dual._sendbuf_sharding is sp_dual
    assert post_aux_dual._sendbuf_phase == "aux_conv"

    gen = torch.Generator(device=dev).manual_seed(93302)
    for step in range(1, 13):
        grads = [torch.randn(p.shape, device=dev, generator=gen) * 0.02 for p in base_model.parameters()]
        defer = step >= 3
        for m, o, e, ords in (
            (m_seq, opt_seq, ema_seq, orders_seq),
            (m_dual, opt_dual, ema_dual, orders_dual),
        ):
            ords.append([])
            o.launch_pending_bg_refresh()
            for p, g in zip(m.parameters(), grads):
                if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                    p.grad = g.clone().to(memory_format=torch.channels_last)
                else:
                    p.grad = g.clone()
            if o is opt_dual and step >= 6:
                torch.cuda.set_sync_debug_mode("error")
                try:
                    res = o.step_async(defer_trunk_wait=defer, ema=e, ema_step=step, ema_progress=step / 20.0)
                    if defer:
                        o.wait_trunk_ready(zero_matrix_grads=True)
                        o.zero_grad_aux_only(set_to_none=True)
                finally:
                    torch.cuda.set_sync_debug_mode(0)
            else:
                res = o.step_async(defer_trunk_wait=defer, ema=e, ema_step=step, ema_progress=step / 20.0)
                if defer:
                    o.wait_trunk_ready(zero_matrix_grads=True)
                    o.zero_grad_aux_only(set_to_none=True)
            res()

    torch.cuda.synchronize(dev)
    # Verify get_send_buf_and_offsets covers channels_last 4D Conv2d (`_is_flat_contig`)
    post_aux_params = [p for g in post_aux_dual.param_groups for p in g["params"]]
    sb_entry = sp_dual.get_send_buf_and_offsets("aux_conv", post_aux_params, comm_dtype=torch.bfloat16)
    assert sb_entry is not None and sb_entry[2] is True, (
        "get_send_buf_and_offsets must return all_covered=True for channels_last 4D Conv2d!"
    )
    for ph in ("mlp", "attn", "aux_conv"):
        plan_ph = sp_dual._get_bf16_phase_plan(ph)
        assert plan_ph is not None and plan_ph.block_size == 2048
    assert any(k[0] == "bf16_unpack" and k[2] == 2048 for k in _DIST_TRITON_CK_CACHE), (
        f"Expected BLOCK=2048 fast C-launcher cache entry, got {list(_DIST_TRITON_CK_CACHE.keys())}"
    )

    for step_i, (osq, odu) in enumerate(zip(orders_seq, orders_dual), start=1):
        assert osq == ["mlp", "attn", "aux_conv"], f"single-stream step={step_i}: {osq}"
        assert odu == ["mlp", "attn", "aux_conv"], f"dual-stream step={step_i}: {odu}"

    max_w_diff = max(
        float((a.data - b.data).abs().max().item()) for a, b in zip(m_seq.parameters(), m_dual.parameters())
    )
    max_e_diff = max(
        float((a - b).abs().max().item())
        for a, b in zip(ema_seq.shadows[0.015], ema_dual.shadows[0.015])
    )
    assert max_w_diff <= 1e-3, f"W3-4d weight diff={max_w_diff}"
    assert max_e_diff <= 1e-3, f"W3-4d EMA diff={max_e_diff}"
    opt_seq.close()
    opt_dual.close()

    # Also verify canonical-bucket post_aux_conv_opt (`aux_conv_max_padded_buckets=0`) register-fuses
    # channels_last 4D Conv2d directly into BF16 send_buf (`_sendbuf_packed_this_step == True`).
    m_can = copy.deepcopy(base_model)
    for mod in m_can.modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.ndim == 4:
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)
    part_can = partition_vos_model(m_can)
    sh_can = build_sharding_plan(part_can.matrix_params, rank=0, world_size=2)
    opt_can = create_optimizer(
        "hyb_norokls_normuon_v3",
        part_can,
        sharding=sh_can,
        lr=2.0e-2,
        aux_lr=1.0e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.9482),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={
            "split_aux_conv_pre_post": True,
            "aux_conv_max_padded_buckets": 0,
            "aux_conv_use_cudagraph": True,
            "use_cudagraph": True,
            "mlp_use_cudagraph": True,
            "aux_use_cudagraph": False,
            "profile_timings": False,
        },
    )

    def _fake_ag_can(dst: torch.Tensor, src: torch.Tensor, _grp: Any, _async: bool) -> Any:
        class _Done:
            def wait(self) -> None:
                return None

        chunk = src.numel()
        dst.view(-1)[:chunk].copy_(src.view(-1))
        dst.view(-1)[chunk : 2 * chunk].copy_(src.view(-1))
        return _Done()

    sp_can = enable_optimizer_speedups(
        opt_can,
        sh_can,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        enable_bf16_pipelined_sync=True,
        default_comm_dtype=torch.bfloat16,
        all_gather_op=_fake_ag_can,
    )
    opt_can.sharding = sp_can
    pa_can = opt_can.aux_opt.post_aux_conv_opt
    assert pa_can is not None and pa_can._sendbuf_phase == "aux_conv"
    for p in m_can.parameters():
        g = torch.randn_like(p) * 0.02
        p.grad = g.to(memory_format=torch.channels_last) if (p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last)) else g
    opt_can.step()
    torch.cuda.synchronize(dev)
    assert pa_can._sendbuf_packed_this_step is True, (
        "Canonical-bucket post_aux_conv_opt with channels_last Conv2d must set _sendbuf_packed_this_step=True!"
    )
    opt_can.close()
