"""Tests for Track 1 Gen 9A Tier-A Systems (`ddp_bf16_zclip_hook.py`):
`A5` Zero-Read DDP-Hook `FusedGPUZClip` + 1-Launch BF16 Pack/Unpack,
`A2` Two-Phase `_copy_stream` `ev_bwd_done` Gate + Static `uint8` Ring + `StepLaunchDepthCap`,
`A1` `F1c` Post-Step-1 Split-Core Pinning, `C2-B` Mixed-Bucket Classifier, & Phase-2 Routing Verifier.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
    DDPBF16ZClipHookState,
    StepLaunchDepthCap,
    TwoPhaseBwdGatedCopyStream,
    _MockGradBucket,
    _mock_noop_allreduce_future,
    benchmark_ddp_bf16_zclip_hook_pilot,
    bf16_zclip_comm_hook,
    classify_ddp_bucket_fp8_slices,
    estimate_ddp_comm_wire_mb,
    finalize_zclip_from_hook,
    get_ddp_zclip_compiled_kernels,
    patch_prefetcher_ev_bwd_done_gate,
    patch_zclip_with_ddp_hook,
    pin_rank_threads_f1c,
    unpatch_prefetcher_ev_bwd_done_gate,
    unpatch_zclip_with_ddp_hook,
    verify_gen9_phase2_routing_contract,
)
from second_opt.vos.ema_clip import FusedGPUZClip

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# =============================================================================
# 1. CPU Unit Tests (`C2-B`, Phase-2 Routing Contract, `F1c`, `A2`, Hygiene)
# =============================================================================


def test_c2b_mixed_bucket_classifier_and_wire_math_cpu() -> None:
    wire = estimate_ddp_comm_wire_mb(n_params=395_730_000, world_size=8)
    # Exact §4.1 wire math: BF16 SHARP (792 MB) < BF16 Ring (1,385 MB) < Naive FP8 AG (2,770 MB)
    assert wire["bf16_sharp_nvls1_mb"] == pytest.approx(791.46, abs=0.5)
    assert wire["bf16_ring_nvls0_mb"] == pytest.approx(1385.06, abs=0.5)
    assert wire["naive_fp8_allgather_mb"] == pytest.approx(2770.11, abs=0.5)
    assert wire["bf16_sharp_nvls1_mb"] < wire["bf16_ring_nvls0_mb"] < wire["naive_fp8_allgather_mb"]

    # Mixed trunk bucket: 4x 2048x2048 bulk linears + RMSNorm + bias + tiny GDN2 gate
    trunk_bucket = [
        ("blocks.0.attn.wq.weight", torch.empty(2048, 2048)),
        ("blocks.0.attn.wk.weight", torch.empty(2048, 2048)),
        ("blocks.0.norm1.weight", torch.empty(2048)),
        ("blocks.0.attn.gate_up.weight", torch.empty(128, 2048)),
        ("blocks.0.mlp.w1.weight", torch.empty(2048, 2048)),
        ("blocks.0.mlp.w2.weight", torch.empty(2048, 2048)),
    ]
    cls_trunk = classify_ddp_bucket_fp8_slices(trunk_bucket)
    assert cls_trunk.use_fp8_sidecar_protocol is True
    assert cls_trunk.fp8_fraction > 0.95
    assert len(cls_trunk.fp8_slices) == 4
    assert len(cls_trunk.bf16_slices) == 2

    # Decoder/stem bucket: small params + mask_head -> must stay 100% pure BF16!
    dec_bucket = [
        ("stem.conv1.weight", torch.empty(128, 3, 3, 3)),
        ("decoder.s8_win_fusion.wq.weight", torch.empty(128, 128)),
        ("mask_head.conv.weight", torch.empty(1, 64, 3, 3)),
        ("occ_head.fc.weight", torch.empty(1, 256)),
    ]
    cls_dec = classify_ddp_bucket_fp8_slices(dec_bucket)
    assert cls_dec.use_fp8_sidecar_protocol is False
    assert cls_dec.fp8_numel == 0
    assert cls_dec.bf16_sidecar_numel == cls_dec.total_numel


def test_gen9_phase2_routing_contract_cpu() -> None:
    """Verify §5.2 contract: 48/48 trunk ZeRO-1 intact, 0 Phase-1 spill, 100% Phase-2 promotion, `_no_weight_decay` gate check."""

    class _MockObjDistQ8(nn.Module):
        def __init__(self, tag_no_wd: bool) -> None:
            super().__init__()
            self.f_in_proj = nn.Conv2d(512, 256, 1)
            self.mid_out_proj = nn.Conv2d(256, 512, 1)
            self.f4_qproj = nn.Linear(256, 256, bias=False)
            self.layers = nn.ModuleList([
                nn.ModuleDict({
                    "wq": nn.Linear(256, 256, bias=False),
                    "wk": nn.Linear(256, 256, bias=False),
                    "wv": nn.Linear(256, 256, bias=False),
                    "wo": nn.Linear(256, 256, bias=False),
                    "w1": nn.Linear(256, 512, bias=False),
                    "w2": nn.Linear(512, 256, bias=False),
                })
                for _ in range(2)
            ])
            self.gate_fg = nn.Linear(256, 256, bias=False)
            self.gate_bg = nn.Linear(256, 256, bias=False)
            self.base_queries = nn.Parameter(torch.randn(8, 256) * 0.02)
            self.alpha_q = nn.Parameter(torch.zeros(1))
            self.gamma_q = nn.Parameter(torch.zeros(1))
            self.norm = nn.RMSNorm(256)
            if tag_no_wd:
                self.gate_fg.weight._no_weight_decay = True  # type: ignore[attr-defined]
                self.gate_bg.weight._no_weight_decay = True  # type: ignore[attr-defined]
                self.base_queries._no_weight_decay = True  # type: ignore[attr-defined]

    class _MockS8WinFusion(nn.Module):
        def __init__(self, tag_no_wd: bool) -> None:
            super().__init__()
            self.in_proj = nn.Linear(128, 128, bias=False)
            self.wq = nn.Linear(128, 128, bias=False)
            self.wk = nn.Linear(128, 128, bias=False)
            self.wv = nn.Linear(128, 128, bias=False)
            self.wo = nn.Linear(128, 128, bias=False)
            self.w1 = nn.Linear(128, 256, bias=False)
            self.w2 = nn.Linear(256, 128, bias=False)
            self.gamma_win = nn.Parameter(torch.zeros(1))
            self.rel_pos_bias = nn.Parameter(torch.zeros(4, 15))
            self.norm = nn.RMSNorm(128)
            if tag_no_wd:
                self.rel_pos_bias._no_weight_decay = True  # type: ignore[attr-defined]

    from second_opt.vos.models import BaseVOSModel, FlashAttention3D, VOSHybridBlock, VOSMLP

    class _MockTrunkBlock(VOSHybridBlock):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.mixer = FlashAttention3D(64, n_heads=2, head_dim=32, use_3d_rope=False)
            self.mlp = VOSMLP(64, 128, mlp_type="relu2")

    class _MockGen9VOSModel(BaseVOSModel):
        def __init__(self, tag_no_wd: bool) -> None:
            super().__init__()
            # 8 trunk blocks x 6 matrices = 48 trunk matrices (exact 8x B300 1.0000x ZeRO-1 balance!)
            self.blocks = nn.ModuleList([_MockTrunkBlock() for _ in range(8)])
            self.mid_corr_block = nn.Module()
            self.mid_corr_block.obj_dist_q8 = _MockObjDistQ8(tag_no_wd=tag_no_wd)
            self.decoder = nn.Module()
            self.decoder.s8_win_fusion = _MockS8WinFusion(tag_no_wd=tag_no_wd)

        def iter_matrix_blocks(self):
            for idx, blk in enumerate(self.blocks):
                yield idx, f"blocks.{idx}", blk

    # 1. Untagged model MUST fail contract and pinpoint exact missing `_no_weight_decay` tags!
    bad = verify_gen9_phase2_routing_contract(_MockGen9VOSModel(tag_no_wd=False), world_size=8)
    assert bad["passed"] is False
    assert any("gate_fg" in n for n in bad["missing_no_wd_tags"])
    assert any("gate_bg" in n for n in bad["missing_no_wd_tags"])
    assert any("base_queries" in n for n in bad["missing_no_wd_tags"])

    # 2. Properly tagged model MUST pass 100% of contract checks!
    good = verify_gen9_phase2_routing_contract(_MockGen9VOSModel(tag_no_wd=True), world_size=8)
    assert good["passed"] is True
    assert good["trunk_matrix_count"] == 48
    assert good["trunk_divisible_by_world_size"] is True
    assert good["leaked_to_trunk"] == []
    assert good["leaked_to_phase1_conv"] == []
    assert good["missing_no_wd_tags"] == []
    # 15 eligible weights in obj_dist_q8 + 7 eligible weights in s8_win_fusion = 22 Phase-2 weights!
    assert len(good["routed_to_phase2_conv"]) == 22
    assert any("gate_fg" in n for n in good["routed_to_aux_no_wd"])
    assert any("base_queries" in n for n in good["routed_to_aux_no_wd"])


def test_f1c_pin_and_two_phase_copy_stream_cpu() -> None:
    # 1. F1c dry-run core assignment & <3 core degenerate safety
    assert pin_rank_threads_f1c([0, 1], dry_run=True)["main_cpu"] == -1
    info = pin_rank_threads_f1c([4, 5, 6, 7], dry_run=True)
    assert info["main_cpu"] == 4

    # 2. StepLaunchDepthCap CPU no-op safety
    cap = StepLaunchDepthCap(launch_depth_cap=1, device="cpu")
    assert cap.enabled is False
    cap.wait_before_step(1)
    cap.record_after_step(1)
    assert cap.sync_calls == 0

    # 3. TwoPhaseBwdGatedCopyStream CPU stage/trigger/consume/auto-drain/flush
    ctrl = TwoPhaseBwdGatedCopyStream(device="cpu", gpu_queue_depth=3, gate_aug_on_bwd=True)
    host_a = {"rgb_u8": torch.randint(0, 255, (2, 4, 8, 8, 3), dtype=torch.uint8)}
    host_b = {"rgb_u8": torch.randint(0, 255, (2, 4, 8, 8, 3), dtype=torch.uint8)}
    aug_fn = lambda slot, meta: (slot["rgb_u8"].float() * (1.0 / 255.0), meta["id"])

    ctrl.stage_h2d(host_a, meta={"id": 1})
    ctrl.stage_h2d(host_b, meta={"id": 2})
    assert ctrl.record_bwd_done_and_trigger(aug_fn, max_batches=1) == 1
    out1 = ctrl.consume_ready(fallback_aug_fn=aug_fn)
    assert out1[1] == 1 and torch.allclose(out1[0], host_a["rgb_u8"].float() / 255.0)
    # Auto-drain when _gpu_ready_q is empty (0% deadlock!)
    out2 = ctrl.consume_ready(fallback_aug_fn=aug_fn)
    assert out2[1] == 2
    assert ctrl.flush() == 0

    # 3b. Resolution switch while _h2d_staged is non-empty MUST raise (no silent buffer/meta corruption!)
    host_big = {"rgb_u8": torch.full((2, 4, 16, 16, 3), 99, dtype=torch.uint8)}
    ctrl.stage_h2d(host_a, meta={"id": 10})
    with pytest.raises(RuntimeError, match="unconsumed"):
        ctrl.stage_h2d(host_big, meta={"id": 20})
    ctrl.flush()
    ctrl.stage_h2d(host_big, meta={"id": 20})
    out_big = ctrl.consume_ready(fallback_aug_fn=aug_fn)
    assert out_big[1] == 20 and out_big[0].shape == (2, 4, 16, 16, 3)

    # 4. Patch/unpatch prefetcher idempotency on CPU mock
    class _MockPrefetcher:
        is_cuda = False
        _copy_stream = None
        double_buffer = True
        _gpu_queue_depth = 3

        def next_batch(self):
            return "orig_batch"

    pf = _MockPrefetcher()
    patch_prefetcher_ev_bwd_done_gate(pf, gpu_queue_depth=4)
    patch_prefetcher_ev_bwd_done_gate(pf, gpu_queue_depth=4)
    assert pf._gpu_queue_depth == 4
    assert pf.next_batch() == "orig_batch"
    assert pf.trigger_post_bwd_aug() == 0
    unpatch_prefetcher_ev_bwd_done_gate(pf)
    assert pf._gpu_queue_depth == 3
    assert not hasattr(pf, "_gen9_a2_patched")


def test_static_hygiene_ddp_bf16_zclip_hook() -> None:
    root = Path(__file__).resolve().parents[1]
    mod_p = root / "opt_ema" / "ddp_bf16_zclip_hook.py"
    test_p = Path(__file__).resolve()
    for p in (mod_p, test_p):
        assert p.stat().st_size < 5 * 1024 * 1024
    txt = mod_p.read_text(encoding="utf-8")
    for tok in (".amax(", "QuACK", "/home/catid/second"):
        assert tok not in txt, f"Forbidden token {tok!r} in {mod_p.name}"


# =============================================================================
# 2. GB300 CUDA Parity, NaN/Inf, Fallbacks, 0-Sync, `ev_bwd_done` Gate, & Pilot
# =============================================================================


@requires_cuda
@pytest.mark.parametrize("deterministic_norm", [False, True])
def test_ddp_bf16_zclip_hook_numeric_parity_and_grad_accum_cuda(deterministic_norm: bool) -> None:
    """Verify <1e-5 relative parity across 25 steps (step 1, warmup, clipping, grad_accum=2) + 0.0 determinism."""
    dev = torch.device("cuda")
    torch.manual_seed(111)

    bucket_sizes = [65536, 131072, 49152, 98304, 32768, 16384, 81920]
    total_numel = sum(bucket_sizes)
    world_size = 8

    # Build paired reference (stock bf16_compress_hook + FusedGPUZClip) and A5 hook instances
    bufs_ref = [torch.empty(sz, device=dev, dtype=torch.float32) for sz in bucket_sizes]
    bufs_a5 = [torch.empty(sz, device=dev, dtype=torch.float32) for sz in bucket_sizes]
    params_ref = [nn.Parameter(torch.empty(sz, device=dev)) for sz in bucket_sizes]
    params_a5 = [nn.Parameter(torch.empty(sz, device=dev)) for sz in bucket_sizes]
    for p, b in zip(params_ref, bufs_ref):
        p.grad = b
    for p, b in zip(params_a5, bufs_a5):
        p.grad = b

    z_ref = FusedGPUZClip(device=dev, warmup_steps=8, zmax=2.0, apply_scale=False, use_triton=True)
    z_a5 = FusedGPUZClip(device=dev, warmup_steps=8, zmax=2.0, apply_scale=False, use_triton=True)
    hs = DDPBF16ZClipHookState(
        process_group=None,
        zclip=z_a5,
        expected_trainable_numel=total_numel,
        deterministic_norm=deterministic_norm,
        world_size_override=world_size,
        all_reduce_fn=_mock_noop_allreduce_future,
    )
    patch_zclip_with_ddp_hook(z_a5, hs)

    gen = torch.Generator(device=dev).manual_seed(2025)
    for step in range(1, 26):
        # Inject realistic grad spike at steps 12 & 19 to exercise dynamic clipping!
        scale = 8.0 if step in (12, 19) else 0.05
        ga = 2 if (step % 5 == 0) else 1
        hs.reset_step()
        for b_ref, b_a5 in zip(bufs_ref, bufs_a5):
            b_ref.zero_()
            b_a5.zero_()

        # Simulate grad_accum micro-steps (micro 0..ga-2 run under no_sync -> hook does NOT fire!)
        for micro in range(ga):
            for b_ref, b_a5, sz in zip(bufs_ref, bufs_a5, bucket_sizes):
                g_m = torch.randn(sz, device=dev, dtype=torch.float32, generator=gen) * (scale / ga)
                b_ref.add_(g_m)
                b_a5.add_(g_m)

        # Final micro-step fires DDP comm hook across all buckets
        for idx, b_ref in enumerate(bufs_ref):
            comp = b_ref.to(torch.bfloat16).div_(float(world_size))
            b_ref.copy_(comp)
        for idx, b_a5 in enumerate(bufs_a5):
            bf16_zclip_comm_hook(hs, _MockGradBucket(idx, b_a5)).wait()

        n_ref, cs_ref = z_ref.compute_clip_scale(params_ref)
        n_a5 = z_a5.clip(params_a5, hook_state=hs, allow_hook=True)
        cs_a5 = z_a5.clip_scale

        # Exact BF16-rounded gradient buffer parity (exact exponent shift for power-of-2 W=8!)
        for b_ref, b_a5 in zip(bufs_ref, bufs_a5):
            assert torch.allclose(b_ref, b_a5, atol=1e-6, rtol=1e-5)

        rel_n = abs(float(n_ref.item()) - float(n_a5.item())) / max(abs(float(n_ref.item())), 1e-8)
        assert rel_n < 1e-5, f"Step {step} total_norm drift {rel_n}: ref={n_ref.item()} a5={n_a5.item()}"
        assert abs(float(cs_ref.item()) - float(cs_a5.item())) < 1e-5
        assert abs(float(z_ref._mu.item()) - float(z_a5._mu.item())) < 1e-5
        assert abs(float(z_ref._var.item()) - float(z_a5._var.item())) < 1e-5

    assert hs.hook_fast_path_steps == 25 and hs.hook_fallback_steps == 0

    # If deterministic_norm=True: prove 0.0 EXACT bitwise equality even under REVERSED bucket arrival order!
    if deterministic_norm:
        raw_snaps = [torch.randn(sz, device=dev, dtype=torch.float32) * 0.1 for sz in bucket_sizes]
        z_d1 = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
        z_d2 = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
        hs1 = DDPBF16ZClipHookState(None, z_d1, expected_trainable_numel=total_numel, deterministic_norm=True, world_size_override=8, all_reduce_fn=_mock_noop_allreduce_future)
        hs2 = DDPBF16ZClipHookState(None, z_d2, expected_trainable_numel=total_numel, deterministic_norm=True, world_size_override=8, all_reduce_fn=_mock_noop_allreduce_future)
        b1 = [t.clone() for t in raw_snaps]
        b2 = [t.clone() for t in raw_snaps]
        p1 = [nn.Parameter(torch.empty_like(b)) for b in b1]
        p2 = [nn.Parameter(torch.empty_like(b)) for b in b2]
        for p, b in zip(p1, b1): p.grad = b
        for p, b in zip(p2, b2): p.grad = b
        # Forward bucket order on rank A, reversed bucket order on rank B!
        for i in range(len(b1)):
            bf16_zclip_comm_hook(hs1, _MockGradBucket(i, b1[i])).wait()
        for i in reversed(range(len(b2))):
            bf16_zclip_comm_hook(hs2, _MockGradBucket(i, b2[i])).wait()
        n1, c1 = finalize_zclip_from_hook(z_d1, p1, hs1)
        n2, c2 = finalize_zclip_from_hook(z_d2, p2, hs2)
        assert torch.equal(n1, n2) and torch.equal(c1, c2)

    unpatch_zclip_with_ddp_hook(z_a5)
    assert not hasattr(z_a5, "_gen9_ddp_hook_patched")


@requires_cuda
@pytest.mark.parametrize("deterministic_norm", [False, True])
def test_ddp_bf16_zclip_hook_nan_inf_lockstep_and_recovery_cuda(deterministic_norm: bool) -> None:
    """Verify NaN in bucket 3 & +Inf in bucket 7 freeze _mu/_var, output clip_scale=0.0, reset _total_sq_buf, & recover!"""
    dev = torch.device("cuda")
    torch.manual_seed(333)
    sizes = [16384] * 8
    tot = sum(sizes)
    bufs = [torch.randn(sz, device=dev, dtype=torch.float32) * 0.05 for sz in sizes]
    params = [nn.Parameter(torch.empty_like(b)) for b in bufs]
    for p, b in zip(params, bufs):
        p.grad = b

    zc = FusedGPUZClip(device=dev, warmup_steps=3, apply_scale=False, guard_nonfinite=True, use_triton=True)
    hs = DDPBF16ZClipHookState(
        None,
        zc,
        expected_trainable_numel=tot,
        deterministic_norm=deterministic_norm,
        world_size_override=8,
        all_reduce_fn=_mock_noop_allreduce_future,
    )

    def _run_step() -> tuple[float, float]:
        hs.reset_step()
        for i, b in enumerate(bufs):
            bf16_zclip_comm_hook(hs, _MockGradBucket(i, b)).wait()
        n, cs = finalize_zclip_from_hook(zc, params, hs)
        return float(n.item()), float(cs.item())

    # 3 clean warmup steps
    for _ in range(3):
        for b in bufs:
            b.copy_(torch.randn_like(b) * 0.05)
        _, cs = _run_step()
        assert cs > 0.0

    mu_saved, var_saved = float(zc._mu.item()), float(zc._var.item())

    # Step 4: Inject NaN in bucket 3!
    for b in bufs:
        b.copy_(torch.randn_like(b) * 0.05)
    bufs[3][1234] = float("nan")
    _, cs_nan = _run_step()
    assert cs_nan == 0.0
    assert float(zc._mu.item()) == mu_saved and float(zc._var.item()) == var_saved
    assert float(zc._total_sq_buf.item()) == 0.0

    # Step 5: Inject +Inf in bucket 7!
    for b in bufs:
        b.copy_(torch.randn_like(b) * 0.05)
    bufs[7][777] = float("inf")
    _, cs_inf = _run_step()
    assert cs_inf == 0.0
    assert float(zc._mu.item()) == mu_saved and float(zc._var.item()) == var_saved
    assert float(zc._total_sq_buf.item()) == 0.0

    # Step 6: Clean finite gradients MUST immediately recover clip_scale > 0.0!
    for b in bufs:
        b.copy_(torch.randn_like(b) * 0.05)
    n_rec, cs_rec = _run_step()
    assert n_rec > 0.0 and cs_rec > 0.0

    # Step 7 (`#505` P1 regression): guard_nonfinite=False + NaN MUST match FusedGPUZClip `scale=nan` (NOT 1.0!)
    import math
    zc_ng_ref = FusedGPUZClip(device=dev, warmup_steps=3, apply_scale=False, guard_nonfinite=False, use_triton=True)
    zc_ng_a5 = FusedGPUZClip(device=dev, warmup_steps=3, apply_scale=False, guard_nonfinite=False, use_triton=True)
    hs_ng = DDPBF16ZClipHookState(
        None,
        zc_ng_a5,
        expected_trainable_numel=tot,
        deterministic_norm=deterministic_norm,
        world_size_override=8,
        all_reduce_fn=_mock_noop_allreduce_future,
    )
    bufs_ng = [torch.randn(sz, device=dev, dtype=torch.float32) * 0.05 for sz in sizes]
    bufs_ng[2][17] = float("nan")
    params_ng = [nn.Parameter(torch.empty_like(b)) for b in bufs_ng]
    for p, b in zip(params_ng, bufs_ng):
        p.grad = b
    for i, b in enumerate(bufs_ng):
        bf16_zclip_comm_hook(hs_ng, _MockGradBucket(i, b)).wait()
    _, cs_ng_ref = zc_ng_ref.compute_clip_scale(params_ng)
    _, cs_ng_a5 = finalize_zclip_from_hook(zc_ng_a5, params_ng, hs_ng)
    assert math.isnan(float(cs_ng_ref.item())) and math.isnan(float(cs_ng_a5.item()))


@requires_cuda
def test_ddp_bf16_zclip_hook_fallback_guards_hooks_and_zero_sync_cuda() -> None:
    """Verify allow_hook=False, partial accum_numel, non-FP32 bucket, bucket rebuild, launch_enter_hook, & 0-sync!"""
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(444)
    sizes = [32768, 32768]
    tot = sum(sizes)
    bufs = [torch.randn(sz, device=dev, dtype=torch.float32) * 0.05 for sz in sizes]
    params = [nn.Parameter(torch.empty_like(b)) for b in bufs]
    for p, b in zip(params, bufs):
        p.grad = b

    zc = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
    hs = DDPBF16ZClipHookState(None, zc, expected_trainable_numel=tot, world_size_override=8, all_reduce_fn=_mock_noop_allreduce_future)

    # 1. Partial bucket coverage (accum_numel != expected_trainable_numel) -> safe zero + exact fallback!
    hs.reset_step()
    bf16_zclip_comm_hook(hs, _MockGradBucket(0, bufs[0])).wait()  # only bucket 0!
    n_fb, _ = finalize_zclip_from_hook(zc, params, hs, allow_hook=True)
    exp_n = torch.linalg.vector_norm(torch.cat([b.reshape(-1) for b in bufs])).item()
    assert hs.hook_fallback_steps == 1
    assert abs(float(n_fb.item()) - exp_n) / exp_n < 1e-4

    # 2. allow_hook=False (is_profile_allreduce) -> safe fallback!
    hs.reset_step()
    for i, b in enumerate(bufs):
        bf16_zclip_comm_hook(hs, _MockGradBucket(i, b)).wait()
    finalize_zclip_from_hook(zc, params, hs, allow_hook=False)
    assert hs.hook_fallback_steps == 2

    # 3. Bucket size rebuild -> evicts stale scratch slab for bucket 0 cleanly!
    b0_new = torch.randn(49152, device=dev, dtype=torch.float32) * 0.05
    hs.get_bf16_scratch(0, b0_new)
    assert (0, 49152) in hs._bf16_scratch and (0, 32768) not in hs._bf16_scratch

    # 3b. Aborted-step dirty-accumulator guard: hook accumulates, finalize is SKIPPED, reset_step() MUST zero!
    hs.reset_step()
    bf16_zclip_comm_hook(hs, _MockGradBucket(0, bufs[0])).wait()
    assert float(zc._total_sq_buf.item()) > 0.0
    hs.reset_step()  # previous step was never finalized -> must auto-zero!
    assert float(zc._total_sq_buf.item()) == 0.0

    # 3c (`#505` P0 regression): NO manual reset_step() across normal -> no_sync() -> normal steps!
    zc_ns = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
    hs_ns = DDPBF16ZClipHookState(None, zc_ns, expected_trainable_numel=tot, world_size_override=8, all_reduce_fn=_mock_noop_allreduce_future)
    # Step 1: normal hook path -> finalize MUST auto-reset step counters to 0!
    for i, b in enumerate(bufs):
        b.copy_(torch.randn_like(b) * 0.05)
        bf16_zclip_comm_hook(hs_ns, _MockGradBucket(i, b)).wait()
    n1, _ = finalize_zclip_from_hook(zc_ns, params, hs_ns, allow_hook=True)
    assert hs_ns.hook_fast_path_steps == 1 and hs_ns.hook_fallback_steps == 0
    assert hs_ns.buckets_accumulated == 0 and hs_ns.accum_numel == 0 and float(n1.item()) > 0.0
    # Step 2: no_sync() (hook does NOT fire, NO reset_step() called!) -> MUST fallback & compute true_norm != 0!
    for b in bufs:
        b.fill_(0.25)
    true_n2 = torch.linalg.vector_norm(torch.cat([b.reshape(-1) for b in bufs])).item()
    n2, _ = finalize_zclip_from_hook(zc_ns, params, hs_ns, allow_hook=True)
    assert hs_ns.hook_fast_path_steps == 1 and hs_ns.hook_fallback_steps == 1
    assert abs(float(n2.item()) - true_n2) / true_n2 < 1e-4
    # Step 3: normal hook path (again NO reset_step() called!) -> MUST hit fast path cleanly!
    for i, b in enumerate(bufs):
        b.copy_(torch.randn_like(b) * 0.05)
        bf16_zclip_comm_hook(hs_ns, _MockGradBucket(i, b)).wait()
    n3, _ = finalize_zclip_from_hook(zc_ns, params, hs_ns, allow_hook=True)
    assert hs_ns.hook_fast_path_steps == 2 and hs_ns.hook_fallback_steps == 1 and float(n3.item()) > 0.0

    # Restore original bucket 0 size & warm up steady state
    hs.reset_step()
    for i, b in enumerate(bufs):
        bf16_zclip_comm_hook(hs, _MockGradBucket(i, b)).wait()
    finalize_zclip_from_hook(zc, params, hs, allow_hook=True)
    torch.cuda.synchronize(dev)

    # 4. ZERO host-device syncs during steady-state hook pack + unpack + finalize!
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(5):
            hs.reset_step()
            for i, b in enumerate(bufs):
                bf16_zclip_comm_hook(hs, _MockGradBucket(i, b)).wait()
            finalize_zclip_from_hook(zc, params, hs, allow_hook=True)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize(dev)

    # 5. Live post-import triton.knobs.runtime.launch_enter_hook bypass!
    hits = [0]
    prev_hook = triton.knobs.runtime.launch_enter_hook
    try:
        triton.knobs.runtime.launch_enter_hook = lambda _meta: hits.__setitem__(0, hits[0] + 1)
        hs.reset_step()
        for i, b in enumerate(bufs):
            bf16_zclip_comm_hook(hs, _MockGradBucket(i, b)).wait()
        finalize_zclip_from_hook(zc, params, hs, allow_hook=True)
        assert hits[0] >= 5  # 2 pack + 2 unpack + 1 finalize
    finally:
        triton.knobs.runtime.launch_enter_hook = prev_hook


@requires_cuda
def test_two_phase_ev_bwd_done_gate_and_launch_depth_cap_cuda() -> None:
    """Prove on GB300 CUDA that Stage-B aug strictly waits for `ev_bwd_done`, static uint8 ring has 0 churn, & LaunchCap works!"""
    dev = torch.device("cuda")
    ctrl = TwoPhaseBwdGatedCopyStream(device=dev, gpu_queue_depth=3, gate_aug_on_bwd=True)
    host_rgb = torch.randint(0, 255, (2, 4, 64, 64, 3), dtype=torch.uint8, pin_memory=True)

    # Prime 2 batches + verify static uint8 ring reuses exact data_ptrs (0 allocator churn!)
    seen_ptrs: list[int] = []
    ev_aug_start = torch.cuda.Event(enable_timing=True)
    ev_bwd_done_ts = torch.cuda.Event(enable_timing=True)

    def _aug_record(slot: dict[str, torch.Tensor], meta: dict[str, Any]) -> torch.Tensor:
        seen_ptrs.append(int(slot["rgb_u8"].data_ptr()))
        if meta.get("record_start"):
            ev_aug_start.record(ctrl.copy_stream)
        return slot["rgb_u8"].to(dtype=torch.bfloat16) * (1.0 / 255.0)

    # Prime 1 batch
    ctrl.stage_h2d({"rgb_u8": host_rgb}, meta={"record_start": False})
    ctrl.run_aug_on_staged(_aug_record, wait_bwd=False)
    _ = ctrl.consume_ready()

    # Stage next H2D BEFORE simulated heavy backward on main_stream
    ctrl.stage_h2d({"rgb_u8": host_rgb}, meta={"record_start": True})
    a = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    for _ in range(15):
        a = a @ a * 1e-3  # deliberate ~1-2 ms work on main_stream
    ev_bwd_done_ts.record()
    ctrl.set_bwd_done_event(ev_bwd_done_ts)
    assert ctrl.record_bwd_done_and_trigger(_aug_record, max_batches=1) == 1
    out = ctrl.consume_ready()
    torch.cuda.synchronize(dev)

    # Strict hardware causality proof: Stage-B aug on `_copy_stream` started AFTER `ev_bwd_done` on main_stream!
    delta_ms = float(ev_bwd_done_ts.elapsed_time(ev_aug_start))
    assert delta_ms >= -0.05, f"Stage-B aug fired BEFORE ev_bwd_done! elapsed={delta_ms} ms"
    assert out.shape == (2, 4, 64, 64, 3) and out.dtype == torch.bfloat16
    assert ctrl.aug_gated_count == 1

    # Stage 8 more cycles -> static ring (len=5) must NEVER allocate new ring buffers!
    ring_ptrs = {int(slot["rgb_u8"].data_ptr()) for slot in ctrl._stage_ring}
    for _ in range(8):
        ctrl.stage_h2d({"rgb_u8": host_rgb}, meta={"record_start": False})
        ctrl.record_bwd_done_and_trigger(_aug_record, max_batches=1)
        _ = ctrl.consume_ready()
    assert all(ptr in ring_ptrs for ptr in seen_ptrs)

    # StepLaunchDepthCap(launch_depth_cap=1) across 15 steps
    cap = StepLaunchDepthCap(launch_depth_cap=1, device=dev)
    for s in range(1, 16):
        cap.wait_before_step(s)
        _ = a * 1.001
        cap.record_after_step(s)
    torch.cuda.synchronize(dev)
    assert cap.sync_calls == 13


@requires_cuda
def test_ddp_bf16_zclip_hardware_audit_and_pilot_smoke_cuda() -> None:
    """Programmatic spill/SMEM audit (0 spills, SMEM <= 99 KiB) + pilot speedup check on GB300!"""
    res = benchmark_ddp_bf16_zclip_hook_pilot(
        total_params=128_000_000,
        bucket_caps_mb=(64,),
        world_size=8,
        warmup=3,
        iters=15,
    )
    b64 = res["bucket_64mb"]
    assert b64["zclip_speedup"] > 4.0, f"Expected >4x ZClip speedup, got {b64}"
    assert b64["a5_zclip_ms"] < 0.05, f"Expected 1-CTA ZClip < 0.05 ms, got {b64}"
    assert b64["total_speedup"] > 1.25, f"Expected net GPU total speedup > 1.25x, got {b64}"

    cks = get_ddp_zclip_compiled_kernels()
    assert len(cks) >= 3, f"Expected >=3 compiled DDP/ZClip kernels, got {sorted(cks)}"
    for name, ck in sorted(cks.items()):
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert spills == 0, f"Kernel {name} spilled {spills} registers!"
        assert smem <= 99 * 1024, f"Kernel {name} SMEM {smem} B exceeds 99 KiB!"


def test_unpatch_zclip_with_ddp_hook_class_and_instance_finalize_compat_cpu() -> None:
    """`a077ac9` compat (`#803` [P1] #6): `unpatch_zclip_with_ddp_hook` must never `delattr` a class-level `finalize_from_hook_accum`."""

    class _NativeA077ZClipStub(FusedGPUZClip):
        def finalize_from_hook_accum(self, parameters, hs=None, *, allow_hook=True):  # type: ignore[override]
            return "native_class_method"

    # 1. Class-level `finalize_from_hook_accum` (matching `a077ac9` `second_opt.vos.ema_clip.FusedGPUZClip`)
    z_cls = _NativeA077ZClipStub(torch.device("cpu"), apply_scale=False)
    assert "finalize_from_hook_accum" not in z_cls.__dict__
    assert z_cls.finalize_from_hook_accum([]) == "native_class_method"

    patch_zclip_with_ddp_hook(z_cls)
    assert getattr(z_cls, "_gen9_ddp_hook_patched", False) is True
    assert "finalize_from_hook_accum" in z_cls.__dict__

    unpatch_zclip_with_ddp_hook(z_cls)
    assert getattr(z_cls, "_gen9_ddp_hook_patched", False) is False
    assert "finalize_from_hook_accum" not in z_cls.__dict__
    assert z_cls.finalize_from_hook_accum([]) == "native_class_method"

    # Repeat unpatch + forced stale-flag unpatch must NEVER raise AttributeError!
    unpatch_zclip_with_ddp_hook(z_cls)
    z_cls._gen9_ddp_hook_patched = True  # type: ignore[attr-defined]
    unpatch_zclip_with_ddp_hook(z_cls)
    assert z_cls.finalize_from_hook_accum([]) == "native_class_method"

    # 2. Pre-existing instance-level `finalize_from_hook_accum` is cleanly saved & restored
    z_inst = FusedGPUZClip(torch.device("cpu"), apply_scale=False)
    custom_fn = lambda *a, **kw: "custom_instance_fn"  # noqa: E731
    z_inst.finalize_from_hook_accum = custom_fn  # type: ignore[attr-defined]
    patch_zclip_with_ddp_hook(z_inst)
    assert z_inst.finalize_from_hook_accum is not custom_fn
    unpatch_zclip_with_ddp_hook(z_inst)
    assert z_inst.finalize_from_hook_accum is custom_fn
    assert z_inst.finalize_from_hook_accum() == "custom_instance_fn"
