"""Unit, FP64 gradcheck, `FakeTensorMode`, `torch.compile(fullgraph=True)`, `CUDAGraph`,
DDP stride, and Gen-10 (`K=3`) parity tests for Priority 5b (`fused_resid_add_and_memset_sm103.py`).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from second_opt import model as sm
from second_opt.vos import gdn2, models as vm
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.models import build_vos_model, partition_vos_model

from gb300_speedup_lab.compile_stem import fused_resid_add_and_memset_sm103 as p5b
from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1
from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
    FusedResidMemsetConfig,
    audit_sm103_spills,
    fused_convnext_block2d,
    patch_embed_frame_add,
    patch_fused_resid_add_and_memset_sm103,
    stem_t0_slice_add,
    unpatch_fused_resid_add_and_memset_sm103,
)


def _randn_4d(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    memory_format: torch.memory_format = torch.contiguous_format,
    device: torch.device | str | None = None,
    requires_grad: bool = False,
) -> torch.Tensor:
    t = torch.randn(shape, dtype=dtype, device=device).to(memory_format=memory_format)
    return t.detach().requires_grad_(requires_grad)


def test_offline_sm103a_ptxas_zero_spills_and_smem() -> None:
    res = audit_sm103_spills()
    assert len(res) >= 27
    for name, info in res.items():
        assert info["stack_bytes"] == 0, f"{name}: {info}"
        assert info["spill_stores_bytes"] == 0, f"{name}: {info}"
        assert info["spill_loads_bytes"] == 0, f"{name}: {info}"
        assert info["smem_bytes"] <= 99 * 1024, f"{name}: {info}"
        assert 1 <= info["regs"] <= 254, f"{name}: {info}"


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("hw", [(6, 10), (9, 5)])  # landscape & portrait
def test_stem_t0_slice_add_fp64_gradcheck_and_layout(
    T: int, channels_last: bool, hw: tuple[int, int]
) -> None:
    torch.manual_seed(101 + T)
    B, C = 2, 8
    H, W = hw
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    f4 = _randn_4d((B * T, C, H, W), dtype=torch.float64, memory_format=fmt, requires_grad=True)
    p4 = _randn_4d((B, C, H, W), dtype=torch.float64, memory_format=fmt, requires_grad=True)

    assert torch.autograd.gradcheck(lambda a, b: stem_t0_slice_add(a, b, B, T), (f4, p4), eps=1e-6, atol=1e-5)
    out = stem_t0_slice_add(f4, p4, B, T)
    assert out.is_contiguous(memory_format=fmt)


@pytest.mark.parametrize("T", [1, 3])
def test_patch_embed_frame_add_fp64_gradcheck_and_t1_prop_grad_none(T: int) -> None:
    torch.manual_seed(202 + T)
    B, Hp, Wp, D = 2, 3, 4, 8
    x = torch.randn((B, T, Hp, Wp, D), dtype=torch.float64, requires_grad=True)
    pm = torch.randn((B, Hp, Wp, D), dtype=torch.float64, requires_grad=True)
    pe = torch.randn((1, 1, 1, 1, D), dtype=torch.float64, requires_grad=True)
    pr = torch.randn((1, 1, 1, 1, D), dtype=torch.float64, requires_grad=True)

    if T > 1:
        assert torch.autograd.gradcheck(patch_embed_frame_add, (x, pm, pe, pr), eps=1e-6, atol=1e-5)
    else:
        y = patch_embed_frame_add(x, pm, pe, pr)
        y.sum().backward()
        assert pr.grad is None
        assert pe.grad is not None and pm.grad is not None and x.grad is not None


@pytest.mark.parametrize("approx", ["none", "tanh"])
@pytest.mark.parametrize("channels_last", [False, True])
def test_convnext_block2d_fp64_gradcheck(approx: str, channels_last: bool) -> None:
    torch.manual_seed(303)
    N, C, H, W, G = 2, 8, 5, 6, 4
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    x = _randn_4d((N, C, H, W), dtype=torch.float64, memory_format=fmt, requires_grad=True)
    dw_w = _randn_4d((C, 1, 3, 3), dtype=torch.float64, memory_format=fmt, requires_grad=True)
    gn_w = torch.randn((C,), dtype=torch.float64, requires_grad=True)
    gn_b = torch.randn((C,), dtype=torch.float64, requires_grad=True)
    pw1_w = _randn_4d((2 * C, C, 1, 1), dtype=torch.float64, memory_format=fmt, requires_grad=True)
    pw2_w = _randn_4d((C, 2 * C, 1, 1), dtype=torch.float64, memory_format=fmt, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e, f: fused_convnext_block2d(
            a, b, c, d, e, f, num_groups=G, eps=1e-5, gelu_approximate=approx
        ),
        (x, dw_w, gn_w, gn_b, pw1_w, pw2_w),
        eps=1e-6,
        atol=1e-5,
    )


def test_decoder_and_rmsnorm_custom_ops_fp64_gradcheck() -> None:
    torch.manual_seed(404)
    # 1. pw1x1_conv_resid_add
    h = _randn_4d((2, 4, 5, 6), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    r = _randn_4d((2, 8, 5, 6), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    w = _randn_4d((8, 4, 1, 1), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: p5b._pw1x1_conv_resid_add_fwd_op(a, b, c, 3, 3, True),
        (h, r, w),
        eps=1e-6,
        atol=1e-5,
    )

    # 2. sobel_shared_f2_conv
    f2 = _randn_4d((2, 6, 5, 4), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    w3 = _randn_4d((6, 6, 3, 3), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    w1 = _randn_4d((1, 6, 1, 1), dtype=torch.float64, memory_format=torch.channels_last, requires_grad=True)
    b1 = torch.randn((1,), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: p5b._sobel_shared_f2_conv_fwd_op(a, b, c, d, 3),
        (f2, w3, w1, b1),
        eps=1e-6,
        atol=1e-5,
    )

    # 3. rmsnorm & add_rmsnorm (with unused x_sum AND used x_sum!)
    xr = torch.randn((2, 5, 16), dtype=torch.float64, requires_grad=True)
    rr = torch.randn((2, 5, 16), dtype=torch.float64, requires_grad=True)
    wr = torch.randn((16,), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: p5b._rmsnorm_zero_memset_fwd_op(a, b, 1e-6)[0],
        (xr, wr),
        eps=1e-6,
        atol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c: p5b._add_rmsnorm_zero_memset_fwd_op(a, b, c, 1e-6)[1],
        (xr, rr, wr),
        eps=1e-6,
        atol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c: p5b._add_rmsnorm_zero_memset_fwd_op(a, b, c, 1e-6)[0] * 0.3
        + p5b._add_rmsnorm_zero_memset_fwd_op(a, b, c, 1e-6)[1],
        (xr, rr, wr),
        eps=1e-6,
        atol=1e-5,
    )


def test_zero_batch_and_frozen_param_edge_cases() -> None:
    f4 = torch.empty((0, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    p4 = torch.empty((0, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    out = stem_t0_slice_add(f4, p4, 0, 2)
    assert out.shape == (0, 8, 4, 4)
    out.sum().backward()
    assert f4.grad is not None and f4.grad.shape == (0, 8, 4, 4)

    blk = vm.ConvNeXtBlock2D(16, expand=2)
    for p in blk.parameters():
        p.requires_grad_(False)
    blk.pw2.weight.requires_grad_(True)
    _ = p5b._bind_method_reversibly(blk, "forward", p5b._patched_convnext_block2d_forward)
    x = torch.randn((2, 16, 8, 8), requires_grad=True)
    y = blk(x)
    y.sum().backward()
    assert x.grad is not None and blk.pw2.weight.grad is not None and blk.dwconv.weight.grad is None


def test_model_invariants_groupnorm_partition_hooks_deepcopy_and_unpatch() -> None:
    preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"
    if preset not in vm.DEBUG_VOS_PRESETS:
        preset = next(iter(vm.DEBUG_VOS_PRESETS))
    m_ref = build_vos_model(preset)
    m = copy.deepcopy(m_ref)

    gn_before = sum(1 for s in m.modules() if isinstance(s, nn.GroupNorm))
    part_before = partition_vos_model(m)
    params_before = {k: p.shape for k, p in m.named_parameters()}
    bufs_before = {k: b.shape for k, b in m.named_buffers()}

    rep = patch_fused_resid_add_and_memset_sm103(m)
    assert rep.patched_highres_stems >= 1
    assert rep.patched_patch_embeds >= 1
    assert rep.patched_convnext_blocks >= 4

    gn_after = sum(1 for s in m.modules() if isinstance(s, nn.GroupNorm))
    part_after = partition_vos_model(m)
    assert gn_after == gn_before
    assert {k: p.shape for k, p in m.named_parameters()} == params_before
    assert {k: b.shape for k, b in m.named_buffers()} == bufs_before
    assert len(part_after.matrix_params) == len(part_before.matrix_params)
    assert [s.param.shape for s in part_after.matrix_params] == [s.param.shape for s in part_before.matrix_params]

    # Verify S14 invariant: zero hooks on any VOSHybridBlock!
    for blk in getattr(m, "blocks", []):
        assert not blk._forward_hooks
        assert not blk._forward_pre_hooks
        assert not blk._backward_hooks

    # Verify `copy.deepcopy(patched_model)` works cleanly without stale method references!
    m_copy = copy.deepcopy(m)
    frames = torch.randn(1, 2, 3, 64, 64)
    pm = (torch.rand(1, 1, 64, 64) > 0.5).float()
    out_copy = m_copy(frames, pm)
    out_copy["mask_logits"].sum().backward()

    # Clean unpatch restores exact methods & global interceptors
    unpatch_fused_resid_add_and_memset_sm103(m)
    unpatch_fused_resid_add_and_memset_sm103(m_copy)
    assert not getattr(m, "_gb300_5b_patched", False)
    assert len(p5b._GLOBAL_ORIGINALS) == 0


def test_fake_tensor_mode_no_constant_zero_traps() -> None:
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    with FakeTensorMode():
        f4 = _randn_4d((4, 32, 8, 8), dtype=torch.bfloat16, memory_format=torch.channels_last, requires_grad=True)
        p4 = _randn_4d((2, 32, 8, 8), dtype=torch.bfloat16, memory_format=torch.channels_last, requires_grad=True)
        out = stem_t0_slice_add(f4, p4, 2, 2)
        assert isinstance(out, FakeTensor) and out.shape == (4, 32, 8, 8)
        out.sum().backward()
        assert isinstance(f4.grad, FakeTensor) and isinstance(p4.grad, FakeTensor)

        blk = vm.ConvNeXtBlock2D(32, expand=2)
        p5b._bind_method_reversibly(blk, "forward", p5b._patched_convnext_block2d_forward)
        y = fused_convnext_block2d(
            f4, blk.dwconv.weight, blk.norm.weight, blk.norm.bias, blk.pw1.weight, blk.pw2.weight,
            num_groups=blk.norm.num_groups, eps=blk.norm.eps,
        )
        assert isinstance(y, FakeTensor)


def test_torch_library_opcheck_cpu_custom_ops() -> None:
    torch.manual_seed(455)
    f4 = torch.randn((6, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    p4 = torch.randn((2, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.stem_t0_slice_add_fwd, (f4, p4, 3, False))

    x = torch.randn((2, 3, 4, 4, 8), dtype=torch.float32, requires_grad=True)
    pm = torch.randn((2, 4, 4, 8), dtype=torch.float32, requires_grad=True)
    pe = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    pr = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.patch_embed_frame_add_fwd, (x, pm, pe, pr))

    xc = _randn_4d((2, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    dw = _randn_4d((8, 1, 3, 3), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    gw = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    gb = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    pw1 = _randn_4d((16, 8, 1, 1), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    pw2 = _randn_4d((8, 16, 1, 1), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.convnext_block2d_fwd, (xc, dw, gw, gb, pw1, pw2, 4, 1e-5, 1, 0, True))

    h = _randn_4d((2, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    r = _randn_4d((2, 16, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    w = _randn_4d((16, 8, 1, 1), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.pw1x1_conv_resid_add_fwd, (h, r, w, 0, 0, True))

    w3 = torch.randn((8, 8, 3, 3), dtype=torch.float32, requires_grad=True)
    w1 = torch.randn((1, 8, 1, 1), dtype=torch.float32, requires_grad=True)
    b1 = torch.randn((1,), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.sobel_shared_f2_conv_fwd, (xc, w3, w1, b1, 0))

    xr = torch.randn((2, 5, 16), dtype=torch.float32, requires_grad=True)
    rr = torch.randn((2, 5, 16), dtype=torch.float32, requires_grad=True)
    wr = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_5b.rmsnorm_fwd, (xr, wr, 1e-6))
    torch.library.opcheck(torch.ops.gb300_5b.add_rmsnorm_fwd, (xr, rr, wr, 1e-6))

    ds = torch.randn((2, 10, 4), dtype=torch.float32)
    sw = torch.randn((4, 16), dtype=torch.float32)
    dp = torch.randn((2, 2, 16), dtype=torch.float32)
    torch.library.opcheck(torch.ops.gb300_5b.gdn2_xpool_salience_bwd_dx, (ds, sw, dp, True, True, 2, 10, 2, 2, 4, 0))


def test_cold_cache_fullgraph_compile_all_patched_modules() -> None:
    torch.manual_seed(466)
    preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"
    if preset not in vm.DEBUG_VOS_PRESETS:
        preset = next(iter(vm.DEBUG_VOS_PRESETS))
    m = build_vos_model(preset).eval()
    patch_fused_resid_add_and_memset_sm103(m)
    try:
        B, T, H, W = 2, 2, 64, 64
        frames = torch.randn((B, T, 3, H, W), requires_grad=True)
        pm = (torch.rand((B, 2, H, W)) > 0.5).float()
        id_s4 = torch.randn((B, 2, m.stem.s4_blk.pw2.out_channels))
        id_s16 = torch.randn((B, 2, m.patch_embed.rgb_proj.out_channels))

        torch._dynamo.reset()
        c_stem = torch.compile(m.stem, backend="aot_eager", fullgraph=True)
        f2, f4 = c_stem(frames, pm, id_emb_s4=id_s4)
        (f2.sum() + f4.sum()).backward()

        torch._dynamo.reset()
        c_pe = torch.compile(m.patch_embed, backend="aot_eager", fullgraph=True)
        tok = c_pe(frames.detach().requires_grad_(True), pm, id_emb_s16=id_s16)
        tok.sum().backward()

        dp_skip = next((s for s in m.modules() if isinstance(s, vm.DualPathS4PromptSkip)), None)
        if dp_skip is not None:
            torch._dynamo.reset()
            c_dp = torch.compile(dp_skip, backend="aot_eager", fullgraph=True)
            out_dp = c_dp(f4.detach().requires_grad_(True), pm[:, :1], B, T)
            out_dp.sum().backward()

        sobel = next((s for s in m.modules() if isinstance(s, vm.SobelBoundaryConvexUpsample2x)), None)
        if sobel is not None:
            torch._dynamo.reset()
            c_sb = torch.compile(sobel, backend="aot_eager", fullgraph=True)
            out_sb = c_sb(f2.detach().requires_grad_(True), (H, W), frames.detach())
            out_sb.sum().backward()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m)
        torch._dynamo.reset()


def test_empty_batch_convnext_and_all_custom_ops_backward() -> None:
    for channels_last in (False, True):
        fmt = torch.channels_last if channels_last else torch.contiguous_format
        blk = vm.ConvNeXtBlock2D(8, expand=2)
        if channels_last:
            blk = blk.to(memory_format=torch.channels_last)
        x0 = _randn_4d((0, 8, 4, 4), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        y0 = fused_convnext_block2d(
            x0,
            blk.dwconv.weight,
            blk.norm.weight,
            blk.norm.bias,
            blk.pw1.weight,
            blk.pw2.weight,
            num_groups=blk.norm.num_groups,
            eps=blk.norm.eps,
        )
        assert y0.shape == (0, 8, 4, 4)
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (0, 8, 4, 4)
        assert blk.dwconv.weight.grad is not None and blk.dwconv.weight.grad.stride() == blk.dwconv.weight.stride()

    h0 = _randn_4d((0, 4, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    r0 = _randn_4d((0, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    w0 = _randn_4d((8, 4, 1, 1), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    yp = p5b._pw1x1_conv_resid_add_fwd_op(h0, r0, w0, 0, 0, True)
    yp.sum().backward()
    assert h0.grad is not None and r0.grad is not None and w0.grad is not None

    xr0 = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    rr0 = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    wr0 = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    yr0, _ = p5b._rmsnorm_zero_memset_fwd_op(xr0, wr0, 1e-6)
    yr0.sum().backward()
    ys0, yn0, _ = p5b._add_rmsnorm_zero_memset_fwd_op(xr0, rr0, wr0, 1e-6)
    (ys0.sum() + yn0.sum()).backward()
    assert xr0.grad is not None and wr0.grad is not None


@pytest.mark.parametrize("channels_last", [False, True])
def test_singleton_1x1_spatial_fake_vs_real_stride_exactness(channels_last: bool) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    fmt = torch.channels_last if channels_last else torch.contiguous_format
    f4 = _randn_4d((4, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
    p4 = _randn_4d((2, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
    dw = _randn_4d((8, 1, 3, 3), dtype=torch.float32, memory_format=fmt, requires_grad=True)
    gw = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    gb = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    pw1 = _randn_4d((16, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
    pw2 = _randn_4d((8, 16, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)

    y_st_real = stem_t0_slice_add(f4, p4, 2, 2)
    y_cn_real = fused_convnext_block2d(f4, dw, gw, gb, pw1, pw2, num_groups=4)

    with FakeTensorMode():
        f4_f = _randn_4d((4, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        p4_f = _randn_4d((2, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        dw_f = _randn_4d((8, 1, 3, 3), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        gw_f = torch.randn((8,), dtype=torch.float32, requires_grad=True)
        gb_f = torch.randn((8,), dtype=torch.float32, requires_grad=True)
        pw1_f = _randn_4d((16, 8, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        pw2_f = _randn_4d((8, 16, 1, 1), dtype=torch.float32, memory_format=fmt, requires_grad=True)
        y_st_fake = stem_t0_slice_add(f4_f, p4_f, 2, 2)
        y_cn_fake = fused_convnext_block2d(f4_f, dw_f, gw_f, gb_f, pw1_f, pw2_f, num_groups=4)

    assert y_st_real.stride() == y_st_fake.stride()
    assert y_cn_real.stride() == y_cn_fake.stride()


def test_op_boundary_shape_and_bounds_validation() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    for ctx_fn in (None, FakeTensorMode):
        cm = ctx_fn() if ctx_fn is not None else p5b.torch.enable_grad()
        with cm:
            f4 = torch.randn((4, 8, 4, 4))
            p4_bad = torch.randn((1, 8, 4, 4))  # B mismatch (1 != 2)
            with pytest.raises(ValueError):
                stem_t0_slice_add(f4, p4_bad, 2, 2)

            x5 = torch.randn((2, 3, 4, 4, 8))
            pm_bad = torch.randn((1, 4, 4, 8))
            pe = torch.randn((8,))
            with pytest.raises(ValueError):
                patch_embed_frame_add(x5, pm_bad, pe, pe)

            # Undersized dsal / dpool / R + T*N > L in gdn2_xpool_salience_bwd_dx must raise ValueError (zero OOB!)
            sw = torch.randn((4, 16))
            ds_bad = torch.randn((1, 10, 4))
            dp_ok = torch.randn((2, 2, 16))
            with pytest.raises(ValueError):
                p5b._gdn2_xpool_salience_bwd_dx_op(ds_bad, sw, dp_ok, True, True, 2, 10, 2, 2, 4, 0)
            with pytest.raises(ValueError):
                p5b._gdn2_xpool_salience_bwd_dx_op(
                    torch.randn((2, 10, 4)), sw, dp_ok, True, True, 2, 10, 4, 2, 4, 0  # R+T*N = 12 > L=10
                )

            # RMSNorm weight dim mismatch & add_rmsnorm residual mismatch & float8/int dtype rejection
            with pytest.raises(ValueError):
                p5b._rmsnorm_zero_memset_fwd_op(torch.randn((2, 16)), torch.randn((8,)), 1e-6)
            with pytest.raises(ValueError):
                p5b._add_rmsnorm_zero_memset_fwd_op(torch.randn((2, 16)), torch.randn((2, 8)), torch.randn((16,)), 1e-6)
            with pytest.raises(ValueError):
                p5b._rmsnorm_zero_memset_fwd_op(
                    torch.zeros((2, 16), dtype=torch.float8_e4m3fn), torch.randn((16,)), 1e-6
                )


def test_hyena_toeplitz_patch_order_compatibility_and_fail_closed_unpatch() -> None:
    from second_opt.vos import hyena_nd

    orig_op = hyena_nd._hyena_fftconv2d_v1_fwd_op
    calls: list[str] = []

    def _fake_toep(x: torch.Tensor, k: torch.Tensor, s: torch.Tensor, ch: int, cw: int, save_cache: bool = True) -> torch.Tensor:
        calls.append("toep")
        return x

    _fake_toep._is_hyena_toeplitz = True  # type: ignore[attr-defined]
    _fake_toep._toep_orig_v1 = orig_op  # type: ignore[attr-defined]

    m = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    # Order 1: toeplitz -> memset (must delegate to toeplitz!)
    hyena_nd._hyena_fftconv2d_v1_fwd_op = _fake_toep
    try:
        patch_fused_resid_add_and_memset_sm103(m)
        t = torch.randn((1, 4, 4, 4))
        with p5b.patched_execution_scope():
            _ = hyena_nd._hyena_fftconv2d_v1_fwd_op(t, t, t, 4, 4, True)
        assert calls == ["toep"]
        unpatch_fused_resid_add_and_memset_sm103(m)
        assert hyena_nd._hyena_fftconv2d_v1_fwd_op is _fake_toep
    finally:
        hyena_nd._hyena_fftconv2d_v1_fwd_op = orig_op

    # Order 2: memset -> external unknown wrapper -> out-of-order unpatch raises RuntimeError atomically!
    def _unknown_foreign(x: torch.Tensor, k: torch.Tensor, s: torch.Tensor, ch: int, cw: int, save_cache: bool = True) -> torch.Tensor:
        return x

    patch_fused_resid_add_and_memset_sm103(m)
    installed_by_5b = hyena_nd._hyena_fftconv2d_v1_fwd_op
    hyena_nd._hyena_fftconv2d_v1_fwd_op = _unknown_foreign
    try:
        with pytest.raises(RuntimeError, match="Cannot unpatch"):
            unpatch_fused_resid_add_and_memset_sm103(m)
        assert getattr(m, "_gb300_5b_patched", False) is True
    finally:
        hyena_nd._hyena_fftconv2d_v1_fwd_op = installed_by_5b
        unpatch_fused_resid_add_and_memset_sm103(m)
    assert hyena_nd._hyena_fftconv2d_v1_fwd_op is orig_op


def test_pre_existing_user_root_forward_preserved() -> None:
    called: list[str] = []

    class _ToyRoot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blk = vm.ConvNeXtBlock2D(8, expand=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blk(x)

    root = _ToyRoot()

    def _custom_fwd(x: torch.Tensor) -> torch.Tensor:
        called.append("custom")
        return _ToyRoot.forward(root, x)

    root.forward = _custom_fwd  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(root)
    try:
        out = root(x=torch.randn(1, 8, 4, 4))
        assert out.shape == (1, 8, 4, 4)
        assert called == ["custom"]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(root)
    assert root.__dict__.get("forward") is _custom_fwd


def test_foreign_convnext_forward_not_clobbered_by_default() -> None:
    calls: list[str] = []
    blk = vm.ConvNeXtBlock2D(8, expand=2)

    def _foreign_fwd(x: torch.Tensor) -> torch.Tensor:
        calls.append("foreign")
        return vm.ConvNeXtBlock2D.forward(blk, x)

    blk.forward = _foreign_fwd  # type: ignore[method-assign]
    blk._stem_dw3x3_gn_patched = True  # type: ignore[attr-defined]
    m = nn.Sequential(blk)
    rep = patch_fused_resid_add_and_memset_sm103(m)
    try:
        assert rep.patched_convnext_blocks == 0
        out = m(torch.randn(1, 8, 4, 4))
        assert out.shape == (1, 8, 4, 4) and calls == ["foreign"]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m)
    assert blk.__dict__.get("forward") is _foreign_fwd


def test_torch_compile_dynamic_batch_symint_fullgraph_zero_recompiles() -> None:
    """Regression for `#1579-1`: `mark_dynamic(..., 0)` + `torch.compile(fullgraph=True, dynamic=True)`
    must never call `int(SymInt)` or emit batch-dependent guards in `register_fake` / `setup_ctx` / `bwd`."""
    torch.manual_seed(515)
    T, H, W = 2, 16, 16

    class _Dynamic5BHarness(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = vm.HighResBoundaryStem(c2=32, c4=64)
            self.pe = vm.PromptPatchEmbed(patch_size=16, d_model=64)
            self.cn_narrow = vm.ConvNeXtBlock2D(32, expand=2)
            self.cn_wide = vm.ConvNeXtBlock2D(128, expand=2)
            self.pw_w = nn.Parameter(_randn_4d((64, 64, 1, 1), dtype=torch.float32, memory_format=torch.channels_last))
            self.sb_w3 = nn.Parameter(_randn_4d((32, 32, 3, 3), dtype=torch.float32, memory_format=torch.channels_last))
            self.sb_w1 = nn.Parameter(_randn_4d((1, 32, 1, 1), dtype=torch.float32, memory_format=torch.channels_last))
            self.sb_b1 = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            self.rms_w = nn.Parameter(torch.ones((64,), dtype=torch.float32))
            self.gn_w = nn.Parameter(torch.ones((64,), dtype=torch.float32))
            self.gn_b = nn.Parameter(torch.zeros((64,), dtype=torch.float32))

        def forward(self, frames: torch.Tensor, pm: torch.Tensor, x_wide: torch.Tensor) -> torch.Tensor:
            f2, f4 = self.stem(frames, pm)
            f2_cn = fused_convnext_block2d(
                f2,
                self.cn_narrow.dwconv.weight,
                self.cn_narrow.norm.weight,
                self.cn_narrow.norm.bias,
                self.cn_narrow.pw1.weight,
                self.cn_narrow.pw2.weight,
                num_groups=self.cn_narrow.norm.num_groups,
                eps=self.cn_narrow.norm.eps,
            )
            xw_cn = fused_convnext_block2d(
                x_wide,
                self.cn_wide.dwconv.weight,
                self.cn_wide.norm.weight,
                self.cn_wide.norm.bias,
                self.cn_wide.pw1.weight,
                self.cn_wide.pw2.weight,
                num_groups=self.cn_wide.norm.num_groups,
                eps=self.cn_wide.norm.eps,
            )
            f4_gn = F.gelu(F.group_norm(f4, 8, self.gn_w, self.gn_b, 1e-5))
            f4_pw = p5b._pw1x1_conv_resid_add_fwd_op(f4_gn, f4, self.pw_w, 0, 0, True)
            ha, logits_s2 = p5b._sobel_shared_f2_conv_fwd_op(f2_cn, self.sb_w3, self.sb_w1, self.sb_b1, 0)
            tok = self.pe(frames, pm)
            tok_y, _ = p5b._rmsnorm_zero_memset_fwd_op(tok, self.rms_w, 1e-6)
            tok_s, tok_n, _ = p5b._add_rmsnorm_zero_memset_fwd_op(tok_y, tok, self.rms_w, 1e-6)
            return f4_pw.mean() + ha.mean() + logits_s2.mean() + xw_cn.mean() + tok_s.mean() + tok_n.mean()

    mod = _Dynamic5BHarness()
    mod.stem = mod.stem.to(memory_format=torch.channels_last)
    mod.stem._channels_last_input = True
    mod.cn_narrow = mod.cn_narrow.to(memory_format=torch.channels_last)
    mod.cn_wide = mod.cn_wide.to(memory_format=torch.channels_last)
    patch_fused_resid_add_and_memset_sm103(mod)
    try:
        torch._dynamo.reset()
        comp_cnt = 0

        def _counting_aot(gm: Any, example_inputs: Any):
            nonlocal comp_cnt
            comp_cnt += 1
            return torch._dynamo.lookup_backend("aot_eager")(gm, example_inputs)

        c_mod = torch.compile(mod, backend=_counting_aot, fullgraph=True, dynamic=True)
        comp_after_first: int | None = None
        for idx, B in enumerate((4, 5, 7)):
            mod.zero_grad(set_to_none=True)
            fr = torch.randn((B, T, 3, H, W), requires_grad=True)
            pm = (torch.rand((B, 1, H, W)) > 0.5).float()
            xw = _randn_4d((B * T, 128, 5, 5), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
            torch._dynamo.mark_dynamic(fr, 0)
            torch._dynamo.mark_dynamic(pm, 0)
            torch._dynamo.mark_dynamic(xw, 0)
            loss = c_mod(fr, pm, xw)
            loss.backward()
            assert fr.grad is not None and xw.grad is not None
            if idx == 0:
                comp_after_first = comp_cnt
                assert comp_after_first >= 1
            else:
                assert comp_cnt == comp_after_first, (
                    f"Unexpected recompile at B={B}: {comp_cnt} != {comp_after_first}"
                )

        # Also verify Pillar 7 `_fgn_*_zm_fwd.register_fake` directly on genuine `SymInt` FakeTensors
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            s0 = shape_env.create_unbacked_symint()
            torch._check(s0 >= 2)
            fa = torch.empty((s0, 64, 8, 8), dtype=torch.float32)
            fup = torch.empty((s0, 256, 4, 4), dtype=torch.float32)
            fgw = torch.ones((64,), dtype=torch.float32)
            fdw = torch.ones((64, 1, 3, 3), dtype=torch.float32)
            assert not isinstance(fa.shape[0], int)
            y1, m1, _ = p5b._fgn_gn_gelu_zm_fwd(fa, fgw, fgw, 8, 1e-5, 1, 0, True)
            y2, m2, _ = p5b._fgn_ps2_add_gn_gelu_zm_fwd(fup, fa, fgw, fgw, 8, 1e-5, 1, 0, True)
            y3, m3, _ = p5b._fgn_add_gn_gelu_zm_fwd(fa, fa, fgw, fgw, 8, 1e-5, 1, 0, True)
            y4, m4, _ = p5b._fgn_dw3x3_gn_zm_fwd(fa, fdw, fgw, fgw, 8, 1e-5, 0, True)
            assert y1.shape == fa.shape and y2.shape == fa.shape and y3.shape == fa.shape and y4.shape == fa.shape
            assert m1.shape[0] == fa.shape[0] and m2.shape[0] == fup.shape[0]
            assert m3.shape[0] == fa.shape[0] and m4.shape[0] == fa.shape[0]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(mod)
        torch._dynamo.reset()


def test_cpu_autocast_compile_vs_eager_parity_and_inplace_h_mutation() -> None:
    """Regression for `#1600` & `#1650-5`: (1) `AutocastCPU` eager vs `torch.compile(fullgraph=True)` exact dtype/value
    parity (`FP32` residual + `BF16` branch promotes to `FP32`), (2) mutating `h` in-place after `_pw1x1_conv_resid_add_fwd_op`
    when only `resid.requires_grad=True`, and (3) NCHW `resid` + `channels_last` `dy` stride exactness (incl. `N == 0`)."""
    torch.manual_seed(616)
    # (1) CPU autocast eager vs fullgraph compile parity
    x32 = _randn_4d((2, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    dw = _randn_4d((8, 1, 3, 3), dtype=torch.float32, memory_format=torch.channels_last)
    gw = torch.ones((8,), dtype=torch.float32)
    gb = torch.zeros((8,), dtype=torch.float32)
    pw1 = _randn_4d((16, 8, 1, 1), dtype=torch.float32, memory_format=torch.channels_last)
    pw2 = _randn_4d((8, 16, 1, 1), dtype=torch.float32, memory_format=torch.channels_last)
    w3 = _randn_4d((8, 8, 3, 3), dtype=torch.float32, memory_format=torch.channels_last)
    w1 = _randn_4d((1, 8, 1, 1), dtype=torch.float32, memory_format=torch.channels_last)
    b1 = torch.zeros((1,), dtype=torch.float32)
    rw = torch.ones((8,), dtype=torch.float32)

    def _fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_cn = fused_convnext_block2d(inp, dw, gw, gb, pw1, pw2, num_groups=4)
        y_pw = p5b._pw1x1_conv_resid_add_fwd_op(inp, inp, w3[:, :, :1, :1], 0, 0, True)
        ha, _ = p5b._sobel_shared_f2_conv_fwd_op(inp, w3, w1, b1, 0)
        yr, _ = p5b._rmsnorm_zero_memset_fwd_op(inp.permute(0, 2, 3, 1), rw, 1e-6)
        return y_cn, y_pw + ha, yr

    torch._dynamo.reset()
    c_fn = torch.compile(_fn, backend="aot_eager", fullgraph=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        e_cn, e_pw, e_yr = _fn(x32)
        c_cn, c_pw, c_yr = c_fn(x32.detach().clone().requires_grad_(True))
    assert e_cn.dtype == c_cn.dtype == torch.float32
    assert e_pw.dtype == c_pw.dtype == torch.float32
    assert e_yr.dtype == c_yr.dtype == torch.float32
    torch.testing.assert_close(e_cn, c_cn, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(e_pw, c_pw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(e_yr, c_yr, atol=1e-5, rtol=1e-5)
    torch._dynamo.reset()

    # (2) Mutating `h` in-place when ONLY `resid.requires_grad=True` must NOT raise saved-tensor version error
    h_mut = _randn_4d((2, 4, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=False)
    r_req = _randn_4d((2, 8, 4, 4), dtype=torch.float32, memory_format=torch.contiguous_format, requires_grad=True)
    w_frz = _randn_4d((8, 4, 1, 1), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=False)
    y_res = p5b._pw1x1_conv_resid_add_fwd_op(h_mut, r_req, w_frz, 0, 0, True)
    h_mut.add_(1.0)
    dy_cl = _randn_4d((2, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last)
    y_res.backward(dy_cl)
    assert r_req.grad is not None and r_req.grad.stride() == r_req.stride()

    # (3) Empty N == 0 NCHW `resid` + `channels_last` `dy` preserves exact NCHW strides
    h0 = _randn_4d((0, 4, 4, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    r0_nchw = _randn_4d((0, 8, 4, 4), dtype=torch.float32, memory_format=torch.contiguous_format, requires_grad=True)
    y0 = p5b._pw1x1_conv_resid_add_fwd_op(h0, r0_nchw, w_frz, 0, 0, True)
    dy0_cl = _randn_4d((0, 8, 4, 4), dtype=torch.float32, memory_format=torch.channels_last)
    y0.backward(dy0_cl)
    assert r0_nchw.grad is not None and r0_nchw.grad.stride() == r0_nchw.stride()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 GPU required")
class TestGB300GPUParityAndPerf:
    def test_patch_embed_frame_add_large_grid_mbs8_512(self) -> None:
        # B*T*N = 8*8*1024 = 65536 > 65535 grid-axis-1 cap (regression for mbs=8 @ 512^2 T=8).
        dev = torch.device("cuda")
        B, T, Hp, Wp, D = 8, 8, 32, 32, 64
        x = torch.randn((B, T, Hp, Wp, D), device=dev, dtype=torch.bfloat16)
        pm = torch.randn((B, Hp, Wp, D), device=dev, dtype=torch.bfloat16)
        pe = torch.randn((1, 1, 1, 1, D), device=dev, dtype=torch.float32)
        pr = torch.randn((1, 1, 1, 1, D), device=dev, dtype=torch.float32)
        y = patch_embed_frame_add(x, pm, pe, pr)
        ref = x.clone()
        ref[:, :1] = (x[:, :1] + pm.unsqueeze(1)) + pe.to(torch.bfloat16)
        ref[:, 1:] = x[:, 1:] + pr.to(torch.bfloat16)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
    def test_amax_slab_16byte_alignment(self) -> None:
        dev = torch.device("cuda")
        p5b._AMAX_SLAB.reset_device(dev)
        for _ in range(40):
            s = p5b._AMAX_SLAB.alloc_zero_i32(dev)
            assert s.shape == (1,) and s.dtype == torch.int32
            assert (s.data_ptr() & 15) == 0, f"Misaligned amax slot ptr={hex(s.data_ptr())}"
            assert int(s.item()) == 0

    @pytest.mark.parametrize("C", [64, 128, 192, 256])
    @pytest.mark.parametrize("channels_last", [True, False])
    def test_convnext_block2d_gpu_fp32_and_bf16_parity_and_ddp_strides(
        self, C: int, channels_last: bool
    ) -> None:
        torch.manual_seed(500 + C)
        dev = torch.device("cuda")
        fmt = torch.channels_last if channels_last else torch.contiguous_format
        b_ref = vm.ConvNeXtBlock2D(C, expand=2).to(device=dev)
        if channels_last:
            b_ref = b_ref.to(memory_format=torch.channels_last)
        b_opt = copy.deepcopy(b_ref)
        p5b._bind_method_reversibly(b_opt, "forward", p5b._patched_convnext_block2d_forward)

        x0 = _randn_4d((4, C, 24, 32), device=dev, dtype=torch.bfloat16, memory_format=fmt)
        dy = torch.randn_like(x0)

        xr = x0.clone().detach().requires_grad_(True)
        xo = x0.clone().detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr = b_ref(xr)
            yo = b_opt(xo)
        yr.backward(dy)
        yo.backward(dy)

        torch.testing.assert_close(yo, yr, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(xo.grad, xr.grad, atol=3e-2, rtol=3e-2)
        for (n, pr), (_, po) in zip(b_ref.named_parameters(), b_opt.named_parameters()):
            assert po.grad is not None and pr.grad is not None, n
            assert po.grad.stride() == po.stride(), f"DDP stride mismatch on {n}: {po.grad.stride()} != {po.stride()}"
            torch.testing.assert_close(po.grad, pr.grad, atol=5e-2, rtol=5e-2)

    def test_torch_compile_fullgraph_zero_breaks_on_stem_and_decoder_blocks(self) -> None:
        torch.manual_seed(606)
        dev = torch.device("cuda")
        stem_ref = vm.HighResBoundaryStem(c2=64, c4=128).to(dev)
        stem_ref = stem_ref.to(memory_format=torch.channels_last)
        stem_ref._channels_last_input = True
        stem_opt = copy.deepcopy(stem_ref)
        patch_fused_resid_add_and_memset_sm103(stem_opt)
        try:
            c_stem = torch.compile(stem_opt, fullgraph=True)
            frames = torch.randn((2, 3, 3, 64, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
            pm = (torch.rand((2, 1, 64, 64), device=dev, dtype=torch.bfloat16) > 0.5).to(torch.bfloat16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f2_r, f4_r = stem_ref(frames.detach().clone().requires_grad_(True), pm)
                f2_c, f4_c = c_stem(frames, pm)
            (f2_c.sum() + f4_c.sum()).backward()
            torch.testing.assert_close(f2_c, f2_r, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(f4_c, f4_r, atol=2e-2, rtol=2e-2)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(stem_opt)

    def test_gdn2_xpool_salience_and_s14_null_resid_dsum_gpu_parity(self) -> None:
        torch.manual_seed(707)
        dev = torch.device("cuda")
        B, T, H_sp, W_sp, R, D = 2, 3, 8, 8, 4, 256
        L = R + T * H_sp * W_sp

        blk_ref = vm.VOSHybridBlock(D, D * 2, "G", (T, H_sp, W_sp), mlp_type="relu2", head_dim=128).to(dev)
        nn.init.normal_(blk_ref.mixer.salience_proj.weight, std=0.05)
        convert_vos_trunk_to_fp8(blk_ref, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128))
        from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q
        nv4m.enable_nvfp4_mlp(blk_ref, min_m=64, skip_last_n_blocks=0)
        nv4q.enable_nvfp4_qkv(blk_ref, min_m=64, skip_first_n_blocks=0, skip_last_n_blocks=0)
        blk_opt = copy.deepcopy(blk_ref)

        x0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16)
        dy = torch.randn_like(x0)

        nv4m.seed_nvfp4_sr_rank(0, 42)
        nv4m.reset_nvfp4_amax_rings(blk_ref)
        xr = x0.clone().detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr = blk_ref.forward_flat_registers_pending(xr, None, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
        yr.backward(dy)

        patch_fused_resid_add_and_memset_sm103(blk_opt)
        try:
            nv4m.seed_nvfp4_sr_rank(0, 42)
            nv4m.reset_nvfp4_amax_rings(blk_opt)
            xo = x0.clone().detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yo = blk_opt.forward_flat_registers_pending(xo, None, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
            yo.backward(dy)

            torch.testing.assert_close(yo, yr, atol=5e-2, rtol=5e-2)
            assert xo.grad is not None and xr.grad is not None
            cos = F.cosine_similarity(xo.grad.float().flatten(), xr.grad.float().flatten(), dim=0).item()
            assert cos > 0.999, f"Low dx cosine similarity: {cos}"
            assert blk_opt.mixer.salience_proj.weight.grad is not None
            assert blk_ref.mixer.salience_proj.weight.grad is not None
            torch.testing.assert_close(
                blk_opt.mixer.salience_proj.weight.grad,
                blk_ref.mixer.salience_proj.weight.grad,
                atol=3e-2,
                rtol=3e-2,
            )
        finally:
            unpatch_fused_resid_add_and_memset_sm103(blk_opt)

    @pytest.mark.parametrize("multi_obj_k", [1, 3])
    def test_end_to_end_corrgdn2_gen10_parity_ddp_strides_cudagraph_and_add_memset_drop(
        self, multi_obj_k: int
    ) -> None:
        torch.manual_seed(808 + multi_obj_k)
        dev = torch.device("cuda")
        if multi_obj_k > 1 and "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3" in vm.DEBUG_VOS_PRESETS:
            preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3"
        elif multi_obj_k > 1:
            preset = next((k for k in vm.DEBUG_VOS_PRESETS if "mo_idbank" in k or "k3" in k), next(iter(vm.DEBUG_VOS_PRESETS)))
        else:
            preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"
            if preset not in vm.DEBUG_VOS_PRESETS:
                preset = next(iter(vm.DEBUG_VOS_PRESETS))

        m_ref = build_vos_model(preset).to(dev)
        if hasattr(m_ref, "enable_channels_last_conv"):
            m_ref.enable_channels_last_conv()
        patch_channels_last_1x1(m_ref)
        convert_vos_trunk_to_fp8(m_ref, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128))
        from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q
        nv4m.enable_nvfp4_mlp(m_ref, min_m=64, skip_last_n_blocks=1)
        nv4q.enable_nvfp4_qkv(m_ref, min_m=64)
        m_ref.eval()  # deterministic ID-bank / drop_path for parity check
        m_opt = copy.deepcopy(m_ref)

        B, T, H, W = 2, 4, 128, 128
        frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
        pm = (torch.rand((B, multi_obj_k, H, W), device=dev, dtype=torch.bfloat16) > 0.6).to(torch.bfloat16)
        valid_obj = torch.tensor([[True] * multi_obj_k] * B, device=dev) if multi_obj_k > 1 else None

        def _step(mod: nn.Module) -> torch.Tensor:
            mod.zero_grad(set_to_none=True)
            kw: dict[str, Any] = {"return_aux": True}
            if valid_obj is not None:
                kw["valid_objects"] = valid_obj
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = mod(frames, pm, **kw)
                loss = out["mask_logits"].float().square().mean()
            loss.backward()
            return out["mask_logits"].detach()

        # Warmup + profile unpatched baseline
        nv4m.seed_nvfp4_sr_rank(0, 42)
        _ = _step(m_ref)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof_ref:
            logits_ref = _step(m_ref)
        torch.cuda.synchronize()

        patch_fused_resid_add_and_memset_sm103(m_opt)
        try:
            nv4m.seed_nvfp4_sr_rank(0, 42)
            _ = _step(m_opt)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof_opt:
                logits_opt = _step(m_opt)
            torch.cuda.synchronize()

            cos = F.cosine_similarity(logits_opt.float().flatten(), logits_ref.float().flatten(), dim=0).item()
            assert cos > 0.998, f"Logits cosine={cos}"

            # Verify 100% DDP parameter `.grad.stride() == param.stride()`
            for name, p in m_opt.named_parameters():
                if p.grad is not None:
                    assert p.grad.stride() == p.stride(), f"DDP grad stride mismatch on {name}: {p.grad.stride()} != {p.stride()}"

            def _count_events(prof_obj: Any) -> tuple[int, int]:
                adds = 0
                memsets = 0
                for e in prof_obj.key_averages():
                    if "CUDAFunctor_add" in e.key:
                        adds += int(e.count)
                    if "Memset" in e.key:
                        memsets += int(e.count)
                return adds, memsets

            adds_ref, mem_ref = _count_events(prof_ref)
            adds_opt, mem_opt = _count_events(prof_opt)
            assert adds_opt < adds_ref, f"Expected fewer CUDAFunctor_add launches: {adds_opt} vs {adds_ref}"
            assert mem_opt < mem_ref, f"Expected fewer Memset launches: {mem_opt} vs {mem_ref}"
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m_opt)

    def test_cudagraph_and_zero_host_sync_on_all_5b_pillars(self) -> None:
        torch.manual_seed(850)
        dev = torch.device("cuda")
        B, T, H, W = 2, 3, 64, 64
        D = 256
        R = 4
        L_sp = (H // 16) * (W // 16)
        L_cat = R + T * L_sp

        class _All5BPillarsHarness(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = vm.HighResBoundaryStem(c2=64, c4=128)
                self.patch_embed = vm.PromptPatchEmbed(patch_size=16, d_model=D)
                self.cnext = vm.ConvNeXtBlock2D(128, expand=2)
                self.dp_s4 = vm.DualPathS4PromptSkip(128, sim_dim=32)
                self.sobel = vm.SobelBoundaryConvexUpsample2x(64)
                self.rms = sm.RMSNorm(D)
                self.g_blk = vm.VOSHybridBlock(D, D * 2, "G", (T, H // 16, W // 16), mlp_type="relu2", head_dim=128)
                nn.init.normal_(self.g_blk.mixer.salience_proj.weight, std=0.05)

            def forward(self, frames: torch.Tensor, pm: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
                f2, f4 = self.stem(frames, pm)
                f4 = self.cnext(f4)
                f4 = self.dp_s4(f4, pm, B, T)
                up = self.sobel(f2, (H, W), frames)
                tok = self.patch_embed(frames, pm).reshape(B, T * L_sp, D)
                x_cat = torch.cat([reg, tok], dim=1)
                h_blk = self.g_blk.forward_flat_registers_pending(
                    x_cat, None, grid_thw=(T, H // 16, W // 16), n_prefix_tokens=R
                )
                s_out, y_norm = self.rms.add_norm(h_blk, x_cat)
                return up.mean() + f4.mean() + y_norm.mean() + 0.1 * s_out.mean()

        h_mod = _All5BPillarsHarness().to(dev)
        h_mod.stem = h_mod.stem.to(memory_format=torch.channels_last)
        h_mod.stem._channels_last_input = True
        h_mod.cnext = h_mod.cnext.to(memory_format=torch.channels_last)
        h_mod.dp_s4 = h_mod.dp_s4.to(memory_format=torch.channels_last)
        h_mod.sobel = h_mod.sobel.to(memory_format=torch.channels_last)
        patch_channels_last_1x1(h_mod)
        convert_vos_trunk_to_fp8(h_mod, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128))
        from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q
        nv4m.enable_nvfp4_mlp(h_mod, min_m=64, skip_last_n_blocks=0)
        nv4q.enable_nvfp4_qkv(h_mod, min_m=64, skip_first_n_blocks=0, skip_last_n_blocks=0)
        h_mod.eval()

        patch_fused_resid_add_and_memset_sm103(h_mod)
        try:
            frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
            pm = (torch.rand((B, 1, H, W), device=dev, dtype=torch.bfloat16) > 0.5).to(torch.bfloat16)
            reg = torch.randn((B, R, D), device=dev, dtype=torch.bfloat16, requires_grad=True)

            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                for i_w in range(3):
                    if i_w == 2:
                        nv4m.seed_nvfp4_sr_rank(0, 42)
                    h_mod.zero_grad(set_to_none=False)
                    if reg.grad is not None:
                        reg.grad.zero_()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss_w = h_mod(frames, pm, reg)
                    loss_w.backward()
                    del loss_w
                nv4m.seed_nvfp4_sr_rank(0, 42)
            torch.cuda.current_stream(dev).wait_stream(s_cap)
            torch.cuda.synchronize(dev)

            prev_sync_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s_cap):
                    h_mod.zero_grad(set_to_none=False)
                    if reg.grad is not None:
                        reg.grad.zero_()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        g_loss = h_mod(frames, pm, reg)
                    g_loss.backward()
                g.replay()
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync_mode)

            torch.cuda.synchronize(dev)
            assert torch.isfinite(g_loss).all()
            assert reg.grad is not None and torch.isfinite(reg.grad).all()
        finally:
            unpatch_fused_resid_add_and_memset_sm103(h_mod)

    def test_gen11_attnres_parity_when_available(self) -> None:
        attnres_presets = getattr(vm, "GEN11_ATTNRES_DEBUG_PRESETS", ())
        if not attnres_presets:
            return
        torch.manual_seed(909)
        dev = torch.device("cuda")
        preset = attnres_presets[0]
        m_ref = build_vos_model(preset).to(dev)
        if hasattr(m_ref, "enable_channels_last_conv"):
            m_ref.enable_channels_last_conv()
        patch_channels_last_1x1(m_ref)
        convert_vos_trunk_to_fp8(m_ref, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128))
        from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q
        nv4m.enable_nvfp4_mlp(m_ref, min_m=64, skip_last_n_blocks=1)
        nv4q.enable_nvfp4_qkv(m_ref, min_m=64)
        m_ref.eval()
        m_opt = copy.deepcopy(m_ref)

        frames = torch.randn((2, 3, 3, 128, 128), device=dev, dtype=torch.bfloat16)
        pm = (torch.rand((2, 1, 128, 128), device=dev, dtype=torch.bfloat16) > 0.5).to(torch.bfloat16)

        nv4m.seed_nvfp4_sr_rank(0, 42)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_out = m_ref(frames, pm)["mask_logits"]
            r_out.float().square().mean().backward()

        patch_fused_resid_add_and_memset_sm103(m_opt)
        try:
            nv4m.seed_nvfp4_sr_rank(0, 42)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_out = m_opt(frames, pm)["mask_logits"]
                o_out.float().square().mean().backward()
            cos = F.cosine_similarity(o_out.float().flatten(), r_out.float().flatten(), dim=0).item()
            assert cos > 0.998, f"Gen11 AttnRes cosine={cos}"
            for name, p in m_opt.named_parameters():
                if p.grad is not None:
                    assert p.grad.stride() == p.stride(), f"DDP stride mismatch on {name}"
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m_opt)

    def test_rmsnorm_preserves_fp32_under_autocast_and_supports_d8192(self) -> None:
        dev = torch.device("cuda")
        for D in (256, 8192):
            r_ref = sm.RMSNorm(D).to(dev)
            r_opt = copy.deepcopy(r_ref)
            patch_fused_resid_add_and_memset_sm103(r_opt)
            try:
                x32 = torch.randn((2, 4, D), device=dev, dtype=torch.float32, requires_grad=True)
                res32 = torch.randn((2, 4, D), device=dev, dtype=torch.float32, requires_grad=True)
                x32_r = x32.detach().clone().requires_grad_(True)
                res32_r = res32.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_r, y_r = r_ref.add_norm(x32_r, res32_r)
                    s_o, y_o = r_opt.add_norm(x32, res32)
                assert y_o.dtype == torch.float32 and s_o.dtype == torch.float32
                torch.testing.assert_close(y_o, y_r, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(s_o, s_r, atol=0, rtol=0)
                y_r.sum().backward()
                y_o.sum().backward()
                torch.testing.assert_close(x32.grad, x32_r.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(r_opt.weight.grad, r_ref.weight.grad, atol=1e-4, rtol=1e-4)
            finally:
                unpatch_fused_resid_add_and_memset_sm103(r_opt)

    def test_pillar3_and_pillar4_partial_backward_and_no_weakref_leaks(self) -> None:
        import gc
        from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q

        dev = torch.device("cuda")
        B, T, H_sp, W_sp, R, D = 2, 2, 8, 8, 4, 256
        N = H_sp * W_sp
        L = R + T * N

        blk = vm.VOSHybridBlock(D, D * 2, "G", (T, H_sp, W_sp), mlp_type="relu2", head_dim=128).to(dev)
        nn.init.normal_(blk.mixer.salience_proj.weight, std=0.05)
        convert_vos_trunk_to_fp8(blk, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128))
        nv4m.enable_nvfp4_mlp(blk, min_m=64, skip_last_n_blocks=0)
        nv4q.enable_nvfp4_qkv(blk, min_m=64, skip_first_n_blocks=0, skip_last_n_blocks=0)

        patch_fused_resid_add_and_memset_sm103(blk)
        try:
            # 1. Pillar 4 partial backward: differentiate ONLY `sal`, then ONLY `_xp` on retained graph (#1650-4)!
            x_in = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
            stk = p5b._gdn2_fwd_stack()
            stk.append({"mixer": blk.mixer, "entry": None})
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _xp = gdn2._GDN2XPoolFn.apply(x_in, R, T, N)
                    sal = blk.mixer.salience_proj(x_in)
            finally:
                stk.pop()
            assert "_GDN2XPoolAndSalienceFn" in type(sal.grad_fn).__name__, type(sal.grad_fn)

            # Differentiate ONLY `sal` wrt weight (`retain_graph=True`) -> must NOT pollute subsequent `x_pool` grad!
            _dw = torch.autograd.grad(sal.sum(), blk.mixer.salience_proj.weight, retain_graph=True)[0]
            assert _dw is not None
            dx_pool_only = torch.autograd.grad(_xp.sum(), x_in, retain_graph=True)[0]
            ref_pool_dx = torch.zeros_like(x_in)
            ref_pool_dx[:, R : R + T * N] = (1.0 / float(N))
            torch.testing.assert_close(dx_pool_only, ref_pool_dx.to(torch.bfloat16), atol=1e-3, rtol=1e-3)

            ds = torch.randn_like(sal)
            sal.backward(ds)
            ref_dx = torch.matmul(ds, blk.mixer.salience_proj.weight.to(torch.bfloat16))
            assert x_in.grad is not None
            torch.testing.assert_close(x_in.grad, ref_dx, atol=2e-2, rtol=2e-2)
            del _xp, sal
            assert len(p5b._gdn2_fwd_stack()) == 0

            # 2. Pillar 3 partial + retained-graph + shared-storage backward (#1650-4, #1651-2):
            x_qkv = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
            outs = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(
                x_qkv,
                None,
                blk.norm1.weight,
                blk.mixer.wq.weight,
                blk.mixer.wk.weight,
                blk.mixer.wv.weight,
                eps=blk.norm1.eps,
            )
            x_sum, _, q_out, k_out, v_out = outs
            g_unused = torch.autograd.grad(x_sum.sum(), q_out, allow_unused=True, retain_graph=True)[0]
            assert g_unused is None
            gx_q1 = torch.autograd.grad(q_out.sum(), x_qkv, retain_graph=True)[0]
            gx_sum_and_q = torch.autograd.grad(q_out.sum() + x_sum.sum(), x_qkv, retain_graph=True)[0]
            gx_sum_2nd = torch.autograd.grad(x_sum.sum(), x_qkv, retain_graph=True)[0]
            torch.testing.assert_close(gx_sum_2nd, torch.ones_like(x_qkv), atol=0, rtol=0)
            torch.testing.assert_close(gx_sum_and_q, gx_q1 + 1.0, atol=2e-2, rtol=2e-2)
            del outs, x_sum, q_out, k_out, v_out
            gc.collect()
            assert len(p5b._norm1_bwd_stack()) == 0
        finally:
            unpatch_fused_resid_add_and_memset_sm103(blk)

    def test_cuda_rmsnorm_noncontiguous_fake_vs_real_stride(self) -> None:
        from torch._subclasses.fake_tensor import FakeTensorMode

        dev = torch.device("cuda")
        w = torch.ones((3,), device=dev, dtype=torch.bfloat16, requires_grad=True)
        x_nc = torch.randn((3, 4), device=dev, dtype=torch.bfloat16).t().requires_grad_(True)
        r_nc = torch.randn((3, 4), device=dev, dtype=torch.bfloat16).t().requires_grad_(True)
        assert x_nc.shape == (4, 3) and x_nc.stride() == (1, 4)

        y_real, _ = p5b._rmsnorm_zero_memset_fwd_op(x_nc, w, 1e-6)
        s_real, yn_real, _ = p5b._add_rmsnorm_zero_memset_fwd_op(x_nc, r_nc, w, 1e-6)

        with FakeTensorMode():
            wf = torch.ones((3,), device=dev, dtype=torch.bfloat16, requires_grad=True)
            xf = torch.randn((3, 4), device=dev, dtype=torch.bfloat16).t().requires_grad_(True)
            rf = torch.randn((3, 4), device=dev, dtype=torch.bfloat16).t().requires_grad_(True)
            y_fake, _ = p5b._rmsnorm_zero_memset_fwd_op(xf, wf, 1e-6)
            s_fake, yn_fake, _ = p5b._add_rmsnorm_zero_memset_fwd_op(xf, rf, wf, 1e-6)

        assert y_real.stride() == y_fake.stride() == (3, 1)
        assert s_real.stride() == s_fake.stride() == (3, 1)
        assert yn_real.stride() == yn_fake.stride() == (3, 1)

    def test_cudagraph_per_block_amax_slab_no_dirty_slot_latch(self) -> None:
        """Regression for `#1650-3` / `#1651-4A` / `#1652`: per-block `CUDAGraph` captured WITHOUT
        `root_mod.forward` inside the graph must record its own zeroing and NEVER latch historical spikes!"""
        from second_opt.vos import nvfp4_mlp as nv4m

        dev = torch.device("cuda")
        blk_ref = vm.VOSHybridBlock(256, 512, "G", (2, 4, 4), mlp_type="relu2", head_dim=128).to(dev).train()
        convert_vos_trunk_to_fp8(blk_ref, FP8Config(enabled=True, recipe="mxfp8", min_m=16, min_dim=128))
        nv4m.enable_nvfp4_mlp(blk_ref, min_m=16, skip_last_n_blocks=0)
        blk_opt = copy.deepcopy(blk_ref)

        patch_fused_resid_add_and_memset_sm103(blk_opt)
        try:
            # 1. Run an eager spike (`100.0`) so eager `_AMAX_SLAB` slot 0 holds a huge historical max!
            with p5b.patched_execution_scope():
                x_spike = torch.full((64, 256), 100.0, device=dev, dtype=torch.bfloat16)
                _ = nv4m._nvfp4_quant_dual_auto_sr_v1(x_spike, x_spike, 0, True, False, True, False, False)

            # 2. Capture a standalone CUDAGraph WITHOUT calling `blk_opt.forward` (no `reset_device`!)
            x_buf = torch.full((64, 256), 50.0, device=dev, dtype=torch.bfloat16)
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap), p5b.patched_execution_scope():
                _ = nv4m._nvfp4_quant_dual_auto_sr_v1(x_buf, x_buf, 0, True, False, True, False, False)
            torch.cuda.current_stream(dev).wait_stream(s_cap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap), p5b.patched_execution_scope():
                out_q = nv4m._nvfp4_quant_dual_auto_sr_v1(x_buf, x_buf, 0, True, False, True, False, False)

            # 3. Replay on a tiny `0.01`-scale input: `s_glob` (out_q[4]) must reflect `0.01`, NOT `100.0` or `50.0`!
            x_buf.fill_(0.01)
            g.replay()
            torch.cuda.synchronize(dev)
            with torch.no_grad():
                orig_bfn = p5b._GLOBAL_BACKEND_FN_ORIGINALS[id(nv4m._nvfp4_quant_dual_auto_sr_v1)][1]
                ref_q = orig_bfn(
                    x_buf, x_buf, 0, True, False, True, False, False
                )
            torch.testing.assert_close(out_q[4], ref_q[4], rtol=5e-2, atol=1e-6)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(blk_opt)

    def test_sobel_partial_bias_gpu_parity(self) -> None:
        """Regression for `#1652-2`: partial bias (`weight_head.bias=None` or `edge_head.bias=None`) must not be dropped."""
        dev = torch.device("cuda")
        for keep_weight_bias in (True, False):
            sb_ref = vm.SobelBoundaryConvexUpsample2x(64).to(dev).to(memory_format=torch.channels_last)
            if getattr(sb_ref, "weight_head", None) is None or getattr(sb_ref, "edge_head", None) is None:
                continue
            if keep_weight_bias:
                nn.init.constant_(sb_ref.weight_head.bias, 1.25)
                sb_ref.edge_head.bias = None
            else:
                sb_ref.weight_head.bias = None
                nn.init.constant_(sb_ref.edge_head.bias, 1.75)
            nn.init.constant_(sb_ref.gamma_edge, 0.8)
            sb_opt = copy.deepcopy(sb_ref)
            patch_fused_resid_add_and_memset_sm103(sb_opt)
            try:
                f2 = _randn_4d((2, 64, 16, 16), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
                rgb = torch.randn((1, 2, 3, 32, 32), device=dev, dtype=torch.bfloat16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yr = sb_ref(f2, (32, 32), rgb)
                    yo = sb_opt(f2, (32, 32), rgb)
                torch.testing.assert_close(yo, yr, atol=2e-2, rtol=2e-2)
            finally:
                unpatch_fused_resid_add_and_memset_sm103(sb_opt)

    def test_three_sibling_patchers_bidirectional_gpu_stacking(self) -> None:
        """Verify bidirectional stacking with `hyena_tc_fft64_shortconv_sm103`, `convnext_pw_mlp_resid_sm103`,
        and `stem_tma_dw3x3_gn_sm103` in both patch/unpatch orders."""
        from gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103 import (
            patch_convnext_pw_mlp_resid_sm103,
            unpatch_convnext_pw_mlp_resid_sm103,
        )
        from gb300_speedup_lab.loss_corr.hyena_tc_fft64_shortconv_sm103 import (
            patch_hyena_toeplitz_fftconv,
            unpatch_hyena_toeplitz_fftconv,
        )
        from gb300_speedup_lab.loss_corr.stem_tma_dw3x3_gn_sm103 import (
            patch_stem_dw3x3_gn,
            unpatch_stem_dw3x3_gn,
        )

        dev = torch.device("cuda")
        preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"
        if preset not in vm.DEBUG_VOS_PRESETS:
            preset = next(iter(vm.DEBUG_VOS_PRESETS))
        m = build_vos_model(preset).to(dev).eval()
        if hasattr(m, "enable_channels_last_conv"):
            m.enable_channels_last_conv()
        patch_channels_last_1x1(m)

        fr = torch.randn((1, 2, 3, 64, 64), device=dev, dtype=torch.bfloat16)
        pm = (torch.rand((1, 1, 64, 64), device=dev, dtype=torch.bfloat16) > 0.5).to(torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_out = m(fr, pm)["mask_logits"].detach().clone()

        # Order A: siblings -> 5b -> unpatch 5b -> unpatch siblings
        patch_hyena_toeplitz_fftconv()
        patch_convnext_pw_mlp_resid_sm103()
        patch_stem_dw3x3_gn(m)
        patch_fused_resid_add_and_memset_sm103(m)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_a = m(fr, pm)["mask_logits"]
            o_a.float().mean().backward()
            cos_a = F.cosine_similarity(o_a.double().flatten(), ref_out.double().flatten(), dim=0).item()
            assert cos_a > 0.999, f"Order A cos={cos_a}"
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m)
            unpatch_stem_dw3x3_gn(m)
            unpatch_convnext_pw_mlp_resid_sm103()
            unpatch_hyena_toeplitz_fftconv()

        # Order B: 5b -> siblings -> unpatch siblings -> unpatch 5b
        m.zero_grad(set_to_none=True)
        patch_fused_resid_add_and_memset_sm103(m)
        patch_hyena_toeplitz_fftconv()
        patch_convnext_pw_mlp_resid_sm103()
        patch_stem_dw3x3_gn(m)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_b = m(fr, pm)["mask_logits"]
            o_b.float().mean().backward()
            cos_b = F.cosine_similarity(o_b.double().flatten(), ref_out.double().flatten(), dim=0).item()
            assert cos_b > 0.999, f"Order B cos={cos_b}"
        finally:
            unpatch_stem_dw3x3_gn(m)
            unpatch_convnext_pw_mlp_resid_sm103()
            unpatch_hyena_toeplitz_fftconv()
            unpatch_fused_resid_add_and_memset_sm103(m)

    def test_v3_gpu_exact_ulp_opcheck_mfbank_compile_slab_and_neg_view(self) -> None:
        """Pass-3 GPU regressions (`#1720-1,3,6a`, `#1721-1,2,5`, `#1722-1,3`)."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from second_opt.vos import corr_kernels as ck, fused_gn_gelu as fgn, hyena_nd, nvfp4_mlp as nv4m, nvfp4_qkv as nv4q

        dev = torch.device("cuda")

        # 1. `#1720-6a`: `add_rmsnorm` exact BF16 (`256 + 1 == 256` -> `dw == 1.0`) & FP16 (`40000 + 40000` -> `inf`)
        rn_bf = sm.RMSNorm(16).to(dev)
        patch_fused_resid_add_and_memset_sm103(rn_bf)
        try:
            x_u = torch.full((2, 16), 256.0, device=dev, dtype=torch.bfloat16, requires_grad=True)
            r_u = torch.full((2, 16), 1.0, device=dev, dtype=torch.bfloat16, requires_grad=True)
            s_u, y_u = rn_bf.add_norm(x_u, r_u)
            assert torch.all(s_u == 256.0)
            y_u.sum().backward()
            assert rn_bf.weight.grad is not None
            torch.testing.assert_close(
                rn_bf.weight.grad, torch.full_like(rn_bf.weight.grad, 2.0), atol=0.0, rtol=0.0
            )

            rn_16 = sm.RMSNorm(16).to(dev)
            patch_fused_resid_add_and_memset_sm103(rn_16)
            try:
                x_hi = torch.full((2, 16), 40000.0, device=dev, dtype=torch.float16, requires_grad=True)
                r_hi = torch.full((2, 16), 40000.0, device=dev, dtype=torch.float16, requires_grad=True)
                s_hi, y_hi = rn_16.add_norm(x_hi, r_hi)
                assert torch.isinf(s_hi).all() and torch.isnan(y_hi).all()
            finally:
                unpatch_fused_resid_add_and_memset_sm103(rn_16)

            # 2. `#1720-1`: `nv4m._nvfp4_quant_dual_auto_sr_v1` `CustomOpDef` `opcheck`, `torch.compile(fullgraph=True)`, & kwargs
            has_nv4_is_w = "is_weight" in p5b.inspect.signature(nv4m._launch_single_load_cuda).parameters
            m_nv4 = 64 if has_nv4_is_w else 80
            xq = torch.randn((m_nv4, 128), device=dev, dtype=torch.bfloat16)
            with p5b.patched_execution_scope():
                q_kw = nv4m._nvfp4_quant_dual_auto_sr_v1(
                    xq, aux=xq, act_mode=0, use_rht=True, use_sr=False, need_row=True, need_col=False, use_sr_col=False
                )
                assert q_kw[0].shape[0] == m_nv4
                nv4_op_args: tuple[Any, ...] = (xq, xq, 0, True, False, True, False, False)
                if has_nv4_is_w:
                    nv4_op_args = nv4_op_args + (False,)
                torch.library.opcheck(
                    nv4m._nvfp4_quant_dual_auto_sr_v1._opoverload,
                    nv4_op_args,
                    test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
                )

                with torch._inductor.config.patch({"fx_graph_cache": False}):
                    if has_nv4_is_w:

                        def _call_nv4_quant_9(t: torch.Tensor) -> torch.Tensor:
                            return nv4m._nvfp4_quant_dual_auto_sr_v1(t, t, 0, True, False, True, False, False, True)[0]

                        c_nv4 = torch.compile(_call_nv4_quant_9, fullgraph=True)
                    else:

                        def _call_nv4_quant_8(t: torch.Tensor) -> torch.Tensor:
                            return nv4m._nvfp4_quant_dual_auto_sr_v1(t, t, 0, True, False, True, False, False)[0]

                        c_nv4 = torch.compile(_call_nv4_quant_8, fullgraph=True)
                    assert c_nv4(xq).shape == q_kw[0].shape

            # 3. `#1721-1`: `MFBank` & `AnchorCV2` `torch.compile(fullgraph=True)` fwd+bwd + FP32 under BF16 autocast
            if hasattr(ck, "triton_mf_bank_flash_q2"):
                phi = torch.randn((1, 2, 16, 64), device=dev, dtype=torch.float32, requires_grad=True)
                mm = torch.rand((1, 2, 16, 2), device=dev, dtype=torch.float32)
                idx_t = torch.zeros((1, 2), device=dev, dtype=torch.int32)
                wt = torch.ones((1, 2), device=dev, dtype=torch.float32)
                sc = torch.ones((1,), device=dev, dtype=torch.float32, requires_grad=True)
                with p5b.patched_execution_scope(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_ac = ck.triton_mf_bank_flash_q2(phi, mm, idx_t, idx_t, wt, wt, sc, sc, fg_thresh=0.5)["f_warp_mf"]
                    assert out_ac.dtype == torch.bfloat16
                    out_ac.float().sum().backward()
                assert phi.grad is not None

                phi_bf = torch.randn((1, 2, 16, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)

                def _mfb_fn(p: torch.Tensor) -> torch.Tensor:
                    return ck._MFBankFlashQ2Fn.apply(p, mm, idx_t, idx_t, wt, wt, sc.detach(), sc.detach(), 0.5)[2]

                c_mfb = torch.compile(_mfb_fn, fullgraph=True)
                with p5b.patched_execution_scope():
                    ym = c_mfb(phi_bf)
                    ym.float().sum().backward()
                assert phi_bf.grad is not None

            if hasattr(ck, "triton_anchor_cv_q2"):
                qa = torch.randn((1, 2, 16, 64), device=dev, dtype=torch.float32, requires_grad=True)
                ka = torch.randn((1, 16, 64), device=dev, dtype=torch.float32, requires_grad=True)
                fgm = (torch.rand((1, 16, 1), device=dev) > 0.5).float()
                sa = torch.ones((1,), device=dev, dtype=torch.float32, requires_grad=True)

                def _acv_fn(q_in: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
                    return ck.triton_anchor_cv_q2(q_in, k_in, fgm, sa.detach(), sa.detach(), grid_hw=(4, 4))["f_warp"]

                c_acv = torch.compile(_acv_fn, fullgraph=True)
                with p5b.patched_execution_scope(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ya = c_acv(qa, ka)
                    assert ya.dtype == torch.bfloat16
                    ya.float().sum().backward()
                assert qa.grad is not None

            # 4. `#1720-3a,b`: FakeTensor vs real CUDA stride parity on degenerate/transposed layouts
            xh_real = torch.randn((1, 2, 1, 4, 3), device=dev, dtype=torch.bfloat16).transpose(-1, -2)
            kh_real = torch.randn((1, 2, 7, 5), device=dev, dtype=torch.float32)
            sh_real = torch.randn((2,), device=dev, dtype=torch.float32)
            yh_real = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh_real, kh_real, sh_real, 3, 4, False)[0]
            xf_1x1 = torch.randn((2, 4, 1, 1), device=dev, dtype=torch.bfloat16)
            wf_4 = torch.ones((4,), device=dev, dtype=torch.float32)
            yf_1x1 = p5b._fgn_gn_gelu_zm_fwd(xf_1x1, wf_4, wf_4, 2, 1e-5, 1, 1, False)[0]
            xf_0 = torch.empty((2, 4, 0, 4), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last, requires_grad=True)
            yf_0 = p5b._fgn_gn_gelu_zm_fwd(xf_0, wf_4, wf_4, 2, 1e-5, 1, 1, True)[0]
            yf_0.sum().backward()
            assert xf_0.grad is not None and xf_0.grad.shape == (2, 4, 0, 4)

            with FakeTensorMode():
                xh_f = torch.randn((1, 2, 1, 4, 3), device=dev, dtype=torch.bfloat16).transpose(-1, -2)
                kh_f = torch.randn((1, 2, 7, 5), device=dev, dtype=torch.float32)
                sh_f = torch.randn((2,), device=dev, dtype=torch.float32)
                yh_f = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh_f, kh_f, sh_f, 3, 4, False)[0]
                xf1_f = torch.randn((2, 4, 1, 1), device=dev, dtype=torch.bfloat16)
                wf4_f = torch.ones((4,), device=dev, dtype=torch.float32)
                yf1_f = p5b._fgn_gn_gelu_zm_fwd(xf1_f, wf4_f, wf4_f, 2, 1e-5, 1, 1, False)[0]
                xf0_f = torch.empty((2, 4, 0, 4), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
                yf0_f = p5b._fgn_gn_gelu_zm_fwd(xf0_f, wf4_f, wf4_f, 2, 1e-5, 1, 1, True)[0]
            assert yh_real.stride() == yh_f.stride() == (24, 12, 12, 4, 1)
            assert yf_1x1.stride() == yf1_f.stride() == (4, 1, 1, 1)
            assert yf_0.stride() == yf0_f.stride() == (16, 1, 16, 4)

            # 5. `#1721-5`: `_neg_view()` (`torch.ops.aten._neg_view`) on live CUDA ops
            f4_base = torch.ones((2, 4, 4, 4), device=dev, dtype=torch.bfloat16)
            p4_base = torch.full((1, 4, 4, 4), 2.0, device=dev, dtype=torch.bfloat16)
            f4_neg = torch.ops.aten._neg_view.default(f4_base)
            p4_neg = torch.ops.aten._neg_view.default(p4_base)
            st_out = stem_t0_slice_add(f4_neg, p4_neg, 1, 2)
            st_ref = f4_neg.view(1, 2, 4, 4, 4).clone()
            st_ref[:, 0].add_(p4_neg)
            torch.testing.assert_close(st_out, st_ref.view(2, 4, 4, 4), atol=0.0, rtol=0.0)

            rn_neg_in = torch.ops.aten._neg_view.default(torch.full((4, 16), 2.0, device=dev, dtype=torch.bfloat16))
            torch.testing.assert_close(rn_bf(rn_neg_in), -rn_bf(-rn_neg_in), atol=1e-2, rtol=1e-2)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(rn_bf)
            torch._dynamo.reset()

        # 6. `#1721-2`, `#1722-1`, & `#1722-3`: Out-of-root block calls don't grow `_AMAX_SLAB` + S14 pending GDN2 `_forward_from_qkv`
        blk = vm.VOSHybridBlock(256, 512, "G", (2, 4, 4), mlp_type="relu2", head_dim=128).to(dev).train()
        convert_vos_trunk_to_fp8(blk, FP8Config(enabled=True, recipe="mxfp8", min_m=16, min_dim=128))
        nv4m.enable_nvfp4_mlp(blk, min_m=16, skip_last_n_blocks=0)
        nv4q.enable_nvfp4_qkv(blk, min_m=16)
        root_wrap = nn.ModuleList([blk])
        patch_fused_resid_add_and_memset_sm103(root_wrap)
        try:
            p5b._AMAX_SLAB.reset_device(dev)
            xb = torch.randn((1, 32, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(300):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = blk(xb.detach().view(1, 2, 4, 4, 256))
            for ch_list in p5b._AMAX_SLAB._chunks.values():
                assert len(ch_list) <= 1, f"Out-of-root submodule calls grew _AMAX_SLAB to {len(ch_list)} chunks!"

            if hasattr(blk, "forward_flat_registers_pending") and "occ_logit" in p5b.inspect.signature(
                blk.mixer._forward_from_qkv
            ).parameters:
                regs = torch.randn((1, 4, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
                x_cat = torch.cat([regs, xb], dim=1)
                with p5b.patched_execution_scope(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_cat = blk.forward_flat_registers_pending(
                        x_cat, None, grid_thw=(2, 4, 4), n_prefix_tokens=4
                    )
                    sal_o = getattr(blk.mixer, "_last_salience", None)
                    loss_p = out_cat.float().sum() + (sal_o.float().sum() if sal_o is not None else 0.0)
                loss_p.backward()
                assert xb.grad is not None

            if "use_packed_kv_fwd" in p5b.inspect.signature(nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8).parameters:
                xa = torch.randn((1, 36, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
                nwa = torch.ones((256,), device=dev, dtype=torch.float32, requires_grad=True)
                wqa = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
                wka = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
                with p5b.patched_execution_scope():
                    xs_a, q_a, k_a, v_a = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                        xa, None, nwa, wqa, wka, wka, thw=(2, 4, 4), n_prefix_tokens=4, stride=2, use_packed_kv_fwd=True
                    )
                (xs_a.float().sum() + q_a.float().sum() + k_a.float().sum() + v_a.float().sum()).backward()
                assert xa.grad is not None
        finally:
            unpatch_fused_resid_add_and_memset_sm103(root_wrap)


# =============================================================================
# Pass-2 Regression Suite (`#1650`, `#1651`, `#1652` — CPU + FakeTensorMode)
# =============================================================================


def test_pillar7_gn_dtype_enum_and_ps2_skip_validation() -> None:
    """Regression for `#1650-1` & `#1650-2`: GroupNorm dtype enum parity + `up_ps` kwarg + `skip` shape/dtype."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos import fused_gn_gelu as fgn

    assert p5b._DTYPE_TO_CODE[torch.float32] == fgn._DTYPE_TO_CODE[torch.float32] == 0
    assert p5b._DTYPE_TO_CODE[torch.bfloat16] == fgn._DTYPE_TO_CODE[torch.bfloat16] == 1
    assert p5b._DTYPE_TO_CODE[torch.float16] == fgn._DTYPE_TO_CODE[torch.float16] == 2

    m = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    patch_fused_resid_add_and_memset_sm103(m)
    try:
        # 1. `up_ps` keyword argument + `skip`-driven `out_dt` on CPU
        up_cpu = torch.randn((2, 32, 4, 4), dtype=torch.bfloat16)
        sk_cpu = torch.randn((2, 8, 8, 8), dtype=torch.float32)
        gw_cpu = torch.ones((8,), dtype=torch.float32)
        gb_cpu = torch.zeros((8,), dtype=torch.float32)
        with p5b.patched_execution_scope():
            y_ps = fgn.fused_ps2_add_gn_gelu(up_ps=up_cpu, skip=sk_cpu, weight=gw_cpu, bias=gb_cpu, num_groups=4)
        assert y_ps.dtype == torch.float32 and y_ps.shape == (2, 8, 8, 8)

        # 2. FakeTensor CUDA check across fp32/bf16/fp16 + invalid `skip` shape & fp64 code rejection
        with FakeTensorMode():
            for dt in (torch.float32, torch.bfloat16, torch.float16):
                code = fgn._DTYPE_TO_CODE[dt]
                fx = torch.randn((2, 8, 8, 8), device="cuda", dtype=dt)
                fup = torch.randn((2, 32, 4, 4), device="cuda", dtype=dt)
                fgw = torch.ones((8,), device="cuda", dtype=torch.float32)
                fdw = torch.ones((8, 1, 3, 3), device="cuda", dtype=dt)
                assert p5b._fgn_gn_gelu_zm_fwd(fx, fgw, fgw, 4, 1e-5, 1, code, False)[0].dtype == dt
                assert p5b._fgn_ps2_add_gn_gelu_zm_fwd(fup, fx, fgw, fgw, 4, 1e-5, 1, code, False)[0].dtype == dt
                assert p5b._fgn_add_gn_gelu_zm_fwd(fx, fx, fgw, fgw, 4, 1e-5, 1, code, False)[0].dtype == dt
                assert p5b._fgn_dw3x3_gn_zm_fwd(fx, fdw, fgw, fgw, 4, 1e-5, code, False)[0].dtype == dt

            # Reject fp64 code (3) and undersized `skip` in `_fgn_*_zm_fwd`!
            fx32 = torch.randn((2, 8, 8, 8), device="cuda", dtype=torch.float32)
            fup32 = torch.randn((2, 32, 4, 4), device="cuda", dtype=torch.float32)
            fgw32 = torch.ones((8,), device="cuda", dtype=torch.float32)
            with pytest.raises(ValueError):
                p5b._fgn_gn_gelu_zm_fwd(fx32, fgw32, fgw32, 4, 1e-5, 1, 3, False)
            with pytest.raises(ValueError):
                p5b._fgn_ps2_add_gn_gelu_zm_fwd(
                    fup32, torch.randn((2, 8, 4, 4), device="cuda", dtype=torch.float32), fgw32, fgw32, 4, 1e-5, 1, 0, False
                )
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m)


def test_amax_slab_capturing_guard_and_multichunk_growth_cpu() -> None:
    """Regression for `#1650-3` & `#1651-4A`: stream capture never returns dirty slab slots, and `> SLOTS`
    allocations append a fresh chunk without clobbering earlier live slots mid-step."""
    slab = p5b._StepAlignedAmaxSlab()
    dirty_chunk = torch.zeros((slab.SLOTS * slab.STRIDE_I32,), dtype=torch.int32)
    dirty_chunk[0] = 1092616192  # float 10.0 left in slot 0
    slab._chunks[(0, 777)] = [dirty_chunk]
    slab._cursor[(0, 777)] = (0, 0)

    orig_cap = torch.cuda.is_current_stream_capturing
    orig_dev = torch.cuda.device
    from contextlib import nullcontext

    torch.cuda.is_current_stream_capturing = lambda: True  # type: ignore[assignment]
    torch.cuda.device = lambda _d: nullcontext()  # type: ignore[assignment]
    orig_zeros = torch.zeros
    torch.zeros = lambda sz, **kw: orig_zeros(sz, dtype=kw.get("dtype", torch.int32))  # type: ignore[assignment]
    try:
        s_cap = slab.alloc_zero_i32(torch.device("cuda", 0))
        assert s_cap.data_ptr() != dirty_chunk.data_ptr()
        assert int(s_cap.item()) == 0
    finally:
        torch.cuda.is_current_stream_capturing = orig_cap  # type: ignore[assignment]
        torch.cuda.device = orig_dev  # type: ignore[assignment]
        torch.zeros = orig_zeros  # type: ignore[assignment]

    # Multi-chunk growth (`> SLOTS`) without mid-step `zero_()` clobbering slot 0:
    orig_cur_stream = torch.cuda.current_stream

    class _DummyStream:
        cuda_stream = 777

    slab._chunks[(0, 777)] = [torch.zeros((slab.SLOTS * slab.STRIDE_I32,), dtype=torch.int32)]
    slab._cursor[(0, 777)] = (0, 0)
    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    torch.cuda.current_stream = lambda _d=None: _DummyStream()  # type: ignore[assignment]
    torch.cuda.device = lambda _d: nullcontext()  # type: ignore[assignment]
    torch.zeros = lambda sz, **kw: orig_zeros(sz, dtype=kw.get("dtype", torch.int32))  # type: ignore[assignment]
    try:
        s0 = slab.alloc_zero_i32(torch.device("cuda", 0))
        s0.fill_(987654)
        for _ in range(slab.SLOTS + 20):
            si = slab.alloc_zero_i32(torch.device("cuda", 0))
            assert int(si.item()) == 0
        assert int(s0.item()) == 987654, "Earlier live amax slot clobbered during multi-chunk growth!"
        assert len(slab._chunks[(0, 777)]) == 2
    finally:
        torch.cuda.is_current_stream_capturing = orig_cap  # type: ignore[assignment]
        torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
        torch.cuda.device = orig_dev  # type: ignore[assignment]
        torch.zeros = orig_zeros  # type: ignore[assignment]


def test_pillar3_and_pillar4_deferred_grad_and_faketensor_regressions_cpu() -> None:
    """Regression for `#1650-4`, `#1651-2`, & `#1651-3` on CPU + standalone `FakeTensorMode`."""
    import gc
    import warnings
    import weakref
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos import corr_kernels as ck, nvfp4_qkv as nv4q

    # 1. Pillar 3 `_S14NullResidSharedQKVFn`: partial grad, retained graph, & shared-storage leaves
    class _MockOrigSharedQKV:
        @staticmethod
        def forward(ctx: Any, x_in, _res_none, nw, wq, wk, wv):
            ctx.save_for_backward(x_in)
            y = x_in.new_empty((0,))
            return x_in.new_empty((0,)), y, x_in * 2.0, x_in * 3.0, x_in * 4.0

        @staticmethod
        def backward(ctx: Any, _gx_none, _gy, gq, gk, gv):
            (x_in,) = ctx.saved_tensors
            gx_c = p5b._pop_active_norm1_bwd_gx(x_in.shape[0], x_in.shape[-1], x_in.dtype)
            dx = torch.zeros_like(x_in)
            if gq is not None:
                dx = dx + gq * 2.0
            if gk is not None:
                dx = dx + gk * 3.0
            if gv is not None:
                dx = dx + gv * 4.0
            if gx_c is not None:
                dx = dx + gx_c.view_as(x_in)
            return dx, None, None, None, None, None

    x = torch.ones((2, 4), dtype=torch.float32, requires_grad=True)
    nw = torch.ones((4,), dtype=torch.float32)
    w = torch.ones((4, 4), dtype=torch.float32)
    xs, _, q, _, _ = p5b._S14NullResidSharedQKVFn.apply(x, None, nw, w, w, w, False, _MockOrigSharedQKV)

    # Partial grad wrt `q` leaves ZERO stale `grad_x_sum`!
    assert torch.autograd.grad(xs.sum(), q, allow_unused=True, retain_graph=True)[0] is None
    g_q_only = torch.autograd.grad(q.sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(g_q_only, torch.full_like(x, 2.0))

    # Retained-graph multiple backwards preserve `grad_x_sum` every pass!
    g_pass1 = torch.autograd.grad(q.sum() + xs.sum(), x, retain_graph=True)[0]
    g_pass2 = torch.autograd.grad(xs.sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(g_pass1, torch.full_like(x, 3.0))
    torch.testing.assert_close(g_pass2, torch.full_like(x, 1.0))

    # Shared-storage leaves receive independent unswapped gradients `(2+5=7, 2+9=11)`!
    storage_base = torch.ones((2, 4), dtype=torch.float32)
    leaf1 = storage_base.view_as(storage_base).requires_grad_(True)
    leaf2 = storage_base.view_as(storage_base).requires_grad_(True)
    assert leaf1.data_ptr() == leaf2.data_ptr()
    xs1, _, q1, _, _ = p5b._S14NullResidSharedQKVFn.apply(leaf1, None, nw, w, w, w, False, _MockOrigSharedQKV)
    xs2, _, q2, _, _ = p5b._S14NullResidSharedQKVFn.apply(leaf2, None, nw, w, w, w, False, _MockOrigSharedQKV)
    gl1, gl2 = torch.autograd.grad(q1.sum() + 5.0 * xs1.sum() + q2.sum() + 9.0 * xs2.sum(), (leaf1, leaf2))
    torch.testing.assert_close(gl1, torch.full_like(leaf1, 7.0))
    torch.testing.assert_close(gl2, torch.full_like(leaf2, 11.0))

    # 2. Pillar 4 `_GDN2XPoolFusedFn` + `_GDN2SalienceDeferDxFn`: partial `sal` bwd leaves ZERO stale `_gb300_sal_bwd`!
    xg = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32, requires_grad=True)  # B=1, L=2, R=1, T=1, N=1, D=2
    wg = torch.full((2, 2), 1.0, dtype=torch.float32, requires_grad=True)
    xp_g, tok_g = p5b._GDN2XPoolFusedFn.apply(xg, 1, 1, 1)
    sal_g = p5b._GDN2SalienceDeferDxFn.apply(xg, wg, None, tok_g)
    _ = torch.autograd.grad(sal_g.sum(), wg, retain_graph=True)
    assert not hasattr(tok_g, "_gb300_sal_bwd"), "Partial salience backward left stale _gb300_sal_bwd on tok_g!"
    dx_xp = torch.autograd.grad(xp_g.sum(), xg, retain_graph=True)[0]
    torch.testing.assert_close(dx_xp, torch.tensor([[[0.0, 0.0], [1.0, 1.0]]]))

    # 3. Standalone `FakeTensorMode` (`0` `data_ptr()` warnings, `0` Triton launch crashes) + `gc.disable()` isolation!
    m_dummy = nn.Linear(16, 16)
    patch_fused_resid_add_and_memset_sm103(m_dummy)
    try:
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            with FakeTensorMode(), p5b.patched_execution_scope():
                xf = torch.randn((2, 64, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                nwf = torch.ones((256,), device="cuda", dtype=torch.float32, requires_grad=True)
                wqf = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                _ = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(xf, None, nwf, wqf, wqf, wqf, eps=1e-6)
                _ = gdn2._GDN2XPoolFn.apply(xf, 4, 4, 15)
                if hasattr(ck, "_MFBankFlashQ2Fn"):
                    phi = torch.randn((2, 2, 16, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    mm = torch.randn((2, 2, 16, 2), device="cuda", dtype=torch.float32)
                    idx_t = torch.zeros((2, 2), device="cuda", dtype=torch.int32)
                    wt = torch.ones((2, 2), device="cuda", dtype=torch.float32)
                    sc = torch.ones((1,), device="cuda", dtype=torch.float32, requires_grad=True)
                    _ = ck._MFBankFlashQ2Fn.apply(phi, mm, idx_t, idx_t, wt, wt, sc, sc, 0.5)
        assert not any("Accessing the data pointer of FakeTensor" in str(w.message) for w in w_rec)

        gc_was = gc.isenabled()
        gc.disable()
        try:
            with FakeTensorMode():
                big_up = torch.randn((2, 64, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                x_f = big_up.sin()
                wref = weakref.ref(big_up)
                del big_up
                xp_u = gdn2._GDN2XPoolFn.apply(x_f, 4, 4, 15)
                del xp_u, x_f
                assert wref() is None, "Unpatched GDN2XPoolFn pinned upstream activation under gc.disable()!"
        finally:
            if gc_was:
                gc.enable()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_dummy)


def test_amp_mixed_precision_and_edge_case_regressions_cpu() -> None:
    """Regression for `#1650-5`, `#1650 [P2]`, & `#1651-5`."""
    # 1. ConvNeXt FP32 `x=1.001` under CPU BF16 autocast with zero `pw2.weight` -> exact FP32 `1.0010000467`!
    blk_ref = vm.ConvNeXtBlock2D(8, expand=2)
    nn.init.zeros_(blk_ref.pw2.weight)
    x_fp32 = torch.full((1, 8, 4, 4), 1.001, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_ref = blk_ref(x_fp32)
        y_opt = fused_convnext_block2d(
            x_fp32, blk_ref.dwconv.weight, blk_ref.norm.weight, blk_ref.norm.bias,
            blk_ref.pw1.weight, blk_ref.pw2.weight, num_groups=blk_ref.norm.num_groups, eps=blk_ref.norm.eps,
        )
    assert y_ref.dtype == y_opt.dtype == torch.float32
    torch.testing.assert_close(y_opt, y_ref, atol=0, rtol=0)

    # 2. ConvNeXt FP64 input under BF16 autocast stays FP64 (`#1651-4` `[P2]`) + `pw2`-only saved-`x` mutation (`#1651-5B`)
    blk64 = vm.ConvNeXtBlock2D(8, expand=2).double()
    x64 = torch.randn((1, 8, 4, 4), dtype=torch.float64)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y64 = fused_convnext_block2d(
            x64, blk64.dwconv.weight, blk64.norm.weight, blk64.norm.bias,
            blk64.pw1.weight, blk64.pw2.weight, num_groups=blk64.norm.num_groups, eps=blk64.norm.eps,
        )
    assert y64.dtype == torch.float64

    blk_pw2 = vm.ConvNeXtBlock2D(8, expand=2)
    for p in blk_pw2.parameters():
        p.requires_grad_(False)
    blk_pw2.pw2.weight.requires_grad_(True)
    x_mut = torch.randn((1, 8, 4, 4), requires_grad=False)
    y_mut = fused_convnext_block2d(
        x_mut, blk_pw2.dwconv.weight, blk_pw2.norm.weight, blk_pw2.norm.bias,
        blk_pw2.pw1.weight, blk_pw2.pw2.weight, num_groups=blk_pw2.norm.num_groups, eps=blk_pw2.norm.eps,
    )
    x_mut.add_(1.0)
    y_mut.sum().backward()
    assert blk_pw2.pw2.weight.grad is not None

    # 3. DualPathS4PromptSkip CPU autocast exact parity (`max_diff == 0`, `#1650-5`)
    dp_ref = vm.DualPathS4PromptSkip(16, sim_dim=8)
    dp_opt = copy.deepcopy(dp_ref)
    patch_fused_resid_add_and_memset_sm103(dp_opt)
    try:
        f_s4 = torch.randn((4, 16, 4, 4), dtype=torch.float32, requires_grad=True)
        pm = (torch.rand((2, 1, 16, 16)) > 0.5).float()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yr_dp = dp_ref(f_s4.detach().clone().requires_grad_(True), pm, 2, 2)
            yo_dp = dp_opt(f_s4, pm, 2, 2)
        assert yr_dp.dtype == yo_dp.dtype == torch.float32
        torch.testing.assert_close(yo_dp, yr_dp, atol=1e-5, rtol=1e-5)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(dp_opt)

    # 4. Sobel FP32 `f2` under FP16/BF16 compute (`81920.0 > 65504`, no `inf` overflow!), `H=0`/`W=0` bwd, & unused branch mutation
    f2_32 = torch.zeros((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
    w3_id = torch.zeros((1, 1, 3, 3), dtype=torch.float16, requires_grad=True)
    w3_id.data[0, 0, 1, 1] = 1.0
    w1_id = torch.ones((1, 1, 1, 1), dtype=torch.float16, requires_grad=True)
    ha_s, lg_s = p5b._sobel_shared_f2_conv_fwd_op(f2_32, w3_id, w1_id, None, p5b._DTYPE_TO_CODE[torch.float16])
    (ha_s.float() * 49152.0 + lg_s.float() * 32768.0).sum().backward()
    assert f2_32.grad is not None and torch.isfinite(f2_32.grad).all()
    assert float(f2_32.grad.item()) == 81920.0

    # Sobel H=0 / W=0 empty spatial backward + unused branch weight in-place mutation
    f2_empty = torch.zeros((1, 2, 0, 4), dtype=torch.float32, requires_grad=True)
    w3_e = torch.ones((2, 2, 3, 3), dtype=torch.float32, requires_grad=True)
    w1_e = torch.ones((1, 2, 1, 1), dtype=torch.float32, requires_grad=True)
    ha_e, lg_e = p5b._sobel_shared_f2_conv_fwd_op(f2_empty, w3_e, w1_e, None, 0)
    (ha_e.sum() + lg_e.sum()).backward()
    assert f2_empty.grad is not None and f2_empty.grad.shape == (1, 2, 0, 4)

    f2_u = torch.ones((1, 2, 2, 2), dtype=torch.float32, requires_grad=True)
    w3_u = torch.ones((2, 2, 3, 3), dtype=torch.float32, requires_grad=True)
    w1_unused = torch.ones((1, 2, 1, 1), dtype=torch.float32, requires_grad=False)
    ha_u, _ = p5b._sobel_shared_f2_conv_fwd_op(f2_u, w3_u, w1_unused, None, 0)
    w1_unused.add_(5.0)
    ha_u.sum().backward()
    assert f2_u.grad is not None

    # 5. GDN2 FP16 overflow parity (`inf`) + FP64 bias grad (`#1650-5` & `[P2]`)
    ds16 = torch.full((1, 1, 2), 300.0, dtype=torch.float16)
    sw16 = torch.full((2, 2), 300.0, dtype=torch.float16)
    dp16 = torch.zeros((1, 1, 2), dtype=torch.float16)
    dx16 = p5b._gdn2_xpool_salience_bwd_dx_op(
        ds16, sw16, dp16, True, False, 1, 1, 0, 1, 1, p5b._DTYPE_TO_CODE[torch.float16]
    )
    assert torch.isinf(dx16).all()

    # 6. `patch_embed_frame_add` `x.dtype` sum rounding (`256.0` in BF16 vs `257.0` unrounded), `T=0`, `T=1`, & `DualMax`
    x_bf = torch.zeros((2, 1, 1, 1, 1), dtype=torch.bfloat16, requires_grad=True)
    pm_bf = torch.zeros((2, 1, 1, 1), dtype=torch.bfloat16)
    pe_bf = torch.zeros((1,), dtype=torch.float32, requires_grad=True)
    pr_bf = torch.zeros((1,), dtype=torch.float32, requires_grad=True)
    dy_bf = torch.tensor([256.0, 1.0], dtype=torch.bfloat16).view(2, 1, 1, 1, 1)
    y_bf = patch_embed_frame_add(x_bf, pm_bf, pe_bf, pr_bf)
    y_bf.backward(dy_bf)
    assert pe_bf.grad is not None and float(pe_bf.grad.item()) == 256.0

    # T=1 with `x/pm/prompt` all `requires_grad=False` and `prop_frame_emb.requires_grad=True` -> output `requires_grad == False`!
    y_t1 = patch_embed_frame_add(
        torch.zeros((1, 1, 2, 2, 4)), torch.zeros((1, 2, 2, 4)), torch.zeros((4,)), torch.zeros((4,), requires_grad=True)
    )
    assert not y_t1.requires_grad

    # T=0 empty frame tensor
    y_t0 = patch_embed_frame_add(
        torch.zeros((2, 0, 2, 2, 4), requires_grad=True),
        torch.zeros((2, 2, 2, 4)),
        torch.zeros((4,), requires_grad=True),
        torch.zeros((4,), requires_grad=True),
    )
    assert y_t0.shape == (2, 0, 2, 2, 4)

    # Dual-tree `PromptPatchEmbed` `DualMax` pooling dims (`H=50, pm_h=48, p=16`, `#1650 [P2] :3368`)
    pe_kw: dict[str, Any] = {"patch_size": 16, "d_model": 16}
    if "prompt_pool_mode" in p5b.inspect.signature(vm.PromptPatchEmbed.__init__).parameters:
        pe_kw["prompt_pool_mode"] = "dual_max"
    pe_ref = vm.PromptPatchEmbed(**pe_kw)
    pe_opt = copy.deepcopy(pe_ref)
    patch_fused_resid_add_and_memset_sm103(pe_opt)
    try:
        fr_dm = torch.randn((1, 2, 3, 50, 50))
        pm_dm = (torch.rand((1, 1, 48, 48)) > 0.5).float()
        torch.testing.assert_close(pe_opt(fr_dm, pm_dm), pe_ref(fr_dm, pm_dm), atol=1e-5, rtol=1e-5)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(pe_opt)


def test_patcher_lifecycle_pickle_deepcopy_shared_child_and_hooks() -> None:
    """Regression for `#1650-8`, `#1651-4B`, `#1652-1`, & `#1652-3`."""
    import functools
    import pickle
    from second_opt.vos import fused_gn_gelu as fgn, hyena_nd, nvfp4_mlp as nv4m

    # 1. `pickle.loads(pickle.dumps(patched_rms))` works cleanly
    rms = sm.RMSNorm(16)
    patch_fused_resid_add_and_memset_sm103(rms)
    try:
        rms_unpickled = pickle.loads(pickle.dumps(rms))
        try:
            out_pk = rms_unpickled(torch.randn((2, 16)))
            assert out_pk.shape == (2, 16)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(rms_unpickled)
        # `rms` is still alive -> globals must still be installed!
        assert len(p5b._GLOBAL_ORIGINALS) > 0
    finally:
        unpatch_fused_resid_add_and_memset_sm103(rms)
    assert len(p5b._GLOBAL_ORIGINALS) == 0

    # 2. `deepcopy(m)` + `unpatch(m)` keeps globals active for `m_copy` (`#1651-4B`)
    m_orig = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    patch_fused_resid_add_and_memset_sm103(m_orig)
    m_cp = copy.deepcopy(m_orig)
    unpatch_fused_resid_add_and_memset_sm103(m_orig)
    assert getattr(m_cp, "_gb300_5b_patched", False) is True
    assert len(p5b._GLOBAL_ORIGINALS) > 0
    unpatch_fused_resid_add_and_memset_sm103(m_cp)
    assert len(p5b._GLOBAL_ORIGINALS) == 0

    # 3. Shared child across `m1` and `m2`: `unpatch(m1)` preserves `shared_rms` for `m2` (`#1650-8`)
    shared_rms = sm.RMSNorm(16)
    m1 = nn.Sequential(shared_rms)
    m2 = nn.Sequential(shared_rms)
    patch_fused_resid_add_and_memset_sm103(m1)
    patch_fused_resid_add_and_memset_sm103(m2)
    unpatch_fused_resid_add_and_memset_sm103(m1)
    assert isinstance(shared_rms.__dict__.get("forward"), p5b._BoundPatchedMethod)
    unpatch_fused_resid_add_and_memset_sm103(m2)
    assert "forward" not in shared_rms.__dict__

    # 4. Atomic 2-phase `unpatch` preflight on `@functools.wraps` (`#1650-8 :4564`)
    r1 = sm.RMSNorm(16)
    r2 = sm.RMSNorm(16)
    m_two = nn.Sequential(r1, r2)
    patch_fused_resid_add_and_memset_sm103(m_two)
    r2_installed = r2.forward

    @functools.wraps(r2_installed)
    def _wrapped_r2(x: torch.Tensor) -> torch.Tensor:
        return r2_installed(x)

    r2.forward = _wrapped_r2  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Cannot unpatch"):
            unpatch_fused_resid_add_and_memset_sm103(m_two)
        # Neither `r1` nor `m_two._gb300_5b_patched` was partially mutated!
        assert isinstance(r1.__dict__.get("forward"), p5b._BoundPatchedMethod)
        assert getattr(m_two, "_gb300_5b_patched", False) is True
    finally:
        r2.forward = r2_installed  # type: ignore[method-assign]
        unpatch_fused_resid_add_and_memset_sm103(m_two)

    # 5. `torch.compile(raw)` patch + unpatch cleans markers on both `raw` and wrapper (`#1650-8`)
    raw_m = sm.RMSNorm(16)
    comp_m = torch.compile(raw_m, backend="aot_eager")
    patch_fused_resid_add_and_memset_sm103(comp_m)
    unpatch_fused_resid_add_and_memset_sm103(comp_m)
    assert not getattr(raw_m, "_gb300_5b_patched", False)
    assert not getattr(comp_m, "_gb300_5b_patched", False)
    torch._dynamo.reset()

    # 6. `DualPathS4PromptSkip.aff_fuse` forward hook fires (`#1650-8 :3529`)
    dp = vm.DualPathS4PromptSkip(16, sim_dim=8)
    hook_calls: list[int] = []
    h_handle = dp.aff_fuse.register_forward_hook(lambda _m, _i, _o: hook_calls.append(1))
    patch_fused_resid_add_and_memset_sm103(dp)
    try:
        _ = dp(torch.randn((2, 16, 4, 4)), torch.ones((1, 1, 16, 16)), 1, 2)
        assert len(hook_calls) == 1
    finally:
        h_handle.remove()
        unpatch_fused_resid_add_and_memset_sm103(dp)

    # 7. Sibling `fgn.fused_convnext_pw_mlp_resid` & `@wraps` Hyena not bypassed (`#1650-8 :3429, :3960`)
    orig_cnx_pw = fgn.fused_convnext_pw_mlp_resid
    cnx_calls: list[int] = []

    def _custom_cnx_pw(*args: Any, **kwargs: Any):
        cnx_calls.append(1)
        return orig_cnx_pw(*args, **kwargs)

    cblk = vm.ConvNeXtBlock2D(8, expand=2)
    patch_fused_resid_add_and_memset_sm103(cblk)
    fgn.fused_convnext_pw_mlp_resid = _custom_cnx_pw  # type: ignore[assignment]
    try:
        assert p5b._get_orig_fgn_convnext_pw(fgn) is orig_cnx_pw
    finally:
        fgn.fused_convnext_pw_mlp_resid = orig_cnx_pw  # type: ignore[assignment]
        unpatch_fused_resid_add_and_memset_sm103(cblk)

    orig_hy = hyena_nd._hyena_fftconv2d_v1_fwd_op
    assert p5b._get_orig_hyena_v1(hyena_nd) is orig_hy
    hy_wrap_calls: list[int] = []

    @functools.wraps(orig_hy)
    def _user_hy_wrap(x: torch.Tensor, k: torch.Tensor, s: torch.Tensor, ch: int, cw: int, save_cache: bool = True) -> torch.Tensor:
        hy_wrap_calls.append(1)
        return x

    hyena_nd._hyena_fftconv2d_v1_fwd_op = _user_hy_wrap  # type: ignore[assignment]
    p5b._ORIG_HYENA_V1_BY_MOD.clear()
    m_hy = sm.RMSNorm(16)
    try:
        assert p5b._get_orig_hyena_v1(hyena_nd) is None
        patch_fused_resid_add_and_memset_sm103(m_hy)
        try:
            with p5b.patched_execution_scope():
                tx = torch.randn((1, 4, 4, 4))
                _ = hyena_nd._hyena_fftconv2d_v1_fwd_op(tx, tx, tx, 4, 4, True)
            assert hy_wrap_calls == [1]
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m_hy)
    finally:
        hyena_nd._hyena_fftconv2d_v1_fwd_op = orig_hy  # type: ignore[assignment]
        p5b._ORIG_HYENA_V1_BY_MOD.clear()

    # 8. `nv4m._nvfp4_quant_dual_auto_sr_v1` `CustomOpDef` proxy + `ndim != 2` + single SR seed advance (`#1652-1`)
    m_nv = sm.RMSNorm(16)
    patch_fused_resid_add_and_memset_sm103(m_nv)
    try:
        assert hasattr(nv4m._nvfp4_quant_dual_auto_sr_v1, "register_fake")
        assert hasattr(nv4m._nvfp4_quant_dual_auto_sr_v1, "_opoverload")
        with p5b.patched_execution_scope():
            with pytest.raises((ValueError, RuntimeError)):
                nv4m._nvfp4_quant_dual_auto_sr_v1(
                    torch.randn((2, 4, 64)), torch.randn((2, 4, 64)), 0, True, True, True, False, False
                )
            nv4m.seed_nvfp4_sr_rank(0, 100)
            s_before = nv4m._next_sr_seed()
            nv4m.seed_nvfp4_sr_rank(0, 100)
            # Unaligned C=32 with `need_row=True` (`% 64 != 0`) raises ValueError AND advances `_next_sr_seed()` at most once!
            with pytest.raises(ValueError, match="C % 64 == 0"):
                _ = nv4m._nvfp4_quant_dual_auto_sr_v1(
                    torch.randn((4, 32)), torch.randn((4, 32)), 0, False, True, True, False, False
                )
            s_after_one = nv4m._next_sr_seed()
            nv4m.seed_nvfp4_sr_rank(0, 100)
            _ = nv4m._next_sr_seed()
            s_expected_second = nv4m._next_sr_seed()
            assert s_before != s_expected_second
            assert s_after_one == s_expected_second
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_nv)

    # 9. `_has_triton_hooks()` detects `rt.interpret` and `rt.debug` (`#1652-3`)
    if p5b._HAS_TRITON:
        rt = p5b.triton.knobs.runtime
        orig_interp = getattr(rt, "interpret", False)
        try:
            rt.interpret = True
            assert p5b._has_triton_hooks() is True
        finally:
            rt.interpret = orig_interp


# =============================================================================
# Pass-3 Regression Suite (`#1720`, `#1721`, `#1722`, `#1729` — CPU + FakeTensor)
# =============================================================================


def test_v3_nvfp4_backend_hook_compile_fullgraph_and_kwargs_cpu() -> None:
    """Regression for `#1720-1`: `nv4m._nvfp4_quant_dual_auto_sr_v1` stays the exact `CustomOpDef`
    instance, supports keyword arguments, and traces under `torch.compile(..., fullgraph=True)`."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos import nvfp4_mlp as nv4m

    orig_op = nv4m._nvfp4_quant_dual_auto_sr_v1
    m = sm.RMSNorm(16)
    patch_fused_resid_add_and_memset_sm103(m)
    try:
        assert nv4m._nvfp4_quant_dual_auto_sr_v1 is orig_op
        with p5b.patched_execution_scope(), FakeTensorMode():
            xf = torch.randn((64, 128), device="cuda", dtype=torch.bfloat16)
            out_kw = nv4m._nvfp4_quant_dual_auto_sr_v1(
                xf, aux=xf, act_mode=0, use_rht=True, use_sr=False, need_row=True, need_col=False, use_sr_col=False
            )
            assert out_kw[0].shape[0] == 64

            def _fn(t: torch.Tensor) -> torch.Tensor:
                return nv4m._nvfp4_quant_dual_auto_sr_v1(t, t, 0, True, False, True, False, False)[0]

            c_fn = torch.compile(_fn, backend="aot_eager", fullgraph=True)
            assert c_fn(xf).shape == out_kw[0].shape
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m)
        torch._dynamo.reset()
    assert nv4m._nvfp4_quant_dual_auto_sr_v1 is orig_op
    assert len(p5b._GLOBAL_BACKEND_FN_ORIGINALS) == 0


def test_v3_dataparallel_replicate_subclass_overrides_unhashable_and_isolation_cpu() -> None:
    """Regression for `#1720-2a,b,c`, `#1721-1,3`, `#1729-1,2`, & `#1740-1`."""
    from dataclasses import dataclass
    import functools
    import pickle
    from second_opt.vos import corr_kernels as ck, fused_gn_gelu as fgn, nvfp4_qkv as nv4q

    # 1. `DataParallel._replicate_for_data_parallel()` + chained replicate + deepcopy/pickle + disarm
    rn = sm.RMSNorm(4)
    patch_fused_resid_add_and_memset_sm103(rn)
    try:
        assert list(p5b.inspect.signature(rn.forward).parameters) == ["x"]
        rep = rn._replicate_for_data_parallel()
        rep.weight = nn.Parameter(torch.full((4,), 3.0))
        x1 = torch.ones((2, 4))
        torch.testing.assert_close(rn(x1), torch.ones((2, 4)))
        torch.testing.assert_close(rep(x1), torch.full((2, 4), 3.0))

        rep2 = rep._replicate_for_data_parallel()
        rep2.weight = nn.Parameter(torch.full((4,), 5.0))
        torch.testing.assert_close(rep2(x1), torch.full((2, 4), 5.0))

        rep_cp = copy.deepcopy(rep)
        rep_pk = pickle.loads(pickle.dumps(rep))
    finally:
        unpatch_fused_resid_add_and_memset_sm103(rn)

    # Transient `rep` & `rep2` were disarmed when `rn` unpatched; independent `rep_cp` & `rep_pk` stay patched!
    assert "forward" not in rep.__dict__ and "forward" not in rep2.__dict__
    assert isinstance(rep_cp.__dict__.get("forward"), p5b._BoundPatchedMethod)
    assert isinstance(rep_pk.__dict__.get("forward"), p5b._BoundPatchedMethod)
    torch.testing.assert_close(rep_cp(torch.ones((2, 4))), torch.full((2, 4), 3.0))
    torch.testing.assert_close(rep_pk(torch.ones((2, 4))), torch.full((2, 4), 3.0))
    unpatch_fused_resid_add_and_memset_sm103(rep_cp)
    unpatch_fused_resid_add_and_memset_sm103(rep_pk)
    assert len(p5b._GLOBAL_ORIGINALS) == 0

    # `patch -> replicate -> unpatch(replica) -> unpatch(orig)` + outer wrapper detection on `_replicate_for_data_parallel`
    rn_b = sm.RMSNorm(4)
    patch_fused_resid_add_and_memset_sm103(rn_b)
    rep_b = rn_b._replicate_for_data_parallel()
    unpatch_fused_resid_add_and_memset_sm103(rep_b)
    assert "forward" not in rep_b.__dict__
    assert isinstance(rn_b.__dict__.get("forward"), p5b._BoundPatchedMethod)
    saved_rep_fn = rn_b.__dict__["_replicate_for_data_parallel"]
    rn_b._replicate_for_data_parallel = lambda: saved_rep_fn()  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Cannot unpatch"):
        unpatch_fused_resid_add_and_memset_sm103(rn_b)
    rn_b._replicate_for_data_parallel = saved_rep_fn  # type: ignore[method-assign]
    unpatch_fused_resid_add_and_memset_sm103(rn_b)

    # 2. Subclass override, child instance override (`aff_fuse[1]`, `rgb_proj`, `pw1`), & non-OptimizedModule `_orig_mod`
    class _SubDualPath(vm.DualPathS4PromptSkip):
        def forward(self, f_s4: torch.Tensor, prompt_mask: torch.Tensor, b: int, t: int) -> torch.Tensor:
            return f_s4 * 7.0

    sub_dp = _SubDualPath(16, sim_dim=8)
    rep_sub = patch_fused_resid_add_and_memset_sm103(sub_dp)
    try:
        assert rep_sub.patched_dual_path_s4 == 0
        f_in = torch.ones((2, 16, 4, 4))
        torch.testing.assert_close(sub_dp(f_in, torch.ones((1, 1, 16, 16)), 1, 2), f_in * 7.0)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(sub_dp)

    dp_child = vm.DualPathS4PromptSkip(16, sim_dim=8)
    child_calls: list[int] = []
    orig_aff1 = dp_child.aff_fuse[1].forward
    dp_child.aff_fuse[1].forward = lambda t: (child_calls.append(1), orig_aff1(t))[1]  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(dp_child)
    try:
        _ = dp_child(torch.randn((2, 16, 4, 4)), torch.ones((1, 1, 16, 16)), 1, 2)
        assert child_calls == [1]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(dp_child)

    cnx_child = vm.ConvNeXtBlock2D(8, expand=2)
    pw1_calls: list[int] = []
    orig_pw1 = cnx_child.pw1.forward
    cnx_child.pw1.forward = lambda t: (pw1_calls.append(1), orig_pw1(t))[1]  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(cnx_child)
    try:
        _ = cnx_child(torch.randn((1, 8, 4, 4)))
        assert pw1_calls == [1]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(cnx_child)

    class _SiblingOrigModHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._orig_mod = sm.RMSNorm(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._orig_mod(x)

    sib = _SiblingOrigModHolder()
    assert p5b._unwrap_compiled_mod(sib) is sib
    patch_fused_resid_add_and_memset_sm103(sib)
    try:
        assert getattr(sib, "_gb300_5b_is_root", False) is True
        assert not getattr(sib._orig_mod, "_gb300_5b_is_root", False)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(sib)

    # 3. `@dataclass(eq=False)` unhashable `nn.Module` (`__hash__ = None`)
    @dataclass(eq=False)
    class _UnhashableContainer(nn.Module):
        tag: str = "u"

        def __post_init__(self) -> None:
            super().__init__()
            self.rn = sm.RMSNorm(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.rn(x)

    _UnhashableContainer.__hash__ = None  # type: ignore[assignment]
    umod = _UnhashableContainer()
    patch_fused_resid_add_and_memset_sm103(umod)
    try:
        assert umod(torch.ones((2, 8))).shape == (2, 8)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(umod)

    # 4. Per-root config isolation + selective global unpatch + atomic mid-patch rollback
    cfg_no_s14 = FusedResidMemsetConfig(
        enable_s14_null_resid_dsum=False, enable_gdn2_xpool_salience=False, enable_memset_eliminators=True
    )
    cfg_with_s14 = FusedResidMemsetConfig(
        enable_s14_null_resid_dsum=True, enable_gdn2_xpool_salience=True, enable_memset_eliminators=True
    )
    ra = sm.RMSNorm(8)
    rb = sm.RMSNorm(8)
    orig_nv4q_fn = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8
    patch_fused_resid_add_and_memset_sm103(ra, config=cfg_no_s14)
    assert nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 is orig_nv4q_fn
    patch_fused_resid_add_and_memset_sm103(rb, config=cfg_with_s14)
    assert nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 is not orig_nv4q_fn
    unpatch_fused_resid_add_and_memset_sm103(rb)
    # `rb` unpatched -> S14 global immediately restored while `ra` stays patched!
    assert nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 is orig_nv4q_fn
    assert getattr(ra, "_gb300_5b_patched", False) is True
    unpatch_fused_resid_add_and_memset_sm103(ra)

    # Unpatched `MFBank`/`AnchorCV2`/`GDN2XPool` calls are NOT diverted while an unrelated `nn.Linear` is patched
    lin_only = nn.Linear(4, 4)
    patch_fused_resid_add_and_memset_sm103(lin_only)
    try:
        assert p5b._is_feature_enabled_for_call("enable_memset_eliminators", torch.ones((4,))) is False
        assert p5b._is_feature_enabled_for_call("enable_gdn2_xpool_salience") is False
    finally:
        unpatch_fused_resid_add_and_memset_sm103(lin_only)

    # Atomic rollback if `_install_global_interceptors` raises mid-patch
    rn_fail = sm.RMSNorm(8)
    orig_inst_glob = p5b._install_global_interceptors

    def _boom(_cfg: Any) -> dict[str, bool]:
        raise RuntimeError("simulated mid-patch failure")

    p5b._install_global_interceptors = _boom  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="simulated mid-patch failure"):
            patch_fused_resid_add_and_memset_sm103(rn_fail)
    finally:
        p5b._install_global_interceptors = orig_inst_glob  # type: ignore[assignment]
    assert "forward" not in rn_fail.__dict__
    assert not getattr(rn_fail, "_gb300_5b_patched", False)
    assert len(p5b._PATCHED_MODEL_REFS) == 0

    # Upstream `second_opt.vos.sm103_speedups` (`aad1ea5`/`b8eb6f9`) compatibility when present
    try:
        from second_opt.vos.sm103_speedups.convnext_pw_mlp_resid_sm103 import (
            patch_convnext_pw_mlp_resid_sm103 as up_patch_cnx,
            unpatch_convnext_pw_mlp_resid_sm103 as up_unpatch_cnx,
        )

        p5b._ORIG_FGN_CONVNEXT_PW_BY_MOD.clear()
        true_fgn_pw = fgn.fused_convnext_pw_mlp_resid
        up_patch_cnx()
        try:
            assert p5b._get_orig_fgn_convnext_pw(fgn) is true_fgn_pw
        finally:
            up_unpatch_cnx()
            p5b._ORIG_FGN_CONVNEXT_PW_BY_MOD.clear()
    except ImportError:
        pass


def test_v3_faketensor_strides_empty_bwd_and_cuda_device_guards_cpu() -> None:
    """Regression for `#1720-3a,b,c`, `#1720-4a,b`, `#1720 [P2]`, `#1721-1`, & `#1721-2`."""
    from contextlib import contextmanager
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos import corr_kernels as ck, fused_gn_gelu as fgn

    # 1. FakeTensor stride parity + empty spatial CPU backward + invalid `weight` shape rejection
    with FakeTensorMode():
        xh = torch.randn((1, 2, 1, 4, 3), device="cuda", dtype=torch.bfloat16, requires_grad=True).transpose(-1, -2)
        kh = torch.randn((1, 2, 7, 5), device="cuda", dtype=torch.float32, requires_grad=True)
        sh = torch.randn((2,), device="cuda", dtype=torch.float32, requires_grad=True)
        yh = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh, kh, sh, 3, 4, False)[0]
        assert yh.stride() == (24, 12, 12, 4, 1)

        xf1 = torch.randn((2, 4, 1, 1), device="cuda", dtype=torch.bfloat16)
        fup1 = torch.randn((2, 16, 1, 1), device="cuda", dtype=torch.bfloat16)
        xf2 = torch.randn((2, 4, 2, 2), device="cuda", dtype=torch.bfloat16)
        wf = torch.ones((4,), device="cuda", dtype=torch.float32)
        dwf = torch.ones((4, 1, 3, 3), device="cuda", dtype=torch.bfloat16)
        assert p5b._fgn_gn_gelu_zm_fwd(xf1, wf, wf, 2, 1e-5, 1, 1, False)[0].stride() == (4, 1, 1, 1)
        assert p5b._fgn_add_gn_gelu_zm_fwd(xf1, xf1, wf, wf, 2, 1e-5, 1, 1, False)[0].stride() == (4, 1, 1, 1)
        assert p5b._fgn_dw3x3_gn_zm_fwd(xf1, dwf, wf, wf, 2, 1e-5, 1, False)[0].stride() == (4, 1, 1, 1)
        assert p5b._fgn_ps2_add_gn_gelu_zm_fwd(fup1, xf2, wf, wf, 2, 1e-5, 1, 1, False)[0].stride() == (16, 4, 2, 1)

        xf0 = torch.empty((2, 4, 0, 4), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        fup0 = torch.empty((2, 16, 0, 2), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        for y0 in (
            p5b._fgn_gn_gelu_zm_fwd(xf0, wf, wf, 2, 1e-5, 1, 1, True)[0],
            p5b._fgn_add_gn_gelu_zm_fwd(xf0, xf0, wf, wf, 2, 1e-5, 1, 1, True)[0],
            p5b._fgn_dw3x3_gn_zm_fwd(xf0, dwf, wf, wf, 2, 1e-5, 1, True)[0],
            p5b._fgn_ps2_add_gn_gelu_zm_fwd(fup0, xf0, wf, wf, 2, 1e-5, 1, 1, True)[0],
        ):
            assert y0.stride() == (16, 1, 16, 4)

        # `#1720-3c`: `make_fx` on `_rmsnorm_zero_memset_bwd` & `_add_rmsnorm_zero_memset_bwd_op` under FakeCUDA
        xr = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16)
        wr = torch.ones((64,), device="cuda", dtype=torch.float32)
        rs = torch.ones((4,), device="cuda", dtype=torch.float32)

        class _MockRNCtx:
            needs_input_grad = (True, True, False)
            eps = 1e-6

            def __init__(self, x_s: torch.Tensor, w_s: torch.Tensor, r_s: torch.Tensor) -> None:
                self.saved_tensors = (x_s, w_s, r_s)

        gm_rn = make_fx(lambda dy, x, w, r: p5b._rmsnorm_zero_memset_bwd(_MockRNCtx(x, w, r), dy, None)[:2])(
            xr, xr, wr, rs
        )
        assert gm_rn is not None
        gm_arn = make_fx(
            lambda s, w, ds, dy, r: p5b._add_rmsnorm_zero_memset_bwd_op(s, w, ds, dy, r, True)
        )(xr, wr, xr, xr, rs)
        assert gm_arn is not None

    # Real CPU autograd empty-spatial `.backward()` on Hyena & all 4 FGN ops (`0` `TypeError`)
    xh_e_cpu = torch.empty((1, 2, 1, 0, 4), dtype=torch.float32, requires_grad=True)
    kh_cpu = torch.randn((1, 2, 7, 5), dtype=torch.float32, requires_grad=True)
    sh_cpu = torch.randn((2,), dtype=torch.float32, requires_grad=True)
    p5b._hyena_fftconv2d_zero_memset_fwd_op(xh_e_cpu, kh_cpu, sh_cpu, 0, 4, False)[0].sum().backward()
    assert xh_e_cpu.grad is not None and xh_e_cpu.grad.shape == (1, 2, 1, 0, 4)

    xf0_cpu = torch.empty((2, 4, 0, 4), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    fup0_cpu = torch.empty((2, 16, 0, 2), dtype=torch.float32, memory_format=torch.channels_last, requires_grad=True)
    wf_cpu = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    dwf_cpu = torch.ones((4, 1, 3, 3), dtype=torch.float32, requires_grad=True)
    for y0_cpu in (
        p5b._fgn_gn_gelu_zm_fwd(xf0_cpu, wf_cpu, wf_cpu, 2, 1e-5, 1, 0, True)[0],
        p5b._fgn_add_gn_gelu_zm_fwd(xf0_cpu, xf0_cpu, wf_cpu, wf_cpu, 2, 1e-5, 1, 0, True)[0],
        p5b._fgn_dw3x3_gn_zm_fwd(xf0_cpu, dwf_cpu, wf_cpu, wf_cpu, 2, 1e-5, 0, True)[0],
        p5b._fgn_ps2_add_gn_gelu_zm_fwd(fup0_cpu, xf0_cpu, wf_cpu, wf_cpu, 2, 1e-5, 1, 0, True)[0],
    ):
        assert y0_cpu.stride() == (16, 1, 16, 4)
        y0_cpu.sum().backward()
    assert xf0_cpu.grad is not None

    # Invalid `weight` shape rejected in `_wrapped_ps2_add_gn_gelu` (`#1720 [P2]`)
    m_c = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    patch_fused_resid_add_and_memset_sm103(m_c)
    try:
        with p5b.patched_execution_scope(), FakeTensorMode():
            with pytest.raises((ValueError, RuntimeError)):
                p5b._fgn_ps2_add_gn_gelu_zm_fwd(
                    torch.randn((2, 32, 4, 4), device="cuda", dtype=torch.bfloat16),
                    torch.randn((2, 8, 8, 8), device="cuda", dtype=torch.bfloat16),
                    torch.ones((3,), device="cuda", dtype=torch.float32),
                    None,
                    4,
                    1e-5,
                    1,
                    1,
                    False,
                )

        # `#1721-1`: `MFBank` & `AnchorCV2` under `FakeTensorMode` + `torch.compile(aot_eager, fullgraph=True)`
        with p5b.patched_execution_scope(), FakeTensorMode():
            if hasattr(ck, "_MFBankFlashQ2Fn"):
                phi = torch.randn((1, 2, 16, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                mm = torch.randn((1, 2, 16, 2), device="cuda", dtype=torch.float32)
                idx_t = torch.zeros((1, 2), device="cuda", dtype=torch.int32)
                wt = torch.ones((1, 2), device="cuda", dtype=torch.float32)
                sc = torch.ones((1,), device="cuda", dtype=torch.float32, requires_grad=True)
                ym = ck._MFBankFlashQ2Fn.apply(phi, mm, idx_t, idx_t, wt, wt, sc, sc, 0.5)
                assert ym[2].shape == (1, 2, 16, 64)
                cm = torch.compile(
                    lambda p: ck._MFBankFlashQ2Fn.apply(p, mm, idx_t, idx_t, wt, wt, sc, sc, 0.5)[2],
                    backend="eager",
                    fullgraph=True,
                )
                assert cm(phi).shape == (1, 2, 16, 64)
            if hasattr(ck, "_AnchorCV2Q2Fn"):
                qa = torch.randn((1, 2, 16, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                ka = torch.randn((1, 16, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                m0 = torch.zeros((1, 16, 2), device="cuda", dtype=torch.float32)
                fgu8 = torch.ones((1, 16), device="cuda", dtype=torch.uint8)
                hf8 = torch.ones((1,), device="cuda", dtype=torch.uint8)
                crd = torch.zeros((16, 2), device="cuda", dtype=torch.float32)
                sa = torch.ones((1,), device="cuda", dtype=torch.float32, requires_grad=True)
                ya = ck._AnchorCV2Q2Fn.apply(qa, ka, m0, fgu8, hf8, hf8, crd, sa, sa, True, True, True, True)
                assert ya[1].shape == (1, 2, 16, 64)
                ca = torch.compile(
                    lambda q_in: ck._AnchorCV2Q2Fn.apply(
                        q_in, ka, m0, fgu8, hf8, hf8, crd, sa, sa, True, True, True, True
                    )[1],
                    backend="eager",
                    fullgraph=True,
                )
                assert ca(qa).shape == (1, 2, 16, 64)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_c)
        torch._dynamo.reset()

    # 2. `#1720-4b` & `#1721-2`: `torch.cuda.device(cuda:1)` entered BEFORE `is_current_stream_capturing()` + slab coalesce
    slab = p5b._StepAlignedAmaxSlab()
    active_devs: list[Any] = []
    cap_saw_devs: list[Any] = []
    orig_dev_ctx = torch.cuda.device
    orig_cap = torch.cuda.is_current_stream_capturing
    orig_zeros = torch.zeros
    orig_empty = torch.empty

    @contextmanager
    def _mock_dev(d: Any):
        active_devs.append(d)
        try:
            yield
        finally:
            active_devs.pop()

    def _mock_cap() -> bool:
        cap_saw_devs.append(active_devs[-1] if active_devs else None)
        return True

    torch.cuda.device = _mock_dev  # type: ignore[assignment]
    torch.cuda.is_current_stream_capturing = _mock_cap  # type: ignore[assignment]
    torch.zeros = lambda sz, **kw: orig_zeros(sz, dtype=kw.get("dtype", torch.int32))  # type: ignore[assignment]
    try:
        _ = slab.alloc_zero_i32(torch.device("cuda", 1))
        assert cap_saw_devs == [torch.device("cuda", 1)]
    finally:
        torch.cuda.device = orig_dev_ctx  # type: ignore[assignment]
        torch.cuda.is_current_stream_capturing = orig_cap  # type: ignore[assignment]
        torch.zeros = orig_zeros  # type: ignore[assignment]

    # Multi-chunk coalesce on `reset_device` (`#1721-2`)
    slab._chunks[(0, 999)] = [
        torch.ones((slab.SLOTS * slab.STRIDE_I32,), dtype=torch.int32),
        torch.ones((slab.SLOTS * slab.STRIDE_I32,), dtype=torch.int32),
    ]
    slab._cursor[(0, 999)] = (1, 10)

    class _DummyS:
        cuda_stream = 999

    orig_cs = torch.cuda.current_stream
    torch.cuda.device = _mock_dev  # type: ignore[assignment]
    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    torch.cuda.current_stream = lambda _d=None: _DummyS()  # type: ignore[assignment]
    torch.zeros = lambda sz, **kw: orig_zeros(sz, dtype=kw.get("dtype", torch.int32))  # type: ignore[assignment]
    try:
        slab.reset_device(torch.device("cuda", 0))
        assert len(slab._chunks[(0, 999)]) == 1
        assert int(slab._chunks[(0, 999)][0].abs().sum().item()) == 0
    finally:
        torch.cuda.device = orig_dev_ctx  # type: ignore[assignment]
        torch.cuda.is_current_stream_capturing = orig_cap  # type: ignore[assignment]
        torch.cuda.current_stream = orig_cs  # type: ignore[assignment]
        torch.zeros = orig_zeros  # type: ignore[assignment]


def test_v3_numerics_neg_views_reentrant_gdn2_and_s14_packed_kv_cpu() -> None:
    """Regression for `#1720-5,6b,6c,6d`, `#1721-4a,5`, & `#1722-1,3,4,[P2]`."""
    from second_opt.vos import nvfp4_qkv as nv4q

    # 1. `#1721-4a`: `stem_t0_slice_add` mixed-dtype promotion (`fp16 + fp32(100000.0)` -> `fp32`)
    f4_16 = torch.zeros((2, 4, 2, 2), dtype=torch.float16, requires_grad=True)
    p4_32 = torch.full((1, 4, 2, 2), 100000.0, dtype=torch.float32, requires_grad=True)
    y_prom = stem_t0_slice_add(f4_16, p4_32, 1, 2)
    assert y_prom.dtype == torch.float32
    assert float(y_prom[0, 0, 0, 0].item()) == 100000.0

    # 2. `#1722-4`: `DualPathS4PromptSkip` with `f_s4` in `float16` under `autocast("cpu", bfloat16)` returns `float16`
    dp = vm.DualPathS4PromptSkip(16, sim_dim=8)
    dp_opt = copy.deepcopy(dp)
    patch_fused_resid_add_and_memset_sm103(dp_opt)
    try:
        f16_in = torch.randn((2, 16, 4, 4), dtype=torch.float16)
        pm_in = torch.ones((1, 1, 16, 16), dtype=torch.float16)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yr = dp(f16_in, pm_in, 1, 2)
            yo = dp_opt(f16_in, pm_in, 1, 2)
        assert yr.dtype == yo.dtype == torch.float16
    finally:
        unpatch_fused_resid_add_and_memset_sm103(dp_opt)

    # 3. `#1720-5` & `#1720-6c`: ConvNeXt `H*W*C > INT32_MAX` FakeTensor check & CPU BF16 autocast `[256.0, 257.0]` exact parity
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x_i32_over = torch.empty((1, 256, 1025, 8192), device="cuda", dtype=torch.bfloat16)
        dw_over = torch.empty((256, 1, 3, 3), device="cuda", dtype=torch.bfloat16)
        gn_over = torch.empty((256,), device="cuda", dtype=torch.float32)
        pw1_over = torch.empty((512, 256, 1, 1), device="cuda", dtype=torch.bfloat16)
        pw2_over = torch.empty((256, 512, 1, 1), device="cuda", dtype=torch.bfloat16)
        y_over = fused_convnext_block2d(
            x_i32_over, dw_over, gn_over, gn_over, pw1_over, pw2_over, num_groups=32, eps=1e-5
        )
        assert y_over.shape == (1, 256, 1025, 8192)
    c_ref = vm.ConvNeXtBlock2D(4, expand=2)
    nn.init.zeros_(c_ref.dwconv.weight)
    with torch.no_grad():
        c_ref.dwconv.weight[:, 0, 1, 1] = 1.0
    x_cx = torch.zeros((1, 4, 1, 2), dtype=torch.float32)
    x_cx[0, 0, 0, 0] = 256.0
    x_cx[0, 0, 0, 1] = 257.0
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        yr_cx = c_ref(x_cx)
        yo_cx = fused_convnext_block2d(
            x_cx, c_ref.dwconv.weight, c_ref.norm.weight, c_ref.norm.bias,
            c_ref.pw1.weight, c_ref.pw2.weight, num_groups=c_ref.norm.num_groups, eps=c_ref.norm.eps,
        )
    torch.testing.assert_close(yo_cx, yr_cx, atol=0.0, rtol=0.0)

    # 4. `#1721-5`: `_neg_view()` + transposed `_neg_view()` resolution on CPU ops
    base_a = torch.ones((2, 4, 2, 2), dtype=torch.float32)
    neg_a = torch.ops.aten._neg_view.default(base_a)
    neg_tr = torch.ops.aten._neg_view.default(base_a.transpose(-1, -2))
    torch.testing.assert_close(p5b._contig(neg_tr), torch.full_like(base_a, -1.0))
    y_neg_st = stem_t0_slice_add(neg_a, neg_a[:1], 1, 2)
    assert float(y_neg_st[0, 0, 0, 0].item()) == -2.0

    # 5. `#1720-6b`: S14 `_S14NullResidSharedQKVFn` preserves FP32 `grad_x_sum` before final BF16 cast
    class _MockBF16OrigQKV:
        @staticmethod
        def backward(ctx: Any, _gx, _gy, gq, _gk, _gv):
            # When `grad_x_sum` is FP32 (`!= target_dtype`), `_pop_active_norm1_bwd_gx` must NOT narrow it!
            assert p5b._pop_active_norm1_bwd_gx(1, 4, torch.bfloat16) is None
            return gq, None, None, None, None, None

    class _MockS14Ctx:
        needs_input_grad = (True, False, False, False, False, False, False, False)
        _gb300_orig_fn_cls = _MockBF16OrigQKV
        _gb300_x_dt = torch.bfloat16
        _gb300_return_y = False

    # `grad_x_sum = 1.003` (FP32) + `gq = 0.003` (BF16) -> `1.006 -> 1.0078125` in BF16 (vs `1.0` if prematurely rounded!)
    dx_s14 = p5b._S14NullResidSharedQKVFn.backward(
        _MockS14Ctx(),
        torch.full((1, 4), 1.003, dtype=torch.float32),
        None,
        torch.full((1, 4), 0.003, dtype=torch.bfloat16),
        None,
        None,
    )[0]
    assert dx_s14 is not None and dx_s14.dtype == torch.bfloat16
    assert float(dx_s14[0, 0].item()) > 1.0

    # `#1722-1`: S14 AsymKV wrappers accept `use_packed_kv_fwd=True/False` on CPU
    m_s14 = sm.RMSNorm(16)
    patch_fused_resid_add_and_memset_sm103(m_s14)
    try:
        assert "use_packed_kv_fwd" in p5b.inspect.signature(nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8).parameters
        if hasattr(nv4q, "fused_add_rmsnorm_asym_kv_q1_nvfp4"):
            assert "use_packed_kv_fwd" in p5b.inspect.signature(nv4q.fused_add_rmsnorm_asym_kv_q1_nvfp4).parameters
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_s14)

    # 6. `#1720-6d`, `#1722-3`, & `#1722 [P2]`: GDN2 reentrant nested `autograd.grad` inside `xp.register_hook` + exception safety
    xg = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32, requires_grad=True)  # B=1, L=2, R=0, T=1, N=2, D=2
    xg2 = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32, requires_grad=True)
    wg = torch.ones((1, 2), dtype=torch.float32, requires_grad=True)
    xp_r, tok_r = p5b._GDN2XPoolFusedFn.apply(xg, 0, 1, 2)
    sal_r = p5b._GDN2SalienceDeferDxFn.apply(xg, wg, None, tok_r)
    xp_r2, tok_r2 = p5b._GDN2XPoolFusedFn.apply(xg2, 0, 1, 2)
    sal_r2 = p5b._GDN2SalienceDeferDxFn.apply(xg2, wg, None, tok_r2)

    nested_res: list[torch.Tensor] = []

    def _reentrant_pool_hook(grad_xp: torch.Tensor) -> torch.Tensor:
        if not nested_res:
            with torch.enable_grad():
                g_inner = torch.autograd.grad(xp_r2.sum() + 2.0 * sal_r2.sum(), xg2, retain_graph=True)[0]
            nested_res.append(g_inner)
        return grad_xp

    h_re = xp_r.register_hook(_reentrant_pool_hook)
    try:
        g_outer = torch.autograd.grad(xp_r.sum() + 3.0 * sal_r.sum(), xg, retain_graph=True)[0]
    finally:
        h_re.remove()
    torch.testing.assert_close(nested_res[0], torch.full_like(xg2, 2.5))
    torch.testing.assert_close(g_outer, torch.full_like(xg, 3.5))

    # Exception inside `xp_r` hook must NOT leak `dsal` into a subsequent pool-only backward!
    def _raising_hook(_g: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("abort pool bwd")

    h_err = xp_r.register_hook(_raising_hook)
    try:
        with pytest.raises(RuntimeError, match="abort pool bwd"):
            _ = torch.autograd.grad(xp_r.sum() + 10.0 * sal_r.sum(), xg, retain_graph=True)
    finally:
        h_err.remove()
    g_clean = torch.autograd.grad(xp_r.sum(), xg, retain_graph=True)[0]
    torch.testing.assert_close(g_clean, torch.full_like(xg, 0.5))

    # Non-AMP mixed-dtype `F.linear` raises `RuntimeError` matching PyTorch (`#1722 [P2]`)
    with pytest.raises(RuntimeError):
        p5b._GDN2SalienceDeferDxFn.apply(
            torch.ones((1, 2, 2), dtype=torch.float32, requires_grad=True),
            torch.ones((1, 2), dtype=torch.bfloat16, requires_grad=True),
            None,
            torch.empty((0,), dtype=torch.float32, requires_grad=True),
        )

    # `FrameChunkGatedDeltaNet2._forward_from_qkv` wrapped by patcher (`#1722-3`)
    gmod = vm.VOSHybridBlock(64, 128, "G", (2, 4, 4), head_dim=32).mixer
    if isinstance(getattr(gmod, "salience_proj", None), nn.Linear):
        patch_fused_resid_add_and_memset_sm103(gmod)
        try:
            assert isinstance(gmod.__dict__.get("_forward_from_qkv"), p5b._BoundPatchedMethod)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(gmod)

    # `inference_mode`-constructed frozen `w_3x3`/`w_1x1` (`is_inference() == True`, no `_version`)
    with torch.inference_mode():
        w3_inf = torch.randn((4, 4, 3, 3), dtype=torch.float32)
        w1_inf = torch.randn((1, 4, 1, 1), dtype=torch.float32)
    f2_grad = torch.randn((1, 4, 4, 4), dtype=torch.float32, requires_grad=True)
    ha_inf, lg_inf = p5b._sobel_shared_f2_conv_fwd_op(f2_grad, w3_inf, w1_inf, None, 0)
    (ha_inf.sum() + lg_inf.sum()).backward()
    assert f2_grad.grad is not None

    # `any_global == False` container `nn.Sequential._replicate_for_data_parallel()` cleans replica on `unpatch` (`#1819-3b`)
    seq_ng = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    cfg_ng = FusedResidMemsetConfig(
        enable_s14_null_resid_dsum=False,
        enable_gdn2_xpool_salience=False,
        enable_memset_eliminators=False,
    )
    patch_fused_resid_add_and_memset_sm103(seq_ng, cfg_ng)
    rep_ng = seq_ng._replicate_for_data_parallel()
    assert getattr(rep_ng, "_gb300_5b_patched", False) is True
    unpatch_fused_resid_add_and_memset_sm103(seq_ng)
    assert "_gb300_5b_patched" not in rep_ng.__dict__
    assert "_gb300_5b_is_root" not in rep_ng.__dict__
    assert "_replicate_for_data_parallel" not in rep_ng.__dict__


def test_v4_audit_closures_cpu() -> None:
    """Comprehensive CPU + FakeTensorMode regression suite closing 100% of `#1832`, `#1834`, and `#1837`."""
    import copy
    import gc
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import checkpoint
    from torch.utils._python_dispatch import TorchDispatchMode
    from second_opt.vos import corr_kernels as ck, fused_gn_gelu as fgn, gdn2, nvfp4_mlp as nv4m, nvfp4_qkv as nv4q

    # 1. `#1832-1`: Mixed-dtype salience `dX` (FP32 `x_flat` under BF16/FP16 CPU autocast)
    torch.manual_seed(1832)
    for ac_dt in (torch.bfloat16, torch.float16):
        B_m, T_m, N_m, R_m, D_m, H_m = 2, 2, 4, 2, 16, 4
        L_m = R_m + T_m * N_m
        x_ref = torch.randn((B_m, L_m, D_m), dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn((H_m, D_m), dtype=torch.float32, requires_grad=True)
        b_ref = torch.randn((H_m,), dtype=torch.float32, requires_grad=True)
        dy_p = torch.randn((B_m, T_m, D_m), dtype=torch.float32)
        dy_s = torch.randn((B_m, L_m, H_m), dtype=ac_dt)

        with torch.amp.autocast("cpu", dtype=ac_dt):
            xp_ref = x_ref[:, R_m : R_m + T_m * N_m].reshape(B_m, T_m, N_m, D_m).float().mean(dim=2)
            sal_ref = F.linear(x_ref, w_ref, b_ref)
        ((xp_ref * dy_p).sum() + (sal_ref * dy_s).float().sum()).backward()

        # Single-node `_GDN2XPoolAndSalienceFn`
        x_s1 = x_ref.detach().clone().requires_grad_(True)
        w_s1 = w_ref.detach().clone().requires_grad_(True)
        b_s1 = b_ref.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=ac_dt):
            xp_s1, sal_s1 = p5b._GDN2XPoolAndSalienceFn.apply(x_s1, w_s1, b_s1, R_m, T_m, N_m)
        assert sal_s1.dtype == ac_dt
        ((xp_s1 * dy_p).sum() + (sal_s1 * dy_s).float().sum()).backward()
        assert x_s1.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x_s1.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_s1.grad[:, :R_m], x_ref.grad[:, :R_m], atol=1e-4, rtol=1e-4)

        # Legacy `_GDN2XPoolFusedFn` + `_GDN2SalienceDeferDxFn`
        x_s2 = x_ref.detach().clone().requires_grad_(True)
        w_s2 = w_ref.detach().clone().requires_grad_(True)
        b_s2 = b_ref.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=ac_dt):
            xp_s2, tok_s2 = p5b._GDN2XPoolFusedFn.apply(x_s2, R_m, T_m, N_m)
            sal_s2 = p5b._GDN2SalienceDeferDxFn.apply(x_s2, w_s2, b_s2, tok_s2)
        ((xp_s2 * dy_p).sum() + (sal_s2 * dy_s).float().sum()).backward()
        assert x_s2.grad is not None
        torch.testing.assert_close(x_s2.grad, x_ref.grad, atol=1e-4, rtol=1e-4)

    # 2. `#1834-1` & `#1837-1b`: `_PatchedGDN2XPoolProxy` preserves foreign `_GDN2XPoolFn` & `float64` + CPU compile
    if hasattr(gdn2, "_GDN2XPoolFn"):
        orig_xp_cls = gdn2._GDN2XPoolFn

        class _ForeignXPoolFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, xf: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
                return xf[:, R : R + T * N].reshape(xf.shape[0], T, N, xf.shape[2]).mean(dim=2) * 7.0

        gdn2._GDN2XPoolFn = _ForeignXPoolFn  # type: ignore[misc]
        lin_unrel = nn.Linear(4, 4)
        try:
            patch_fused_resid_add_and_memset_sm103(lin_unrel)
            try:
                xt_f = torch.randn((1, 6, 4), dtype=torch.float32)
                c_fn = torch.compile(lambda t: gdn2._GDN2XPoolFn.apply(t, 2, 2, 2), backend="eager", fullgraph=True)
                torch.testing.assert_close(c_fn(xt_f), _ForeignXPoolFn.apply(xt_f, 2, 2, 2))
                with FakeTensorMode():
                    xf_fk = torch.randn((1, 6, 4), dtype=torch.float32)
                    yf_fk = gdn2._GDN2XPoolFn.apply(xf_fk, 2, 2, 2)
                    assert yf_fk.shape == (1, 2, 4)
            finally:
                unpatch_fused_resid_add_and_memset_sm103(lin_unrel)
        finally:
            gdn2._GDN2XPoolFn = orig_xp_cls  # type: ignore[misc]

        # `float64` precision preserved under `patched_execution_scope` + `torch.compile`
        lin_g = nn.Linear(4, 4)
        patch_fused_resid_add_and_memset_sm103(lin_g)
        try:
            x64 = torch.tensor([[[1.0], [1.0 + 2.0**-30]]], dtype=torch.float64)
            with p5b.patched_execution_scope():
                c64 = torch.compile(lambda t: gdn2._GDN2XPoolFn.apply(t, 0, 1, 2), backend="eager", fullgraph=True)(x64)
            assert c64.dtype == torch.float64
            assert abs(float(c64.item()) - (1.0 + 2.0**-31)) == 0.0
        finally:
            unpatch_fused_resid_add_and_memset_sm103(lin_g)

    # CPU `torch.compile(aot_eager, fullgraph=True)` on `_GDN2XPoolFusedFn`
    c_xpool_cpu = torch.compile(
        lambda t: p5b._GDN2XPoolFusedFn.apply(t, 1, 2, 2)[0], backend="aot_eager", fullgraph=True
    )
    x_cpu_c = torch.randn((2, 5, 8), dtype=torch.float32, requires_grad=True)
    y_cpu_c = c_xpool_cpu(x_cpu_c)
    y_cpu_c.sum().backward()
    assert x_cpu_c.grad is not None

    # 3. `#1837-1a` & `#1837-1c`: `tok.register_hook(clone)` + multi-consumer + `create_graph=True` + `input=` kwarg
    xh = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    wh1 = torch.randn((2, 8), dtype=torch.float32, requires_grad=True)
    wh2 = torch.randn((2, 8), dtype=torch.float32, requires_grad=True)
    xp_h, tok_h = p5b._GDN2XPoolFusedFn.apply(xh, 0, 2, 2)
    tok_h.register_hook(lambda g: g.clone())
    sal_h1 = p5b._GDN2SalienceDeferDxFn.apply(xh, wh1, None, tok_h)
    sal_h2 = p5b._GDN2SalienceDeferDxFn.apply(xh, wh2, None, tok_h)
    (xp_h.sum() + sal_h1.sum() + sal_h2.sum()).backward()
    xh_ref = xh.detach().clone().requires_grad_(True)
    (
        xh_ref.reshape(1, 2, 2, 8).mean(dim=2).sum()
        + F.linear(xh_ref, wh1).sum()
        + F.linear(xh_ref, wh2).sum()
    ).backward()
    assert xh.grad is not None and xh_ref.grad is not None
    torch.testing.assert_close(xh.grad, xh_ref.grad, atol=1e-5, rtol=1e-5)

    # `create_graph=True` mixed second derivative wrt `sal_w`
    xcg = torch.randn((1, 4, 4), dtype=torch.float64, requires_grad=True)
    wcg = torch.randn((2, 4), dtype=torch.float64, requires_grad=True)
    xp_cg, sal_cg = p5b._GDN2XPoolAndSalienceFn.apply(xcg, wcg, None, 0, 2, 2)
    (gx_cg,) = torch.autograd.grad(xp_cg.sum() + (sal_cg ** 2).sum(), xcg, create_graph=True)
    assert gx_cg.requires_grad
    (d2_w,) = torch.autograd.grad(gx_cg.sum(), wcg)
    assert d2_w is not None and float(d2_w.abs().sum().item()) > 0.0

    # `mixer.salience_proj(input=...)` keyword call
    g_mix = vm.VOSHybridBlock(64, 128, "G", (2, 4, 4), head_dim=32).mixer
    if isinstance(getattr(g_mix, "salience_proj", None), nn.Linear):
        patch_fused_resid_add_and_memset_sm103(g_mix)
        try:
            s_kw = g_mix.salience_proj(input=torch.randn((1, 8, 64)))
            assert s_kw.ndim == 3
        finally:
            unpatch_fused_resid_add_and_memset_sm103(g_mix)

    # 4. `#1834-2` & `#1837-5a`: Cross-root global bleed & unpatched-model / shared-child scoping
    class _WrapChild(nn.Module):
        def __init__(self, child: nn.Module) -> None:
            super().__init__()
            self.child = child

        def forward(self, *a: Any, **kw: Any) -> Any:
            return self.child(*a, **kw)

    cfg_no_glob = FusedResidMemsetConfig(
        enable_s14_null_resid_dsum=False,
        enable_gdn2_xpool_salience=False,
        enable_memset_eliminators=False,
    )
    unrel_on = nn.Linear(4, 4)
    unpatched_lin = nn.Linear(4, 4)
    patch_fused_resid_add_and_memset_sm103(unrel_on)
    try:
        for child_mod, call_args in (
            (vm.ConvNeXtBlock2D(16, expand=2), (torch.randn((1, 16, 4, 4)),)),
            (vm.HighResBoundaryStem(c2=16, c4=32), (torch.randn((1, 2, 3, 8, 8)), torch.zeros((1, 1, 8, 8)))),
            (vm.SobelBoundaryConvexUpsample2x(16), (torch.randn((2, 16, 4, 4)), (8, 8), torch.randn((1, 2, 3, 8, 8)))),
        ):
            wr = _WrapChild(child_mod)
            p0 = next(wr.parameters())
            seen_flags: list[bool] = []

            def _pre_hk(_m: Any, _inp: Any, _p=p0) -> None:
                seen_flags.extend(
                    [
                        p5b._is_feature_enabled_for_call("enable_memset_eliminators", _p),
                        p5b._is_feature_enabled_for_call("enable_s14_null_resid_dsum", _p),
                        p5b._is_feature_enabled_for_call("enable_gdn2_xpool_salience", _p),
                    ]
                )

            hk = child_mod.register_forward_pre_hook(_pre_hk)
            patch_fused_resid_add_and_memset_sm103(wr, cfg_no_glob)
            try:
                _ = wr(*call_args)
                _ = wr.child(*call_args)
                assert seen_flags == [False] * 6, f"Bleed detected: {seen_flags}"
            finally:
                hk.remove()
                unpatch_fused_resid_add_and_memset_sm103(wr)

        # `#1837-5a(i)`: Unpatched model called inside active patched root `unrel_on`
        seen_unp: list[bool] = []

        def _unrel_hk(_m: Any, _inp: Any) -> None:
            seen_unp.append(p5b._is_feature_enabled_for_call("enable_s14_null_resid_dsum", unpatched_lin.weight))

        hk_u = unrel_on.register_forward_pre_hook(_unrel_hk)
        try:
            _ = unrel_on(torch.randn((1, 4)))
            assert seen_unp == [False]
        finally:
            hk_u.remove()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(unrel_on)

    # `#1837-5a(ii)` & `(iii)`: Shared child respects calling root's feature & `override_foreign_forwards`
    shared_pe = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    r_on = _WrapChild(shared_pe)
    r_off = _WrapChild(shared_pe)
    patch_fused_resid_add_and_memset_sm103(r_on, FusedResidMemsetConfig(enable_stem_patch_slice_add=True))
    patch_fused_resid_add_and_memset_sm103(r_off, FusedResidMemsetConfig(enable_stem_patch_slice_add=False))
    pe_calls: list[str] = []
    orig_pe_add = p5b.patch_embed_frame_add
    p5b.patch_embed_frame_add = lambda *a, **kw: (pe_calls.append("fused"), orig_pe_add(*a, **kw))[1]  # type: ignore[assignment]
    try:
        fr_s = torch.randn((1, 2, 3, 8, 8))
        pm_s = torch.zeros((1, 1, 8, 8))
        _ = r_off(fr_s, pm_s)
        assert pe_calls == []
        _ = r_on(fr_s, pm_s)
        assert pe_calls == ["fused"]
    finally:
        p5b.patch_embed_frame_add = orig_pe_add  # type: ignore[assignment]
        unpatch_fused_resid_add_and_memset_sm103(r_on)
        unpatch_fused_resid_add_and_memset_sm103(r_off)

    shared_cx = vm.ConvNeXtBlock2D(8, expand=2)
    f_calls: list[str] = []

    def _foreign_cx(x: torch.Tensor) -> torch.Tensor:
        f_calls.append("foreign")
        return vm.ConvNeXtBlock2D.forward(shared_cx, x)

    shared_cx.forward = _foreign_cx  # type: ignore[method-assign]
    rA_ov = _WrapChild(shared_cx)
    rB_no = _WrapChild(shared_cx)
    patch_fused_resid_add_and_memset_sm103(rA_ov, FusedResidMemsetConfig(override_foreign_forwards=True))
    patch_fused_resid_add_and_memset_sm103(rB_no, FusedResidMemsetConfig(override_foreign_forwards=False))
    try:
        _ = rB_no(torch.randn((1, 8, 4, 4)))
        assert f_calls == ["foreign"]
        unpatch_fused_resid_add_and_memset_sm103(rA_ov)
        f_calls.clear()
        _ = rB_no(torch.randn((1, 8, 4, 4)))
        assert f_calls == ["foreign"]
    finally:
        if getattr(rA_ov, "_gb300_5b_patched", False):
            unpatch_fused_resid_add_and_memset_sm103(rA_ov)
        unpatch_fused_resid_add_and_memset_sm103(rB_no)
    assert shared_cx.__dict__.get("forward") is _foreign_cx

    # 5. `#1837-2a,b`: GN/Hyena CPU execution + single `saved_tensors` unpack (`0` `CheckpointError`)
    class _PassthroughDispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            return func(*args, **(kwargs or {}))

    xg_cpu = torch.randn((2, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    up_cpu = torch.randn((2, 32, 2, 2), dtype=torch.float32, requires_grad=True)
    wg_cpu = torch.ones((8,), dtype=torch.float32, requires_grad=True)
    bg_cpu = torch.zeros((8,), dtype=torch.float32, requires_grad=True)
    dw_cpu = torch.randn((8, 1, 3, 3), dtype=torch.float32, requires_grad=True)

    for op_fn in (
        lambda t: p5b._fgn_gn_gelu_zm_fwd(t, wg_cpu, bg_cpu, 4, 1e-5, 1, 0, False)[0],
        lambda t: p5b._fgn_ps2_add_gn_gelu_zm_fwd(up_cpu, t, wg_cpu, bg_cpu, 4, 1e-5, 1, 0, False)[0],
        lambda t: p5b._fgn_add_gn_gelu_zm_fwd(t, t, wg_cpu, bg_cpu, 4, 1e-5, 1, 0, False)[0],
        lambda t: p5b._fgn_dw3x3_gn_zm_fwd(t, dw_cpu, wg_cpu, bg_cpu, 4, 1e-5, 0, False)[0],
    ):
        unpack_counts: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> tuple[int, torch.Tensor]:
            tid = len(unpack_counts)
            unpack_counts[tid] = 0
            return (tid, t)

        def _unpack(packed: tuple[int, torch.Tensor]) -> torch.Tensor:
            tid, t = packed
            unpack_counts[tid] += 1
            assert unpack_counts[tid] <= 1, f"Double saved_tensors unpack ({unpack_counts[tid]})!"
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack), _PassthroughDispatchMode():
            y_gn = op_fn(xg_cpu)
            g_gn = torch.autograd.grad(y_gn.sum(), xg_cpu)[0]
            assert g_gn.shape == xg_cpu.shape
        y_ck = checkpoint(op_fn, xg_cpu, use_reentrant=False)
        y_ck.sum().backward()

    # Hyena CPU fwd+bwd
    xh_5d = torch.randn((1, 4, 2, 4, 4), dtype=torch.float32, requires_grad=True)
    kh_4d = torch.randn((1, 4, 4, 4), dtype=torch.float32, requires_grad=True)
    sh_1d = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    yh_cpu = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh_5d, kh_4d, sh_1d, 3, 3, False)[0]
    yh_cpu.sum().backward()
    assert xh_5d.grad is not None and kh_4d.grad is not None and sh_1d.grad is not None

    # 6. `#1837-3a,b,c,d,e`: FP64 `add_rmsnorm`, expanded `1x1`, `patch_embed_frame_add`, `ConvNeXt`, `pw1x1`, `Sobel`
    x_big = torch.tensor([[1e100, 0.0]], dtype=torch.float64, requires_grad=True)
    r_big = torch.zeros_like(x_big, requires_grad=True)
    w_big = torch.ones((2,), dtype=torch.float64, requires_grad=True)
    _, y_big, _ = p5b._add_rmsnorm_zero_memset_fwd_op(x_big, r_big, w_big, 1e-6)
    y_big.sum().backward()
    x_big_ref = x_big.detach().clone().requires_grad_(True)
    s_ref = x_big_ref + 0.0
    (s_ref * torch.rsqrt(s_ref.square().mean(dim=-1, keepdim=True) + 1e-6)).sum().backward()
    assert x_big.grad is not None and x_big_ref.grad is not None
    torch.testing.assert_close(x_big.grad, x_big_ref.grad, atol=1e-12, rtol=1e-12)
    assert float(y_big[0, 0].item()) > 1.4 and float(x_big.grad[0, 1].item()) > 1.4e-100

    # Expanded zero-stride `1x1` weight backward
    w_base = torch.randn((1, 4, 1, 1), dtype=torch.float32, requires_grad=True)
    w_exp = w_base.expand(4, 4, 1, 1)
    h_ex = torch.randn((2, 4, 2, 2), dtype=torch.float32, requires_grad=True)
    r_ex = torch.randn((2, 4, 2, 2), dtype=torch.float32, requires_grad=True)
    p5b._pw1x1_conv_resid_add_fwd_op(h_ex, r_ex, w_exp, 0, 0, False).sum().backward()
    assert w_base.grad is not None

    # Mixed-dtype `patch_embed_frame_add` (`FP16 x=0, FP32 pm=0, FP32 pe=65536` -> `inf`)
    x_pe16 = torch.zeros((1, 2, 1, 1, 4), dtype=torch.float16)
    pm_pe32 = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
    pe_big = torch.full((1, 1, 1, 1, 4), 65536.0, dtype=torch.float32)
    pr_z = torch.zeros((1, 1, 1, 1, 4), dtype=torch.float32)
    out_pe_mix = patch_embed_frame_add(x_pe16, pm_pe32, pe_big, pr_z)
    ref_t0 = (x_pe16[:, :1] + pm_pe32.unsqueeze(1)) + pe_big.to(dtype=x_pe16.dtype)
    assert torch.isinf(ref_t0).all() and torch.isinf(out_pe_mix[:, :1]).all()

    # ConvNeXt: zero-extent stats == 0, `INT32_MAX` FakeTensor `z_saved`, `N*H*W % 16`, & mixed FP64 error
    cx_m = vm.ConvNeXtBlock2D(32, expand=2)
    _, _, _, m_emp, r_emp = p5b._convnext_block2d_fwd_op(
        torch.empty((2, 32, 0, 3)), cx_m.dwconv.weight, cx_m.norm.weight, cx_m.norm.bias,
        cx_m.pw1.weight, cx_m.pw2.weight, cx_m.norm.num_groups, cx_m.norm.eps, 1, 0, False,
    )
    assert float(m_emp.abs().max().item()) == 0.0 and float(r_emp.abs().max().item()) == 0.0
    if p5b._HAS_TRITON:
        with FakeTensorMode():
            xf_huge = torch.empty((1, 32, 8192, 8192), device="cuda", dtype=torch.bfloat16)
            dwf = torch.empty((32, 1, 3, 3), device="cuda", dtype=torch.bfloat16)
            gwf = torch.empty((32,), device="cuda", dtype=torch.float32)
            p1f = torch.empty((16, 32, 1, 1), device="cuda", dtype=torch.bfloat16)
            p2f = torch.empty((32, 16, 1, 1), device="cuda", dtype=torch.bfloat16)
            _, _, zf_huge, _, _ = p5b._convnext_block2d_fwd_op(
                xf_huge, dwf, gwf, gwf, p1f, p2f, 8, 1e-5, 1, 1, True
            )
            assert zf_huge.shape == (67108864, 16)
            xf_1x1 = torch.empty((16, 32, 1, 1), device="cuda", dtype=torch.bfloat16)
            assert p5b._convnext_uses_triton_pw(xf_1x1, dwf, gwf, gwf, p1f, p2f, 16, 32, 1, 1, 16, torch.bfloat16) is True

    with pytest.raises(RuntimeError):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            _ = fused_convnext_block2d(
                torch.randn((1, 32, 4, 4), dtype=torch.float32),
                cx_m.dwconv.weight.double(),
                cx_m.norm.weight, cx_m.norm.bias, cx_m.pw1.weight, cx_m.pw2.weight,
                num_groups=cx_m.norm.num_groups, eps=cx_m.norm.eps,
            )

    # `pw1x1` bwd `r_dtype` cast (`dy=65536` FP32 -> `r_dtype=FP16` -> `inf`)
    h_pw = torch.ones((1, 4, 1, 1), dtype=torch.bfloat16, requires_grad=True)
    r_pw = torch.zeros((1, 4, 1, 1), dtype=torch.float16, requires_grad=True)
    w_pw = torch.ones((4, 4, 1, 1), dtype=torch.bfloat16, requires_grad=True)
    y_pw = p5b._pw1x1_conv_resid_add_fwd_op(h_pw, r_pw, w_pw, 1, 0, False)
    y_pw.backward(torch.full_like(y_pw, 65536.0))
    assert h_pw.grad is not None and torch.isinf(h_pw.grad).all()

    # Sobel: `inference_mode` weight mutation after fwd + `create_graph=True`
    with torch.inference_mode():
        w3_mut = torch.full((4, 4, 3, 3), 2.0, dtype=torch.float32)
        w1_mut = torch.zeros((1, 4, 1, 1), dtype=torch.float32)
    f2_m = torch.ones((1, 4, 1, 1), dtype=torch.float32, requires_grad=True)
    ha_m, _ = p5b._sobel_shared_f2_conv_fwd_op(f2_m, w3_mut, w1_mut, None, 0)
    with torch.inference_mode():
        w3_mut.mul_(2.0)  # Mutates storage to 4.0 after forward!
    ha_m.sum().backward()
    assert f2_m.grad is not None and torch.allclose(f2_m.grad, torch.full_like(f2_m, 8.0))  # 4 out_ch * 2.0 = 8.0 (NOT 16.0!)

    f2_cg = torch.randn((1, 4, 3, 3), dtype=torch.float32, requires_grad=True)
    w3_cg = torch.randn((4, 4, 3, 3), dtype=torch.float32, requires_grad=True)
    w1_cg = torch.randn((1, 4, 1, 1), dtype=torch.float32, requires_grad=True)
    ha_cg, lg_cg = p5b._sobel_shared_f2_conv_fwd_op(f2_cg, w3_cg, w1_cg, None, 0)
    (gf2_cg,) = torch.autograd.grad(ha_cg.sum() + lg_cg.sum(), f2_cg, create_graph=True)
    assert gf2_cg.requires_grad

    # 7. `#1837-4a..e`: Lifecycle rollback, shallow snap, replicas, `deepcopy(m.forward)`, replaced child, GC lock
    qdas_op = nv4m._nvfp4_quant_dual_auto_sr_v1
    if hasattr(qdas_op, "_backend_fns") and None in qdas_op._backend_fns:
        orig_bfn = qdas_op._backend_fns[None]
        m_rb = sm.RMSNorm(8)
        patch_fused_resid_add_and_memset_sm103(m_rb)
        foreign_bfn = lambda *a, **kw: orig_bfn(*a, **kw)
        qdas_op._backend_fns[None] = foreign_bfn
        try:
            with pytest.raises(RuntimeError, match="Cannot unpatch"):
                patch_fused_resid_add_and_memset_sm103(m_rb)
            assert qdas_op._backend_fns[None] is foreign_bfn, "Rejected re-patch clobbered foreign backend!"
        finally:
            qdas_op._backend_fns[None] = p5b._GLOBAL_BACKEND_FN_INSTALLED[id(qdas_op)]
            unpatch_fused_resid_add_and_memset_sm103(m_rb)
            assert qdas_op._backend_fns[None] is orig_bfn

        # `#1837-4d(ii)`: Non-strict GC cleanup after foreign backend overwrite cleans stale records
        m_gc = sm.RMSNorm(8)
        patch_fused_resid_add_and_memset_sm103(m_gc)
        qdas_op._backend_fns[None] = foreign_bfn
        del m_gc
        gc.collect()
        assert qdas_op._backend_fns[None] is foreign_bfn
        qdas_op._backend_fns[None] = orig_bfn
        m_next = sm.RMSNorm(8)
        patch_fused_resid_add_and_memset_sm103(m_next)
        unpatch_fused_resid_add_and_memset_sm103(m_next)
        assert qdas_op._backend_fns[None] is orig_bfn

    # `#1837-4b`: Failed root B patch sharing `RMSNorm` with root A must not corrupt `unpatch(rA)`
    sh_rn = sm.RMSNorm(8)
    rA2 = _WrapChild(sh_rn)
    rB2 = _WrapChild(sh_rn)
    patch_fused_resid_add_and_memset_sm103(rA2)
    orig_reg_own = p5b._register_root_ownership_locked

    def _boom_reg(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("boom root B")

    p5b._register_root_ownership_locked = _boom_reg  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="boom root B"):
            patch_fused_resid_add_and_memset_sm103(rB2)
    finally:
        p5b._register_root_ownership_locked = orig_reg_own  # type: ignore[assignment]
    unpatch_fused_resid_add_and_memset_sm103(rA2)

    # `#1837-4c(i, ii, iii)` & `#1837-4d(i)` & `#1837-4e`
    orig_seq = nn.Sequential(vm.ConvNeXtBlock2D(8, expand=2))
    patch_fused_resid_add_and_memset_sm103(orig_seq)
    rep_ind = orig_seq._replicate_for_data_parallel()
    patch_fused_resid_add_and_memset_sm103(rep_ind)
    rep1_ch = orig_seq._replicate_for_data_parallel()
    rep2_ch = rep1_ch._replicate_for_data_parallel()
    del rep1_ch
    gc.collect()
    det_fwd = copy.deepcopy(orig_seq.forward)
    assert det_fwd(torch.randn((1, 8, 4, 4))).shape == (1, 8, 4, 4)
    unpatch_fused_resid_add_and_memset_sm103(orig_seq)
    assert getattr(rep_ind, "_gb300_5b_patched", False) is True
    assert "_gb300_5b_orig_methods" in rep_ind[0].__dict__
    assert "_gb300_5b_patched" not in rep2_ch.__dict__
    unpatch_fused_resid_add_and_memset_sm103(rep_ind)

    # Replaced child before `unpatch(par)`
    par_mod = nn.Sequential(sm.RMSNorm(8))
    old_rn = par_mod[0]
    patch_fused_resid_add_and_memset_sm103(par_mod)
    par_mod[0] = nn.Identity()
    unpatch_fused_resid_add_and_memset_sm103(par_mod)
    assert "_gb300_5b_orig_methods" not in old_rn.__dict__
    assert id(old_rn) not in p5b._SUBMODULE_OWNERS

    # Reentrant `_cleanup_dead_root_id` while holding `_GLOBAL_LOCK` (`0` deadlock)
    with p5b._GLOBAL_LOCK:
        p5b._cleanup_dead_root_id(999999999, [])
        p5b._drain_dead_roots_locked()

    # 8. `#1837-5b(i)` (`2x` foreign `fused_add_cat_prefix`) & `#1837-5c` (`MFBank` FakeTensor/AMP) & `#1837-6a,b,c`
    orig_facp_fn = nv4q.fused_add_cat_prefix
    nv4q.fused_add_cat_prefix = lambda regs, xt, rt: 2.0 * orig_facp_fn(regs, xt, rt)  # type: ignore[assignment]
    m_f = sm.RMSNorm(8)
    try:
        patch_fused_resid_add_and_memset_sm103(m_f)
        try:
            rg = torch.ones((1, 2, 8), dtype=torch.float32, requires_grad=True)
            xt = torch.ones((1, 4, 8), dtype=torch.float32, requires_grad=True)
            rt = torch.ones((1, 4, 8), dtype=torch.float32, requires_grad=True)
            with p5b.patched_execution_scope():
                yf = nv4q.fused_add_cat_prefix(rg, xt, rt)
            yf.sum().backward()
            assert rg.grad is not None and float(rg.grad[0, 0, 0].item()) == 2.0
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m_f)
    finally:
        nv4q.fused_add_cat_prefix = orig_facp_fn  # type: ignore[assignment]

    if p5b._HAS_TRITON and hasattr(ck, "_MFBankFlashQ2Fn") and hasattr(ck, "_mf_bank_flash_q2_fwd_v1_op"):
        m_mf = sm.RMSNorm(8)
        patch_fused_resid_add_and_memset_sm103(m_mf)
        try:
            with FakeTensorMode(), p5b.patched_execution_scope():
                phi = torch.randn((1, 2, 16, 32), device="cuda", dtype=torch.float32, requires_grad=True)
                mm = torch.randn((1, 2, 16, 2), device="cuda", dtype=torch.float32)
                tp = torch.zeros((1, 2), device="cuda", dtype=torch.int64)
                wp = torch.ones((1, 2), device="cuda", dtype=torch.float32)
                sc = torch.ones((1,), device="cuda", dtype=torch.float32, requires_grad=True)
                zd = torch.zeros((1,), device="cuda", dtype=torch.float32, requires_grad=True)
                outs_mf = ck._MFBankFlashQ2Fn.apply(phi, mm, tp, tp, wp, wp, sc, zd, 0.5)
                assert outs_mf[6].requires_grad is False
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs_mf_ac = ck._MFBankFlashQ2Fn.apply(phi, mm, tp, tp, wp, wp, sc, zd, 0.5)
                assert outs_mf_ac[2].dtype == torch.float32
        finally:
            unpatch_fused_resid_add_and_memset_sm103(m_mf)

    # `PromptPatchEmbed`: `Sequential(prompt_proj)`, `8x8`+`10x10` `dual_max=True` NHWC, & subclass `_patch_conv2d_linear`
    pe_seq = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    pe_seq.prompt_proj = nn.Sequential(nn.Upsample(size=(8, 8)), pe_seq.prompt_proj)  # type: ignore[assignment]
    patch_fused_resid_add_and_memset_sm103(pe_seq)
    try:
        assert pe_seq(torch.randn((1, 2, 3, 8, 8)), torch.zeros((1, 1, 2, 2))).shape == (1, 2, 2, 2, 16)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(pe_seq)

    pe_dm = vm.PromptPatchEmbed(d_model=16, patch_size=4, dual_max=True)
    for _m_pe in pe_dm.modules():
        if isinstance(_m_pe, nn.Conv2d):
            _m_pe.to(memory_format=torch.channels_last)
    nn.init.normal_(pe_dm.prompt_proj.weight, std=0.5)
    assert pe_dm.prompt_max_proj is not None
    nn.init.constant_(pe_dm.prompt_max_proj.weight, 10.0)
    fr_dm = torch.randn((1, 2, 3, 8, 8))
    pm_dm = torch.zeros((1, 1, 10, 10))
    pm_dm[:, :, 4, 4] = 1.0  # Inside `5x5` pool of `(0,0)` ONLY if pooling `5x5`, vs `(1,1)` under `4x4` pool!
    ref_dm = pe_dm(fr_dm, pm_dm)
    patch_fused_resid_add_and_memset_sm103(pe_dm)
    try:
        pat_dm = pe_dm(fr_dm, pm_dm)
        torch.testing.assert_close(pat_dm, ref_dm, atol=1e-6, rtol=1e-6)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(pe_dm)

    if hasattr(vm.PromptPatchEmbed, "_patch_conv2d_linear"):
        class _CustomPatchLinPE(vm.PromptPatchEmbed):
            @staticmethod
            def _patch_conv2d_linear(conv: nn.Conv2d, x_4d: torch.Tensor, p: int) -> torch.Tensor:
                return vm.PromptPatchEmbed._patch_conv2d_linear(conv, x_4d, p) + 10.0

        pe_sub = _CustomPatchLinPE(d_model=16, patch_size=4)
        ref_sub = pe_sub(fr_dm, torch.zeros((1, 1, 8, 8)))
        patch_fused_resid_add_and_memset_sm103(pe_sub, FusedResidMemsetConfig(override_foreign_forwards=True))
        try:
            pat_sub = pe_sub(fr_dm, torch.zeros((1, 1, 8, 8)))
            torch.testing.assert_close(pat_sub, ref_sub, atol=1e-6, rtol=1e-6)
        finally:
            unpatch_fused_resid_add_and_memset_sm103(pe_sub)

    # `HighResBoundaryStem` broadcast `8x8` frame + `4x4` prompt & `Sobel` `padding_mode='reflect'`
    st_bc = vm.HighResBoundaryStem(c2=16, c4=32)
    fr_bc = torch.randn((1, 2, 3, 8, 8))
    pm_bc = torch.ones((1, 1, 4, 4))
    ref_f2_bc, ref_f4_bc = st_bc(fr_bc, pm_bc)
    patch_fused_resid_add_and_memset_sm103(st_bc)
    try:
        pat_f2_bc, pat_f4_bc = st_bc(fr_bc, pm_bc)
        torch.testing.assert_close(pat_f2_bc, ref_f2_bc, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(pat_f4_bc, ref_f4_bc, atol=1e-6, rtol=1e-6)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(st_bc)

    sb_rf = vm.SobelBoundaryConvexUpsample2x(16, fast_v2=True)
    sb_rf.weight_net.conv_a = nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False, padding_mode="reflect")
    f2_rf = torch.randn((2, 16, 4, 4))
    fr_rf = torch.randn((2, 3, 8, 8))
    ref_sb_rf = sb_rf(f2_rf, (8, 8), fr_rf)
    patch_fused_resid_add_and_memset_sm103(sb_rf)
    try:
        pat_sb_rf = sb_rf(f2_rf, (8, 8), fr_rf)
        for r_t, p_t in zip(ref_sb_rf if isinstance(ref_sb_rf, tuple) else (ref_sb_rf,), pat_sb_rf if isinstance(pat_sb_rf, tuple) else (pat_sb_rf,)):
            if isinstance(r_t, torch.Tensor):
                torch.testing.assert_close(p_t, r_t, atol=0.0, rtol=0.0)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(sb_rf)

    # `#1837-6c`: CUDA FakeTensor passed OUTSIDE `FakeTensorMode` must NOT touch real CUDA in `_reset_slab_for_root_call`
    if p5b._HAS_TRITON:
        with FakeTensorMode():
            fake_cuda_t = torch.empty((1, 4), device="cuda", dtype=torch.float32)
        dummy_r = nn.Identity()
        orig_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
        try:
            p5b._reset_slab_for_root_call(dummy_r, (fake_cuda_t,), {})
        finally:
            torch.cuda.is_available = orig_avail  # type: ignore[assignment]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v4_audit_closures_gpu() -> None:
    """Live GB300 (`sm_103`) GPU regression suite for `#1832`, `#1834`, and `#1837`."""
    from second_opt.vos import gdn2, nvfp4_qkv as nv4q

    dev = torch.device("cuda")
    torch.manual_seed(1837)

    # 1. `#1832-1` + `#1837-1a`: Patched `FrameChunkGatedDeltaNet2` with FP32 `x_flat` under BF16 CUDA autocast
    blk_g = vm.VOSHybridBlock(128, 256, "G", (2, 4, 4), head_dim=64).to(dev)
    nn.init.normal_(blk_g.mixer.salience_proj.weight, std=0.2)
    x_fp32 = torch.randn((1, 36, 128), device=dev, dtype=torch.float32, requires_grad=True)
    x_fp32_opt = x_fp32.detach().clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = blk_g.mixer(x_fp32, grid_thw=(2, 4, 4), n_prefix_tokens=4)
        s_ref = getattr(blk_g.mixer, "_last_salience", None)
        loss_ref = y_ref.float().sum() + (10.0 * s_ref.float().sum() if s_ref is not None else 0.0)
    loss_ref.backward()
    g_x_ref = x_fp32.grad.detach().clone()
    g_sw_ref = blk_g.mixer.salience_proj.weight.grad.detach().clone()
    blk_g.zero_grad(set_to_none=True)

    patch_fused_resid_add_and_memset_sm103(blk_g)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_opt = blk_g.mixer(x_fp32_opt, grid_thw=(2, 4, 4), n_prefix_tokens=4)
            s_opt = getattr(blk_g.mixer, "_last_salience", None)
            loss_opt = y_opt.float().sum() + (10.0 * s_opt.float().sum() if s_opt is not None else 0.0)
        loss_opt.backward()
        assert x_fp32_opt.grad is not None and blk_g.mixer.salience_proj.weight.grad is not None
        torch.testing.assert_close(x_fp32_opt.grad, g_x_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(blk_g.mixer.salience_proj.weight.grad, g_sw_ref, atol=2e-2, rtol=2e-2)

        # 2. `#1837-1d`: `S14` `residual=None` preserves `autograd.grad(q.sum(), x_sum)`, non-contig strides, & `_neg_view`
        x_nc_base = torch.randn((1, 256, 36), device=dev, dtype=torch.bfloat16).transpose(1, 2)
        assert not x_nc_base.is_contiguous()
        x_nc = x_nc_base.detach().requires_grad_(True)
        nw = torch.ones((256,), device=dev, dtype=torch.float32, requires_grad=True)
        wq = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        wk = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with p5b.patched_execution_scope():
            xs_sh, _, q_sh, _, _ = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(x_nc, None, nw, wq, wq, wq)
            assert xs_sh is x_nc and xs_sh.stride() == x_nc.stride()
            g_q_wrt_xs = torch.autograd.grad(q_sh.float().sum(), xs_sh, retain_graph=True)[0]
            assert g_q_wrt_xs is not None and float(g_q_wrt_xs.abs().max().item()) > 0.0

            xs_as, q_as, _, _ = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                x_nc, None, nw, wq, wk, wk, thw=(2, 4, 4), n_prefix_tokens=4, stride=2
            )
            assert xs_as is x_nc and xs_as.stride() == x_nc.stride()
            g_qa_wrt_xs = torch.autograd.grad(q_as.float().sum(), xs_as, retain_graph=True)[0]
            assert g_qa_wrt_xs is not None

            # `_neg_view` input parity
            x_pos = torch.randn((1, 36, 256), device=dev, dtype=torch.bfloat16)
            x_neg_v = torch.ops.aten._neg_view.default(x_pos).requires_grad_(True)
            x_neg_c = (-x_pos).detach().requires_grad_(True)
            _, _, q_nv, _, _ = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(x_neg_v, None, nw, wq, wq, wq)
            _, _, q_nc2, _, _ = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8(x_neg_c, None, nw, wq, wq, wq)
            torch.testing.assert_close(q_nv, q_nc2, atol=0.0, rtol=0.0)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(blk_g)

    # 3. `#1837-3d(iv)`: CUDA BF16 autocast preserves FP32 `x` precision entering `dw3x3` in `ConvNeXtBlock2D`
    cx_gpu = vm.ConvNeXtBlock2D(32, expand=2).to(dev, memory_format=torch.channels_last)
    x_cx32 = (
        torch.full((2, 32, 8, 8), 1.0, device=dev, dtype=torch.float32)
        + 1e-4 * torch.randn((2, 32, 8, 8), device=dev, dtype=torch.float32)
    ).to(memory_format=torch.channels_last).requires_grad_(True)
    x_cx32_opt = x_cx32.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_cx_ref = cx_gpu(x_cx32)
    y_cx_ref.float().sum().backward()
    g_cx_ref = x_cx32.grad.detach().clone()
    cx_gpu.zero_grad(set_to_none=True)

    patch_fused_resid_add_and_memset_sm103(cx_gpu)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_cx_opt = cx_gpu(x_cx32_opt)
        y_cx_opt.float().sum().backward()
        torch.testing.assert_close(y_cx_opt, y_cx_ref, atol=1e-3, rtol=1e-3)
        assert x_cx32_opt.grad is not None
        assert float(F.cosine_similarity(x_cx32_opt.grad.flatten(), g_cx_ref.flatten(), dim=0).item()) > 0.9999
        torch.testing.assert_close(x_cx32_opt.grad, g_cx_ref, atol=1e-2, rtol=5e-2)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(cx_gpu)


# =============================================================================
# Pass-5 Regression Suite (`#1866` & `#1868` — CPU + FakeTensor + Live GB300 GPU)
# =============================================================================


def _replicate_module_tree_cpu(root: nn.Module) -> nn.Module:
    """Replicate a module tree on CPU matching `torch.nn.parallel.replicate` (`_modules`, `_parameters`, `_buffers`)."""
    memo: dict[int, nn.Module] = {}

    def _rep(m: nn.Module) -> nn.Module:
        if id(m) in memo:
            return memo[id(m)]
        r = m._replicate_for_data_parallel()
        memo[id(m)] = r
        r._parameters = dict(m._parameters)
        r._buffers = dict(m._buffers)
        r._modules = {k: (_rep(v) if v is not None else None) for k, v in m._modules.items()}
        return r

    return _rep(root)


class _V5WrapSub(nn.Module):
    def __init__(self, child: nn.Module) -> None:
        super().__init__()
        self.child = child

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.child(*args, **kwargs)


def test_v5_audit_closures_cpu() -> None:
    """Comprehensive CPU / FakeTensor / Dynamo / opcheck regression suite for `#1866` & `#1868`."""
    from collections import deque
    import gc
    import pickle
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos import (
        fused_gn_gelu as fgn,
        gdn2,
        hyena_nd,
        nvfp4_mlp as nv4m,
        nvfp4_qkv as nv4q,
    )

    _WrapSub = _V5WrapSub

    # 1. `#1866-1`: All 5 zero-memset custom ops pass `opcheck(test_aot_dispatch_static)` & `torch.compile(aot_eager)` on CPU
    opcheck_utils = (
        "test_schema",
        "test_autograd_registration",
        "test_faketensor",
        "test_aot_dispatch_static",
    )
    xh = torch.randn((1, 4, 2, 6, 6), dtype=torch.float32, requires_grad=True)
    kh = torch.randn((1, 4, 12, 12), dtype=torch.float32, requires_grad=True)
    sh = torch.randn((4,), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(p5b._hyena_fftconv2d_zero_memset_fwd_op, (xh, kh, sh, 6, 6, True), test_utils=opcheck_utils)

    xg4 = torch.randn((2, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    bg4 = torch.randn((2, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    up4 = torch.randn((2, 32, 2, 2), dtype=torch.float32, requires_grad=True)
    dw4 = torch.randn((8, 1, 3, 3), dtype=torch.float32, requires_grad=True)
    gw4 = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    gb4 = torch.randn((8,), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(p5b._fgn_gn_gelu_zm_fwd, (xg4, gw4, gb4, 4, 1e-5, 1, 0, False), test_utils=opcheck_utils)
    torch.library.opcheck(p5b._fgn_ps2_add_gn_gelu_zm_fwd, (up4, xg4, gw4, gb4, 4, 1e-5, 1, 0, False), test_utils=opcheck_utils)
    torch.library.opcheck(p5b._fgn_add_gn_gelu_zm_fwd, (xg4, bg4, gw4, gb4, 4, 1e-5, 1, 0, False), test_utils=opcheck_utils)
    torch.library.opcheck(p5b._fgn_dw3x3_gn_zm_fwd, (xg4, dw4, gw4, gb4, 4, 1e-5, 0, False), test_utils=opcheck_utils)

    def _comp_hyena(x_in: torch.Tensor, k_in: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
        return p5b._hyena_fftconv2d_zero_memset_fwd_op(x_in, k_in, s_in, 6, 6, False)[0]

    xh_c = xh.detach().clone().requires_grad_(True)
    kh_c = kh.detach().clone().requires_grad_(True)
    sh_c = sh.detach().clone().requires_grad_(True)
    yh_ref = _comp_hyena(xh, kh, sh)
    yh_ref.pow(2).sum().backward()
    yh_cmp = torch.compile(_comp_hyena, backend="aot_eager", fullgraph=True)(xh_c, kh_c, sh_c)
    yh_cmp.pow(2).sum().backward()
    torch.testing.assert_close(yh_cmp, yh_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xh_c.grad, xh.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(kh_c.grad, kh.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sh_c.grad, sh.grad, atol=1e-5, rtol=1e-5)

    # `#1868-2b`: Hyena CPU `save_cache=True` returns real non-zero spectral caches (both generic `H=6` & fast `H=32` layouts)
    hy_outs = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh.detach(), kh.detach(), sh.detach(), 6, 6, True)
    nonempty_h6 = [t for t in hy_outs[1:] if t.numel() > 0]
    assert len(nonempty_h6) >= 2 and all(float(t.norm().item()) > 0.0 for t in nonempty_h6)
    xh32 = torch.randn((1, 2, 1, 32, 32), dtype=torch.float32)
    kh32 = torch.randn((1, 2, 64, 64), dtype=torch.float32)
    sh32 = torch.randn((2,), dtype=torch.float32)
    hy_outs32 = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh32, kh32, sh32, 32, 32, True)
    nonempty_h32 = [t for t in hy_outs32[1:] if t.numel() > 0]
    assert len(nonempty_h32) == 8 and all(float(t.norm().item()) > 0.0 for t in nonempty_h32)

    # 2. `#1866-2a,b`, `#1866-3`, `#1866-P2-2`: Multi-root shared child across `deepcopy`, `pickle`, DP replicas, & direct sub root
    shared_pe = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    r_on = _WrapSub(shared_pe)
    r_off = _WrapSub(shared_pe)
    patch_fused_resid_add_and_memset_sm103(r_on, FusedResidMemsetConfig(enable_stem_patch_slice_add=True))
    patch_fused_resid_add_and_memset_sm103(r_off, FusedResidMemsetConfig(enable_stem_patch_slice_add=False))
    try:
        fr = torch.randn((1, 2, 3, 8, 8))
        pm = torch.zeros((1, 1, 8, 8))
        for clone_fn in (copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))):
            r_on_c, r_off_c = clone_fn((r_on, r_off))
            try:
                calls_c: list[str] = []
                orig_pe_add = p5b.patch_embed_frame_add
                p5b.patch_embed_frame_add = lambda *a, **kw: (calls_c.append("fused"), orig_pe_add(*a, **kw))[1]
                try:
                    _ = r_off_c(fr, pm)
                    assert calls_c == []
                    _ = r_on_c(fr, pm)
                    assert calls_c == ["fused"]
                finally:
                    p5b.patch_embed_frame_add = orig_pe_add
            finally:
                unpatch_fused_resid_add_and_memset_sm103(r_on_c)
                unpatch_fused_resid_add_and_memset_sm103(r_off_c)

        rep_off = _replicate_module_tree_cpu(r_off)
        calls_dp: list[str] = []
        orig_pe_add2 = p5b.patch_embed_frame_add
        p5b.patch_embed_frame_add = lambda *a, **kw: (calls_dp.append("fused"), orig_pe_add2(*a, **kw))[1]
        try:
            _ = rep_off(fr, pm)
            assert calls_dp == []
        finally:
            p5b.patch_embed_frame_add = orig_pe_add2
    finally:
        unpatch_fused_resid_add_and_memset_sm103(r_on)
        unpatch_fused_resid_add_and_memset_sm103(r_off)

    # `#1866-3`: Direct root-patching of a shared submodule with `enable_stem_patch_slice_add=False`
    sub_pe = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    r_parent_on = _WrapSub(sub_pe)
    patch_fused_resid_add_and_memset_sm103(r_parent_on, FusedResidMemsetConfig(enable_stem_patch_slice_add=True))
    patch_fused_resid_add_and_memset_sm103(sub_pe, FusedResidMemsetConfig(enable_stem_patch_slice_add=False))
    try:
        calls_dir: list[str] = []
        orig_pe_add3 = p5b.patch_embed_frame_add
        p5b.patch_embed_frame_add = lambda *a, **kw: (calls_dir.append("fused"), orig_pe_add3(*a, **kw))[1]
        try:
            _ = sub_pe(torch.randn((1, 2, 3, 8, 8)), torch.zeros((1, 1, 8, 8)))
            assert calls_dir == []
            _ = r_parent_on(torch.randn((1, 2, 3, 8, 8)), torch.zeros((1, 1, 8, 8)))
            assert calls_dir == ["fused"]
        finally:
            p5b.patch_embed_frame_add = orig_pe_add3
    finally:
        unpatch_fused_resid_add_and_memset_sm103(sub_pe)
        unpatch_fused_resid_add_and_memset_sm103(r_parent_on)

    # `#1866-P2-2`: `unpatch(rA)` cleans `repA.child`, `_ReplicaLazyTracker` detach cleanup, & re-patched replica independence
    sh_pe2 = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    rA_s = _WrapSub(sh_pe2)
    rB_s = _WrapSub(sh_pe2)
    patch_fused_resid_add_and_memset_sm103(rA_s)
    patch_fused_resid_add_and_memset_sm103(rB_s)
    try:
        repA_s = _replicate_module_tree_cpu(rA_s)
        unpatch_fused_resid_add_and_memset_sm103(rA_s)
        assert "_gb300_5b_patched" not in repA_s.__dict__
        assert "_gb300_5b_orig_methods" not in repA_s.child.__dict__
    finally:
        if getattr(rA_s, "_gb300_5b_patched", False):
            unpatch_fused_resid_add_and_memset_sm103(rA_s)
        unpatch_fused_resid_add_and_memset_sm103(rB_s)

    m_rep_src = _WrapSub(sm.RMSNorm(8))
    patch_fused_resid_add_and_memset_sm103(m_rep_src)
    rep1_ind = _replicate_module_tree_cpu(m_rep_src)
    patch_fused_resid_add_and_memset_sm103(rep1_ind)
    rep2_ind = _replicate_module_tree_cpu(rep1_ind)
    unpatch_fused_resid_add_and_memset_sm103(m_rep_src)
    assert getattr(rep1_ind, "_gb300_5b_patched", False) is True
    assert "_gb300_5b_patched" in rep2_ind.__dict__
    unpatch_fused_resid_add_and_memset_sm103(rep1_ind)
    assert "_gb300_5b_patched" not in rep2_ind.__dict__

    # 3. `#1866-P2-1` + `#1868-4b`: Zero ref-cycle on `pickle.loads(pickle.dumps(m))` AND standalone `m.forward` survives GC!
    m_pk = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_pk)
    try:
        m_unpk = pickle.loads(pickle.dumps(m_pk))
        assert m_unpk.__dict__["forward"]._strong_mod is None
        unpatch_fused_resid_add_and_memset_sm103(m_unpk)
        wref_unpk = p5b.weakref.ref(m_unpk)
        gc_was_on = gc.isenabled()
        gc.disable()
        try:
            del m_unpk
            assert wref_unpk() is None, "Unpickled module had a reference cycle!"
        finally:
            if gc_was_on:
                gc.enable()

        standalone_fwd = pickle.loads(pickle.dumps(m_pk.forward))
        gc.collect()
        assert standalone_fwd(torch.ones((2, 8))).shape == (2, 8)
        del standalone_fwd
        gc.collect()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_pk)

    # 4. `#1866-4` + `#1868-5c,d`: Failed re-patch preserves `hyena_active` box, foreign global, & Toeplitz `_toep_orig_v1`
    assert isinstance(p5b._DEAD_ROOT_QUEUE, deque)
    m_hy = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_hy)
    try:
        hy_key = (hyena_nd, "_hyena_fftconv2d_v1_fwd_op")
        orig_box = p5b._GLOBAL_DISARMERS[hy_key]
        orig_reg = p5b._register_root_ownership_locked

        def _boom_reg(*a: Any, **kw: Any):
            raise RuntimeError("simulated registration failure")

        p5b._register_root_ownership_locked = _boom_reg  # type: ignore[assignment]
        try:
            with pytest.raises(RuntimeError, match="simulated registration failure"):
                patch_fused_resid_add_and_memset_sm103(m_hy)
        finally:
            p5b._register_root_ownership_locked = orig_reg  # type: ignore[assignment]
        assert p5b._GLOBAL_DISARMERS[hy_key] is orig_box and orig_box == [True]

        # `#1868-5d(i)`: Foreign global installed before preflight is NOT overwritten on rollback
        orig_chk = p5b._check_globals_can_restore
        saved_s14_inst = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8
        foreign_s14 = lambda *a, **kw: ("foreign",)

        def _inject_foreign_and_check(feats: set[str]) -> None:
            nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 = foreign_s14  # type: ignore[assignment]
            orig_chk(feats)

        p5b._check_globals_can_restore = _inject_foreign_and_check  # type: ignore[assignment]
        try:
            with pytest.raises(RuntimeError, match="Cannot unpatch"):
                patch_fused_resid_add_and_memset_sm103(m_hy)
            assert nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 is foreign_s14
        finally:
            p5b._check_globals_can_restore = orig_chk  # type: ignore[assignment]
            nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 = saved_s14_inst
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_hy)

    # `#1868-5d(ii)`: Stacked real Toeplitz above 5b survives failed re-patch + subsequent strict `unpatch`
    _toep_pair: tuple[Any, Any] | None = None
    for _toep_mod_path in (
        "gb300_speedup_lab.loss_corr.hyena_tc_fft64_shortconv_sm103",
        "second_opt.vos.sm103_speedups.hyena_tc_fft64_shortconv_sm103",
    ):
        try:
            _tm = __import__(_toep_mod_path, fromlist=["patch_hyena_toeplitz_fftconv", "unpatch_hyena_toeplitz_fftconv"])
            _toep_pair = (_tm.patch_hyena_toeplitz_fftconv, _tm.unpatch_hyena_toeplitz_fftconv)
            break
        except ImportError:
            continue

    if _toep_pair is not None:
        patch_hyena_toeplitz_fftconv, unpatch_hyena_toeplitz_fftconv = _toep_pair
        m_tp = sm.RMSNorm(8)
        patch_fused_resid_add_and_memset_sm103(m_tp)
        patch_hyena_toeplitz_fftconv()
        try:
            orig_reg2 = p5b._register_root_ownership_locked
            p5b._register_root_ownership_locked = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom_toep"))  # type: ignore[assignment]
            try:
                with pytest.raises(RuntimeError, match="boom_toep"):
                    patch_fused_resid_add_and_memset_sm103(m_tp)
            finally:
                p5b._register_root_ownership_locked = orig_reg2  # type: ignore[assignment]
            unpatch_fused_resid_add_and_memset_sm103(m_tp)
        finally:
            if getattr(m_tp, "_gb300_5b_patched", False):
                unpatch_fused_resid_add_and_memset_sm103(m_tp)
            unpatch_hyena_toeplitz_fftconv()

    # Direct journal unit test for `("toep", ...)` rollback on all trees (even trees without Toeplitz file)
    class _DummyToepHolder:
        _toep_orig_v1: Any = "wrapped_5b"

    _dh = _DummyToepHolder()
    _dh._toep_orig_v1 = "stock_v1"
    p5b._replay_tx_journal_rollback_locked([("toep", _dh, "wrapped_5b", "stock_v1")])
    assert _dh._toep_orig_v1 == "wrapped_5b"

    # 5. `#1868-1`, `#1868-2a,c`, `#1868-3a,b,c`, `#1868-4a,c,d`, `#1868-5a,b`, `#1868-P2-1,2,3`
    qdas = nv4m._nvfp4_quant_dual_auto_sr_v1
    if hasattr(qdas, "_backend_fns") and None in qdas._backend_fns:
        assert p5b._is_stock_custom_op_backend(qdas._backend_fns[None], getattr(qdas, "_init_fn", None)) is True
        assert p5b._is_stock_custom_op_backend(lambda *a, **k: None, getattr(qdas, "_init_fn", None)) is False

    # `#1868-2a`: `FakeTensor(device="cuda:1")` device-guard safety on CPU-only host
    if p5b._HAS_TRITON:
        class _DummyCtx:
            def __init__(self) -> None:
                self.saved_tensors: tuple[Any, ...] = ()
                self.needs_input_grad = (True, True, True, True, False, False, False, False, False)

            def save_for_backward(self, *ts: Any) -> None:
                self.saved_tensors = ts

            def mark_non_differentiable(self, *ts: Any) -> None:
                pass

            def set_materialize_grads(self, flag: bool) -> None:
                pass

        # Note (`#1891`): When `torch.cuda.is_available()` is True with `device_count() <= 1` (`CUDA_VISIBLE_DEVICES=1`),
        # PyTorch's `FakeTensorMode` itself invokes `CUDAGuard(1)` (`invalid device ordinal`) on `"cuda:1"`; test
        # `"cuda:1"` whenever `not torch.cuda.is_available()` (CPU-only host) or `device_count() > 1`, and `"cuda:0"` always!
        fdevs = (
            (("cuda:0", True),)
            if (torch.cuda.is_available() and torch.cuda.device_count() <= 1)
            else (("cuda:1", True), ("cuda:0", True))
        )
        with FakeTensorMode():
            for fdev, freq in fdevs:
                xf1 = torch.randn((1, 10, 16), device=fdev, dtype=torch.bfloat16, requires_grad=freq)
                xp1, td1 = p5b._GDN2XPoolFusedFn.apply(xf1, 2, 2, 4)
                assert xp1.device == torch.device(fdev)
                sw1 = torch.randn((4, 16), device=fdev, dtype=torch.bfloat16, requires_grad=freq)
                xp_s1, sal_s1 = p5b._GDN2XPoolAndSalienceFn.apply(xf1, sw1, None, 2, 2, 4)
                assert xp_s1.device == torch.device(fdev) and sal_s1.device == torch.device(fdev)
                sal_d1 = p5b._GDN2SalienceDeferDxFn.apply(xf1, sw1, None, td1)
                assert sal_d1.device == torch.device(fdev)
                xg_f1 = torch.randn((1, 8, 4, 4), device=fdev, dtype=torch.bfloat16, requires_grad=freq)
                gw_f1 = torch.randn((8,), device=fdev, dtype=torch.float32, requires_grad=freq)
                yg_f1, m_f1, rs_f1 = p5b._fgn_gn_gelu_zm_fwd(xg_f1, gw_f1, gw_f1, 4, 1e-5, 1, 1, False)
                ctx_g = _DummyCtx()
                p5b._fgn_gn_gelu_zm_setup(ctx_g, (xg_f1, gw_f1, gw_f1, 4, 1e-5, 1, 1, False), (yg_f1, m_f1, rs_f1))
                _ = p5b._fgn_gn_gelu_zm_bwd(ctx_g, yg_f1, None, None)
                xh_f1 = torch.randn((1, 4, 2, 6, 6), device=fdev, dtype=torch.bfloat16, requires_grad=freq)
                kh_f1 = torch.randn((1, 4, 12, 12), device=fdev, dtype=torch.float32, requires_grad=freq)
                sh_f1 = torch.randn((4,), device=fdev, dtype=torch.float32, requires_grad=freq)
                hy_f1 = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh_f1, kh_f1, sh_f1, 6, 6, True)
                ctx_h = _DummyCtx()
                p5b._hyena_fftconv2d_zero_memset_setup_ctx(ctx_h, (xh_f1, kh_f1, sh_f1, 6, 6, True), hy_f1)
                _ = p5b._hyena_fftconv2d_zero_memset_bwd(ctx_h, hy_f1[0], *(None,) * 8)

    # `#1868-2c`: Compiled empty FP64 `_PatchedGDN2XPoolProxy` preserves autograd
    m_xp_emp = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_xp_emp)
    try:
        x_emp64 = torch.empty((0, 10, 8), dtype=torch.float64, requires_grad=True)
        fn_emp = torch.compile(lambda t: gdn2._GDN2XPoolFn.apply(t, 2, 2, 4), backend="aot_eager", fullgraph=True)
        y_emp64 = fn_emp(x_emp64)
        assert y_emp64.shape == (0, 2, 8) and y_emp64.requires_grad
        y_emp64.sum().backward()
        assert x_emp64.grad is not None and x_emp64.grad.shape == (0, 10, 8)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_xp_emp)

    # `#1868-3a`: `pw1x1_conv_resid_add` FP64 residual + FP32 conv backward
    hpw = torch.randn((1, 4, 3, 3), dtype=torch.float32, requires_grad=True)
    rpw = torch.randn((1, 4, 3, 3), dtype=torch.float64, requires_grad=True)
    wpw = torch.randn((4, 4, 1, 1), dtype=torch.float32, requires_grad=True)
    ypw = p5b._pw1x1_conv_resid_add_fwd_op(hpw, rpw, wpw, 0, 3, False)
    ypw.pow(2).sum().backward()
    assert hpw.grad is not None and rpw.grad is not None and wpw.grad is not None

    # `#1868-3b` + `#1868-P2-2`: Sobel cancelling FP16 grads (`0.0`, no `NaN`) & `inference_mode` + `saved_tensors_hooks`
    f2_can = torch.ones((1, 1, 1, 1), dtype=torch.float16, requires_grad=True)
    w3_can = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
    w3_can[0, 0, 1, 1] = 65536.0
    w1_can = torch.full((1, 1, 1, 1), -65536.0, dtype=torch.float32)
    b1_ovf = torch.zeros((1,), dtype=torch.float32, requires_grad=True)
    ha_can, lg_can = p5b._sobel_shared_f2_conv_fwd_op(f2_can, w3_can, w1_can, b1_ovf, 0)
    torch.autograd.backward([ha_can, lg_can], [torch.ones_like(ha_can), torch.ones_like(lg_can)])
    assert f2_can.grad is not None and not torch.isnan(f2_can.grad).any() and float(f2_can.grad.item()) == 0.0

    with torch.inference_mode():
        w3_inf = torch.full((4, 4, 3, 3), 2.0, dtype=torch.float32)
        w1_inf = torch.zeros((1, 4, 1, 1), dtype=torch.float32)
    f2_hk = torch.ones((1, 4, 1, 1), dtype=torch.float32, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
        ha_hk, _ = p5b._dispatch_sobel_shared_f2_conv(f2_hk, w3_inf, w1_inf, None, 0)
    ha_hk.sum().backward()
    assert f2_hk.grad is not None

    # `#1868-3c`: GDN2 mixed 2nd derivatives under CPU AMP & legacy `_GDN2SalienceDeferDxFn` pruned-pool-node isolation
    xg_amp = torch.randn((1, 6, 8), dtype=torch.float32, requires_grad=True)
    wg_amp = torch.randn((4, 8), dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        xp_amp, sal_amp = p5b._GDN2XPoolAndSalienceFn.apply(xg_amp, wg_amp, None, 2, 1, 4)
    dx_amp, dw_amp = torch.autograd.grad(xp_amp.sum() + sal_amp.float().sum(), (xg_amp, wg_amp), create_graph=True)
    assert dx_amp.requires_grad and dw_amp.requires_grad
    d2_xw = torch.autograd.grad(dx_amp.sum(), wg_amp, retain_graph=True)[0]
    d2_wx = torch.autograd.grad(dw_amp.sum(), xg_amp)[0]
    assert float(d2_xw.abs().sum().item()) > 0.0 and float(d2_wx.abs().sum().item()) > 0.0

    x_leg = torch.randn((1, 4, 4), dtype=torch.float32, requires_grad=True)
    wa_leg = torch.full((2, 4), 3.0, dtype=torch.float32, requires_grad=True)
    wb_leg = torch.full((2, 4), 5.0, dtype=torch.float32, requires_grad=True)
    _, tok_a = p5b._GDN2XPoolFusedFn.apply(x_leg, 0, 1, 4)
    sal_a = p5b._GDN2SalienceDeferDxFn.apply(x_leg, wa_leg, None, tok_a)
    _ = torch.autograd.grad(sal_a.sum(), [wa_leg], retain_graph=True)
    _, tok_b = p5b._GDN2XPoolFusedFn.apply(x_leg, 0, 1, 4)
    sal_b = p5b._GDN2SalienceDeferDxFn.apply(x_leg, wb_leg, None, tok_b)
    (dx_b,) = torch.autograd.grad(sal_b.sum(), [x_leg])
    torch.testing.assert_close(dx_b, torch.full_like(x_leg, 10.0))

    # Direct CPU `_EagerRMSNormZmFn` & `_EagerAddRMSNormZmFn` `create_graph=True`
    xr_e = torch.randn((2, 4, 8), dtype=torch.float64, requires_grad=True)
    rr_e = torch.randn((2, 4, 8), dtype=torch.float64, requires_grad=True)
    wr_e = torch.randn((8,), dtype=torch.float64, requires_grad=True)
    _, yr_e = p5b._EagerAddRMSNormZmFn.apply(xr_e, rr_e, wr_e, 1e-6)
    (gxr_e,) = torch.autograd.grad(yr_e.pow(2).sum(), xr_e, create_graph=True)
    (d2wr_e,) = torch.autograd.grad(gxr_e.sum(), wr_e)
    assert float(d2wr_e.abs().sum().item()) > 0.0

    # `#1868-4a`: `_module_execution_scope` exception inside `_reset_slab_for_root_call` leaves clean TLS
    sub_tls = sm.RMSNorm(8)
    r_tls = _WrapSub(sub_tls)
    patch_fused_resid_add_and_memset_sm103(r_tls)
    orig_reset_slab = p5b._reset_slab_for_root_call
    p5b._reset_slab_for_root_call = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("slab_oom"))  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="slab_oom"):
            with p5b._module_execution_scope(sub_tls, (torch.ones((1, 8)),)):
                pass
        assert len(getattr(p5b._PATCHED_SCOPE, "cfg_stack", [])) == 0
        assert getattr(p5b._PATCHED_SCOPE, "slab_reset_depth", 0) == 0
    finally:
        p5b._reset_slab_for_root_call = orig_reset_slab  # type: ignore[assignment]
        unpatch_fused_resid_add_and_memset_sm103(r_tls)

    # `#1868-4c(i,ii)`: 2-arg foreign forward receives zero injected kwargs; `Conv2d._conv_forward` subclass override respected
    sb_for = vm.SobelBoundaryConvexUpsample2x(16)
    sb_for.forward = lambda f2_in, hw: f2_in * 3.0  # type: ignore[method-assign]
    r_sb_ov = _WrapSub(sb_for)
    r_sb_no = _WrapSub(sb_for)
    patch_fused_resid_add_and_memset_sm103(r_sb_ov, FusedResidMemsetConfig(override_foreign_forwards=True))
    patch_fused_resid_add_and_memset_sm103(r_sb_no, FusedResidMemsetConfig(override_foreign_forwards=False))
    try:
        f2_t = torch.ones((1, 16, 4, 4))
        torch.testing.assert_close(r_sb_no(f2_t, (8, 8)), f2_t * 3.0)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(r_sb_no)
        unpatch_fused_resid_add_and_memset_sm103(r_sb_ov)

    class _ScaledConv2d(nn.Conv2d):
        def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
            return super()._conv_forward(input, weight, bias) * 5.0

    assert p5b._is_vanilla_module(_ScaledConv2d(4, 4, 1), nn.Conv2d) is False

    # `#1868-5a,b` & `#1868-P2-1`: S14 foreign `*args, **kwargs` untouched; shared child foreign `forward` never erased; PTXAS parser
    orig_asym_fn = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8
    seen_kw: dict[str, Any] = {}

    def _foreign_asym(*args: Any, **kwargs: Any):
        seen_kw.update(kwargs)
        return ("foreign_asym",)

    nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8 = _foreign_asym  # type: ignore[assignment]
    m_fa = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_fa)
    try:
        assert nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8 is _foreign_asym
        res_fa = nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8(1, 2, use_packed_kv_fwd=True, custom_kw=42)
        assert res_fa == ("foreign_asym",) and seen_kw == {"use_packed_kv_fwd": True, "custom_kw": 42}
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_fa)
        nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8 = orig_asym_fn

    sh_rn_f = sm.RMSNorm(8)
    rA_f = _WrapSub(sh_rn_f)
    rB_f = _WrapSub(sh_rn_f)
    patch_fused_resid_add_and_memset_sm103(rA_f)
    inst_rn_a = sh_rn_f.__dict__["forward"]
    foreign_rn_fn = lambda x_in: torch.full_like(x_in, 123.0)
    sh_rn_f.forward = foreign_rn_fn  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(rB_f, FusedResidMemsetConfig(override_foreign_forwards=False))
    try:
        assert sh_rn_f.__dict__["forward"] is foreign_rn_fn
        torch.testing.assert_close(rB_f(torch.ones((1, 8))), torch.full((1, 8), 123.0))
        unpatch_fused_resid_add_and_memset_sm103(rB_f)
        assert sh_rn_f.__dict__["forward"] is foreign_rn_fn
    finally:
        sh_rn_f.forward = inst_rn_a  # type: ignore[method-assign]
        if getattr(rB_f, "_gb300_5b_patched", False):
            unpatch_fused_resid_add_and_memset_sm103(rB_f)
        unpatch_fused_resid_add_and_memset_sm103(rA_f)

    # `#1868-4d`: `_reset_slab_for_root_call` resets the union of real CUDA input AND parameter/buffer devices
    reset_seen: list[torch.device] = []
    orig_avail_m = torch.cuda.is_available
    orig_slab_rst = p5b._AMAX_SLAB.reset_device

    class _FakeRealCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, fake_dev: torch.device):
            t = torch.Tensor._make_subclass(cls, torch.empty((2,), dtype=torch.float32), False)
            t._fake_dev = fake_dev  # type: ignore[attr-defined]
            return t

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_dev  # type: ignore[attr-defined]

    m_mgpu = nn.Module()
    m_mgpu._parameters["w_shard"] = _FakeRealCudaTensor(torch.device("cuda:1"))  # type: ignore[assignment]
    in_c0 = _FakeRealCudaTensor(torch.device("cuda:0"))
    torch.cuda.is_available = lambda: True  # type: ignore[assignment]
    p5b._AMAX_SLAB.reset_device = lambda d: reset_seen.append(d)  # type: ignore[method-assign]
    try:
        p5b._reset_slab_for_root_call(m_mgpu, (in_c0,), {})
        assert torch.device("cuda:0") in reset_seen and torch.device("cuda:1") in reset_seen
    finally:
        torch.cuda.is_available = orig_avail_m  # type: ignore[assignment]
        p5b._AMAX_SLAB.reset_device = orig_slab_rst  # type: ignore[method-assign]

    # `#1868-P2-3`: Verify `bench_fused_resid_add_and_memset_sm103` uses `fcntl` file lock & per-output ref path
    from gb300_speedup_lab.compile_stem import bench_fused_resid_add_and_memset_sm103 as b5b

    assert hasattr(b5b, "fcntl") and hasattr(b5b, "hashlib")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v5_audit_closures_gpu() -> None:
    """Live GB300 (`sm_103`) GPU regression suite for `#1868-1` (NVFP4 MLP slab active) & `#1868-3d` (`create_graph=True`)."""
    from second_opt.vos import nvfp4_mlp as nv4m

    dev = torch.device("cuda")
    torch.manual_seed(1868)

    # 1. `#1868-1`: Stock `nv4m._nvfp4_quant_dual_auto_sr_v1` actually executes `_AMAX_SLAB.alloc_zero_i32`!
    m_slab = sm.RMSNorm(64).to(dev)
    patch_fused_resid_add_and_memset_sm103(m_slab)
    try:
        slab_calls: list[torch.device] = []
        orig_alloc = p5b._AMAX_SLAB.alloc_zero_i32
        p5b._AMAX_SLAB.alloc_zero_i32 = lambda d: (slab_calls.append(d), orig_alloc(d))[1]  # type: ignore[method-assign]
        try:
            x_q = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
            with p5b._module_execution_scope(m_slab, (x_q,)):
                out_q = nv4m._nvfp4_quant_dual_auto_sr_v1(x_q, x_q, 0, True, False, True, False, False)
            assert len(slab_calls) >= 1, "Stock NVFP4 MLP backend bypassed _AMAX_SLAB!"
            assert out_q[0].shape[0] == 64
        finally:
            p5b._AMAX_SLAB.alloc_zero_i32 = orig_alloc  # type: ignore[method-assign]
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_slab)

    # 2. `#1868-3d`: CUDA `create_graph=True` 2nd-order derivatives on `ConvNeXtBlock2D`, `ConvGNAct`, `RMSNorm`, & `RMSNorm.add_norm`
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.backends.cudnn.flags(allow_tf32=False):
            cx_ref = vm.ConvNeXtBlock2D(16, expand=2).to(dev, dtype=torch.float32, memory_format=torch.channels_last)
            cx_opt = copy.deepcopy(cx_ref)
            # Stock unpatched `ConvNeXtBlock2D` uses non-2nd-order Triton `fgn.fused_convnext_pw_mlp_resid`; force pure ATen ref!
            cx_ref._use_fused_gn_gelu = False
            cx_ref._use_fused_convnext_pw = False
            patch_fused_resid_add_and_memset_sm103(cx_opt)
            try:
                xc_r = torch.randn((1, 16, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
                xc_o = xc_r.detach().clone().requires_grad_(True)
                yr = cx_ref(xc_r)
                yo = cx_opt(xc_o)
                (g_pw2_r, g_pw1_r) = torch.autograd.grad(yr.pow(2).sum(), (cx_ref.pw2.weight, cx_ref.pw1.weight), create_graph=True)
                (g_pw2_o, g_pw1_o) = torch.autograd.grad(yo.pow(2).sum(), (cx_opt.pw2.weight, cx_opt.pw1.weight), create_graph=True)
                assert g_pw2_o.requires_grad and g_pw1_o.requires_grad
                (d2_pw1_r, d2_dw_r) = torch.autograd.grad((g_pw2_r.sum() + g_pw1_r.sum()), (cx_ref.pw1.weight, cx_ref.dwconv.weight))
                (d2_pw1_o, d2_dw_o) = torch.autograd.grad((g_pw2_o.sum() + g_pw1_o.sum()), (cx_opt.pw1.weight, cx_opt.dwconv.weight))
                torch.testing.assert_close(d2_pw1_o, d2_pw1_r, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(d2_dw_o, d2_dw_r, atol=1e-4, rtol=1e-4)
            finally:
                unpatch_fused_resid_add_and_memset_sm103(cx_opt)

            cgn_ref = vm.ConvGNAct(8, 16, 3).to(dev, dtype=torch.float32)
            cgn_opt = copy.deepcopy(cgn_ref)
            cgn_ref._use_fused_gn_gelu = False
            patch_fused_resid_add_and_memset_sm103(cgn_opt)
            try:
                xg_r = torch.randn((1, 8, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
                xg_o = xg_r.detach().clone().requires_grad_(True)
                yg_r = cgn_ref(xg_r)
                yg_o = cgn_opt(xg_o)
                (gg_r,) = torch.autograd.grad(yg_r.pow(2).sum(), cgn_ref.conv.weight, create_graph=True)
                (gg_o,) = torch.autograd.grad(yg_o.pow(2).sum(), cgn_opt.conv.weight, create_graph=True)
                (d2_gn_r,) = torch.autograd.grad(gg_r.sum(), cgn_ref.norm.weight)
                (d2_gn_o,) = torch.autograd.grad(gg_o.sum(), cgn_opt.norm.weight)
                torch.testing.assert_close(d2_gn_o, d2_gn_r, atol=1e-4, rtol=1e-4)
            finally:
                unpatch_fused_resid_add_and_memset_sm103(cgn_opt)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    rn_ref = sm.RMSNorm(32).to(dev, dtype=torch.float32)
    rn_opt = copy.deepcopy(rn_ref)
    patch_fused_resid_add_and_memset_sm103(rn_opt)
    try:
        xr = torch.randn((2, 4, 32), device=dev, dtype=torch.float32, requires_grad=True)
        rr = torch.randn((2, 4, 32), device=dev, dtype=torch.float32, requires_grad=True)
        xo = xr.detach().clone().requires_grad_(True)
        ro = rr.detach().clone().requires_grad_(True)
        # Stock `sm.RMSNorm` CUDA custom ops (`second_opt.add_rmsnorm_bwd`) lack 2nd-order autograd; use pure ATen ref!
        sr = xr + rr
        y_rn_r = sr * torch.rsqrt(sr.pow(2).mean(dim=-1, keepdim=True) + rn_ref.eps) * rn_ref.weight
        y_u_r = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + rn_ref.eps) * rn_ref.weight
        so, y_rn_o = rn_opt.add_norm(xo, ro)
        y_u_o = rn_opt(xo)
        (gxr,) = torch.autograd.grad((y_rn_r.pow(2) + sr + y_u_r.pow(2)).sum(), xr, create_graph=True)
        (gxo,) = torch.autograd.grad((y_rn_o.pow(2) + so + y_u_o.pow(2)).sum(), xo, create_graph=True)
        assert gxo.requires_grad
        (d2w_r,) = torch.autograd.grad(gxr.sum(), rn_ref.weight)
        (d2w_o,) = torch.autograd.grad(gxo.sum(), rn_opt.weight)
        torch.testing.assert_close(d2w_o, d2w_r, atol=1e-4, rtol=1e-4)
    finally:
        unpatch_fused_resid_add_and_memset_sm103(rn_opt)


class _V6Wrap(nn.Module):
    def __init__(self, child: nn.Module) -> None:
        super().__init__()
        self.child = child

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.child(*args, **kwargs)


class _V6CustomPicklableRMSNorm(sm.RMSNorm):
    def __reduce_ex__(self, proto: int) -> Any:
        return (_V6CustomPicklableRMSNorm, (self.weight.numel(), self.eps), dict(self.__dict__))


class _V6CustomCopyWrap(nn.Module):
    def __init__(self, child: nn.Module) -> None:
        super().__init__()
        self.child = child

    def __copy__(self) -> "_V6CustomCopyWrap":
        y = _V6CustomCopyWrap.__new__(_V6CustomCopyWrap)
        y.__dict__.update(self.__dict__)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.child(x)


class _V6ToyParamMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(8))

    def forward(self, _x: torch.Tensor) -> bool:
        return p5b._is_feature_enabled_for_call("enable_s14_null_resid_dsum", self.p)


def test_v6_audit_closures_cpu() -> None:
    """CPU regression suite for `#1891` (FakeTensor `apply` bypass), `#1894` (`1–3` + `P2-1,2`), & `#1895` (`1–4` + `P2`)."""
    import gc
    import json
    import pickle
    import subprocess
    import sys
    import weakref

    def _replicate_tree(root: nn.Module) -> nn.Module:
        memo: dict[int, nn.Module] = {}

        def _rep(m: nn.Module) -> nn.Module:
            if id(m) in memo:
                return memo[id(m)]
            r = m._replicate_for_data_parallel()
            memo[id(m)] = r
            r._parameters = dict(m._parameters)
            r._buffers = dict(m._buffers)
            r._modules = {k: (_rep(v) if v is not None else None) for k, v in m._modules.items()}
            return r

        return _rep(root)

    # 1. `#1894-1a,b`: `deepcopy` & `pickle` of DP replicas clears stale `_gb300_5b_replica_origin_id`
    sh_cgn = vm.ConvGNAct(8, 16, 3)
    r_on = _V6Wrap(sh_cgn)
    r_off = _V6Wrap(sh_cgn)
    patch_fused_resid_add_and_memset_sm103(r_on, FusedResidMemsetConfig(enable_memset_eliminators=True))
    patch_fused_resid_add_and_memset_sm103(r_off, FusedResidMemsetConfig(enable_memset_eliminators=False))
    rep_off = _replicate_tree(r_off)
    for clone_fn in (copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))):
        r_on_cp, rep_off_cp = clone_fn((r_on, rep_off))
        with p5b._module_execution_scope(rep_off_cp):
            assert p5b._is_feature_enabled_for_call("enable_memset_eliminators", rep_off_cp.child.norm.weight) is False
        unpatch_fused_resid_add_and_memset_sm103(r_on_cp)
        unpatch_fused_resid_add_and_memset_sm103(rep_off_cp)
    rep_off_cp2 = copy.deepcopy(rep_off)
    rep2b = _replicate_tree(rep_off_cp2)
    unpatch_fused_resid_add_and_memset_sm103(r_off)
    assert "_gb300_5b_patched" in rep2b.__dict__
    unpatch_fused_resid_add_and_memset_sm103(r_on)
    unpatch_fused_resid_add_and_memset_sm103(rep_off_cp2)

    # 2. `#1894-2`: Live DP replica `rep_off` isolated after original root `r_off` is GC'd
    sh_pe = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    r_on2 = _V6Wrap(sh_pe)
    r_off2 = _V6Wrap(sh_pe)
    patch_fused_resid_add_and_memset_sm103(
        r_on2, FusedResidMemsetConfig(enable_stem_patch_slice_add=True, enable_memset_eliminators=True)
    )
    patch_fused_resid_add_and_memset_sm103(
        r_off2, FusedResidMemsetConfig(enable_stem_patch_slice_add=False, enable_memset_eliminators=False)
    )
    rep_off2 = _replicate_tree(r_off2)
    del r_off2
    gc.collect()
    with p5b._module_execution_scope(rep_off2):
        assert p5b._should_run_patched_module(
            rep_off2.child, "enable_stem_patch_slice_add", "forward", vm.PromptPatchEmbed
        ) is False
        assert p5b._is_feature_enabled_for_call("enable_memset_eliminators", next(rep_off2.child.parameters())) is False
    unpatch_fused_resid_add_and_memset_sm103(r_on2)

    # 3. `#1894-3`: `_bind_method_reversibly` preserves post-patch foreign wrapper `f2`
    sh_rn = sm.RMSNorm(8)
    f1 = lambda x: x * 2.0
    f2 = lambda x: x * 3.0
    sh_rn.forward = f1  # type: ignore[method-assign]
    r_a = _V6Wrap(sh_rn)
    patch_fused_resid_add_and_memset_sm103(r_a, FusedResidMemsetConfig(override_foreign_forwards=True))
    sh_rn.forward = f2  # type: ignore[method-assign]
    r_b = _V6Wrap(sh_rn)
    patch_fused_resid_add_and_memset_sm103(r_b, FusedResidMemsetConfig(override_foreign_forwards=True))
    unpatch_fused_resid_add_and_memset_sm103(r_b)
    unpatch_fused_resid_add_and_memset_sm103(r_a)
    assert sh_rn.forward is f2

    # 4. `#1894-P2-1,2`: `_PatchedGDN2XPoolProxy` zero `NaN` on `Inf` when `N=0` & `_GDN2SalienceDeferDxFn` version check
    m_xp = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_xp)
    try:
        x_inf = torch.tensor([[[float("inf"), 1.0, 2.0, 3.0]]], dtype=torch.float32, requires_grad=True)
        fn_inf = torch.compile(lambda t: gdn2._GDN2XPoolFn.apply(t, 1, 2, 0), backend="aot_eager", fullgraph=True)
        y_inf = fn_inf(x_inf)
        assert not torch.isnan(y_inf).any() and (y_inf == 0).all()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(m_xp)

    x_nx = torch.randn((1, 4, 8), requires_grad=False)
    w_mut = torch.randn((3, 8), requires_grad=True)
    y_nx = p5b._GDN2SalienceDeferDxFn.apply(x_nx, w_mut, None, torch.empty((0,)))
    with torch.no_grad():
        w_mut.add_(1.0)
    y_nx.sum().backward()

    # 5. `#1895-1a,b,c,d` & `CustomCopy`: shallow `copy.copy(mod)` & `copy.copy(m.forward)`
    pe1 = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    pe2 = vm.PromptPatchEmbed(d_model=16, patch_size=4)
    with torch.no_grad():
        for p in pe2.parameters():
            p.mul_(5.0)
    rc_orig = _V6Wrap(pe1)
    patch_fused_resid_add_and_memset_sm103(rc_orig)
    rc_cp = copy.copy(rc_orig)
    assert rc_cp.forward.__self__ is rc_cp  # type: ignore[attr-defined]
    rc_cp.child = pe2
    fr = torch.randn((1, 2, 3, 8, 8))
    pm = torch.randn((1, 1, 8, 8))
    torch.testing.assert_close(rc_cp(fr, pm), pe2(fr, pm))
    unpatch_fused_resid_add_and_memset_sm103(rc_orig)
    torch.testing.assert_close(rc_cp(fr, pm), pe2(fr, pm))
    unpatch_fused_resid_add_and_memset_sm103(rc_cp)

    m_temp = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_temp)
    m_cp2 = copy.copy(m_temp)
    del m_temp
    gc.collect()
    _ = m_cp2(torch.randn(2, 8))
    unpatch_fused_resid_add_and_memset_sm103(m_cp2)

    m_std = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_std)
    fwd_cp = copy.copy(m_std.forward)
    unpatch_fused_resid_add_and_memset_sm103(m_std)
    del m_std
    gc.collect()
    _ = fwd_cp(torch.randn(2, 8))

    cc_rn1 = sm.RMSNorm(8)
    cc_rn2 = sm.RMSNorm(8)
    cc_rn2.weight.data.fill_(7.0)
    ccw = _V6CustomCopyWrap(cc_rn1)
    patch_fused_resid_add_and_memset_sm103(ccw)
    ccw_cp = copy.copy(ccw)
    assert ccw_cp.forward.__self__ is ccw_cp  # type: ignore[attr-defined]
    ccw_cp.child = cc_rn2
    torch.testing.assert_close(ccw_cp(torch.ones(1, 8)), cc_rn2(torch.ones(1, 8)))
    unpatch_fused_resid_add_and_memset_sm103(ccw)
    unpatch_fused_resid_add_and_memset_sm103(ccw_cp)

    # 6. `#1895-2a,b`: Multi-GPU DP replica with broadcast `nn.Parameter` copies
    toy_on = _V6ToyParamMod()
    patch_fused_resid_add_and_memset_sm103(toy_on, FusedResidMemsetConfig(enable_s14_null_resid_dsum=True))
    rep_dev1 = _replicate_tree(toy_on)
    rep_dev1._parameters = {"p": nn.Parameter(toy_on.p.detach().clone())}
    assert toy_on(torch.ones(8)) is True
    assert rep_dev1(torch.ones(8)) is True

    toy_off = _V6ToyParamMod()
    patch_fused_resid_add_and_memset_sm103(toy_off, FusedResidMemsetConfig(enable_s14_null_resid_dsum=False))
    rep_off_dev1 = _replicate_tree(toy_off)
    rep_off_dev1._parameters = {"p": nn.Parameter(toy_off.p.detach().clone())}
    with p5b.patched_execution_scope():
        assert toy_off(torch.ones(8)) is False
        assert rep_off_dev1(torch.ones(8)) is False
    unpatch_fused_resid_add_and_memset_sm103(toy_on)
    unpatch_fused_resid_add_and_memset_sm103(toy_off)

    # 7. `#1895-3`: Custom-reduced `nn.Module` subclass has `0` reference cycles (`gc.disable()`)
    cm = _V6CustomPicklableRMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(cm, FusedResidMemsetConfig(override_foreign_forwards=True))
    raw_cm = pickle.dumps(cm)
    unpatch_fused_resid_add_and_memset_sm103(cm)
    del cm
    gc.collect()
    gc.disable()
    try:
        cm_unpk = pickle.loads(raw_cm)
        assert cm_unpk.__dict__["forward"]._strong_mod is None
        w_cm = weakref.ref(cm_unpk)
        del cm_unpk
        assert w_cm() is None
    finally:
        gc.enable()

    # 8. `#1895-4`: `_hyena_fftconv2d_cpu_bwd_aten` zero-pads `dk` when `KH > 2 * H` or `KW > 2 * W`
    xh = torch.randn((1, 4, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    kh = torch.randn((1, 4, 12, 12), dtype=torch.float64, requires_grad=True)
    sh = torch.randn((4,), dtype=torch.float64, requires_grad=True)
    yh = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh, kh, sh, 2, 2, True)[0]
    yh.pow(2).sum().backward()
    assert kh.grad is not None and kh.grad.shape == (1, 4, 12, 12)

    # 9. `#1895-P2`: `bench_fused_resid_add_and_memset_sm103.py --dry-run` emits valid JSON with `rc == 0`
    from gb300_speedup_lab.compile_stem import bench_fused_resid_add_and_memset_sm103 as b5b

    proc = subprocess.run([sys.executable, "-P", b5b.__file__, "--dry-run"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == "dry_run_ok"


class _V7CopyRegMod(sm.RMSNorm):
    pass


def _reduce_v7_copyreg_mod(m: _V7CopyRegMod) -> Any:
    return (_V7CopyRegMod, (m.weight.numel(), m.eps), dict(m.__dict__))


class _V7ClsWithCopy(sm.RMSNorm):
    def __copy__(self) -> "_V7ClsWithCopy":
        y = _V7ClsWithCopy.__new__(_V7ClsWithCopy)
        y.__dict__.update(self.__dict__)
        return y


class _V7CtorOnly2TupleRMS(sm.RMSNorm):
    def __reduce_ex__(self, proto: int) -> Any:
        return (_V7CtorOnly2TupleRMS, (self.weight.numel(), self.eps))


class _V7ListItemsSeq(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._items: list[nn.Module] = []

    def append(self, item: nn.Module) -> None:
        idx = str(len(self._items))
        self._items.append(item)
        self._modules[idx] = item

    def __getitem__(self, idx: int) -> nn.Module:
        return self._items[idx]

    def __reduce_ex__(self, proto: int) -> Any:
        d = {k: v for k, v in self.__dict__.items() if k not in ("_items", "_modules")}
        d["_modules"] = {}
        return (_V7ListItemsSeq, (), d, iter(list(self._items)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for it in self._items:
            x = it(x)
        return x


class _V7PropSetStateRMS(sm.RMSNorm):
    @property
    def __setstate__(self) -> None:  # type: ignore[override]
        return None


class _V7FailSetStateRMS(sm.RMSNorm):
    should_fail: bool = False

    def __setstate__(self, state: dict[str, Any]) -> None:
        if _V7FailSetStateRMS.should_fail:
            raise ValueError("intentional __setstate__ failure")
        self.__dict__.update(state)


class _V7PreDispatchMod(sm.RMSNorm):
    def __copy__(self) -> "_V7PreDispatchMod":
        y = _V7PreDispatchMod.__new__(_V7PreDispatchMod)
        y.__dict__.update(self.__dict__)
        return y


class _V7DispatchOnlyMod(sm.RMSNorm):
    pass


def test_v7_audit_closures_cpu() -> None:
    """CPU regression suite closing 100% of `#1919` (`1a–c, 2, 3a–b, 4a–b, 5a–b, 6a–c`) & `#1921` (`1, 2a–b, 3a–c, 4`)."""
    import copyreg
    import gc
    import pickle
    import threading
    import weakref
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos import gdn2

    def _replicate_tree(root: nn.Module) -> nn.Module:
        memo: dict[int, nn.Module] = {}

        def _rep(m: nn.Module) -> nn.Module:
            if id(m) in memo:
                return memo[id(m)]
            r = m._replicate_for_data_parallel()
            memo[id(m)] = r
            r._parameters = dict(m._parameters)
            r._buffers = dict(m._buffers)
            r._modules = {k: (_rep(v) if v is not None else None) for k, v in m._modules.items()}
            return r

        return _rep(root)

    # 1a (`#1919-1a`): Hyena broadcast-crop backward (`ch = 7 > H = 4` -> `eff_h = 1` broadcasts across 4 rows)
    xh = torch.zeros((1, 1, 1, 4, 4), dtype=torch.float64)
    xh[0, 0, 0, 0, 0] = 1.0
    xh.requires_grad_(True)
    kh = torch.zeros((1, 1, 15, 1), dtype=torch.float64, requires_grad=True)
    sh = torch.zeros((1,), dtype=torch.float64, requires_grad=True)
    yh = p5b._hyena_fftconv2d_zero_memset_fwd_op(xh, kh, sh, 7, 0, True)[0]
    yh[0, 0, 0, 1, 0].backward()
    assert kh.grad is not None and abs(float(kh.grad[0, 0, 7, 0].item()) - 1.0) < 1e-10
    xh_gc = torch.randn((1, 2, 1, 4, 4), dtype=torch.float64, requires_grad=True)
    kh_gc = torch.randn((1, 2, 15, 15), dtype=torch.float64, requires_grad=True)
    sh_gc = torch.randn((2,), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: p5b._hyena_fftconv2d_zero_memset_fwd_op(a, b, c, 7, 7, True)[0],
        (xh_gc, kh_gc, sh_gc),
        eps=1e-6,
        atol=1e-4,
    )
    assert torch.autograd.gradgradcheck(
        lambda a, b, c: p5b._hyena_fftconv2d_zero_memset_fwd_op(a, b, c, 7, 7, True)[0],
        (xh_gc, kh_gc, sh_gc),
        eps=1e-6,
        atol=1e-4,
    )

    # 1b (`#1919-1b`): Empty `N=0` pool keeps autograd connected in FakeTensor & avoids NaN in `_PatchedGDN2XPoolProxy`
    with FakeTensorMode():
        fx_n0 = torch.randn((2, 4, 8), dtype=torch.bfloat16, requires_grad=True)
        fw_n0 = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
        fb_n0 = torch.randn((4,), dtype=torch.bfloat16, requires_grad=True)
        out_f, tok_f = p5b._GDN2XPoolFusedFn.apply(fx_n0, 1, 2, 0)
        assert out_f.requires_grad and out_f.grad_fn is not None and out_f.shape == (2, 2, 8)
        out_s, sal_s = p5b._GDN2XPoolAndSalienceFn.apply(fx_n0, fw_n0, fb_n0, 1, 2, 0)
        assert out_s.requires_grad and out_s.grad_fn is not None and out_s.shape == (2, 2, 8)
        (out_s.sum() + sal_s.sum()).backward()
        assert fx_n0.grad is not None

    dummy_gdn_root = _V6ToyParamMod()
    patch_fused_resid_add_and_memset_sm103(dummy_gdn_root, FusedResidMemsetConfig(enable_gdn2_xpool_salience=True))
    try:
        x_n0_cpu = torch.randn((2, 4, 8), dtype=torch.float32, requires_grad=True)
        c_xpool = torch.compile(lambda t: gdn2._GDN2XPoolFn.apply(t, 1, 2, 0), backend="eager", fullgraph=True)
        y_n0 = c_xpool(x_n0_cpu)
        assert y_n0.requires_grad and not torch.isnan(y_n0).any()
        y_n0.sum().backward()
        assert x_n0_cpu.grad is not None and not torch.isnan(x_n0_cpu.grad).any()
    finally:
        unpatch_fused_resid_add_and_memset_sm103(dummy_gdn_root)

    # 1c (`#1919-1c`): Double backward in FakeTensorMode, `inference_mode()` weights, & `torch.compile(fullgraph=True)` on `apply`
    fake_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    with FakeTensorMode():
        fx1 = torch.randn((2, 8), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fr1 = torch.randn((2, 8), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fw1 = torch.randn((8,), device=fake_dev, dtype=torch.float32, requires_grad=True)
        s_f, y_f = p5b._EagerAddRMSNormZmFn.apply(fx1, fr1, fw1, 1e-6)
        g1 = torch.autograd.grad(y_f.sum() + s_f.sum(), (fx1, fr1, fw1), create_graph=True)
        g2 = torch.autograd.grad(sum(t.sum() for t in g1), (fx1, fr1, fw1))
        assert all(t is not None for t in g2)

        y_rf = p5b._EagerRMSNormZmFn.apply(fx1, fw1, 1e-6)
        gr1 = torch.autograd.grad(y_rf.sum(), (fx1, fw1), create_graph=True)
        gr2 = torch.autograd.grad(gr1[0].sum() + gr1[1].sum(), (fx1, fw1))
        assert all(t is not None for t in gr2)

        fx_h = torch.randn((1, 2, 1, 4, 4), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fk_h = torch.randn((1, 2, 3, 3), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fs_h = torch.randn((2,), device=fake_dev, dtype=torch.float32, requires_grad=True)
        yh_f = p5b._EagerHyenaFFTConv2dZmFn.apply(fx_h, fk_h, fs_h, 1, 1, True)
        gh1 = torch.autograd.grad(yh_f.sum(), (fx_h, fk_h, fs_h), create_graph=True)
        gh2 = torch.autograd.grad(sum(t.sum() for t in gh1), (fx_h, fk_h, fs_h))
        assert all(t is not None for t in gh2)

        fx_4d = torch.randn((1, 4, 2, 2), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fb_4d = torch.randn((1, 4, 2, 2), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fup = torch.randn((1, 16, 1, 1), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fdw = torch.randn((4, 1, 3, 3), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fgnw = torch.randn((4,), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fgnb = torch.randn((4,), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fpw1 = torch.randn((8, 4, 1, 1), device=fake_dev, dtype=torch.float32, requires_grad=True)
        fpw2 = torch.randn((4, 8, 1, 1), device=fake_dev, dtype=torch.float32, requires_grad=True)
        for out_fgn, leaves in (
            (p5b._EagerFGNGNGeluZmFn.apply(fx_4d, fgnw, fgnb, 2, 1e-5, 1, 0, False), (fx_4d, fgnw, fgnb)),
            (p5b._EagerFGNPS2ZmFn.apply(fup, fx_4d, fgnw, fgnb, 2, 1e-5, 1, 0, False), (fup, fx_4d, fgnw, fgnb)),
            (p5b._EagerFGNAddZmFn.apply(fx_4d, fb_4d, fgnw, fgnb, 2, 1e-5, 1, 0, False), (fx_4d, fb_4d, fgnw, fgnb)),
            (p5b._EagerFGNDW3x3ZmFn.apply(fx_4d, fdw, fgnw, fgnb, 2, 1e-5, 0, False), (fx_4d, fdw, fgnw, fgnb)),
            (p5b.fused_convnext_block2d(fx_4d, fdw, fgnw, fgnb, fpw1, fpw2, num_groups=2), (fx_4d, fdw, fgnw, fgnb, fpw1, fpw2)),
        ):
            gf1 = torch.autograd.grad(out_fgn.pow(2).sum(), leaves, create_graph=True)
            gf2 = torch.autograd.grad(sum(t.sum() for t in gf1), leaves)
            assert all(t is not None for t in gf2)

        with torch.inference_mode():
            inf_w = torch.randn((4, 8), device=fake_dev, dtype=torch.float32)
            inf_b = torch.randn((4,), device=fake_dev, dtype=torch.float32)
        fx_sal = torch.randn((2, 6, 8), device=fake_dev, dtype=torch.float32, requires_grad=True)
        ftok = torch.zeros((0,), device=fake_dev, dtype=torch.float32, requires_grad=True)
        p_inf, s_inf = p5b._GDN2XPoolAndSalienceFn.apply(fx_sal, inf_w, inf_b, 2, 2, 2)
        (p_inf.sum() + s_inf.sum()).backward()
        assert fx_sal.grad is not None
        s_def = p5b._GDN2SalienceDeferDxFn.apply(fx_sal, inf_w, inf_b, ftok)
        s_def.sum().backward()

    t_c4 = torch.randn((1, 4, 2, 2), dtype=torch.float32, requires_grad=True)
    y_dyn = torch.compile(
        lambda t: p5b._EagerFGNGNGeluZmFn.apply(t, None, None, 2, 1e-5, 1, 0, False),
        backend="eager",
        fullgraph=True,
    )(t_c4)
    y_dyn.sum().backward()
    assert t_c4.grad is not None

    # 2 (`#1919-2`): `(m.forward, m)` & `(m, m.forward)` both cycle-free under `gc.disable()` AND keep detached `fwd` alive!
    m_s = sm.RMSNorm(8)
    patch_fused_resid_add_and_memset_sm103(m_s)
    raw_fm = pickle.dumps((m_s.forward, m_s))
    raw_mf = pickle.dumps((m_s, m_s.forward))
    unpatch_fused_resid_add_and_memset_sm103(m_s)
    del m_s
    gc.collect()

    gc.disable()
    try:
        fwd_a, m_a = pickle.loads(raw_fm)
        assert m_a.__dict__["forward"]._strong_mod is None
        w_ma = weakref.ref(m_a)
        del fwd_a, m_a
        assert w_ma() is None  # freed immediately without GC!
    finally:
        gc.enable()

    m_b, fwd_b = pickle.loads(raw_mf)
    assert m_b.__dict__["forward"]._strong_mod is None
    del m_b
    gc.collect()
    out_fb = fwd_b(torch.ones(1, 8))
    assert out_fb.shape == (1, 8)
    gc.disable()
    try:
        w_mb2 = weakref.ref(fwd_b.__self__)
        del fwd_b
        assert w_mb2() is None
    finally:
        gc.enable()

    # 3a & 3b (`#1919-3a,3b`): `root.run_child = root.child.forward` receiver & `_non_persistent_buffers_set` isolation
    r3 = _V6Wrap(sm.RMSNorm(8))
    r3.register_buffer("buf_b", torch.ones(4), persistent=True)
    patch_fused_resid_add_and_memset_sm103(r3)
    r3.run_child = r3.child.forward  # type: ignore[attr-defined]
    r3_cp = copy.copy(r3)
    r3_dc = copy.deepcopy(r3)
    r3_pk = pickle.loads(pickle.dumps(r3))
    assert r3_cp.run_child.__self__ is r3_cp.child and r3_cp.run_child.__self__ is not r3_cp  # type: ignore[attr-defined]
    assert r3_dc.run_child.__self__ is r3_dc.child and r3_dc.run_child.__self__ is not r3_dc  # type: ignore[attr-defined]
    assert r3_pk.run_child.__self__ is r3_pk.child and r3_pk.run_child.__self__ is not r3_pk  # type: ignore[attr-defined]
    r3_cp.register_buffer("buf_b", r3_cp.buf_b, persistent=False)
    assert "buf_b" in r3.state_dict()
    assert "buf_b" not in r3_cp.state_dict()
    for m_u3 in (r3, r3_cp, r3_dc, r3_pk):
        unpatch_fused_resid_add_and_memset_sm103(m_u3)

    # 4a & `#1921-3a,3b,3c`: `copy._copy_dispatch` unpickle, surviving DP replica, rollback, pre-existing dispatch, & sub_cp
    cc_orig = _V6CustomCopyWrap(sm.RMSNorm(8))
    patch_fused_resid_add_and_memset_sm103(cc_orig)
    raw_cc = pickle.dumps(cc_orig)
    rep_cc = _replicate_tree(cc_orig)
    unpatch_fused_resid_add_and_memset_sm103(cc_orig)
    del cc_orig, rep_cc
    gc.collect()
    assert _V6CustomCopyWrap not in copy._copy_dispatch
    cc_rest = pickle.loads(raw_cc)
    cc_rest_cp = copy.copy(cc_rest)
    assert cc_rest_cp.forward.__self__ is cc_rest_cp  # type: ignore[attr-defined]
    assert cc_rest_cp._modules is not cc_rest._modules
    unpatch_fused_resid_add_and_memset_sm103(cc_rest)
    unpatch_fused_resid_add_and_memset_sm103(cc_rest_cp)

    cc_dp_src = _V6CustomCopyWrap(sm.RMSNorm(8))
    patch_fused_resid_add_and_memset_sm103(cc_dp_src)
    cc_dp_rep = _replicate_tree(cc_dp_src)
    del cc_dp_src
    gc.collect()
    cc_dp_rep_cp = copy.copy(cc_dp_rep)
    assert cc_dp_rep_cp.forward.__self__ is cc_dp_rep_cp  # type: ignore[attr-defined]
    assert cc_dp_rep_cp._modules is not cc_dp_rep._modules
    unpatch_fused_resid_add_and_memset_sm103(cc_dp_rep_cp)
    del cc_dp_rep
    gc.collect()

    # `#1921-3a`: Transactional rollback cleans `copy._copy_dispatch` & `copy._deepcopy_dispatch`
    assert _V7ClsWithCopy not in copy._copy_dispatch

    class _ExplodingSibling(sm.RMSNorm):
        def __getattribute__(self, name: str) -> Any:
            if name == "add_norm":
                raise RuntimeError("boom during patch")
            return super().__getattribute__(name)

    bad_seq = nn.Sequential(_V7ClsWithCopy(8), _ExplodingSibling(8))
    with pytest.raises(RuntimeError, match="boom during patch"):
        patch_fused_resid_add_and_memset_sm103(bad_seq)
    assert _V7ClsWithCopy not in copy._copy_dispatch
    assert _V7ClsWithCopy not in copy._deepcopy_dispatch

    # `#1921-3b`: Pre-existing `copy._copy_dispatch[cls]` (with & without `__copy__` in MRO) preserved & wrapped
    pre_hits: list[str] = []

    def _pre_cp1(x: _V7PreDispatchMod) -> _V7PreDispatchMod:
        pre_hits.append("pre1")
        y = _V7PreDispatchMod.__new__(_V7PreDispatchMod)
        y.__dict__.update(x.__dict__)
        return y

    def _pre_cp2(x: _V7DispatchOnlyMod) -> _V7DispatchOnlyMod:
        pre_hits.append("pre2")
        y = _V7DispatchOnlyMod.__new__(_V7DispatchOnlyMod)
        y.__dict__.update(x.__dict__)
        return y

    copy._copy_dispatch[_V7PreDispatchMod] = _pre_cp1
    copy._copy_dispatch[_V7DispatchOnlyMod] = _pre_cp2
    try:
        pm1 = _V7PreDispatchMod(8)
        pm2 = _V7DispatchOnlyMod(8)
        patch_fused_resid_add_and_memset_sm103(pm1, FusedResidMemsetConfig(override_foreign_forwards=True))
        patch_fused_resid_add_and_memset_sm103(pm2, FusedResidMemsetConfig(override_foreign_forwards=True))
        pm1_cp = copy.copy(pm1)
        pm2_cp = copy.copy(pm2)
        assert pre_hits == ["pre1", "pre2"]
        assert pm1_cp.forward.__self__ is pm1_cp and pm1_cp._parameters is not pm1._parameters  # type: ignore[attr-defined]
        assert pm2_cp.forward.__self__ is pm2_cp and pm2_cp._parameters is not pm2._parameters  # type: ignore[attr-defined]
        for pm_u in (pm1, pm1_cp, pm2, pm2_cp):
            unpatch_fused_resid_add_and_memset_sm103(pm_u)
        assert copy._copy_dispatch.get(_V7PreDispatchMod) is _pre_cp1
        assert copy._copy_dispatch.get(_V7DispatchOnlyMod) is _pre_cp2
    finally:
        copy._copy_dispatch.pop(_V7PreDispatchMod, None)
        copy._copy_dispatch.pop(_V7DispatchOnlyMod, None)

    # `#1921-3c`: Non-root shallow copy `sub_cp` stays copy-safe after `unpatch(root)`
    w_sc = _V6Wrap(_V7ClsWithCopy(8))
    patch_fused_resid_add_and_memset_sm103(w_sc, FusedResidMemsetConfig(override_foreign_forwards=True))
    sub_cp1 = copy.copy(w_sc.child)
    unpatch_fused_resid_add_and_memset_sm103(w_sc)
    sub_cp2 = copy.copy(sub_cp1)
    assert sub_cp2.forward.__self__ is sub_cp2  # type: ignore[attr-defined]
    assert sub_cp2._parameters is not sub_cp1._parameters
    del sub_cp1, sub_cp2
    gc.collect()

    # 4b (`#1919-4b` #1–#7): `copyreg`, instance `__copy__`, 2-tuple reducer, `ListItemsSeq`, `@property __setstate__`, local `__reduce_ex__`, failed `__setstate__`
    copyreg.pickle(_V7CopyRegMod, _reduce_v7_copyreg_mod)
    try:
        crm = _V7CopyRegMod(8)
        patch_fused_resid_add_and_memset_sm103(crm, FusedResidMemsetConfig(override_foreign_forwards=True))
        crm_cp = copy.copy(crm)
        crm_dc = copy.deepcopy(crm)
        crm_pk = pickle.loads(pickle.dumps(crm))
        assert crm_cp.forward.__self__ is crm_cp and crm_cp._parameters is not crm._parameters  # type: ignore[attr-defined]
        assert crm_dc.forward.__self__ is crm_dc and crm_dc._parameters is not crm._parameters  # type: ignore[attr-defined]
        assert crm_pk.forward.__self__ is crm_pk and crm_pk._parameters is not crm._parameters  # type: ignore[attr-defined]
        for m_cr in (crm, crm_cp, crm_dc, crm_pk):
            unpatch_fused_resid_add_and_memset_sm103(m_cr)
    finally:
        copyreg.dispatch_table.pop(_V7CopyRegMod, None)

    inst_cp_m = _V7ClsWithCopy(8)
    inst_cp_m.__copy__ = lambda: inst_cp_m  # type: ignore[method-assign]
    unp_sib = _V7ClsWithCopy(8)
    unp_sib.__copy__ = lambda: unp_sib  # type: ignore[method-assign]
    assert copy.copy(inst_cp_m) is not inst_cp_m
    patch_fused_resid_add_and_memset_sm103(inst_cp_m, FusedResidMemsetConfig(override_foreign_forwards=True))
    inst_cp_out = copy.copy(inst_cp_m)
    assert inst_cp_out is not inst_cp_m and inst_cp_out.forward.__self__ is inst_cp_out  # type: ignore[attr-defined]
    assert copy.copy(unp_sib) is not unp_sib
    unpatch_fused_resid_add_and_memset_sm103(inst_cp_m)
    unpatch_fused_resid_add_and_memset_sm103(inst_cp_out)

    # Proactive `#1928-2a`: `@staticmethod`, `@classmethod`, & `functools.partialmethod` `__copy__` on both patched & unpatched siblings!
    import functools

    class _StaticCopyRMS(sm.RMSNorm):
        @staticmethod
        def __copy__(obj: "_StaticCopyRMS") -> "_StaticCopyRMS":
            y = _StaticCopyRMS.__new__(_StaticCopyRMS)
            y.__dict__.update(obj.__dict__)
            y.tag = 101  # type: ignore[attr-defined]
            return y

    class _ClassMethodCopyRMS(sm.RMSNorm):
        @classmethod
        def __copy__(cls, obj: "_ClassMethodCopyRMS") -> "_ClassMethodCopyRMS":
            y = cls.__new__(cls)
            y.__dict__.update(obj.__dict__)
            y.tag = 202  # type: ignore[attr-defined]
            return y

    class _PartialMethodCopyRMS(sm.RMSNorm):
        def _cp_impl(self, tag: int = 0) -> "_PartialMethodCopyRMS":
            y = _PartialMethodCopyRMS.__new__(_PartialMethodCopyRMS)
            y.__dict__.update(self.__dict__)
            y.tag = tag  # type: ignore[attr-defined]
            return y

        __copy__ = functools.partialmethod(_cp_impl, tag=303)  # type: ignore[assignment]

    for _DescCls, exp_tag in ((_StaticCopyRMS, 101), (_ClassMethodCopyRMS, 202), (_PartialMethodCopyRMS, 303)):
        dm_p = _DescCls(8)
        dm_u = _DescCls(8)
        patch_fused_resid_add_and_memset_sm103(dm_p, FusedResidMemsetConfig(override_foreign_forwards=True))
        dm_p_cp = copy.copy(dm_p)
        dm_u_cp = copy.copy(dm_u)
        assert getattr(dm_p_cp, "tag", None) == exp_tag and dm_p_cp.forward.__self__ is dm_p_cp  # type: ignore[attr-defined]
        assert getattr(dm_u_cp, "tag", None) == exp_tag and dm_u_cp is not dm_u
        unpatch_fused_resid_add_and_memset_sm103(dm_p)
        unpatch_fused_resid_add_and_memset_sm103(dm_p_cp)

    c2t = _V7CtorOnly2TupleRMS(8)
    patch_fused_resid_add_and_memset_sm103(c2t, FusedResidMemsetConfig(override_foreign_forwards=True))
    c2t_pk = pickle.loads(pickle.dumps(c2t))
    c2t_dc = copy.deepcopy(c2t)
    assert "_gb300_5b_patched" in c2t_pk.__dict__ and c2t_pk.forward.__self__ is c2t_pk  # type: ignore[attr-defined]
    assert "_gb300_5b_patched" in c2t_dc.__dict__ and c2t_dc.forward.__self__ is c2t_dc  # type: ignore[attr-defined]
    for m_c2 in (c2t, c2t_pk, c2t_dc):
        unpatch_fused_resid_add_and_memset_sm103(m_c2)

    lseq = _V7ListItemsSeq()
    lseq.append(sm.RMSNorm(8))
    patch_fused_resid_add_and_memset_sm103(lseq)
    lseq_cp = copy.copy(lseq)
    lseq_pk = pickle.loads(pickle.dumps(lseq))
    unpatch_fused_resid_add_and_memset_sm103(lseq)
    assert "_gb300_5b_orig_methods" in lseq_cp[0].__dict__
    assert "_gb300_5b_orig_methods" in lseq_pk[0].__dict__
    unpatch_fused_resid_add_and_memset_sm103(lseq_cp)
    unpatch_fused_resid_add_and_memset_sm103(lseq_pk)

    p_ss = _V7PropSetStateRMS(8)
    patch_fused_resid_add_and_memset_sm103(p_ss, FusedResidMemsetConfig(override_foreign_forwards=True))
    p_ss_pk = pickle.loads(pickle.dumps(p_ss))
    p_ss_dc = copy.deepcopy(p_ss)
    assert p_ss_pk.forward.__self__ is p_ss_pk and p_ss_dc.forward.__self__ is p_ss_dc  # type: ignore[attr-defined]
    for m_ps in (p_ss, p_ss_pk, p_ss_dc):
        unpatch_fused_resid_add_and_memset_sm103(m_ps)

    loc_m = sm.RMSNorm(8)
    loc_m.__reduce_ex__ = lambda proto=4: (sm.RMSNorm, (8,))  # type: ignore[method-assign]
    assert pickle.loads(pickle.dumps(loc_m)).shape if False else isinstance(pickle.loads(pickle.dumps(loc_m)), sm.RMSNorm)
    patch_fused_resid_add_and_memset_sm103(loc_m, FusedResidMemsetConfig(override_foreign_forwards=True))
    loc_pk = pickle.loads(pickle.dumps(loc_m))
    assert "_gb300_5b_patched" in loc_pk.__dict__
    unpatch_fused_resid_add_and_memset_sm103(loc_m)
    unpatch_fused_resid_add_and_memset_sm103(loc_pk)

    fail_m = _V7FailSetStateRMS(8)
    patch_fused_resid_add_and_memset_sm103(fail_m, FusedResidMemsetConfig(override_foreign_forwards=True))
    raw_fail = pickle.dumps(fail_m)
    n_refs_before = len(p5b._PATCHED_MODEL_REFS)
    _V7FailSetStateRMS.should_fail = True
    gc.disable()
    try:
        with pytest.raises(ValueError, match="intentional __setstate__ failure"):
            pickle.loads(raw_fail)
        assert len(p5b._PATCHED_MODEL_REFS) == n_refs_before
    finally:
        gc.enable()
        _V7FailSetStateRMS.should_fail = False
    unpatch_fused_resid_add_and_memset_sm103(fail_m)

    # 5a, 5b & `#1921-2a,2b`: Tokenized `_BoundPatchedMethod` (no recursion, no zombie fastpath, `u0` kept, deleted GDN2 fwd not resurrected)
    rn5 = sm.RMSNorm(8)
    u0_calls: list[str] = []
    f2_calls: list[str] = []
    orig_rn5_cls_fwd = sm.RMSNorm.forward
    rn5.forward = lambda x: (u0_calls.append("u0"), orig_rn5_cls_fwd(rn5, x))[1]  # type: ignore[method-assign]
    ra5 = _V6Wrap(rn5)
    rb5 = _V6Wrap(rn5)
    patch_fused_resid_add_and_memset_sm103(ra5, FusedResidMemsetConfig(override_foreign_forwards=True))
    bm1_rn = rn5.forward
    rn5.forward = lambda x: (f2_calls.append("f2"), bm1_rn(x))[1]  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(rb5, FusedResidMemsetConfig(override_foreign_forwards=True))
    _ = ra5(torch.ones(1, 8))
    assert f2_calls == ["f2"] and u0_calls == ["u0"]
    f2_calls.clear()
    u0_calls.clear()
    unpatch_fused_resid_add_and_memset_sm103(rb5)
    unpatch_fused_resid_add_and_memset_sm103(ra5)
    _ = rn5(torch.ones(1, 8))
    assert f2_calls == ["f2"] and u0_calls == ["u0"]

    pe_z = vm.PromptPatchEmbed(16)
    ra_pe = _V6Wrap(pe_z)
    rb_pe = _V6Wrap(pe_z)
    patch_fused_resid_add_and_memset_sm103(ra_pe, FusedResidMemsetConfig(override_foreign_forwards=True))
    bm1_pe = pe_z.forward
    pe_z.forward = lambda *a, **kw: bm1_pe(*a, **kw)  # type: ignore[method-assign]
    patch_fused_resid_add_and_memset_sm103(rb_pe, FusedResidMemsetConfig(override_foreign_forwards=True))
    unpatch_fused_resid_add_and_memset_sm103(rb_pe)
    unpatch_fused_resid_add_and_memset_sm103(ra_pe)
    assert len(p5b._PATCHED_MODEL_REFS) == 0
    pe_hits: list[bool] = []
    orig_pe_add = p5b.patch_embed_frame_add
    p5b.patch_embed_frame_add = lambda *a, **kw: (pe_hits.append(True), orig_pe_add(*a, **kw))[1]  # type: ignore[assignment]
    try:
        _ = pe_z(torch.randn(1, 2, 3, 16, 16), torch.zeros(1, 1, 16, 16))
        assert pe_hits == []
    finally:
        p5b.patch_embed_frame_add = orig_pe_add  # type: ignore[assignment]

    mx = gdn2.FrameChunkGatedDeltaNet2(64, n_heads=2, head_dim=32)
    gdn_f_calls: list[str] = []
    mx.forward = lambda *a, **kw: gdn_f_calls.append("foreign")  # type: ignore[method-assign]
    ra_mx = _V6Wrap(mx)
    rb_mx = _V6Wrap(mx)
    patch_fused_resid_add_and_memset_sm103(ra_mx, FusedResidMemsetConfig(override_foreign_forwards=True))
    del mx.forward
    patch_fused_resid_add_and_memset_sm103(rb_mx, FusedResidMemsetConfig(override_foreign_forwards=True))
    assert mx.__dict__["_gb300_5b_orig_methods"]["forward"] is None
    assert "_gb300_5b_prev_user_gdn2_fwd" not in mx.__dict__
    unpatch_fused_resid_add_and_memset_sm103(rb_mx)
    unpatch_fused_resid_add_and_memset_sm103(ra_mx)
    assert "forward" not in mx.__dict__ and gdn_f_calls == []

    # 6a, 6b, 6c & `#1921-1` & `#1921-4`: Replica/scope/submodule-copy policy isolation
    sh_6a = sm.RMSNorm(8)
    sh_6a.forward = lambda x: sm.RMSNorm.forward(sh_6a, x)  # type: ignore[method-assign]
    ra_6a = _V6Wrap(sh_6a)
    patch_fused_resid_add_and_memset_sm103(ra_6a, FusedResidMemsetConfig(override_foreign_forwards=True))
    rep_6a = _replicate_tree(ra_6a)
    rb_6a = _V6Wrap(sh_6a)
    patch_fused_resid_add_and_memset_sm103(rb_6a, FusedResidMemsetConfig(override_foreign_forwards=False))
    del ra_6a
    gc.collect()
    with p5b._module_execution_scope(rep_6a):
        via_root_6a = p5b._should_run_patched_module(rep_6a.child, "enable_rmsnorm_zero_memset", "forward", sm.RMSNorm)
    direct_6a = p5b._should_run_patched_module(rep_6a.child, "enable_rmsnorm_zero_memset", "forward", sm.RMSNorm)
    assert via_root_6a is True and direct_6a is True
    unpatch_fused_resid_add_and_memset_sm103(rb_6a)
    del rep_6a
    gc.collect()

    sh_6b = sm.RMSNorm(8)
    sh_6b.forward = lambda x: sm.RMSNorm.forward(sh_6b, x)  # type: ignore[method-assign]
    ra_6b = _V6Wrap(sh_6b)
    patch_fused_resid_add_and_memset_sm103(
        ra_6b, FusedResidMemsetConfig(enable_rmsnorm_zero_memset=True, override_foreign_forwards=True)
    )
    patch_fused_resid_add_and_memset_sm103(
        sh_6b, FusedResidMemsetConfig(enable_rmsnorm_zero_memset=False, override_foreign_forwards=False)
    )
    with p5b.patched_execution_scope():
        before_sc = p5b._should_run_patched_module(sh_6b, "enable_rmsnorm_zero_memset", "forward", sm.RMSNorm)
        with p5b._module_execution_scope(sh_6b):
            inside_sc = p5b._should_run_patched_module(sh_6b, "enable_rmsnorm_zero_memset", "forward", sm.RMSNorm)
    assert before_sc is False and inside_sc is False
    unpatch_fused_resid_add_and_memset_sm103(sh_6b)
    unpatch_fused_resid_add_and_memset_sm103(ra_6b)

    r12 = _V6Wrap(sm.RMSNorm(8))
    patch_fused_resid_add_and_memset_sm103(r12)
    rep12 = _replicate_tree(r12)
    cp_rep12 = copy.copy(rep12)
    unpatch_fused_resid_add_and_memset_sm103(cp_rep12)
    assert "_gb300_5b_orig_methods" in rep12.child.__dict__
    unpatch_fused_resid_add_and_memset_sm103(r12)

    sh_cnx = vm.ConvNeXtBlock2D(8)
    r_a1 = _V6Wrap(sh_cnx)
    patch_fused_resid_add_and_memset_sm103(
        r_a1,
        FusedResidMemsetConfig(
            enable_convnext_epilogues=True,
            enable_memset_eliminators=False,
            override_foreign_forwards=False,
        ),
    )
    sub_cp_1 = copy.copy(r_a1.child)
    sub_dc_from_cp = copy.deepcopy(sub_cp_1)
    sub_pk_from_cp = pickle.loads(pickle.dumps(sub_cp_1))
    sub_dc_direct = copy.deepcopy(r_a1.child)
    sub_pk_direct = pickle.loads(pickle.dumps(r_a1.child))
    for det_sub in (sub_cp_1, sub_dc_from_cp, sub_pk_from_cp, sub_dc_direct, sub_pk_direct):
        assert p5b._resolve_direct_submodule_entry(det_sub) is not None
        assert p5b._should_run_patched_module(det_sub, "enable_memset_eliminators", "forward", vm.ConvNeXtBlock2D) is False

    r_b1 = _V6Wrap(sh_cnx)
    patch_fused_resid_add_and_memset_sm103(
        r_b1,
        FusedResidMemsetConfig(enable_convnext_epilogues=True, enable_memset_eliminators=True),
    )
    with p5b._module_execution_scope(sub_cp_1):
        assert p5b._is_feature_enabled_for_call("enable_memset_eliminators", sub_cp_1.norm.weight) is False
    unpatch_fused_resid_add_and_memset_sm103(r_b1)
    unpatch_fused_resid_add_and_memset_sm103(r_a1)
    del sub_cp_1, sub_dc_from_cp, sub_pk_from_cp, sub_dc_direct, sub_pk_direct
    gc.collect()

    # Concurrent `_replicate_for_data_parallel` vs `unpatch` lock safety (`#1919-6c`)
    for _ in range(8):
        r_race = _V6Wrap(sm.RMSNorm(8))
        patch_fused_resid_add_and_memset_sm103(r_race)
        barrier = threading.Barrier(2)
        reps_out: list[nn.Module] = []

        def _t_rep() -> None:
            barrier.wait()
            reps_out.append(r_race._replicate_for_data_parallel())

        def _t_unp() -> None:
            barrier.wait()
            unpatch_fused_resid_add_and_memset_sm103(r_race)

        t1 = threading.Thread(target=_t_rep)
        t2 = threading.Thread(target=_t_unp)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert len(p5b._ALL_LIVE_REPLICA_ROOTS) == 0
        del reps_out, r_race
    gc.collect()

    # Verify all 10 split wrapper/Function pairs preserve exact `<Name>Backward` autograd node names
    for pub_name, raw_name in (
        ("_GDN2XPoolAndSalienceFn", "_RawGDN2XPoolAndSalienceFn"),
        ("_GDN2XPoolFusedFn", "_RawGDN2XPoolFusedFn"),
        ("_GDN2SalienceDeferDxFn", "_RawGDN2SalienceDeferDxFn"),
        ("_EagerRMSNormZmFn", "_RawEagerRMSNormZmFn"),
        ("_EagerAddRMSNormZmFn", "_RawEagerAddRMSNormZmFn"),
        ("_EagerHyenaFFTConv2dZmFn", "_RawEagerHyenaFFTConv2dZmFn"),
        ("_EagerFGNGNGeluZmFn", "_RawEagerFGNGNGeluZmFn"),
        ("_EagerFGNPS2ZmFn", "_RawEagerFGNPS2ZmFn"),
        ("_EagerFGNAddZmFn", "_RawEagerFGNAddZmFn"),
        ("_EagerFGNDW3x3ZmFn", "_RawEagerFGNDW3x3ZmFn"),
    ):
        pub_cls = getattr(p5b, pub_name)
        raw_cls = getattr(p5b, raw_name)
        assert not issubclass(pub_cls, torch.autograd.Function)
        assert issubclass(raw_cls, torch.autograd.Function)
        assert raw_cls.__name__ == pub_name
        assert raw_cls._backward_cls.__name__ == f"{pub_name}Backward"



