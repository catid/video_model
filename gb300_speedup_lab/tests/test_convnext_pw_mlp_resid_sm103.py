"""Tests for `gb300_speedup_lab/loss_corr/convnext_pw_mlp_resid_sm103.py` (sm_103 ConvNeXt pointwise MLP + resid).

CPU:  CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -q gb300_speedup_lab/tests/test_convnext_pw_mlp_resid_sm103.py
GPU:  gb300_speedup_lab/infra/gpu_lock.sh -- "$GB300_PYTHON" -m pytest -q gb300_speedup_lab/tests/test_convnext_pw_mlp_resid_sm103.py -k "gpu and not offline"
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn as nn

import gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103 as cnx

HAS_CUDA = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")


def _w(C, MID, dtype=torch.float32, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    w1 = (torch.randn(MID, C, 1, 1, generator=g) * C ** -0.5).to(device=device, dtype=dtype)
    w2 = (torch.randn(C, MID, 1, 1, generator=g) * MID ** -0.5).to(device=device, dtype=dtype)
    return w1, w2


def _scratch_base() -> str:
    if os.path.isdir("/dev/shm"):
        return "/dev/shm"
    p = "/home/catid/gb300_runs/cnx103/scratch"
    os.makedirs(p, exist_ok=True)
    return p


# -----------------------------------------------------------------------------
# CPU: reference math == upstream kernel math (fast rational erf GELU, quantization points)
# -----------------------------------------------------------------------------


def test_cpu_fast_gelu_matches_erf_within_upstream_bound():
    z = torch.linspace(-8, 8, 20001, dtype=torch.float64)
    a, gp = cnx._gelu_fast_exact_torch(z)
    a_ref = torch.nn.functional.gelu(z)
    zz = z.clone().requires_grad_(True)
    torch.nn.functional.gelu(zz).sum().backward()
    assert (a - a_ref).abs().max().item() < 5e-7
    assert (gp - zz.grad).abs().max().item() < 5e-6


@pytest.mark.parametrize("C,MID", [(64, 128), (32, 64), (64, 64), (32, 128)])
def test_cpu_fp64_gradcheck_op(C, MID, monkeypatch):
    monkeypatch.setitem(cnx._CODE_TO_DTYPE, 3, torch.float64)
    d = torch.float64
    g = torch.Generator().manual_seed(1)
    h = torch.randn(2, C, 3, 2, generator=g, dtype=d).requires_grad_(True)
    x = torch.randn(2, C, 3, 2, generator=g, dtype=d).requires_grad_(True)
    w1, w2 = _w(C, MID, d)
    w1.requires_grad_(True)
    w2.requires_grad_(True)
    for mode in (1, 2):
        f = lambda a, b, u, v: cnx._cnx_fwd_op(a, b, u, v, mode, 3, False)  # noqa: E731
        assert torch.autograd.gradcheck(f, (h, x, w1, w2), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_cpu_opcheck_fake_singleton_zero_m_and_validation(monkeypatch):
    d = torch.float64
    monkeypatch.setitem(cnx._CODE_TO_DTYPE, 3, torch.float64)
    h = torch.randn(2, 64, 3, 4, dtype=d).requires_grad_(True)
    x = torch.randn(2, 64, 3, 4, dtype=d).requires_grad_(True)
    w1, w2 = _w(64, 128, d)
    torch.library.opcheck(torch.ops.gb300_cnx103.pw_mlp_resid_fwd.default, (h, x, w1.requires_grad_(), w2.requires_grad_(), 1, 3, False))
    hc = h.detach().to(memory_format=torch.channels_last)
    dy = torch.randn_like(hc)
    torch.library.opcheck(
        torch.ops.gb300_cnx103.pw_mlp_resid_bwd.default,
        (dy, hc, w1.detach(), w2.detach(), 1, 3, True, True, False, True, False, False),
    )

    # #1527 [P1]-3: singleton H=W=1 real vs fake stride parity in both NCHW and channels_last
    for cl in (False, True):
        mf = torch.channels_last if cl else torch.contiguous_format
        h11 = torch.randn(16, 32, 1, 1, dtype=d).to(memory_format=mf).requires_grad_(True)
        x11 = torch.randn(16, 32, 1, 1, dtype=d).to(memory_format=mf).requires_grad_(True)
        u1, u2 = _w(32, 64, d)
        torch.library.opcheck(torch.ops.gb300_cnx103.pw_mlp_resid_fwd.default, (h11, x11, u1.requires_grad_(), u2.requires_grad_(), 1, 3, cl))
        torch.library.opcheck(
            torch.ops.gb300_cnx103.pw_mlp_resid_bwd.default,
            (x11.detach(), h11.detach(), u1.detach(), u2.detach(), 1, 3, True, True, True, cl, cl, cl),
        )

    # #1527 [P1]-2 & #1579 [P2]: empty M == 0 AND C == 0 across all 8 (needs_dh, needs_dw1, needs_dw2) combos and both layouts
    from torch._subclasses.fake_tensor import FakeTensorMode as _FTM

    for cl in (False, True):
        mf = torch.channels_last if cl else torch.contiguous_format
        for h_sh, w1_sh, w2_sh in (((0, 64, 4, 4), (128, 64, 1, 1), (64, 128, 1, 1)), ((2, 0, 4, 4), (128, 0, 1, 1), (0, 128, 1, 1))):
            hz = torch.empty(h_sh, dtype=torch.float32, memory_format=mf)
            dyz = torch.empty(h_sh, dtype=torch.float32, memory_format=mf)
            wz1 = torch.empty(w1_sh, dtype=torch.float32)
            wz2 = torch.empty(w2_sh, dtype=torch.float32)
            yz = cnx._cnx_fwd_op(hz, dyz, wz1, wz2, 1, 0, cl)
            with _FTM():
                yz_f = cnx._cnx_fwd_op(
                    torch.empty(h_sh, dtype=torch.float32, memory_format=mf),
                    torch.empty(h_sh, dtype=torch.float32, memory_format=mf),
                    torch.empty(w1_sh, dtype=torch.float32),
                    torch.empty(w2_sh, dtype=torch.float32),
                    1, 0, cl,
                )
                assert yz.shape == yz_f.shape and yz.stride() == yz_f.stride()
            for ndh, nd1, nd2 in itertools.product((False, True), repeat=3):
                dh_z, dw1_z, dw2_z = cnx._cnx_bwd_op(dyz, hz, wz1, wz2, 1, 0, ndh, nd1, nd2, cl, cl, cl)
                assert (dh_z.shape == hz.shape and dh_z.stride() == hz.stride()) if ndh else (dh_z.numel() == 0)
                assert (dw1_z.shape == wz1.shape) if nd1 else (dw1_z.numel() == 0)
                assert (dw2_z.shape == wz2.shape) if nd2 else (dw2_z.numel() == 0)

    # #1527 [P1]-4: op-boundary shape/device/dtype/mode guards in both real and FakeTensorMode
    from torch._subclasses.fake_tensor import FakeTensorMode

    bad_x = torch.randn(2, 64, 1, 1, dtype=d)
    for use_fake in (False, True):
        ctx = FakeTensorMode(allow_non_fake_inputs=True) if use_fake else copy.deepcopy(torch.no_grad())
        with ctx:
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_fwd(h.detach(), bad_x, w1.detach(), w2.detach(), 1, 1, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_bwd(bad_x, h.detach(), w1.detach(), w2.detach(), 1, 1, True, True, True, False, False, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_fwd(h.detach(), x.detach(), w1.detach()[:, :32], w2.detach(), 1, 1, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_fwd(h.detach(), x.detach(), w1.detach(), w2.detach(), 99, 1, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_fwd(h.detach(), x.detach(), w1.detach(), w2.detach(), 1, 99, False)
            with pytest.raises(ValueError):
                torch.ops.gb300_cnx103.pw_mlp_resid_fwd(h.detach(), x.detach().to("meta"), w1.detach(), w2.detach(), 1, 1, False)
            # #1580 2B: float8_* dtypes rejected consistently in both real and fake ops
            if hasattr(torch, "float8_e8m0fnu"):
                fp8_z = torch.empty(0, 64, 4, 4, dtype=torch.float8_e8m0fnu)
                w1_fp8 = torch.empty(128, 64, 1, 1, dtype=torch.float8_e8m0fnu)
                w2_fp8 = torch.empty(64, 128, 1, 1, dtype=torch.float8_e8m0fnu)
                with pytest.raises(ValueError):
                    torch.ops.gb300_cnx103.pw_mlp_resid_bwd(fp8_z, fp8_z, w1_fp8, w2_fp8, 1, 1, True, True, True, False, False, False)

    with FakeTensorMode():
        hh = torch.empty(4, 64, 8, 8, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        ww1 = torch.empty(128, 64, 1, 1)
        ww2 = torch.empty(64, 128, 1, 1)
        y = torch.ops.gb300_cnx103.pw_mlp_resid_fwd(hh, hh, ww1, ww2, 1, 1, True)
        assert y.shape == hh.shape and y.dtype == torch.bfloat16 and y.stride() == hh.stride()
        dh, d1, d2 = torch.ops.gb300_cnx103.pw_mlp_resid_bwd(hh, hh, ww1, ww2, 1, 1, True, True, True, True, False, False)
        assert dh.shape == hh.shape and dh.stride() == hh.stride() and d1.shape == ww1.shape and d2.shape == ww2.shape


def test_cpu_dropin_defers_to_upstream_off_gpu_and_patch_roundtrip():
    from second_opt.vos import fused_gn_gelu as fgn
    from second_opt.vos.models import ConvNeXtBlock2D

    orig = fgn.fused_convnext_pw_mlp_resid
    h = torch.randn(2, 64, 4, 4)
    x = torch.randn(2, 64, 4, 4)
    w1, w2 = _w(64, 128)
    y0 = orig(h, x, w1, w2, gelu_approximate="none")
    assert cnx.patch_convnext_pw_mlp_resid_sm103() is True
    try:
        assert cnx.patch_convnext_pw_mlp_resid_sm103() is False  # idempotent
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(fgn.fused_convnext_pw_mlp_resid)
        y1 = fgn.fused_convnext_pw_mlp_resid(h, x, w1, w2, gelu_approximate="none")
        assert torch.equal(y0, y1)  # CPU -> exact upstream fallback
        blk = ConvNeXtBlock2D(64, expand=2)
        torch.manual_seed(0)
        inp = torch.randn(2, 64, 5, 5)
        out = blk(inp)
        assert out.shape == inp.shape
        with pytest.raises(ValueError):
            cnx.fused_convnext_pw_mlp_resid_sm103(h, x[:, :32], w1, w2)
    finally:
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
    assert fgn.fused_convnext_pw_mlp_resid is orig
    assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is False


def test_cpu_gen9_module_global_swap_saved_ref_and_foreign_wrapper():
    import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as g9
    from second_opt.vos import fused_gn_gelu as fgn

    orig_g9 = g9.triton_convnext_pw_mlp_resid
    orig_fgn = fgn.fused_convnext_pw_mlp_resid
    h = torch.randn(1, 64, 4, 4)
    w1, w2 = _w(64, 128)
    ref_out = orig_g9(h, h, w1, w2)
    ref_fgn = orig_fgn(h, h, w1, w2, gelu_approximate="none")

    # Direct call before patch works cleanly without AttributeError
    torch.testing.assert_close(cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h, h, w1, w2), ref_out)

    assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is True
    saved_g9 = g9.triton_convnext_pw_mlp_resid
    saved_fgn = fgn.fused_convnext_pw_mlp_resid
    try:
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(saved_g9)
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(saved_fgn)
        assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is False
        torch.testing.assert_close(g9.triton_convnext_pw_mlp_resid(h, h, w1, w2), ref_out)
    finally:
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
    assert g9.triton_convnext_pw_mlp_resid is orig_g9 and fgn.fused_convnext_pw_mlp_resid is orig_fgn
    assert not cnx.is_patched_convnext_pw_mlp_resid_sm103(saved_g9)
    # #1527 [P2]-2: saved references captured while patched continue to work after unpatch
    torch.testing.assert_close(saved_g9(h, h, w1, w2), ref_out)
    torch.testing.assert_close(saved_fgn(h, h, w1, w2, gelu_approximate="none"), ref_fgn)

    # #1579 [P1]-3: reinstalling a disarmed captured wrapper & repatching unwraps cleanly (zero RecursionError),
    # and GC after unpatch never collides with newly allocated foreign lambdas.
    import functools
    import gc

    fgn.fused_convnext_pw_mlp_resid = saved_fgn
    g9.triton_convnext_pw_mlp_resid = saved_g9
    try:
        assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is True
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(fgn.fused_convnext_pw_mlp_resid)
        torch.testing.assert_close(fgn.fused_convnext_pw_mlp_resid(h, h, w1, w2, gelu_approximate="none"), ref_fgn)
        torch.testing.assert_close(g9.triton_convnext_pw_mlp_resid(h, h, w1, w2), ref_out)
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
        assert fgn.fused_convnext_pw_mlp_resid is orig_fgn and g9.triton_convnext_pw_mlp_resid is orig_g9
    finally:
        fgn.fused_convnext_pw_mlp_resid = orig_fgn
        g9.triton_convnext_pw_mlp_resid = orig_g9

    del saved_fgn, saved_g9
    assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is True
    assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
    gc.collect()
    fresh_lams = [lambda *a, **kw: orig_fgn(*a, **kw) for _ in range(32)]
    fgn.fused_convnext_pw_mlp_resid = fresh_lams[0]
    try:
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is False
        assert fgn.fused_convnext_pw_mlp_resid is fresh_lams[0]
        assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=False) is True
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
        assert fgn.fused_convnext_pw_mlp_resid is fresh_lams[0]
    finally:
        fgn.fused_convnext_pw_mlp_resid = orig_fgn

    # #1530 / #1566 / #1579: @functools.wraps foreign wrapper over patched globals -> unpatch -> repatch -> unpatch
    assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is True
    inner_g9 = g9.triton_convnext_pw_mlp_resid
    inner_fgn = fgn.fused_convnext_pw_mlp_resid
    foreign_g9 = functools.wraps(inner_g9)(lambda a, b, u, v: inner_g9(a, b, u, v))
    foreign_fgn = functools.wraps(inner_fgn)(lambda a, b, u, v, **kw: inner_fgn(a, b, u, v, **kw))
    g9.triton_convnext_pw_mlp_resid = foreign_g9
    fgn.fused_convnext_pw_mlp_resid = foreign_fgn
    try:
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
        assert g9.triton_convnext_pw_mlp_resid is foreign_g9 and fgn.fused_convnext_pw_mlp_resid is foreign_fgn
        torch.testing.assert_close(g9.triton_convnext_pw_mlp_resid(h, h, w1, w2), ref_out)
        torch.testing.assert_close(fgn.fused_convnext_pw_mlp_resid(h, h, w1, w2, gelu_approximate="none"), ref_fgn)
        assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True) is True
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(g9.triton_convnext_pw_mlp_resid)
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(fgn.fused_convnext_pw_mlp_resid)
        torch.testing.assert_close(g9.triton_convnext_pw_mlp_resid(h, h, w1, w2), ref_out)
        torch.testing.assert_close(fgn.fused_convnext_pw_mlp_resid(h, h, w1, w2, gelu_approximate="none"), ref_fgn)
        assert cnx.unpatch_convnext_pw_mlp_resid_sm103() is True
        assert g9.triton_convnext_pw_mlp_resid is foreign_g9
        assert fgn.fused_convnext_pw_mlp_resid is foreign_fgn
    finally:
        g9.triton_convnext_pw_mlp_resid = orig_g9
        fgn.fused_convnext_pw_mlp_resid = orig_fgn

    assert cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=False) is True
    try:
        assert cnx.is_patched_convnext_pw_mlp_resid_sm103(fgn.fused_convnext_pw_mlp_resid)
        assert g9.triton_convnext_pw_mlp_resid is orig_g9
    finally:
        cnx.unpatch_convnext_pw_mlp_resid_sm103()

    # #1580 1B: temporary spy -> patch -> unpatch -> restore orig -> direct call never invokes dead spy
    spy_hits = []
    fgn.fused_convnext_pw_mlp_resid = lambda a, b, u, v, **kw: (spy_hits.append("dead_spy"), orig_fgn(a, b, u, v, **kw))[1]
    g9.triton_convnext_pw_mlp_resid = lambda a, b, u, v: (spy_hits.append("dead_g9"), orig_g9(a, b, u, v))[1]
    try:
        cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True)
        cnx.unpatch_convnext_pw_mlp_resid_sm103()
    finally:
        fgn.fused_convnext_pw_mlp_resid = orig_fgn
        g9.triton_convnext_pw_mlp_resid = orig_g9
    spy_hits.clear()
    _ = cnx.fused_convnext_pw_mlp_resid_sm103(h, h, w1, w2)
    _ = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h, h, w1, w2)
    assert spy_hits == []


def test_cpu_gen9_adapter_contract_and_guards():
    """#1514 & #1527: Gen 9 adapter derives dtype/layout from `x`, restricts to C=64/MID=128, and guards shapes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as g9

    w1, w2 = _w(64, 128)
    h = torch.randn(2, 64, 4, 4)
    x = torch.randn(2, 64, 4, 4)
    assert not cnx._supported(h, x, w1[:, :32], w2, torch.bfloat16)
    assert not cnx._supported(h, x, w1, w2[:32], torch.bfloat16)
    # _gen9_out_channels_last matches g9._target_4d_memory_format across edge shapes (incl. 1x1 and padded N=1 view)
    for sh in ((4, 64, 16, 16), (1, 64, 16, 16), (4, 64, 1, 1), (4, 64, 1, 8), (4, 64, 8, 1)):
        for mf in (torch.contiguous_format, torch.channels_last):
            t = torch.empty(sh, memory_format=mf)
            assert cnx._gen9_out_channels_last(t) == (g9._target_4d_memory_format(t) == torch.channels_last)
    pad = torch.empty(2, 10, 8, 64)[:, :8, :, :].permute(0, 3, 1, 2)[:1]
    assert cnx._gen9_out_channels_last(pad) == (g9._target_4d_memory_format(pad) == torch.channels_last)

    if HAS_CUDA:
        with FakeTensorMode(allow_non_fake_inputs=False):
            hc = torch.empty(4, 64, 16, 16, device="cuda", dtype=torch.bfloat16)  # NCHW
            xc = torch.empty(4, 64, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
            a1 = torch.empty(128, 64, 1, 1, device="cuda")
            a2 = torch.empty(64, 128, 1, 1, device="cuda")
            y = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(hc, xc, a1, a2)
            assert y.dtype == torch.bfloat16
            assert (y.stride(1) == 1) == (g9._target_4d_memory_format(xc) == torch.channels_last)
            hf = torch.empty(4, 64, 16, 16, device="cuda", dtype=torch.float32)  # FP32 GN output, bf16 residual
            y2 = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(hf, xc, a1, a2)
            assert y2.dtype == torch.bfloat16
            # (h bf16, x fp32) with autocast off -> Gen 9 returns fp32
            xf = torch.empty(4, 64, 16, 16, device="cuda", dtype=torch.float32)
            y3 = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(hc, xf, a1, a2)
            assert y3.dtype == torch.float32


def test_cpu_fullgraph_compile():
    """Cold `torch.compile(fullgraph=True, backend='aot_eager')` incl. `mark_dynamic(x, 0)` (#1579 [P1]-1)."""
    torch._dynamo.reset()
    w1, w2 = _w(64, 128, torch.float32)
    w1.requires_grad_(True)
    w2.requires_grad_(True)
    for cl in (False, True):
        mf = torch.channels_last if cl else torch.contiguous_format
        h = torch.randn(16, 64, 1, 1).to(memory_format=mf).requires_grad_(True)
        x = torch.randn(16, 64, 1, 1).to(memory_format=mf).requires_grad_(True)
        fn = torch.compile(lambda a, b, u, v: cnx._cnx_fwd_op(a, b, u, v, 1, 0, cl), backend="aot_eager", fullgraph=True)
        y = fn(h, x, w1, w2)
        y_ref = cnx._cnx_fwd_op(h.detach(), x.detach(), w1.detach(), w2.detach(), 1, 0, cl)
        assert y.stride() == y_ref.stride()
        torch.testing.assert_close(y, y_ref)
        y.sum().backward()
        assert h.grad is not None and h.grad.stride() == h.stride()
        w1.grad = w2.grad = None

    # Dynamic batch `mark_dynamic(_, 0)` across custom op, drop-in, and Gen 9 adapter
    for wrapper in (
        lambda a, b, u, v: cnx._cnx_fwd_op(a, b, u, v, 1, 0, True),
        lambda a, b, u, v: cnx.fused_convnext_pw_mlp_resid_sm103(a, b, u, v),
        lambda a, b, u, v: cnx._gen9_triton_convnext_pw_mlp_resid_sm103(a, b, u, v),
    ):
        cfn = torch.compile(wrapper, backend="aot_eager", fullgraph=True)
        for bs in (2, 5):
            hd = torch.randn(bs, 64, 4, 4).to(memory_format=torch.channels_last).requires_grad_(True)
            xd = torch.randn(bs, 64, 4, 4).to(memory_format=torch.channels_last).requires_grad_(True)
            torch._dynamo.mark_dynamic(hd, 0)
            torch._dynamo.mark_dynamic(xd, 0)
            yd = cfn(hd, xd, w1, w2)
            assert yd.shape == hd.shape
            yd.sum().backward()
            w1.grad = w2.grad = None


def test_cpu_composes_with_gen9_convnext_patch_any_order():
    """Gen 9 `_g9_convnext_s2_forward` and our module-attr patch compose cleanly in any order."""
    from second_opt.vos import fused_gn_gelu as fgn
    from second_opt.vos.models import ConvNeXtBlock2D

    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )

    m = nn.Sequential(ConvNeXtBlock2D(64, expand=2), ConvNeXtBlock2D(32, expand=2))
    orig = fgn.fused_convnext_pw_mlp_resid
    for order in ("cnx_first", "gen9_first"):
        mm = copy.deepcopy(m)
        if order == "cnx_first":
            cnx.patch_convnext_pw_mlp_resid_sm103()
            patch_gen9_decoder_2tap_ic2_fast(mm)
        else:
            patch_gen9_decoder_2tap_ic2_fast(mm)
            cnx.patch_convnext_pw_mlp_resid_sm103()
        try:
            assert cnx.is_patched_convnext_pw_mlp_resid_sm103(fgn.fused_convnext_pw_mlp_resid)
            inp = torch.randn(1, 64, 4, 4)
            torch.testing.assert_close(mm[0](inp), m[0](inp))
        finally:
            cnx.unpatch_convnext_pw_mlp_resid_sm103()
            unpatch_gen9_decoder_2tap_ic2_fast(mm)
        assert fgn.fused_convnext_pw_mlp_resid is orig


# -----------------------------------------------------------------------------
# Offline sm_103a spill / SMEM audit (100% bijection with reachable specializations)
# -----------------------------------------------------------------------------


def _audit_specs():
    import triton.language as tl  # noqa: F401

    specs = []
    c = cnx.CFG
    for pf in (True, False):
        tag = "" if pf else "_nopf"
        for dt in ("*bf16", "*fp16"):
            for C, MID in ((64, 128), (32, 64), (64, 64), (32, 128)):
                for g in (1, 2):
                    specs.append((
                        f"fwd{tag}_{dt[1:]}_c{C}_m{MID}_g{g}", cnx._cnx_fwd_kernel,
                        {"h_ptr": dt, "x_ptr": dt, "w1_ptr": dt, "w2_ptr": dt, "y_ptr": dt, "M": "i32", "NUM_CTAS": "i32"},
                        {"C": C, "MID": MID, "BM": c["fwd_bm"], "GELU_MODE": g, "STAGES": c["fwd_stages"], "PREFETCH": pf},
                        c["fwd_warps"],
                    ))
                    bk = cnx._cnx_bwd_split_kernel
                    for dh_dt in ("*bf16", "*fp16", "*fp32"):
                        if pf and dh_dt == "*fp32" and g == 2:
                            continue  # _cnx_bwd_triton disables PREFETCH on (dh_dtype==fp32, mode==tanh) for 0 spills
                        for dw in (True, False):
                            specs.append((
                                f"bwd{tag}_{dt[1:]}_dh{dh_dt[1:]}_c{C}_m{MID}_g{g}_dh1_dw{int(dw)}", bk,
                                {"h_ptr": dt, "dy_ptr": dt, "w1_ptr": dt, "w2_ptr": dt, "dh_ptr": dh_dt,
                                 "dw1p_ptr": "*fp32", "dw2p_ptr": "*fp32", "M": "i32", "NUM_CTAS": "i32"},
                                {"C": C, "MID": MID, "BM": c["bwd_bm"], "GELU_MODE": g, "NEEDS_DH": True,
                                 "NEEDS_DW": dw, "STAGES": c["bwd_stages"], "PREFETCH": pf},
                                c["bwd_warps"],
                            ))
                    specs.append((
                        f"bwd{tag}_{dt[1:]}_c{C}_m{MID}_g{g}_dh0_dw1", bk,
                        {"h_ptr": dt, "dy_ptr": dt, "w1_ptr": dt, "w2_ptr": dt, "dh_ptr": dt,
                         "dw1p_ptr": "*fp32", "dw2p_ptr": "*fp32", "M": "i32", "NUM_CTAS": "i32"},
                        {"C": C, "MID": MID, "BM": c["bwd_bm"], "GELU_MODE": g, "NEEDS_DH": False,
                         "NEEDS_DW": True, "STAGES": c["bwd_stages"], "PREFETCH": pf},
                        c["bwd_warps"],
                    ))
    for o1 in ("*fp32", "*bf16", "*fp16"):
        for o2 in ("*fp32", "*bf16", "*fp16"):
            specs.append((
                f"reduce_{o1[1:]}_{o2[1:]}", cnx._cnx_reduce_kernel,
                {"p1_ptr": "*fp32", "p2_ptr": "*fp32", "o1_ptr": o1, "o2_ptr": o2, "NP": "i32", "NE": "i32"},
                {"BLOCK": 256, "RP": 8}, 4,
            ))
    out = []
    for name, fn, sig, cexpr, nw in specs:
        attrs = {}
        for k, ty in sig.items():
            if ty.startswith("*") or k in ("M", "NE"):
                attrs[(fn.arg_names.index(k),)] = [["tt.divisibility", 16]]
        out.append((name, fn, sig, cexpr, nw, attrs))
    return out


def _audit_worker(indices: list[int]) -> dict[str, dict]:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    target = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")
    reg_re = re.compile(r"Used (\d+) registers")
    all_specs = _audit_specs()
    out: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(dir=_scratch_base()) as td:
        for idx in indices:
            name, fn, sig, cexpr, nw, attrs = all_specs[idx]
            ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexpr, attrs=attrs), target=target,
                                options={"num_warps": nw})
            smem = int(ck.metadata.shared)
            assert smem <= 99 * 1024, (name, smem)
            p = os.path.join(td, name + ".ptx")
            with open(p, "w") as f:
                f.write(ck.asm["ptx"])
            r = subprocess.run([ptxas, "--gpu-name=sm_103a", "-v", "--regAllocOptLevel=2", p, "-o", os.devnull],
                               capture_output=True, text=True, timeout=180)
            assert r.returncode == 0, (name, r.stderr)
            m = spill_re.search(r.stderr)
            assert m is not None, (name, r.stderr)
            st, ld = int(m.group(1)), int(m.group(2))
            g = reg_re.search(r.stderr)
            entry = {"spill_st": st, "spill_ld": ld, "regs": int(g.group(1)) if g else -1,
                     "smem": smem, "tcgen05": ("tcgen05" in ck.asm["ptx"])}
            assert st == 0 and ld == 0, (name, entry)
            out[name] = entry
    return out


@pytest.mark.skipif(not cnx._HAS_TRITON, reason="triton required")
def test_offline_sm103a_zero_spills_and_smem():
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    if not os.path.isfile(ptxas):
        pytest.skip("missing ptxas-blackwell")
    n_specs = len(_audit_specs())
    n_workers = min(10, max(1, (os.cpu_count() or 8) // 6))
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cur_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{cur_pp}" if cur_pp else repo_root
    report: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(dir=_scratch_base()) as td:
        def _spawn_one(w: int) -> dict[str, dict]:
            out_p = os.path.join(td, f"part_{w}.json")
            r = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--audit-worker", str(w), str(n_workers), out_p],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=600,
            )
            assert r.returncode == 0, (w, r.stdout[-500:], r.stderr[-1500:])
            with open(out_p) as f:
                return json.load(f)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for part in pool.map(_spawn_one, range(n_workers)):
                report.update(part)
    assert len(report) == n_specs
    out = os.environ.get("CNX_SPILL_REPORT")
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=1)


# -----------------------------------------------------------------------------
# GPU parity vs the upstream persistent kernels & Gen 9
# -----------------------------------------------------------------------------


def _gpu_inputs(N, C, H, W, MID, dt=torch.bfloat16, cl=True, seed=0, w_dt=torch.float32):
    g = torch.Generator().manual_seed(seed)
    mf = torch.channels_last if cl else torch.contiguous_format
    h = torch.randn(N, C, H, W, generator=g).to("cuda", dt).to(memory_format=mf)
    x = torch.randn(N, C, H, W, generator=g).to("cuda", dt).to(memory_format=mf)
    dy = torch.randn(N, C, H, W, generator=g).to("cuda", dt).to(memory_format=mf)
    w1, w2 = _w(C, MID, w_dt, "cuda", seed)
    return h, x, dy, w1, w2


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


@NEED_CUDA
@pytest.mark.parametrize("C,MID", [(64, 128), (32, 64), (64, 64), (32, 128)])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gmode", [1, 2])
@pytest.mark.parametrize("N,H,W,cl", [(4, 64, 64, True), (2, 33, 47, True), (3, 16, 16, False)])
def test_gpu_parity_vs_upstream_kernels(C, MID, dt, gmode, N, H, W, cl):
    from second_opt.vos import fused_gn_gelu as fgn

    M = N * H * W
    if M % 16 != 0:
        H = 32  # upstream persistent path requires M % 16 == 0
    w_dt = dt if (C == 32 and MID == 64 and not cl) else torch.float32
    h, x, dy, w1, w2 = _gpu_inputs(N, C, H, W, MID, dt, cl, w_dt=w_dt)
    code = 1 if dt == torch.bfloat16 else 2
    y_ref = fgn._convnext_pw_mlp_resid_fwd_op(h, x, w1, w2, gmode, code, cl)
    y = cnx._cnx_fwd_op(h, x, w1, w2, gmode, code, cl)
    assert y.dtype == y_ref.dtype and y.shape == y_ref.shape and y.stride() == y_ref.stride()
    ulp = torch.finfo(dt).eps
    d = (y.float() - y_ref.float()).abs()
    assert (d <= 2 * ulp * y_ref.float().abs() + 2 * ulp).float().mean().item() > 0.999
    assert _rel(y, y_ref) < 4 * ulp
    dh_r, dw1_r, dw2_r = fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, gmode, code, True, True, True, cl, False, False)
    dh, dw1, dw2 = cnx._cnx_bwd_op(dy, h, w1, w2, gmode, code, True, True, True, cl, False, False)
    assert dh.stride() == dh_r.stride() and dw1.shape == dw1_r.shape and dw2.dtype == dw2_r.dtype
    assert _rel(dh, dh_r) < 4 * ulp
    assert _rel(dw1, dw1_r) < 3e-3
    assert _rel(dw2, dw2_r) < 3e-3
    # partial-needs paths
    dh2, e1, e2 = cnx._cnx_bwd_op(dy, h, w1, w2, gmode, code, True, False, False, cl, False, False)
    assert torch.equal(dh2, dh) and e1.numel() == 0 and e2.numel() == 0
    _, f1, f2 = cnx._cnx_bwd_op(dy, h, w1, w2, gmode, code, False, True, True, cl, False, False)
    assert _rel(f1, dw1) < 1e-4 and _rel(f2, dw2) < 1e-4 and _rel(f1, dw1_r) < 3e-3 and _rel(f2, dw2_r) < 3e-3


@NEED_CUDA
def test_gpu_fp16_autocast_fp32_dh_and_padded_inf_and_singleton():
    """#1527 [P1]-1, [P1]-2, [P1]-3, [P2]-1 live GPU regression checks."""
    from second_opt.vos import fused_gn_gelu as fgn

    # 1. #1527 [P1]-1: FP16 autocast with FP32 h -> dh stored directly in FP32 without clipping 102400 to inf
    h = torch.zeros(1, 32, 4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    x = torch.zeros(1, 32, 4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = torch.full((64, 32, 1, 1), 100.0, device="cuda", dtype=torch.float32, requires_grad=True)
    w2 = torch.ones((32, 64, 1, 1), device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.ones_like(h)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y_up = fgn.fused_convnext_pw_mlp_resid(h, x, w1, w2)
    y_up.backward(dy)
    dh_up = h.grad.clone()
    h.grad = x.grad = w1.grad = w2.grad = None
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y_sm = cnx.fused_convnext_pw_mlp_resid_sm103(h, x, w1, w2)
    y_sm.backward(dy)
    assert torch.isfinite(h.grad).all() and torch.equal(h.grad, dh_up)

    # Multi-wave FP32 h + tanh GELU under autocast (exercises pf=False 0-spill dh_fp32 specialization)
    ht = torch.randn(8, 64, 64, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    xt = torch.randn(8, 64, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wt1, wt2 = _w(64, 128, torch.float32, "cuda", seed=7)
    wt1.requires_grad_(True)
    wt2.requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yt = cnx.fused_convnext_pw_mlp_resid_sm103(ht, xt, wt1, wt2, gelu_approximate="tanh")
    yt.float().sum().backward()
    assert ht.grad.dtype == torch.float32 and torch.isfinite(ht.grad).all()

    # 2. #1527 [P2]-1: M=48 < BM=64 with +Inf in w2 -> padded rows masked before dw1 dot (+Inf vs upstream +Inf, 0 NaNs)
    hp = torch.ones((3, 32, 4, 4), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dyp = torch.ones_like(hp)
    _, _, _, w1p, w2p = _gpu_inputs(3, 32, 4, 4, 64, dt=torch.bfloat16)  # M = 48
    w2p_inf = w2p.clone()
    w2p_inf[0, 0, 0, 0] = float("inf")
    _, dw1_r, _ = fgn._convnext_pw_mlp_resid_bwd_op(dyp, hp, w1p, w2p_inf, 1, 1, True, True, True, True, False, False)
    _, dw1_s, _ = cnx._cnx_bwd_op(dyp, hp, w1p, w2p_inf, 1, 1, True, True, True, True, False, False)
    assert not torch.isnan(dw1_s).any() and torch.isinf(dw1_s).equal(torch.isinf(dw1_r))

    # 3. #1527 [P1]-2: GPU M == 0 across all 8 grad-flag combos
    hz = torch.empty((0, 64, 4, 4), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    for ndh, nd1, nd2 in itertools.product((False, True), repeat=3):
        dh_z, d1_z, d2_z = cnx._cnx_bwd_op(hz, hz, *(_w(64, 128, torch.float32, "cuda")), 1, 1, ndh, nd1, nd2, True, False, False)
        assert (dh_z.shape == hz.shape) if ndh else (dh_z.numel() == 0)
        assert (d1_z.shape == (128, 64, 1, 1)) if nd1 else (d1_z.numel() == 0)
        assert (d2_z.shape == (64, 128, 1, 1)) if nd2 else (d2_z.numel() == 0)

    # 4. #1527 [P1]-3: singleton (16, 32, 1, 1) NCHW + channels_last under torch.compile(fullgraph=True)
    for cl in (False, True):
        mf = torch.channels_last if cl else torch.contiguous_format
        hs = torch.randn(16, 32, 1, 1, device="cuda", dtype=torch.bfloat16).to(memory_format=mf).requires_grad_(True)
        xs = torch.randn(16, 32, 1, 1, device="cuda", dtype=torch.bfloat16).to(memory_format=mf).requires_grad_(True)
        u1, u2 = _w(32, 64, torch.float32, "cuda")
        fn = torch.compile(lambda a, b: cnx.fused_convnext_pw_mlp_resid_sm103(a, b, u1, u2), fullgraph=True)
        ys = fn(hs, xs)
        ys_eager = cnx.fused_convnext_pw_mlp_resid_sm103(hs.detach(), xs.detach(), u1, u2)
        assert ys.stride() == ys_eager.stride() == hs.stride()
        ys.float().sum().backward()
        assert hs.grad.stride() == hs.stride()


@NEED_CUDA
def test_gpu_gen9_adapter_parity_all_modes():
    """#1514-2 & #1527-5: Gen 9 adapter matches Gen 9 across C=32 fallback, FP16 autocast overflow, and mixed dtypes."""
    import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as g9

    orig_g9 = g9.triton_convnext_pw_mlp_resid

    # 1. C=32, MID=64 -> delegates to Gen 9's FP32 fallback bit-identically
    h32, x32, dy32, w1_32, w2_32 = _gpu_inputs(2, 32, 8, 8, 64, dt=torch.bfloat16)
    assert torch.equal(cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h32, x32, w1_32, w2_32), orig_g9(h32, x32, w1_32, w2_32))

    # 2. C=64, MID=128 under FP16 autocast with FP32 weights (large values -> Gen 9 dw2 overflows in FP16)
    w1_big = torch.full((128, 64, 1, 1), 4.0, device="cuda", dtype=torch.float32)
    w2_big = torch.ones((64, 128, 1, 1), device="cuda", dtype=torch.float32)
    h_big = torch.ones((2, 64, 8, 8), device="cuda", dtype=torch.float16)
    x_big = torch.zeros((2, 64, 8, 8), device="cuda", dtype=torch.float16)
    dy_big = torch.full((2, 64, 8, 8), 100.0, device="cuda", dtype=torch.float16)
    outs = []
    for fn in (orig_g9, cnx._gen9_triton_convnext_pw_mlp_resid_sm103):
        hh = h_big.clone().requires_grad_(True)
        xx = x_big.clone().requires_grad_(True)
        a1 = w1_big.clone().requires_grad_(True)
        a2 = w2_big.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            yy = fn(hh, xx, a1, a2)
        yy.backward(dy_big)
        outs.append((yy.detach(), hh.grad, xx.grad, a1.grad, a2.grad))
    (y0, dh0, dx0, dw1_0, dw2_0), (y1, dh1, dx1, dw1_1, dw2_1) = outs
    assert y1.dtype == y0.dtype and y1.stride() == y0.stride()
    assert torch.isinf(dw2_1).equal(torch.isinf(dw2_0))

    # 3. Autocast off: (h NCHW, x channels_last), (h bf16, x fp32), and (h fp32 requires_grad, x bf16)
    h_nchw = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.bfloat16)
    x_cl = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w1_64, w2_64 = _w(64, 128, torch.float32, "cuda")
    ya = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h_nchw, x_cl, w1_64, w2_64)
    yb = orig_g9(h_nchw, x_cl, w1_64, w2_64)
    assert ya.dtype == yb.dtype and ya.stride() == yb.stride()
    assert _rel(ya, yb) < 2e-2

    x_fp32 = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.float32)
    assert torch.equal(cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h_nchw, x_fp32, w1_64, w2_64), orig_g9(h_nchw, x_fp32, w1_64, w2_64))

    h_fp32 = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    h_fp32_b = h_fp32.detach().clone().requires_grad_(True)
    yc = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h_fp32, x_cl, w1_64, w2_64)
    yd = orig_g9(h_fp32_b, x_cl, w1_64, w2_64)
    yc.float().sum().backward()
    yd.float().sum().backward()
    assert torch.equal(yc, yd) and torch.equal(h_fp32.grad, h_fp32_b.grad)

    # 4. Direct custom-op call with M % 16 != 0 (e.g. M=9) or M=1 or fp32 code=0 cleanly runs PyTorch reference
    n_before = len(cnx.get_cnx_compiled_kernels())
    hm = torch.randn(1, 64, 3, 3, device="cuda", dtype=torch.bfloat16)
    ym = cnx._cnx_fwd_op(hm, hm, w1_64, w2_64, 1, 1, False)
    assert ym.shape == hm.shape and torch.isfinite(ym).all()
    dhm, d1m, d2m = cnx._cnx_bwd_op(hm, hm, w1_64, w2_64, 1, 1, True, True, True, False, False, False)
    assert dhm.shape == hm.shape and d1m.shape == w1_64.shape and d2m.shape == w2_64.shape
    assert len(cnx.get_cnx_compiled_kernels()) == n_before

    # 5. #1565-4 / #1566-2: CUDA foreign wrapper (`@functools.wraps`) disarms `_cnx_fwd_op` on `unpatch()`
    import functools
    from torch.profiler import ProfilerActivity, profile
    from second_opt.vos import fused_gn_gelu as fgn

    orig_fgn = fgn.fused_convnext_pw_mlp_resid
    cnx.patch_convnext_pw_mlp_resid_sm103(include_gen9=True)
    ig9, ifgn = g9.triton_convnext_pw_mlp_resid, fgn.fused_convnext_pw_mlp_resid
    g9.triton_convnext_pw_mlp_resid = functools.wraps(ig9)(lambda a, b, u, v: ig9(a, b, u, v))
    fgn.fused_convnext_pw_mlp_resid = functools.wraps(ifgn)(lambda a, b, u, v, **kw: ifgn(a, b, u, v, **kw))
    try:
        cnx.unpatch_convnext_pw_mlp_resid_sm103()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _ = g9.triton_convnext_pw_mlp_resid(x_cl, x_cl, w1_64, w2_64)
            _ = fgn.fused_convnext_pw_mlp_resid(x_cl, x_cl, w1_64, w2_64)
            torch.cuda.synchronize()
        assert "_cnx_fwd_kernel" not in " ".join(e.key for e in prof.key_averages())
    finally:
        g9.triton_convnext_pw_mlp_resid = orig_g9
        fgn.fused_convnext_pw_mlp_resid = orig_fgn

    # #1580 1A: WITHOUT repatching, direct public entrypoints remain enabled after foreign-wrapper unpatch
    with profile(activities=[ProfilerActivity.CUDA]) as prof_direct:
        _ = cnx.fused_convnext_pw_mlp_resid_sm103(x_cl, x_cl, w1_64, w2_64)
        _ = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(x_cl, x_cl, w1_64, w2_64)
        torch.cuda.synchronize()
    assert "_cnx_fwd_kernel" in " ".join(e.key for e in prof_direct.key_averages())

    # #1580 2A: Gen 9 backward `dh`/`dx` stride parity on sliced `N=1` channels_last view (`stride=(5120,1,512,64)`)
    pad_base = torch.randn(2, 10, 8, 64, device="cuda", dtype=torch.bfloat16)
    h_pad = pad_base[:, :8, :, :].permute(0, 3, 1, 2)[:1].detach().requires_grad_(True)
    x_pad = pad_base[:, 1:9, :, :].permute(0, 3, 1, 2)[:1].detach().requires_grad_(True)
    h_pad_r = pad_base.clone()[:, :8, :, :].permute(0, 3, 1, 2)[:1].detach().requires_grad_(True)
    x_pad_r = pad_base.clone()[:, 1:9, :, :].permute(0, 3, 1, 2)[:1].detach().requires_grad_(True)
    dy_pad = pad_base.clone()[:, 2:10, :, :].permute(0, 3, 1, 2)[:1].detach()
    y_p = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h_pad, x_pad, w1_64, w2_64)
    y_pr = orig_g9(h_pad_r, x_pad_r, w1_64, w2_64)
    y_p.backward(dy_pad)
    y_pr.backward(dy_pad)
    assert h_pad.grad.stride() == h_pad_r.grad.stride() and x_pad.grad.stride() == x_pad_r.grad.stride()

    # 6. #1579 [P1]-1 & [P1]-2: GPU dynamic batch + Gen 9 BF16 autocast on non-contiguous FP32 `x` (stride (2048,1,512,128))
    x_nc_base = torch.randn(2, 4, 8, 64, device="cuda", dtype=torch.float32).permute(0, 3, 1, 2)
    x_nc = x_nc_base[:, :, :, ::2].detach().requires_grad_(True)  # shape (2,64,4,4), stride (2048,1,512,128)
    assert x_nc.stride() == (2048, 1, 512, 128)
    x_nc_ref = x_nc_base.clone()[:, :, :, ::2].detach().requires_grad_(True)
    h_nc = torch.randn(2, 64, 4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    h_nc_ref = h_nc.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_nc = cnx._gen9_triton_convnext_pw_mlp_resid_sm103(h_nc, x_nc, w1_64, w2_64)
        y_nc_ref = orig_g9(h_nc_ref, x_nc_ref, w1_64, w2_64)
    assert y_nc.stride() == y_nc_ref.stride() and y_nc.permute(0, 2, 3, 1).view(-1, 64).shape == (32, 64)
    dy_nc = torch.randn_like(y_nc)
    y_nc.backward(dy_nc)
    y_nc_ref.backward(dy_nc)
    assert x_nc.grad.dtype == x_nc_ref.grad.dtype and h_nc.grad.stride() == h_nc_ref.grad.stride()

    for gfn in (
        lambda a, b: cnx.fused_convnext_pw_mlp_resid_sm103(a, b, w1_64, w2_64),
        lambda a, b: cnx._gen9_triton_convnext_pw_mlp_resid_sm103(a, b, w1_64, w2_64),
    ):
        cg = torch.compile(gfn, fullgraph=True)
        for bs in (2, 4):
            hd = torch.randn(bs, 64, 8, 8, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
            xd = torch.randn(bs, 64, 8, 8, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
            torch._dynamo.mark_dynamic(hd, 0)
            torch._dynamo.mark_dynamic(xd, 0)
            yd = cg(hd, xd)
            assert yd.shape == hd.shape and yd.stride() == hd.stride()
            yd.float().sum().backward()


@NEED_CUDA
def test_gpu_fp32_reference_closeness_not_worse_than_upstream():
    """Both kernels vs an FP64-accumulated evaluation of the same quantized math: ours must match upstream accuracy."""
    from second_opt.vos import fused_gn_gelu as fgn

    h, x, dy, w1, w2 = _gpu_inputs(8, 64, 64, 64, 128)
    w1b = w1.bfloat16()
    w2b = w2.bfloat16()
    h2 = h.permute(0, 2, 3, 1).reshape(-1, 64)
    dy2 = dy.permute(0, 2, 3, 1).reshape(-1, 64)
    dh64, dw1_64, dw2_64 = cnx.cnx_pw_mlp_resid_bwd_torch(
        dy2.double(), h2.double(), w1b.reshape(128, 64).double(), w2b.reshape(64, 128).double(), 1, torch.bfloat16
    )
    assert dh64.dtype == torch.float64 and dw1_64.dtype == torch.float64
    dh_r, dw1_r, dw2_r = fgn._convnext_pw_mlp_resid_bwd_op(dy, h, w1, w2, 1, 1, True, True, True, True, False, False)
    dh, dw1, dw2 = cnx._cnx_bwd_op(dy, h, w1, w2, 1, 1, True, True, True, True, False, False)
    ref1 = dw1_64.float().reshape(128, 64, 1, 1)
    ref2 = dw2_64.float().reshape(64, 128, 1, 1)
    assert _rel(dw1, ref1) <= 1.5 * _rel(dw1_r, ref1) + 1e-4
    assert _rel(dw2, ref2) <= 1.5 * _rel(dw2_r, ref2) + 1e-4


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
def test_gpu_convnext_block_autograd_patched_vs_upstream(use_compile):
    from second_opt.vos.models import ConvNeXtBlock2D

    torch.manual_seed(5)
    blk = ConvNeXtBlock2D(64, expand=2).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(blk.pw2.weight, std=0.05)
    blk2 = copy.deepcopy(blk)
    x = torch.randn(4, 64, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    gy = torch.randn_like(x)
    outs = []
    for i, b in enumerate((blk, blk2)):
        if i == 1:
            assert cnx.patch_convnext_pw_mlp_resid_sm103()
        try:
            fn = torch.compile(b, fullgraph=True) if (use_compile and i == 1) else b
            xx = x.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(xx)
            (y.float() * gy.float()).sum().backward()
            outs.append((y.detach(), xx.grad, {n: p.grad.clone() for n, p in b.named_parameters()}))
        finally:
            if i == 1:
                cnx.unpatch_convnext_pw_mlp_resid_sm103()
    (y0, g0, p0), (y1, g1, p1) = outs
    assert y1.stride() == y0.stride() and y1.dtype == y0.dtype
    torch.testing.assert_close(y1.float(), y0.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(g1.float(), g0.float(), atol=3e-2, rtol=3e-2)
    for n in p0:
        assert p1[n].stride() == p0[n].stride(), n
        assert _rel(p1[n], p0[n]) < 1e-2, (n, _rel(p1[n], p0[n]))


@NEED_CUDA
def test_gpu_gen9_convnext_block_routes_to_sm103_kernels():
    """walnut's Gen 9 `_g9_convnext_s2_forward` C=64 blocks use our kernels after the patch (any order)."""
    from second_opt.vos.models import ConvNeXtBlock2D

    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )

    torch.manual_seed(9)
    blk = ConvNeXtBlock2D(64, expand=2).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(blk.pw2.weight, std=0.05)
    x = torch.randn(4, 64, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    gy = torch.randn_like(x)
    res = {}
    for order in ("gen9_only", "gen9_then_cnx", "cnx_then_gen9"):
        b = copy.deepcopy(blk)
        if order == "cnx_then_gen9":
            cnx.patch_convnext_pw_mlp_resid_sm103()
        patch_gen9_decoder_2tap_ic2_fast(b)
        if order == "gen9_then_cnx":
            cnx.patch_convnext_pw_mlp_resid_sm103()
        try:
            from torch.profiler import ProfilerActivity, profile

            xx = x.clone().requires_grad_(True)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = b(xx)
                (y.float() * gy.float()).sum().backward()
                torch.cuda.synchronize()
            names = " ".join(e.key for e in prof.key_averages())
            res[order] = (y.detach(), xx.grad, {n: p.grad.clone() for n, p in b.named_parameters()}, names)
        finally:
            cnx.unpatch_convnext_pw_mlp_resid_sm103()
            unpatch_gen9_decoder_2tap_ic2_fast(b)
    assert "_cnx_fwd_kernel" not in res["gen9_only"][3] and "_convnext_pw_mlp_resid_fwd_kernel" in res["gen9_only"][3]
    for order in ("gen9_then_cnx", "cnx_then_gen9"):
        assert "_cnx_fwd_kernel" in res[order][3] and "_cnx_bwd" in res[order][3], order
        y0, g0, p0, _ = res["gen9_only"]
        y1, g1, p1, _ = res[order]
        torch.testing.assert_close(y1.float(), y0.float(), atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(g1.float(), g0.float(), atol=3e-2, rtol=3e-2)
        for n in p0:
            assert _rel(p1[n], p0[n]) < 1e-2, (order, n, _rel(p1[n], p0[n]))


@NEED_CUDA
def test_gpu_runtime_specializations_zero_spills_small_m_and_misaligned():
    """#1514 regimes A/B at runtime: single-wave M (NUM_CTAS small) and non-16B-aligned views -> 0 spills."""
    from second_opt.vos import fused_gn_gelu as fgn

    for (N, H, W) in ((1, 8, 8), (1, 4, 4), (2, 16, 16)):
        for C, MID in ((64, 128), (32, 64)):
            h, x, dy, w1, w2 = _gpu_inputs(N, C, H, W, MID, seed=4)
            for misalign in (False, True):
                if misalign:
                    big = torch.randn(N * C * H * W + 4, device="cuda").bfloat16()
                    hv = big[4:].view(N, H, W, C).permute(0, 3, 1, 2)  # channels_last view, 8 B offset
                    assert hv.data_ptr() % 16 != 0
                else:
                    hv = h
                y = cnx._cnx_fwd_op(hv, x, w1, w2, 1, 1, True)
                y_r = fgn._convnext_pw_mlp_resid_fwd_op(hv.contiguous(memory_format=torch.channels_last), x, w1, w2, 1, 1, True)
                assert torch.equal(y, y_r)
                dh, d1, d2 = cnx._cnx_bwd_op(dy, hv, w1, w2, 1, 1, True, True, True, True, False, False)
                dh_r, _, _ = fgn._convnext_pw_mlp_resid_bwd_op(
                    dy, hv.contiguous(memory_format=torch.channels_last), w1, w2, 1, 1, True, True, True, True, False, False
                )
                assert torch.equal(dh, dh_r)
    cks = cnx.get_cnx_compiled_kernels()
    assert len(cks) > 0
    for name, ck in cks.items():
        assert hasattr(ck, "n_spills") and int(ck.n_spills) == 0, (name, getattr(ck, "n_spills", None))
        assert int(ck.metadata.shared) <= 99 * 1024, (name, ck.metadata.shared)


@NEED_CUDA
def test_gpu_determinism():
    h, x, dy, w1, w2 = _gpu_inputs(4, 64, 64, 64, 128, seed=3)
    r = [cnx._cnx_bwd_op(dy, h, w1, w2, 1, 1, True, True, True, True, False, False) for _ in range(2)]
    for a, b in zip(*r):
        assert torch.equal(a, b)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--audit-worker":
        w_idx, n_tot, out_path = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        res = _audit_worker(list(range(w_idx, len(_audit_specs()), n_tot)))
        with open(out_path, "w") as f:
            json.dump(res, f)
        sys.exit(0)
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
