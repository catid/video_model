"""Tests for `gb300_speedup_lab/loss_corr/stem_tma_dw3x3_gn_sm103.py` (Walnut CUPTI Priority 2).

CPU: exact reference/fallback parity, FP64 gradcheck, fake-tensor shapes & strides, tile-config parity with upstream,
patcher idempotency / foreign-forward safety / unpatch.
GB300 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, under `infra/gpu_lock.sh`): BIT-EXACT forward + all
gradients vs upstream `fused_dw3x3_gn` across adversarial shapes / dtypes / layouts / partial `requires_grad`,
`torch.library.opcheck`, `torch.compile(fullgraph=True)`, full `ConvNeXtBlock2D` parity, and a 0-spill /
SMEM <= 99 KiB hardware audit.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

import gb300_speedup_lab.loss_corr.stem_tma_dw3x3_gn_sm103 as sdw

HAS_CUDA = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not HAS_CUDA, reason="CUDA/GB300 required")


# =============================================================================
# CPU
# =============================================================================


def test_reference_matches_upstream_fallback_cpu() -> None:
    import second_opt.vos.fused_gn_gelu as up

    torch.manual_seed(0)
    for C, G, H, W in ((64, 32, 9, 7), (48, 16, 5, 11), (192, 32, 4, 4), (8, 8, 1, 1)):
        x = torch.randn(2, C, H, W)
        dw = torch.randn(C, 1, 3, 3)
        gw, gb = torch.randn(C), torch.randn(C)
        ref = up._fallback_dw3x3_gn(x, dw, gw, gb, G, 1e-5)
        got = sdw.stem_dw3x3_gn(x, dw, gw, gb, num_groups=G)
        assert torch.equal(ref, got)
        got_nl = sdw.stem_dw3x3_gn(x, dw, None, None, num_groups=G)
        assert torch.equal(up._fallback_dw3x3_gn(x, dw, None, None, G, 1e-5), got_nl)
    xc = torch.randn(2, 64, 6, 6).to(memory_format=torch.channels_last)
    yc = sdw.stem_dw3x3_gn(xc, torch.randn(64, 1, 3, 3), None, None, num_groups=32)
    assert yc.is_contiguous(memory_format=torch.channels_last)


def test_fp64_gradcheck_cpu() -> None:
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(min(prev_thr, 2))
    try:
        torch.manual_seed(1)
        x = torch.randn(2, 8, 5, 4, dtype=torch.float64, requires_grad=True)
        dw = torch.randn(8, 1, 3, 3, dtype=torch.float64, requires_grad=True)
        gw = torch.randn(8, dtype=torch.float64, requires_grad=True)
        gb = torch.randn(8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d: sdw.stem_dw3x3_gn(a, b, c, d, num_groups=4), (x, dw, gw, gb), eps=1e-6, atol=1e-6
        )
    finally:
        torch.set_num_threads(prev_thr)


def test_input_validation_cpu() -> None:
    with pytest.raises(ValueError):
        sdw.stem_dw3x3_gn(torch.randn(2, 6, 4, 4), torch.randn(6, 1, 3, 3), None, None, num_groups=4)
    with pytest.raises(ValueError):
        sdw.stem_dw3x3_gn(torch.randn(6, 4, 4), torch.randn(6, 1, 3, 3), None, None, num_groups=2)
    assert not sdw.can_use_stem_dw3x3_gn(torch.randn(2, 8, 4, 4), torch.randn(8, 1, 3, 3), 4)


@pytest.mark.parametrize("impl", [sdw.IMPL_EXACT])
@pytest.mark.parametrize("cl", [True, False])
def test_fake_tensor_shapes_strides_cpu(cl: bool, impl: int) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(3, 64, 10, 12, dtype=torch.bfloat16)
        if cl:
            x = x.to(memory_format=torch.channels_last)
        dw = torch.empty(64, 1, 3, 3)
        gw, gb = torch.empty(64), torch.empty(64)
        y, m, r = sdw._sdw_fwd_op(x, dw, gw, gb, 32, 1e-5, 1, cl, impl)
        assert y.shape == x.shape and y.dtype == torch.bfloat16
        assert y.is_contiguous(memory_format=torch.channels_last) == cl
        assert m.shape == (3, 32) and r.shape == (3, 32) and m.dtype == torch.float32
        dy = torch.empty_like(y)
        dx, ddw, dgw, dgb = sdw._sdw_bwd_op(dy, x, dw, gw, gb, m, r, 32, True, True, True, True, cl, False, impl)
        assert dx.shape == x.shape and dx.dtype == x.dtype and ddw.shape == dw.shape
        assert dgw.shape == (64,) and dgb.shape == (64,)
        dx0, ddw0, dgw0, dgb0 = sdw._sdw_bwd_op(dy, x, dw, None, None, m, r, 32, False, False, False, False, cl, False, impl)
        assert dx0.numel() == 0 and ddw0.numel() == 0 and dgw0.numel() == 0 and dgb0.numel() == 0


def test_tile_config_matches_upstream_heuristics_cpu() -> None:
    import second_opt.vos.fused_gn_gelu as up

    for C in (16, 32, 48, 64, 96, 128, 192, 256, 384):
        for W in (1, 7, 32, 64, 255, 256):
            for H in (1, 3, 8, 128):
                BLOCK_C, BLOCK_W, n_w_tiles, SPLIT_H, n_warps = sdw._tile_config(C, W, H)
                ub = up._choose_block_c(C)
                ubw = 8 if ub <= 64 else 4
                unw = -(-W // ubw)
                assert (BLOCK_C, BLOCK_W, n_w_tiles, n_warps) == (ub, ubw, unw, up._choose_num_warps(ub))
                assert SPLIT_H == min(H, 4 if unw >= 8 else 8)


def test_custom_ops_registered_with_autocast_cpu() -> None:
    assert hasattr(torch.ops.gb300_stem_dw, "dw3x3_gn_fwd") and hasattr(torch.ops.gb300_stem_dw, "dw3x3_gn_bwd")
    for op in (torch.ops.gb300_stem_dw.dw3x3_gn_fwd.default, torch.ops.gb300_stem_dw.dw3x3_gn_bwd.default):
        assert op.has_kernel_for_dispatch_key("AutocastCUDA")


def test_patcher_idempotent_foreign_safe_and_unpatch_cpu() -> None:
    from second_opt.vos.models import ConvNeXtBlock2D, HighResBoundaryStem

    torch.manual_seed(2)
    stem = HighResBoundaryStem(c2=16, c4=32)
    ref = copy.deepcopy(stem)
    rep = sdw.patch_stem_dw3x3_gn(stem)
    assert rep.patched_convnext == 2 and rep.skipped_foreign_forward == 0
    rep2 = sdw.patch_stem_dw3x3_gn(stem)
    assert rep2.patched_convnext == 0 and rep2.skipped_already_patched == 2
    frames = torch.randn(1, 2, 3, 32, 32)
    pm = (torch.rand(1, 1, 32, 32) > 0.5).float()
    r2, r4 = ref(frames, pm)
    o2, o4 = stem(frames, pm)  # CPU -> upstream class forward (exact)
    assert torch.equal(r2, o2) and torch.equal(r4, o4)
    assert list(stem.state_dict()) == list(ref.state_dict())
    assert sdw.unpatch_stem_dw3x3_gn(stem) == 2
    assert all("forward" not in m.__dict__ for m in stem.modules() if isinstance(m, ConvNeXtBlock2D))
    # Foreign forward (e.g. Gen 9 shim) is preserved unless override_foreign=True, and restored by unpatch.
    blk = ConvNeXtBlock2D(64)
    sentinel = blk.forward.__func__  # bound class forward

    def _foreign(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return sentinel(self, x)

    import types

    blk.forward = types.MethodType(_foreign, blk)  # type: ignore[method-assign]
    assert sdw.patch_stem_dw3x3_gn(blk).skipped_foreign_forward == 1
    assert sdw.patch_stem_dw3x3_gn(blk, override_foreign=True).patched_convnext == 1
    assert sdw.unpatch_stem_dw3x3_gn(blk) == 1
    assert blk.__dict__["forward"].__func__ is _foreign


# =============================================================================
# GB300
# =============================================================================


def _run(fn, x, dw, gw, gb, G, dy, ac, req=(True, True, True, True)):  # type: ignore[no-untyped-def]
    x = x.detach().clone().requires_grad_(req[0])
    dw = dw.detach().clone().requires_grad_(req[1])
    gw = gw.detach().clone().requires_grad_(req[2]) if gw is not None else None
    gb = gb.detach().clone().requires_grad_(req[3]) if gb is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
        y = fn(x, dw, gw, gb, num_groups=G)
    y.backward(dy)
    grads = [t.grad if (t is not None and t.requires_grad) else None for t in (x, dw, gw, gb)]
    return [y.detach()] + grads


def _exact(*a, **k):  # type: ignore[no-untyped-def]
    return sdw.stem_dw3x3_gn(*a, exact_upstream=True, **k)


_CASES = [
    # N, C, H, W, G, dtype, autocast, channels_last, affine
    (2, 64, 32, 32, 32, torch.bfloat16, True, True, True),
    (3, 64, 33, 29, 32, torch.bfloat16, True, True, True),
    (2, 128, 17, 40, 32, torch.bfloat16, True, True, True),
    (2, 192, 16, 16, 32, torch.bfloat16, True, True, True),
    (2, 256, 9, 12, 32, torch.bfloat16, True, True, True),
    (2, 48, 7, 5, 16, torch.bfloat16, True, False, True),
    (2, 64, 20, 20, 32, torch.float32, False, True, True),
    (2, 64, 20, 20, 32, torch.float32, True, True, True),
    (2, 32, 3, 1, 8, torch.bfloat16, True, True, False),
    (1, 64, 1, 1, 32, torch.bfloat16, True, True, True),
    (1, 64, 2, 300, 32, torch.bfloat16, True, True, True),
    (2, 16, 64, 64, 4, torch.float16, False, True, True),
    (2, 384, 6, 6, 32, torch.bfloat16, True, True, True),
]


@NEED_CUDA
@pytest.mark.parametrize("case", _CASES, ids=lambda c: f"N{c[0]}C{c[1]}H{c[2]}W{c[3]}G{c[4]}{str(c[5])[6:]}ac{int(c[6])}cl{int(c[7])}aff{int(c[8])}")
def test_bit_exact_vs_upstream_cuda(case) -> None:  # type: ignore[no-untyped-def]
    import second_opt.vos.fused_gn_gelu as up

    N, C, H, W, G, dt, ac, cl, aff = case
    torch.manual_seed(N * 1000 + C + H)
    x = torch.randn(N, C, H, W, device="cuda", dtype=dt)
    if cl:
        x = x.to(memory_format=torch.channels_last)
    dw = torch.randn(C, 1, 3, 3, device="cuda") * 0.3
    gw = (1 + 0.2 * torch.randn(C, device="cuda")) if aff else None
    gb = (0.2 * torch.randn(C, device="cuda")) if aff else None
    dy = torch.randn(N, C, H, W, device="cuda", dtype=torch.bfloat16 if ac else dt)
    if cl:
        dy = dy.to(memory_format=torch.channels_last)
    r = _run(up.fused_dw3x3_gn, x, dw, gw, gb, G, dy, ac)
    p = _run(_exact, x, dw, gw, gb, G, dy, ac)
    for name, a, b in zip(("y", "dx", "ddw", "dgw", "dgb"), r, p):
        assert (a is None) == (b is None), name
        if a is not None:
            assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride(), name
            assert torch.equal(a, b), f"{name}: maxdiff {(a.float() - b.float()).abs().max().item()}"


@NEED_CUDA
@pytest.mark.parametrize("req", [(True, False, False, False), (False, True, False, False), (False, False, True, True), (True, True, False, True)])
def test_bit_exact_partial_requires_grad_cuda(req) -> None:  # type: ignore[no-untyped-def]
    import second_opt.vos.fused_gn_gelu as up

    torch.manual_seed(5)
    x = torch.randn(2, 64, 19, 23, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dw = torch.randn(64, 1, 3, 3, device="cuda") * 0.3
    gw, gb = 1 + 0.2 * torch.randn(64, device="cuda"), 0.2 * torch.randn(64, device="cuda")
    dy = torch.randn_like(x)
    r = _run(up.fused_dw3x3_gn, x, dw, gw, gb, 32, dy, True, req)
    p = _run(_exact, x, dw, gw, gb, 32, dy, True, req)
    for a, b in zip(r, p):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)


@NEED_CUDA
def test_adversarial_large_mean_tiny_std_and_fp32_reference_cuda() -> None:
    import second_opt.vos.fused_gn_gelu as up

    torch.manual_seed(6)
    x = (1e4 + 1e-2 * torch.randn(2, 64, 24, 24, device="cuda")).to(memory_format=torch.channels_last)
    dw = torch.full((64, 1, 3, 3), 1.0 / 9.0, device="cuda") + 1e-3 * torch.randn(64, 1, 3, 3, device="cuda")
    gw, gb = torch.ones(64, device="cuda"), torch.zeros(64, device="cuda")
    dy = torch.randn_like(x)
    r = _run(up.fused_dw3x3_gn, x, dw, gw, gb, 32, dy, False)
    p = _run(_exact, x, dw, gw, gb, 32, dy, False)
    for a, b in zip(r, p):
        assert torch.equal(a, b)
    assert torch.isfinite(p[0]).all() and torch.isfinite(p[1]).all()
    # FP32 path vs FP64 reference (all-random, well-conditioned)
    x2 = torch.randn(2, 64, 24, 24, device="cuda").to(memory_format=torch.channels_last)
    y = sdw.stem_dw3x3_gn(x2, dw, gw, gb, num_groups=32)
    y64 = sdw.dw3x3_gn_reference(x2.double(), dw.double(), gw.double(), gb.double(), num_groups=32)
    torch.testing.assert_close(y.double(), y64, rtol=1e-4, atol=1e-4)


@NEED_CUDA
@pytest.mark.parametrize("impl", [sdw.IMPL_EXACT])
def test_opcheck_and_fullgraph_compile_cuda(impl: int) -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 64, 12, 10, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dw = torch.randn(64, 1, 3, 3, device="cuda") * 0.3
    gw, gb = 1 + 0.1 * torch.randn(64, device="cuda"), 0.1 * torch.randn(64, device="cuda")
    torch.library.opcheck(
        sdw._sdw_fwd_op,
        (x.requires_grad_(True), dw.requires_grad_(True), gw.requires_grad_(True), gb.requires_grad_(True), 32, 1e-5, 1, True, impl),
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
    )
    torch._dynamo.reset()

    def f(a, b, c, d):  # type: ignore[no-untyped-def]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sdw.stem_dw3x3_gn(a, b, c, d, num_groups=32, exact_upstream=True).float().square().mean()

    cf = torch.compile(f, fullgraph=True)
    args = [t.detach().clone().requires_grad_(True) for t in (x, dw, gw, gb)]
    args_c = [t.detach().clone().requires_grad_(True) for t in (x, dw, gw, gb)]
    le = f(*args)
    lc = cf(*args_c)
    le.backward()
    lc.backward()
    assert torch.equal(le, lc)
    for a, b in zip(args, args_c):
        assert torch.equal(a.grad, b.grad)


def test_dispatch_mode_choice_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    mk = lambda *s: torch.empty(s, device="meta")  # noqa: E731
    walnut = [(N, C, S, S) for N in (32, 64) for C, S in ((64, 256), (128, 128), (192, 64), (256, 64), (256, 32))]
    # v2 default (GPU-time tuned, bench_v5_gputime.json): cuDNN branch at every walnut shape and tiny shapes.
    assert sdw.DISPATCH_CFG["CUDNN_MIN_ELEMS"] == 0
    for s in walnut + [(1, 8, 4, 4), (2, 64, 20, 23)]:
        assert sdw.choose_dw3x3_gn_mode(mk(*s)) == sdw.MODE_CUDNN, s
    # Channel cap still routes very wide inputs to D3.
    assert sdw.choose_dw3x3_gn_mode(mk(1, sdw.DISPATCH_CFG["CUDNN_MAX_C"] + 1, 8, 8)) == sdw.MODE_D3
    # The documented launch-bound override restores the v1 (40M element) wall-time routing.
    monkeypatch.setitem(sdw.DISPATCH_CFG, "CUDNN_MIN_ELEMS", 40 * 1024 * 1024)
    assert sdw.choose_dw3x3_gn_mode(mk(32, 64, 256, 256)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(64, 64, 256, 256)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(32, 128, 128, 128)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(64, 128, 128, 128)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(64, 256, 64, 64)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(64, 192, 64, 64)) == sdw.MODE_CUDNN
    assert sdw.choose_dw3x3_gn_mode(mk(32, 192, 64, 64)) == sdw.MODE_D3
    assert sdw.choose_dw3x3_gn_mode(mk(32, 256, 64, 64)) == sdw.MODE_D3
    assert sdw.choose_dw3x3_gn_mode(mk(64, 256, 32, 32)) == sdw.MODE_D3
    with pytest.raises(ValueError):
        from second_opt.vos.models import ConvNeXtBlock2D

        sdw.patch_stem_dw3x3_gn(ConvNeXtBlock2D(8), mode="bogus")


@NEED_CUDA
@pytest.mark.parametrize("mode", [sdw.MODE_EXACT, sdw.MODE_D3, sdw.MODE_CUDNN, sdw.MODE_AUTO])
@pytest.mark.parametrize("C,H", [(64, 64), (128, 32), (192, 16), (256, 16)])
def test_convnext_block_patched_bit_exact_cuda(C: int, H: int, mode: str) -> None:
    from second_opt.vos.models import ConvNeXtBlock2D

    torch.manual_seed(8)
    ref = ConvNeXtBlock2D(C, expand=2).cuda().to(memory_format=torch.channels_last)
    pat = copy.deepcopy(ref)
    assert sdw.patch_stem_dw3x3_gn(pat, mode=mode).patched_convnext == 1
    x = torch.randn(4, C, H, H + 3, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dy = torch.randn_like(x)
    outs = []
    for m in (ref, pat):
        xi = x.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(xi)
        y.backward(dy)
        outs.append((y.detach(), xi.grad, [p.grad.clone() for p in m.parameters()]))
        m.zero_grad(set_to_none=True)
    eff = sdw.choose_dw3x3_gn_mode(x) if mode == sdw.MODE_AUTO else mode
    if eff in (sdw.MODE_EXACT, sdw.MODE_D3):
        assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
        for a, b in zip(outs[0][2], outs[1][2]):
            assert torch.equal(a, b)
    else:  # cuDNN branch == upstream's own non-D3 path: same math, GN stats over the BF16-rounded h_dw
        torch.testing.assert_close(outs[1][0].float(), outs[0][0].float(), rtol=0.0, atol=5e-2)
        torch.testing.assert_close(outs[1][1].float(), outs[0][1].float(), rtol=0.0, atol=5e-2)
        for a, b in zip(outs[0][2], outs[1][2]):
            rel = (a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12)
            assert rel.item() < 2e-2


@NEED_CUDA
def test_hardware_audit_zero_spills_smem_cap_cuda() -> None:
    # Make sure every specialization used above (and the walnut BLOCK_C=64/128/256 tiles) is compiled.
    for C, H, W in ((64, 16, 16), (128, 8, 8), (256, 4, 4), (32, 4, 4), (32, 3, 1)):
        for req_x, req_w, aff in ((True, True, True), (True, False, False), (False, True, True)):
            x = torch.randn(2, C, H, W, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(req_x)
            dw = (torch.randn(C, 1, 3, 3, device="cuda") * 0.3).requires_grad_(req_w)
            gw = torch.ones(C, device="cuda", requires_grad=True) if aff else None
            gb = torch.zeros(C, device="cuda", requires_grad=True) if aff else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = sdw.stem_dw3x3_gn(x, dw, gw, gb, num_groups=32)
            y.float().sum().backward()
    ks = sdw.get_stem_dw3x3_gn_compiled_kernels()
    assert len(ks) >= 12
    bad = []
    for name, ck in ks.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        regs = int(getattr(ck, "n_regs", 0))
        if spills != 0 or smem > 99 * 1024 or regs > 255:
            bad.append((name, spills, smem, regs))
    assert not bad, bad


def test_unpatch_identity_checked_and_mode_validation_cpu() -> None:
    """#1462 [P1]/[P2]: stacked unpatch never wipes an outer shim; bad mode / num_groups never half-patch."""
    import types

    from second_opt.vos.models import ConvNeXtBlock2D, HighResBoundaryStem

    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )

    # (1) stem -> g9 (g9 chains to the stem shim) -> unpatch(stem) must refuse without mutating anything.
    stem = HighResBoundaryStem(c2=64, c4=128)
    sdw.patch_stem_dw3x3_gn(stem)
    blk = stem.s2_blk
    patch_gen9_decoder_2tap_ic2_fast(stem, patch_fpn_bilinear=False, patch_devos=False, patch_ic2=False, patch_sobel_up2x=False)
    assert blk.__dict__["forward"].__func__.__name__ == "_g9_convnext_s2_forward"
    before = dict(blk.__dict__)
    with pytest.raises(RuntimeError, match="chaining"):
        sdw.unpatch_stem_dw3x3_gn(stem)
    assert blk.__dict__ == before
    # Correct order: unpatch g9 first (restores the stem shim), then the stem shim.
    assert unpatch_gen9_decoder_2tap_ic2_fast(stem) == 1
    assert blk.__dict__["forward"].__func__ is sdw._stem_dw_convnext_forward
    assert sdw.unpatch_stem_dw3x3_gn(stem) == 2
    assert all("forward" not in m.__dict__ for m in stem.modules() if isinstance(m, ConvNeXtBlock2D))
    # (2) non-chaining outer replacement: unpatch keeps it and only drops our bookkeeping.
    b2 = ConvNeXtBlock2D(32)
    sdw.patch_stem_dw3x3_gn(b2)
    outer = types.MethodType(lambda self, x: x, b2)
    b2.forward = outer  # type: ignore[method-assign]
    assert sdw.unpatch_stem_dw3x3_gn(b2) == 0
    assert b2.__dict__["forward"] is outer and not any(k.startswith("_stem_dw3x3_gn") for k in b2.__dict__)
    # (3) bad mode -> nothing patched; re-call updates mode on already-patched modules.
    s2 = HighResBoundaryStem(c2=16, c4=32)
    with pytest.raises(ValueError):
        sdw.patch_stem_dw3x3_gn(s2, mode="bogus")
    assert not any(k.startswith("_stem_dw3x3_gn") or k == "forward" for m in s2.modules() for k in m.__dict__)
    sdw.patch_stem_dw3x3_gn(s2, mode=sdw.MODE_D3)
    rep = sdw.patch_stem_dw3x3_gn(s2, mode=sdw.MODE_EXACT)
    assert rep.skipped_already_patched == 2
    assert {m._stem_dw3x3_gn_mode for m in s2.modules() if isinstance(m, ConvNeXtBlock2D)} == {sdw.MODE_EXACT}
    # (4) num_groups guards
    x = torch.randn(1, 8, 4, 4)
    w = torch.randn(8, 1, 3, 3)
    for g in (0, -4):
        with pytest.raises(ValueError):
            sdw.stem_dw3x3_gn(x, w, None, None, num_groups=g)
        assert not sdw.can_use_stem_dw3x3_gn(x, w, g)
    with pytest.raises(ValueError):
        sdw.patch_stem_dw3x3_gn(ConvNeXtBlock2D(16), fast_pw_wide="bad")  # type: ignore[arg-type]


def test_pw_mlp_resid_wide_cpu_parity_gradcheck_opcheck_and_faketensor() -> None:
    """#1564: `stem_pw_mlp_resid_wide` CPU parity across layouts/dtypes/partial grads, FP64 gradcheck, opcheck, FakeTensor."""
    import second_opt.vos.fused_gn_gelu as fgn
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(17)
    # 1. All 4 (h_cl, x_cl) x (w1_cl, w2_cl) x approximate combinations vs upstream `_fallback_convnext_pw_mlp_resid`.
    for approx in ("none", "tanh"):
        for h_cl in (False, True):
            for x_cl in (False, True):
                for w_cl in (False, True):
                    h = torch.randn(2, 128, 3, 5)
                    x = torch.randn(2, 128, 3, 5)
                    w1 = torch.randn(256, 128, 1, 1) * 0.1
                    w2 = torch.randn(128, 256, 1, 1) * 0.1
                    if h_cl:
                        h = h.to(memory_format=torch.channels_last)
                    if x_cl:
                        x = x.to(memory_format=torch.channels_last)
                    if w_cl:
                        w1 = w1.to(memory_format=torch.channels_last)
                        w2 = w2.to(memory_format=torch.channels_last)
                    dy = torch.randn_like(x)
                    dup = lambda t: torch.empty_strided(t.shape, t.stride(), dtype=t.dtype).copy_(t).requires_grad_(True)  # noqa: E731
                    h_r, x_r, w1_r, w2_r = (dup(t) for t in (h, x, w1, w2))
                    h_g, x_g, w1_g, w2_g = (dup(t) for t in (h, x, w1, w2))
                    assert sdw._is_strict_channels_last(w1_g) == w_cl
                    yr = fgn._fallback_convnext_pw_mlp_resid(h_r, x_r, w1_r, w2_r, approx)
                    yg = sdw.stem_pw_mlp_resid_wide(h_g, x_g, w1_g, w2_g, gelu_approximate=approx)
                    assert yg.dtype == yr.dtype and yg.stride() == yr.stride()
                    torch.testing.assert_close(yg, yr, rtol=1e-5, atol=1e-5)
                    yr.backward(dy)
                    yg.backward(dy)
                    for t_in, gr, gg in (
                        (h_g, h_r.grad, h_g.grad),
                        (x_g, x_r.grad, x_g.grad),
                        (w1_g, w1_r.grad, w1_g.grad),
                        (w2_g, w2_r.grad, w2_g.grad),
                    ):
                        assert gr is not None and gg is not None
                        assert gg.dtype == t_in.dtype and gg.stride() == t_in.stride()
                        torch.testing.assert_close(gg, gr, rtol=1e-5, atol=1e-5)

    # 2. Mixed dtypes (BF16 h + FP32 x & weights) + partial requires_grad subsets (including x-only -> 0 bwd op calls).
    for reqs in ((False, True, False, False), (True, False, False, False), (False, False, True, False), (False, False, False, True), (True, True, False, True)):
        h = torch.randn(2, 16, 2, 3, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(reqs[0])
        x = torch.randn(2, 16, 2, 3, dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(reqs[1])
        w1 = (torch.randn(32, 16, 1, 1, dtype=torch.float32) * 0.1).requires_grad_(reqs[2])
        w2 = (torch.randn(16, 32, 1, 1, dtype=torch.float32) * 0.1).requires_grad_(reqs[3])
        y = sdw.stem_pw_mlp_resid_wide(h, x, w1, w2)
        assert y.dtype == torch.bfloat16
        y.float().sum().backward()
        for t, rq in zip((h, x, w1, w2), reqs):
            if rq:
                assert t.grad is not None and t.grad.dtype == t.dtype and t.grad.shape == t.shape
            else:
                assert t.grad is None

    # 3. FP64 numerical gradcheck + `torch.library.opcheck` on CPU.
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(min(prev_thr, 2))
    try:
        hd = torch.randn(2, 8, 2, 2, dtype=torch.float64, requires_grad=True)
        xd = torch.randn(2, 8, 2, 2, dtype=torch.float64, requires_grad=True)
        w1d = (torch.randn(16, 8, 1, 1, dtype=torch.float64) * 0.2).requires_grad_(True)
        w2d = (torch.randn(8, 16, 1, 1, dtype=torch.float64) * 0.2).requires_grad_(True)
        assert torch.autograd.gradcheck(lambda a, b, c, d: sdw.stem_pw_mlp_resid_wide(a, b, c, d, gelu_approximate="none"), (hd, xd, w1d, w2d))
        assert torch.autograd.gradcheck(lambda a, b, c, d: sdw.stem_pw_mlp_resid_wide(a, b, c, d, gelu_approximate="tanh"), (hd, xd, w1d, w2d))
        torch.library.opcheck(
            sdw._pw_wide_fwd_op,
            (hd, xd, w1d, w2d, sdw._PW_GELU_EXACT, sdw._PW_DTYPE_TO_CODE[torch.float64], False),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
    finally:
        torch.set_num_threads(prev_thr)

    # 4. Degenerate & empty shapes (incl. H=W=1, C=1, N=0, H=0): exact FakeTensor stride parity & validation errors.
    for shape in ((0, 128, 4, 4), (2, 128, 0, 4), (1, 128, 1, 1), (2, 128, 1, 1), (2, 1, 4, 4)):
        N, C, H, W = shape
        for cl in (False, True):
            mf = torch.channels_last if cl else torch.contiguous_format
            hr = torch.empty(shape, memory_format=mf).zero_().requires_grad_(True)
            xr = torch.empty(shape, memory_format=mf).zero_().requires_grad_(True)
            w1r = torch.empty((2 * C, C, 1, 1), memory_format=mf).zero_().requires_grad_(True)
            w2r = torch.empty((C, 2 * C, 1, 1), memory_format=mf).zero_().requires_grad_(True)
            yr = sdw.stem_pw_mlp_resid_wide(hr, xr, w1r, w2r)
            yr.sum().backward()
            with FakeTensorMode():
                hf = torch.empty(shape, memory_format=mf, requires_grad=True)
                xf = torch.empty(shape, memory_format=mf, requires_grad=True)
                w1f = torch.empty((2 * C, C, 1, 1), memory_format=mf, requires_grad=True)
                w2f = torch.empty((C, 2 * C, 1, 1), memory_format=mf, requires_grad=True)
                yf = sdw.stem_pw_mlp_resid_wide(hf, xf, w1f, w2f)
                yf.sum().backward()
                assert yf.shape == yr.shape and yf.stride() == yr.stride()
                assert hf.grad.stride() == hr.grad.stride() and w1f.grad.stride() == w1r.grad.stride()

    # 5. Shape / dtype / approximate / op-boundary validation errors.
    h0 = torch.randn(1, 16, 4, 4)
    w1_0 = torch.randn(32, 16, 1, 1)
    w2_0 = torch.randn(16, 32, 1, 1)
    z0 = torch.randn(16, 32)
    with pytest.raises(ValueError):
        sdw.stem_pw_mlp_resid_wide(h0, torch.randn(1, 16, 4, 5), w1_0, w2_0)
    with pytest.raises(ValueError):
        sdw.stem_pw_mlp_resid_wide(h0, h0, torch.randn(32, 16, 3, 3), w2_0)
    with pytest.raises(ValueError):
        sdw.stem_pw_mlp_resid_wide(h0, h0, w1_0, w2_0, gelu_approximate="bad")
    with pytest.raises(ValueError):
        sdw.stem_pw_mlp_resid_wide(h0.long(), h0.long(), w1_0.long(), w2_0.long())
    with pytest.raises(ValueError):
        sdw._pw_wide_fwd_op(h0, h0, w1_0, w2_0, 99, 0, False)
    with pytest.raises(ValueError):
        sdw._pw_wide_fwd_op(h0, h0, w1_0, w2_0, 1, 99, False)
    with pytest.raises(ValueError):
        sdw._pw_wide_bwd_op(h0, h0, z0, z0, w1_0, w2_0, 99, 0, True, True, True, 0, 0, 0, False, False, False)
    with pytest.raises(ValueError):
        sdw._pw_wide_bwd_op(h0, h0, z0, z0, w1_0, w2_0, 1, 99, True, True, True, 0, 0, 0, False, False, False)
    assert not sdw.can_use_stem_pw_mlp_resid_wide(h0, h0, w1_0, w2_0, "bad")
    assert not sdw.can_use_stem_pw_mlp_resid_wide(h0.long(), h0.long(), w1_0.long(), w2_0.long(), "none")

    # 6. `torch.compile(fullgraph=True, dynamic=True)` with `mark_dynamic` on batch dim (#1579 [P1-1] SymInt safety).
    w1_dyn = (torch.randn(32, 16, 1, 1) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
    w2_dyn = (torch.randn(16, 32, 1, 1) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
    cfn_dyn = torch.compile(
        lambda a, b, c, d: sdw.stem_pw_mlp_resid_wide(a, b, c, d),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    for n_b in (2, 5):
        hd_b = torch.randn(n_b, 16, 4, 6).to(memory_format=torch.channels_last).requires_grad_(True)
        xd_b = torch.randn(n_b, 16, 4, 6).to(memory_format=torch.channels_last).requires_grad_(True)
        torch._dynamo.mark_dynamic(hd_b, 0)
        torch._dynamo.mark_dynamic(xd_b, 0)
        yd_b = cfn_dyn(hd_b, xd_b, w1_dyn, w2_dyn)
        yd_b.sum().backward()
        assert yd_b.shape == (n_b, 16, 4, 6) and hd_b.grad is not None and hd_b.grad.shape == (n_b, 16, 4, 6)

    # 7. #1600 [P1-1], [P1-2], [P2-3]: zero eager `aten.zeros` bwd materialization, `mark_non_differentiable(z2, a2)`,
    #    x-only `requires_grad` in-place `h` mutation safety, empty NCHW `x` + CL `dy` stride, and `AutocastCPU` parity.
    from torch.utils._python_dispatch import TorchDispatchMode

    for op in (
        torch.ops.gb300_stem_dw.dw3x3_gn_fwd.default,
        torch.ops.gb300_stem_dw.dw3x3_gn_bwd.default,
        torch.ops.gb300_stem_dw.pw_mlp_resid_wide_fwd.default,
        torch.ops.gb300_stem_dw.pw_mlp_resid_wide_bwd.default,
    ):
        assert op.has_kernel_for_dispatch_key("AutocastCUDA")
        assert op.has_kernel_for_dispatch_key("AutocastCPU")

    zeros_calls: list[Any] = []

    class _ZeroSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            if "zeros" in str(func):
                zeros_calls.append((str(func), args))
            return func(*args, **(kwargs or {}))

    hz = torch.randn(2, 16, 4, 4, requires_grad=True)
    xz = torch.randn(2, 16, 4, 4, requires_grad=True)
    w1z = (torch.randn(32, 16, 1, 1) * 0.1).requires_grad_(True)
    w2z = (torch.randn(16, 32, 1, 1) * 0.1).requires_grad_(True)
    yz_raw, z2_raw, a2_raw = sdw._pw_wide_fwd_op(hz, xz, w1z, w2z, sdw._PW_GELU_EXACT, 0, False)
    assert yz_raw.requires_grad and not z2_raw.requires_grad and not a2_raw.requires_grad
    with _ZeroSpy():
        yz = sdw.stem_pw_mlp_resid_wide(hz, xz, w1z, w2z)
        yz.sum().backward()
    assert not zeros_calls, zeros_calls

    h_mut = torch.randn(2, 16, 4, 4, requires_grad=False)
    x_only = torch.randn(2, 16, 4, 4, requires_grad=True)
    y_xonly = sdw.stem_pw_mlp_resid_wide(h_mut, x_only, w1z.detach(), w2z.detach())
    h_mut.add_(1.0)
    y_xonly.sum().backward()
    assert x_only.grad is not None and x_only.grad.shape == x_only.shape

    h_emp = torch.empty((2, 128, 0, 4), memory_format=torch.channels_last).requires_grad_(True)
    x_emp = torch.empty((2, 128, 0, 4), memory_format=torch.contiguous_format).requires_grad_(True)
    w1_emp = torch.zeros((256, 128, 1, 1), requires_grad=True)
    w2_emp = torch.zeros((128, 256, 1, 1), requires_grad=True)
    y_emp = sdw.stem_pw_mlp_resid_wide(h_emp, x_emp, w1_emp, w2_emp)
    dy_emp_cl = torch.empty((2, 128, 0, 4), memory_format=torch.channels_last)
    y_emp.backward(dy_emp_cl)
    assert x_emp.grad is not None and x_emp.grad.stride() == x_emp.stride()

    def _cpu_ac_fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        y = sdw.stem_pw_mlp_resid_wide(a, b, c, d)
        return y.float().sum() + (1000.0 if y.dtype == torch.float32 else 0.0)

    comp_cpu_ac = torch.compile(_cpu_ac_fn, backend="aot_eager", fullgraph=True)
    for ac_dt in (torch.bfloat16, torch.float16):
        for h_dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            ha = torch.randn(2, 8, 2, 2, dtype=h_dt, requires_grad=True)
            xa = torch.randn(2, 8, 2, 2, dtype=torch.float32, requires_grad=True)
            w1a = (torch.randn(16, 8, 1, 1, dtype=h_dt) * 0.1).requires_grad_(True)
            w2a = (torch.randn(8, 16, 1, 1, dtype=h_dt) * 0.1).requires_grad_(True)
            with torch.amp.autocast("cpu", dtype=ac_dt):
                y_up = fgn._fallback_convnext_pw_mlp_resid(ha.detach(), xa.detach(), w1a.detach(), w2a.detach(), "none")
                y_got = sdw.stem_pw_mlp_resid_wide(ha, xa, w1a, w2a)
                s_eag = _cpu_ac_fn(ha.detach(), xa.detach(), w1a.detach(), w2a.detach())
                s_cmp = comp_cpu_ac(ha.detach(), xa.detach(), w1a.detach(), w2a.detach())
            assert y_got.dtype == y_up.dtype, (ac_dt, h_dt, y_got.dtype, y_up.dtype)
            torch.testing.assert_close(y_got.float(), y_up.float(), rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(s_cmp, s_eag, rtol=1e-5, atol=1e-5)
            y_got.float().sum().backward()
            assert ha.grad is not None and ha.grad.dtype == h_dt and xa.grad is not None and xa.grad.dtype == torch.float32


@NEED_CUDA
def test_pw_mlp_resid_wide_cuda_opcheck_compile_and_cnx103_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1564/#1600: CUDA BF16+FP16 autocast parity, opcheck, fullgraph compile, and bidirectional `cnx103` composition."""
    import importlib.util
    from torch.utils._python_dispatch import TorchDispatchMode

    import second_opt.vos.fused_gn_gelu as fgn
    from second_opt.vos.models import HighResBoundaryStem

    torch.manual_seed(29)
    # 1. CUDA opcheck + AutocastCUDA parity (BF16 & FP16 + FP32 master weights, channels_last 1x1 weights).
    for ac_dt in (torch.bfloat16, torch.float16):
        hc = torch.randn(2, 128, 8, 8, device="cuda", dtype=ac_dt).to(memory_format=torch.channels_last).requires_grad_(True)
        xc = torch.randn(2, 128, 8, 8, device="cuda", dtype=ac_dt).to(memory_format=torch.channels_last).requires_grad_(True)
        w1c = (torch.randn(256, 128, 1, 1, device="cuda", dtype=torch.float32) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
        w2c = (torch.randn(128, 256, 1, 1, device="cuda", dtype=torch.float32) * 0.1).to(memory_format=torch.channels_last).requires_grad_(True)
        if ac_dt == torch.bfloat16:
            torch.library.opcheck(
                sdw._pw_wide_fwd_op,
                (hc, xc, w1c, w2c, sdw._PW_GELU_EXACT, sdw._PW_DTYPE_TO_CODE[torch.bfloat16], True),
                test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
            )
        dy = torch.randn_like(hc)
        h64, x64, w1_64, w2_64 = (t.detach().double().requires_grad_(True) for t in (hc, xc, w1c, w2c))
        y64 = x64 + torch.nn.functional.conv2d(torch.nn.functional.gelu(torch.nn.functional.conv2d(h64, w1_64)), w2_64)
        y64.backward(dy.double())
        with torch.amp.autocast("cuda", dtype=ac_dt):
            yc = sdw.stem_pw_mlp_resid_wide(hc, xc, w1c, w2c)
        assert yc.dtype == ac_dt and sdw._is_strict_channels_last(yc)
        yc.backward(dy)
        assert w1c.grad is not None and w1c.grad.dtype == torch.float32 and sdw._is_strict_channels_last(w1c.grad)
        assert w2c.grad is not None and w2c.grad.dtype == torch.float32 and sdw._is_strict_channels_last(w2c.grad)
        torch.testing.assert_close(yc.double(), y64, rtol=2e-2, atol=2e-2)
        for got, ref in ((hc.grad.double(), h64.grad), (xc.grad.double(), x64.grad), (w1c.grad.double(), w1_64.grad), (w2c.grad.double(), w2_64.grad)):
            rel = (got - ref).norm() / ref.norm().clamp_min(1e-12)
            assert rel.item() < 1e-2
        if ac_dt == torch.bfloat16:
            hc_bf16, xc_bf16, w1c_bf16, w2c_bf16, yc_bf16 = hc, xc, w1c, w2c, yc

    # 2. `torch.compile(fullgraph=True)` keeps `gb300_stem_dw.pw_mlp_resid_wide_fwd` opaque (not split into mm+add).
    seen_ops: list[str] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        seen_ops.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    comp_fn = torch.compile(
        lambda a, b, c, d: sdw.stem_pw_mlp_resid_wide(a, b, c, d), backend=backend, fullgraph=True, dynamic=True
    )
    hc_d, xc_d = hc_bf16.detach(), xc_bf16.detach()
    torch._dynamo.mark_dynamic(hc_d, 0)
    torch._dynamo.mark_dynamic(xc_d, 0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_comp = comp_fn(hc_d, xc_d, w1c_bf16.detach(), w2c_bf16.detach())
    assert any("pw_mlp_resid_wide_fwd" in op for op in seen_ops), seen_ops
    assert torch.equal(y_comp, yc_bf16.detach())

    # 3. Bidirectional composition & unpatch with `fgn.fused_convnext_pw_mlp_resid` (`C<=64`) + `stem_pw_mlp_resid_wide` (`C>64`).
    #    Tests BOTH a deterministic `fgn.fused_convnext_pw_mlp_resid` wrapper AND real `convnext_pw_mlp_resid_sm103` when present.
    orig_fgn_pw = fgn.fused_convnext_pw_mlp_resid
    calls: dict[str, list[int]] = {"c64_hook": [], "wide_pw": []}
    real_wide = sdw.stem_pw_mlp_resid_wide

    def spy_wide(h, x, w1, w2, *, gelu_approximate="none"):
        calls["wide_pw"].append(int(h.shape[1]))
        return real_wide(h, x, w1, w2, gelu_approximate=gelu_approximate)

    monkeypatch.setattr(sdw, "stem_pw_mlp_resid_wide", spy_wide)

    def install_c64_hook() -> None:
        prev = fgn.fused_convnext_pw_mlp_resid

        def wrapped(h, x, w1, w2, *, gelu_approximate="none"):
            calls["c64_hook"].append(int(h.shape[1]))
            return prev(h, x, w1, w2, gelu_approximate=gelu_approximate)

        wrapped._prev = prev  # type: ignore[attr-defined]
        fgn.fused_convnext_pw_mlp_resid = wrapped  # type: ignore[assignment]

    def uninstall_c64_hook() -> None:
        fgn.fused_convnext_pw_mlp_resid = fgn.fused_convnext_pw_mlp_resid._prev  # type: ignore[attr-defined]

    frames = torch.randn(1, 2, 3, 64, 64, device="cuda", dtype=torch.bfloat16)
    pm = torch.zeros(1, 1, 64, 64, device="cuda", dtype=torch.bfloat16)
    for stem_first in (True, False):
        for unpatch_stem_first in (True, False):
            calls["c64_hook"].clear()
            calls["wide_pw"].clear()
            stem = HighResBoundaryStem(c2=64, c4=128).cuda()
            stem._channels_last_input = True
            for m in stem.modules():
                if isinstance(m, torch.nn.Conv2d) and m.weight.ndim == 4:
                    m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
            if stem_first:
                sdw.patch_stem_dw3x3_gn(stem)
                install_c64_hook()
            else:
                install_c64_hook()
                sdw.patch_stem_dw3x3_gn(stem)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f2, f4 = stem(frames, pm)
            (f2.sum() + f4.sum()).backward()
            assert calls["c64_hook"] == [64], calls
            assert calls["wide_pw"] == [128], calls
            if unpatch_stem_first:
                assert sdw.unpatch_stem_dw3x3_gn(stem) == 2
                uninstall_c64_hook()
            else:
                uninstall_c64_hook()
                assert sdw.unpatch_stem_dw3x3_gn(stem) == 2
            assert fgn.fused_convnext_pw_mlp_resid is orig_fgn_pw

    # Also test real `convnext_pw_mlp_resid_sm103` in BOTH patch orders, asserting `gb300_cnx103.pw_mlp_resid_fwd` on C=64.
    if importlib.util.find_spec("gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103") is not None:
        from gb300_speedup_lab.loss_corr.convnext_pw_mlp_resid_sm103 import (
            patch_convnext_pw_mlp_resid_sm103,
            unpatch_convnext_pw_mlp_resid_sm103,
        )

        dispatched: list[tuple[str, int]] = []

        class _OpSpy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                fn_s = str(func)
                if "gb300_cnx103.pw_mlp_resid_fwd" in fn_s or "gb300_stem_dw.pw_mlp_resid_wide_fwd" in fn_s:
                    dispatched.append((fn_s, int(args[0].shape[1])))
                return func(*args, **(kwargs or {}))

        for stem_first in (True, False):
            try:
                calls["wide_pw"].clear()
                dispatched.clear()
                stem = HighResBoundaryStem(c2=64, c4=128).cuda()
                stem._channels_last_input = True
                for m in stem.modules():
                    if isinstance(m, torch.nn.Conv2d) and m.weight.ndim == 4:
                        m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
                if stem_first:
                    sdw.patch_stem_dw3x3_gn(stem)
                    patch_convnext_pw_mlp_resid_sm103(include_gen9=False)
                else:
                    patch_convnext_pw_mlp_resid_sm103(include_gen9=False)
                    sdw.patch_stem_dw3x3_gn(stem)
                with _OpSpy(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f2, f4 = stem(frames, pm)
                (f2.sum() + f4.sum()).backward()
                assert calls["wide_pw"] == [128]
                assert any("gb300_cnx103.pw_mlp_resid_fwd" in n and c == 64 for n, c in dispatched), dispatched
                assert any("gb300_stem_dw.pw_mlp_resid_wide_fwd" in n and c == 128 for n, c in dispatched), dispatched
                assert sdw.unpatch_stem_dw3x3_gn(stem) == 2
            finally:
                unpatch_convnext_pw_mlp_resid_sm103()
