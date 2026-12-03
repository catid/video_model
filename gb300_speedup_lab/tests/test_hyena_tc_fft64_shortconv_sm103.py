"""Walnut P3a': Toeplitz-GEMM HyenaND 2D conv (`gb300_speedup_lab/loss_corr/hyena_tc_fft64_shortconv_sm103.py`).

CPU: dispatch/fallback, per-install closure + lab-holder rebind, FakeTensor strides, validation, offline sm_103a PTXAS.
GB300: fwd/bwd parity vs FP64 + upstream (bf16/fp16/fp32, KH!=KW, partial tiles, T=1, non-16B views, empty, autocast,
opcheck, checkpoint, compile fullgraph, HyenaND3D module spy-verified parity, runtime 0-spill / SMEM <= 99 KiB).
"""
from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
import tempfile
import types

import pytest
import torch

from gb300_speedup_lab.loss_corr import hyena_tc_fft64_shortconv_sm103 as tc

NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _ref64(x, k, sc, crop_h, crop_w):
    """FP64 reference: crop(full 2D linear conv) + shortcut, via zero-padded FFT, with autograd."""
    B, C, T, H, W = x.shape
    _, C_k, KH, KW = k.shape
    gs = C // C_k
    FH, FW = max(H + KH, crop_h + H), max(W + KW, crop_w + W)
    fx = torch.fft.rfft2(x, s=(FH, FW))
    fk = torch.fft.rfft2(k, s=(FH, FW))[0].repeat_interleave(gs, 0)[None, :, None]
    full = torch.fft.irfft2(fx * fk, s=(FH, FW))
    return full[..., crop_h:crop_h + H, crop_w:crop_w + W] + sc.view(1, C, 1, 1, 1) * x


def _rel(a, b):
    ad, bd = a.detach().double(), b.detach().double()
    return float((ad - bd).abs().max() / bd.abs().max().clamp_min(1e-30))


# ----------------------------------------------------------------------------------------------------------------
# CPU
# ----------------------------------------------------------------------------------------------------------------
def test_cpu_eligibility_and_fallback_dispatch():
    x = torch.randn(1, 8, 2, 32, 32)
    k = torch.randn(1, 4, 32, 32)
    sc = torch.ones(8)
    assert not tc.toep_eligible(x, k, 31, 31, sc)
    from second_opt.vos import hyena_nd as hnd

    orig = hnd._hyena_fftconv2d_v1_fwd_op
    seen = {}

    def _spy(*a, **kw):
        seen["called"] = True
        return torch.zeros_like(a[0])

    hnd._hyena_fftconv2d_v1_fwd_op = _spy
    try:
        assert tc.patch_hyena_toeplitz_fftconv() is True
        assert getattr(hnd._hyena_fftconv2d_v1_fwd_op, "_is_hyena_toeplitz", False) is True
        assert tc.patch_hyena_toeplitz_fftconv() is False
        out = hnd._hyena_fftconv2d_v1_fwd_op(x, k, sc, 31, 31, True)
        assert seen.get("called") and torch.equal(out, torch.zeros_like(x))
        assert tc.unpatch_hyena_toeplitz_fftconv() is True
        assert hnd._hyena_fftconv2d_v1_fwd_op is _spy
    finally:
        tc.unpatch_hyena_toeplitz_fftconv()
        hnd._hyena_fftconv2d_v1_fwd_op = orig


def test_cpu_unpatch_identity_foreign_wrapper_and_repatch():
    from second_opt.vos import hyena_nd as hnd

    orig = hnd._hyena_fftconv2d_v1_fwd_op
    calls = []

    def _base(*a, **kw):
        calls.append("base")
        return torch.zeros_like(a[0])

    hnd._hyena_fftconv2d_v1_fwd_op = _base
    try:
        assert tc.patch_hyena_toeplitz_fftconv() is True
        disp1 = hnd._hyena_fftconv2d_v1_fwd_op

        def _foreign(x, k, sc, ch, cw, save_cache=True):
            calls.append("foreign")
            return disp1(x, k, sc, ch, cw, save_cache)

        hnd._hyena_fftconv2d_v1_fwd_op = _foreign
        # Unpatch leaves foreign wrapper intact AND disp1's closure still resolves _base (zero KeyError)
        assert tc.unpatch_hyena_toeplitz_fftconv() is False
        assert hnd._hyena_fftconv2d_v1_fwd_op is _foreign
        x, k, sc = torch.randn(1, 8, 2, 32, 32), torch.randn(1, 4, 32, 32), torch.ones(8)
        _ = hnd._hyena_fftconv2d_v1_fwd_op(x, k, sc, 31, 31, True)
        assert calls == ["foreign", "base"]

        # Repatching on top of _foreign wraps _foreign cleanly (zero RecursionError)
        calls.clear()
        assert tc.patch_hyena_toeplitz_fftconv() is True
        _ = hnd._hyena_fftconv2d_v1_fwd_op(x, k, sc, 31, 31, True)
        assert calls == ["foreign", "base"]
        assert tc.unpatch_hyena_toeplitz_fftconv() is True
        assert hnd._hyena_fftconv2d_v1_fwd_op is _foreign
    finally:
        hnd._hyena_fftconv2d_v1_fwd_op = orig
        tc.unpatch_hyena_toeplitz_fftconv()


def test_cpu_rebinds_loaded_lab_holders_and_late_imports(monkeypatch):
    from second_opt.vos import hyena_nd as hnd

    fake_pre = types.ModuleType("gb300_speedup_lab.loss_corr._fake_toep_holder_pre")
    fake_late = types.ModuleType("gb300_speedup_lab.loss_corr._fake_toep_holder_late")
    orig = hnd._hyena_fftconv2d_v1_fwd_op
    fake_pre._hyena_fftconv2d_v1_fwd_op = orig
    monkeypatch.setitem(sys.modules, fake_pre.__name__, fake_pre)
    monkeypatch.setattr(tc, "_LAB_V1_HOLDER_MODULES", (fake_pre.__name__, fake_late.__name__))
    try:
        assert tc.patch_hyena_toeplitz_fftconv() is True
        assert getattr(fake_pre._hyena_fftconv2d_v1_fwd_op, "_is_hyena_toeplitz", False)
        # Simulate a lab module imported AFTER patch() capturing hnd._hyena_fftconv2d_v1_fwd_op by value
        fake_late._hyena_fftconv2d_v1_fwd_op = hnd._hyena_fftconv2d_v1_fwd_op
        monkeypatch.setitem(sys.modules, fake_late.__name__, fake_late)
        assert tc.unpatch_hyena_toeplitz_fftconv() is True
        assert fake_pre._hyena_fftconv2d_v1_fwd_op is orig
        assert fake_late._hyena_fftconv2d_v1_fwd_op is orig
        assert hnd._hyena_fftconv2d_v1_fwd_op is orig
    finally:
        hnd._hyena_fftconv2d_v1_fwd_op = orig


@pytest.mark.parametrize("H,W", [(32, 32), (16, 16), (24, 32), (32, 16), (40, 32), (32, 24)])
def test_cpu_eligibility_matrix(H, W, monkeypatch):
    x = torch.empty(1, 8, 2, H, W, device="meta", dtype=torch.bfloat16)
    k = torch.empty(1, 4, H, W, device="meta")
    sc = torch.empty(8, device="meta")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert tc.toep_eligible(x, k, H - 1, W - 1, sc) == (W in (16, 32) and H <= 32)
    assert not tc.toep_eligible(x, torch.empty(2, 4, H, W, device="meta"), H - 1, W - 1, sc)  # FiLM
    if W in (16, 32) and H <= 32:
        # Empty dims, bad shortcut, huge C_k, and circular-wrap windows must all reject -> upstream
        assert not tc.toep_eligible(torch.empty(0, 8, 2, H, W, device="meta", dtype=torch.bfloat16), k, H - 1, W - 1, sc)
        assert not tc.toep_eligible(torch.empty(1, 8, 0, H, W, device="meta", dtype=torch.bfloat16), k, H - 1, W - 1, sc)
        assert not tc.toep_eligible(x, torch.empty(1, 4, 0, W, device="meta"), H - 1, W - 1, sc)
        assert not tc.toep_eligible(x, k, H - 1, W - 1, torch.empty(1, device="meta"))
        assert not tc.toep_eligible(x, k, H - 1, W - 1, torch.empty(8, device="meta", dtype=torch.int32))
        big_x = torch.empty(1, 65536, 1, H, W, device="meta", dtype=torch.bfloat16)
        assert not tc.toep_eligible(big_x, torch.empty(1, 65536, H, W, device="meta"), H - 1, W - 1)
    assert not tc.toep_eligible(
        torch.empty(1, 8, 2, 16, 16, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 4, 32, 32, device="meta"), 0, 0, sc,
    )
    assert not tc.toep_eligible(
        torch.empty(1, 8, 2, 32, 32, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 4, 32, 32, device="meta"), 48, 48, sc,
    )
    assert not tc.toep_eligible(
        torch.empty(1, 8, 2, 1, 16, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 4, 3, 16, device="meta"), 0, 15, sc,
    )


def test_cpu_fake_tensor_strides_validation_and_autocast_reg():
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert torch._C._dispatch_has_kernel_for_dispatch_key("gb300_hyena_tc::toep_conv2d_fwd", "AutocastCUDA")
    assert torch._C._dispatch_has_kernel_for_dispatch_key("gb300_hyena_tc::toep_conv2d_bwd", "AutocastCUDA")

    with FakeTensorMode():
        # Non-canonical size-1 x stride + channels_last k + strided shortcut
        x = torch.empty_strided((1, 16, 1, 32, 32), (32768, 1024, 16384, 32, 1), dtype=torch.bfloat16, device="cuda")
        k = torch.empty(1, 4, 32, 32, dtype=torch.float32, device="cuda").to(memory_format=torch.channels_last)
        sc = torch.empty(32, dtype=torch.float32, device="cuda")[::2]
        y = tc._toep_conv2d_fwd_op(x, k, sc, 31, 31)
        assert y.shape == x.shape and y.stride() == (16384, 1024, 1024, 32, 1)
        dx, dk, dsc = tc._toep_conv2d_bwd_op(x, k, sc, y, 31, 31, True, True, True)
        assert dx.stride() == (16384, 1024, 1024, 32, 1)
        assert dk.stride() == (4096, 1024, 32, 1) and dsc.stride() == (1,)
        dx0, dk0, dsc1 = tc._toep_conv2d_bwd_op(x, k, sc, y, 31, 31, False, False, True)
        assert dx0.shape == (0,) and dk0.shape == (0,) and dsc1.shape == (16,)

        with pytest.raises(ValueError):
            tc._toep_conv2d_fwd_op(x, k, sc[:4], 31, 31)
        with pytest.raises(ValueError):
            tc._toep_conv2d_bwd_op(x, k, sc, y[:, :8], 31, 31)
        with pytest.raises(ValueError):
            tc._toep_conv2d_fwd_op(torch.empty(1, 16, 2, 32, 24, dtype=torch.bfloat16, device="cuda"), k, sc, 31, 23)
        with pytest.raises(ValueError):
            tc._toep_conv2d_bwd_op(torch.empty(1, 16, 2, 32, 0, dtype=torch.bfloat16, device="cuda"), k, sc,
                                   torch.empty(1, 16, 2, 32, 0, dtype=torch.bfloat16, device="cuda"), 31, 31)

        # #1565-1..4: None defaults, float8/float64 rejection, gridDim.x >= 65536 safe, foreign/memset disarm on unpatch
        import inspect
        assert inspect.signature(tc.toep_conv2d_fwd).parameters["BN"].default is None
        assert inspect.signature(tc.toep_conv2d_bwd).parameters["dk_maxnreg"].default is None
        for bad_dt in (torch.float8_e4m3fn, torch.float64):
            kb = torch.empty(1, 4, 32, 32, dtype=bad_dt, device="cuda")
            sb = torch.empty(16, dtype=bad_dt, device="cuda")
            assert not tc.toep_eligible(x, kb, 31, 31, sc) and not tc.toep_eligible(x, k, 31, 31, sb)
            with pytest.raises(ValueError):
                tc._toep_conv2d_fwd_op(x, kb, sc, 31, 31)
            with pytest.raises(ValueError):
                tc._toep_conv2d_fwd_op(x, k, sb, 31, 31)

        # Large F_per_g = 32 * 2048 * 64 = 4,194,304 -> sub-batched cleanly (gridDim.y <= 65535); B=1 gt > limit rejected
        xg = torch.empty(32, 2048, 64, 32, 32, dtype=torch.float32, device="cuda")
        kg = torch.empty(1, 1, 32, 32, dtype=torch.float32, device="cuda")
        scg = torch.empty(2048, dtype=torch.float32, device="cuda")
        assert tc.toep_eligible(xg, kg, 31, 31, scg)
        assert tc._toep_conv2d_fwd_op(xg, kg, scg, 31, 31).shape == xg.shape
        x_gt_over = torch.empty(1, 32768, 130, 16, 16, dtype=torch.bfloat16, device="cuda")
        k_gt_over = torch.empty(1, 1, 16, 16, dtype=torch.bfloat16, device="cuda")
        assert not tc.toep_eligible(x_gt_over, k_gt_over, 15, 15)
        with pytest.raises(ValueError):
            tc._toep_conv2d_fwd_op(x_gt_over, k_gt_over, torch.empty(32768, device="cuda"), 15, 15)

        # Foreign / memset wrapper capturing disp1 must disarm disp1 on unpatch_hyena_toeplitz_fftconv()
        from second_opt.vos import hyena_nd as hnd

        orig_hnd = hnd._hyena_fftconv2d_v1_fwd_op
        events = []
        hnd._hyena_fftconv2d_v1_fwd_op = lambda x_, *_: (events.append("base"), torch.empty_like(x_))[1]
        try:
            assert tc.patch_hyena_toeplitz_fftconv() is True
            captured = hnd._hyena_fftconv2d_v1_fwd_op

            def _memset_wrap(x_, k_, sc_, ch_, cw_, save_cache=True):
                if getattr(captured, "_is_hyena_toeplitz", False):
                    return captured(x_, k_, sc_, ch_, cw_, save_cache)
                events.append("zero_memset")
                return torch.empty_like(x_)

            hnd._hyena_fftconv2d_v1_fwd_op = _memset_wrap
            assert tc.unpatch_hyena_toeplitz_fftconv() is False
            assert getattr(captured, "_is_hyena_toeplitz", True) is False
            _ = hnd._hyena_fftconv2d_v1_fwd_op(x, k, sc, 31, 31, True)
            assert events == ["zero_memset"]
            _ = captured(x, k, sc, 31, 31, True)
            assert events == ["zero_memset", "base"]
        finally:
            hnd._hyena_fftconv2d_v1_fwd_op = orig_hnd
            tc.unpatch_hyena_toeplitz_fftconv()


def test_offline_sm103a_ptxas_zero_spills():
    """Compile-only sm_103a PTXAS audit (plain + --regAllocOptLevel=2) across bf16/fp16/fp32 and W in {16, 32}."""
    from concurrent.futures import ThreadPoolExecutor

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    tgt = GPUTarget("cuda", 103, 32)
    ptx_jobs: list[tuple[str, dict, str]] = []

    def _stage(fn, sig_list, consts, opts, ptr_idxs):
        sig = {fn.arg_names[i]: t for i, t in enumerate(sig_list)}
        attrs = {(i,): [["tt.divisibility", 16]] for i in ptr_idxs}
        res = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs), target=tgt, options=opts)
        assert int(getattr(res, "n_spills", 0)) == 0, (fn.__name__, consts, res.n_spills)
        assert int(res.metadata.shared) <= 99 * 1024, (fn.__name__, consts, res.metadata.shared)
        ptx_jobs.append((fn.__name__, dict(consts), res.asm["ptx"]))

    def _run_l2(job: tuple[str, dict, str]) -> None:
        name, consts, ptx_text = job
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", dir="/dev/shm", delete=False) as f:
            f.write(ptx_text)
            p = f.name
        try:
            out = subprocess.check_output([ptxas, "-arch=sm_103a", "-v", "--regAllocOptLevel=2", p, "-o", os.devnull],
                                          stderr=subprocess.STDOUT, text=True)
            sp = tuple(int(v) for v in re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", out
            ).groups())
            assert sp == (0, 0, 0), (name, consts, sp, out)
        finally:
            os.unlink(p)

    shapes = ((32, 32, 8), (32, 32, 1), (16, 16, 8), (16, 16, 1), (24, 32, 8), (1, 16, 1), (17, 32, 1))
    for dt_s, prec, is_f32 in (("*bf16", "tf32", False), ("*fp16", "tf32", False), ("*fp32", "tf32x3", True)):
        fcfg = tc.TOEP_FWD_CFG_FP32 if is_f32 else tc.TOEP_FWD_CFG
        bcfg = tc.TOEP_BWD_CFG_FP32 if is_f32 else tc.TOEP_BWD_CFG
        for (H, W, gs) in shapes:
            _stage(
                tc._toep_conv2d_fwd_kernel,
                [dt_s, "*fp32", "*fp32", dt_s, dt_s, dt_s, "i32", "i32", "i32", "i32", "i32"],
                {"H": H, "W": W, "KH": H, "KW": W, "CROP_H": H - 1, "CROP_W": W - 1, "GROUP_SIZE": gs,
                 "TRANS": False, "COMPUTE_DS": False, "BM": fcfg["BM"], "BN": fcfg["BN"], "BK": fcfg["BK"], "PREC": prec},
                {"num_warps": fcfg["num_warps"], "num_stages": fcfg["num_stages"]}, (0, 1, 2, 3, 4, 5),
            )
            for cds in (True, False):
                _stage(
                    tc._toep_conv2d_fwd_kernel,
                    [dt_s, "*fp32", "*fp32", dt_s, dt_s, "*fp32" if cds else dt_s, "i32", "i32", "i32", "i32", "i32"],
                    {"H": H, "W": W, "KH": H, "KW": W, "CROP_H": H - 1, "CROP_W": W - 1, "GROUP_SIZE": gs,
                     "TRANS": True, "COMPUTE_DS": cds, "BM": bcfg["BM"], "BN": bcfg["BN"], "BK": bcfg["BK"], "PREC": prec},
                    {"num_warps": bcfg["num_warps"], "num_stages": bcfg["num_stages"]}, (0, 1, 2, 3, 4, 5),
                )
            _stage(
                tc._toep_conv2d_dk_v2_kernel,
                [dt_s, dt_s, "*fp32", "i32", "i32", "i32", "i32", "i32"],
                {"H": H, "W": W, "KH": H, "CROP_H": H - 1, "GROUP_SIZE": gs, "DHB": 128 // W,
                 "BH": bcfg["dk_bh"], "BF": bcfg["dk_bf"], "NATIVE_16": not is_f32, "PREC": prec},
                {"num_warps": bcfg["dk_warps"], "num_stages": bcfg["dk_stages"], "maxnreg": 255 if is_f32 else 224},
                (0, 1, 2),
            )
            _stage(
                tc._toep_dsc_only_kernel,
                [dt_s, dt_s, "*fp32", "i32"],
                {"S": H * W, "BS": min(256, triton.next_power_of_2(H * W))},
                {"num_warps": 4},
                (0, 1, 2),
            )
    assert len(ptx_jobs) == 105
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(_run_l2, ptx_jobs))


# ----------------------------------------------------------------------------------------------------------------
# GB300
# ----------------------------------------------------------------------------------------------------------------
_CASES = [
    # B, C, C_k, T, H, W, KH, KW, crop_h, crop_w, dtype
    (2, 64, 8, 4, 32, 32, 32, 32, 31, 31, torch.bfloat16),
    (1, 48, 16, 3, 32, 32, 32, 32, 31, 31, torch.float16),
    (1, 32, 8, 2, 32, 32, 32, 32, 31, 31, torch.float32),
    (2, 32, 32, 5, 16, 16, 16, 16, 15, 15, torch.bfloat16),       # 256^2 grid, gs=1, odd T
    (1, 24, 8, 3, 24, 32, 24, 32, 23, 31, torch.float32),         # non-square H<W
    (1, 16, 4, 2, 32, 32, 32, 32, 15, 7, torch.float32),          # non-centered crops
    (3, 40, 8, 7, 32, 32, 32, 32, 31, 31, torch.bfloat16),        # ragged frames per group (105)
    (1, 32, 8, 3, 24, 32, 24, 32, 23, 31, torch.bfloat16),
    (1, 32, 8, 2, 20, 32, 20, 32, 19, 31, torch.float16),
    (1, 32, 16, 2, 16, 16, 16, 16, 15, 15, torch.float16),
    (1, 24, 8, 2, 24, 32, 15, 21, 14, 20, torch.bfloat16),        # independent KH != H, KW != W
    (1, 16, 8, 2, 17, 32, 17, 25, 16, 24, torch.bfloat16),        # partial spatial tile (H*W=544 % 128 != 0)
    (1, 16, 16, 1, 1, 16, 1, 16, 0, 15, torch.bfloat16),          # T=1, H=1 specialization edge case
]


@NEED_CUDA
@pytest.mark.parametrize("case", _CASES)
def test_gpu_fwd_bwd_parity_vs_fp64_and_upstream(case):
    from second_opt.vos import hyena_nd as hnd

    B, C, C_k, T, H, W, KH, KW, ch, cw, dt = case
    torch.manual_seed(0)
    x = torch.randn(B, C, T, H, W, device="cuda", dtype=dt)
    k = torch.randn(1, C_k, KH, KW, device="cuda", dtype=torch.float32) * 0.05
    sc = torch.randn(C, device="cuda", dtype=torch.float32)
    dy = torch.randn_like(x)
    xd, kd, sd = (t.detach().double().requires_grad_(True) for t in (x, k, sc))
    y64 = _ref64(xd, kd, sd, ch, cw)
    y64.backward(dy.double())

    xt, kt, st = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
    assert tc.toep_eligible(xt, kt, ch, cw, st)
    y = tc.toeplitz_conv2d(xt, kt, st, ch, cw)
    y.backward(dy)
    err = {"y": _rel(y, y64), "dx": _rel(xt.grad, xd.grad), "dk": _rel(kt.grad, kd.grad), "dsc": _rel(st.grad, sd.grad)}

    up = {}
    if hnd._can_use_nyq64(H, W, KH, KW, ch, cw) or (2 * H <= 32 and 2 * W <= 32):
        xu, ku, su = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
        yu = hnd._hyena_fftconv2d_v2_fwd_op(xu, ku, su, ch, cw, True)[0]
        yu.backward(dy)
        up = {"y": _rel(yu, y64), "dx": _rel(xu.grad, xd.grad), "dk": _rel(ku.grad, kd.grad), "dsc": _rel(su.grad, sd.grad)}
    tol = {torch.bfloat16: 8e-3, torch.float16: 2e-3, torch.float32: 2e-6}[dt]
    for name, e in err.items():
        assert e <= tol, (name, err, up)
        if up:
            assert e <= max(1.5 * up[name], tol / 4), (name, err, up)


@NEED_CUDA
def test_gpu_unaligned_views_strides_empty_needs_grad_and_wrap_fallback(monkeypatch):
    from second_opt.vos import hyena_nd as hnd
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. Non-16-byte-aligned contiguous slices across bf16/fp16/fp32
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        bx = torch.randn(1 + 2 * 16 * 2 * 16 * 16, device="cuda", dtype=dt)
        bk = torch.randn(1 + 4 * 16 * 16, device="cuda", dtype=torch.float32) * 0.05
        bs = torch.randn(1 + 16, device="cuda", dtype=dt)
        bdy = torch.randn_like(bx)
        xu = bx[1:].view(2, 16, 2, 16, 16).requires_grad_(True)
        ku = bk[1:].view(1, 4, 16, 16).requires_grad_(True)
        su = bs[1:].view(16).requires_grad_(True)
        dyu = bdy[1:].view(2, 16, 2, 16, 16)
        assert (xu.data_ptr() & 15) != 0 and (ku.data_ptr() & 15) != 0
        yu = tc.toeplitz_conv2d(xu, ku, su, 15, 15)
        yu.backward(dyu)
        y64 = _ref64(xu.detach().double(), ku.detach().double(), su.detach().double(), 15, 15)
        assert _rel(yu, y64) <= (8e-3 if dt == torch.bfloat16 else 2e-3)

    # 2. Eager vs FakeTensor stride parity on channels_last k + strided sc + non-canonical size-1 x
    x_nc = torch.empty_strided((1, 16, 1, 32, 32), (32768, 1024, 16384, 32, 1), device="cuda", dtype=torch.bfloat16).normal_()
    k_cl = (torch.randn(1, 4, 32, 32, device="cuda") * 0.05).to(memory_format=torch.channels_last)
    sc_s = torch.randn(32, device="cuda")[::2]
    y_e = tc._toep_conv2d_fwd_op(x_nc, k_cl, sc_s, 31, 31)
    dx_e, dk_e, dsc_e = tc._toep_conv2d_bwd_op(x_nc, k_cl, sc_s, y_e, 31, 31)
    with FakeTensorMode() as fm:
        xf, kf, sf, yf = (fm.from_tensor(t) for t in (x_nc, k_cl, sc_s, y_e))
        yf_out = tc._toep_conv2d_fwd_op(xf, kf, sf, 31, 31)
        dxf, dkf, dscf = tc._toep_conv2d_bwd_op(xf, kf, sf, yf, 31, 31)
    assert y_e.stride() == yf_out.stride()
    assert dx_e.stride() == dxf.stride() and dk_e.stride() == dkf.stride() and dsc_e.stride() == dscf.stride()

    # 3. Empty B=0 / T=0 / C=0
    for shp, sc_n in (((0, 16, 2, 16, 16), 16), ((1, 16, 0, 16, 16), 16), ((1, 0, 2, 16, 16), 0)):
        xe = torch.empty(shp, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ke = torch.randn(1, 4, 16, 16, device="cuda", requires_grad=True)
        se = torch.randn(sc_n, device="cuda", requires_grad=True)
        ye = tc.toeplitz_conv2d(xe, ke, se, 15, 15)
        ye.backward(torch.empty_like(ye))
        assert ye.shape == shp and xe.grad.shape == shp
        assert torch.count_nonzero(ke.grad) == 0 and torch.count_nonzero(se.grad) == 0

    # 4. Partial needs_input_grad (shortcut-only skips 128 MiB dk buffer) & Inf*0 NaN guard
    xs = torch.randn(4, 256, 4, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=False)
    ks = torch.randn(1, 64, 32, 32, device="cuda", requires_grad=False)
    ss = torch.randn(256, device="cuda", requires_grad=True)
    dys = torch.randn_like(xs)
    ys = tc.toeplitz_conv2d(xs, ks, ss, 31, 31)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m0 = torch.cuda.memory_allocated()
    ys.backward(dys)
    peak_delta = torch.cuda.max_memory_allocated() - m0
    assert peak_delta < 4 * 1024 * 1024, f"shortcut-only bwd allocated {peak_delta / 2**20:.2f} MiB"
    assert _rel(ss.grad, (dys.double() * xs.double()).sum(dim=(0, 2, 3, 4))) < 1e-5

    xh = torch.zeros(1, 1, 1, 1, 16, device="cuda", dtype=torch.float32)
    xh[..., 15] = 1e30
    kh = torch.zeros(1, 1, 1, 16, device="cuda", requires_grad=True)
    sh = torch.zeros(1, device="cuda")
    tc.toeplitz_conv2d(xh, kh, sh, 0, 0).backward(xh)
    assert not torch.isnan(kh.grad).any() and float(kh.grad[0, 0, 0, 15]) == 0.0

    # 5. Circular-wrap shapes delegate cleanly to upstream when patched
    xw = torch.randn(1, 8, 2, 16, 16, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(1, 4, 32, 32, device="cuda") * 0.05
    sw = torch.randn(8, device="cuda")
    y_up = hnd._hyena_fftconv2d_v1_fwd_op(xw, kw, sw, 0, 0, True)
    try:
        tc.patch_hyena_toeplitz_fftconv()
        y_pat = hnd._hyena_fftconv2d_v1_fwd_op(xw, kw, sw, 0, 0, True)
    finally:
        tc.unpatch_hyena_toeplitz_fftconv()
    assert torch.equal(y_up, y_pat)

    # 6. Sub-batch gridDim.y chunking parity (`b_step < B`) when _MAX_GRID_Y is small
    xc_b = torch.randn(5, 32, 8, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kc_b = (torch.randn(1, 2, 16, 16, device="cuda") * 0.05).requires_grad_(True)
    sc_b = torch.randn(32, device="cuda", requires_grad=True)
    dyc_b = torch.randn_like(xc_b)
    y_full = tc.toeplitz_conv2d(xc_b, kc_b, sc_b, 15, 15)
    y_full.backward(dyc_b)
    g_full = (xc_b.grad.clone(), kc_b.grad.clone(), sc_b.grad.clone())
    for t in (xc_b, kc_b, sc_b):
        t.grad = None
    monkeypatch.setattr(tc, "_MAX_GRID_Y", 2)
    y_sub = tc.toeplitz_conv2d(xc_b, kc_b, sc_b, 15, 15)
    y_sub.backward(dyc_b)
    assert torch.equal(y_full, y_sub) and torch.equal(g_full[0], xc_b.grad) and torch.equal(g_full[1], kc_b.grad)
    assert _rel(g_full[2], sc_b.grad) < 1e-6


@NEED_CUDA
def test_gpu_opcheck_autocast_and_checkpoint():
    from second_opt.vos import hyena_nd as hnd
    from torch.utils.checkpoint import checkpoint

    x = torch.randn(1, 16, 2, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = (torch.randn(1, 4, 16, 16, device="cuda") * 0.05).requires_grad_(True)
    sc = torch.randn(16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    tests = ("test_schema", "test_autograd_registration", "test_faketensor")
    torch.library.opcheck(tc._toep_conv2d_fwd_op, (x, k, sc, 15, 15), test_utils=tests)
    torch.library.opcheck(tc._toep_conv2d_bwd_op, (x.detach(), k.detach(), sc.detach(), dy, 15, 15, True, True, True),
                          test_utils=("test_schema", "test_faketensor"))

    # AutocastCUDA preserves input & grad dtypes identically to upstream
    for ac_dt in (torch.float16, torch.bfloat16):
        for x_dt in (torch.float32, torch.bfloat16):
            xa = x.detach().to(x_dt).requires_grad_(True)
            ka = k.detach().clone().requires_grad_(True)
            sa = sc.detach().clone().requires_grad_(True)
            xu, ku, su = (t.detach().clone().requires_grad_(True) for t in (xa, ka, sa))
            dya = dy.to(x_dt)
            with torch.amp.autocast("cuda", dtype=ac_dt):
                ya = tc.toeplitz_conv2d(xa, ka, sa, 15, 15)
                yu = hnd._hyena_fftconv2d_v1_fwd_op(xu, ku, su, 15, 15, True)
            ya.backward(dya)
            yu.backward(dya)
            assert ya.dtype == yu.dtype == x_dt
            assert ka.grad.dtype == ku.grad.dtype == torch.float32
            assert sa.grad.dtype == su.grad.dtype == torch.float32
            assert _rel(ya, yu) < 8e-3 and _rel(ka.grad, ku.grad) < 8e-3

    # Non-reentrant activation checkpointing bitwise parity
    xc1, kc1, sc1 = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
    ye = tc.toeplitz_conv2d(xc1, kc1, sc1, 15, 15)
    ye.backward(dy)
    xc2, kc2, sc2 = (t.detach().clone().requires_grad_(True) for t in (x, k, sc))
    yc = checkpoint(lambda a, b, c: tc.toeplitz_conv2d(a, b, c, 15, 15), xc2, kc2, sc2, use_reentrant=False)
    yc.backward(dy)
    assert torch.equal(ye, yc) and torch.equal(xc1.grad, xc2.grad) and torch.equal(kc1.grad, kc2.grad)


@NEED_CUDA
def test_gpu_deterministic_bitwise_and_compile_fullgraph():
    torch.manual_seed(1)
    x = torch.randn(2, 64, 4, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = (torch.randn(1, 8, 32, 32, device="cuda") * 0.05).requires_grad_(True)
    sc = torch.randn(64, device="cuda", requires_grad=True)
    dy = torch.randn(2, 64, 4, 32, 32, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        for t in (x, k, sc):
            t.grad = None
        y = fn(x, k, sc, 31, 31)
        y.backward(dy)
        return y.detach().clone(), x.grad.clone(), k.grad.clone(), sc.grad.clone()

    a = run(tc.toeplitz_conv2d)
    b = run(tc.toeplitz_conv2d)
    assert all(torch.equal(u, v) for u, v in zip(a, b)), "Toeplitz path must be bitwise deterministic (zero atomics)"
    comp = torch.compile(lambda x_, k_, s_, h_, w_: tc.toeplitz_conv2d(x_, k_, s_, h_, w_), fullgraph=True)
    c = run(comp)
    assert all(torch.equal(u, v) for u, v in zip(a, c))


@NEED_CUDA
def test_gpu_hyena_module_patched_vs_upstream(monkeypatch):
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

    # Isolate the Toeplitz patch path even when subquadratic_ops_torch is installed
    monkeypatch.setattr(nvsubq, "_NVSUBQ_ENABLED", False)

    torch.manual_seed(2)
    ref = HyenaND3D(d_model=256, kernel_groups=32, l_cache=(4, 32, 32), spatial_temporal_mode="2d_plus_1d_bidir",
                    short_conv_mode="separable", film_mode="none", backend="triton").to("cuda", torch.bfloat16)
    pat = copy.deepcopy(ref)
    x = torch.randn(2, 4, 32, 32, 256, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    xr = x.clone().requires_grad_(True)
    yr = ref(xr)
    yr.backward(dy)
    real_fwd_op = tc._toep_conv2d_fwd_op
    hits = []

    def _spy_fwd(*a, **kw):
        hits.append(1)
        return real_fwd_op(*a, **kw)

    monkeypatch.setattr(tc, "_toep_conv2d_fwd_op", _spy_fwd)
    try:
        assert tc.patch_hyena_toeplitz_fftconv()
        xp = x.clone().requires_grad_(True)
        yp = pat(xp)
        yp.backward(dy)
    finally:
        tc.unpatch_hyena_toeplitz_fftconv()
    assert len(hits) >= 1, "HyenaND3D.forward did not route through Toeplitz custom op"
    assert _rel(yp, yr) < 2e-2 and _rel(xp.grad, xr.grad) < 2e-2
    for (n, pr), (_, pp) in zip(ref.named_parameters(), pat.named_parameters()):
        if pr.grad is not None:
            cos = torch.nn.functional.cosine_similarity(pr.grad.float().flatten(), pp.grad.float().flatten(), dim=0)
            assert float(cos) > 0.999, (n, float(cos))


@NEED_CUDA
def test_gpu_zero_spills_and_smem_cap():
    sc = torch.randn(64, device="cuda")
    for (H, W) in ((32, 32), (16, 16)):
        x = torch.randn(1, 64, 4, H, W, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 8, H, W, device="cuda") * 0.05
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            xx = x.to(dt)
            y = tc.toep_conv2d_fwd(xx, k, sc, H - 1, W - 1)
            tc.toep_conv2d_bwd(xx, k, sc, y, H - 1, W - 1)
            tc.toep_conv2d_bwd(xx, k, sc, y, H - 1, W - 1, need_dx=False, need_dk=False, need_dsc=True)
    found = 0
    for kern in (tc._toep_conv2d_fwd_kernel, tc._toep_conv2d_dk_v2_kernel, tc._toep_dsc_only_kernel):
        for dev_cache in kern.device_caches.values():
            for ck in dev_cache[0].values():
                found += 1
                assert int(getattr(ck, "n_spills", 0)) == 0, (kern.fn.__name__, ck.n_spills)
                assert int(ck.metadata.shared) <= 99 * 1024, (kern.fn.__name__, ck.metadata.shared)
    assert found >= 12
