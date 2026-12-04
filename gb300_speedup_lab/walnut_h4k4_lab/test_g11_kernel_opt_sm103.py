"""Tests for Task G11-A #3: tensor-core Toeplitz Hyena 2D conv drop-in (`g11_kernel_opt_sm103`)."""
from __future__ import annotations

import ast
import copy
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g11_kernel_opt_sm103 as g11
from gb300_speedup_lab.walnut_h4k4_lab import g11_sdpa_bprop_sm103 as g11s

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def _nq():
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nq

    return nq


def test_source_hygiene() -> None:
    for mod in (g11, g11s):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                    ".gemini"):
            assert bad not in src, (mod.__name__, bad)
    tree = ast.parse(Path(g11.__file__).read_text(encoding="utf-8"))
    n = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n += 1
            body = ast.unparse(fn)
            assert "atomic_" not in body, fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, ast.While), fn.name
                if isinstance(node, ast.If):  # constexpr specialization only
                    assert ast.unparse(node.test) in ("TRANS_T", "USE_LO", "LO"), (fn.name, ast.unparse(node.test))
    assert n >= 8


CASES = [  # (B, T, C, H, W, CK, KH, KW, crop_h, crop_w, fft)
    (2, 3, 64, 32, 32, 8, 63, 63, 31, 31, 64),     # 512^2 grid, full-support kernel (3D-TMA path)
    (2, 2, 64, 24, 24, 8, 47, 47, 23, 23, 64),     # 384^2 grid (3D-TMA path, BN=64)
    (1, 3, 32, 20, 28, 4, 39, 55, 19, 27, 64),     # rectangular, HW=560 (pointer path)
    (2, 2, 32, 16, 16, 4, 31, 31, 15, 15, 32),     # fft 32
    (1, 2, 64, 32, 32, 8, 33, 21, 16, 9, 64),      # short off-center kernel
    (3, 1, 48, 8, 16, 16, 15, 31, 7, 15, 32),      # GS=3 (pointer path), wide
]


def _make(case, dev, seed=0, sc=True):
    B, T, C, H, W, CK, KH, KW, ch, cw, n = case
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(B, T, C, H, W, device=dev, generator=g).to(torch.bfloat16)
    kern = torch.randn(1, CK, KH, KW, device=dev, generator=g) * 0.02
    shortcut = (torch.randn(C, device=dev, generator=g) * 0.1) if sc else torch.empty(0, device=dev)
    dy = torch.randn(B, T, C, H, W, device=dev, generator=g).to(torch.bfloat16)
    return x, kern, shortcut, dy


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("use_lo", [False, True])
def test_matches_fp32_fft_reference(case, use_lo: bool) -> None:
    dev = torch.device("cuda")
    nq = _nq()
    B, T, C, H, W, CK, KH, KW, ch, cw, n = case
    x, kern, sc, dy = _make(case, dev)
    assert g11._eligible(x, kern, sc, ch, cw, n)
    y_ref, kf = nq._owned_fft2d_ref_fwd(x, kern, sc, ch, cw, n, True)
    dx_ref, dk_ref, dsc_ref = nq._owned_fft2d_ref_bwd(x, dy, kf, sc, n, 1, CK, KH, KW, ch, cw, True, torch.float32)
    y = g11.g11_toeplitz_conv2d_fwd(x, kern, sc, ch, cw, use_lo)
    dx, dk, dsc = g11.g11_toeplitz_conv2d_bwd(x, dy, kern, sc, ch, cw, use_lo)
    assert y.dtype == x.dtype and dx.dtype == x.dtype and dk.dtype == kern.dtype and dk.shape == kern.shape
    tol = 3e-4 if use_lo else 4e-3  # BF16 output rounding floor ~1e-3 dominates the hi/lo variant's error budget
    assert _rel(y, y_ref) < tol and _rel(dx, dx_ref) < tol, (_rel(y, y_ref), _rel(dx, dx_ref))
    assert _rel(dk, dk_ref) < 2e-5 and _rel(dsc, dsc_ref) < 1e-5, (_rel(dk, dk_ref), _rel(dsc, dsc_ref))
    if n in (32, 64) and nq.load_owned_fft2d_kernels():  # owned fp16 FFT error for comparison
        ext = nq._OWNED_FFT2D_EXT
        kff = ext.build_kf(kern, ch, cw, n)
        y_f = ext.fwd(x, kff, sc, n, 1, CK, True)
        _, dk_f, _ = ext.bwd(x, dy, kff, sc, n, 1, CK, KH, KW, ch, cw, True)
        assert _rel(y, y_ref) < 1.35 * _rel(y_f, y_ref) + 1e-6, "Toeplitz y error must stay within 1.35x of the FFT"
        assert _rel(dk, dk_ref) < 0.05 * _rel(dk_f, dk_ref), "dK is far more accurate than the FFT path"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", [CASES[0], CASES[1], CASES[2]])
def test_fp16_activations_and_fp16_autocast(case) -> None:
    """FP16 activations (and BF16/FP32 under fp16 autocast) run with FP16 tables (bug-hunter #2323 P1)."""
    dev = torch.device("cuda")
    nq = _nq()
    B, T, C, H, W, CK, KH, KW, ch, cw, n = case
    x, kern, sc, dy = _make(case, dev)
    xh, dyh = x.to(torch.float16), dy.to(torch.float16)
    y_ref, kf = nq._owned_fft2d_ref_fwd(xh, kern, sc, ch, cw, n, True)
    dx_ref, dk_ref, dsc_ref = nq._owned_fft2d_ref_bwd(xh, dyh, kf, sc, n, 1, CK, KH, KW, ch, cw, True, torch.float32)
    assert g11._eligible(xh, kern, sc, ch, cw, n)
    y = g11.g11_toeplitz_conv2d_fwd(xh, kern, sc, ch, cw, False)
    dx, dk, dsc = g11.g11_toeplitz_conv2d_bwd(xh, dyh, kern, sc, ch, cw, False)
    assert y.dtype == torch.float16 and dx.dtype == torch.float16
    assert _rel(y, y_ref) < 1.5e-3 and _rel(dx, dx_ref) < 1.5e-3, (_rel(y, y_ref), _rel(dx, dx_ref))  # 10-bit taps
    assert _rel(dk, dk_ref) < 2e-5 and _rel(dsc, dsc_ref) < 1e-5
    with torch.amp.autocast("cuda", dtype=torch.float16):
        ya = g11.g11_toeplitz_fftconv2d_btchw(x.float(), kern, sc, ch, cw, n)  # FP32 activations -> FP16
        yb = g11.g11_toeplitz_fftconv2d_btchw(x, kern, sc, ch, cw, n)          # BF16 activations -> FP16
    assert ya.dtype == yb.dtype == torch.float16 and torch.equal(ya, y) and torch.equal(yb, y)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_no_shortcut_determinism_and_nonfinite_isolation() -> None:
    dev = torch.device("cuda")
    nq = _nq()
    case = CASES[0]
    B, T, C, H, W, CK, KH, KW, ch, cw, n = case
    x, kern, sc, dy = _make(case, dev, sc=False)
    y_ref, kf = nq._owned_fft2d_ref_fwd(x, kern, sc, ch, cw, n, True)
    y = g11.g11_toeplitz_conv2d_fwd(x, kern, sc, ch, cw, False)
    assert _rel(y, y_ref) < 4e-3
    r1 = g11.g11_toeplitz_conv2d_bwd(x, dy, kern, sc, ch, cw, False)
    r2 = g11.g11_toeplitz_conv2d_bwd(x, dy, kern, sc, ch, cw, False)
    assert r1[2].numel() == 0
    assert torch.equal(r1[0], r2[0]) and torch.equal(r1[1], r2[1]), "fixed-order reductions: bitwise deterministic"
    # a NaN in one (b, t, c) plane stays inside that plane's channel group outputs / its own kernel grad
    x2 = x.clone()
    x2[0, 0, 0, 3, 5] = float("nan")
    y2 = g11.g11_toeplitz_conv2d_fwd(x2, kern, sc, ch, cw, False)
    bad = ~torch.isfinite(y2)
    assert bad[0, 0, 0].any() and not bad[0, 0, 1:].any() and not bad[1:].any() and not bad[0, 1:].any()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_dropin_autograd_autocast_compile_and_fallbacks() -> None:
    dev = torch.device("cuda")
    nq = _nq()
    case = CASES[1]
    B, T, C, H, W, CK, KH, KW, ch, cw, n = case
    x, kern, sc, dy = _make(case, dev)
    # autograd through the drop-in vs FP32 reference grads
    xx = x.clone().requires_grad_(True)
    kk = kern.clone().requires_grad_(True)
    ss = sc.clone().requires_grad_(True)
    y = g11.g11_toeplitz_fftconv2d_btchw(xx, kk, ss, ch, cw, n)
    y.backward(dy)
    y_ref, kf = nq._owned_fft2d_ref_fwd(x, kern, sc, ch, cw, n, True)
    dx_ref, dk_ref, dsc_ref = nq._owned_fft2d_ref_bwd(x, dy, kf, sc, n, 1, CK, KH, KW, ch, cw, True, torch.float32)
    assert _rel(xx.grad, dx_ref) < 4e-3 and _rel(kk.grad, dk_ref) < 2e-5 and _rel(ss.grad, dsc_ref) < 1e-5
    # autocast: FP32 activations are cast to the autocast dtype (explicit contract), kernel / shortcut stay FP32
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ya = g11.g11_toeplitz_fftconv2d_btchw(x.float(), kern, sc, ch, cw, n)
    assert ya.dtype == torch.bfloat16 and torch.equal(ya, g11.g11_toeplitz_conv2d_fwd(x, kern, sc, ch, cw, False))
    # torch.compile(fullgraph=True) over the custom op + its autograd
    torch._dynamo.reset()
    f = torch.compile(lambda a, b, c: g11.g11_toeplitz_conv2d_fwd(a, b, c, ch, cw, False), fullgraph=True)
    xc, kc, scc = (t.clone().requires_grad_(True) for t in (x, kern, sc))
    f(xc, kc, scc).backward(dy)
    assert torch.equal(xc.grad, xx.grad) and torch.equal(kc.grad, kk.grad)
    torch._dynamo.reset()
    # fallbacks (identical to the original function): FiLM kernels, wrap-around fft, HW > 1024, fp32 w/o autocast
    orig = nq.nvsubq_fused_fftconv2d_btchw
    assert not g11._eligible(x, kern.expand(2, -1, -1, -1).contiguous(), sc, ch, cw, n)
    assert not g11._eligible(x, kern, sc, ch, cw, 32)          # 24x24 + 47-tap kernel would wrap at fft 32
    big = torch.zeros(1, 1, 8, 40, 40, device=dev, dtype=torch.bfloat16)
    assert not g11._eligible(big, torch.zeros(1, 8, 79, 79, device=dev), torch.zeros(8, device=dev), 39, 39, 128)
    assert not g11._eligible(x.float(), kern, sc, ch, cw, n)
    # shapes outside the audited spill-free set (neon-auditor #2328): odd W, HW = 900, W >= 64 -> fall back / raise
    for (H_, W_) in ((15, 15), (31, 31), (17, 23), (30, 30), (8, 128), (16, 64)):
        assert not g11._supported_shape(H_, W_, 8), (H_, W_)
        zz = torch.zeros(1, 1, 16, H_, W_, device=dev, dtype=torch.bfloat16)
        kz = torch.zeros(1, 2, 2 * H_ - 1, 2 * W_ - 1, device=dev)
        assert not g11._eligible(zz, kz, torch.zeros(16, device=dev), H_ - 1, W_ - 1, 128)
        with pytest.raises(ValueError):
            g11.g11_toeplitz_conv2d_fwd(zz, kz, torch.zeros(16, device=dev), H_ - 1, W_ - 1, False)
    g11.G11_STATS.update(toeplitz=0, fallback=0)
    kfilm = kern.expand(2, -1, -1, -1).contiguous()
    x2 = x[:2]
    assert torch.equal(g11.g11_toeplitz_fftconv2d_btchw(x2, kfilm, sc, ch, cw, n), orig(x2, kfilm, sc, ch, cw, n))
    assert g11.G11_STATS["fallback"] == 1 and g11.G11_STATS["toeplitz"] == 0


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_patcher_refcount_reversible() -> None:
    from second_opt.vos import hyena_nd as hnd

    orig = hnd.nvsubq_fused_fftconv2d_btchw
    assert g11.patch_walnut_h4k4_g11_toeplitz_conv()["refs"] == 1
    assert g11.patch_walnut_h4k4_g11_toeplitz_conv()["refs"] == 2
    assert hnd.nvsubq_fused_fftconv2d_btchw is g11.g11_toeplitz_fftconv2d_btchw
    assert g11.unpatch_walnut_h4k4_g11_toeplitz_conv() == 1
    assert hnd.nvsubq_fused_fftconv2d_btchw is g11.g11_toeplitz_fftconv2d_btchw
    assert g11.unpatch_walnut_h4k4_g11_toeplitz_conv() == 0
    assert hnd.nvsubq_fused_fftconv2d_btchw is orig
    assert g11.unpatch_walnut_h4k4_g11_toeplitz_conv() == 0
    # buried case (#2222 class): a later wrapper W sits on top of ours when we unpatch
    g11.patch_walnut_h4k4_g11_toeplitz_conv()
    ours = hnd.nvsubq_fused_fftconv2d_btchw
    calls = {"w": 0}

    def wrapper(*a, **kw):
        calls["w"] += 1
        return ours(*a, **kw)

    hnd.nvsubq_fused_fftconv2d_btchw = wrapper
    try:
        assert g11.unpatch_walnut_h4k4_g11_toeplitz_conv() == 0
        assert hnd.nvsubq_fused_fftconv2d_btchw is wrapper and g11._STATE["orig"] is orig  # record kept
        assert g11._STATE["buried"]
        dev = torch.device("cuda")
        x, kern, sc, _ = _make(CASES[1], dev)
        B, T, C, H, W, CK, KH, KW, ch, cw, n = CASES[1]
        g11.G11_STATS.update(toeplitz=0, fallback=0)
        y = wrapper(x, kern, sc, ch, cw, n)  # buried + refs 0 -> pure pass-through to the original
        assert torch.equal(y, orig(x, kern, sc, ch, cw, n)) and g11.G11_STATS == {"toeplitz": 0, "fallback": 1}
        assert g11.patch_walnut_h4k4_g11_toeplitz_conv()["refs"] == 1  # re-activates in place, no re-wrap of W
        assert hnd.nvsubq_fused_fftconv2d_btchw is wrapper and g11._STATE["orig"] is orig
        wrapper(x, kern, sc, ch, cw, n)
        assert g11.G11_STATS["toeplitz"] == 1
        assert g11.unpatch_walnut_h4k4_g11_toeplitz_conv() == 0
    finally:
        hnd.nvsubq_fused_fftconv2d_btchw = ours
        g11.patch_walnut_h4k4_g11_toeplitz_conv()
        g11.unpatch_walnut_h4k4_g11_toeplitz_conv()
    assert hnd.nvsubq_fused_fftconv2d_btchw is orig and g11._STATE["orig"] is None and not g11._STATE["buried"]


def _mini_model(pattern, dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=False, fp8_and_nvfp4=False)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_e2e_mini_hyena_parity_and_ddp_static_graph() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    dev = torch.device("cuda", torch.cuda.current_device())
    m_ref = _mini_model(tuple("HHAAHHAA"), dev)
    g1.patch_walnut_h4k4_g1_fusions(m_ref)
    m = copy.deepcopy(m_ref)
    frames = torch.randn(2, 4, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 256, 256, device=dev) > 0.7).float()

    def _loss(out):
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for key in ("pass1_mask_logits_s4", "unc_logits"):
            if out.get(key) is not None:
                loss = loss + 0.01 * out[key].float().square().mean()
        for aux_t in out.get("aux_mask_logits") or []:
            loss = loss + 0.01 * aux_t.float().square().mean()
        return loss

    def run(mm):
        mm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mm(frames, prompt, return_aux=True)
        _loss(out).backward()
        return out["mask_logits"].detach().float(), {n_: p.grad for n_, p in mm.named_parameters()}

    y0, g0 = run(m_ref)
    g11.G11_STATS.update(toeplitz=0, fallback=0)
    g11.patch_walnut_h4k4_g11_toeplitz_conv()
    try:
        y1, g1_ = run(m)
        assert g11.G11_STATS["toeplitz"] >= 2, g11.G11_STATS  # every H block took the Toeplitz path
        cos = float((y0.flatten() @ y1.flatten()) / (y0.norm() * y1.norm()))
        assert cos > 0.999, cos
        for n_, gr in g0.items():
            if gr is not None and float(gr.norm()) > 0:
                assert g1_[n_] is not None and torch.isfinite(g1_[n_]).all(), n_
        did_init = False
        if not dist.is_initialized():
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            did_init = True
        try:
            ddp = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp(frames, prompt, return_aux=True)
                loss = _loss(out)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        g11.unpatch_walnut_h4k4_g11_toeplitz_conv()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda")
    for case in CASES:
        for use_lo in (False, True):
            x, kern, sc, dy = _make(case, dev)
            B, T, C, H, W, CK, KH, KW, ch, cw, n = case
            g11.g11_toeplitz_conv2d_fwd(x, kern, sc, ch, cw, use_lo)
            g11.g11_toeplitz_conv2d_bwd(x, dy, kern, sc, ch, cw, use_lo)
    # production shapes (512^2 / 384^2 grids at full width) specialize identically except for BT
    for (H, W, KH) in ((32, 32, 63), (24, 24, 47)):
        x = torch.randn(1, 2, 2048, H, W, device=dev).to(torch.bfloat16)
        kern = torch.randn(1, 256, KH, KH, device=dev) * 0.02
        sc = torch.randn(2048, device=dev)
        for use_lo in (False, True):
            g11.g11_toeplitz_conv2d_bwd(x, x, kern, sc, H - 1, W - 1, use_lo)
            g11.g11_toeplitz_conv2d_fwd(x, kern, sc, H - 1, W - 1, use_lo)
    torch.cuda.synchronize()
    ks = g11.get_g11_compiled_kernels()
    assert len(ks) >= 20, list(ks)
    out_dir = CACHE_TMP / "ptxas_audit_g11"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx = ck.asm["ptx"]
        assert "atom." not in ptx, key
        assert scan(ptx) == [], (key, "divergent barrier")
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
