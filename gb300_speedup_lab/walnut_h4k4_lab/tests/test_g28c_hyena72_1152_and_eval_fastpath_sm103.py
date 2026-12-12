"""Tests for Wave G28-C2 (`g28c_hyena72_1152_and_eval_fastpath_sm103.py`).

CPU:  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q tests/test_g28c_hyena72_1152_and_eval_fastpath_sm103.py
GPU:  same file on GPU1 (GPU-only tests are skipped on CPU; the 400M Stage B/C tests build the real model).
"""
from __future__ import annotations

import dataclasses
import itertools
import sys
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.append(_p)

from gb300_speedup_lab.walnut_h4k4_lab import g28c_hyena72_1152_and_eval_fastpath_sm103 as M  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA (GB300 GPU1)")
LIVE_EVAL = any(p.exists() for p in M.LIVE_EVAL_PATHS)
live = pytest.mark.skipif(not LIVE_EVAL, reason="live Walnut eval_vos_streaming.py not mirrored")


# ---------------------------------------------------------------------------------------------------------------------
# Section 1: 72^2 Hyena conv (math, CPU)
# ---------------------------------------------------------------------------------------------------------------------

GEOMS = [
    # (B, C, T, H, W, Bk, C_k, KH, KW, crop_h, crop_w)
    (1, 4, 2, 12, 12, 1, 2, 23, 23, 11, 11),
    (2, 6, 3, 9, 14, 1, 3, 17, 27, 8, 13),
    (2, 4, 1, 10, 7, 2, 2, 19, 13, 9, 6),      # FiLM per-sample filters
    (1, 2, 2, 8, 8, 1, 2, 5, 7, 2, 3),          # short filter, small crop
    (1, 16, 2, 9, 9, 1, 2, 17, 17, 8, 8),       # C_k = C // 8
    (1, 16, 1, 9, 9, 1, 1, 17, 17, 8, 8),       # C_k = C // 16
]


def test_alias_free_len_1152_geometry():
    assert M.alias_free_fft_len(72, 143, 71) == 144
    assert M._hw_eligible(72, 72, 143, 143, 71, 71) == 144
    assert M._hw_eligible(129, 72, 143, 143, 71, 71) == 0      # > MAX_HW
    assert M.alias_free_fft_len(64, 127, 63) == 128


@pytest.mark.parametrize("geom", GEOMS)
def test_toeplitz_emulation_matches_fp64_reference(geom):
    B, C, T, H, W, Bk, Ck, KH, KW, ch, cw = geom
    g = torch.Generator().manual_seed(1)
    x = torch.randn(B, C, T, H, W, dtype=torch.float64, generator=g)
    k = torch.randn(Bk, Ck, KH, KW, dtype=torch.float64, generator=g)
    s = torch.randn(C, dtype=torch.float64, generator=g)
    N = M.alias_free_fft_len(W, KW, cw)
    kr, ki = M.compute_khat(k, N)
    y = M.toeplitz_conv_torch(x, kr, ki, s, ch, cw, N, film=Bk > 1)
    ref = M.fftconv2d_reference(x, k, s, ch, cw)
    assert float((y - ref).abs().max() / ref.abs().max()) < 1e-6      # K^ stored in FP32


def test_reference_matches_direct_convolution():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 2, 1, 6, 5, dtype=torch.float64, generator=g)
    k = torch.randn(1, 1, 7, 9, dtype=torch.float64, generator=g)
    ch, cw = 3, 4
    ref = M.fftconv2d_reference(x, k, None, ch, cw)
    direct = torch.zeros_like(ref)
    for h, w, u, v in itertools.product(range(6), range(5), range(6), range(5)):
        a, b = ch + h - u, cw + w - v
        if 0 <= a < 7 and 0 <= b < 9:
            direct[..., h, w] += k[0, 0, a, b] * x[..., u, v]
    assert torch.allclose(ref, direct, atol=1e-12)


def test_flipped_filter_is_exact_adjoint_and_dk_correlation():
    B, C, T, H, W, Bk, Ck, KH, KW, ch, cw = (2, 4, 2, 7, 6, 1, 2, 13, 11, 6, 5)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(B, C, T, H, W, dtype=torch.float64, generator=g, requires_grad=True)
    k = torch.randn(Bk, Ck, KH, KW, dtype=torch.float64, generator=g, requires_grad=True)
    s = torch.randn(C, dtype=torch.float64, generator=g)
    y = M.fftconv2d_reference(x, k, s, ch, cw)
    dy = torch.randn_like(y)
    y.backward(dy)
    dx = M.fftconv2d_reference(dy, k.detach().flip(-1, -2), s, KH - 1 - ch, KW - 1 - cw)
    assert torch.allclose(dx, x.grad, atol=1e-10)
    dk = M._dk_fft_correlation(x.detach(), dy, Bk, Ck, KH, KW, ch, cw)
    assert float((dk.double() - k.grad).abs().max() / k.grad.abs().max()) < 1e-11


def test_resolve_handles_neg_conj_and_zerotensor():
    t = torch.arange(6.0).reshape(2, 3)
    nv = torch._neg_view(t)
    assert nv.is_neg()
    r = M._resolve(nv)
    assert not r.is_neg() and torch.equal(r, -t)
    z = torch._efficientzerotensor((2, 3))
    rz = M._resolve(z)
    assert not rz._is_zerotensor() and torch.equal(rz, torch.zeros(2, 3))


def test_shortcut_absorption_exact_when_group_uniform():
    g = torch.Generator().manual_seed(4)
    B, C, T, H, W, Ck, KH, KW, ch, cw = 1, 8, 2, 9, 9, 2, 17, 17, 8, 8
    x = torch.randn(B, C, T, H, W, dtype=torch.float64, generator=g)
    k = torch.randn(1, Ck, KH, KW, dtype=torch.float64, generator=g)
    s = torch.tensor([0.3] * 4 + [-1.2] * 4, dtype=torch.float64)
    N = M.alias_free_fft_len(W, KW, cw)
    kr, ki = M.compute_khat(k, N, shortcut=s, crop_h=ch, crop_w=cw, absorb_shortcut=True)
    y_abs = M.toeplitz_conv_torch(x, kr, ki, None, ch, cw, N)
    ref = M.fftconv2d_reference(x, k, s, ch, cw)
    assert float((y_abs - ref).abs().max() / ref.abs().max()) < 1e-6
    # Non-uniform shortcut inside a group must NOT be absorbed by KhatCache.
    cache = M.KhatCache(capacity=4)
    s_nonunif = torch.linspace(-1.0, 1.0, C)
    hit = cache.lookup(k.float(), s_nonunif, N, ch, cw, allow_absorb=True)
    assert hit is not None and hit[2] is False


def test_khat_cache_identity_version_and_data_rebind_semantics():
    cache = M.KhatCache(capacity=4)
    k = torch.randn(1, 2, 9, 9)
    s = torch.tensor([0.5, 0.5, -0.25, -0.25])
    with torch.no_grad():
        a = cache.lookup(k, s, 16, 4, 4, True)
        b = cache.lookup(k, s, 16, 4, 4, True)
        assert a is not None and b is not None and a[0] is b[0] and a[2] is True
        k.add_(1.0)                                 # in-place update bumps _version -> miss
        c = cache.lookup(k, s, 16, 4, 4, True)
        assert c is not None and c[0] is not a[0] and not torch.equal(c[0], a[0])
        # `.data = ...` preserves id(k) AND k._version, so `_tensor_token` must invalidate via data_ptr!
        ver_before = k._version
        k.data = torch.randn_like(k)
        assert k._version == ver_before
        c_reb = cache.lookup(k, s, 16, 4, 4, True)
        assert c_reb is not None and c_reb[0] is not c[0] and not torch.equal(c_reb[0], c[0])
        # Absorbed shortcut `.data = ...` rebind must ALSO invalidate!
        s.data = torch.tensor([-0.75, -0.75, 0.4, 0.4])
        c_sreb = cache.lookup(k, s, 16, 4, 4, True)
        assert c_sreb is not None and c_sreb[0] is not c_reb[0] and not torch.equal(c_sreb[0], c_reb[0])
        k2 = k.clone()                              # equal values, different object -> never aliases
        d = cache.lookup(k2, None, 16, 4, 4, False)
        assert d is not None and d[0] is not c_sreb[0]
    with torch.inference_mode():
        ki = torch.randn(1, 2, 9, 9)                # inference tensor: no version counter -> no caching
        assert cache.lookup(ki, None, 16, 4, 4, False) is None


def test_cpu_public_entry_and_autograd_op():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 4, 2, 9, 9, generator=g, requires_grad=True)
    k = torch.randn(1, 2, 17, 17, generator=g, requires_grad=True)
    s = torch.randn(4, generator=g, requires_grad=True)
    y = M.hyena72_fftconv2d(x, k, s, 8, 8)
    ref = M.fftconv2d_reference(x, k, s, 8, 8)
    assert float((y.detach().double() - ref.detach()).abs().max() / ref.detach().abs().max()) < 1e-5
    dy = torch.randn_like(y)
    gx, gk, gs = torch.autograd.grad(y, (x, k, s), dy)
    rx, rk, rs = torch.autograd.grad(ref, (x, k, s), dy.double())
    for a, b in ((gx, rx), (gk, rk), (gs, rs)):
        assert float((a.detach().double() - b).abs().max() / b.abs().max()) < 1e-4
    with torch.no_grad():
        y2 = M.hyena72_fftconv2d(x, k, s, 8, 8)
        y_empty = M.hyena72_fftconv2d(x[:, :, :0], k, s, 8, 8)
        assert y_empty.shape == (1, 4, 0, 9, 9)
        with pytest.raises(ValueError):
            M.hyena72_fftconv2d_op(x.detach(), torch.randn(3, 2, 17, 17), s.detach(), 8, 8, False)
    assert torch.allclose(y2, y.detach(), atol=1e-5)


def test_opcheck_and_fp64_gradcheck_cpu():
    g = torch.Generator().manual_seed(11)
    for Bk in (1, 2):
        x = torch.randn(2, 4, 2, 5, 5, dtype=torch.float64, generator=g, requires_grad=True)
        k = torch.randn(Bk, 2, 9, 9, dtype=torch.float64, generator=g, requires_grad=True)
        s = torch.randn(4, dtype=torch.float64, generator=g, requires_grad=True)
        assert torch.autograd.gradcheck(lambda a, b, c: M.hyena72_fftconv2d_op(a, b, c, 4, 4, True), (x, k, s))
        torch.library.opcheck(M.hyena72_fftconv2d_op, (x, k, s, 4, 4, True))
    # Non-contiguous strided views under opcheck (FP32)
    x_nc = torch.randn(2, 2, 4, 5, 5, generator=g).transpose(1, 2).requires_grad_(True)
    k32 = torch.randn(1, 2, 9, 9, generator=g, requires_grad=True)
    s32 = torch.randn(8, generator=g)[::2].requires_grad_(True)
    assert not x_nc.is_contiguous() and not s32.is_contiguous()
    torch.library.opcheck(M.hyena72_fftconv2d_op, (x_nc, k32, s32, 4, 4, True))


def test_autograd_zerotensor_and_neg_view_grads():
    x = torch.randn(1, 2, 1, 8, 8, requires_grad=True)
    k = torch.randn(1, 1, 15, 15, requires_grad=True)
    s = torch.randn(2, requires_grad=True)
    y = M.hyena72_fftconv2d_op(x, k, s, 7, 7, False)
    dy = torch.randn_like(y)
    g1 = torch.autograd.grad(y, (x, k, s), dy, retain_graph=True)
    g2 = torch.autograd.grad(y, (x, k, s), torch._neg_view(dy), retain_graph=True)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, -b, atol=1e-6)
    xn = torch._neg_view(x.detach())
    with torch.no_grad():
        assert torch.allclose(M.hyena72_fftconv2d(xn, k, s, 7, 7), M.hyena72_fftconv2d(-x.detach(), k, s, 7, 7), atol=1e-6)
    out = M._hyena72_backward(type("C", (), {"saved_tensors": (x, k, s), "needs_input_grad": (True, True, True),
                                             "crop_h": 7, "crop_w": 7, "strict": False})(),
                              torch._efficientzerotensor(y.shape))
    for got_g, ref_t in zip(out[:3], (x, k, s)):
        assert got_g is not None and not got_g._is_zerotensor() and torch.equal(got_g, torch.zeros_like(ref_t))
    assert all(o is None for o in out[3:])
    gz = torch.autograd.grad(y, (x, k, s), torch._efficientzerotensor(y.shape))
    for got_g, ref_t in zip(gz, (x, k, s)):
        assert torch.equal(got_g, torch.zeros_like(ref_t))


def test_router_eligibility_cpu_false_and_handle_lifecycle_buried_copy():
    import copy
    import inspect
    from second_opt.vos import hyena_nd as hn

    x = torch.randn(1, 8, 1, 72, 72)
    k = torch.randn(1, 1, 143, 143)
    assert not M.router_eligible(x, k, 71, 71)       # CPU never routed

    orig_hn = hn._hyena640_fftconv2d_fwd_op
    orig_sig_hn = inspect.signature(orig_hn)
    orig_sig_ff = inspect.signature(hn.HyenaND3D._forward_from_qkv)
    # Out-of-order overlapping handles + copy / deepcopy safety + functools.wraps signature preservation
    h1 = M.install_hyena72(allow_reduced_precision=True)
    h2 = M.install_hyena72(allow_reduced_precision=False)
    assert inspect.signature(hn._hyena640_fftconv2d_fwd_op) == orig_sig_hn
    assert inspect.signature(hn.HyenaND3D._forward_from_qkv) == orig_sig_ff
    h1_cp = copy.copy(h1)
    h1_dc = copy.deepcopy(h1)
    assert not h1_cp.installed and not h1_dc.installed
    h1_cp.uninstall()
    h1_dc.uninstall()
    assert h1.installed and h2.installed and hn._hyena640_fftconv2d_fwd_op is not orig_hn
    h1.uninstall()                                   # out-of-order: h2 still active!
    assert not h1.installed and h2.installed and hn._hyena640_fftconv2d_fwd_op is not orig_hn
    # Buried foreign wrapper on top of h2: uninstall must NOT clobber foreign wrapper, and must bypass when inactive!
    saved_router = hn._hyena640_fftconv2d_fwd_op
    foreign_calls = []

    def foreign_wrapper(*a, **kw):
        foreign_calls.append(1)
        return saved_router(*a, **kw)

    hn._hyena640_fftconv2d_fwd_op = foreign_wrapper
    h2.uninstall()
    assert hn._hyena640_fftconv2d_fwd_op is foreign_wrapper and M._hy72_active_top() is None
    # Foreign wrapper tears down -> resurfaced inactive router must cleanly re-install and then fully unpatch!
    hn._hyena640_fftconv2d_fwd_op = saved_router
    h3 = M.install_hyena72()
    assert h3.installed
    h3.uninstall()
    assert hn._hyena640_fftconv2d_fwd_op is orig_hn


# ---------------------------------------------------------------------------------------------------------------------
# Section 1 (GPU): Triton kernels
# ---------------------------------------------------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("dtype,strict", [(torch.float32, True), (torch.float32, False), (torch.bfloat16, False),
                                          (torch.bfloat16, True), (torch.float16, False)])
@pytest.mark.parametrize("geom", [(1, 64, 2, 72, 72, 1, 8, 143, 143, 71, 71), (2, 32, 1, 72, 72, 1, 2, 143, 143, 71, 71),
                                  (2, 16, 3, 72, 72, 2, 2, 143, 143, 71, 71), (1, 24, 2, 70, 75, 1, 3, 139, 149, 69, 74),
                                  (1, 16, 1, 65, 66, 1, 1, 129, 131, 64, 65)])
def test_triton_matches_reference(dtype, strict, geom):
    B, C, T, H, W, Bk, Ck, KH, KW, ch, cw = geom
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x = torch.randn(B, C, T, H, W, device=dev).to(dtype)
    k = torch.randn(Bk, Ck, KH, KW, device=dev) * 0.02
    s = torch.randn(C, device=dev)
    with torch.no_grad():
        y = M.hyena72_fftconv2d(x, k, s, ch, cw, allow_reduced_precision=not strict)
    ref = M.fftconv2d_reference(x.float(), k, s, ch, cw)
    rel = float((y.double() - ref).abs().max() / ref.abs().max())
    tol = {torch.float32: 2e-5 if strict else 2e-3, torch.bfloat16: 1.2e-2, torch.float16: 3e-3}[dtype]
    assert y.dtype == dtype and rel < tol, rel


@gpu
def test_triton_misaligned_views_autocast_and_opcheck_gpu():
    torch.manual_seed(19)
    dev = torch.device("cuda")
    B, C, T, H, W, Ck, KH, KW = 1, 16, 2, 72, 72, 2, 143, 143
    xb = torch.randn(B * C * T * H * W + 1, device=dev, dtype=torch.bfloat16)
    kb = torch.randn(Ck * KH * KW + 1, device=dev, dtype=torch.float32) * 0.02
    sb = torch.randn(C + 1, device=dev, dtype=torch.float32)
    xm = xb[1:].view(B, C, T, H, W)
    km = kb[1:].view(1, Ck, KH, KW)
    sm = sb[1:]
    assert xm.data_ptr() % 16 != 0 and km.data_ptr() % 16 != 0 and sm.data_ptr() % 16 != 0
    with torch.no_grad():
        y_mis = M.hyena72_fftconv2d(xm, km, sm, 71, 71, use_cache=False)
        y_aln = M.hyena72_fftconv2d(xm.clone(), km.clone(), sm.clone(), 71, 71, use_cache=False)
    assert torch.equal(y_mis, y_aln)
    # Autocast forward + backward with mixed bf16 x and fp32 k / shortcut
    xa = xm.clone().requires_grad_(True)
    ka = km.clone().requires_grad_(True)
    sa = sm.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ya = M.hyena72_fftconv2d(xa, ka, sa, 71, 71)
        assert ya.dtype == torch.bfloat16
    ga = torch.autograd.grad(ya.float().sum(), (xa, ka, sa))
    assert ga[0].dtype == torch.bfloat16 and ga[1].dtype == torch.float32 and ga[2].dtype == torch.float32
    # CUDA opcheck (strict=True FP32)
    xo = torch.randn(1, 4, 2, 8, 8, device=dev, dtype=torch.float32, requires_grad=True)
    ko = (torch.randn(1, 2, 15, 15, device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
    so = torch.randn(4, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(M.hyena72_fftconv2d_op, (xo, ko, so, 7, 7, True))


@gpu
def test_triton_strict_fp32_matches_stock_cufft_path():
    from second_opt.vos import hyena_nd as hn

    torch.manual_seed(1)
    dev = torch.device("cuda")
    x = torch.randn(1, 128, 2, 72, 72, device=dev)
    k = torch.randn(1, 16, 143, 143, device=dev) * 0.02
    s = torch.randn(128, device=dev)
    with torch.no_grad():
        y_stock = hn._hyena640_fftconv2d_fwd_op(x, k, s, 71, 71)
        y = M.hyena72_fftconv2d(x, k, s, 71, 71, allow_reduced_precision=False)
    ref = M.fftconv2d_reference(x, k, s, 71, 71)
    e_new = float((y.double() - ref).abs().max() / ref.abs().max())
    e_stock = float((y_stock.double() - ref).abs().max() / ref.abs().max())
    assert e_new < 1e-5 and e_new < 4 * e_stock + 1e-6, (e_new, e_stock)


@gpu
def test_triton_autograd_matches_reference_and_zerotensor_inputs():
    torch.manual_seed(2)
    dev = torch.device("cuda")
    x = torch.randn(1, 16, 2, 72, 72, device=dev, requires_grad=True)
    k = (torch.randn(1, 2, 143, 143, device=dev) * 0.02).requires_grad_(True)
    s = torch.randn(16, device=dev, requires_grad=True)
    y = M.hyena72_fftconv2d(x, k, s, 71, 71, allow_reduced_precision=False)
    ref = M.fftconv2d_reference(x, k, s, 71, 71)
    dy = torch.randn_like(y)
    g = torch.autograd.grad(y, (x, k, s), dy)
    r = torch.autograd.grad(ref, (x, k, s), dy.double())
    for a, b in zip(g, r):
        assert float((a.detach().double() - b).abs().max() / b.abs().max()) < 1e-4
    with torch.no_grad():
        yz = M.hyena72_fftconv2d(x, k, torch._efficientzerotensor(16, device=dev), 71, 71)
        yn = M.hyena72_fftconv2d(x, k, None, 71, 71)
    assert torch.equal(yz, yn)


@gpu
def test_transient_vram_bounded_and_cache_hits():
    torch.manual_seed(3)
    dev = torch.device("cuda")
    x = torch.randn(1, 2048, 16, 72, 72, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 256, 143, 143, device=dev) * 0.01
    s = torch.randn(2048, device=dev)
    M.KHAT_CACHE.clear(release_captured_pins=True)
    with torch.no_grad():
        M.hyena72_fftconv2d(x, k, s, 71, 71)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y = M.hyena72_fftconv2d(x, k, s, 71, 71)
        torch.cuda.synchronize()
    transient = torch.cuda.max_memory_allocated() - base - y.numel() * y.element_size()
    assert transient < 200 * 2**20, transient / 2**20
    assert len(M.KHAT_CACHE) == 1


@gpu
def test_router_install_uninstall_arp_propagation_and_cuda_graph_capture():
    from second_opt.vos import hyena_nd as hn
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    orig_hn = hn._hyena640_fftconv2d_fwd_op
    orig_ff = hn.HyenaND3D.__dict__["_forward_from_qkv"]
    orig_g28 = g28._hyena640_fftconv2d_fwd_op
    orig_pop = g28.FlagshipV3StreamEngine.__dict__["_populate_hyena_derived"]
    orig_step = g28.FlagshipV3StreamEngine.__dict__["_hyena_step"]
    dev = torch.device("cuda")
    x = torch.randn(2, 64, 1, 72, 72, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 143, 143, device=dev) * 0.02
    s = torch.randn(64, device=dev)
    xs = torch.randn(1, 64, 1, 32, 32, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(1, 8, 63, 63, device=dev) * 0.02
    xf32 = torch.randn(1, 32, 1, 72, 72, device=dev, dtype=torch.float32)
    kf32 = torch.randn(1, 4, 143, 143, device=dev) * 0.02
    sf32 = torch.randn(32, device=dev)
    with M.install_hyena72():
        assert hn._hyena640_fftconv2d_fwd_op is not orig_hn
        with torch.no_grad():
            y = hn._hyena640_fftconv2d_fwd_op(x, k, s, 71, 71)
            y_small = hn._hyena640_fftconv2d_fwd_op(xs, ks, s, 31, 31)       # 32^2 falls through to stock
            assert torch.equal(y_small, orig_hn(xs, ks, s, 31, 31))
            # Verify mixer.allow_reduced_precision=False scope forces strict FP32 (`ieee`) instead of `tf32x3`!
            with M._mixer_arp_scope(False):
                y_strict = hn._hyena640_fftconv2d_fwd_op(xf32, kf32, sf32, 71, 71)
            ref_strict = M.hyena72_fftconv2d(xf32, kf32, sf32, 71, 71, allow_reduced_precision=False)
            assert torch.equal(y_strict, ref_strict)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    hn._hyena640_fftconv2d_fwd_op(x, k, s, 71, 71)
            torch.cuda.current_stream().wait_stream(st)
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gph):
                yg = hn._hyena640_fftconv2d_fwd_op(x, k, s, 71, 71)
            gph.replay()
            torch.cuda.synchronize()
            assert torch.equal(yg, y)
    assert hn._hyena640_fftconv2d_fwd_op is orig_hn
    assert hn.HyenaND3D.__dict__["_forward_from_qkv"] is orig_ff
    assert g28._hyena640_fftconv2d_fwd_op is orig_g28
    assert g28.FlagshipV3StreamEngine.__dict__["_populate_hyena_derived"] is orig_pop
    assert g28.FlagshipV3StreamEngine.__dict__["_hyena_step"] is orig_step


@gpu
def test_compile_fullgraph_custom_op():
    from second_opt.vos import hyena_nd as hn

    dev = torch.device("cuda")
    x = torch.randn(1, 16, 2, 72, 72, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 143, 143, device=dev) * 0.02
    s = torch.randn(16, device=dev)

    def f(a, b, c):
        return M.hyena72_fftconv2d_op(a, b, c, 71, 71, True) * 2.0

    torch._dynamo.reset()
    cf = torch.compile(f, fullgraph=True)
    y = cf(x.float(), k, s)
    assert torch.allclose(y, f(x.float(), k, s), atol=0, rtol=0)

    # Also verify fullgraph=True directly on patched `hn._hyena640_fftconv2d_fwd_op` AND `M.hyena72_fftconv2d`!
    with M.install_hyena72():
        torch._dynamo.reset()
        cr = torch.compile(lambda a, b, c: hn._hyena640_fftconv2d_fwd_op(a, b, c, 71, 71), fullgraph=True)
        yr = cr(x, k, s)
        assert yr.shape == x.shape and yr.dtype == x.dtype
    # Also verify multi-stream KHAT_CACHE hit + clear() UAF safety and >128 fallback safety
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    M.KHAT_CACHE.clear(release_captured_pins=True)
    with torch.no_grad():
        with torch.cuda.stream(s1):
            y1 = M.hyena72_fftconv2d(x, k, s, 71, 71)
        s2.wait_stream(s1)
        with torch.cuda.stream(s2):
            y2 = M.hyena72_fftconv2d(x, k, s, 71, 71)
            M.KHAT_CACHE.clear(release_captured_pins=True)
        torch.cuda.synchronize()
        assert torch.equal(y1, y2)
        xl = torch.randn(1, 4, 1, 130, 130, device=dev, dtype=torch.float32)
        kl = torch.randn(1, 2, 15, 15, device=dev, dtype=torch.float32) * 0.02
        sl = torch.randn(4, device=dev, dtype=torch.float32)
        yl = M.hyena72_fftconv2d(xl, kl, sl, 7, 7)
        refl = M.fftconv2d_reference(xl, kl, sl, 7, 7)
        assert float((yl.double() - refl).abs().max() / refl.abs().max()) < 1e-4


# ---------------------------------------------------------------------------------------------------------------------
# Section 2: Stage A (live evaluator)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evs():
    if not LIVE_EVAL:
        pytest.skip("live evaluator missing")
    return M.load_live_eval_module()


def _stage_a_run(evs, model, dev, cfg, frames, frames640, pm, pm640, *, n_obj=2, chunk=1, group=True):
    ads = []
    for o in range(n_obj):
        ad = evs.SlidingWindowStreamingAdapter(model, cfg, device=dev)
        pm_o = pm if o == 0 else ((1 - pm) if o == 1 else pm.flip(-1))
        pm640_o = pm640 if o == 0 else ((1 - pm640) if o == 1 else pm640.flip(-1))
        ad.reset(frames[0], pm_o, 0,
                 frame_p_640_u8=frames640[0] if cfg.stream_native_640 else None,
                 prompt_mask_p_640_f32=pm640_o if cfg.stream_native_640 else None)
        ads.append(ad)
    outs = []
    t = 1
    n_frames = len(frames)
    while t < n_frames:
        idx = list(range(t, min(n_frames, t + chunk)))
        fr = [frames[i] for i in idx]
        fr640 = [frames640[i] for i in idx] if cfg.stream_native_640 else None
        if group:
            res = evs.SlidingWindowStreamingAdapter.step_chunk_group([(ad, fr, idx, fr640) for ad in ads])
        else:
            res = [ad.step_chunk(fr, idx, frames_chunk_640_u8=fr640) for ad in ads]
        for ml, ol, infos in res:
            outs.append((ml.detach().cpu().clone(), ol.detach().cpu().clone(), infos))
        t += chunk
    hist = [[(r.frame_idx, r.q_score, r.occ_prob, r.pred_area_in, r.fed_pos) for r in ad._history] for ad in ads]
    return outs, hist


def _assert_same(a, b):
    oa, ha = a
    ob, hb = b
    assert ha == hb
    assert len(oa) == len(ob)
    for (m1, o1, i1), (m2, o2, i2) in zip(oa, ob):
        assert torch.equal(m1, m2) and torch.equal(o1, o2)
        assert i1 == i2


def _toy_video(n=10, h=48, h640=56, seed=0):
    g = torch.Generator().manual_seed(seed)
    frames = [torch.randint(0, 256, (3, h, h), dtype=torch.uint8, generator=g) for _ in range(n)]
    frames640 = [torch.randint(0, 256, (3, h640, h640), dtype=torch.uint8, generator=g) for _ in range(n)]
    pm = (torch.rand(h, h, generator=g) > 0.6).float()
    pm640 = (torch.rand(h640, h640, generator=g) > 0.6).float()
    return frames, frames640, pm, pm640


@live
@pytest.mark.parametrize("tta,fusion", list(itertools.product(["none", "hflip", "ms640", "hflip_ms640"],
                                                             ["mean", "conf_clamped", "hellinger"])))
@pytest.mark.parametrize("native", [False, True])
def test_stage_a_bit_exact_cpu(evs, tta, fusion, native):
    model = evs._BidirectionalDummyVOSModel().eval()
    frames, frames640, pm, pm640 = _toy_video()
    for w_ms, chunk, qs, group in ((0.65, 1, "fg_conf", True), (0.5, 3, "pred_iou", False)):
        cfg = evs.SlidingWindowConfig(window_size=8, img_size=48, ms_img_size=56, tta=tta, tta_fusion=fusion,
                                      ms640_weight=w_ms, stream_native_640=native, quality_source=qs)
        ref = _stage_a_run(evs, model, "cpu", cfg, frames, frames640, pm, pm640, chunk=chunk, group=group)
        with M.install_stage_a(evs):
            new = _stage_a_run(evs, model, "cpu", cfg, frames, frames640, pm, pm640, chunk=chunk, group=group)
        _assert_same(ref, new)


@live
def test_stage_a_reversible_and_no_future_leak(evs):
    cls = evs.SlidingWindowStreamingAdapter
    before = {k: cls.__dict__[k] for k in ("_forward_windows_tta_batch", "reset", "step_chunk", "step_chunk_group")}
    corr_before = evs.compute_causal_pair_corr
    model = evs._BidirectionalDummyVOSModel().eval()
    frames, frames640, pm, pm640 = _toy_video(n=9)
    cfg = evs.SlidingWindowConfig(window_size=8, img_size=48, tta="hflip", tta_fusion="hellinger")
    with M.install_stage_a(evs):
        a = _stage_a_run(evs, model, "cpu", cfg, frames, frames640, pm, pm640)
        frames2 = list(frames)
        frames2[-1] = 255 - frames2[-1]                 # perturb ONLY the last (future) frame
        b = _stage_a_run(evs, model, "cpu", cfg, frames2, frames640, pm, pm640)
    n_obj = 2
    for (m1, o1, _), (m2, o2, _) in zip(a[0][: -n_obj], b[0][: -n_obj]):
        assert torch.equal(m1, m2) and torch.equal(o1, o2)
    assert {k: cls.__dict__[k] for k in before} == before
    assert evs.compute_causal_pair_corr is corr_before


def test_batched_quality_stats_matches_compute_frame_quality():
    if not LIVE_EVAL:
        pytest.skip("live evaluator missing")
    evs_m = M.load_live_eval_module()
    g = torch.Generator().manual_seed(7)
    items = []
    for n, pa, qs in ((3, 0, "fg_conf"), (2, 300, "pred_iou"), (4, 50, "fg_conf"), (1, 10_000, "fg_conf")):
        ml = torch.randn(n, 32, 32, generator=g) * 3.0
        ml[0, :4, :4] = float("nan")
        ol = torch.randn(n, generator=g) * 5
        pi = torch.rand(n, generator=g)
        if qs == "pred_iou":
            pi[0] = float("nan")
        items.append((ml, ol, pi if n != 4 else None, pa, qs))
    got = M.batched_quality_stats(items)
    for (ml, ol, pi, pa, qs), rows in zip(items, got):
        for kk in range(ml.shape[0]):
            p_iou = float(pi[kk].item()) if pi is not None else None
            ref = evs_m.compute_frame_quality(ml[kk], float(ol[kk].item()), pa, pred_iou=p_iou, quality_source=qs)
            assert rows[kk][:3] == ref
            assert rows[kk][3] == float(ol[kk].item())


def test_memo_corr_identity_version_and_data_rebind():
    calls = []

    def base(a, b):
        calls.append(1)
        return float((a.float() - b.float()).abs().sum())

    f = M._make_memo_corr(base)
    a = torch.randint(0, 255, (3, 8, 8), dtype=torch.uint8)
    b = torch.randint(0, 255, (3, 8, 8), dtype=torch.uint8)
    v1 = f(a, b)
    v2 = f(a, b)
    assert v1 == v2 and len(calls) == 1
    b.add_(1)                                            # mutation -> recompute
    f(a, b)
    assert len(calls) == 2
    b.data = torch.randint(0, 255, (3, 8, 8), dtype=torch.uint8)   # `.data` rebind -> recompute
    f(a, b)
    assert len(calls) == 3
    f(a, b.clone())                                      # equal content, different object -> recompute
    assert len(calls) == 4


def test_gpu_frame_ring_slot_semantics_and_data_rebind():
    ring = M.GpuFrameRing(torch.device("cpu"), capacity=3)
    fr = [torch.randint(0, 255, (3, 4, 4), dtype=torch.uint8) for _ in range(5)]
    s0 = ring.slot_of(fr[0])
    assert ring.slot_of(fr[0]) == s0 and ring.hits == 1
    for f in fr[1:4]:
        ring.slot_of(f)                                  # evicts the LRU entry (fr[0])
    assert ring.uploads == 4
    ring.slot_of(fr[0])
    assert ring.uploads == 5
    fr[3].add_(1)                                        # mutated frame must be re-uploaded
    s3 = ring.slot_of(fr[3])
    assert torch.equal(ring.buf[s3], fr[3])
    # `.data = ...` rebind preserves id() and _version -> must still re-upload!
    up_before = ring.uploads
    fr[3].data = torch.full((3, 4, 4), 123, dtype=torch.uint8)
    s3_reb = ring.slot_of(fr[3])
    assert ring.uploads == up_before + 1 and torch.equal(ring.buf[s3_reb], fr[3])


@gpu
@live
@pytest.mark.parametrize("tta,fusion", [("hflip_ms640", "hellinger"), ("hflip_ms640", "conf_clamped"),
                                        ("ms640", "mean"), ("none", "hellinger")])
def test_stage_a_bit_exact_gpu_ring(evs, tta, fusion):
    dev = torch.device("cuda")
    model = evs._BidirectionalDummyVOSModel().to(dev).eval()
    frames, frames640, pm, pm640 = _toy_video(n=12, h=64, h640=72)
    for native in (False, True):
        cfg = evs.SlidingWindowConfig(window_size=8, img_size=64, ms_img_size=72, tta=tta, tta_fusion=fusion,
                                      stream_native_640=native, ms640_weight=0.65)
        ref = _stage_a_run(evs, model, dev, cfg, frames, frames640, pm, pm640, n_obj=3)
        with M.install_stage_a(evs, ring_capacity=8):    # small ring -> exercises LRU eviction & re-upload
            new = _stage_a_run(evs, model, dev, cfg, frames, frames640, pm, pm640, n_obj=3)
        _assert_same(ref, new)


# ---------------------------------------------------------------------------------------------------------------------
# Section 3 & 4 (CPU + GPU): Tiny CorrHyena4DV3 Stage B (PointRend + S4OccIoUHead + rgb_proj) & Stage C
# ---------------------------------------------------------------------------------------------------------------------


def _build_tiny_corrhyena(use_pointrend: bool = False) -> torch.nn.Module:
    from second_opt.vos import models as vm

    torch.manual_seed(0)
    fields = {f.name for f in dataclasses.fields(vm.VOSModelConfig)}
    kw = dict(
        d_model=64,
        n_layers=4,
        d_ff=128,
        head_dim=32,
        kernel_groups=8,
        layer_pattern="HGAA",
        dec_dim=32,
        stem_c2=16,
        stem_c4=32,
        corr_dim=32,
        causal_temporal=True,
        use_pointrend=use_pointrend,
        pointrend_hidden=32,
        pointrend_eval_pts=64,
        gmoe_layer_indices=(),
        use_s4_occ_iou_head=True,
    )
    m = vm.build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8",
        **{k: v for k, v in kw.items() if k in fields},
    ).eval()
    if use_pointrend and getattr(m, "pointrend_head", None) is not None:
        torch.nn.init.normal_(m.pointrend_head.mlp[-1].weight, std=0.8)
        torch.nn.init.constant_(m.pointrend_head.mlp[-1].bias, 0.75)
    return m.eval()


@live
def test_stage_b_pointrend_occluded_s4_occ_rgb_cache_and_zero_leak_cpu(evs):
    import copy

    model = _build_tiny_corrhyena(use_pointrend=True)
    H, H2, W = 64, 80, 8
    vid1 = _toy_video(n=W + 3, h=H, h640=H2, seed=21)
    vid2 = _toy_video(n=W + 3, h=H, h640=H2, seed=42)
    cfg = evs.SlidingWindowConfig(window_size=W, img_size=H, ms_img_size=H2, tta="hflip_ms640",
                                  tta_fusion="hellinger", stream_native_640=True, quality_source="pred_iou")
    # Run 1: visible query frames (+6.0 occ bias -> PointRend active!)
    occ_last = [mod for mod in model.decoder.occ_head.modules() if isinstance(mod, torch.nn.Linear)][-1]
    with torch.no_grad():
        occ_last.bias.fill_(6.0)
    ref_vis_v1 = _stage_a_run(evs, model, "cpu", cfg, *vid1, n_obj=1)
    ref_vis_v2 = _stage_a_run(evs, model, "cpu", cfg, *vid2, n_obj=1)
    with M.install_stage_a(evs) as ha, M.StageBHandle(model) as hb:
        copy.copy(ha).uninstall()
        copy.deepcopy(hb).uninstall()
        assert ha.installed and hb.installed
        got_v1 = _stage_a_run(evs, model, "cpu", cfg, *vid1, n_obj=1)
        got_v2 = _stage_a_run(evs, model, "cpu", cfg, *vid2, n_obj=1)    # Video 2 without reset_video(): 0 cross-video leak!
        c_vis = dict(hb.counters)
    _assert_same(ref_vis_v1, got_v1)
    _assert_same(ref_vis_v2, got_v2)
    assert c_vis["stem_frames_reused"] > 0 and c_vis["rgb_proj_frames_reused"] > 0 and c_vis["corr_enc_frames_reused"] > 0
    if getattr(model.decoder, "s4_occ_iou_head", None) is not None and c_vis.get("suffix_calls", 0) > 0:
        assert c_vis["s4_occ_iou_suffix_calls"] > 0

    # Direct `0.0`-ULP regression test of `_pointrend_forward` suffix slicing on visible AND occluded query frames
    # (proving `t=0` `vis_ok[:, 0] = True` is NEVER erroneously applied to an occluded `T_sub=1 < T_full` query slice!).
    pr = model.pointrend_head
    stock_pr = type(pr).forward
    B_t, T_t, H_t = 1, 4, 64
    c2 = int(model.decoder.fuse_s2[0].norm.num_channels)
    c4 = int(model.decoder.fuse_s4[0].norm.num_channels)
    g_pr = torch.Generator().manual_seed(77)
    coarse = torch.randn(B_t, T_t, 1, H_t, H_t, generator=g_pr) * 0.5   # inside uncertainty band |z| < 2.0
    f2_t = torch.randn(B_t * T_t, c2, H_t // 2, H_t // 2, generator=g_pr)
    f4_t = torch.randn(B_t * T_t, c4, H_t // 4, H_t // 4, generator=g_pr)
    rgb_t = torch.randn(B_t, T_t, 3, H_t, H_t, generator=g_pr)
    sm_t = torch.rand(B_t * T_t, 1, H_t, H_t, generator=g_pr)
    with M.StageBHandle(model) as hb_pr, torch.no_grad():
        occ_vis = torch.full((B_t, T_t, 1), 6.0)
        ref_p_vis = stock_pr(pr, coarse, f2_t, f4_t, rgb_t, sobel_mag=sm_t, occ_logits=occ_vis)["mask_logits"][:, -1:]
        got_p_vis = pr(coarse[:, -1:], f2_t[-1:], f4_t[-1:], rgb_t, sobel_mag=sm_t[-1:], occ_logits=occ_vis)["mask_logits"]
        assert not torch.equal(got_p_vis, coarse[:, -1:]) and torch.allclose(got_p_vis, ref_p_vis, atol=1e-6, rtol=1e-6)

        occ_occ = torch.tensor([[[6.0], [-12.0], [-12.0], [-12.0]]])    # t=0 visible, query frame t=3 occluded!
        ref_p_occ = stock_pr(pr, coarse, f2_t, f4_t, rgb_t, sobel_mag=sm_t, occ_logits=occ_occ)["mask_logits"][:, -1:]
        got_p_occ = pr(coarse[:, -1:], f2_t[-1:], f4_t[-1:], rgb_t, sobel_mag=sm_t[-1:], occ_logits=occ_occ)["mask_logits"]
        assert torch.equal(got_p_occ, coarse[:, -1:]) and torch.equal(got_p_occ, ref_p_occ)
        assert hb_pr.counters["pointrend_suffix_calls"] == 2

    # Run 2: OCCLUDED query frames (-12.0 occ bias -> sigmoid(occ) < 0.35, regression test for PointRend `vis_ok[:, 0]` trap!)
    import inspect

    orig_sc_sig = inspect.signature(evs.SlidingWindowStreamingAdapter.step_chunk)
    orig_dec_sig = inspect.signature(model.decoder.forward)
    orig_stem_sig = inspect.signature(model.stem.forward)
    with torch.no_grad():
        occ_last.bias.fill_(-12.0)
    ref_occ = _stage_a_run(evs, model, "cpu", cfg, *vid1, n_obj=1)
    with M.install_stage_a(evs), M.StageBHandle(model):
        assert inspect.signature(evs.SlidingWindowStreamingAdapter.step_chunk) == orig_sc_sig
        assert inspect.signature(model.decoder.forward) == orig_dec_sig
        assert inspect.signature(model.stem.forward) == orig_stem_sig
        got_occ = _stage_a_run(evs, model, "cpu", cfg, *vid1, n_obj=1)
        # `.data = ...` rebind on a cached frame must invalidate stem + rgb_proj + corr_enc caches cleanly!
        vid1_mut = (list(vid1[0]), list(vid1[1]), vid1[2], vid1[3])
        vid1_mut[0][2].data = (255 - vid1_mut[0][2]).clone()
        got_mut = _stage_a_run(evs, model, "cpu", cfg, *vid1_mut, n_obj=1)
    _assert_same(ref_occ, got_occ)
    ref_mut = _stage_a_run(evs, model, "cpu", cfg, *vid1_mut, n_obj=1)
    _assert_same(ref_mut, got_mut)
    for mod in (model.decoder, model.pointrend_head, model.stem, model.patch_embed, model.corr_enc):
        assert "forward" not in mod.__dict__


def test_stage_c_dual_scale_aux_keep_hw_and_transactional_poison_cpu():
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    model = _build_tiny_corrhyena(use_pointrend=False)
    g = torch.Generator().manual_seed(33)
    R0, R1, H_IN = 64, 80, 72
    frames_in = [torch.rand(3, H_IN, H_IN, generator=g) for _ in range(6)]
    frames_aux = [torch.rand(3, R1, R1, generator=g) for _ in range(6)]
    pm_in = (torch.rand(H_IN, H_IN, generator=g) > 0.5).float()
    pm_aux = (torch.rand(R1, R1, generator=g) > 0.5).float()

    # 1. keep_input_hw=True + direct dual-scale frame_aux / prompt_mask_aux
    cfg = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False)
    tta_aux = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg, keep_input_hw=True, unified_graph=False)
    tta_casc = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg, keep_input_hw=False, unified_graph=False)
    out_a = [tta_aux.step(frames_in[t], pm_in if t == 0 else None, frame_aux=frames_aux[t],
                          prompt_mask_aux=pm_aux if t == 0 else None) for t in range(6)]
    out_c = [tta_casc.step(frames_in[t], pm_in if t == 0 else None) for t in range(6)]
    assert out_a[-1]["mask_logits"].shape == (1, 1, 1, H_IN, H_IN)
    assert out_c[-1]["mask_logits"].shape == (1, 1, 1, R0, R0)

    # 2. transactional_step=True rollback on mid-step exception leaves state 0.0-ULP intact!
    cfg_tx = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False, transactional_step=True)
    tta_clean = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False)
    tta_tx = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False)
    for t in range(3):
        tta_clean.step(frames_in[t], pm_in if t == 0 else None)
        tta_tx.step(frames_in[t], pm_in if t == 0 else None)
    orig_p2 = tta_tx._phase2
    tta_tx._phase2 = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        tta_tx.step(frames_in[3])
    tta_tx._phase2 = orig_p2  # type: ignore[method-assign]
    assert tta_tx.step_idx == 3 and not tta_tx._poisoned
    o_clean = tta_clean.step(frames_in[3])
    o_after_rollback = tta_tx.step(frames_in[3])
    assert torch.equal(o_clean["mask_logits"], o_after_rollback["mask_logits"])

    # 3. transactional_step=False marks _poisoned on mid-step failure and reset() recovers cleanly.
    tta_ntx = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=False)
    tta_ntx.step(frames_in[0], pm_in)
    orig_p1 = tta_ntx.stream_aux._run_tick_body
    tta_ntx.stream_aux._run_tick_body = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("aux_boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="aux_boom"):
        tta_ntx.step(frames_in[1])
    tta_ntx.stream_aux._run_tick_body = orig_p1  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="poisoned"):
        tta_ntx.step(frames_in[1])
    tta_ntx.reset()
    assert tta_ntx.step(frames_in[0], pm_in)["mask_logits"].shape == (1, 1, 1, R0, R0)


# ---------------------------------------------------------------------------------------------------------------------
# GPU: 400M H4-K4 (Flagship v3) Stage B / Stage C / PTX
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model400m():
    if not CUDA:
        pytest.skip("needs CUDA")
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    torch.manual_seed(0)
    return g28.build_flagship_v3_400m_eval_model(torch.device("cuda"))


def _video_400m(n, H, H2, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (3, H, H), dtype=torch.uint8, generator=g)
    fr, fr2 = [], []
    for _ in range(n):
        f = (base.float() * 0.6 + 0.4 * torch.randint(0, 256, (3, H, H), generator=g).float()).to(torch.uint8)
        fr.append(f)
        fr2.append(torch.nn.functional.interpolate(f[None].float(), size=(H2, H2), mode="bilinear",
                                                   align_corners=False)[0].round().clamp(0, 255).to(torch.uint8))
    pm = torch.zeros(H, H)
    pm[H // 4 : H // 2, H // 4 : H // 2] = 1
    pm2 = torch.zeros(H2, H2)
    pm2[H2 // 4 : H2 // 2, H2 // 4 : H2 // 2] = 1
    return fr, fr2, pm, pm2


@gpu
@live
@pytest.mark.parametrize("W,tta,fusion,n_obj", [(8, "hflip_ms640", "hellinger", 2), (16, "hflip", "conf_clamped", 3)])
def test_stage_ab_400m_bit_exact_and_active(evs, model400m, W, tta, fusion, n_obj):
    dev = torch.device("cuda")
    H, H2 = 256, 288
    frames, frames640, pm, pm640 = _video_400m(W + 4, H, H2)
    cfg = evs.SlidingWindowConfig(window_size=W, img_size=H, ms_img_size=H2, tta=tta, tta_fusion=fusion,
                                  stream_native_640=True, quality_source="pred_iou")
    ref = _stage_a_run(evs, model400m, dev, cfg, frames, frames640, pm, pm640, n_obj=n_obj)
    with M.install_stage_a(evs), M.StageBHandle(model400m) as hb:
        new = _stage_a_run(evs, model400m, dev, cfg, frames, frames640, pm, pm640, n_obj=n_obj)
        new2 = _stage_a_run(evs, model400m, dev, cfg, frames, frames640, pm, pm640, n_obj=n_obj)
        counters = dict(hb.counters)
        calib = dict(hb.calib)
    _assert_same(ref, new)
    _assert_same(ref, new2)
    assert counters.get("suffix_calls", 0) > 0 and counters.get("stem_frames_reused", 0) > 0, counters
    assert counters.get("rgb_proj_frames_reused", 0) > 0 and counters.get("corr_enc_frames_reused", 0) > 0, counters
    if getattr(model400m.decoder, "s4_occ_iou_head", None) is not None:
        assert counters.get("s4_occ_iou_suffix_calls", 0) > 0, counters
    for kind in ("stem", "rgb_proj", "corr_enc", "suffix"):
        assert any(bool(v) for k, v in calib.items() if k[0] == kind), (kind, calib)
    for mod in (model400m.decoder, model400m.stem, model400m.patch_embed, model400m.corr_enc):
        assert "forward" not in mod.__dict__


@gpu
def test_stage_c_post_fusion_shared_commit_and_unified_graph(model400m):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    dev = torch.device("cuda")
    R0, R1, NT = 256, 288, 12
    cfg = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False)
    torch.manual_seed(1)
    base = torch.rand(3, R0, R0, device=dev)
    frames = [(base * 0.7 + 0.3 * torch.rand(3, R0, R0, device=dev)).to(torch.bfloat16) for _ in range(NT)]
    pm = torch.zeros(R0, R0, device=dev)
    pm[R0 // 4 : R0 // 2, R0 // 4 : R0 // 2] = 1.0

    def run(tta):
        tta.reset()
        return [{k: v.detach().clone() for k, v in tta.step(frames[t], pm if t == 0 else None).items()} for t in range(NT)]

    def eq(a, b):
        return all(torch.equal(a[k], b[k]) for k in ("mask_logits", "occ_logits", "pred_iou", "pre_occ_logits") if k in a and k in b)

    with torch.inference_mode():
        stock = g28.MultiScaleHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg)
        o_s = run(stock)
        eager = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=False)
        o_e = run(eager)
        graph = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=True)
        o_g = run(graph)
        assert graph.n_captures == 1 and graph.n_replays >= NT - 4
        assert all(eq(a, b) for a, b in zip(o_e, o_g))                 # unified 4-view graph == eager, bitwise
        assert all(eq(o_s[t], o_e[t]) for t in range(4))              # identical to G28-B1 until the first eviction
        meta = eager.bank_metadata()
        assert len(meta) == 8 and all(torch.equal(r[k], meta[0][k]) for r in meta for k in ("phys", "step", "qual"))
        assert all(torch.equal(r[k], s[k]) for r, s in zip(meta, graph.bank_metadata()) for k in r)
        # reference semantics through G28-B1's own commit code with the canonical fused quality injected
        ref = g28.MultiScaleHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg)
        helper = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=False)
        ref.reset()
        o_r = []
        for t in range(NT):
            e0, e1 = ref.stream_primary, ref.stream_aux
            s0, s1 = e0._snapshot_engine_state(), e1._snapshot_engine_state()
            o = ref.step(frames[t], pm if t == 0 else None)
            helper.stream_primary._prompt_area_in = e0._prompt_area_in
            q = helper.canonical_quality(o)
            e0._restore_engine_state(s0)
            e1._restore_engine_state(s1)
            for e in (e0, e1):
                e._compute_eviction_quality = (lambda out, B, _q=q: _q.reshape(1).expand(B).contiguous())
            o = ref.step(frames[t], pm if t == 0 else None)
            for e in (e0, e1):
                del e._compute_eviction_quality
            o_r.append({k: v.detach().clone() for k, v in o.items()})
        assert all(eq(a, b) for a, b in zip(o_r, o_e))


@gpu
def test_stage_c_persistent_graph_reset_zero_cross_video_leakage_gpu(model400m):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    dev = torch.device("cuda")
    R0, R1, NT = 256, 288, 10
    cfg = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False)
    torch.manual_seed(17)
    vid1 = [torch.rand(3, R0, R0, device=dev, dtype=torch.bfloat16) for _ in range(NT)]
    vid1_aux = [torch.rand(3, R1, R1, device=dev, dtype=torch.bfloat16) for _ in range(NT)]
    pm1 = torch.zeros(R0, R0, device=dev)
    pm1[32:96, 32:96] = 1.0
    pm1_aux = torch.zeros(R1, R1, device=dev)
    pm1_aux[36:108, 36:108] = 1.0

    vid2 = [torch.rand(3, R0, R0, device=dev, dtype=torch.bfloat16) for _ in range(NT)]
    vid2_aux = [torch.rand(3, R1, R1, device=dev, dtype=torch.bfloat16) for _ in range(NT)]
    pm2 = torch.zeros(R0, R0, device=dev)
    pm2[128:224, 96:192] = 1.0
    pm2_aux = torch.zeros(R1, R1, device=dev)
    pm2_aux[144:252, 108:216] = 1.0

    with torch.inference_mode():
        pers = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=True,
                                              weights_static=True)
        for t in range(NT):
            pers.step(vid1[t], pm1 if t == 0 else None, frame_aux=vid1_aux[t],
                      prompt_mask_aux=pm1_aux if t == 0 else None)
        assert pers.n_captures == 1 and pers.n_replays >= NT - 4
        # Reset for Video 2 WITH persistent graph retention: must NOT recapture and must NOT leak Video 1 state!
        pers.reset(keep_graph=True)
        o_pers_v2 = [
            {k: v.detach().clone() for k, v in pers.step(
                vid2[t], pm2 if t == 0 else None, frame_aux=vid2_aux[t],
                prompt_mask_aux=pm2_aux if t == 0 else None).items()}
            for t in range(NT)
        ]
        assert pers.n_captures == 1 and pers.n_persistent_rebinds == 1

        fresh = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=False)
        o_fresh_v2 = [
            {k: v.detach().clone() for k, v in fresh.step(
                vid2[t], pm2 if t == 0 else None, frame_aux=vid2_aux[t],
                prompt_mask_aux=pm2_aux if t == 0 else None).items()}
            for t in range(NT)
        ]
        for a, b in zip(o_pers_v2, o_fresh_v2):
            for k in ("mask_logits", "mask_probs", "occ_logits", "pred_iou", "pre_occ_logits", "canonical_quality"):
                if k in a and k in b:
                    assert torch.equal(a[k], b[k]), f"Video 2 mismatch on {k}"
        for r, s in zip(pers.bank_metadata(), fresh.bank_metadata()):
            for k in r:
                assert torch.equal(r[k], s[k]), f"Bank metadata mismatch on {k}"


@gpu
def test_stage_c_no_future_leak(model400m):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    dev = torch.device("cuda")
    R0, R1, NT = 256, 288, 7
    cfg = g28.G28B1StreamConfig(k_mem=4)
    torch.manual_seed(2)
    frames = [torch.rand(3, R0, R0, device=dev).to(torch.bfloat16) for _ in range(NT)]
    pm = torch.zeros(R0, R0, device=dev)
    pm[64:128, 64:128] = 1.0
    tta = M.PostFusionHellingerStreamTTA(model400m, res_primary=R0, res_aux=R1, cfg=cfg)
    with torch.inference_mode():
        a = [tta.step(frames[t], pm if t == 0 else None)["mask_logits"].clone() for t in range(NT)]
        tta.reset()
        frames[-1] = 1.0 - frames[-1]
        b = [tta.step(frames[t], pm if t == 0 else None)["mask_logits"].clone() for t in range(NT)]
    assert all(torch.equal(x, y) for x, y in zip(a[:-1], b[:-1]))
    assert not torch.equal(a[-1], b[-1])


# ---------------------------------------------------------------------------------------------------------------------
# Section 5: sm_103a PTX audit (offline CPU + runtime GPU)
# ---------------------------------------------------------------------------------------------------------------------


def test_offline_ptx_audit_sm103a_cpu():
    if not M._HAS_TRITON:
        pytest.skip("Triton unavailable")
    rep = M.ptx_audit(offline=True, geoms=M.AUDIT_GEOMS)
    assert rep["pass"], {k: v for k, v in rep.items() if k != "rows"}
    assert set(rep["kernels"]) == {"g28c2_rdft_w", "g28c2_toeplitz_h", "g28c2_irdft_w"}
    assert rep["worst_spill_or_stack_B"] == 0 and rep["max_tmem_cols"] <= 512


@gpu
def test_ptx_audit_zero_spills():
    rep = M.ptx_audit()
    assert rep["pass"], {k: v for k, v in rep.items() if k != "rows"}
    assert rep["unverified_runtime_ptx"] == []
    assert set(rep["kernels"]) == {"g28c2_rdft_w", "g28c2_toeplitz_h", "g28c2_irdft_w"}
    assert rep["worst_spill_or_stack_B"] == 0 and rep["max_tmem_cols"] <= 512


# ---------------------------------------------------------------------------------------------------------------------
# Section 6: Wave G28-C2 v2 regression tests for all 14 [P1] + 7 [P2] findings (#3272 + #3274 -> #3275)
# ---------------------------------------------------------------------------------------------------------------------


def test_v2_hyena72_conv_khat_views_shapes_storage_and_fake_op_cpu():
    from torch._subclasses.fake_tensor import FakeTensorMode

    g = torch.Generator().manual_seed(101)
    x = torch.randn(2, 4, 2, 9, 9, generator=g)
    k = torch.randn(1, 2, 17, 17, generator=g)
    s = torch.randn(4, generator=g)
    N = M.alias_free_fft_len(9, 17, 8)
    kr, ki = M.compute_khat(k, N)
    # P1-1: _neg_view(ki) and ZeroTensor ki must resolve cleanly and match resolved equivalents
    y_ref_neg = M.hyena72_conv_khat(x, kr, -ki, s, 8, 8, N)
    y_neg_view = M.hyena72_conv_khat(x, kr, torch._neg_view(ki), s, 8, 8, N)
    assert torch.equal(y_ref_neg, y_neg_view)

    y_ref_zero = M.hyena72_conv_khat(x, kr, torch.zeros_like(ki), s, 8, 8, N)
    y_zt = M.hyena72_conv_khat(x, kr, torch._efficientzerotensor(ki.shape), s, 8, 8, N)
    assert torch.equal(y_ref_zero, y_zt)

    # P1-1: invalid ki shape, wrong F != N//2+1, complex kr, and undersized storage views must fail closed
    with pytest.raises(ValueError):
        M.hyena72_conv_khat(x, kr, ki[:, :3], s, 8, 8, N)
    with pytest.raises(ValueError):
        M.hyena72_conv_khat(x, kr, ki, s, 8, 8, N + 16)
    with pytest.raises(TypeError):
        M.hyena72_conv_khat(x, torch.complex(kr, ki), ki, s, 8, 8, N)
    bad_view = torch.ones_like(x)
    bad_view.untyped_storage().resize_(4)
    with pytest.raises(ValueError, match="storage"):
        M.hyena72_conv_khat(bad_view, kr, ki, s, 8, 8, N)

    # P2-C5: FakeTensorMode must enforce identical shape/grouping/shortcut validation as eager
    with FakeTensorMode():
        fx = torch.randn(2, 4, 2, 9, 9)
        fk_bad = torch.randn(3, 2, 17, 17)
        fs = torch.randn(4)
        with pytest.raises(ValueError, match="Bk"):
            M.hyena72_fftconv2d_op(fx, fk_bad, fs, 8, 8, False)
        with pytest.raises(ValueError, match="shortcut"):
            M.hyena72_fftconv2d_op(fx, torch.randn(1, 2, 17, 17), torch.randn(3), 8, 8, False)


def test_v2_khat_cache_neg_view_shortcut_shape_and_pin_dedup_cpu():
    M.KHAT_CACHE.clear(release_captured_pins=True)
    g = torch.Generator().manual_seed(102)
    x = torch.randn(1, 4, 2, 9, 9, generator=g)
    k = torch.randn(1, 2, 17, 17, generator=g)
    with torch.no_grad():
        y_pos = M.hyena72_fftconv2d(x, k, None, 8, 8, use_cache=True)
        # P1-3: `.data = torch._neg_view(k.data)` keeps id(k), _version, and data_ptr unchanged -> is_neg() in token must miss!
        ver0, ptr0 = k._version, k.data_ptr()
        k.data = torch._neg_view(k.data)
        assert k._version == ver0 and k.data_ptr() == ptr0 and k.is_neg()
        y_neg = M.hyena72_fftconv2d(x, k, None, 8, 8, use_cache=True)
        assert torch.allclose(y_neg, -y_pos, atol=1e-6)
        # P1-3: invalid shortcut shape must raise ValueError even when K^ is warm in KHAT_CACHE!
        with pytest.raises(ValueError, match="shortcut"):
            M.hyena72_fftconv2d(x, k, torch.ones(3), 8, 8, use_cache=True)

    # P1-C4: _CAPTURED_KHAT_PINS deduplicates by id() and releases on KHAT_CACHE.clear()
    kr = torch.ones(2, 5, 5)
    ki = torch.zeros(2, 5, 5)
    for _ in range(32):
        M._pin_captured_khat(kr, ki)
    assert len(M._CAPTURED_KHAT_PINS) == 2
    M.KHAT_CACHE.clear(release_captured_pins=True)
    assert len(M._CAPTURED_KHAT_PINS) == 0


def test_v2_hyena72_router_compile_tls_arp_cpu_autocast_and_gc_cpu():
    import concurrent.futures
    import gc
    from second_opt.vos import hyena_nd as hn

    # P1-4 & P1-C3: torch.compile(HyenaND3D, fullgraph=True) while install_hyena72() is active (0 get_ident graph breaks)
    torch._dynamo.reset()
    tiny_m = _build_tiny_corrhyena(use_pointrend=False)
    mix = next(sub for sub in tiny_m.modules() if isinstance(sub, hn.HyenaND3D)).eval()
    x_hy = torch.randn(1, 2, 8, 8, int(mix.d_model))
    with M.install_hyena72(min_t=2), torch.no_grad():
        y_eager = mix(x_hy)
        c_mix = torch.compile(mix, backend="aot_eager", fullgraph=True)
        y_comp = c_mix(x_hy)
        assert torch.allclose(y_eager, y_comp, atol=1e-5)

    # P1-C3: multi-thread _mixer_arp_scope isolation (0 dict race, 0 cross-thread leakage)
    def _worker(tid: int) -> bool:
        want = (tid % 2) == 0
        for _ in range(150):
            assert M._resolve_arp(None) is True
            with M._mixer_arp_scope(want):
                if M._resolve_arp(None) is not want:
                    return False
            if M._resolve_arp(None) is not True:
                return False
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        assert all(ex.map(_worker, range(8)))

    # P1-4: CPU bfloat16 autocast forward + backward must disable autocast around FP32 rfft/irfft cleanly
    xa = torch.randn(1, 4, 2, 9, 9, requires_grad=True)
    ka = torch.randn(1, 2, 17, 17, requires_grad=True)
    sa = torch.randn(4, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ya = M.hyena72_fftconv2d(xa, ka, sa, 8, 8)
        loss = ya.float().square().sum()
    gx, gk, gs = torch.autograd.grad(loss, (xa, ka, sa))
    assert torch.isfinite(gx).all() and torch.isfinite(gk).all() and torch.isfinite(gs).all()

    # P2-3: GC'd Hyena72Handle without uninstall() must unpatch hn._hyena640_fftconv2d_fwd_op
    orig_op = hn._hyena640_fftconv2d_fwd_op
    h_tmp = M.install_hyena72()
    assert hn._hyena640_fftconv2d_fwd_op is not orig_op
    del h_tmp
    gc.collect()
    assert hn._hyena640_fftconv2d_fwd_op is orig_op


@live
def test_v2_stage_b_wrappers_deepcopy_pickle_nonlifo_custom_fwd_hooks_compile_and_chunk3_cpu(evs):
    import concurrent.futures
    import copy
    import gc
    import pickle

    model = _build_tiny_corrhyena(use_pointrend=True)
    H, H2, W = 64, 80, 8
    vid = _toy_video(n=W + 6, h=H, h640=H2, seed=55)
    cfg = evs.SlidingWindowConfig(window_size=W, img_size=H, ms_img_size=H2, tta="hflip_ms640",
                                  tta_fusion="hellinger", stream_native_640=True, quality_source="pred_iou")

    # P1-5: multi-object n_obj=2, chunk=3, quality_source="pred_iou" must be 0.0-ULP bit-exact!
    ref_c3 = _stage_a_run(evs, model, "cpu", cfg, *vid, n_obj=2, chunk=3)
    with M.install_stage_a(evs), M.StageBHandle(model) as hb_c3:
        got_c3_1 = _stage_a_run(evs, model, "cpu", cfg, *vid, n_obj=2, chunk=3)
        got_c3_2 = _stage_a_run(evs, model, "cpu", cfg, *vid, n_obj=2, chunk=3)
    _assert_same(ref_c3, got_c3_1)
    _assert_same(ref_c3, got_c3_2)
    assert hb_c3.counters["stem_frames_reused"] > 0

    # P1-5: PointRend threshold mutation after calibration must invalidate suffix ckey and stay 0.0-ULP!
    occ_last = [mod for mod in model.decoder.occ_head.modules() if isinstance(mod, torch.nn.Linear)][-1]
    with torch.no_grad():
        occ_last.bias.fill_(1.0)    # sigmoid(1.0) = 0.731 -> sensitive to eval_occ_thresh 0.35 vs 0.95!
    vid_pr = _toy_video(n=W + 3, h=H, h640=H2, seed=56)
    with M.install_stage_a(evs), M.StageBHandle(model):
        model.pointrend_head.eval_occ_thresh = 0.35
        got_lo = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
        model.pointrend_head.eval_occ_thresh = 0.95
        got_hi = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
    model.pointrend_head.eval_occ_thresh = 0.35
    ref_lo = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
    model.pointrend_head.eval_occ_thresh = 0.95
    ref_hi = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
    model.pointrend_head.eval_occ_thresh = 0.35
    _assert_same(ref_lo, got_lo)
    _assert_same(ref_hi, got_hi)

    # P1-C2 (a): ALF-style wrapper (.model holds CorrHyena4DV3) must unwrap and accelerate inner submodules!
    class _ALFLikeWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, *a, **kw):
            return self.model(*a, **kw)

    wrap = _ALFLikeWrapper(model).eval()
    with M.install_stage_a(evs), M.StageBHandle(wrap) as hb_w:
        assert hb_w.model is model and hb_w.enable_stem_cache and hb_w.enable_suffix
        got_w = _stage_a_run(evs, wrap, "cpu", cfg, *vid_pr, n_obj=1)
        assert hb_w.counters["stem_frames_reused"] > 0
    _assert_same(ref_lo, got_w)

    # P1-C2 (b): QueryMask-style temporary `model.__dict__["decoder"] = _decoder_bridge` function during forward!
    real_dec = model._modules["decoder"]
    bridge_calls = []

    def _qm_bridge(*a, **kw):
        bridge_calls.append(1)
        return real_dec(*a, **kw)

    orig_m_fwd = model.forward

    def _qm_like_fwd(*a, **kw):
        model.__dict__["decoder"] = _qm_bridge
        try:
            return orig_m_fwd(*a, **kw)
        finally:
            model.__dict__.pop("decoder", None)

    model.forward = _qm_like_fwd  # type: ignore[method-assign]
    try:
        with M.install_stage_a(evs), M.StageBHandle(model) as hb_qm:
            got_qm = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
            assert len(bridge_calls) > 0 and hb_qm.counters["stem_frames_reused"] > 0
        _assert_same(ref_lo, got_qm)
    finally:
        model.__dict__.pop("forward", None)

    # P1-6 & P2-3: pickle.dumps(model), copy.deepcopy(model) weight/grad isolation, corr_enc(input=x), non-LIFO, & GC
    cls_stem_orig = type(model.stem).forward
    h1 = M.StageBHandle(model).install()
    h2 = M.StageBHandle(model).install()
    blob = pickle.dumps(model)
    assert len(blob) > 100
    m_copy = copy.deepcopy(model)
    fr_t = torch.rand(1, 6, 3, H, H)
    pm_t = torch.zeros(1, 1, H, H)
    with torch.no_grad():
        for p in m_copy.stem.parameters():
            p.zero_()
        o_orig, x_s4 = model.stem(fr_t, pm_t)
        o_copy = m_copy.stem(fr_t, pm_t)[0]
        assert not torch.equal(o_orig, o_copy)
        # corr_enc(input=x) keyword argument must work!
        assert torch.equal(model.corr_enc(x_s4), model.corr_enc(input=x_s4))
    m_copy.train()
    loss_cp = m_copy.stem(fr_t.clone().requires_grad_(True), pm_t)[0].sum()
    loss_cp.backward()
    assert any(p.grad is not None for p in m_copy.stem.parameters())
    assert all(p.grad is None for p in model.stem.parameters())

    # Non-LIFO uninstall: h1 first, then h2 -> restores class forward cleanly!
    h1.uninstall()
    assert h2.installed and type(model.stem).forward is not cls_stem_orig
    h2.uninstall()
    assert type(model.stem).forward is cls_stem_orig

    # Pre-existing custom instance forward: must run outside stage_b_window and restore on uninstall()!
    custom_hits = []
    bound_orig_stem = model.stem.forward

    def _custom_stem_fwd(*a, **kw):
        custom_hits.append(1)
        return bound_orig_stem(*a, **kw)

    model.stem.forward = _custom_stem_fwd  # type: ignore[method-assign]
    with M.StageBHandle(model):
        with torch.no_grad():
            model.stem(fr_t, pm_t)
        assert len(custom_hits) == 1
    assert model.stem.__dict__.get("forward") is _custom_stem_fwd
    model.stem.__dict__.pop("forward", None)

    # GC'd StageBHandle without uninstall() must restore class forward!
    h_gc = M.StageBHandle(model).install()
    assert type(model.stem).forward is not cls_stem_orig
    del h_gc
    gc.collect()
    assert type(model.stem).forward is cls_stem_orig

    # P1-7: GroupNorm.eps mutation, forward hooks on warm frames, torch.compile(fullgraph=True), & concurrent reset_video()
    gn = next(sub for sub in model.stem.modules() if isinstance(sub, torch.nn.GroupNorm))
    eps0 = gn.eps
    hook_hits = []
    try:
        with M.install_stage_a(evs), M.StageBHandle(model) as hb_p7:
            _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)    # warm stem cache at eps0
            gn.eps = 0.5
            got_eps = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
            hk = model.stem.register_forward_hook(lambda *_a: hook_hits.append(1))
            try:
                _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
                assert len(hook_hits) > 0
            finally:
                hk.remove()
            # torch.compile(model.stem, fullgraph=True) inside stage_b_window
            torch._dynamo.reset()
            c_stem = torch.compile(model.stem, backend="aot_eager", fullgraph=True)
            u8_objs = [[torch.randint(0, 255, (3, H, H), dtype=torch.uint8) for _ in range(6)]]
            with M.stage_b_window(1, u8_objs, "512"), torch.no_grad():
                o_cs = c_stem(fr_t, pm_t)
                assert o_cs[0].shape[0] == 6

            # Concurrent reset_video() while running Stage B must never raise KeyError!
            import time

            stop_flag = [False]

            def _resetter():
                while not stop_flag[0]:
                    hb_p7.reset_video()
                    time.sleep(0.001)

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_resetter)
                try:
                    _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
                finally:
                    stop_flag[0] = True
                    fut.result()
        ref_eps = _stage_a_run(evs, model, "cpu", cfg, *vid_pr, n_obj=1)
        _assert_same(ref_eps, got_eps)
    finally:
        gn.eps = eps0

    # P1-7: inference-tensor stem weights (no _version) must return _wsig=None and bypass stale cache after .zero_()!
    with torch.inference_mode():
        m_inf_b = copy.deepcopy(model).eval()
    with M.StageBHandle(m_inf_b) as hb_inf:
        assert hb_inf._wsig(m_inf_b.stem) is None
        u8_objs = [[torch.randint(0, 255, (3, H, H), dtype=torch.uint8) for _ in range(6)]]
        with M.stage_b_window(1, u8_objs, "512"), torch.inference_mode():
            f_before = m_inf_b.stem(fr_t, pm_t)[0].clone()
            for p_s in m_inf_b.stem.parameters():
                p_s.zero_()
            f_after = m_inf_b.stem(fr_t, pm_t)[0].clone()
        assert not torch.equal(f_before, f_after) and float(f_after.abs().max()) == 0.0


def test_v2_gpu_frame_ring_inference_frames_cpu_and_gpu():
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if CUDA else [])
    for d in devs:
        ring = M.GpuFrameRing(d, capacity=2)
        with torch.inference_mode():
            inf_frames = [torch.full((3, 4, 4), i + 10, dtype=torch.uint8) for i in range(4)]
        # P1-8 (a): repeated slot_of() on inference frames must recycle ephemeral slots, never crashing min({})!
        slots = [ring.slot_of(f) for f in inf_frames]
        assert len(slots) == 4
        # P1-8 (b): gather() containing any inference frame must return exact frames even when n_tot > capacity!
        norm_a = torch.full((3, 4, 4), 77, dtype=torch.uint8)
        norm_b = torch.full((3, 4, 4), 88, dtype=torch.uint8)
        got = ring.gather([[inf_frames[0], norm_a, norm_b]]).cpu()
        assert torch.equal(got[0, 0], inf_frames[0])
        assert torch.equal(got[0, 1], norm_a)
        assert torch.equal(got[0, 2], norm_b)


def test_v2_stage_c_rollback_live_weights_zero_weight_nan_graph_key_int64_step_and_close_cpu():
    import copy
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    model = _build_tiny_corrhyena(use_pointrend=False)
    g = torch.Generator().manual_seed(202)
    R0, R1 = 64, 80
    frames = [torch.rand(3, R0, R0, generator=g) for _ in range(7)]
    pm = (torch.rand(R0, R0, generator=g) > 0.5).float()

    # P1-9: aborted step 0 under transactional_step=True must leave 0 populated init caches!
    cfg_tx = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False, transactional_step=True)
    tta0 = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False)
    orig_p2 = tta0._phase2
    tta0._phase2 = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("step0_abort"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="step0_abort"):
        tta0.step(frames[0], pm)
    tta0._phase2 = orig_p2  # type: ignore[method-assign]
    assert tta0.step_idx == 0 and tta0._model_sig is None
    assert tta0.stream_primary._gdn2_w_qkv == {} and tta0.stream_primary._fa3d_w_kv == {}
    assert tta0.bank_metadata() == []

    # P2-2: mid-clip prompt_mask on step > 0 must raise ValueError!
    tta0.step(frames[0], pm)
    with pytest.raises(ValueError, match="step > 0"):
        tta0.step(frames[1], pm)

    # P1-10 & P2-2: live w_aux mutation, zero-weight NaN immunity, & log-space extreme [-100]*4 occupancy fusion!
    w_eq = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    assert float(tta0._fuse_occ(torch.tensor([-100.0, -100.0, -100.0, -100.0]), w_eq).item()) == -100.0
    tta0.w_primary = 0.5
    tta0.w_aux = 0.0
    out0_fake = {
        "mask_logits": torch.full((2, 1, 1, R0, R0), 2.0),
        "occ_logits": torch.full((2, 1, 1), 2.0),
        "pred_iou": torch.full((2, 1, 1), 0.75),
    }
    out1_nan = {
        "mask_logits": torch.full((2, 1, 1, R1, R1), float("nan")),
        "occ_logits": torch.full((2, 1, 1), float("nan")),
        "pred_iou": torch.full((2, 1, 1), float("nan")),
    }
    fused = tta0._phase2(out0_fake, out1_nan, torch.device("cpu"))
    assert torch.isfinite(fused["mask_logits"]).all()
    assert abs(float(fused["occ_logits"].item()) - 2.0) < 1e-5
    assert abs(float(fused["pred_iou"].item()) - 0.75) < 1e-6

    # P1-10 & P1-C4: _make_graph_key and _full_model_sig reflect all execution policies, weights, & Hyena72 state!
    k_base = tta0._make_graph_key(frames[1], None)
    tta0.w_aux = 0.25
    k_w = tta0._make_graph_key(frames[1], None)
    assert k_w != k_base
    tta0.stream_primary.cfg.kv_quality_policy = "occ_prob"
    k_pol = tta0._make_graph_key(frames[1], None)
    assert k_pol != k_w
    with M.install_hyena72():
        k_hy = tta0._make_graph_key(frames[1], None)
    assert k_hy != k_pol
    s4_h = getattr(model.decoder, "s4_occ_iou_head", None)
    if s4_h is not None and hasattr(s4_h, "scale_norm"):
        sig_a = tta0._full_model_sig(model)
        s4_h.scale_norm = not bool(s4_h.scale_norm)
        try:
            assert tta0._full_model_sig(model) != sig_a
        finally:
            s4_h.scale_norm = not bool(s4_h.scale_norm)

    # P1-10: unversioned inference-tensor model mutated via .zero_() must NOT reuse stale _gdn2_w_qkv / _fa3d_w_kv!
    with torch.inference_mode():
        m_inf = copy.deepcopy(model).eval()
    tta_inf = M.PostFusionHellingerStreamTTA(m_inf, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False,
                                             weights_static=True)
    tta_inf.step(frames[0], pm)
    tta_inf.step(frames[1])
    with torch.inference_mode():
        for p in m_inf.parameters():
            p.zero_()
    tta_inf.reset()
    o_mut = tta_inf.step(frames[0], pm)["mask_logits"]
    tta_fresh_inf = M.PostFusionHellingerStreamTTA(m_inf, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False)
    o_ref_inf = tta_fresh_inf.step(frames[0], pm)["mask_logits"]
    assert torch.equal(o_mut, o_ref_inf)

    # P2-2: step_idx > 2**31 - 1 must NOT overflow int32 and must record exact 64-bit timestamps in KV bank.step!
    tta64 = M.PostFusionHellingerStreamTTA(model, res_primary=R0, res_aux=R1, cfg=cfg_tx, unified_graph=False)
    for t in range(4):
        tta64.step(frames[t], pm if t == 0 else None)
    big_step = (1 << 31) + 45
    tta64.stream_primary.step_idx = big_step
    tta64.stream_aux.step_idx = big_step
    tta64.step(frames[4])
    meta64 = tta64.bank_metadata()
    assert all(r["step"].dtype == torch.int64 and int(r["step"][0, -1].item()) == big_step for r in meta64)

    # P2-2: close() releases state, blocks step(), and reset() reopens cleanly!
    tta64.close()
    with pytest.raises(RuntimeError, match="closed"):
        tta64.step(frames[0], pm)
    tta64.reset()
    assert tta64.step(frames[0], pm)["mask_logits"].shape == (1, 1, 1, R0, R0)


@gpu
def test_v2_gpu_large_ck_grid_and_stage_c_rebind_rollback_gpu():
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    dev = torch.device("cuda")
    # P1-2: C = C_k = 1024, H = W = 72 -> unchunked kc * F_bins = 74,752 > 65,535 CUDA grid.y limit!
    torch.manual_seed(303)
    x = torch.randn(1, 1024, 1, 72, 72, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 1024, 143, 143, device=dev, dtype=torch.float32) * 0.01
    s = torch.randn(1024, device=dev, dtype=torch.float32)
    with torch.no_grad():
        y = M.hyena72_fftconv2d(x, k, s, 71, 71, use_cache=False)
    ref0 = M.fftconv2d_reference(x[:, :16].float(), k[:, :16], s[:16], 71, 71)
    assert float((y[:, :16].double() - ref0).abs().max() / ref0.abs().max()) < 1.2e-2

    # P1-9: GPU CUDAGraph persistent rebind rollback must clear _graph_bound and replay bit-identically after recovery!
    tiny_gpu = _build_tiny_corrhyena(use_pointrend=False).to(device=dev, dtype=torch.bfloat16).eval()
    R0, R1 = 64, 80
    cfg = g28.G28B1StreamConfig(k_mem=4, use_cudagraph=False, transactional_step=True)
    v1 = [torch.rand(3, R0, R0, device=dev, dtype=torch.bfloat16) for _ in range(7)]
    v2 = [torch.rand(3, R0, R0, device=dev, dtype=torch.bfloat16) for _ in range(7)]
    v2_aux_ok = [torch.rand(3, R1, R1, device=dev, dtype=torch.bfloat16) for _ in range(7)]
    pm = (torch.rand(R0, R0, device=dev) > 0.5).to(torch.bfloat16)
    pm_aux = (torch.rand(R1, R1, device=dev) > 0.5).to(torch.bfloat16)

    with torch.inference_mode():
        tta = M.PostFusionHellingerStreamTTA(tiny_gpu, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=True)
        for t in range(7):
            tta.step(v1[t], pm if t == 0 else None, frame_aux=v2_aux_ok[t], prompt_mask_aux=pm_aux if t == 0 else None)
        assert tta.n_captures == 1
        tta.reset(keep_graph=True)
        for t in range(3):   # k_mem=4 -> cap_dyn=2: ticks 0..2 fill dynamic KV bank eagerly; tick 3 rebinds & replays!
            tta.step(v2[t], pm if t == 0 else None, frame_aux=v2_aux_ok[t], prompt_mask_aux=pm_aux if t == 0 else None)
        assert not tta._graph_bound
        orig_replay = tta._graph.replay

        def _fail_once():
            raise RuntimeError("replay_boom")

        tta._graph.replay = _fail_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="replay_boom"):
            tta.step(v2[3], frame_aux=v2_aux_ok[3])
        tta._graph.replay = orig_replay  # type: ignore[method-assign]
        assert tta.step_idx == 3 and not tta._graph_bound and not tta._poisoned
        o_rec3 = tta.step(v2[3], frame_aux=v2_aux_ok[3])["mask_logits"].clone()
        assert tta._graph_bound
        # Also test rollback when _graph_bound is ALREADY True (tick 4)!
        tta._graph.replay = _fail_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="replay_boom"):
            tta.step(v2[4], frame_aux=v2_aux_ok[4])
        tta._graph.replay = orig_replay  # type: ignore[method-assign]
        assert tta.step_idx == 4 and not tta._graph_bound and not tta._poisoned
        o_rec4 = tta.step(v2[4], frame_aux=v2_aux_ok[4])["mask_logits"].clone()

        clean = M.PostFusionHellingerStreamTTA(tiny_gpu, res_primary=R0, res_aux=R1, cfg=cfg, unified_graph=False)
        o_refs = [
            clean.step(v2[t], pm if t == 0 else None, frame_aux=v2_aux_ok[t],
                       prompt_mask_aux=pm_aux if t == 0 else None)["mask_logits"].clone()
            for t in range(5)
        ]
        assert torch.equal(o_rec3, o_refs[3]) and torch.equal(o_rec4, o_refs[4])


def test_v4_dual_audit_hardening_cpu():
    import pickle
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    model = _build_tiny_corrhyena(use_pointrend=False)
    # 1. StageBHandle pickle.dumps/loads (#3303 P2-C1)
    hb = M.StageBHandle(model)
    hb2 = pickle.loads(pickle.dumps(hb))
    assert hb2.n_pad == hb.n_pad and not hb2.installed

    # 2. Hyena72Handle unique gen_id across uninstall() -> reinstall() (#3301 P1-3 / #3303 P1-C1)
    with M.install_hyena72():
        t1 = M._hy72_active_top()
    with M.install_hyena72():
        t2 = M._hy72_active_top()
    assert t1 is not None and t2 is not None and t1 != t2

    # 3. _step32_val(2147483408) preserves mod 7 (#3301 / #3303)
    assert M.PostFusionHellingerStreamTTA._step32_val(2147483408, 7) % 7 == 2147483408 % 7
    s_wrap = M.PostFusionHellingerStreamTTA._step32_val(2147483408, 16)
    assert s_wrap % 16 == 2147483408 % 16

    # 4. StageBHandle wrapper_chain pre-hook & FP32->BF16->FP32 autocast isolation (#3301 P1-1/2, #3303)
    class _Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, *a, **kw):
            return self.model(*a, **kw)

    w = _Wrap(model).eval()
    fr = torch.rand(1, 6, 3, 64, 64)
    pm = torch.zeros(1, 1, 64, 64)
    u8 = [[torch.randint(0, 255, (3, 64, 64), dtype=torch.uint8) for _ in range(6)]]
    with M.StageBHandle(w) as hbw, M.stage_b_window(1, u8, "512"), torch.no_grad():
        y_fp32 = w.model.stem(fr, pm)[0]
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_bf16 = w.model.stem(fr, pm)[0]
        y_fp32_2 = w.model.stem(fr, pm)[0]
        assert y_fp32.dtype == torch.float32 and y_bf16.dtype == torch.bfloat16 and torch.equal(y_fp32, y_fp32_2)
        sig_before = hbw._root_hook_sig()
        hk = w.register_forward_pre_hook(lambda *_a: None)
        try:
            assert hbw._has_wrapper_pre_hooks() and hbw._root_hook_sig() != sig_before
        finally:
            hk.remove()


# Wave G28-C2 v10 regressions


class _OuterWrap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.model = inner

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


@live
@pytest.mark.parametrize("in_place", [False, True])
def test_v10_unregistered_outer_pre_hook_bypasses_warm_frame_caches_cpu(evs, in_place):
    inner = _build_tiny_corrhyena()
    outer = _OuterWrap(inner).eval()
    cfg = evs.SlidingWindowConfig(window_size=8, img_size=64, ms_img_size=80, tta="none", quality_source="pred_iou")
    video = _toy_video(n=10, h=64, h640=80, seed=88)

    def change_frames(module, args):
        frames, prompt = args
        if in_place:
            frames.neg_()
        else:
            return -frames, prompt

    with M.install_stage_a(evs), M.StageBHandle(inner) as hb:
        for _ in range(2):  # Calibrate each window length, then confirm the caches hit.
            _stage_a_run(evs, outer, "cpu", cfg, *video, n_obj=1)
        warm = hb.counters.copy()
        assert all(warm[f"{name}_frames_reused"] > 0 for name in ("stem", "rgb_proj", "corr_enc"))
        outer.register_forward_pre_hook(change_frames)
        assert not hb._has_wrapper_pre_hooks()
        got = _stage_a_run(evs, outer, "cpu", cfg, *video, n_obj=1)
        assert hb.counters == warm
    ref = _stage_a_run(evs, outer, "cpu", cfg, *video, n_obj=1)
    _assert_same(ref, got)


def test_v10_suffix_only_sibling_includes_outer_hooks_cpu():
    inner = _build_tiny_corrhyena()
    outer = _OuterWrap(inner).eval()
    with M.StageBHandle(inner) as hb:
        base = hb._root_hook_sig()
        with M.StageBHandle(outer, enable_stem_cache=False) as sibling:
            assert sibling.enable_suffix and not sibling.enable_stem_cache
            before = hb._root_hook_sig()
            outer.register_forward_pre_hook(lambda mod, args: (-args[0], *args[1:]))
            assert hb._has_wrapper_pre_hooks() and hb._root_hook_sig() != before
        assert not hb._has_wrapper_pre_hooks() and hb._root_hook_sig() == base
    assert id(inner) not in M._STAGE_B_MODEL_HANDLES


def test_v10_fake_and_meta_dft_tables_do_not_poison_cpu_conv(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(M, "_TABLE_CACHE", {})
    with FakeTensorMode():
        tab = M._dft_tables(5, 10, 1, torch.device("cpu"))
        assert M._is_fake_tensor(tab["ar"])
    assert M.dft_tables(5, 10, 1, torch.device("meta"))["ar"].is_meta
    assert not M._TABLE_CACHE
    x = torch.randn(1, 2, 1, 5, 5)
    k = torch.randn(1, 1, 3, 3)
    y = M.hyena72_fftconv2d(x, k, None, 1, 1)
    torch.testing.assert_close(y.double(), M.fftconv2d_reference(x, k, None, 1, 1), atol=2e-6, rtol=1e-5)
    assert len(M._TABLE_CACHE) == 1


def test_v10_fake_rank_and_shortcut_dispatch_cpu():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.ones(1, 1, 1, 3, 3)
    k = torch.ones(1, 1, 3, 3)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match="expected x"):
            M.hyena72_fftconv2d(torch.ones(3), k, None, 1, 1)
        y = M.hyena72_fftconv2d(x, k, torch.ones(1), 1, 1)
        assert M._is_fake_tensor(y) and y.shape == x.shape


@pytest.mark.parametrize("rebind_shortcut", [False, True])
def test_v10_khat_allocator_reuse_parity_cpu(monkeypatch, rebind_shortcut):
    from torch.multiprocessing.reductions import StorageWeakRef

    cache = M.KhatCache(8)
    monkeypatch.setattr(M, "KHAT_CACHE", cache)
    x = torch.ones(1, 1, 1, 1, 1)
    k = torch.zeros(1, 1, 1, 1)
    sc = torch.zeros(1)
    target = sc if rebind_shortcut else k
    for value in range(1, 163):
        target.data = torch.full_like(target, value)
        cached = M.hyena72_fftconv2d(x, k, sc, 0, 0)
        direct = M.hyena72_fftconv2d(x, k, sc, 0, 0, use_cache=False)
        assert cached.item() == direct.item() == value
        if value == 1:
            first_storage = StorageWeakRef(target.untyped_storage())
        if value == 2:
            assert not first_storage.expired()
    assert len(cache) == 8 and first_storage.expired()


def test_v10_khat_zero_capacity_and_capture_pin_ownership_cpu(monkeypatch):
    k = torch.ones(1, 1, 3, 3)
    disabled = M.KhatCache(0)
    assert disabled.lookup(k, None, 6, 1, 1, False) is not None
    assert len(disabled) == 0
    local = M.KhatCache()
    assert M._CAPTURED_KHAT_PINS is M.KHAT_CACHE._captured_pins
    M.KHAT_CACHE.clear(release_captured_pins=True)
    monkeypatch.setattr(M, "_is_capturing", lambda device: True)
    try:
        for cache in (local, M.KHAT_CACHE):
            cache.lookup(k, None, 6, 1, 1, False)
            assert len(cache._captured_pins) == 2
        local.clear(release_captured_pins=True)
        assert not local._captured_pins and len(M._CAPTURED_KHAT_PINS) == 2
    finally:
        M.KHAT_CACHE.clear(release_captured_pins=True)


def test_v10_derived_pins_replace_previous_spectra_cpu(monkeypatch):
    from types import SimpleNamespace
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    # Exercise the stream wrapper with CPU spectra and stub only the cuFFT setup.
    def populate(eng, mixer, B, Hp, Wp, device, dtype):
        return {"ks_ri_cufft": object(), "kern_hw": mixer, "shortcut": None}

    cls = g28.FlagshipV3StreamEngine
    monkeypatch.setattr(cls, "_populate_hyena_derived", populate)
    eng = SimpleNamespace()
    with M.install_hyena72(min_hw=3):
        for value in (1.0, 2.0):
            k = torch.full((1, 1, 5, 5), value)
            cls._populate_hyena_derived(eng, k, 1, 3, 3, "cuda", torch.float32)
            kr, ki = eng._g28c2_derived_khat_pins
            ref_r, ref_i = M.compute_khat(k, 6)
            assert torch.equal(kr, ref_r) and torch.equal(ki, ref_i)


def test_v10_fused_gn_gelu_policy_invalidates_signature_cpu():
    stem = _build_tiny_corrhyena().stem
    before = M._module_scalar_policy_sig(stem)
    stem.s2_in._use_fused_gn_gelu = not getattr(stem.s2_in, "_use_fused_gn_gelu", True)
    assert M._module_scalar_policy_sig(stem) != before


@pytest.mark.parametrize("k_mem", [7, 12])
def test_v10_stage_c_step_wrap_uses_configured_memory_cpu(k_mem):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    cfg = g28.G28B1StreamConfig(k_mem=k_mem, use_cudagraph=False)
    tta = M.PostFusionHellingerStreamTTA(_build_tiny_corrhyena(), res_primary=64, res_aux=80, cfg=cfg, unified_graph=False)
    frame = torch.rand(3, 64, 64)
    tta.step(frame, torch.ones(64, 64))
    step = (1 << 31) + 1
    tta.stream_primary.step_idx = tta.stream_aux.step_idx = step
    tta.step(frame)
    for eng in (tta.stream_primary, tta.stream_aux):
        assert eng.step_t.item() == tta._step32_val(step, k_mem)
        assert eng.step_t.item() % k_mem == step % k_mem
        assert eng.step_t.item() % 16 == step % 16
        dyn_cap = eng.mf_state.dyn_cap
        assert (eng.step_t.item() - 1) % dyn_cap == (step - 1) % dyn_cap
        assert eng._g28c2_step64_t.item() == step
    tta.close()


# Wave G28-C2 v11 regressions


def test_v11_inference_outer_replacement_bypasses_warm_frame_caches_cpu():
    inner = _build_tiny_corrhyena()
    outer = _OuterWrap(inner).eval()
    frames, _, pm, _ = _toy_video(n=6, h=64)
    with torch.inference_mode(), M.StageBHandle(inner, enable_suffix=False) as hb:
        x = torch.stack(frames)[None].float() / 255
        prompt = pm[None, None]
        assert M._tensor_token(x) is None

        def run():
            with M.stage_b_window(1, [frames], "512", expected_frames=x):
                return outer(x, prompt, return_aux=False)

        run()
        run()
        warm = hb.counters.copy()
        assert all(warm[f"{name}_frames_reused"] > 0 for name in ("stem", "rgb_proj", "corr_enc"))
        outer.register_forward_pre_hook(lambda mod, args: (-args[0], args[1]))
        assert not hb._has_wrapper_pre_hooks()
        got = run()
        assert hb.counters == warm
    with torch.inference_mode():
        ref = outer(x, prompt, return_aux=False)
    assert torch.equal(got["mask_logits"], ref["mask_logits"])


@live
@pytest.mark.parametrize("inference,tta", [(False, "ms640"), (True, "ms640"), (True, "hflip_ms640")])
def test_v11_primary_inplace_hook_bypasses_interpolated_view_cpu(evs, inference, tta):
    inner = _build_tiny_corrhyena()
    outer = _OuterWrap(inner).eval()
    cfg = evs.SlidingWindowConfig(window_size=6, img_size=64, ms_img_size=80, tta=tta,
                                  tta_fusion="mean", stream_native_640=False)
    ad = evs.SlidingWindowStreamingAdapter(outer, cfg, device="cpu")
    frames, _, pm, _ = _toy_video(n=6, h=64)
    windows, prompts = [frames], [pm[None]]

    def change_primary(mod, args):
        if args[0].shape[-1] == 64:
            args[0].neg_()

    with torch.inference_mode(inference):
        with M.install_stage_a(evs), M.StageBHandle(inner, enable_suffix=False) as hb:
            for _ in range(2):
                ad._forward_windows_tta_batch(windows, prompts, n_new=6)
            warm = hb.counters.copy()
            assert all(warm[f"{name}_frames_reused"] > 0 for name in ("stem", "rgb_proj", "corr_enc"))
            outer.register_forward_pre_hook(change_primary)
            got = ad._forward_windows_tta_batch(windows, prompts, n_new=6)
            assert hb.counters == warm
        ref = ad._forward_windows_tta_batch(windows, prompts, n_new=6)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("cache", ["ring", "memo", "stem", "rgb"])
def test_v11_frame_cache_pins_original_storage_until_eviction_cpu(cache):
    from torch.multiprocessing.reductions import StorageWeakRef

    def rebind(*targets):
        storages = [StorageWeakRef(t.untyped_storage()) for t in targets]
        for t in targets:
            t.data = torch.zeros_like(t)
        assert all(not s.expired() for s in storages)
        return storages

    frames, _, pm, _ = _toy_video(n=6, h=64)
    if cache == "ring":
        ring = M.GpuFrameRing(torch.device("cpu"), capacity=1)
        ring.slot_of(frames[0])
        storages = rebind(frames[0])
        ring.slot_of(frames[1])
    elif cache == "memo":
        memo = M._make_memo_corr(lambda a, b: 0.5)
        memo(frames[0], frames[1])
        storages = rebind(frames[0], frames[1])
        for _ in range(M._PAIR_CORR_MEMO_CAP):
            memo(frames[0], frames[1].clone())
    else:
        model = _build_tiny_corrhyena()
        with M.StageBHandle(model), torch.inference_mode(), M.stage_b_window(1, [frames], "512"):
            module = model.stem if cache == "stem" else model.patch_embed
            module(torch.stack(frames)[None].float() / 255, pm[None, None])
            storages = rebind(frames[0])
    assert all(s.expired() for s in storages)


def test_v11_ambient_fake_mode_with_real_inputs_skips_khat_cache_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = M.KhatCache()
    monkeypatch.setattr(M, "KHAT_CACHE", cache)
    x = torch.randn(1, 2, 1, 5, 5)
    k = torch.randn(1, 1, 3, 3)
    with FakeTensorMode(allow_non_fake_inputs=True):
        assert M._is_fake_tensor(M.hyena72_fftconv2d(x, k, None, 1, 1))
        assert len(cache) == 0
        assert cache.lookup(k, None, 10, 1, 1, False) is None
    got = M.hyena72_fftconv2d(x, k, None, 1, 1)
    assert len(cache) == 1 and not M._is_fake_tensor(got)
    torch.testing.assert_close(got.double(), M.fftconv2d_reference(x, k, None, 1, 1), atol=2e-6, rtol=1e-5)
    with FakeTensorMode(allow_non_fake_inputs=True):
        assert cache.lookup(k, None, 10, 1, 1, False) is None


def test_v11_strict_fake_mode_ignores_warm_dft_tables_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(M, "_TABLE_CACHE", {})
    args = (5, 10, 1, torch.device("cpu"))
    real = M.dft_tables(*args)
    with FakeTensorMode():
        assert all(M._is_fake_tensor(t) for t in M.dft_tables(*args).values())
        x = torch.randn(1, 2, 1, 5, 5)
        kr, ki = M.compute_khat(torch.randn(1, 1, 3, 3), 10)
        assert M._is_fake_tensor(M.hyena72_conv_khat(x, kr, ki, None, 1, 1, 10))
    assert M._is_fake_tensor(M.hyena72_conv_khat(x, kr, ki, None, 1, 1, 10))
    assert M.dft_tables(*args) is real


# Pre-freeze regressions (#3386)


def test_prompt_cache_pins_storage_until_replacement_cpu(monkeypatch):
    from types import SimpleNamespace
    from torch.multiprocessing.reductions import StorageWeakRef

    handle = M.StageAHandle(None)
    ad = SimpleNamespace(device=torch.device("cuda"))
    p = torch.ones(2, 2)
    original = StorageWeakRef(p.untyped_storage())
    uploads = []

    def upload(*, device, dtype):
        assert device == ad.device
        uploads.append(p.data_ptr())
        return p.clone().to(dtype=dtype)

    monkeypatch.setattr(p, "to", upload)
    first = handle._prompts_dev(ad, [p], "p")
    assert torch.equal(handle._prompts_dev(ad, [p], "p"), first)
    assert len(uploads) == 1
    p.data = torch.zeros_like(p)
    assert not original.expired()
    assert torch.equal(handle._prompts_dev(ad, [p], "p"), p[None])
    assert len(uploads) == 2 and original.expired()


@pytest.mark.parametrize("change", ["neg", "conj", "dtype", "zero"])
def test_inference_window_detects_same_pointer_rebind_cpu(change):
    with torch.inference_mode():
        frames = torch.empty(0) if change == "zero" else torch.ones(2, 3, dtype=torch.complex64)
        ptr = frames.data_ptr()
        with M.stage_b_window(1, None, "512", expected_frames=frames) as window:
            assert window.frames_match()
            if change == "neg":
                frames.data = torch._neg_view(frames.data)
            elif change == "conj":
                frames.data = frames.data.conj()
            elif change == "dtype":
                frames.data = frames.data.view(torch.float64)
            else:
                frames.data = torch._efficientzerotensor(frames.shape)
            assert frames.data_ptr() == ptr
            assert not window.frames_match()


@pytest.mark.parametrize("fake_arg", ["kr", "ki", "shortcut"])
def test_toeplitz_recovers_fake_mode_from_non_input_arg_cpu(monkeypatch, fake_arg):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(M, "_TABLE_CACHE", {})
    x = torch.ones(1, 2, 1, 5, 5)
    kr, ki = M.compute_khat(torch.ones(1, 1, 3, 3), 10)
    args = dict(kr=kr, ki=ki, shortcut=torch.ones(2))
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    args[fake_arg] = mode.from_tensor(args[fake_arg])
    y = M.toeplitz_conv_torch(x, **args, crop_h=1, crop_w=1, N=10)
    assert M._is_fake_tensor(y) and y.shape == x.shape
    assert not M._TABLE_CACHE


def test_khat_ambient_fake_mode_blocks_triton_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.ones(1, 2, 1, 5, 5)
    kr, ki = M.compute_khat(torch.ones(1, 1, 3, 3), 10)
    # Exercise the CUDA dispatch guard with real CPU tensors and no kernel launch.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is x))
    monkeypatch.setattr(M, "_HAS_TRITON", True)
    monkeypatch.setattr(M, "_triton_toeplitz_fwd", lambda *a, **kw: pytest.fail("unexpected Triton launch"))
    with FakeTensorMode(allow_non_fake_inputs=True):
        y = M.hyena72_conv_khat(x, kr, ki, None, 1, 1, 10)
    assert M._is_fake_tensor(y) and y.shape == x.shape


@pytest.mark.parametrize("k_mem", [3072, 4096])
def test_large_memory_step_wrap_preserves_ring_positions_cpu(k_mem):
    step32 = M.PostFusionHellingerStreamTTA._step32_val
    assert step32(0, k_mem) == 0
    step = (1 << 31) + 123
    wrapped = step32(step, k_mem)
    assert 0 <= wrapped < (1 << 31)
    for modulus in (k_mem, 16, k_mem - 1):
        assert wrapped % modulus == step % modulus


def test_step_cycle_larger_than_int32_cpu():
    step32 = M.PostFusionHellingerStreamTTA._step32_val
    km = 65_536
    cycle = km * (km - 1)
    assert step32(0, km) == 0
    assert step32(cycle + km * 64, km) == km * 64
    with pytest.raises(OverflowError, match="k_mem"):
        step32(1 << 31, km)


# Wave G28-C2 v12 regressions (#3407)


@pytest.mark.parametrize("supply_expected", [True, False])
def test_v12_direct_fv3_inference_inplace_pre_hook_cpu(supply_expected):
    inner = _build_tiny_corrhyena()
    outer = _OuterWrap(inner).eval()
    frames, _, pm, _ = _toy_video(n=6, h=64)

    def negate(module, args):
        args[0].neg_()

    with torch.inference_mode():
        x = torch.stack(frames)[None].float() / 255
        prompt = pm[None, None]
        assert x.is_inference()

        def run():
            with M.stage_b_window(1, [frames], "512", expected_frames=x if supply_expected else None):
                return outer(x, prompt, return_aux=False)["mask_logits"]

        with M.StageBHandle(inner, enable_suffix=False) as hb:
            run()
            baseline = run()
            keys = ("stem_frames_reused", "rgb_proj_frames_reused", "corr_enc_frames_reused")
            reused = {k: hb.counters[k] for k in keys}
            assert min(reused.values()) > 0
            token = M._window_frame_token(x)
            with outer.register_forward_pre_hook(negate):
                assert not hb._has_wrapper_pre_hooks()
                got = run()
            assert M._window_frame_token(x) == token
            assert all(hb.counters[k] == n for k, n in reused.items())
            # The hook is gone, but its mutation persists into the next window.
            again = run()
        ref = outer(x, prompt, return_aux=False)["mask_logits"]
        assert torch.count_nonzero((baseline > 0) != (ref > 0)) > 0
        for logits in (got, again):
            assert torch.count_nonzero((logits > 0) != (ref > 0)) == 0
            assert torch.equal(logits, ref)


@pytest.mark.parametrize("reset", [True, False])
def test_v12_stage_b_weight_data_rebind_allocator_reuse_cpu(reset):
    from torch.multiprocessing.reductions import StorageWeakRef

    model = _build_tiny_corrhyena()
    frames, _, pm, _ = _toy_video(n=6, h=64)
    x = torch.stack(frames)[None].float() / 255
    prompt = pm[None, None]
    weights = [next(m.parameters()) for m in (model.stem, model.patch_embed.rgb_proj, model.corr_enc)]
    with torch.inference_mode():
        with M.StageBHandle(model, enable_suffix=False) as hb:
            def run():
                with M.stage_b_window(1, [frames], "512", expected_frames=x):
                    return model(x, prompt, return_aux=False)["mask_logits"]

            run()
            baseline = run()
            assert all(hb.counters[f"{name}_frames_reused"] > 0 for name in ("stem", "rgb_proj", "corr_enc"))
            old = [StorageWeakRef(p.untyped_storage()) for p in weights]
            ptrs = [p.data_ptr() for p in weights]
            versions = [p._version for p in weights]
            # Check the lifetime directly so this also catches allocators that
            # don't immediately hand the old pointer back to empty_like.
            for _ in range(32):
                for p, ptr in zip(weights, ptrs):
                    p.data = torch.zeros_like(p)
                    assert p.data_ptr() != ptr
                assert all(not storage.expired() for storage in old)
            assert [p._version for p in weights] == versions
            got = run()
            assert not torch.equal(got, baseline)
            if reset:
                hb.reset_video()
                assert all(storage.expired() for storage in old)
        assert all(storage.expired() for storage in old)
        assert torch.equal(got, model(x, prompt, return_aux=False)["mask_logits"])


def test_v12_calibration_evicts_old_weight_pins_cpu():
    from torch.multiprocessing.reductions import StorageWeakRef

    model = _build_tiny_corrhyena()
    proj = model.patch_embed.rgb_proj
    handle = M.StageBHandle(model)
    first = StorageWeakRef(proj.weight.untyped_storage())
    for i in range(65):
        handle._calibrate(("rgb_proj", handle._wsig(proj)), True)
        proj.weight.data = torch.full_like(proj.weight, i)
        assert len(handle.calib) == min(i + 1, 64)
        assert first.expired() == (i == 64)


def test_v12_live_prompt_fifo_cpu(monkeypatch):
    from types import SimpleNamespace

    handle = M.StageAHandle(None)
    ad = SimpleNamespace(device=torch.device("cuda"))
    prompts = [torch.full((2, 2), float(i)) for i in range(80)]
    for p in prompts:
        monkeypatch.setattr(p, "to", lambda *, device, dtype, src=p: src.clone())
    assert torch.equal(handle._prompts_dev(ad, prompts, "p"), torch.stack(prompts))
    assert list(ad._g28c2_prompt_cache) == [("p", id(p)) for p in prompts[-64:]]


def test_v12_fake_shortcut_and_strict_fake_default_outside_mode_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = M.KhatCache()
    monkeypatch.setattr(M, "KHAT_CACHE", cache)
    x = torch.randn(1, 2, 1, 5, 5)
    k = torch.randn(1, 1, 3, 3)
    with FakeTensorMode() as mode:
        sc = torch.ones(2)
        fake_x, fake_k = mode.from_tensor(x), mode.from_tensor(k)
    y = M.hyena72_fftconv2d(fake_x, fake_k, None, 1, 1)
    assert y.fake_mode is mode and y.shape == x.shape
    assert cache.lookup(k, sc, 10, 1, 1, True) is None
    assert len(cache) == 0
    assert cache.lookup(k, None, 10, 1, 1, False) is not None
    assert cache.lookup(k, sc, 10, 1, 1, False) is None
    assert len(cache) == 1


def test_v12_stage_c_monotonic_recency_across_int32_boundary_cpu():
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    cfg = g28.G28B1StreamConfig(k_mem=7, use_cudagraph=False)
    with M.PostFusionHellingerStreamTTA(_build_tiny_corrhyena(), res_primary=64, res_aux=80, cfg=cfg) as tta:
        frame = torch.rand(3, 64, 64)
        tta.step(frame, torch.ones(64, 64))
        for _ in range(cfg.k_mem):
            tta.step(frame)
        engines = (tta.stream_primary, tta.stream_aux)
        cutoff = (1 << 31) - 1024
        assert tta._steady()
        for start in (cutoff - 1, (1 << 31) - 2):
            for eng in engines:
                eng.step_idx = start
            for step in range(start, start + 10):
                tta.step(frame)
                for eng in engines:
                    st = eng.mf_state
                    if step >= cutoff:
                        assert not tta._steady()
                        assert st.step_bank.dtype == torch.int64
                    assert torch.all(st.step_bank[:, 0] == 0)
                    for tick in range(max(start, step - st.dyn_cap + 1), step + 1):
                        slot = 6 + (tick - 1) % st.dyn_cap
                        assert torch.all(st.step_bank[:, slot] == tick)
                    assert all(torch.all(b.step[:, -1] == step) for b in eng.kv_banks.values())
