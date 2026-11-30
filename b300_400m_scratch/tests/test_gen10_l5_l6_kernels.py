"""Gen 10A Lane 3 (`L5/L6`) Blackwell `sm_103` Kernel Tests & Benchmarks.

Verifies all 3 `L5/L6` deliverables:
  1. `D3` Single-Launch Persistent L2-Resident `N_WAVE=4` `fused_gn_gelu`
     (`src/second_opt/vos/fused_gn_gelu.py`: `second_opt::fused_gn_gelu_l2_fwd/_bwd`,
     `set_d3_l2_chunk_gn_enabled`, `rcp.approx.ftz.f32` fast rational GELU).
  2. Zero-Spill Full-Gluon `NVFP4 MLP` `2×64`-col TMEM Slices + `save_hpre_fp8` Wiring
     (`src/second_opt/vos/nvfp4_mlp_gluon_sm103.py` & `src/second_opt/vos/nvfp4_mlp.py`).
  3. `GDN2` `384²` (`N=576`) & `640²` (`N=1600`) Gluon TMA Unlock
     (`src/second_opt/vos/gdn2_gluon_sm103.py`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos import fused_gn_gelu as fgn
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
from second_opt.vos.gdn2 import _GDN2CoreFn
from second_opt.vos.gdn2_gluon_sm103 import (
    _can_use_gluon_gdn2_core,
    _gdn2_gluon_dkw_fused_bwd_kernel,
    _gdn2_gluon_ds_dqf_bwd_kernel,
    _gdn2_gluon_gu_summary_fwd_kernel,
    _gdn2_gluon_readout_norm_fwd_kernel,
    gdn2_gluon_core,
    gdn2_gluon_dkw_fused_bwd,
    gdn2_gluon_ds_dqf_bwd,
    gdn2_gluon_gu_summary_fwd,
    gdn2_gluon_readout_norm_fwd,
    is_gdn2_gluon_sm103_available,
)
from second_opt.vos.nvfp4_mlp import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_MAX_PRODUCT,
    SITE_A,
    SITE_DH,
    SITE_DY,
    SITE_W1,
    SITE_W2,
    SITE_X,
    _nvfp4_scaled_mm,
    _nvfp4_single_load_delayed_v1,
    create_nvfp4_amax_ring,
    enable_nvfp4_mlp,
    fused_add_rmsnorm_nvfp4_relu2_mlp,
    mark_nvfp4_amax_ring_seeded,
    nvfp4_relu2_mlp,
)
from second_opt.vos.nvfp4_mlp_gluon_sm103 import (
    _nvfp4_fused_gemm_act_quant_gluon_kernel,
    _select_bk_and_stages,
    is_nvfp4_gluon_sm103_available,
    nvfp4_gluon_da_drelu2_quant_bwd,
    nvfp4_gluon_w1_relu2_quant_fwd,
)

requires_blackwell_gluon = pytest.mark.skipif(
    not (is_nvfp4_gluon_sm103_available() and is_gdn2_gluon_sm103_available()),
    reason="Requires Blackwell (sm_100+) CUDA GPU + Triton 3.9.0 Gluon",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _cuda_bench_ms(fn, warmup: int = 15, iters: int = 40) -> float:
    fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e) / iters)


def _cuda_graph_bench_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    fn()
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return _cuda_bench_ms(lambda: g.replay(), warmup=warmup, iters=iters)


# =============================================================================
# 0. Static Hygiene Gate (Zero Forbidden Patterns)
# =============================================================================


def test_gen10_l5_l6_static_hygiene() -> None:
    root = Path(__file__).resolve().parents[1]
    owned = [
        root / "src/second_opt/vos/fused_gn_gelu.py",
        root / "src/second_opt/vos/nvfp4_mlp_gluon_sm103.py",
        root / "src/second_opt/vos/nvfp4_mlp.py",
        root / "src/second_opt/vos/gdn2_gluon_sm103.py",
    ]
    for path in owned:
        text = path.read_text(encoding="utf-8")
        assert "gb300_" not in text, f"Forbidden gb300_ in {path.name}"
        assert 'Library("second_opt", "DEF")' not in text, f"Forbidden DEF in {path.name}"
        assert "types.MethodType" not in text, f"Forbidden MethodType in {path.name}"
        # Docstrings in fused_gn_gelu.py mention ZERO RMSNorm2D; ensure no class/symbol RMSNorm2D is defined/imported.
        assert "class RMSNorm2D" not in text and "import RMSNorm2D" not in text
    assert hasattr(torch.ops.second_opt, "fused_gn_gelu_l2_fwd")
    assert hasattr(torch.ops.second_opt, "fused_gn_gelu_l2_bwd")
    # Default is False because B300 6.4 TB/s baseline (with rcp.approx) beats persistent N_WAVE=4.
    assert fgn.is_d3_l2_chunk_gn_enabled() is False


# =============================================================================
# 1. Deliverable 1: D3 Single-Launch Persistent L2-Resident `fused_gn_gelu`
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "N,C,H,W,G,gelu_mode,channels_last",
    [
        (32, 64, 256, 256, 8, "none", True),
        (32, 64, 320, 320, 8, "none", True),
        (32, 128, 128, 128, 16, "none", True),
        (10, 64, 128, 128, 8, "tanh", False),
        (8, 32, 128, 128, 8, None, True),
    ],
)
def test_d3_l2_persistent_gn_parity_determinism_spills_and_compile(
    N: int, C: int, H: int, W: int, G: int, gelu_mode: str | None, channels_last: bool
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1010 + N + C + H)

    x0 = torch.randn(N, C, H, W, device=dev, dtype=torch.bfloat16) * 0.7
    if channels_last:
        x0 = x0.to(memory_format=torch.channels_last)
    w0 = 1.0 + 0.15 * torch.randn(C, device=dev, dtype=torch.float32)
    b0 = 0.1 * torch.randn(C, device=dev, dtype=torch.float32)
    dy0 = torch.randn(N, C, H, W, device=dev, dtype=torch.bfloat16) * 0.5
    if channels_last:
        dy0 = dy0.to(memory_format=torch.channels_last)

    gmode = fgn._gelu_mode_from_str(gelu_mode)

    # Exact PyTorch nn.GroupNorm + F.gelu FP32 reference
    xr = x0.detach().float().requires_grad_(True)
    wr = w0.clone().requires_grad_(True)
    br = b0.clone().requires_grad_(True)
    yr = F.group_norm(xr, G, wr, br, eps=1e-5)
    if gelu_mode is not None:
        yr = F.gelu(yr, approximate=gelu_mode)
    (yr * dy0.float()).sum().backward()

    # D3 persistent L2 forward & backward via toggle + direct op determinism check
    prev_flag = fgn.is_d3_l2_chunk_gn_enabled()
    try:
        fgn.set_d3_l2_chunk_gn_enabled(True)
        xt = x0.clone().requires_grad_(True)
        wt = w0.clone().requires_grad_(True)
        bt = b0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if gelu_mode is None:
                yt = fgn.fused_groupnorm(xt, wt, bt, num_groups=G, eps=1e-5)
            else:
                yt = fgn.fused_groupnorm_gelu(xt, wt, bt, num_groups=G, eps=1e-5, gelu_approximate=gelu_mode)
        assert yt.dtype == torch.bfloat16
        assert yt.is_contiguous(memory_format=torch.channels_last) == channels_last
        assert _cos_sim(yt, yr) >= 0.9998

        (yt.float() * dy0.float()).sum().backward()
        assert xt.grad is not None and xt.grad.is_contiguous(memory_format=torch.channels_last) == channels_last
        assert _cos_sim(xt.grad, xr.grad) >= 0.999
        assert _cos_sim(wt.grad, wr.grad) >= 0.9995
        assert _cos_sim(bt.grad, br.grad) >= 0.9995

        # Exact 0.0 bitwise determinism across repeated runs
        y1, m1, r1 = fgn._fused_gn_gelu_l2_fwd_op(x0, w0, b0, G, 1e-5, gmode, 1, channels_last)
        dx1, dw1, db1 = fgn._fused_gn_gelu_l2_bwd_op(dy0, x0, w0, b0, m1, r1, G, gmode, True, True, True, channels_last)
        y2, m2, r2 = fgn._fused_gn_gelu_l2_fwd_op(x0, w0, b0, G, 1e-5, gmode, 1, channels_last)
        dx2, dw2, db2 = fgn._fused_gn_gelu_l2_bwd_op(dy0, x0, w0, b0, m2, r2, G, gmode, True, True, True, channels_last)
        assert (y1 - y2).abs().max().item() == 0.0
        assert (m1 - m2).abs().max().item() == 0.0
        assert (r1 - r2).abs().max().item() == 0.0
        assert (dx1 - dx2).abs().max().item() == 0.0
        assert (dw1 - dw2).abs().max().item() == 0.0
        assert (db1 - db2).abs().max().item() == 0.0

        # Large-DC anchor-shifted Welford stability, FakeTensorMode, and fullgraph compile
        if N == 8 and C == 32:
            x_dc = (1e5 + 1e-2 * torch.randn(8, 32, 128, 128, device=dev, dtype=torch.float32)).to(
                memory_format=torch.channels_last
            )
            y_dc = fgn.fused_groupnorm(x_dc, w0, b0, num_groups=G, eps=1e-5)
            y_dc_ref = F.group_norm(x_dc.double(), G, w0.double(), b0.double(), eps=1e-5).float()
            assert torch.isfinite(y_dc).all()
            assert _cos_sim(y_dc, y_dc_ref) >= 0.9995

            with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fx = torch.empty((N, C, H, W), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
                fw = torch.empty((C,), device="cuda", dtype=torch.float32)
                fy, fm, fr = fgn._fused_gn_gelu_l2_fwd_op(fx, fw, fw, G, 1e-5, 1, 1, True)
                assert fy.dtype == torch.bfloat16 and fy.is_contiguous(memory_format=torch.channels_last)
                fdx, fdw, fdb = fgn._fused_gn_gelu_l2_bwd_op(fy, fx, fw, fw, fm, fr, G, 1, True, True, True, True)
                assert fdx.dtype == torch.bfloat16 and fdw.dtype == torch.float32 and fdb.dtype == torch.float32

            torch._dynamo.reset()
            fn = torch.compile(lambda a, w, b: fgn.fused_groupnorm_gelu(a, w, b, num_groups=G, eps=1e-5), fullgraph=True)
            xc = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yc = fn(xc, w0, b0)
            yc.float().square().mean().backward()
            assert torch.isfinite(yc).all() and xc.grad is not None and torch.isfinite(xc.grad).all()
    finally:
        fgn.set_d3_l2_chunk_gn_enabled(prev_flag)

    # Verify 0 register spills across every compiled D3 persistent kernel variant!
    for kname, kfn in (
        ("l2_fwd", fgn._nhwc_gn_l2_persistent_fwd_kernel),
        ("l2_bwd", fgn._nhwc_gn_l2_persistent_bwd_kernel),
    ):
        found = 0
        for cache_tuple in kfn.device_caches.values():
            for compiled in cache_tuple[0].values():
                found += 1
                assert compiled.n_spills == 0, f"{kname} spilled {compiled.n_spills} regs!"
        assert found > 0, f"Expected compiled kernels in {kname}.device_caches"


# =============================================================================
# 2. Deliverable 2: Zero-Spill Full-Gluon NVFP4 `2×64` + `save_hpre_fp8` Wiring
# =============================================================================


@requires_blackwell_gluon
def test_nvfp4_gluon_2x64_strict_zero_spills_all_modes_and_determinism() -> None:
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    dev = torch.device("cuda")
    M, K, N = 32800, 2048, 4096
    M_pad = ((M + 63) // 64) * 64
    n_m, n_n = (M_pad + 127) // 128, N // 128
    BK, ST = _select_bk_and_stages(K)

    a_u8 = torch.zeros((M_pad, K // 2), device=dev, dtype=torch.uint8)
    b_u8 = torch.zeros((N, K // 2), device=dev, dtype=torch.uint8)
    sa_4d = torch.zeros((n_m, K // 64, 32, 16), device=dev, dtype=torch.float8_e4m3fn)
    sb_4d = torch.zeros((n_n, K // 64, 32, 16), device=dev, dtype=torch.float8_e4m3fn)
    sg = torch.ones((1,), device=dev, dtype=torch.float32)
    hp_bf16 = torch.zeros((M_pad, N), device=dev, dtype=torch.bfloat16)
    hp_fp8 = torch.zeros((M_pad, N), device=dev, dtype=torch.float8_e4m3fn)
    qr = torch.zeros((M_pad, N // 4), device=dev, dtype=torch.uint16)
    qc = torch.zeros((N, M_pad // 4), device=dev, dtype=torch.uint16)
    sr = torch.zeros((n_m * 128 * (N // 64),), device=dev, dtype=torch.uint32)
    sc = torch.zeros((n_n * 128 * ((M_pad + 63) // 64),), device=dev, dtype=torch.uint32)
    am = torch.ones((1,), device=dev, dtype=torch.int32)

    lay_fp4 = gl.NVMMASharedLayout.get_default_for([128, BK // 2], gl.uint8)
    lay_sc = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=4)
    lay_hp = gl.NVMMASharedLayout.get_default_for([128, 128], gl.bfloat16)
    lay_hp8 = gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv)
    lay_q = gl.NVMMASharedLayout.get_default_for([128, 32], gl.uint16)

    ad = TensorDescriptor.from_tensor(a_u8, [128, BK // 2], lay_fp4)
    bd = TensorDescriptor.from_tensor(b_u8, [128, BK // 2], lay_fp4)
    sad = TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc)
    sbd = TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc)
    hpd = TensorDescriptor.from_tensor(hp_bf16, [128, 128], lay_hp)
    hp8d = TensorDescriptor.from_tensor(hp_fp8, [128, 128], lay_hp8)
    qrd = TensorDescriptor.from_tensor(qr, [128, 32], lay_q)
    qcd = TensorDescriptor.from_tensor(qc, [128, 32], lay_q)

    # STRICT 0 spills on ALL 6 modes (including FUSE_MODE=1 bf16/fp8 AND FUSE_MODE=2 bf16/fp8!)
    for label, fm, fp8_f, sr_f, dh in (
        ("plain", 0, False, False, hpd),
        ("fwd_bf16", 1, False, False, hpd),
        ("fwd_fp8", 1, True, False, hp8d),
        ("bwd_rtn_bf16", 2, False, False, hpd),
        ("bwd_sr_bf16", 2, False, True, hpd),
        ("bwd_sr_fp8", 2, True, True, hp8d),
    ):
        h = _nvfp4_fused_gemm_act_quant_gluon_kernel[(148,)](
            ad, bd, sad, sbd, sg, sg,
            dh, qrd, sr, qcd, sc, am, am, sg,
            M, M_pad, N, n_m, n_n, 42, float(1.0 / NVFP4_MAX_PRODUCT),
            K_ITERS=K // BK, BK=BK, NUM_STAGES=ST,
            FUSE_MODE=fm, SAVE_HPRE=(fm != 2),
            SAVE_HPRE_FP8=(fp8_f and fm == 1), HPRE_IS_FP8=(fp8_f and fm == 2),
            USE_RHT=(fm != 0), USE_SR=sr_f, NEED_ROW=(fm != 0), NEED_COL=(fm != 0),
            TRACK_NEXT_AMAX=(fm != 0),
            num_warps=8,
        )
        assert h.n_spills == 0, f"{label} had {h.n_spills} register spills (must be strictly 0)!"
    torch.cuda.synchronize()

    # Exact 0.0 bitwise determinism on fwd (bf16 & fp8) and bwd (fixed SR seed)
    torch.manual_seed(77)
    Md, Kd, Nd = 512, 512, 1024
    xd = torch.randn((Md, Kd), device=dev, dtype=torch.bfloat16) * 0.7
    w1d = torch.randn((Nd, Kd), device=dev, dtype=torch.bfloat16) * 0.05
    dyd = torch.randn((Md, Kd), device=dev, dtype=torch.bfloat16) * 0.5
    w2td = torch.randn((Nd, Kd), device=dev, dtype=torch.bfloat16) * 0.05
    ring = create_nvfp4_amax_ring(dev)
    empty_d = xd.new_empty((0,))
    for site, t in ((SITE_X, xd), (SITE_W1, w1d), (SITE_DY, dyd), (SITE_W2, w2td)):
        ring[site, 4] = t.abs().amax().float().view(torch.int32)
    mark_nvfp4_amax_ring_seeded(ring, 0xFF)
    xr, sxr, _, _, sxg = _nvfp4_single_load_delayed_v1(
        xd, empty_d, ring, SITE_X, DEFAULT_SITE_HEADROOMS[SITE_X], 0, True, False, False, 0, True, True, False
    )
    w1r, sw1r, _, _, sw1g = _nvfp4_single_load_delayed_v1(
        w1d, empty_d, ring, SITE_W1, DEFAULT_SITE_HEADROOMS[SITE_W1], 0, True, False, False, 0, True, False, False
    )
    dyr, sdyr, _, _, sdyg = _nvfp4_single_load_delayed_v1(
        dyd, empty_d, ring, SITE_DY, DEFAULT_SITE_HEADROOMS[SITE_DY], 0, True, False, False, 0, True, True, False
    )
    w2r, sw2r, _, _, sw2g = _nvfp4_single_load_delayed_v1(
        w2td, empty_d, ring, SITE_W2, DEFAULT_SITE_HEADROOMS[SITE_W2], 0, True, False, False, 0, True, False, False
    )
    h_ref = _nvfp4_scaled_mm(xr, sxr, sxg, w1r.t(), sw1r, sw1g)[:Md]
    da_ref = _nvfp4_scaled_mm(dyr, sdyr, sdyg, w2r.t(), sw2r, sw2g)[:Md]
    ring[SITE_A, 4] = (h_ref.clamp_min(0).square().abs().amax().float() * 2.0).view(torch.int32)
    dh_ref = torch.where(h_ref > 0, da_ref.float() * 2.0 * h_ref.float(), 0.0)
    ring[SITE_DH, 4] = (dh_ref.abs().amax().float() * 2.0).view(torch.int32)

    def _clone_ring(r: torch.Tensor) -> torch.Tensor:
        rc = r.clone()
        mark_nvfp4_amax_ring_seeded(rc, 0xFF)
        return rc

    for fp8_flag in (False, True):
        r1 = _clone_ring(ring)
        r2 = _clone_ring(ring)
        out1 = nvfp4_gluon_w1_relu2_quant_fwd(xr, sxr, sxg, w1r, sw1r, sw1g, r1, M=Md, save_hpre_fp8=fp8_flag)
        out2 = nvfp4_gluon_w1_relu2_quant_fwd(xr, sxr, sxg, w1r, sw1r, sw1g, r2, M=Md, save_hpre_fp8=fp8_flag)
        for t1, t2 in zip(out1, out2):
            assert torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))
        assert torch.equal(r1, r2)

        rb1 = _clone_ring(ring)
        rb2 = _clone_ring(ring)
        b1 = nvfp4_gluon_da_drelu2_quant_bwd(
            dyr, sdyr, sdyg, w2r, sw2r, sw2g, out1[0], rb1, M=Md, use_sr=True, sr_seed=9991
        )
        b2 = nvfp4_gluon_da_drelu2_quant_bwd(
            dyr, sdyr, sdyg, w2r, sw2r, sw2g, out2[0], rb2, M=Md, use_sr=True, sr_seed=9991
        )
        for t1, t2 in zip(b1, b2):
            assert torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))
        assert torch.equal(rb1, rb2)


@requires_blackwell_gluon
def test_nvfp4_mlp_wiring_gluon_fwd_save_hpre_fp8_fallback_and_enable_attrs() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1024)
    M, D, N_ff = 512, 512, 1024
    x0 = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.6
    r0 = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.6
    nw0 = torch.ones((D,), device=dev, dtype=torch.float32)
    w10 = torch.randn((N_ff, D), device=dev, dtype=torch.bfloat16) * 0.04
    w20 = torch.randn((D, N_ff), device=dev, dtype=torch.bfloat16) * 0.04
    dy0 = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.5
    dxs0 = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.25

    def run_fused(use_g_fwd: bool, use_g_bwd: bool, fp8_hp: bool):
        ring = create_nvfp4_amax_ring(dev)
        out_last = None
        for _step in range(2):
            x = x0.clone().requires_grad_(True)
            r = r0.clone().requires_grad_(True)
            nw = nw0.clone().requires_grad_(True)
            w1 = w10.clone().requires_grad_(True)
            w2 = w20.clone().requires_grad_(True)
            xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(
                x, r, nw, w1, w2,
                use_rht=True, use_bwd_sr=False,
                use_gluon_fwd=use_g_fwd, use_gluon_bwd=use_g_bwd, save_hpre_fp8=fp8_hp,
                amax_ring=ring,
            )
            torch.autograd.backward([xs, y], [dxs0, dy0])
            out_last = (xs.detach(), y.detach(), x.grad.detach(), r.grad.detach(), nw.grad.detach(), w1.grad.detach(), w2.grad.detach())
        return out_last

    ref = run_fused(False, False, False)
    for cfg in (
        (True, True, False),   # Full-Gluon BF16 h_pre
        (True, True, True),    # Full-Gluon FP8 h_pre
        (True, False, True),   # Gluon fwd FP8 h_pre + non-Gluon bwd fallback (casts fp8 -> da.dtype!)
    ):
        got = run_fused(*cfg)
        min_cos = 0.994 if cfg[2] else 0.998
        for idx, (g_t, r_t) in enumerate(zip(got, ref)):
            c = _cos_sim(g_t, r_t)
            assert c >= min_cos, f"fused cfg={cfg} tensor[{idx}] cos={c:.5f} < {min_cos}"

    # Standalone nvfp4_relu2_mlp with use_gluon_fwd=True + save_hpre_fp8=True + non-Gluon bwd fallback
    def run_standalone(use_g_fwd: bool, use_g_bwd: bool, fp8_hp: bool):
        ring = create_nvfp4_amax_ring(dev)
        out_last = None
        for _step in range(2):
            x = x0.clone().requires_grad_(True)
            w1 = w10.clone().requires_grad_(True)
            w2 = w20.clone().requires_grad_(True)
            y = nvfp4_relu2_mlp(
                x, w1, w2,
                use_rht=True, use_bwd_sr=False,
                use_gluon_fwd=use_g_fwd, use_gluon_bwd=use_g_bwd, save_hpre_fp8=fp8_hp,
                amax_ring=ring,
            )
            y.backward(dy0)
            out_last = (y.detach(), x.grad.detach(), w1.grad.detach(), w2.grad.detach())
        return out_last

    s_ref = run_standalone(False, False, False)
    for cfg in ((True, True, False), (True, True, True), (True, False, True)):
        s_got = run_standalone(*cfg)
        min_cos = 0.994 if cfg[2] else 0.998
        for idx, (g_t, r_t) in enumerate(zip(s_got, s_ref)):
            c = _cos_sim(g_t, r_t)
            assert c >= min_cos, f"standalone cfg={cfg} tensor[{idx}] cos={c:.5f} < {min_cos}"

    # Verify enable_nvfp4_mlp attributes & defaults
    class _ToyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(512, 1024, bias=False)
            self.w2 = nn.Linear(1024, 512, bias=False)

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _ToyMLP()

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_ToyBlock(), _ToyBlock()])

    fp8_cfg = FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=1, fp8_eval=False)
    m_def = _ToyModel().to(dev)
    for blk in m_def.blocks:
        replace_linear_with_fp8(blk, fp8_cfg)
    info_def = enable_nvfp4_mlp(m_def, skip_last_n_blocks=1)
    assert info_def["enabled"] == 1
    assert info_def["use_gluon_fwd"] is False
    assert info_def["use_gluon_bwd"] is True
    assert info_def["save_hpre_fp8"] is False
    assert m_def.blocks[0].mlp._nvfp4_use_gluon_fwd is False
    assert m_def.blocks[0].mlp._nvfp4_use_gluon_bwd is True
    assert m_def.blocks[0].mlp._nvfp4_save_hpre_fp8 is False

    m_on = _ToyModel().to(dev)
    for blk in m_on.blocks:
        replace_linear_with_fp8(blk, fp8_cfg)
    info_on = enable_nvfp4_mlp(m_on, skip_last_n_blocks=1, use_gluon_fwd=True, use_gluon_bwd=True, save_hpre_fp8=True)
    assert info_on["use_gluon_fwd"] is True and info_on["save_hpre_fp8"] is True
    assert m_on.blocks[0].mlp._nvfp4_use_gluon_fwd is True
    assert m_on.blocks[0].mlp._nvfp4_use_gluon_bwd is True
    assert m_on.blocks[0].mlp._nvfp4_save_hpre_fp8 is True


# =============================================================================
# 3. Deliverable 3: `GDN2` `384²` (`N=576`) & `640²` (`N=1600`) Gluon TMA Unlock
# =============================================================================


@requires_blackwell_gluon
def test_gdn2_gluon_eligibility_and_zero_spills_n576_n1024_n1600() -> None:
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    dev = torch.device("cuda")
    q_ok = torch.empty((1, 8, 4, 128), device=dev, dtype=torch.bfloat16)
    for N_good in (144, 256, 576, 1024, 1600, 2304):
        assert _can_use_gluon_gdn2_core(q_ok, N_good, 128) is True
    assert _can_use_gluon_gdn2_core(q_ok, 64, 128) is False   # N < 128 stays on faster Wave-6B
    assert _can_use_gluon_gdn2_core(q_ok, 100, 128) is False  # N % 16 != 0
    assert _can_use_gluon_gdn2_core(q_ok, 1024, 64) is False  # D != 128

    lay128 = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    B, T, H, R = 2, 4, 8, 8
    BTH = B * T * H
    G = torch.zeros((BTH, 128, 128), device=dev, dtype=torch.bfloat16)
    U = torch.zeros_like(G); S = torch.zeros_like(G); dS = torch.zeros_like(G)
    dU = torch.zeros_like(G); dG = torch.zeros_like(G)
    onw = torch.ones((128,), device=dev); ds = torch.ones((H,), device=dev)

    for N in (576, 1024, 1600):
        kw = torch.zeros((BTH, N, 128), device=dev, dtype=torch.bfloat16)
        vw = torch.zeros_like(kw); dqf = torch.zeros_like(kw); dkw = torch.zeros_like(kw)
        v4 = torch.zeros((B, R + T * N, H, 128), device=dev, dtype=torch.bfloat16)
        o4 = torch.zeros_like(v4)
        rstd = torch.zeros((B * T * N, H), device=dev)
        n_tiles = triton.cdiv(N, 128)
        for name, h in (
            ("k3_gu", _gdn2_gluon_gu_summary_fwd_kernel[(BTH,)](
                TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(G, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(U, [1, 128, 128], lay128),
                N_TILES=n_tiles, num_warps=4,
            )),
            ("k4_readout", _gdn2_gluon_readout_norm_fwd_kernel[(n_tiles, BTH)](
                TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(S, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
                v4, onw, ds, o4, rstd, v4.stride(0), v4.stride(1), o4.stride(0),
                R, T, N, H, eps=1e-6, SAVE_OMEM=True, num_warps=4,
            )),
            ("k5_ds_dqf", _gdn2_gluon_ds_dqf_bwd_kernel[(BTH,)](
                TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(S, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(dS, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(dqf, [1, 128, 128], lay128),
                N_TILES=n_tiles, num_warps=4,
            )),
            ("k6_dkw", _gdn2_gluon_dkw_fused_bwd_kernel[(BTH,)](
                TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(dG, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(dU, [1, 128, 128], lay128),
                TensorDescriptor.from_tensor(dkw, [1, 128, 128], lay128),
                N_TILES=n_tiles, num_warps=4,
            )),
        ):
            assert h.n_spills == 0, f"GDN2 {name} N={N} had {h.n_spills} spills!"
    torch.cuda.synchronize()


@requires_blackwell_gluon
@pytest.mark.parametrize("N", [576, 1024, 1600])
def test_gdn2_gluon_parity_and_determinism_vs_wave6(N: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(2000 + N)
    B, T, H, D, R = 2, 4, 8, 128, 8
    L = R + T * N

    # 1. Direct subkernel exactness (verifies TMA OOB zero-fill/drop & Kernel 4 bounds masks!)
    kw = torch.randn((B, T, H, N, D), device=dev, dtype=torch.bfloat16) * 0.03
    vw = torch.randn_like(kw) * 0.03
    qf = torch.randn_like(kw) * 0.03
    dom = torch.randn_like(kw) * 0.03
    S_all = torch.randn((B, T, H, D, D), device=dev, dtype=torch.bfloat16) * 0.05
    dG = torch.randn_like(S_all) * 0.05
    dU = torch.randn_like(S_all) * 0.05

    G_gl, U_gl = gdn2_gluon_gu_summary_fwd(kw, vw)
    assert (G_gl - torch.matmul(kw.transpose(-1, -2), kw)).abs().max().item() == 0.0
    assert (U_gl - torch.matmul(kw.transpose(-1, -2), vw)).abs().max().item() == 0.0

    v4 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
    onw = torch.randn((D,), device=dev) * 0.1 + 1.0
    ds = torch.randn((H,), device=dev) * 0.2 + 0.5
    sentinel = 123.5
    out_gl = torch.full((B, L, H, D), sentinel, device=dev, dtype=torch.bfloat16)
    rstd_gl, om_gl = gdn2_gluon_readout_norm_fwd(qf, S_all, v4, onw, ds, out_gl, R=R, save_omem=True)
    # Prefix tokens [:R] must stay untouched (no OOB corruption!)
    assert (out_gl[:, :R] - sentinel).abs().max().item() == 0.0
    assert om_gl is not None and (om_gl - torch.matmul(qf, S_all)).abs().max().item() == 0.0

    dS_gl, dqf_gl = gdn2_gluon_ds_dqf_bwd(qf, dom, S_all)
    assert (dS_gl - torch.matmul(qf.transpose(-1, -2), dom)).abs().max().item() == 0.0
    assert (dqf_gl - torch.matmul(dom, S_all.transpose(-1, -2))).abs().max().item() == 0.0

    BTH = B * T * H
    dkw_gl = gdn2_gluon_dkw_fused_bwd(
        kw.reshape(BTH, N, D), vw.reshape(BTH, N, D), dG.reshape(BTH, D, D), dU.reshape(BTH, D, D)
    )
    dkw_ref = (
        torch.bmm(kw.reshape(BTH, N, D).float(), dG.reshape(BTH, D, D).float())
        + torch.bmm(vw.reshape(BTH, N, D).float(), dU.reshape(BTH, D, D).float().transpose(-1, -2))
    ).to(torch.bfloat16)
    assert (dkw_gl - dkw_ref).abs().max().item() <= 0.032

    # 2. Full end-to-end autograd parity vs wave6 (_GDN2CoreFn) + 0.0 bitwise determinism!
    q0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    spi0 = F.softmax(torch.randn((B, T, N, H), device=dev), dim=2).sqrt().contiguous()
    a0 = torch.rand((B, T, H, D), device=dev) * 0.25 + 0.70
    sb0 = torch.rand((B, T, H, D), device=dev) * 0.30 + 0.10
    w0 = torch.rand((B, T, H, D), device=dev) * 0.50 + 0.50
    onw0 = torch.randn((D,), device=dev) * 0.1 + 1.0
    ds0 = torch.randn((H,), device=dev) * 0.2 + 0.5
    ang = torch.linspace(0, 3.14, T * N, device=dev)[:, None].expand(T * N, D // 2)
    cos0, sin0 = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
    dy0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
    dsf0 = torch.randn((B, H, D, D), device=dev) * 0.05
    empty_init = q0.new_empty((1,), dtype=torch.float32)

    def run(use_gluon: bool):
        ts = [t.clone().requires_grad_(True) for t in (q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0)]
        if use_gluon:
            o, sf = gdn2_gluon_core(*ts, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2, use_rope=True, rms_norm_eps=1e-6)
        else:
            o, sf = _GDN2CoreFn.apply(*ts, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, True)
        torch.autograd.backward([o, sf], [dy0, dsf0])
        return o.detach(), sf.detach(), [t.grad.detach() for t in ts]

    o_r, sf_r, gs_r = run(False)
    o_g1, sf_g1, gs_g1 = run(True)
    o_g2, sf_g2, gs_g2 = run(True)

    assert (o_g1 - o_r).abs().max().item() <= 0.032
    assert (sf_g1 - sf_r).abs().max().item() <= 1e-4
    for i, (ga, gb) in enumerate(zip(gs_g1, gs_r)):
        rel = (ga - gb).abs().max().item() / max(gb.abs().max().item(), 1e-5)
        assert rel < 2.0e-2, f"N={N} grad[{i}] rel={rel:.4e}"

    assert (o_g1 - o_g2).abs().max().item() == 0.0
    assert (sf_g1 - sf_g2).abs().max().item() == 0.0
    for ga, gb in zip(gs_g1, gs_g2):
        assert (ga - gb).abs().max().item() == 0.0


# =============================================================================
# 4. B300 GPU-0 Timings & VRAM Delta Report (All 3 Deliverables)
# =============================================================================


@requires_blackwell_gluon
def test_gen10_l5_l6_b300_benchmarks_and_vram_deltas() -> None:
    dev = torch.device("cuda")
    print("\n================ GEN 10A L5/L6 B300 GPU-0 BENCHMARKS ================")

    # 1. D3 Persistent L2 vs Baseline (with rcp.approx GELU)
    for label, (N, C, H, W, G) in (
        ("512^2 s=2", (32, 64, 256, 256, 8)),
        ("640^2 s=2", (32, 64, 320, 320, 8)),
    ):
        x = torch.randn(N, C, H, W, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        dy = torch.randn_like(x)
        w = torch.ones(C, device=dev)
        b = torch.zeros(C, device=dev)
        _, mb, rb = fgn._fused_gn_gelu_fwd_op(x, w, b, G, 1e-5, 1, 1, True)
        _, md, rd = fgn._fused_gn_gelu_l2_fwd_op(x, w, b, G, 1e-5, 1, 1, True)
        tf_b = _cuda_graph_bench_ms(lambda: fgn._fused_gn_gelu_fwd_op(x, w, b, G, 1e-5, 1, 1, True))
        tb_b = _cuda_graph_bench_ms(lambda: fgn._fused_gn_gelu_bwd_op(dy, x, w, b, mb, rb, G, 1, True, True, True, True))
        tf_d = _cuda_graph_bench_ms(lambda: fgn._fused_gn_gelu_l2_fwd_op(x, w, b, G, 1e-5, 1, 1, True))
        tb_d = _cuda_graph_bench_ms(lambda: fgn._fused_gn_gelu_l2_bwd_op(dy, x, w, b, md, rd, G, 1, True, True, True, True))
        print(
            f"  [D3 GN+GELU {label}] Base(rcp): fwd={tf_b:.3f} bwd={tb_b:.3f} tot={tf_b+tb_b:.3f}ms | "
            f"D3-L2(N_WAVE=4): fwd={tf_d:.3f} bwd={tb_d:.3f} tot={tf_d+tb_d:.3f}ms "
            f"(default_enabled={fgn.is_d3_l2_chunk_gn_enabled()})"
        )

    # 2. Fused Add+RMSNorm+NVFP4 MLP: Hybrid vs Full-Gluon(BF16) vs Full-Gluon(FP8 h_pre) + VRAM delta
    for M, tag in ((32800, "512^2 T=8"), (51232, "640^2 T=8")):
        D, N_ff = 2048, 4096
        x = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.5
        res = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.5
        nw = torch.ones((D,), device=dev, dtype=torch.float32)
        w1 = torch.randn((N_ff, D), device=dev, dtype=torch.bfloat16) * 0.04
        w2 = torch.randn((D, N_ff), device=dev, dtype=torch.bfloat16) * 0.04
        dy = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.5
        dxs = torch.randn((M, D), device=dev, dtype=torch.bfloat16) * 0.25

        def bench_and_vram(use_gf: bool, use_gb: bool, fp8_hp: bool) -> tuple[float, float]:
            xm = x.clone().requires_grad_(True)
            rm_t = res.clone().requires_grad_(True)
            nwm = nw.clone().requires_grad_(True)
            w1m = w1.clone().requires_grad_(True)
            w2m = w2.clone().requires_grad_(True)
            ring = create_nvfp4_amax_ring(dev)
            # Warmup 2 steps so amax_ring is seeded before measuring steady-state activation VRAM
            for _ in range(2):
                xm.grad = rm_t.grad = nwm.grad = w1m.grad = w2m.grad = None
                xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(
                    xm, rm_t, nwm, w1m, w2m,
                    use_gluon_fwd=use_gf, use_gluon_bwd=use_gb, save_hpre_fp8=fp8_hp, amax_ring=ring,
                )
                torch.autograd.backward([xs, y], [dxs, dy])
            torch.cuda.synchronize()
            base_mem = torch.cuda.memory_allocated(dev)
            xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(
                xm, rm_t, nwm, w1m, w2m,
                use_gluon_fwd=use_gf, use_gluon_bwd=use_gb, save_hpre_fp8=fp8_hp, amax_ring=ring,
            )
            saved_mb = (torch.cuda.memory_allocated(dev) - base_mem) / (1024.0 * 1024.0)
            torch.autograd.backward([xs, y], [dxs, dy])
            del xs, y

            def step():
                xm.grad = rm_t.grad = nwm.grad = w1m.grad = w2m.grad = None
                xs_i, y_i = fused_add_rmsnorm_nvfp4_relu2_mlp(
                    xm, rm_t, nwm, w1m, w2m,
                    use_gluon_fwd=use_gf, use_gluon_bwd=use_gb, save_hpre_fp8=fp8_hp, amax_ring=ring,
                )
                torch.autograd.backward([xs_i, y_i], [dxs, dy])

            ms = _cuda_graph_bench_ms(step, warmup=10, iters=40)
            return ms, saved_mb

        t_ref, v_ref = bench_and_vram(False, False, False)
        t_hyb, v_hyb = bench_and_vram(False, True, False)
        t_fg16, v_fg16 = bench_and_vram(True, True, False)
        t_fg8, v_fg8 = bench_and_vram(True, True, True)
        vram_saved_mb = v_fg16 - v_fg8
        print(
            f"  [NVFP4 FusedMLP {tag}] Ref={t_ref:.3f}ms ({v_ref:.1f}MB) | "
            f"Hyb={t_hyb:.3f}ms ({t_ref/t_hyb:.2f}x) | "
            f"Full-BF16={t_fg16:.3f}ms ({v_fg16:.1f}MB) | "
            f"Full-FP8={t_fg8:.3f}ms ({t_ref/t_fg8:.2f}x, {v_fg8:.1f}MB, -{vram_saved_mb:.1f}MB/blk = -{vram_saved_mb*7/1024:.2f}GiB/7blks)"
        )
        assert vram_saved_mb > 100.0, f"Expected >100 MB/blk VRAM savings from save_hpre_fp8, got {vram_saved_mb:.1f} MB"
        assert t_fg8 < t_ref, f"Full-Gluon FP8 ({t_fg8:.3f}ms) should beat Ref ({t_ref:.3f}ms)!"

    # 3. GDN2 Gluon vs wave6 at 384^2 (N=576), 512^2 (N=1024), 640^2 (N=1600)
    B, T, H, D, R = 4, 8, 16, 128, 8
    for N, tag in ((576, "384^2 N=576"), (1024, "512^2 N=1024"), (1600, "640^2 N=1600")):
        L = R + T * N
        q0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn_like(q0)
        v0 = torch.randn_like(q0)
        spi0 = F.softmax(torch.randn((B, T, N, H), device=dev), dim=2).sqrt().contiguous()
        a0 = torch.rand((B, T, H, D), device=dev) * 0.25 + 0.70
        sb0 = torch.rand((B, T, H, D), device=dev) * 0.30 + 0.10
        w0 = torch.rand((B, T, H, D), device=dev) * 0.50 + 0.50
        onw0 = torch.ones((D,), device=dev)
        ds0 = torch.ones((H,), device=dev) * 0.5
        ang = torch.linspace(0, 3.14, T * N, device=dev)[:, None].expand(T * N, D // 2)
        cos0, sin0 = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
        dy0 = torch.randn_like(q0)
        empty_init = q0.new_empty((1,), dtype=torch.float32)

        def bench_gdn2(use_gl: bool) -> tuple[float, float]:
            ts = [t.clone().requires_grad_(True) for t in (q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0)]

            def step_tr():
                for t_i in ts:
                    t_i.grad = None
                if use_gl:
                    o, _ = gdn2_gluon_core(*ts, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2)
                else:
                    o, _ = _GDN2CoreFn.apply(*ts, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, True)
                o.backward(dy0)

            t_tr = _cuda_graph_bench_ms(step_tr, warmup=10, iters=40)
            with torch.no_grad():
                if use_gl:
                    t_ev = _cuda_graph_bench_ms(
                        lambda: gdn2_gluon_core(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2),
                        warmup=10, iters=40,
                    )
                else:
                    t_ev = _cuda_graph_bench_ms(
                        lambda: _GDN2CoreFn.apply(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, False),
                        warmup=10, iters=40,
                    )
            return t_tr, t_ev

        t_tr_w6, t_ev_w6 = bench_gdn2(False)
        t_tr_gl, t_ev_gl = bench_gdn2(True)
        print(
            f"  [GDN2 {tag:12s}] Eval: {t_ev_w6:.3f}->{t_ev_gl:.3f}ms ({t_ev_w6/t_ev_gl:.2f}x) | "
            f"Train: wave6={t_tr_w6:.3f}->{t_tr_gl:.3f}ms ({t_tr_w6/t_tr_gl:.2f}x)"
        )
        assert t_ev_gl < t_ev_w6, f"GDN2 Gluon eval ({t_ev_gl:.3f}ms) should beat wave6 ({t_ev_w6:.3f}ms) at N={N}!"
        assert t_tr_gl < t_tr_w6, f"GDN2 Gluon train ({t_tr_gl:.3f}ms) should beat wave6 ({t_tr_w6:.3f}ms) at N={N}!"
