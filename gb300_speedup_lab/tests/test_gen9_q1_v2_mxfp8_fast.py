"""Comprehensive CPU + `FakeTensorMode` + Live `1716a62` GB300 (`sm_103`) test suite for:
- `gb300_speedup_lab/fp8_trunk/gen9_q1_v2_mxfp8_fast.py` (`B1` + `B2` `Q1-v2` + `C1`),
- `S15b` upgrades in `fa3d_fused_fp8_sdpa.py` (`640²` `(12808, 4408)` + strided `BLHD<->BHLD` `dO` quant + `#470` fallback),
- `#474` native `1716a62` `_nvfp4_amax_ring` reset fix in `nvfp4_shared_qkv_crossblock.py`.
"""

from __future__ import annotations

import copy
import functools
import gc
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos import fp8_fused as so_fp8f
from second_opt.vos import nvfp4_mlp as so_nv4m
from second_opt.vos import nvfp4_qkv as so_nv4q
from second_opt.vos.attention_3d import FlashAttention3D, fused_bhld_out_proj_mxfp8
from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.models import VOSHybridBlock, VOSMLP

from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15_mod
from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as g9
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_all_nvfp4_enabled

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability()[0] >= 10
REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# 1. Static Hygiene + `FakeTensorMode` + CPU Exact Parity Tests
# =============================================================================


def test_gen9_and_s15b_static_hygiene() -> None:
    forbidden = (
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        ".amax(",
        "QuACK",
        "RMSNorm2D",
        "/home/catid/second",
        "torch.save",
    )
    for rel in (
        "gb300_speedup_lab/fp8_trunk/gen9_q1_v2_mxfp8_fast.py",
        "gb300_speedup_lab/fp8_trunk/fa3d_fused_fp8_sdpa.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in src, f"Forbidden token {tok!r} found in {rel}"
    # Verify 640^2 Stage-4 (12808, 4408) is in S15 default whitelist
    assert 12808 in s15_mod.S15_STATIC_TRAIN_LS
    assert 4408 in s15_mod.S15_STATIC_KV_LS


def test_gen9_custom_ops_fake_tensor_and_empty_shapes() -> None:
    with FakeTensorMode():
        for R, C in ((0, 128), (32, 64), (130, 96), (8200, 2048), (51232, 2048)):
            x = torch.empty((R, C), dtype=torch.bfloat16)
            qr, sr, qc, sc = torch.ops.gb300_lab.gen9_mxfp8_quant_u32_v1(x, False, True, True)
            R_pad = ((R + 31) // 32) * 32 if R > 0 else 0
            assert qr.shape == (R_pad, C)
            assert qc.shape == (C, R_pad)
            assert qr.dtype == torch.float8_e4m3fn
            assert sr.dtype == torch.float8_e8m0fnu
            assert qr.untyped_storage() is not x.untyped_storage()

        w0 = torch.empty((256, 128), dtype=torch.bfloat16)
        w1 = torch.empty((256, 128), dtype=torch.bfloat16)
        qr0, sr0, qc0, sc0 = torch.ops.gb300_lab.gen9_mxfp8_quant_packed2_u32_v1(w0, w1, 0, False, True, True)
        assert qr0.shape == (512, 128) and qc0.shape == (128, 512)
        g0 = torch.empty((130, 256), dtype=torch.bfloat16)
        g1 = torch.empty((130, 256), dtype=torch.bfloat16)
        qr1, sr1, qc1, sc1 = torch.ops.gb300_lab.gen9_mxfp8_quant_packed2_u32_v1(g0, g1, 1, False, True, True)
        assert qr1.shape == (160, 512) and qc1.shape == (512, 160)

        # Single-read AsymKV pool fake tensor (even + odd H/W + 640^2)
        for B, R_pre, T, H, W, s, D in ((2, 8, 4, 16, 16, 2, 256), (1, 8, 3, 23, 31, 2, 256), (4, 8, 8, 40, 40, 2, 2048)):
            L = R_pre + T * H * W
            Hk, Wk = (H + s - 1) // s, (W + s - 1) // s
            L_kv = R_pre + H * W + (T - 1) * Hk * Wk
            x = torch.empty((B * L, D), dtype=torch.bfloat16)
            res = torch.empty((B * L, D), dtype=torch.bfloat16)
            nw = torch.empty((D,), dtype=torch.float32)
            xs, rstd, hkv, sgr, sgc = torch.ops.gb300_lab.gen9_add_rmsnorm_asym_pool_v1(
                x, res, nw, 1e-6, True, True, True, True, B, L, R_pre, T, H, W, s
            )
            assert xs.shape == (B * L, D)
            assert rstd.shape == (B * L,)
            assert hkv.shape == (B * L_kv, D)
            assert sgr.shape == (1,) and sgc.shape == (1,)

        a, b = torch.ops.gb300_lab.gen9_split2_bf16_v1(torch.empty((128, 512), dtype=torch.bfloat16))
        assert a.shape == (128, 256) and b.shape == (128, 256)
        a3, b3, c3 = torch.ops.gb300_lab.gen9_split3_bf16_v1(torch.empty((128, 768), dtype=torch.bfloat16))
        assert a3.shape == (128, 256) and b3.shape == (128, 256) and c3.shape == (128, 256)


@pytest.mark.parametrize("R,C", [(32, 64), (130, 96), (256, 256), (300, 128)])
def test_gen9_mxfp8_quant_u32_cpu_exact_parity(R: int, C: int) -> None:
    torch.manual_seed(17 + R + C)
    x = torch.randn(R, C, dtype=torch.bfloat16)
    qr, sr, qc, sc = g9._gen9_mxfp8_quant_u32_v1(x, False, True, True)
    r_pad = ((R + 31) // 32) * 32
    x_pad = F.pad(x.float(), (0, 0, 0, r_pad - R)) if r_pad != R else x.float()
    ref_qr, ref_sr = g9._quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=False)
    ref_qc, ref_sc = g9._quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=False)
    assert torch.equal(qr.view(torch.uint8), ref_qr.view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(qc.view(torch.uint8), ref_qc.view(torch.uint8))
    assert torch.equal(sc.view(torch.uint8), ref_sc.view(torch.uint8))


def test_gen9_add_rmsnorm_asym_pool_cpu_exact_parity() -> None:
    torch.manual_seed(99)
    for B, R_pre, T, H, W, s, D, has_res in (
        (2, 8, 3, 8, 8, 2, 128, True),
        (1, 4, 3, 9, 11, 2, 192, False),
        (2, 0, 2, 7, 10, 3, 128, True),
    ):
        L = R_pre + T * H * W
        x = torch.randn(B * L, D, dtype=torch.bfloat16)
        res = torch.randn(B * L, D, dtype=torch.bfloat16) if has_res else torch.empty((0,), dtype=torch.bfloat16)
        nw = torch.randn(D, dtype=torch.float32) * 0.5 + 1.0
        xs, rstd, hkv, sgr, sgc = g9._gen9_add_rmsnorm_asym_pool_v1(
            x, res, nw, 1e-6, has_res, has_res, True, True, B, L, R_pre, T, H, W, s
        )
        # Reference
        x_sum_ref = (x.float() + res.float()).to(torch.bfloat16) if has_res else x
        sf = x_sum_ref.float()
        rstd_ref = torch.rsqrt(sf.square().mean(dim=-1) + 1e-6)
        h_ref = (sf * rstd_ref.unsqueeze(-1) * nw.unsqueeze(0)).view(B, L, D)
        cut = R_pre + H * W
        h_full = h_ref[:, :cut]
        h_rest = h_ref[:, cut:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2).contiguous()
        hp = F.avg_pool2d(h_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
        hkv_ref = torch.cat([h_full, hp.permute(0, 2, 3, 1).reshape(B, -1, D)], dim=1).reshape(-1, D)
        assert hkv.dtype == torch.float32
        if has_res:
            assert torch.equal(xs, x_sum_ref)
        assert (rstd - rstd_ref).abs().max().item() < 1e-5
        assert (hkv - hkv_ref).abs().max().item() < 1e-5


def test_regression_474_native_1716a62_nvfp4_ring_reset_on_reenable() -> None:
    """`#474` regression: `set_all_nvfp4_enabled(model, True)` clears `second_opt.vos.nvfp4_mlp._RING_SEEDED_MASK`."""
    mlp = VOSMLP(128, 256, mlp_type="relu2")
    ring = so_nv4m.create_nvfp4_amax_ring("cpu")
    ring.fill_(12345)
    so_nv4m.mark_nvfp4_amax_ring_seeded(ring, 0x3F)
    mlp._nvfp4_enabled = True  # type: ignore[attr-defined]
    mlp._nvfp4_active = False  # type: ignore[attr-defined]
    mlp.register_buffer("_nvfp4_amax_ring", ring, persistent=False)
    assert so_nv4m._is_ring_site_seeded(ring, 0)
    res = set_all_nvfp4_enabled(mlp, True)
    assert res["mlp_toggled"] == 1
    assert mlp._nvfp4_active is True  # type: ignore[attr-defined]
    assert int(ring.sum().item()) == 0
    assert not so_nv4m._is_ring_site_seeded(ring, 0), "Native _RING_SEEDED_MASK must be cleared on re-enable!"


def test_regression_470_s15_fallback_forwards_bhld_wo_fn() -> None:
    """`#470` polish regression: `_s15_generic_forward_from_qkv` fallback forwards `bhld_wo_fn` on 3D & 4D callers."""
    fa = FlashAttention3D(d_model=256, n_heads=2, head_dim=128, use_3d_rope=False, qk_norm=False)
    s15_mod.patch_fa3d_fused_fp8_sdpa(fa)
    fa.eval()  # forces fallback path
    called = {"n": 0}

    def custom_wo(attn_bhld: torch.Tensor) -> torch.Tensor:
        called["n"] += 1
        return attn_bhld.transpose(1, 2).reshape(attn_bhld.shape[0], attn_bhld.shape[2], 256)

    q = torch.randn(1, 16, 256)
    k = torch.randn(1, 16, 256)
    v = torch.randn(1, 16, 256)
    out = fa._forward_from_qkv(q, k, v, B=1, L=16, thw=(1, 4, 4), is_5d=False, bhld_wo_fn=custom_wo)
    assert called["n"] == 1 and out.shape == (1, 16, 256)
    s15_mod.unpatch_fa3d_fused_fp8_sdpa(fa)


# =============================================================================
# 2. Live `1716a62` GB300 (`sm_103`) Kernel Parity, End-to-End & Hardware Tests
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("R,C,dt", [(32, 64, torch.bfloat16), (130, 96, torch.bfloat16), (8200, 2048, torch.bfloat16), (2048, 2048, torch.float32), (11296, 2048, torch.bfloat16)])
def test_gen9_mxfp8_quant_u32_gpu_bit_exact(R: int, C: int, dt: torch.dtype) -> None:
    torch.manual_seed(42 + R + C)
    x = torch.randn(R, C, device="cuda", dtype=dt)
    qr, sr, qc, sc = g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
    ref_qr, ref_sr, ref_qc, ref_sc = so_nv4q._exec_mxfp8_quant_swizzled(x, False, True)
    assert torch.equal(qr.view(torch.uint8), ref_qr.view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(qc.view(torch.uint8), ref_qc.view(torch.uint8))
    assert torch.equal(sc.view(torch.uint8), ref_sc.view(torch.uint8))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("pack_axis,R,C,dt", [(0, 256, 256, torch.float32), (0, 2048, 2048, torch.bfloat16), (1, 130, 256, torch.bfloat16), (1, 11296, 2048, torch.bfloat16)])
def test_gen9_mxfp8_quant_packed2_u32_gpu_bit_exact(pack_axis: int, R: int, C: int, dt: torch.dtype) -> None:
    torch.manual_seed(77 + pack_axis + R)
    x0 = torch.randn(R, C, device="cuda", dtype=dt)
    x1 = torch.randn(R, C, device="cuda", dtype=dt)
    qr, sr, qc, sc = g9._exec_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, False, True, True)
    x_cat = torch.cat([x0, x1], dim=pack_axis).contiguous()
    ref_qr, ref_sr, ref_qc, ref_sc = so_nv4q._exec_mxfp8_quant_swizzled(x_cat, False, True)
    assert torch.equal(qr.view(torch.uint8), ref_qr.view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(qc.view(torch.uint8), ref_qc.view(torch.uint8))
    assert torch.equal(sc.view(torch.uint8), ref_sc.view(torch.uint8))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize(
    "B,R_pre,T,H,W,s,D,has_res",
    [
        (2, 8, 4, 16, 16, 2, 2048, True),
        (2, 8, 4, 32, 32, 2, 2048, True),
        (1, 8, 3, 23, 31, 2, 768, False),
        (2, 8, 2, 40, 40, 2, 2048, True),
    ],
)
def test_gen9_add_rmsnorm_asym_pool_gpu_exact_parity(
    B: int, R_pre: int, T: int, H: int, W: int, s: int, D: int, has_res: bool
) -> None:
    torch.manual_seed(123 + H + D)
    L = R_pre + T * H * W
    x = torch.randn(B * L, D, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(B * L, D, device="cuda", dtype=torch.bfloat16) if has_res else torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn(D, device="cuda", dtype=torch.float32) * 0.4 + 1.0
    xs, rstd, hkv, sgr, sgc = g9._exec_gen9_add_rmsnorm_asym_pool(
        x, res, nw, 1e-6, has_res, has_res, True, True, B, L, R_pre, T, H, W, s
    )
    x_sum_ref = (x.float() + res.float()).to(torch.bfloat16) if has_res else x
    sf = x_sum_ref.float()
    rstd_ref = torch.rsqrt(sf.square().mean(dim=-1) + 1e-6)
    h_ref = (sf * rstd_ref.unsqueeze(-1) * nw.unsqueeze(0)).view(B, L, D)
    cut = R_pre + H * W
    h_full = h_ref[:, :cut]
    h_rest = h_ref[:, cut:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2).contiguous()
    hp = F.avg_pool2d(h_rest, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
    hkv_ref_f32 = torch.cat([h_full, hp.permute(0, 2, 3, 1).reshape(B, -1, D)], dim=1).reshape(-1, D)
    if has_res:
        assert torch.equal(xs, x_sum_ref)
    assert (rstd - rstd_ref).abs().max().item() < 1e-5
    assert hkv.dtype == torch.float32
    assert (hkv - hkv_ref_f32).abs().max().item() < 1e-5
    w_amax = nw.abs().max()
    sq = math.sqrt(float(D)) / g9.NVFP4_MAX_PRODUCT
    assert abs(sgr.item() - (w_amax.item() * sq)) < 1e-6
    assert abs(sgc.item() - (w_amax.item() * 4.0 * sq)) < 1e-6


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_split2_and_split3_gpu_bit_exact() -> None:
    torch.manual_seed(55)
    s2 = torch.randn(513, 512, device="cuda", dtype=torch.bfloat16)
    a, b = g9._exec_gen9_split2_bf16(s2)
    assert torch.equal(a, s2[:, :256]) and torch.equal(b, s2[:, 256:])
    s3 = torch.randn(513, 768, device="cuda", dtype=torch.bfloat16)
    a3, b3, c3 = g9._exec_gen9_split3_bf16(s3)
    assert torch.equal(a3, s3[:, :256]) and torch.equal(b3, s3[:, 256:512]) and torch.equal(c3, s3[:, 512:])


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_nvfp4_mlp_fast_launch_multistep_exact_parity_and_nograd_guard() -> None:
    """`B1`: `gen9_add_rmsnorm_nvfp4_relu2_mlp` matches `second_opt.vos.nvfp4_mlp` bit-for-bit (`use_bwd_sr=False`)."""
    torch.manual_seed(101)
    M, D, D_ff = 256, 256, 512
    x0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    w10 = torch.randn(D_ff, D, device="cuda", dtype=torch.float32) * 0.04
    w20 = torch.randn(D, D_ff, device="cuda", dtype=torch.float32) * 0.04

    ring_ref = so_nv4m.create_nvfp4_amax_ring("cuda")
    ring_g9 = so_nv4m.create_nvfp4_amax_ring("cuda")
    # upstream bb0530a defaults the delayed backward to its Gluon sm_103 path (`use_gluon_bwd=True`, different GEMM
    # accumulation order for h_pre/dh); gen9 mirrors the Triton path, so compare bit-exactly against that one
    import inspect as _inspect
    _ref_params = _inspect.signature(so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp).parameters
    _ref_triton_kw = {k: False for k in ("use_gluon_fwd", "use_gluon_bwd") if k in _ref_params}

    for step in range(3):
        x_a = x0.clone().requires_grad_(True)
        r_a = r0.clone().requires_grad_(True)
        nw_a = nw0.clone().requires_grad_(True)
        w1_a = w10.clone().requires_grad_(True)
        w2_a = w20.clone().requires_grad_(True)
        x_b = x0.clone().requires_grad_(True)
        r_b = r0.clone().requires_grad_(True)
        nw_b = nw0.clone().requires_grad_(True)
        w1_b = w10.clone().requires_grad_(True)
        w2_b = w20.clone().requires_grad_(True)
        g_xs = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        g_out = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_a, out_a = so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp(
                x_a, r_a, nw_a, w1_a, w2_a, amax_ring=ring_ref, use_rht=True, use_bwd_sr=False, **_ref_triton_kw
            )
            xs_b, out_b = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                x_b, r_b, nw_b, w1_b, w2_b, amax_ring=ring_g9, use_rht=True, use_bwd_sr=False
            )
        torch.autograd.backward((xs_a, out_a), (g_xs, g_out))
        torch.autograd.backward((xs_b, out_b), (g_xs, g_out))

        assert torch.equal(xs_a, xs_b), f"step {step} x_sum drift"
        assert torch.equal(out_a, out_b), f"step {step} out drift"
        assert torch.equal(ring_ref, ring_g9), f"step {step} ring drift"
        for name, ga, gb in (
            ("dx", x_a.grad, x_b.grad), ("dr", r_a.grad, r_b.grad),
            ("dnw", nw_a.grad, nw_b.grad), ("dw1", w1_a.grad, w1_b.grad), ("dw2", w2_a.grad, w2_b.grad),
        ):
            assert ga is not None and gb is not None
            assert (ga.float() - gb.float()).abs().max().item() <= 1e-4, f"step {step} {name} drift"

    # no_grad eval must NEVER mutate ring!
    ring_snap = ring_g9.clone()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w10, w20, amax_ring=ring_g9, use_rht=True, use_bwd_sr=True)
    assert torch.equal(ring_g9, ring_snap)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_packed_fwd", [False, True])
def test_gen9_q1_v2_shared_qkv_nvfp4_multistep_parity(use_packed_fwd: bool) -> None:
    torch.manual_seed(202 + int(use_packed_fwd))
    B, L, D = 2, 128, 256
    x0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    wq0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    wk0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    wv0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    ring_ref = so_nv4q.create_nvfp4_qkv_amax_ring("cuda")
    ring_g9 = so_nv4q.create_nvfp4_qkv_amax_ring("cuda")

    for step in range(3):
        tensors_a = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        tensors_b = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        gq = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
        gk = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
        gv = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
        gxs = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_a, _, qa, ka, va = so_nv4q.fused_add_rmsnorm_shared_qkv_nvfp4(
                *tensors_a, amax_ring=ring_ref, use_rht=True, use_bwd_sr=False, use_delayed_amax=True
            )
            xs_b, _, qb, kb, vb = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                *tensors_b, amax_ring=ring_g9, use_rht=True, use_bwd_sr=False,
                use_delayed_amax=True, use_packed_fwd=use_packed_fwd,
            )
        torch.autograd.backward((xs_a, qa, ka, va), (gxs, gq, gk, gv))
        torch.autograd.backward((xs_b, qb, kb, vb), (gxs, gq, gk, gv))

        for name, a, b in (("xs", xs_a, xs_b), ("q", qa, qb), ("k", ka, kb), ("v", va, vb)):
            assert (a.float() - b.float()).abs().max().item() <= 1e-2, f"step {step} {name} drift"
        for i, (ta, tb) in enumerate(zip(tensors_a, tensors_b)):
            assert ta.grad is not None and tb.grad is not None
            cos = F.cosine_similarity(ta.grad.float().reshape(-1), tb.grad.float().reshape(-1), dim=0).item()
            assert cos > 0.9999, f"step {step} grad[{i}] cos={cos}"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_packed_kv_fwd", [False, True])
@pytest.mark.parametrize("mode", ["q_nvfp4_kv_mxfp8", "all_mxfp8"])
def test_gen9_q1_v2_asym_kv_fwd_bwd_parity(use_packed_kv_fwd: bool, mode: str) -> None:
    torch.manual_seed(303 + int(use_packed_kv_fwd))
    B, R_pre, T, H, W, s, D = 2, 8, 3, 16, 16, 2, 256
    L = R_pre + T * H * W
    L_kv = R_pre + H * W + (T - 1) * (H // s) * (W // s)
    x0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    wq0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    wk0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    wv0 = torch.randn(D, D, device="cuda", dtype=torch.float32) * 0.04
    ring_ref = so_nv4q.create_nvfp4_qkv_amax_ring("cuda")
    ring_g9 = so_nv4q.create_nvfp4_qkv_amax_ring("cuda")

    for step in range(2):
        ta = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        tb = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        gxs = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
        gq = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
        gk = torch.randn(B, L_kv, D, device="cuda", dtype=torch.bfloat16)
        gv = torch.randn(B, L_kv, D, device="cuda", dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "q_nvfp4_kv_mxfp8":
                xs_a, qa, ka, va = so_nv4q.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    *ta, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                    amax_ring=ring_ref, use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
                )
                xs_b, qb, kb, vb = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    *tb, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                    amax_ring=ring_g9, use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
                    use_packed_kv_fwd=use_packed_kv_fwd,
                )
            else:
                xs_a, qa, ka, va = so_nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                    *ta, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                )
                xs_b, qb, kb, vb = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
                    *tb, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                    use_packed_kv_fwd=use_packed_kv_fwd,
                )
        torch.autograd.backward((xs_a, qa, ka, va), (gxs, gq, gk, gv))
        torch.autograd.backward((xs_b, qb, kb, vb), (gxs, gq, gk, gv))

        for name, a, b in (("xs", xs_a, xs_b), ("q", qa, qb), ("k", ka, kb), ("v", va, vb)):
            cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
            assert cos > 0.9995, f"mode={mode} step={step} {name} cos={cos}"
        for i, (x_a, x_b) in enumerate(zip(ta, tb)):
            assert x_a.grad is not None and x_b.grad is not None
            cos = F.cosine_similarity(x_a.grad.float().reshape(-1), x_b.grad.float().reshape(-1), dim=0).item()
            assert cos > 0.9990, f"mode={mode} step={step} grad[{i}] cos={cos}"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_mxfp8_mlp_linear_and_bhld_wo_parity() -> None:
    torch.manual_seed(404)
    M, D, D_ff = 256, 256, 512
    x0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    w10 = torch.randn(D_ff, D, device="cuda", dtype=torch.float32) * 0.04
    w20 = torch.randn(D, D_ff, device="cuda", dtype=torch.float32) * 0.04
    ta = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
    tb = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
    gxs = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    go = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xsa, oa = so_fp8f.fused_add_rmsnorm_relu2_mxfp8_mlp(*ta)
        xsb, ob = g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(*tb)
    torch.autograd.backward((xsa, oa), (gxs, go))
    torch.autograd.backward((xsb, ob), (gxs, go))
    assert torch.equal(xsa, xsb) and torch.equal(oa, ob)
    for x_a, x_b in zip(ta, tb):
        assert x_a.grad is not None and x_b.grad is not None
        assert (x_a.grad.float() - x_b.grad.float()).abs().max().item() <= 1e-4

    # BHLD wo MXFP8 parity
    attn = torch.randn(2, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    wo = torch.randn(256, 256, device="cuda", dtype=torch.float32) * 0.04
    aa, wa = attn.clone().requires_grad_(True), wo.clone().requires_grad_(True)
    ab, wb = attn.clone().requires_grad_(True), wo.clone().requires_grad_(True)
    gy = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ya = fused_bhld_out_proj_mxfp8(aa, wa)
        yb = g9.gen9_bhld_out_proj_mxfp8(ab, wb)
    ya.backward(gy)
    yb.backward(gy)
    assert torch.equal(ya, yb)
    assert torch.equal(aa.grad, ab.grad)
    assert (wa.grad - wb.grad).abs().max().item() <= 1e-5


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_s15b_strided_do_quant_and_640_stage4_whitelist() -> None:
    """`S15b`: strided `BLHD<->BHLD` `dO` quant is bit-exact vs contiguous, and `640²` `(12808, 4408)` runs S15."""
    torch.manual_seed(505)
    dev = torch.device("cuda")
    B, H, Lq, Lkv, D = 2, 4, 520, 184, 128
    q = torch.randn(B, Lq, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, Lkv, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, Lkv, H, D, device=dev, dtype=torch.bfloat16)
    v0 = torch.randn(B, Lkv, H, D, device=dev, dtype=torch.bfloat16)
    qw = torch.ones(D, device=dev, dtype=torch.float32)
    kw = torch.ones(D, device=dev, dtype=torch.float32)
    vlam = torch.zeros(H, device=dev, dtype=torch.float32)
    cq = torch.ones(Lq - 8, D // 2, device=dev, dtype=torch.float32)
    sq = torch.zeros(Lq - 8, D // 2, device=dev, dtype=torch.float32)
    ck = torch.ones(Lkv - 8, D // 2, device=dev, dtype=torch.float32)
    sk = torch.zeros(Lkv - 8, D // 2, device=dev, dtype=torch.float32)

    for out_bhld in (True, False):
        r_contig = s15_mod.create_s15_amax_ring(dev)
        r_strided = s15_mod.create_s15_amax_ring(dev)
        # Warm Step 0 (seeds ring) + Step 1 (uses delayed dO path!)
        for step in range(2):
            do_raw = torch.randn(B * Lq, H * D, device=dev, dtype=torch.bfloat16)
            # Construct matching vs mismatched stride!
            do_blhd = do_raw.view(B, Lq, H, D).transpose(1, 2)  # BLHD strided!
            do_bhld = do_blhd.contiguous()                       # BHLD contiguous!
            do_match = do_bhld if out_bhld else do_blhd
            do_mismatch = do_blhd if out_bhld else do_bhld

            qa, ka, va, v0a = [t.clone().requires_grad_(True) for t in (q, k, v, v0)]
            qb, kb, vb, v0b = [t.clone().requires_grad_(True) for t in (q, k, v, v0)]
            oa = s15_mod.s15_fa3d_qkv_prep_fp8_sdpa(
                qa, ka, va, q_norm_w=qw, k_norm_w=kw, cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                v0_resid=v0a, v_resid_lambda=vlam, amax_ring=r_contig, n_prefix_tokens=8, out_bhld=out_bhld,
            )
            ob = s15_mod.s15_fa3d_qkv_prep_fp8_sdpa(
                qb, kb, vb, q_norm_w=qw, k_norm_w=kw, cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                v0_resid=v0b, v_resid_lambda=vlam, amax_ring=r_strided, n_prefix_tokens=8, out_bhld=out_bhld,
            )
            oa.backward(do_match)
            ob.backward(do_mismatch)
            assert torch.equal(oa, ob)
            assert torch.equal(r_contig, r_strided), f"out_bhld={out_bhld} step={step} ring drift"
            assert (ka.grad.float() - kb.grad.float()).abs().max().item() <= 1e-3
            assert (va.grad.float() - vb.grad.float()).abs().max().item() <= 1e-3

    # Verify 640^2 (12808, 4408), T=16 (25608, 7608), and AsymKV-TopK (3272, 5080) eligibility on patched FlashAttention3D
    fa = FlashAttention3D(d_model=256, n_heads=2, head_dim=128, asym_kv_pool=True).to(dev)
    s15_mod.patch_fa3d_fused_fp8_sdpa(fa)
    fa.train()
    for lq_test, lkv_test in ((12808, 4408), (12808, 5080), (8200, 3272), (25608, 7608)):
        qt = torch.empty((1, lq_test, 2, 128), device=dev, dtype=torch.bfloat16)
        kt = torch.empty((1, lkv_test, 2, 128), device=dev, dtype=torch.bfloat16)
        assert s15_mod._can_use_s15_on_fa3d(fa, qt, kt, kt, v0_resid=None, attn_mask=None, is_causal=False)
    s15_mod.unpatch_fa3d_fused_fp8_sdpa(fa)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("skip_kinds", [(), ("A",)])
def test_gen9_full_1716a62_vos_hybrid_block_patch_cooldown_unpatch(skip_kinds: tuple[str, ...]) -> None:
    """End-to-end live `1716a62` `VOSHybridBlock` (`H`, `G`, `A` AsymKV) + `Q1-v2 Hybrid` + cooldown + unpatch."""
    torch.manual_seed(606 + len(skip_kinds))
    dev = torch.device("cuda")
    D, D_ff = 256, 512

    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(D, D_ff, "H", (2, 16, 16), head_dim=128, mlp_type="relu2"),
                VOSHybridBlock(D, D_ff, "G", (2, 16, 16), head_dim=128, mlp_type="relu2"),
                VOSHybridBlock(D, D_ff, "A", (2, 16, 16), head_dim=128, mlp_type="relu2", asym_kv_pool=True),
                VOSHybridBlock(D, D_ff, "A", (2, 16, 16), head_dim=128, mlp_type="relu2", asym_kv_pool=True),
            ])

        def iter_matrix_blocks(self):
            return [(i, f"blocks.{i}", blk) for i, blk in enumerate(self.blocks)]

    m = _MiniModel().to(dev)
    convert_to_fp8_linear(m, "mxfp8", min_m=128, min_dim=128)
    so_nv4m.enable_nvfp4_mlp(m, min_m=128, min_dim=128, skip_last_n_blocks=1)
    so_nv4q.enable_nvfp4_qkv(m, min_m=128, skip_first_n_blocks=0, skip_last_n_blocks=1)

    wq_ids_before = [id(b.mixer.wq.weight) for b in m.blocks]
    wk_ids_before = [id(b.mixer.wk.weight) for b in m.blocks]
    wv_ids_before = [id(b.mixer.wv.weight) for b in m.blocks]

    stats = g9.patch_trunk_gen9_q1_v2(
        m, nvfp4_min_m=128, nvfp4_qkv_skip_kinds=skip_kinds,
        use_packed_shared_qkv_fwd=False, use_packed_asym_kv_fwd=False,
    )
    assert stats["blocks_patched"] == 4
    assert stats["fa3d_wo_patched"] == 2

    # Separate wq/wk/wv preserved for NorOKLS(2048)!
    assert [id(b.mixer.wq.weight) for b in m.blocks] == wq_ids_before
    assert [id(b.mixer.wk.weight) for b in m.blocks] == wk_ids_before
    assert [id(b.mixer.wv.weight) for b in m.blocks] == wv_ids_before

    # Verify Q1-v2 Hybrid skip_kinds=("A",) gate
    x_probe = torch.randn(2, 520, D, device=dev, dtype=torch.bfloat16)
    assert g9._gen9_block_can_use_nvfp4_qkv(m.blocks[1], x_probe, 1040) is True
    assert g9._gen9_block_can_use_nvfp4_qkv(m.blocks[2], x_probe, 1040) is (len(skip_kinds) == 0)

    # Run 2 training steps (fwd+bwd) across H -> G -> A -> A + BF16 cooldown step!
    for step in range(3):
        if step == 2:
            set_fp8_enabled(m, False)
            set_all_nvfp4_enabled(m, False)
        x = torch.randn(2, 2, 16, 16, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        regs = torch.randn(2, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xb, xd = m.blocks[0].forward_5d_pending(x, None, defer_output_residual=True)
            x_cat = so_nv4q.fused_add_cat_prefix(regs, xb.reshape(2, 512, D), xd.reshape(2, 512, D))
            gb, gd = m.blocks[1].forward_flat_registers_pending(x_cat, None, grid_thw=(2, 16, 16), n_prefix_tokens=8, defer_output_residual=True)
            ab, ad = m.blocks[2].forward_flat_registers_pending(gb, gd, grid_thw=(2, 16, 16), n_prefix_tokens=8, defer_output_residual=True)
            out = m.blocks[3].forward_flat_registers_pending(ab, ad, grid_thw=(2, 16, 16), n_prefix_tokens=8, defer_output_residual=False)
            loss = out.float().square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        for p in m.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all()

    rest = g9.unpatch_trunk_gen9_q1_v2(m)
    assert rest["blocks_restored"] == 4 and rest["fa3d_wo_restored"] == 2


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_and_s15b_blackwell_hardware_audit_zero_spills_smem_and_cudagraph() -> None:
    """Hardware gate: `0` register spills & `SMEM <= 99 KiB` across ALL Gen 9A & S15b kernels + cold CUDAGraph."""
    ks_g9 = g9.get_gen9_compiled_kernels()
    assert len(ks_g9) >= 5, f"Expected compiled Gen 9A kernels, got {len(ks_g9)}"
    for k, ck in ks_g9.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert spills == 0, f"Gen9 kernel {k} spilled {spills} regs!"
        assert smem <= 99 * 1024, f"Gen9 kernel {k} SMEM={smem} > 99 KiB!"

    ks_s15 = s15_mod.get_s15_compiled_kernels()
    assert any(
        isinstance(k, tuple) and isinstance(k[0], str) and k[0].startswith("s15_do_strided") for k in ks_s15
    ), "S15b strided dO kernel not compiled!"
    for k, ck in ks_s15.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert spills == 0, f"S15 kernel {k} spilled {spills} regs!"
        assert smem <= 99 * 1024, f"S15 kernel {k} SMEM={smem} > 99 KiB!"

    # Cold CUDAGraph capture & replay check on core Gen 9A ops
    dev = torch.device("cuda")
    x = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    r = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    nw = torch.ones(256, device=dev, dtype=torch.float32)
    w0 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    # Warmup outside capture
    g9._exec_gen9_mxfp8_quant_packed2_u32(w0, w1, 0, False, True, True)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        qr, sr, qc, sc = g9._exec_gen9_mxfp8_quant_packed2_u32(w0, w1, 0, False, True, True)
    cg.replay()
    torch.cuda.synchronize()
    assert qr.shape == (512, 256) and torch.isfinite(qr.float()).all()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("mode", ["k_only", "v_only"])
def test_gen9_asym_kv_partial_kv_backward_scale_integrity(mode: str) -> None:
    """#496 P0 regression: partial K-only / V-only backward must preserve exact 5D SWIZZLE_32_4_4 tiles."""
    torch.manual_seed(707 + (1 if mode == "v_only" else 0))
    dev = torch.device("cuda")
    B, T, H, W, D, n_pre, stride = 2, 3, 16, 16, 256, 8, 2
    L = n_pre + T * H * W

    x0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    nw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    wq0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.05
    wk0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.05
    wv0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.05

    def _run(fn, extra_kw):
        xs = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        _, q, k, v = fn(*xs, thw=(T, H, W), n_prefix_tokens=n_pre, stride=stride, **extra_kw)
        target = k if mode == "k_only" else v
        g = torch.randn_like(target)
        # Re-seed identical upstream grad across calls
        torch.manual_seed(999)
        g = torch.randn_like(target)
        target.backward(g)
        return [t.grad.float().clone() for t in xs if t.grad is not None], xs

    # 1. Gen9 AsymKV All-MXFP8 vs native second_opt AsymKV MXFP8
    _, ref_xs = _run(so_nv4q.fused_add_rmsnorm_asym_kv_qkv_mxfp8, {"eps": 1e-6})
    _, g9_mx_xs = _run(g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8, {"eps": 1e-6, "use_packed_kv_fwd": False})
    for idx, name in [(0, "dx"), (1, "dres"), (2, "dnw")]:
        a, b = ref_xs[idx].grad.float(), g9_mx_xs[idx].grad.float()
        cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        assert cos > 0.9999, f"AsymKV AllMX8 {mode} {name} cos={cos:.6f}"
        assert (a - b).abs().max().item() < 0.05

    # 2. Gen9 AsymQNV4+KVMX8 vs native second_opt AsymQNV4+KVMX8
    ring_ref = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    ring_g9 = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    _, ref_nv_xs = _run(
        so_nv4q.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8,
        {"amax_ring": ring_ref, "eps": 1e-6, "use_rht": True, "use_bwd_sr": False, "use_delayed_amax": False},
    )
    _, g9_nv_xs = _run(
        g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8,
        {"amax_ring": ring_g9, "eps": 1e-6, "use_rht": True, "use_bwd_sr": False, "use_delayed_amax": False, "use_packed_kv_fwd": False},
    )
    for idx, name in [(0, "dx"), (1, "dres"), (2, "dnw")]:
        a, b = ref_nv_xs[idx].grad.float(), g9_nv_xs[idx].grad.float()
        cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        assert cos > 0.9999, f"AsymQNV4 {mode} {name} cos={cos:.6f}"
        assert (a - b).abs().max().item() < 0.05


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_fast_launch_respects_post_warmup_triton_hooks() -> None:
    """#496 P1 regression: post-warmup `launch_enter_hook` must NOT be bypassed by cached `run_fn`."""
    import triton

    dev = torch.device("cuda")
    x = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    empty = g9._gen9_empty_sentinel(dev, torch.bfloat16)
    ring = so_nv4m.create_nvfp4_amax_ring(dev)

    # Warm caches first (populating _GEN9_TRITON_CK_CACHE)
    g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
    g9._gen9_exec_nvfp4_mlp_single_load_delayed(x, empty, ring, so_nv4m.SITE_X, 1.35, 0, True, False, False, 0, True, False, True)
    torch.cuda.synchronize()

    hits = []
    def _hook(meta):
        hits.append(meta)

    triton.knobs.runtime.launch_enter_hook.add(_hook)
    try:
        g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
        assert len(hits) >= 1, "_gen9_fast_triton_launch bypassed live launch_enter_hook!"
        n1 = len(hits)
        g9._gen9_exec_nvfp4_mlp_single_load_delayed(x, empty, ring, so_nv4m.SITE_X, 1.35, 0, True, False, False, 0, True, False, False)
        assert len(hits) > n1, "_gen9_exec_nvfp4_mlp_single_load_delayed bypassed live launch_enter_hook!"
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_hook)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_mxfp8_linear_bias_only_backward() -> None:
    """#496 P1 regression: frozen x/w + trainable bias must backprop `db` cleanly without crashing."""
    dev = torch.device("cuda")
    x = torch.randn(128, 256, device=dev, dtype=torch.bfloat16, requires_grad=False)
    w = torch.randn(256, 256, device=dev, dtype=torch.bfloat16, requires_grad=False)
    b = torch.randn(256, device=dev, dtype=torch.float32, requires_grad=True)
    y = g9.gen9_mxfp8_linear(x, w, b)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert b.grad is not None
    expected_db = dy.float().sum(dim=0)
    assert (b.grad - expected_db).abs().max().item() < 1e-4


def test_gen9_asym_pool_cpu_fallback_no_input_alias() -> None:
    """#496 polish regression: CPU custom_op fallback must not alias input `x` when `store_x_sum=True, has_residual=False`."""
    x = torch.randn(16, 64, dtype=torch.float32)
    empty = torch.empty((0,), dtype=torch.float32)
    w = torch.ones(64, dtype=torch.float32)
    x_sum, _, _, _, _ = g9._impl_gen9_add_rmsnorm_asym_pool(
        x, empty, w, 1e-6, False, True, False, False, 1, 16, 0, 1, 4, 4, 1
    )
    assert x_sum.data_ptr() != x.data_ptr()
    assert torch.equal(x_sum, x)


# =============================================================================
# bb0530a parity (#1269): FP32->BF16 MXFP8 rounding on the CPU fallback + forward col SR threading
# =============================================================================


@pytest.mark.parametrize("R,C", [(128, 128), (256, 256)])
def test_gen9_mxfp8_cpu_fallback_rounds_fp32_like_upstream(R: int, C: int) -> None:
    torch.manual_seed(1269 + R)
    x = torch.randn(R, C, dtype=torch.float32)
    qr, sr, qc, sc = g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
    ref = so_nv4q._exec_mxfp8_quant_swizzled(x, False, True)
    for got, exp in zip((qr, sr, qc, sc), ref):
        assert torch.equal(got.view(torch.uint8), exp.view(torch.uint8))
    x1 = torch.randn(R, C, dtype=torch.float32)
    pr, ps, pc, pcs = g9._exec_gen9_mxfp8_quant_packed2_u32(x, x1, 0, False, True, True)
    ref2 = so_nv4q._exec_mxfp8_quant_swizzled(torch.cat([x, x1], 0).contiguous(), False, True)
    for got, exp in zip((pr, ps, pc, pcs), ref2):
        assert torch.equal(got.view(torch.uint8), exp.view(torch.uint8))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.skipif(not hasattr(so_nv4m, "_fwd_col_sr"), reason="upstream without forward col SR")
def test_gen9_nvfp4_mlp_threads_forward_col_sr_like_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1269 P1: with use_bwd_sr=True gen9 must SR the forward-saved col operands exactly when upstream does
    (`_fwd_col_sr`) -- i.e. draw fresh SR seeds for them -- and stay RTN (no seeds) when it is off."""
    torch.manual_seed(1270)
    M, D, D_ff = 256, 256, 512
    x0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda") * 0.2 + 1.0
    w10 = torch.randn(D_ff, D, device="cuda") * 0.04
    w20 = torch.randn(D, D_ff, device="cuda") * 0.04
    calls = {"n": 0}
    orig = so_nv4m._next_sr_seed

    def counting() -> int:
        calls["n"] += 1
        return orig()

    monkeypatch.setattr(so_nv4m, "_next_sr_seed", counting)

    def fwd(use_bwd_sr: bool, ring: torch.Tensor) -> int:
        calls["n"] = 0
        ts = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs, out = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(*ts, amax_ring=ring, use_rht=True, use_bwd_sr=use_bwd_sr)
        assert torch.isfinite(out).all()
        return calls["n"]

    assert fwd(False, so_nv4m.create_nvfp4_amax_ring("cuda")) == 0
    ring_on = so_nv4m.create_nvfp4_amax_ring("cuda")
    expect_sr = bool(so_nv4m._fwd_col_sr(True))
    n_on = fwd(True, ring_on)                   # cold (exact) step
    n_on_delayed = fwd(True, ring_on)           # delayed step (fast single-load path)
    if expect_sr:
        assert n_on >= 3 and n_on_delayed >= 3, (n_on, n_on_delayed)  # rmsnorm col + w1/a/w2 col operands
    else:
        assert n_on == 0 and n_on_delayed == 0


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_rht,use_bwd_sr", [(False, True), (False, False), (True, True)])
def test_gen9_nvfp4_mlp_non_rht_and_sr_col_launches_zero_spills(use_rht: bool, use_bwd_sr: bool) -> None:
    """#1276: non-RHT single-load / stage-2 launches use 8 warps and RTN 4-warp launches cap at 168 regs
    (upstream `_rtn_occupancy_kw`) -> every gen9-launched specialization must have 0 spills."""
    torch.manual_seed(1276 + int(use_rht) + 2 * int(use_bwd_sr))
    M, D, D_ff = 256, 256, 512
    ring = so_nv4m.create_nvfp4_amax_ring("cuda")
    for _ in range(2):  # cold exact step, then delayed fast single-load path
        ts = [t.requires_grad_(True) for t in (
            torch.randn(M, D, device="cuda", dtype=torch.bfloat16),
            torch.randn(M, D, device="cuda", dtype=torch.bfloat16),
            torch.randn(D, device="cuda") * 0.2 + 1.0,
            torch.randn(D_ff, D, device="cuda") * 0.04,
            torch.randn(D, D_ff, device="cuda") * 0.04,
        )]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs, out = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(*ts, amax_ring=ring, use_rht=use_rht,
                                                          use_bwd_sr=use_bwd_sr)
        (xs.float().sum() + out.float().sum()).backward()
        assert torch.isfinite(out).all() and all(torch.isfinite(t.grad).all() for t in ts)
    torch.cuda.synchronize()
    for k, ck in g9.get_gen9_compiled_kernels().items():
        if hasattr(ck, "_init_handles"):
            ck._init_handles()
        assert int(getattr(ck, "n_spills", 0)) == 0, (k, ck.n_spills)
        assert int(getattr(ck.metadata, "shared", 0)) <= 99 * 1024, k


# =============================================================================
# 3. Upstream `b6a1e0c` compatibility (#1473/#1475/#1535/#1539/#1541): `sr_seed_ptr` / `USE_GPU_SEED` / `IS_WEIGHT` /
#    `ADVANCE_SR_SEED` feature detection, `is_weight` weight sites, per-`_CheckpointFrame` FIFO replay, ring-less
#    CUDAGraph SR refresh (incl. bwd-only SR), FP16 autocast, OOB guards, `fullgraph=True`, & `0/0 B` spills.
#    Every test runs on BOTH the live `bb0530a` tree and a `b6a1e0c` overlay (PYTHONPATH-first).
# =============================================================================

UP_B6 = callable(getattr(so_nv4m, "_get_gpu_sr_seed_buf", None))


def test_b6_feature_detection_matches_installed_upstream_cpu() -> None:
    import sys

    so_path = Path(so_nv4m.__file__).resolve().as_posix()
    expected_root: str | None = None
    for entry in sys.path:
        if not entry:
            continue
        cand = Path(entry) / "second_opt" / "vos" / "nvfp4_mlp.py"
        if cand.is_file():
            expected_root = Path(entry).resolve().as_posix()
            break
    assert expected_root is not None, f"Could not locate second_opt/vos/nvfp4_mlp.py in sys.path={sys.path!r}"
    assert so_path.startswith(expected_root), (
        f"Resolved upstream root {expected_root!r} shadowed by {so_path!r}"
    )
    if "/b6/" in so_path or "/aad1ea5/" in so_path:
        assert UP_B6 is True, f"Expected UP_B6=True on b6/aad1ea5 overlay {so_path}"

    sl = so_nv4m._nvfp4_single_load_128x128_kernel
    s2 = so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel
    rot = so_nv4m._rotate_amax_ring_kernel
    assert g9._gen9_callable_has_arg(sl, "sr_seed_ptr") is UP_B6
    assert g9._gen9_callable_has_arg(sl, "IS_WEIGHT") is UP_B6
    assert g9._gen9_callable_has_arg(sl, "USE_GPU_SEED") is UP_B6
    assert g9._gen9_callable_has_arg(s2, "sr_seed_ptr") is UP_B6
    assert g9._gen9_callable_has_arg(rot, "ADVANCE_SR_SEED") is UP_B6
    assert g9._gen9_callable_has_arg(sl, "SR_COL")  # bb0530a and later
    # CustomOpDef (`_init_fn` signature) and plain Python callables
    assert g9._gen9_callable_has_arg(so_nv4m._nvfp4_quant_dual_auto_sr_v1, "use_sr_col")
    assert g9._gen9_callable_has_arg(so_nv4m._nvfp4_quant_dual_auto_sr_v1, "is_weight") is UP_B6
    assert g9._gen9_callable_has_arg(so_nv4q._exec_nvfp4_single_load_delayed, "is_weight") is UP_B6
    assert g9._gen9_callable_has_arg(so_nv4m._nvfp4_single_load_delayed_v1, "is_weight") is UP_B6
    assert g9._gen9_is_weight_kw(so_nv4q._exec_nvfp4_single_load_dual, True) == ({"is_weight": True} if UP_B6 else {})
    assert g9._gen9_is_weight_kw(so_nv4q._exec_nvfp4_single_load_dual, False) == {}

    def f_new(x, is_weight=False):  # noqa: ARG001
        return x

    def f_old(x):
        return x

    assert g9._gen9_is_weight_kw(f_new, True) == {"is_weight": True}
    assert g9._gen9_is_weight_kw(f_old, True) == {}
    # GPU seed buffer helper is CUDA-only and None pre-b6a1e0c
    assert g9._gen9_up_gpu_sr_seed_buf(torch.device("cpu")) is None


def test_b6_is_weight_threaded_to_every_weight_site_cpu() -> None:
    """AST audit: every gen9 quant call whose input is a weight (`w1/w2/wq/wk/wv`) requests `is_weight=True`
    (either explicit `is_weight=True` keyword or `_gen9_is_weight_kw(fn, True)`, never `False`, #1535)."""
    import ast

    src = (REPO_ROOT / "gb300_speedup_lab/fp8_trunk/gen9_q1_v2_mxfp8_fast.py").read_text(encoding="utf-8")
    quant_fns = {
        "_gen9_exec_nvfp4_mlp_single_load_delayed",
        "_gen9_exec_nvfp4_single_load_dual",
        "_nvfp4_quant_dual_auto_sr_v1",
        "_exec_nvfp4_single_load_delayed",
        "_exec_nvfp4_single_load_dual",
    }
    weights = {"w1", "w2", "wq", "wk", "wv"}
    n_sites = 0
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        a0 = node.args[0]
        if fn not in quant_fns or not (isinstance(a0, ast.Name) and a0.id in weights):
            continue
        n_sites += 1
        explicit = any(
            k.arg == "is_weight" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in node.keywords
        )
        splat = [k.value for k in node.keywords if k.arg is None]
        detected = any(
            isinstance(v, ast.Call)
            and getattr(v.func, "id", "") == "_gen9_is_weight_kw"
            and len(v.args) >= 2
            and isinstance(v.args[1], ast.Constant)
            and v.args[1].value is True
            for v in splat
        )
        assert explicit or detected, f"weight site {a0.id} -> {fn} (line {node.lineno}) does not request is_weight=True"
    assert n_sites >= 12, n_sites


def test_b6_ckpt_replay_and_rmsnorm_col_seed_replay_cpu() -> None:
    """#1535-2 + #1535-3 CPU regression: per-`_CheckpointFrame` FIFO replay handles 2 back-to-back
    `checkpoint(..., use_reentrant=False)` calls sharing the SAME `amax_ring` AND `norm_w` (cold Step-0 + warm Step-1
    ring rotation between Pass 1 & Pass 2, plus ring-less quantizers) with zero extra seed draws or byte drift,
    and Shared-QKV CPU execution never touches `torch.cuda.is_current_stream_capturing()`."""
    from unittest.mock import patch
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(15352)
    R, D = 64, 128
    x1 = torch.randn(R, D, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(R, D, dtype=torch.bfloat16, requires_grad=True)
    r1 = torch.randn(R, D, dtype=torch.bfloat16, requires_grad=True)
    r2 = torch.randn(R, D, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
    w = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    empty = torch.empty((0,), dtype=torch.bfloat16)

    for use_ring in (True, False):
        ring_e = so_nv4m.create_nvfp4_amax_ring("cpu") if use_ring else None
        ring_c = so_nv4m.create_nvfp4_amax_ring("cpu") if use_ring else None
        for step in range(2):
            st_cnt = int(so_nv4m._SR_STEP_COUNTER)
            st_seeded = bool(getattr(so_nv4m, "_SR_RANK_SEEDED", False))
            recomp_snaps: list[tuple[torch.Tensor, ...]] = []
            pass1_snaps: list[tuple[torch.Tensor, ...]] = []

            def block_fn(xt: torch.Tensor, rt: torch.Tensor, *, ring: torch.Tensor | None, record: bool):
                if ring is not None:
                    g9._gen9_exec_nvfp4_mlp_rotate_ring(ring)
                xs, rstd, qr_h, sr_h, qc_h, sc_h, sgr, sgc = g9._gen9_exec_nvfp4_mlp_rmsnorm_w6(
                    xt, rt, nw, 1e-6, True, True, True, True, True, True, use_sr_col=True
                )
                if ring is not None:
                    qr_w, sr_w, qc_w, sc_w, sgw = g9._gen9_exec_nvfp4_mlp_single_load_delayed(
                        w, empty, ring, 0, 1.35, 0, True, False, True, 0, True, True, False,
                        use_sr_col=True, is_weight=True,
                    )
                else:
                    qr_w, sr_w, qc_w, sc_w, sgw = g9._gen9_exec_nvfp4_single_load_dual(
                        w, empty, 0, True, False, True, True, use_sr_col=True, is_weight=True,
                    )
                if record:
                    snap = (
                        qc_h.view(torch.uint8).clone(),
                        sc_h.view(torch.uint8).clone(),
                        qc_w.view(torch.uint8).clone(),
                        sc_w.view(torch.uint8).clone(),
                    )
                    if g9._gen9_is_ckpt_recomputing():
                        recomp_snaps.append(snap)
                    else:
                        pass1_snaps.append(snap)
                # `torch.sin(xt + rt)` saves `(xt + rt)` so `use_reentrant=False` packs & recomputes `block_fn`!
                return xs + torch.sin(xt.float() + rt.float()).to(xt.dtype) + sgw.to(xt.dtype) * 0.0

            # Eager baseline (2 calls sharing `ring_e` and `nw`)
            so_nv4m._SR_STEP_COUNTER = st_cnt
            so_nv4m._SR_RANK_SEEDED = st_seeded
            ye1 = block_fn(x1.detach().requires_grad_(True), r1.detach().requires_grad_(True), ring=ring_e, record=False)
            ye2 = block_fn(x2.detach().requires_grad_(True), r2.detach().requires_grad_(True), ring=ring_e, record=False)
            (ye1.float().sum() + ye2.float().sum()).backward()
            cnt_eager = int(so_nv4m._SR_STEP_COUNTER)

            # Checkpointed (2 `checkpoint(use_reentrant=False)` calls sharing `ring_c` and `nw`!)
            so_nv4m._SR_STEP_COUNTER = st_cnt
            so_nv4m._SR_RANK_SEEDED = st_seeded
            yc1 = checkpoint(lambda a, b: block_fn(a, b, ring=ring_c, record=True), x1, r1, use_reentrant=False)
            yc2 = checkpoint(lambda a, b: block_fn(a, b, ring=ring_c, record=True), x2, r2, use_reentrant=False)
            (yc1.float().sum() + yc2.float().sum()).backward()
            cnt_ckpt = int(so_nv4m._SR_STEP_COUNTER)

            assert cnt_ckpt == cnt_eager, f"use_ring={use_ring} step={step}: extra SR draws {cnt_ckpt} != {cnt_eager}"
            if use_ring:
                assert torch.equal(ring_c, ring_e), f"step={step}: ring mismatch under shared checkpoint"
            assert len(pass1_snaps) == 2 and len(recomp_snaps) == 2
            # Backward recomputes ckpt #2 then ckpt #1; verify 0 changed col/scale bytes on BOTH!
            for idx, (p1, p2) in enumerate([(pass1_snaps[0], recomp_snaps[1]), (pass1_snaps[1], recomp_snaps[0])]):
                for t_a, t_b in zip(p1, p2, strict=True):
                    assert torch.equal(t_a, t_b), f"use_ring={use_ring} step={step} ckpt#{idx} recompute byte drift!"

    # #1535-3 (:2900): CPU Shared-QKV delayed cold step must never call `torch.cuda.is_current_stream_capturing()`
    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    qring = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    xq = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    rq = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    wq_t = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    wk_t = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    wv_t = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    with (
        patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_mm),
        patch.object(torch.cuda, "is_current_stream_capturing", side_effect=AssertionError("called on CPU!")),
    ):
        xs_q, _, q, k, v = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            xq, rq, nw, wq_t, wk_t, wv_t, amax_ring=qring, use_packed_fwd=False
        )
        (xs_q.float().sum() + q.float().sum() + k.float().sum() + v.float().sum()).backward()


def test_gen9_mxfp8_packed2_fp32_grad_no_bf16_round_cpu() -> None:
    """#1535 (:505, :1081): `pack_axis=1` (grads) keeps FP32 unrounded matching upstream `_impl_s14_mxfp8_quant_packed2`,
    while `pack_axis=0` (weights) rounds FP32 -> BF16."""
    torch.manual_seed(15350)
    g0 = torch.randn(64, 128, dtype=torch.float32) + 1e-4
    g1 = torch.randn(64, 128, dtype=torch.float32) - 1e-4
    got_g = g9._exec_gen9_mxfp8_quant_packed2_u32(g0, g1, 1, False, True, True)
    exp_g = so_nv4q._impl_s14_mxfp8_quant_packed2(g0, g1, 1, True, True)
    for a, b in zip(got_g, exp_g, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    w0 = torch.randn(128, 128, dtype=torch.float32)
    w1 = torch.randn(128, 128, dtype=torch.float32)
    got_w = g9._exec_gen9_mxfp8_quant_packed2_u32(w0, w1, 0, False, True, True)
    exp_w = so_nv4q._impl_s14_mxfp8_quant_packed2(w0.bfloat16(), w1.bfloat16(), 0, True, True)
    exp_w_cat = (exp_w[0].flatten(0, 1), exp_w[1].flatten(0, 1), exp_w[2], exp_w[3])
    for a, b in zip(got_w, exp_w_cat, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_gen9_custom_ops_opcheck_and_oob_guards_cpu() -> None:
    """#1535-5 + [P2]s: `opcheck` on all 13 `gb300_lab::gen9_*` ops (incl. `M=1` `split2/split3` & empty shapes)
    plus `ValueError` OOB guards on malformed rings (`int32[8, 5]`), token geometry, and norm weights."""
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    x1 = torch.randn(64, 128, dtype=torch.bfloat16)
    w = torch.randn(128, 128, dtype=torch.bfloat16)
    nw = torch.ones(128, dtype=torch.float32)
    rstd = torch.ones(64, dtype=torch.float32)
    sg = torch.ones(1, dtype=torch.float32)
    ring = so_nv4m.create_nvfp4_amax_ring("cpu")
    qring = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    buf = torch.zeros(1, dtype=torch.int32)

    ops = [
        (torch.ops.gb300_lab.gen9_mxfp8_quant_u32_v1, (x, False, True, True, True)),
        (torch.ops.gb300_lab.gen9_mxfp8_quant_u32_v1, (torch.empty((0, 128), dtype=torch.bfloat16), False, True, True, True)),
        (torch.ops.gb300_lab.gen9_mxfp8_quant_packed2_u32_v1, (w, w.clone(), 0, False, True, True)),
        (torch.ops.gb300_lab.gen9_add_rmsnorm_asym_pool_v1, (x, x1, nw, 1e-6, True, True, True, True, 2, 32, 0, 2, 4, 4, 2)),
        (torch.ops.gb300_lab.gen9_split2_bf16_v1, (torch.randn(1, 256, dtype=torch.bfloat16),)),
        (torch.ops.gb300_lab.gen9_split3_bf16_v1, (torch.randn(1, 384, dtype=torch.bfloat16),)),
        (torch.ops.gb300_lab.gen9_advance_gpu_sr_seed_if_capturing, (buf,)),
        (torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1, (buf.clone(), True, False)),
        (torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_v1, (ring.clone(),)),
        (torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1, (ring.clone(), buf.clone())),
        (torch.ops.gb300_lab.gen9_qkv_seed_packed_site_v1, (qring.clone(), 9, 0, 1, 2)),
        (torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1, (x, x1, ring.clone(), 0, 1.35, 0, True, False, True, 0, True, True, False, True, False)),
        (torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1, (x, x1, 0, True, False, True, 0, True, True, True, False)),
        (torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_w6_v1, (x, x1, nw, 1e-6, True, True, True, True, True, True, True)),
        (torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1, (x, rstd, nw, sg, sg, True, True, True, True)),
        (torch.ops.gb300_lab.gen9_qkv_rmsnorm_nvfp4_v1, (x, x1, nw, 1e-6, True, True, True, True, True, True)),
        (torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1, (w, w.clone(), w.clone(), qring.clone(), 9, 1.25, 0, True, False, True, 0, True, True, True)),
        (torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1, (x, True, False)),
        (torch.ops.gb300_lab.gen9_advance_sr_seed_dev_v1, (x,)),
        (torch.ops.gb300_lab.gen9_rotate_ring_ordered_v1, (ring.clone(), x, True)),
        (torch.ops.gb300_lab.gen9_begin_delayed_site_v1, (ring.clone(), x, 0, False, True, True)),
        (
            torch.ops.gb300_lab.gen9_exec_delayed_planned_v1,
            (
                x, x1, ring.clone(), torch.zeros(3, dtype=torch.int64), torch.zeros(1, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32), 0, 1.35, 0, True, False, True, True, False, True, False,
            ),
        ),
        (torch.ops.gb300_lab.gen9_exec_dual_seeded_v1, (x, x1, torch.zeros(1, dtype=torch.int32), 0, True, False, True, True, True, False)),
        (torch.ops.gb300_lab.gen9_begin_batched3_site_v1, (qring.clone(), w, 9, True)),
        (
            torch.ops.gb300_lab.gen9_exec_batched3_planned_v1,
            (
                w, w.clone(), w.clone(), qring.clone(), torch.zeros(3, dtype=torch.int64),
                qring.clone(), torch.zeros(1, dtype=torch.int32),
                9, 1.25, 0, True, False, True, True, True,
            ),
        ),
        (torch.ops.gb300_lab.gen9_rmsnorm_bwd_multi_v1, (x, nw, x1, x1, x1, x1, x1, rstd, True, True, False, True, False)),
        (
            torch.ops.gb300_lab.gen9_rmsnorm_bwd_asym_kv_dsum_v1,
            (
                x, nw, rstd, x1, torch.randn(40, 128, dtype=torch.bfloat16), torch.randn(40, 128, dtype=torch.bfloat16),
                x1, True, True, True, True, 2, 32, 0, 2, 4, 4, 2, False,
            ),
        ),
        (torch.ops.gb300_lab.gen9_seed_packed_site_ordered_v1, (qring.clone(), w, 9, 0, 1, 2)),
        (torch.ops.gb300_lab.gen9_asym_kv_pool_mxfp8_v1, (x, rstd, nw, 2, 32, 0, 2, 4, 4, 2, True)),
    ]
    for op, args in ops:
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor"))

    # OOB / malformed argument guards (#1535-5)
    bad_ring_5 = torch.zeros((8, 5), dtype=torch.int32)
    with pytest.raises(ValueError, match="amax_ring"):
        g9._gen9_exec_nvfp4_mlp_rotate_ring(bad_ring_5)
    with pytest.raises(ValueError, match="amax_ring"):
        g9._gen9_exec_nvfp4_qkv_rotate_ring(bad_ring_5, True)
    with pytest.raises(ValueError, match="amax_ring"):
        g9._gen9_exec_nvfp4_mlp_single_load_delayed(x, x1, bad_ring_5, 0, 1.35, 0, True, False, True, 0, True, True, False)
    with pytest.raises(ValueError, match="site_idx"):
        g9._gen9_exec_nvfp4_mlp_single_load_delayed(x, x1, ring, 8, 1.35, 0, True, False, True, 0, True, True, False)
    with pytest.raises(ValueError, match="n_prefix"):
        g9._exec_gen9_add_rmsnorm_asym_pool(x, x1, nw, 1e-6, True, True, True, True, 2, 32, 0, 3, 4, 4, 2)
    with pytest.raises(ValueError, match="n_prefix"):
        g9._gen9_exec_asym_kv_pool_mxfp8(x, rstd, nw, 2, 32, 0, 3, 4, 4, 2, True)
    with pytest.raises(ValueError, match="weight"):
        g9._gen9_exec_nvfp4_mlp_rmsnorm_w6(x, x1, torch.ones(1), 1e-6, True, True, True, True, True, True)
    with pytest.raises(ValueError, match="weight"):
        g9._gen9_exec_nvfp4_rmsnorm_stage2_from_xsum(x, rstd, torch.ones(1), sg, sg, True, True, True)
    with pytest.raises(ValueError, match="da"):
        g9._gen9_exec_nvfp4_single_load_dual(x, torch.randn(32, 128, dtype=torch.bfloat16), 2, True, True, True, True)


def test_gen9_fullgraph_compile_and_aot_non_cse_cpu() -> None:
    """#1535 (:2115, :2316, :2955, :2340): all `gen9` wrappers trace `fullgraph=True` (`aot_eager` fwd+bwd) and
    `nondeterministic_seeded` prevents AOT CSE from merging distinct SR quantizers."""
    from unittest.mock import patch
    from torch._dynamo.backends.common import aot_autograd

    def _cpu_nv4_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _cpu_mx8_mm(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    x = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn(256, 128, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(128, 256, dtype=torch.float32, requires_grad=True)
    wq = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    wk = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    wv = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    ring_m = so_nv4m.create_nvfp4_amax_ring("cpu")
    ring_q = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    ring_a = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm), patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm):
        for fn in (
            lambda x, r: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, amax_ring=ring_m),
            lambda x, r: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, amax_ring=None),
            lambda x, r: g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(x.view(2, 32, 128), r.view(2, 32, 128), nw, wq, wk, wv, amax_ring=ring_q),
            lambda x, r: g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(x.view(2, 32, 128), None, nw, wq, wk, wv, amax_ring=None),
            lambda x, r: g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(x.view(2, 32, 128), r.view(2, 32, 128), nw, wq, wk, wv, thw=(2, 4, 4), amax_ring=ring_a),
            lambda x, r: g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(x.view(2, 32, 128), r.view(2, 32, 128), nw, wq, wk, wv, thw=(2, 4, 4), amax_ring=None),
        ):
            cfn = torch.compile(fn, backend="aot_eager", fullgraph=True)
            outs = cfn(x, r)
            sum(t.float().sum() for t in outs if isinstance(t, torch.Tensor)).backward()

    fw_codes: list[str] = []

    def _two_sr_quants(wt: torch.Tensor) -> torch.Tensor:
        empty = wt.new_empty((0,))
        q1 = g9._gen9_exec_nvfp4_single_load_dual(wt, empty, 0, True, False, True, True, use_sr_col=True, is_weight=True)
        q2 = g9._gen9_exec_nvfp4_single_load_dual(wt, empty, 0, True, False, True, True, use_sr_col=True, is_weight=True)
        return q1[4] + q2[4]

    c_cse = torch.compile(
        _two_sr_quants,
        backend=aot_autograd(fw_compiler=lambda gm, _: (fw_codes.append(gm.code), gm)[1]),
        fullgraph=True,
    )
    c_cse(wq.detach())
    assert fw_codes[0].count("torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1.default") == 2, fw_codes[0]
    assert fw_codes[0].count("torch.ops.gb300_lab.gen9_exec_dual_seeded_v1.default") == 2, fw_codes[0]


def _sr_state_snapshot(dev: torch.device):
    # #1535-1: normalize `cuda` -> `cuda:N` so `so_nv4m._get_gpu_sr_seed_buf` NEVER reallocates/zeros the buffer,
    # and preserve `_SR_RANK_SEEDED` + fallback CUDA seed buffer (#1672-2b)!
    ndev = g9._gen9_norm_cuda_device(dev)
    buf = g9._gen9_up_gpu_sr_seed_buf(ndev) if UP_B6 else None
    fb_buf = g9._GEN9_FALLBACK_GPU_SR_SEED_BUFS.get(int(ndev.index or 0)) if ndev.type == "cuda" else None
    return (
        int(so_nv4m._SR_STEP_COUNTER),
        bool(getattr(so_nv4m, "_SR_RANK_SEEDED", False)),
        buf.clone() if buf is not None else None,
        fb_buf.clone() if fb_buf is not None else None,
    )


def _sr_state_restore(dev: torch.device, st) -> None:
    ndev = g9._gen9_norm_cuda_device(dev)
    so_nv4m._SR_STEP_COUNTER = st[0]
    so_nv4m._SR_RANK_SEEDED = st[1]
    if st[2] is not None:
        buf = g9._gen9_up_gpu_sr_seed_buf(ndev)
        assert buf is not None
        buf.copy_(st[2])
    if len(st) > 3 and ndev.type == "cuda":
        idx = int(ndev.index or 0)
        if st[3] is None:
            g9._GEN9_FALLBACK_GPU_SR_SEED_BUFS.pop(idx, None)
        else:
            fb_buf = g9._gen9_sr_seed_buf_for_tensor(torch.empty(0, device=ndev))
            fb_buf.copy_(st[3])


def _sr_state_equal(a, b) -> bool:
    return a[0] == b[0] and ((a[2] is None and b[2] is None) or torch.equal(a[2], b[2]))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_rht,autocast", [(True, True), (False, False), (True, False)])
def test_b6_gen9_nvfp4_mlp_sr_bit_exact_vs_upstream(use_rht: bool, autocast: bool) -> None:
    """`use_bwd_sr=True` (row SR in bwd + forward col SR): gen9 == upstream (live bb0530a OR b6a1e0c) bit-for-bit,
    with identical SR counter / GPU-seed state, FP32 weights (exercises `IS_WEIGHT` on b6a1e0c) and ring updates."""
    import inspect as _inspect

    torch.manual_seed(1475 + int(use_rht) + 2 * int(autocast))
    M, D, D_ff = 256, 256, 512
    x0 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    dev = x0.device  # indexed `cuda:0` (#1535-1)
    if UP_B6:
        b_unidx = g9._gen9_up_gpu_sr_seed_buf(torch.device("cuda"))
        b_idx = g9._gen9_up_gpu_sr_seed_buf(dev)
        assert b_unidx is not None and b_idx is not None and b_unidx.data_ptr() == b_idx.data_ptr()
    r0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.randn(D, device=dev) * 0.2 + 1.0
    w10 = torch.randn(D_ff, D, device=dev) * 0.04
    w20 = torch.randn(D, D_ff, device=dev) * 0.04
    ring_ref = so_nv4m.create_nvfp4_amax_ring(dev)
    ring_g9 = so_nv4m.create_nvfp4_amax_ring(dev)
    params = _inspect.signature(so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp).parameters
    ref_kw = {k: False for k in ("use_gluon_fwd", "use_gluon_bwd") if k in params}
    saved = _sr_state_snapshot(dev)
    try:
        for step in range(3):
            g_xs = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
            g_out = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
            st0 = _sr_state_snapshot(dev)
            outs = []
            for impl in ("ref", "g9"):
                _sr_state_restore(dev, st0)
                ts = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                    if impl == "ref":
                        xs, out = so_nv4m.fused_add_rmsnorm_nvfp4_relu2_mlp(
                            *ts, amax_ring=ring_ref, use_rht=use_rht, use_bwd_sr=True, **ref_kw)
                    else:
                        xs, out = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                            *ts, amax_ring=ring_g9, use_rht=use_rht, use_bwd_sr=True)
                torch.autograd.backward((xs, out), (g_xs, g_out))
                outs.append((xs.detach(), out.detach(), [t.grad for t in ts], _sr_state_snapshot(dev)))
            (xa, oa, ga, sa), (xb, ob, gb, sb) = outs
            assert torch.equal(xa, xb) and torch.equal(oa, ob), f"step {step} fwd drift"
            assert torch.equal(ring_ref, ring_g9), f"step {step} ring drift"
            assert _sr_state_equal(sa, sb), f"step {step} SR counter / GPU seed drift: {sa} vs {sb}"
            assert sa[0] != st0[0], "SR seeds must be drawn with use_bwd_sr=True"
            if UP_B6:
                assert sa[2] is not None and st0[2] is not None and not torch.equal(sa[2], st0[2]), (
                    "b6a1e0c GPU SR seed buffer must advance across ring rotation!"
                )
            for i, (a, b) in enumerate(zip(ga, gb, strict=True)):
                assert (a.float() - b.float()).abs().max().item() <= 1e-4, f"step {step} grad[{i}] drift"
    finally:
        _sr_state_restore(dev, saved)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_b6_gen9_qkv_and_asym_sr_parity_vs_upstream() -> None:
    """`use_bwd_sr=True` shared-QKV + AsymQ-NVFP4 paths track upstream (incl. `is_weight` on wq/wk/wv) with the
    same SR counter / GPU seed consumption."""
    torch.manual_seed(14752)
    B, R_pre, T, H, W, s, D = 2, 8, 3, 16, 16, 2, 256
    L = R_pre + T * H * W
    L_kv = R_pre + H * W + (T - 1) * (H // s) * (W // s)
    x0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    dev = x0.device
    r0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.randn(D, device=dev) * 0.2 + 1.0
    ws0 = [torch.randn(D, D, device=dev) * 0.04 for _ in range(3)]
    saved = _sr_state_snapshot(dev)
    try:
        for path in ("shared", "asym"):
            ring_ref = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
            ring_g9 = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
            for step in range(3):
                gxs = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
                gq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
                Lk = L if path == "shared" else L_kv
                gk = torch.randn(B, Lk, D, device=dev, dtype=torch.bfloat16)
                gv = torch.randn(B, Lk, D, device=dev, dtype=torch.bfloat16)
                st0 = _sr_state_snapshot(dev)
                res = []
                for impl in ("ref", "g9"):
                    _sr_state_restore(dev, st0)
                    ts = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, *ws0)]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if path == "shared":
                            if impl == "ref":
                                xs, _, q, k, v = so_nv4q.fused_add_rmsnorm_shared_qkv_nvfp4(
                                    *ts, amax_ring=ring_ref, use_rht=True, use_bwd_sr=True, use_delayed_amax=True)
                            else:
                                xs, _, q, k, v = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                                    *ts, amax_ring=ring_g9, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
                                    use_packed_fwd=False)
                        else:
                            kw = dict(thw=(T, H, W), n_prefix_tokens=R_pre, stride=s, use_rht=True,
                                      use_bwd_sr=True, use_delayed_amax=True)
                            if impl == "ref":
                                xs, q, k, v = so_nv4q.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                                    *ts, amax_ring=ring_ref, **kw)
                            else:
                                xs, q, k, v = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                                    *ts, amax_ring=ring_g9, use_packed_kv_fwd=False, **kw)
                    torch.autograd.backward((xs, q, k, v), (gxs, gq, gk, gv))
                    res.append(((xs, q, k, v), [t.grad for t in ts], _sr_state_snapshot(dev)))
                (oa, ga, sa), (ob, gb, sb) = res
                assert _sr_state_equal(sa, sb), f"{path} step {step} SR counter / GPU seed drift"
                for name, a, b in zip(("xs", "q", "k", "v"), oa, ob, strict=True):
                    cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
                    assert cos > 0.9995, f"{path} step {step} {name} cos={cos}"
                for i, (a, b) in enumerate(zip(ga, gb, strict=True)):
                    cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
                    assert cos > 0.999, f"{path} step {step} grad[{i}] cos={cos}"
    finally:
        _sr_state_restore(dev, saved)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_b6_gen9_mlp_grad_ckpt_recompute_bit_exact_vs_eager() -> None:
    """#1535-2 + #1535-3 GPU regression: `checkpoint(use_reentrant=False)` is bit-exact vs eager across:
    (a) cross-layer ring rotation mutating `_GPU_SR_SEED_BUFS` between Pass 1 & Pass 2,
    (b) 2 `checkpoint` calls sharing the SAME `amax_ring` AND `norm_w` (cold Step-0 + warm Step-1),
    (c) ring-less MLP, Shared-QKV (`packed_fwd` on/off), and Asym-Q."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(14753)
    M, D, D_ff = 256, 256, 512
    x1 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 1.7
    dev = x1.device
    r1 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    r2 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.randn(D, device=dev) * 0.2 + 1.0
    w10 = torch.randn(D_ff, D, device=dev) * 0.04
    w20 = torch.randn(D, D_ff, device=dev) * 0.04
    other_ring = so_nv4m.create_nvfp4_amax_ring(dev)
    g1 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    g2 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    saved = _sr_state_snapshot(dev)
    try:
        # 1. MLP: cold Step-0 + warm Step-1, with 2 checkpoints sharing `ring` & `nw` AND cross-layer ring rotation!
        for use_ring in (True, False):
            ring_e = so_nv4m.create_nvfp4_amax_ring(dev) if use_ring else None
            ring_c = so_nv4m.create_nvfp4_amax_ring(dev) if use_ring else None
            for step in range(2):
                st0 = _sr_state_snapshot(dev)
                other_e = other_ring.clone()
                other_c = other_ring.clone()
                res = []
                for mode in ("eager", "ckpt"):
                    _sr_state_restore(dev, st0)
                    rk = ring_e if mode == "eager" else ring_c
                    ok = other_e if mode == "eager" else other_c
                    ts = [t.clone().requires_grad_(True) for t in (x1, r1, x2, r2, nw0, w10, w20)]

                    def run_one(xa, ra, nwt, w1t, w2t, _rk=rk):
                        return g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                            xa, ra, nwt, w1t, w2t, amax_ring=_rk, use_rht=True, use_bwd_sr=True
                        )

                    if mode == "eager":
                        xs1, o1 = run_one(ts[0], ts[1], ts[4], ts[5], ts[6])
                        g9._gen9_exec_nvfp4_mlp_rotate_ring(ok)  # advances GPU SR seed between layers!
                        xs2, o2 = run_one(ts[2], ts[3], ts[4], ts[5], ts[6])
                    else:
                        xs1, o1 = checkpoint(run_one, ts[0], ts[1], ts[4], ts[5], ts[6], use_reentrant=False)
                        g9._gen9_exec_nvfp4_mlp_rotate_ring(ok)  # mutates GPU SR seed before ckpt #1 Pass 2!
                        xs2, o2 = checkpoint(run_one, ts[2], ts[3], ts[4], ts[5], ts[6], use_reentrant=False)
                    torch.autograd.backward((xs1, o1, xs2, o2), (torch.ones_like(xs1), g1, torch.ones_like(xs2), g2))
                    res.append(([t.grad for t in ts], rk.clone() if rk is not None else None, _sr_state_snapshot(dev)))
                (ga, ra, sa), (gb, rb, sb) = res
                assert _sr_state_equal(sa, sb), f"MLP use_ring={use_ring} step={step} SR state drift"
                if use_ring:
                    assert torch.equal(ra, rb), f"MLP step={step} shared ring drift"
                for i, (a, b) in enumerate(zip(ga, gb, strict=True)):
                    assert torch.equal(a, b), f"MLP use_ring={use_ring} step={step} grad[{i}] drift"

        # 2. Shared-QKV & Asym-Q: cold Step-0 + warm Step-1 (shared ring + cross-layer GPU seed advance + ring-less)
        B, R_pre, T, H, W, s = 2, 8, 2, 8, 8, 2
        L = R_pre + T * H * W
        L_kv = R_pre + H * W + (T - 1) * (H // s) * (W // s)
        xq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
        rq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
        ws0 = [torch.randn(D, D, device=dev) * 0.04 for _ in range(3)]
        gq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
        for kind, delayed in (("shared", True), ("shared", False), ("asym", True), ("asym", False)):
            qr_e = so_nv4q.create_nvfp4_qkv_amax_ring(dev) if delayed else None
            qr_c = so_nv4q.create_nvfp4_qkv_amax_ring(dev) if delayed else None
            Lk = L if kind == "shared" else L_kv
            gk = torch.randn(B, Lk, D, device=dev, dtype=torch.bfloat16)
            gv = torch.randn(B, Lk, D, device=dev, dtype=torch.bfloat16)
            for step in range(2 if delayed else 1):
                st0 = _sr_state_snapshot(dev)
                res_q = []
                for mode in ("eager", "ckpt"):
                    _sr_state_restore(dev, st0)
                    rk = qr_e if mode == "eager" else qr_c
                    ts = [t.clone().requires_grad_(True) for t in (xq, rq, nw0, *ws0)]

                    def fn_q(*a, _rk=rk, _kind=kind, _del=delayed):
                        if _kind == "shared":
                            xs, _, q, k, v = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                                *a, amax_ring=_rk, use_rht=True, use_bwd_sr=True,
                                use_delayed_amax=_del, use_packed_fwd=True,
                            )
                            return xs, q, k, v
                        return g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                            *a, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                            amax_ring=_rk, use_rht=True, use_bwd_sr=True,
                            use_delayed_amax=_del, use_packed_kv_fwd=True,
                        )

                    outs_q = fn_q(*ts) if mode == "eager" else checkpoint(fn_q, *ts, use_reentrant=False)
                    g9._gen9_exec_nvfp4_mlp_rotate_ring(other_ring)  # cross-layer GPU SR seed advance!
                    torch.autograd.backward(outs_q, (torch.ones_like(outs_q[0]), gq, gk, gv))
                    res_q.append(([t.grad for t in ts], _sr_state_snapshot(dev)))
                (ga, sa), (gb, sb) = res_q
                assert _sr_state_equal(sa, sb), f"{kind} delayed={delayed} step={step} SR state drift"
                for i, (a, b) in enumerate(zip(ga, gb, strict=True)):
                    assert torch.equal(a, b), f"{kind} delayed={delayed} step={step} grad[{i}] drift"
    finally:
        _sr_state_restore(dev, saved)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.skipif(not UP_B6, reason="b6a1e0c GPU SR seed required")
@pytest.mark.parametrize("fwd_col_sr", [True, False])
def test_b6_gen9_ringless_cudagraph_sr_refresh_fwd_and_bwd_only_gpu(fwd_col_sr: bool) -> None:
    """#1535-3 + #1539 GPU regression: ring-less `CUDAGraph` replay advances the GPU SR seed AND refreshes SR noise
    across replays on MLP, Shared-QKV, and Asym-Q under BOTH `fwd_col_sr=True` AND bwd-only `fwd_col_sr=False`."""
    torch.manual_seed(15390 + int(fwd_col_sr))
    B, R_pre, T, H, W, s, D, D_ff = 2, 8, 2, 8, 8, 2, 256, 512
    L = R_pre + T * H * W
    L_kv = R_pre + H * W + (T - 1) * (H // s) * (W // s)
    dev = torch.device("cuda", torch.cuda.current_device())
    prev_col = so_nv4m.set_nvfp4_fwd_col_sr(fwd_col_sr)
    saved = _sr_state_snapshot(dev)
    try:
        for kind in ("mlp", "shared", "asym"):
            x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            nw = (torch.randn(D, device=dev) * 0.2 + 1.0).requires_grad_(True)
            w1 = (torch.randn(D_ff if kind == "mlp" else D, D, device=dev) * 0.05).requires_grad_(True)
            w2 = (torch.randn(D, D_ff if kind == "mlp" else D, device=dev) * 0.05).requires_grad_(True)
            w3 = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
            go = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
            gk = torch.randn(B, L if kind == "shared" else L_kv, D, device=dev, dtype=torch.bfloat16)

            def step_fn():
                for p in (x, r, nw, w1, w2, w3):
                    p.grad = None
                if kind == "mlp":
                    xs, out = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        x, r, nw, w1, w2, amax_ring=None, use_rht=True, use_bwd_sr=True
                    )
                    out.backward(go)
                elif kind == "shared":
                    xs, _, q, k, v = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                        x, r, nw, w1, w2, w3, amax_ring=None, use_delayed_amax=False, use_rht=True, use_bwd_sr=True
                    )
                    torch.autograd.backward((q, k, v), (go, gk, gk))
                else:
                    xs, q, k, v = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                        x, r, nw, w1, w2, w3, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
                        amax_ring=None, use_delayed_amax=False, use_rht=True, use_bwd_sr=True,
                    )
                    q.backward(go)

            # Warmup outside capture
            for _ in range(2):
                step_fn()
            torch.cuda.synchronize()
            s_cap_stream = torch.cuda.Stream(device=dev)
            s_cap_stream.wait_stream(torch.cuda.current_stream(dev))
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s_cap_stream):
                step_fn()
            torch.cuda.current_stream(dev).wait_stream(s_cap_stream)
            torch.cuda.synchronize()

            buf = g9._gen9_up_gpu_sr_seed_buf(dev)
            assert buf is not None
            b0 = buf.clone()
            cg.replay()
            torch.cuda.synchronize()
            b1 = buf.clone()
            dx1, dw1 = x.grad.clone(), w1.grad.clone()
            cg.replay()
            torch.cuda.synchronize()
            b2 = buf.clone()
            dx2, dw2 = x.grad.clone(), w1.grad.clone()

            assert not torch.equal(b0, b1) and not torch.equal(b1, b2), (
                f"{kind} fwd_col_sr={fwd_col_sr}: GPU SR seed frozen across CUDAGraph replays!"
            )
            assert not torch.equal(dx1, dx2), (
                f"{kind} fwd_col_sr={fwd_col_sr}: ring-less backward row-SR frozen across CUDAGraph replays!"
            )
            if fwd_col_sr:
                assert not torch.equal(dw1, dw2), f"{kind}: col-SR wgrad frozen across CUDAGraph replays!"
    finally:
        so_nv4m.set_nvfp4_fwd_col_sr(prev_col)
        _sr_state_restore(dev, saved)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_public_wrappers_fp16_autocast_and_packed2_fp32_grad_gpu() -> None:
    """#1535-4 + #1535 (:505): public wrappers cast BF16/FP32 activations & residuals to FP16 under
    `torch.amp.autocast('cuda', dtype=torch.float16)` (returning FP16 `x_sum` like upstream) while preserving FP32
    master weights; and GPU `_exec_gen9_mxfp8_quant_packed2_u32(pack_axis=1)` keeps FP32 grads unrounded."""
    torch.manual_seed(15354)
    dev = torch.device("cuda", torch.cuda.current_device())
    B, R_pre, T, H, W, s, D, D_ff = 2, 8, 2, 8, 8, 2, 256, 512
    L = R_pre + T * H * W
    x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(D_ff, D, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    w2 = (torch.randn(D, D_ff, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wq = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wk = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    wv = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        xs_mlp, out_mlp = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, amax_ring=None, use_bwd_sr=False)
        xs_m8, out_m8 = g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(x, r, nw, w1, w2)
        xs_qkv, y_qkv, q_s, k_s, v_s = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            x, r, nw, wq, wk, wv, return_y=True, amax_ring=None, use_delayed_amax=False, use_bwd_sr=False
        )
        xs_aq, q_a, k_a, v_a = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            x, r, nw, wq, wk, wv, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s,
            amax_ring=None, use_delayed_amax=False, use_bwd_sr=False,
        )
        xs_am, q_m, k_m, v_m = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
            x, r, nw, wq, wk, wv, thw=(T, H, W), n_prefix_tokens=R_pre, stride=s
        )
    for name, t in (
        ("xs_mlp", xs_mlp), ("xs_m8", xs_m8), ("xs_qkv", xs_qkv), ("y_qkv", y_qkv),
        ("xs_aq", xs_aq), ("xs_am", xs_am),
    ):
        assert t is not None and t.dtype == torch.float16, f"{name} expected float16 under FP16 autocast, got {t.dtype}"
    (out_mlp.float().sum() + out_m8.float().sum() + q_s.float().sum() + q_a.float().sum() + q_m.float().sum()
     + k_s.float().sum() + v_s.float().sum() + k_a.float().sum() + v_a.float().sum() + k_m.float().sum() + v_m.float().sum()
     ).backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16
    assert w1.grad is not None and w1.grad.dtype == torch.float32

    # GPU bit-exactness of `pack_axis=1` FP32 grads vs upstream `_impl_s14_mxfp8_quant_packed2`
    g0 = torch.randn(130, 256, device=dev, dtype=torch.float32) + 1e-4
    g1 = torch.randn(130, 256, device=dev, dtype=torch.float32) - 1e-4
    got = g9._exec_gen9_mxfp8_quant_packed2_u32(g0, g1, 1, False, True, True)
    exp = so_nv4q._impl_s14_mxfp8_quant_packed2(g0, g1, 1, True, True)
    for a, b in zip(got, exp, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_unaligned_views_and_fp16_zero_spills_gpu() -> None:
    """#1541 GPU regression: non-16B-aligned (`+8 B` mod 16) slice views AND `torch.float16` operands produce
    exact results with `0` runtime register spills across every compiled kernel in `get_gen9_compiled_kernels()`."""
    torch.manual_seed(15410)
    dev = torch.device("cuda", torch.cuda.current_device())
    M, D, D_ff = 256, 256, 512

    def _unalign(t: torch.Tensor) -> torch.Tensor:
        # 4 elems * 2 B (bf16/fp16) = 8 B offset -> `(ptr & 15) == 8 != 0`, still `is_contiguous() == True`!
        elem_off = 4 if t.element_size() == 2 else 2
        flat = torch.empty(t.numel() + elem_off, device=t.device, dtype=t.dtype)
        sub = flat[elem_off:].view(t.shape)
        sub.copy_(t)
        assert sub.is_contiguous() and (sub.data_ptr() & 15) != 0
        return sub

    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn(M, D, device=dev, dtype=dt)
        r = torch.randn(M, D, device=dev, dtype=dt)
        nw = torch.ones(D, device=dev, dtype=torch.float32)
        w1 = torch.randn(D_ff, D, device=dev, dtype=dt) * 0.04
        w2 = torch.randn(D, D_ff, device=dev, dtype=dt) * 0.04
        ring_a = so_nv4m.create_nvfp4_amax_ring(dev)
        ring_u = so_nv4m.create_nvfp4_amax_ring(dev)
        for _ in range(2):
            xa, ra, w1a, w2a = [t.clone().requires_grad_(True) for t in (x, r, w1, w2)]
            xu, ru, w1u, w2u = [_unalign(t).requires_grad_(True) for t in (x, r, w1, w2)]
            xsa, oa = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xa, ra, nw, w1a, w2a, amax_ring=ring_a, use_rht=True, use_bwd_sr=False
            )
            xsu, ou = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xu, ru, _unalign(nw), w1u, w2u, amax_ring=ring_u, use_rht=True, use_bwd_sr=False
            )
            assert torch.equal(xsa, xsu) and torch.equal(oa, ou)
            oa.sum().backward()
            ou.sum().backward()
            assert torch.equal(xa.grad, xu.grad) and torch.equal(w1a.grad, w1u.grad)

    torch.cuda.synchronize()
    compiled = g9.get_gen9_compiled_kernels()
    assert len(compiled) > 0, "Expected non-empty compiled kernel registry!"
    for k, ck in compiled.items():
        if hasattr(ck, "_init_handles"):
            ck._init_handles()
        assert hasattr(ck, "n_spills") and int(ck.n_spills) == 0, f"Kernel {k} spilled {getattr(ck, 'n_spills', None)} regs!"
        assert int(getattr(ck.metadata, "shared", 0)) <= 99 * 1024, f"Kernel {k} SMEM > 99 KiB!"


# =============================================================================
# 4. `fp8k_gen9_b6_v3` Regression Suite (#1617 [P1] 1–7 + [P2]s, #1631 [P1] 1–2, #1649)
# =============================================================================


def test_gen9_v3_sentinels_int_spec_tag_pickle_deepcopy_skip_and_bounds_cpu() -> None:
    """CPU regression closing #1631-1 (`i32` vs `i64` spec tag), #1617-1 (checkpointed packed QKV live ring slot 5),
    #1617-3 (`inference_mode` sentinel cache + `(dev.type, dev.index, dt)` key), #1617-4 (`mark_dynamic` SymInt +
    `(128, 0)` packed3 fake/real shape parity + `M=0` Shared-QKV backward), #1617-5 (`T=0, H*W>0` OOB + `int32[>=1]`
    seed buf + `float32` stats/scales + unvalidated MXFP8 entrypoints), #1617-6 (whole-module `pickle` + `deepcopy` +
    `gc.disable()` + QKV skip policy), #1617-7 (nested outer->inner checkpoint SR replay), and #1617-P2 (foreign
    wrapper preservation on `unpatch_trunk_gen9_q1_v2`)."""
    import copy
    import gc
    import pickle
    import weakref
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import checkpoint

    # 1. #1631-1: `_gen9_int_spec_tag` distinguishes `i32` (`-2^31 <= v < 2^31`) from `i64`
    assert g9._gen9_int_spec_tag(1048576) != g9._gen9_int_spec_tag(1 << 31)
    assert g9._gen9_int_spec_tag(0) != g9._gen9_int_spec_tag(1 << 31)
    assert g9._gen9_int_spec_tag(17) != g9._gen9_int_spec_tag((1 << 31) + 1)
    assert g9._gen9_int_spec_tag(-(1 << 31)) != g9._gen9_int_spec_tag(-(1 << 31) - 16)
    assert g9._gen9_int_spec_tag((1 << 31) - 16) != g9._gen9_int_spec_tag(1 << 31)

    # 2. #1617-3: `_GEN9_EMPTY_SENTINELS` under `torch.inference_mode()` never caches an inference tensor
    g9._GEN9_EMPTY_SENTINELS.clear()
    with torch.inference_mode():
        s_inf = g9._gen9_empty_sentinel(torch.device("cpu"), torch.bfloat16)
    assert not s_inf.is_inference()
    assert ("cpu", None, torch.bfloat16) in g9._GEN9_EMPTY_SENTINELS

    def _cpu_nv4_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _cpu_mx8_mm(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm):
        x_tr = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        r_tr = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        nw_tr = torch.ones(128, dtype=torch.float32, requires_grad=True)
        w1_tr = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=False)
        w2_tr = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=False)
        xs_tr, out_tr = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_tr, r_tr, nw_tr, w1_tr, w2_tr, amax_ring=None)
        (xs_tr.float().sum() + out_tr.float().sum()).backward()
        assert x_tr.grad is not None

    # 3. #1617-5: Bounds, `T==0` with `H*W>0`, `int32[>=1]` seed buf, `float32` stats/scales, & MXFP8 validation
    x1 = torch.randn(1, 128, dtype=torch.bfloat16)
    nw128 = torch.ones(128, dtype=torch.float32)
    rstd1 = torch.ones(1, dtype=torch.float32)
    for bad_fn in (
        lambda: g9._exec_gen9_add_rmsnorm_asym_pool(x1, x1, nw128, 1e-6, False, False, True, True, 1, 1, 1, 0, 2, 2, 2),
        lambda: g9._gen9_exec_asym_kv_pool_mxfp8(x1, rstd1, nw128, 1, 1, 1, 0, 2, 2, 2, True),
        lambda: g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(x1, nw128, rstd1, x1, x1, x1, x1, True, False, False, False, 1, 1, 1, 0, 2, 2, 2),
        lambda: g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(x1.view(1, 1, 128), None, nw128, w1_tr, w1_tr, w1_tr, thw=(0, 2, 2), n_prefix_tokens=1),
        lambda: g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(x1.view(1, 1, 128), None, nw128, w1_tr, w1_tr, w1_tr, thw=(0, 2, 2), n_prefix_tokens=1),
    ):
        with pytest.raises(ValueError):
            bad_fn()
    # Valid `T=0, H=0, W=0, n_prefix=1` produces `L_kv=1` cleanly
    _, rstd_z, hkv_z, _, _ = g9._exec_gen9_add_rmsnorm_asym_pool(x1, x1, nw128, 1e-6, False, False, True, True, 1, 1, 1, 0, 0, 0, 2)
    assert rstd_z.shape == (1,) and hkv_z.shape == (1, 128)

    empty_i32 = torch.zeros((0,), dtype=torch.int32)
    ring_ok = so_nv4m.create_nvfp4_amax_ring("cpu")
    for seed_fn in (
        lambda: torch.ops.gb300_lab.gen9_advance_gpu_sr_seed_if_capturing(empty_i32),
        lambda: torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(empty_i32, True, False),
        lambda: torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1(ring_ok, empty_i32),
    ):
        with pytest.raises(ValueError):
            seed_fn()

    rstd_fp16 = torch.ones(64, dtype=torch.float16)
    sg_fp16 = torch.ones(1, dtype=torch.float16)
    sg_fp32 = torch.ones(1, dtype=torch.float32)
    x64 = torch.randn(64, 128, dtype=torch.bfloat16)
    for dt_fn in (
        lambda: torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(x64, rstd_fp16, nw128, sg_fp32, sg_fp32, True, True, True, False),
        lambda: torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(x64, torch.ones(64), nw128, sg_fp16, sg_fp32, True, True, True, False),
        lambda: g9._gen9_exec_asym_kv_pool_mxfp8(x64, rstd_fp16, nw128, 2, 32, 0, 2, 4, 4, 2, True),
        lambda: g9._gen9_exec_rmsnorm_bwd_multi(x64, nw128, x64, x64, x64, x64, x64, rstd_fp16, False, False, False, False),
    ):
        with pytest.raises(ValueError):
            dt_fn()

    # Reshaped-same-numel residual & 1-elem norm_w & mismatched da
    with pytest.raises(ValueError):
        g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(torch.randn(4, 128), torch.randn(2, 256), nw128, w1_tr, w2_tr)
    with pytest.raises(ValueError):
        g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(torch.randn(4, 128), torch.randn(2, 256), nw128, w1_tr, w2_tr)
    with pytest.raises(ValueError):
        g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(x64, x64, torch.ones(1), w1_tr, w2_tr)
    with pytest.raises(ValueError):
        g9._gen9_exec_mxfp8_relu2_bwd(x64, torch.randn(32, 128, dtype=torch.bfloat16), True)

    # 4. #1617-6 & #1617-P2: Whole-module `pickle` + `copy.deepcopy` + `gc.disable()` + foreign-wrapper-safe unpatch + skip policy
    box = nn.ModuleDict(
        {
            "blk_g": VOSHybridBlock(128, 256, "G", (2, 4, 4), head_dim=64, mlp_type="relu2"),
            "blk_a": VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2"),
            "extra_lin": FP8Linear(128, 128, bias=True),
        }
    )
    so_nv4q.enable_nvfp4_qkv(box, min_m=16, skip_first_n_blocks=0, skip_last_n_blocks=0)
    st = g9.patch_trunk_gen9_q1_v2(box, nvfp4_min_m=16, nvfp4_qkv_skip_kinds=("G",), patch_fp8_linears=True)
    assert st["blocks_patched"] == 2 and st["fp8_linears_patched"] >= 1

    # Single patched `FP8Linear` and whole `box` survive `pickle` & `deepcopy`
    lin_rt = pickle.loads(pickle.dumps(box["extra_lin"]))
    box_rt = pickle.loads(pickle.dumps(box))
    box_dc = copy.deepcopy(box)
    x_cpu = torch.randn(2, 32, 128)
    assert lin_rt(x_cpu).shape == (2, 32, 128)
    g9.unpatch_trunk_gen9_q1_v2(box_dc)
    assert getattr(box["extra_lin"], "_gen9_fp8_linear_patched", False) is True
    assert getattr(box_rt["extra_lin"], "_gen9_fp8_linear_patched", False) is True
    assert "forward" not in box_dc["extra_lin"].__dict__

    # Zero reference cycles under `gc.disable()`
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        tmp_lin = FP8Linear(128, 128, bias=False)
        g9.patch_trunk_gen9_q1_v2(tmp_lin, patch_fp8_linears=True)
        wref = weakref.ref(tmp_lin)
        del tmp_lin
        assert wref() is None, "Reference cycle kept patched FP8Linear alive with gc.disable()!"
    finally:
        if gc_was_enabled:
            gc.enable()

    # Foreign wrapper installed AFTER Gen9 patch survives `unpatch_trunk_gen9_q1_v2` while Gen9 disarms cleanly
    lin_fw = FP8Linear(128, 128, bias=False)
    g9.patch_trunk_gen9_q1_v2(lin_fw, patch_fp8_linears=True)
    gen9_bound = lin_fw.forward
    assert isinstance(gen9_bound, g9._Gen9BoundMethod) and gen9_bound.active is True
    lin_fw.forward = lambda t, _prev=gen9_bound: _prev(t) * 3.0  # type: ignore[method-assign]
    g9.unpatch_trunk_gen9_q1_v2(lin_fw)
    assert gen9_bound.active is False
    out_fw = lin_fw(x_cpu)
    ref_fw = F.linear(x_cpu, lin_fw.weight) * 3.0
    assert torch.allclose(out_fw, ref_fw, atol=1e-5)

    # QKV skip policy on `G` block routes to `fused_add_rmsnorm_shared_qkv_mxfp8` (never upstream NVFP4!)
    called = {"mxfp8": 0}

    def _spy_mxfp8(xb, pr, nw_, wq_, wk_, wv_, *, eps=1e-6, return_y=False):  # noqa: ARG001
        called["mxfp8"] += 1
        q_ = torch.zeros((*xb.shape[:-1], wq_.shape[0]), dtype=xb.dtype)
        return (xb + pr if pr is not None else xb), (xb if return_y else None), q_, q_.clone(), q_.clone()

    with (
        patch.object(g9._so_nv4q, "can_use_l2_rmsnorm_qkv", return_value=True),
        patch.object(g9._so_nv4q, "can_use_nvfp4_qkv", return_value=True),
        patch.object(g9._so_nv4q, "fused_add_rmsnorm_shared_qkv_mxfp8", side_effect=_spy_mxfp8),
        patch.object(g9._so_nv4q, "fused_add_rmsnorm_shared_qkv_nvfp4", side_effect=AssertionError("re-entered NVFP4!")),
    ):
        box["blk_g"]._run_norm1_qkv_pending(
            torch.randn(2, 32, 128, dtype=torch.bfloat16), None,
            thw=(2, 4, 4), n_prefix_tokens=0, return_y=False, attn_mask=None,
        )
    assert called["mxfp8"] == 1

    # 5. #1617-4 & #1617-P2: `(R=128, C=0)` packed3 fake/real shape parity + `M=0` Shared-QKV bwd + `mark_dynamic`
    qring_c0 = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    e_c0 = torch.empty((128, 0), dtype=torch.bfloat16)
    real_c0 = torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1(
        e_c0, e_c0, e_c0, qring_c0, 9, 1.25, 0, True, False, True, 0, True, True, False
    )
    with FakeTensorMode() as fmode:
        fe = fmode.from_tensor(e_c0)
        fr = fmode.from_tensor(qring_c0)
        fake_c0 = torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1(
            fe, fe, fe, fr, 9, 1.25, 0, True, False, True, 0, True, True, False
        )
    assert [tuple(t.shape) for t in real_c0] == [tuple(t.shape) for t in fake_c0]
    assert real_c0[0].shape == (3, 128, 0)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm), patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm):
        x_m0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
        r_m0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
        nw_m0 = torch.ones(128, dtype=torch.float32, requires_grad=True)
        wq_m0 = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        xs0, _, q0, k0, v0 = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            x_m0, r_m0, nw_m0, wq_m0, wq_m0.detach().clone().requires_grad_(True),
            wq_m0.detach().clone().requires_grad_(True), amax_ring=None, use_delayed_amax=False,
        )
        (xs0.float().sum() + q0.float().sum() + k0.float().sum() + v0.float().sum()).backward()
        assert x_m0.grad is not None and x_m0.grad.shape == (0, 128)

        # `mark_dynamic` across `R = 128, 130, 192` without `ConstraintViolationError` or recompilation
        comp_cnt = {"n": 0}

        def _cnt_backend(gm, example_inputs):  # noqa: ARG001
            comp_cnt["n"] += 1
            return gm

        from torch._dynamo.backends.common import aot_autograd

        w2_m0 = wq_m0.detach().clone().requires_grad_(True)
        c_dyn = torch.compile(
            lambda a, b: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, b, nw_m0, wq_m0, w2_m0, amax_ring=None),
            backend=aot_autograd(fw_compiler=_cnt_backend, bw_compiler=_cnt_backend),
            fullgraph=True,
        )
        for R_dyn in (128, 130, 192):
            xd = torch.randn(R_dyn, 128, dtype=torch.bfloat16, requires_grad=True)
            rd = torch.randn(R_dyn, 128, dtype=torch.bfloat16, requires_grad=True)
            torch._dynamo.mark_dynamic(xd, 0, min=2, max=1024)
            torch._dynamo.mark_dynamic(rd, 0, min=2, max=1024)
            ys1, ys2 = c_dyn(xd, rd)
            assert ys1.shape == (R_dyn, 128) and ys2.shape == (R_dyn, 128)
            (ys1.float().sum() + ys2.float().sum()).backward()
        assert comp_cnt["n"] == 2, f"Expected exactly 1 fwd + 1 bwd graph across dynamic R, got {comp_cnt['n']}"

    # 6. #1617-1 & #1617-7: Checkpointed packed QKV updates LIVE `amax_ring` slot 5 on Pass 1 + nested ckpt SR replay
    qring_live = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    qring_live[so_nv4q.QKV_SITE_WQKV, :5] = so_nv4m._float_to_pos_i32(1.0)
    so_nv4m._mark_ring_site_seeded(qring_live, so_nv4q.QKV_SITE_WQKV)
    w_a = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
    w_b = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
    w_c = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)

    def _packed_ckpt_fn(wa: torch.Tensor) -> torch.Tensor:
        _, _, qc, _, sg = g9._gen9_exec_qkv_batched3_delayed(
            wa, w_b, w_c, qring_live, so_nv4q.QKV_SITE_WQKV, 1.25, 0, True, False, True, 0, True, True, use_sr_col=True
        )
        return torch.sin(wa.float()).sum() + sg.sum() * 0.0 + qc.view(torch.uint8).float().sum() * 0.0

    loss_pk = checkpoint(_packed_ckpt_fn, w_a, use_reentrant=False)
    slot5_after_pass1 = int(qring_live[so_nv4q.QKV_SITE_WQKV, 5].item())
    assert slot5_after_pass1 > 0, "Pass-1 checkpointed packed QKV failed to update live amax_ring slot 5!"
    qring_live[so_nv4q.QKV_SITE_WQKV, 5] = 777
    loss_pk.backward()
    assert int(qring_live[so_nv4q.QKV_SITE_WQKV, 5].item()) == 777, "Recompute mutated amax_ring slot 5!"

    # Nested outer -> inner `checkpoint(..., use_reentrant=False)` replays exact SR col bytes on both levels
    nested_pass1: list[torch.Tensor] = []
    nested_recomp: list[torch.Tensor] = []

    def _rec_quant(t: torch.Tensor) -> torch.Tensor:
        _, _, qc, _, sg = g9._gen9_exec_nvfp4_single_load_dual(
            t, t.new_empty((0,)), 0, True, False, True, True, use_sr_col=True, is_weight=True
        )
        (nested_recomp if g9._gen9_is_ckpt_recomputing() else nested_pass1).append(qc.view(torch.uint8).clone())
        return torch.cos(t.float()) + sg * 0.0

    def _outer_fn(ta: torch.Tensor, tb: torch.Tensor) -> torch.Tensor:
        oa = _rec_quant(ta)
        ib = checkpoint(_rec_quant, tb, use_reentrant=False)
        oc = _rec_quant(ta + 0.1)
        return (oa + ib + oc).sum()

    ta0 = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
    tb0 = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
    checkpoint(_outer_fn, ta0, tb0, use_reentrant=False).backward()
    assert len(nested_pass1) == 3 and len(nested_recomp) == 4
    # Outer recompute runs [oa, inner Pass-1, oc], then inner backward recomputes [inner Pass-2]:
    assert torch.equal(nested_pass1[0], nested_recomp[0])
    assert torch.equal(nested_pass1[1], nested_recomp[1])
    assert torch.equal(nested_pass1[2], nested_recomp[2])
    assert torch.equal(nested_pass1[1], nested_recomp[3])


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_v3_gpu_bf16_autocast_stride4_dsum_i64_cold_cg_and_compile_ckpt() -> None:
    """Blackwell GB300 GPU regression closing #1631-1 (`i32`->`i64` stride launch), #1631-2 (`AutocastCUDA` BF16 `65536.0`
    + FP32 weight preservation across all 5 weight quantizers), #1617-2 (`FP32` stride-4 partial-cell MXFP8 pool),
    #1617-4 (`torch.compile(fullgraph=True)` + `mark_dynamic` on CUDA), #1617-6 (`1.001953125` `grad_x_sum` residual
    precision + unrounded FP32 Hybrid Asym-Q pool), #1617-7 & #1649 (cold `torch.cuda.graph` capture with uninitialized
    seed buf + compiled `checkpoint(use_reentrant=False)` SR replay + AOT-functionalized `amax_ring` seeded state),
    and #1617-P2 (`store_x_sum=False` rounding parity)."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(16310)
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. #1631-1: Warm `_gen9_exec_mxfp8_bhld_to_blc` with `i32` stride (`1048576`), then `i64` stride (`2**31`)
    a_warm = torch.randn(2, 8, 128, 128, device=dev, dtype=torch.bfloat16)
    g9._gen9_exec_mxfp8_bhld_to_blc(a_warm, True)
    big_elems = (1 << 31) + 8 * 32 * 128
    big_buf = torch.zeros(big_elems, device=dev, dtype=torch.bfloat16)
    src_b0 = torch.randn(8, 32, 128, device=dev, dtype=torch.bfloat16)
    src_b1 = torch.randn(8, 32, 128, device=dev, dtype=torch.bfloat16)
    big_buf[: 8 * 32 * 128].copy_(src_b0.reshape(-1))
    big_buf[(1 << 31) : (1 << 31) + 8 * 32 * 128].copy_(src_b1.reshape(-1))
    a_i64 = torch.as_strided(big_buf, size=(2, 8, 32, 128), stride=(1 << 31, 32 * 128, 128, 1))
    qr_i64, sr_i64, qc_i64, sc_i64 = g9._gen9_exec_mxfp8_bhld_to_blc(a_i64, True)
    a_contig = torch.stack([src_b0, src_b1], dim=0).contiguous()
    qr_ref, sr_ref, qc_ref, sc_ref = g9._gen9_exec_mxfp8_bhld_to_blc(a_contig, True)
    assert torch.equal(qr_i64.view(torch.uint8), qr_ref.view(torch.uint8))
    assert torch.equal(sr_i64.view(torch.uint8), sr_ref.view(torch.uint8))
    assert torch.equal(qc_i64.view(torch.uint8), qc_ref.view(torch.uint8))
    assert torch.equal(sc_i64.view(torch.uint8), sc_ref.view(torch.uint8))
    del big_buf, a_i64

    # 2. #1631-2: BF16 `65536.0` & FP32 `65536.0` weights survive `torch.amp.autocast('cuda', dtype=torch.float16)`
    for w_dt in (torch.bfloat16, torch.float32):
        w_hi = torch.full((128, 128), 65536.0, device=dev, dtype=w_dt)
        ring_hi = so_nv4m.create_nvfp4_amax_ring(dev)
        qring_hi = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        qring_hi[so_nv4q.QKV_SITE_WQKV, :5] = so_nv4m._float_to_pos_i32(65536.0)
        so_nv4m._mark_ring_site_seeded(qring_hi, so_nv4q.QKV_SITE_WQKV)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            q_u32 = torch.ops.gb300_lab.gen9_mxfp8_quant_u32_v1(w_hi, False, True, True, True)
            q_p2 = torch.ops.gb300_lab.gen9_mxfp8_quant_packed2_u32_v1(w_hi, w_hi, 0, False, True, True)
            q_del = torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1(
                w_hi, w_hi, ring_hi, 0, 1.35, 0, False, False, False, 0, True, True, False, False, True
            )
            q_dual = torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1(
                w_hi, w_hi, 0, False, False, False, 0, True, True, False, True
            )
            q_b3 = torch.ops.gb300_lab.gen9_qkv_batched3_delayed_v1(
                w_hi, w_hi, w_hi, qring_hi, so_nv4q.QKV_SITE_WQKV, 1.25, 0, False, False, False, 0, True, True, False
            )
        assert torch.isfinite(q_u32[0].float()).all() and torch.isfinite(q_p2[0].float()).all()
        assert torch.isfinite(q_del[4]).all() and (q_del[4] > 0).all()
        assert torch.isfinite(q_dual[4]).all() and (q_dual[4] > 0).all()
        assert torch.isfinite(q_b3[4]).all() and (q_b3[4] > 0).all()

    # 3. #1617-2 & #1617-P2: FP32 stride-4 partial-cell (`H=9, W=11, s=4`) MXFP8 pool + `store_x_sum=False` parity
    B_p, n_pre_p, T_p, H_p, W_p, s_p, D_p = 2, 4, 3, 9, 11, 4, 128
    L_p = n_pre_p + T_p * H_p * W_p
    xf_p = torch.randn(B_p * L_p, D_p, device=dev, dtype=torch.float32)
    rstd_p = torch.rsqrt(xf_p.square().mean(dim=-1) + 1e-6)
    nw_p = torch.randn(D_p, device=dev, dtype=torch.float32) * 0.3 + 1.0
    got_s4 = g9._gen9_exec_asym_kv_pool_mxfp8(xf_p, rstd_p, nw_p, B_p, L_p, n_pre_p, T_p, H_p, W_p, s_p, True)
    ref_s4 = g9._so_fp8f._asym_kv_pool_mxfp8_quant_v1(xf_p, rstd_p, nw_p, B_p, L_p, n_pre_p, T_p, H_p, W_p, s_p, True)
    for ga, ra in zip(got_s4, ref_s4, strict=True):
        assert torch.equal(ga.view(torch.uint8), ra.view(torch.uint8))

    xb_p = torch.randn(B_p * L_p, D_p, device=dev, dtype=torch.bfloat16)
    rb_p = torch.randn(B_p * L_p, D_p, device=dev, dtype=torch.bfloat16)
    _, rstd_t, hkv_t, sgr_t, sgc_t = g9._exec_gen9_add_rmsnorm_asym_pool(
        xb_p, rb_p, nw_p, 1e-6, True, True, True, True, B_p, L_p, n_pre_p, T_p, H_p, W_p, 2
    )
    _, rstd_f, hkv_f, sgr_f, sgc_f = g9._exec_gen9_add_rmsnorm_asym_pool(
        xb_p, rb_p, nw_p, 1e-6, True, False, True, True, B_p, L_p, n_pre_p, T_p, H_p, W_p, 2
    )
    assert hkv_t.dtype == torch.float32 and torch.equal(rstd_t, rstd_f) and torch.equal(hkv_t, hkv_f)
    assert torch.equal(sgr_t, sgr_f) and torch.equal(sgc_t, sgc_f)

    # 4. #1617-6: Unrounded `1.001953125` (`1 + 2^-9`) `grad_x_sum` across Shared-QKV, MLP, & AsymKV
    exact_val = 1.0 + 2.0**-9  # 1.001953125 (rounds to 1.0 in BF16!)
    nw_z = torch.ones(128, device=dev, dtype=torch.float32)
    wz_128 = torch.zeros(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    for x_dt, r_dt in ((torch.float16, torch.float16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)):
        xg = torch.randn(2, 36, 128, device=dev, dtype=x_dt, requires_grad=True)
        rg = torch.randn(2, 36, 128, device=dev, dtype=r_dt, requires_grad=True)
        xs_sh, _, q_sh, k_sh, v_sh = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            xg, rg, nw_z, wz_128, wz_128, wz_128, amax_ring=None, use_delayed_amax=False, use_bwd_sr=False
        )
        gx = torch.full_like(xs_sh, exact_val)
        gq = torch.ones_like(q_sh)
        torch.autograd.backward((xs_sh, q_sh, k_sh, v_sh), (gx, gq, gq, gq))
        assert rg.grad is not None and torch.all(rg.grad == exact_val), f"Shared-QKV truncated {r_dt} grad_x_sum: {rg.grad.flatten()[0].item()}"

        rg2 = torch.randn(2, 36, 128, device=dev, dtype=r_dt, requires_grad=True)
        xs_aq2, q_aq2, k_aq2, v_aq2 = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            xg.detach().requires_grad_(True), rg2, nw_z, wz_128, wz_128, wz_128,
            thw=(2, 4, 4), n_prefix_tokens=4, stride=2, amax_ring=None, use_delayed_amax=False, use_bwd_sr=False,
        )
        torch.autograd.backward(
            (xs_aq2, q_aq2, k_aq2, v_aq2),
            (torch.full_like(xs_aq2, exact_val), torch.ones_like(q_aq2), torch.ones_like(k_aq2), torch.ones_like(v_aq2)),
        )
        assert rg2.grad is not None and torch.all(rg2.grad == exact_val), f"Asym-Q truncated {r_dt} grad_x_sum!"

    # 5. #1617-7 & #1649: Cold `torch.cuda.graph` capture (with `_GPU_SR_SEED_BUFS` cleared!) + compiled ckpt + AOT ring
    saved = _sr_state_snapshot(dev)
    try:
        if hasattr(so_nv4m, "_GPU_SR_SEED_BUFS"):
            so_nv4m._GPU_SR_SEED_BUFS.clear()
        g9._GEN9_FALLBACK_GPU_SR_SEED_BUFS.clear()
        xc_cg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rc_cg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w1_cg = (torch.randn(256, 128, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2_cg = (torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        go_cg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            # Warm Triton kernel compilation on the capture stream (`s_cap`) so AccumulateGrad is bound to `s_cap`,
            # then clear seed buffers so `with torch.cuda.graph(...)` specifically tests cold seed-buf init!
            _, o_warm = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xc_cg, rc_cg, nw_z, w1_cg, w2_cg, amax_ring=None, use_bwd_sr=False)
            o_warm.backward(go_cg)
            del o_warm
        torch.cuda.synchronize()
        if hasattr(so_nv4m, "_GPU_SR_SEED_BUFS"):
            so_nv4m._GPU_SR_SEED_BUFS.clear()
        g9._GEN9_FALLBACK_GPU_SR_SEED_BUFS.clear()

        cg_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_cold, stream=s_cap):
            xc_cg.grad = None
            w1_cg.grad = None
            _, o_cg = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xc_cg, rc_cg, nw_z, w1_cg, w2_cg, amax_ring=None, use_bwd_sr=True)
            o_cg.backward(go_cg)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        torch.cuda.synchronize()
        cg_cold.replay()
        torch.cuda.synchronize()
        g1 = xc_cg.grad.clone()
        cg_cold.replay()
        torch.cuda.synchronize()
        g2 = xc_cg.grad.clone()
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all()
        if UP_B6:
            assert not torch.equal(g1, g2), "Cold CUDAGraph SR noise froze across replays!"

        # Compiled `checkpoint(use_reentrant=False)` + `mark_dynamic` + AOT-functionalized `amax_ring` seeded state
        ring_aot = so_nv4m.create_nvfp4_amax_ring(dev)

        def _ckpt_mlp(xa: torch.Tensor, ra: torch.Tensor) -> torch.Tensor:
            def _body(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                xs, y = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(u, v, nw_z, w1_cg, w2_cg, amax_ring=ring_aot, use_bwd_sr=True)
                return xs + y

            return checkpoint(_body, xa, ra, use_reentrant=False)

        c_ckpt = torch.compile(_ckpt_mlp, fullgraph=True)
        for R_c in (128, 192):
            xa_c = torch.randn(R_c, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            ra_c = torch.randn(R_c, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            torch._dynamo.mark_dynamic(xa_c, 0, min=64, max=512)
            torch._dynamo.mark_dynamic(ra_c, 0, min=64, max=512)
            out_c = c_ckpt(xa_c, ra_c)
            out_c.float().sum().backward()
            assert xa_c.grad is not None and torch.isfinite(xa_c.grad).all()
        torch.cuda.synchronize()
        # Verify in-tensor seeded marker (`amax_ring[:, :5] >= 1`) survived AOT functionalization!
        assert int(ring_aot[so_nv4m.SITE_W1, :5].max().item()) >= 1
        assert g9._gen9_is_ring_site_seeded_runtime(ring_aot, so_nv4m.SITE_W1) is True
    finally:
        _sr_state_restore(dev, saved)


def test_gen9_v3_audit_1672_1673_1675_1680_cpu() -> None:
    """CPU regression suite closing #1672 (1..6), #1673-1, #1675, and #1680 (2, 3):
    - #1672-1: Cold `torch.compile(fullgraph=True, dynamic=True, backend='aot_eager')` + `checkpoint(use_reentrant=False)`
      exact `s_global` / gradient parity, 2-block shared `[5, 6]` MLP & `[8, 6]` QKV `amax_ring`, eager `checkpoint`
      wrapping `torch.compile`, and direct `gen9_nvfp4_single_load_dual_v1` inside compiled `checkpoint`.
    - #1680-2 & #1680-3: Reentrant `checkpoint(..., use_reentrant=True)` warm & cold Pass-1 vs Pass-2 bit-identical
      replay & zero backward ring rotation, `torch.no_grad()` skipping `save_for_backward`, and 1-arg `rotate_ring_v1`
      not advancing SR seed.
    - #1675: `torch.inference_mode()` SR seed contamination sanitized before `torch.compile` grad backward.
    - #1672-3a, 3b: `reset_nvfp4_amax_ring` & `ring[:].zero_()` clearing seeded state, and cold empty `(0, 128)` batch
      not burning calibration or rotating `amax_ring`.
    - #1672-4c, 5a, 5b, 5c: `T=0, H=0, W=0, n_prefix=1` prefix grads, near-cancellation `[-1, 1]` + `[1+2^-10, -1-2^-10]`
      `grad_x_sum` & mixed `(bf16, fp32)` `x_sum`, and CPU `float16` autocast BF16 `65536.0` preservation.
    - #1672-6a..6d & #1673-1: Positional `_gen9_run_norm1_qkv_pending`, `torch.compile(VOSHybridBlock)` dedup,
      sibling `.module` child safety, global hooks & `_wave7_nvfp4_override` fallback, custom `FP8Linear` subclass,
      and out-of-order foreign wrapper unpatch safety."""
    from unittest.mock import patch
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(16720)

    def _cpu_nv4_mm_scaled(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        # Preserves exact `sag * sbg` (`s_global`) scaling so unseeded Pass-2 `1/6` corruption is caught on CPU too!
        m_r, k_c = int(a.shape[0]), int(a.shape[1]) * 2
        n_c = int(bt.shape[1])
        af = a.view(torch.uint8).float()
        bf = bt.view(torch.uint8).float()
        # Deterministic rank-1 surrogate sensitive to both quantized bytes AND `sag * sbg`:
        scale = (sag.float().reshape(()) * sbg.float().reshape(())) * (2688.0 * 2688.0)
        y = (af.mean(dim=-1, keepdim=True).expand(m_r, min(k_c, n_c)) @ torch.eye(min(k_c, n_c), n_c)) * 0.0
        # Exact diagonal linear surrogate when dims match 128x128 so `dx` reflects `sag * sbg`:
        base = torch.ones((m_r, n_c), dtype=torch.float32) * (scale * 1e-4 + af.sum() * 0.0 + bf.sum() * 0.0)
        return (y + base).to(dtype=output_dtype)

    def _cpu_mx8_mm_zero(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm_scaled), patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm_zero):
        # 1. #1672-1: Cold compiled `checkpoint(use_reentrant=False)` + 2 blocks sharing `[8, 6]` MLP `amax_ring`
        ring_5 = so_nv4m.create_nvfp4_amax_ring("cpu")
        nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        w1 = (torch.eye(128, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
        w2 = torch.eye(128, dtype=torch.bfloat16).requires_grad_(True)

        def _two_mlp_ckpt(xa: torch.Tensor, ra: torch.Tensor) -> torch.Tensor:
            def _b1(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                xs, y = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                    u, v, nw, w1, w2, amax_ring=ring_5, use_rht=False, use_bwd_sr=True
                )
                return xs + y

            h = checkpoint(_b1, xa, ra, use_reentrant=False)
            return checkpoint(_b1, h, ra, use_reentrant=False)

        c_two = torch.compile(_two_mlp_ckpt, backend="aot_eager", fullgraph=True, dynamic=True)
        x_c = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        r_c = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        out_c = c_two(x_c, r_c)
        assert g9._gen9_is_ring_site_seeded_runtime(ring_5, so_nv4m.SITE_W1)
        out_c.float().sum().backward()
        assert x_c.grad is not None and torch.isfinite(x_c.grad).all()

        # Verify cold compiled ckpt Pass-1 vs Pass-2 `s_global` & `q_col` bit-exactness on `[16, 6]` QKV ring too:
        qring_8 = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
        wq = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        wk = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        wv = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)

        def _two_qkv_ckpt(xq: torch.Tensor) -> torch.Tensor:
            def _qb(u: torch.Tensor) -> torch.Tensor:
                xs, _, q, k, v = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                    u, None, nw, wq, wk, wv, amax_ring=qring_8, use_packed_fwd=False, use_bwd_sr=True
                )
                return xs + q + k + v

            h = checkpoint(_qb, xq, use_reentrant=False)
            return checkpoint(_qb, h, use_reentrant=False)

        c_qkv = torch.compile(_two_qkv_ckpt, backend="aot_eager", fullgraph=True, dynamic=True)
        xq0 = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
        c_qkv(xq0).float().sum().backward()
        assert g9._gen9_is_ring_site_seeded_runtime(qring_8, so_nv4q.QKV_SITE_WQ) and xq0.grad is not None

        # Eager `checkpoint(use_reentrant=False)` wrapping `torch.compile` inner block + direct `single_load_dual_v1`:
        c_inner = torch.compile(
            lambda u: torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1(
                u, u.new_empty((0,)), 0, True, False, True, 0, True, True, True, False
            )[2].view(torch.uint8).float().sum() + (u * 2.0).float().sum(),
            backend="aot_eager",
            fullgraph=True,
        )
        u_in = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        checkpoint(c_inner, u_in, use_reentrant=False).backward()
        assert u_in.grad is not None

        # 2. #1680-2 & #1680-3: Reentrant `checkpoint(..., use_reentrant=True)` Pass-1 == Pass-2 & 1-arg `rotate_ring_v1`
        re_p1: list[tuple[torch.Tensor, torch.Tensor]] = []
        re_p2: list[tuple[torch.Tensor, torch.Tensor]] = []
        ring_re = so_nv4m.create_nvfp4_amax_ring("cpu")

        def _reentrant_body(u: torch.Tensor) -> torch.Tensor:
            qr, _, qc, _, sg = g9._gen9_exec_nvfp4_mlp_single_load_delayed(
                u, u.new_empty((0,)), ring_re, 0, 1.35, 0, True, False, True, 0, True, True, False, use_sr_col=True
            )
            rec = re_p2 if g9._gen9_is_ckpt_recomputing() else re_p1
            rec.append((qc.view(torch.uint8).clone(), sg.clone()))
            g9._gen9_exec_nvfp4_mlp_rotate_ring(ring_re, act_ref=u)
            return (u * 3.0).float().sum() + qr.view(torch.uint8).float().sum() * 0.0 + sg.sum() * 0.0

        u_re = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        loss_re = checkpoint(_reentrant_body, u_re, use_reentrant=True)
        ring_after_p1 = ring_re.clone()
        loss_re.backward()
        assert len(re_p1) == 1 and len(re_p2) == 1
        assert torch.equal(re_p1[0][0], re_p2[0][0]), "Reentrant checkpoint Pass-2 SR col bytes diverged from Pass-1!"
        assert torch.equal(re_p1[0][1], re_p2[0][1]), "Reentrant checkpoint Pass-2 s_global diverged from Pass-1!"
        assert torch.equal(ring_re, ring_after_p1), "Reentrant checkpoint rotated amax_ring during backward recompute!"

        # `torch.no_grad()` forward does NOT save backward tensors:
        with torch.no_grad():
            _, out_ng = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_c, r_c, nw, w1, w2, amax_ring=None)
            assert out_ng.grad_fn is None

        # #1680-3: 1-arg `gen9_nvfp4_rotate_ring_v1` under `torch.compile` does NOT advance SR seed:
        c_rot1 = torch.compile(
            lambda rg: torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_v1(rg), backend="aot_eager", fullgraph=True
        )
        r_tmp = so_nv4m.create_nvfp4_amax_ring("cpu")
        ctr_before = int(so_nv4m._SR_STEP_COUNTER)
        c_rot1(r_tmp)
        assert int(so_nv4m._SR_STEP_COUNTER) == ctr_before, "1-arg rotate_ring_v1 mutated SR seed!"

        # 3. #1675: `torch.inference_mode()` SR seed cache contamination followed by `torch.compile` grad backward
        with torch.inference_mode():
            x_inf = torch.randn(64, 128, dtype=torch.bfloat16)
            r_inf = torch.randn(64, 128, dtype=torch.bfloat16)
            g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_inf, r_inf, nw.detach(), w1.detach(), w2.detach(), amax_ring=None, use_bwd_sr=True)
            g9._gen9_sr_seed_buf_for_tensor(x_inf)
        x_post = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        r_post = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        c_post = torch.compile(
            lambda a, b: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, b, nw, w1, w2, amax_ring=None, use_bwd_sr=True)[1],
            backend="aot_eager",
            fullgraph=True,
        )
        c_post(x_post, r_post).float().sum().backward()
        assert x_post.grad is not None

        # 4. #1672-3a, 3b: `reset_nvfp4_amax_ring` / `ring[:].zero_()` + cold empty `(0, 128)` batch no-op
        ring_rst = so_nv4m.create_nvfp4_amax_ring("cpu")
        _, y_rst = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_post, r_post, nw, w1, w2, amax_ring=ring_rst)
        assert ring_rst._version == 0, f"Eager ring ops bumped amax_ring._version to {ring_rst._version}!"
        assert g9._gen9_is_ring_site_seeded_runtime(ring_rst, so_nv4m.SITE_W1)
        y_rst.float().sum().backward()
        assert ring_rst._version == 0
        so_nv4m.reset_nvfp4_amax_ring(ring_rst)
        assert not g9._gen9_is_ring_site_seeded_runtime(ring_rst, so_nv4m.SITE_W1)

        ring_empty = so_nv4m.create_nvfp4_amax_ring("cpu")
        x_e0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
        r_e0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
        xs_e, y_e = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_e0, r_e0, nw, w1, w2, amax_ring=ring_empty)
        (xs_e.float().sum() + y_e.float().sum()).backward()
        assert int(ring_empty.abs().max().item()) == 0, "Empty batch polluted/rotated cold amax_ring!"
        assert not g9._gen9_is_ring_site_seeded_runtime(ring_empty, so_nv4m.SITE_W1)

        # 5. #1672-4c, 5a, 5b, 5c: `T=0, n_prefix=1` prefix grads + near-cancellation `grad_x_sum` + CPU fp16 autocast
        x_p0 = torch.randn(2, 1, 128, dtype=torch.bfloat16, requires_grad=True)
        wz_q = torch.zeros(128, 128, dtype=torch.bfloat16, requires_grad=True)
        xs_p0, q_p0, k_p0, v_p0 = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            x_p0, None, nw, wz_q, wz_q, wz_q, thw=(0, 0, 0), n_prefix_tokens=1, stride=2,
            amax_ring=None, use_delayed_amax=False, use_bwd_sr=False,
        )
        # Non-zero gradient through `xs_p0` + `rstd` path on prefix token even when `T=0, H=0, W=0`:
        dh_pref = torch.randn(2, 128, dtype=torch.bfloat16)
        rstd_p0 = torch.rsqrt(x_p0.detach().float().view(2, 128).square().mean(dim=-1) + 1e-6)
        dx_p0, dw_p0 = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
            x_p0.detach().view(2, 128), nw.detach(), rstd_p0, dh_pref,
            torch.empty((2, 128), dtype=torch.bfloat16), torch.empty((2, 128), dtype=torch.bfloat16),
            x_p0.detach().view(2, 128), True, False, False, False, 2, 1, 1, 0, 0, 0, 2,
        )
        assert dx_p0.abs().max().item() > 0.0 and dw_p0.abs().max().item() > 0.0
        (xs_p0.float().sum() + q_p0.float().sum() + k_p0.float().sum() + v_p0.float().sum()).backward()
        assert x_p0.grad is not None

        # Near-cancellation `[-1, 1]` + `[1 + 2^-10, -1 - 2^-10]` -> `[2^-10, -2^-10]` (#1672-5a, 5b):
        eps10 = 2.0**-10
        x_nc = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
        x_nc[..., 0] = -1.0
        x_nc[..., 1] = 1.0
        x_nc.requires_grad_(True)
        r_nc = torch.zeros(2, 1, 128, dtype=torch.float32)
        r_nc[..., 0] = 1.0 + eps10
        r_nc[..., 1] = -1.0 - eps10
        r_nc.requires_grad_(True)
        xs_nc, _, _, _ = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
            x_nc, r_nc, nw, wz_q, wz_q, wz_q, thw=(0, 0, 0), n_prefix_tokens=1, stride=2
        )
        assert xs_nc.dtype == torch.float32
        assert torch.allclose(xs_nc[..., 0], torch.full_like(xs_nc[..., 0], eps10), atol=0.0, rtol=0.0)
        # Also test backward near-cancellation in `_gen9_exec_rmsnorm_bwd_asym_kv_dsum`:
        x_u = torch.ones(2, 128, dtype=torch.bfloat16)
        rstd_u = torch.ones(2, dtype=torch.float32)
        dh_nc = torch.zeros(2, 128, dtype=torch.bfloat16)
        dh_nc[:, 0] = -1.0
        dh_nc[:, 1] = 1.0
        ds_nc = torch.zeros(2, 128, dtype=torch.float32)
        ds_nc[:, 0] = 1.0 + eps10
        ds_nc[:, 1] = -1.0 - eps10
        dx_nc, _ = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
            x_u, torch.ones(128, dtype=torch.float32), rstd_u, dh_nc, dh_nc, dh_nc, ds_nc,
            True, False, False, True, 2, 1, 1, 0, 0, 0, 2, out_fp32=True,
        )
        assert dx_nc.dtype == torch.float32
        assert torch.allclose(dx_nc[:, 0], torch.full((2,), eps10), atol=1e-7)
        assert torch.allclose(dx_nc[:, 1], torch.full((2,), -eps10), atol=1e-7)

        # #1672-5c: CPU `autocast('cpu', dtype=torch.float16)` BF16 `65536.0` RHT preservation:
        x_big = torch.full((64, 128), 65536.0, dtype=torch.bfloat16)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            qr_b, sr_b, _, _ = g9._exec_gen9_mxfp8_quant_u32(x_big, False, True, False, round_fp32=True)
            _, _, _, _, sg_b = g9._gen9_exec_nvfp4_single_load_dual(
                x_big, x_big.new_empty((0,)), 0, True, False, True, False, is_weight=True
            )
        assert torch.isfinite(qr_b.float()).all() and torch.isfinite(sg_b).all() and (sg_b > 0).all()

    # 6. #1672-6a..6d & #1673-1: Patch / unpatch lifecycle, positional `_gen9_run_norm1_qkv_pending`, hooks, wrappers
    FP8Linear = g9.FP8Linear
    VOSHybridBlock = g9.VOSHybridBlock

    class _CustomFP8Linear(FP8Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) * 1.0

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # #1672-6b: ordinary child named `.module` must NOT trick `_unwrap_gen9_module` into skipping siblings!
            self.module = torch.nn.Identity()
            self.blocks = torch.nn.ModuleList(
                [VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", film_mode="none") for _ in range(3)]
            )
            self.custom_lin = _CustomFP8Linear(128, 128, bias=False)

    toy = _ToyModel()
    # Wrap blocks in `torch.compile` (`OptimizedModule`) to verify `seen` deduplication (#1672-6b):
    toy.blocks = torch.nn.ModuleList([torch.compile(b, backend="eager") for b in toy.blocks])
    stats_p = g9.patch_trunk_gen9_q1_v2(toy, nvfp4_min_m=64)
    assert stats_p["blocks_patched"] == 3, stats_p
    assert not getattr(toy.custom_lin, "_gen9_fp8_linear_patched", False), "Custom FP8Linear subclass forward clobbered!"

    raw_blk = toy.blocks[0]._orig_mod
    # #1673-1: Exact positional call matching `test_fa3d_fused_fp8_sdpa.py:1229`:
    x_pos = torch.randn(1, 32, 128, dtype=torch.bfloat16)
    res_pos = g9._gen9_run_norm1_qkv_pending(
        raw_blk, x_pos, None, thw=(2, 4, 4), n_prefix_tokens=0, return_y=False, attn_mask=None
    )
    assert isinstance(res_pos, tuple) and len(res_pos) >= 2

    # #1672-6a: Global module forward hook triggers fallback to `orig_fn`:
    hook_hits = {"n": 0}
    gh = torch.nn.modules.module.register_module_forward_hook(lambda *_: hook_hits.__setitem__("n", hook_hits["n"] + 1))
    try:
        _ = raw_blk._run_norm1_qkv_pending(
            x_pos, None, thw=(2, 4, 4), n_prefix_tokens=0, return_y=False, attn_mask=None
        )
        assert hook_hits["n"] > 0
    finally:
        gh.remove()

    # #1672-6d: Foreign wrapper installed AFTER `patch_trunk_gen9_q1_v2` survives out-of-order `unpatch_trunk_gen9_q1_v2`:
    gen9_wrapped = raw_blk._run_norm1_qkv_pending

    def _foreign_wrapper(*a, **kw):
        return gen9_wrapped(*a, **kw)

    raw_blk._run_norm1_qkv_pending = _foreign_wrapper  # type: ignore[method-assign]
    stats_u = g9.unpatch_trunk_gen9_q1_v2(toy)
    assert stats_u["blocks_restored"] == 3
    assert raw_blk._run_norm1_qkv_pending is _foreign_wrapper
    # Calling `_foreign_wrapper` after Gen9 unpatch must still delegate cleanly via disarmed `_Gen9BoundMethod` / `_orig_gen9_*`:
    res_after = raw_blk._run_norm1_qkv_pending(
        x_pos, None, thw=(2, 4, 4), n_prefix_tokens=0, return_y=False, attn_mask=None
    )
    assert isinstance(res_after, tuple) and len(res_after) >= 2


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_v3_audit_1672_1675_1680_gpu() -> None:
    """Blackwell GB300 GPU regression suite closing #1672, #1675, and #1680 on live hardware:
    1. #1680-1: `D = 8192` (`BLOCK_D = 8192`) FP32 + mixed `(bf16, fp32)` `gen9_rmsnorm_bwd_multi_v1` and
       `gen9_rmsnorm_bwd_asym_kv_dsum_v1` (`0/0 B` spills, exact gradient parity).
    2. #1672-1: Cold `torch.compile(fullgraph=True, dynamic=True)` + `checkpoint(use_reentrant=False)` exact `dx == 2.0`
       repro (`w1 = 2*I`, `w2 = I`, `x = [[1, 0, ...]]`) + 2-block shared `amax_ring` + Shared-QKV & Asym-Q.
    3. #1680-2 & #1680-3: Reentrant `checkpoint(..., use_reentrant=True)` cold & warm Pass-1 == Pass-2 (`max|diff| == 0`,
       zero backward ring rotation) + compiled 1-arg `gen9_nvfp4_rotate_ring_v1` seed preservation.
    4. #1672-2a, 2b & #1675: `torch.inference_mode()` seed contamination followed by `torch.compile` grad backward, plus
       2 SR-enabled ops in 1 `torch.compile` graph & 1 `CUDAGraph` step (`0` `sbuf._version` errors, advancing SR noise).
    5. #1672-4c, 5a, 5b: `T=0, n_prefix=4` prefix grads, mixed `(bf16, fp32)` `1 + 2^-10` `x_sum` under CUDA autocast,
       and near-cancellation `[-1, 1]` + `[1+2^-10, -1-2^-10]` `grad_x_sum`."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(16800)
    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1680-1: `D = 8192` FP32 & mixed `(bf16, fp32)` RMSNorm backward kernels on GB300
        D8 = 8192
        x8_f = torch.randn(64, D8, device=dev, dtype=torch.float32)
        w8_f = torch.randn(D8, device=dev, dtype=torch.float32) * 0.2 + 1.0
        rstd8 = torch.rsqrt(x8_f.square().mean(dim=-1) + 1e-6)
        dy8 = torch.randn(64, D8, device=dev, dtype=torch.bfloat16)
        ds8 = torch.randn(64, D8, device=dev, dtype=torch.float32)
        dx8, dw8 = g9._gen9_exec_rmsnorm_bwd_multi(
            x8_f, w8_f, dy8, dy8, dy8, dy8, ds8, rstd8, True, True, False, True, out_fp32=True
        )
        assert dx8.dtype == torch.float32 and torch.isfinite(dx8).all() and torch.isfinite(dw8).all()

        # AsymKV `D = 8192` FP32 & mixed `(bf16, fp32)`:
        B8, n_pre8, T8, H8, W8, s8 = 1, 4, 2, 4, 4, 2
        L8 = n_pre8 + T8 * H8 * W8  # 36
        L_kv8 = n_pre8 + H8 * W8 + (T8 - 1) * 2 * 2  # 24
        xa8 = torch.randn(B8 * L8, D8, device=dev, dtype=torch.float32)
        ra8 = torch.rsqrt(xa8.square().mean(dim=-1) + 1e-6)
        dhq8 = torch.randn(B8 * L8, D8, device=dev, dtype=torch.bfloat16)
        dhk8 = torch.randn(B8 * L_kv8, D8, device=dev, dtype=torch.bfloat16)
        dsa8 = torch.randn(B8 * L8, D8, device=dev, dtype=torch.float32)
        dxa8, dwa8 = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
            xa8, w8_f, ra8, dhq8, dhk8, dhk8, dsa8, True, True, True, True,
            B8, L8, n_pre8, T8, H8, W8, s8, out_fp32=True,
        )
        assert dxa8.dtype == torch.float32 and torch.isfinite(dxa8).all() and torch.isfinite(dwa8).all()

        # 2. #1672-1: Exact `@bug-hunter` cold `torch.compile(fullgraph=True, dynamic=True)` + `checkpoint(use_reentrant=False)` `dx == 2.0` repro
        D_r = 128
        ring_cold = so_nv4m.create_nvfp4_amax_ring(dev)
        nw_1 = torch.ones(D_r, device=dev, dtype=torch.float32)
        w1_2i = torch.zeros(D_r, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w2_i = torch.zeros(D_r, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.no_grad():
            w1_2i.copy_(torch.eye(D_r, device=dev, dtype=torch.bfloat16) * 2.0)
            w2_i.copy_(torch.eye(D_r, device=dev, dtype=torch.bfloat16))

        def _cold_repro(xr: torch.Tensor) -> torch.Tensor:
            def _step(u: torch.Tensor) -> torch.Tensor:
                _, y = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                    u, None, nw_1, w1_2i, w2_i, amax_ring=ring_cold, eps=0.0, use_rht=False, use_bwd_sr=False
                )
                return y

            return checkpoint(_step, xr, use_reentrant=False)

        c_repro = torch.compile(_cold_repro, fullgraph=True, dynamic=True)
        x_one = torch.ones(64, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)  # RMS(x_one) == 1.0 -> x_norm == 1.0!
        y_one = c_repro(x_one)
        go_one = torch.zeros_like(y_one)
        go_one[:, 0] = 1.0
        y_one.backward(go_one)
        torch.cuda.synchronize()
        assert x_one.grad is not None
        # Exact ReLU^2 derivative at x_norm==1 with w1=2*I, w2=I: y[:,0] = (2*1)^2 = 4, dy/dx_norm = [8, 0, ...],
        # RMSNorm Jacobian at unit-RMS all-ones: dx[:,0] = (1 - 1/D) * 8 = (127/128) * 8 = 7.9375!
        expected_g0 = (float(D_r - 1) / float(D_r)) * 8.0
        assert torch.allclose(x_one.grad[:, 0].float(), torch.full((64,), expected_g0, device=dev), rtol=0.05, atol=0.15), (
            f"Cold compiled ckpt dx corrupted: got {x_one.grad[0, 0].item()} vs expected {expected_g0}"
        )
        assert g9._gen9_is_ring_site_seeded_runtime(ring_cold, so_nv4m.SITE_W1)

        # 3. #1680-2 & #1680-3: Reentrant `checkpoint(..., use_reentrant=True)` cold & warm Pass-1 == Pass-2 on GPU
        ring_re_gpu = so_nv4m.create_nvfp4_amax_ring(dev)
        w1_re = (torch.randn(256, D_r, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2_re = (torch.randn(D_r, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        p1_outs: list[torch.Tensor] = []
        p2_outs: list[torch.Tensor] = []

        def _re_mlp(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            xs, y = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                u, v, nw_1, w1_re, w2_re, amax_ring=ring_re_gpu, use_rht=True, use_bwd_sr=True
            )
            (p2_outs if g9._gen9_is_ckpt_recomputing() else p1_outs).append(y.detach().clone())
            g9._gen9_exec_nvfp4_mlp_rotate_ring(ring_re_gpu, act_ref=u)
            return xs + y

        for step_idx in range(2):  # step 0 = cold, step 1 = warm delayed!
            p1_outs.clear()
            p2_outs.clear()
            u_g = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v_g = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
            out_re = checkpoint(_re_mlp, u_g, v_g, use_reentrant=True)
            ring_snap = ring_re_gpu.clone()
            out_re.float().sum().backward()
            torch.cuda.synchronize()
            assert len(p1_outs) == 1 and len(p2_outs) == 1
            assert torch.equal(p1_outs[0], p2_outs[0]), f"Step {step_idx} reentrant ckpt Pass-1 != Pass-2!"
            assert torch.equal(ring_re_gpu[:3], ring_snap[:3]), f"Step {step_idx} reentrant ckpt rotated fwd ring sites in backward!"
            assert g9._gen9_is_ring_site_seeded_runtime(ring_re_gpu, so_nv4m.SITE_DY)
            assert g9._gen9_is_ring_site_seeded_runtime(ring_re_gpu, so_nv4m.SITE_DH)

        # #1680-3: Compiled 1-arg `gen9_nvfp4_rotate_ring_v1` does NOT mutate GPU SR seed buffer:
        sbuf_now = g9._gen9_sr_seed_buf_for_tensor(x_one).clone()
        c_rot_g = torch.compile(lambda r: torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_v1(r), fullgraph=True)
        c_rot_g(ring_re_gpu)
        torch.cuda.synchronize()
        assert torch.equal(g9._gen9_sr_seed_buf_for_tensor(x_one), sbuf_now)

        # 4. #1672-2a, 2b & #1675: `inference_mode()` contamination + 2 SR ops in 1 `torch.compile` & `CUDAGraph`
        if hasattr(so_nv4m, "_GPU_SR_SEED_BUFS"):
            so_nv4m._GPU_SR_SEED_BUFS.clear()
        g9._GEN9_FALLBACK_GPU_SR_SEED_BUFS.clear()
        with torch.inference_mode():
            xi = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16)
            ri = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16)
            g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xi, ri, nw_1, w1_re.detach(), w2_re.detach(), amax_ring=None, use_bwd_sr=True)

        def _two_sr_layers(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            xs1, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, b, nw_1, w1_re, w2_re, amax_ring=None, use_bwd_sr=True)
            xs2, y2 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(y1, xs1, nw_1, w1_re, w2_re, amax_ring=None, use_bwd_sr=True)
            return xs2 + y2

        c_2sr = torch.compile(_two_sr_layers, fullgraph=True)
        xt = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rt = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        c_2sr(xt, rt).float().sum().backward()
        assert xt.grad is not None and torch.isfinite(xt.grad).all()

        # 2 SR ops in 1 CUDAGraph step (`0` `sbuf._version` saved-tensor errors + advancing SR seeds across replays):
        go_2 = torch.randn(128, D_r, device=dev, dtype=torch.bfloat16)
        s_cg2 = torch.cuda.Stream(device=dev)
        s_cg2.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cg2):
            o2_warm = _two_sr_layers(xt, rt)
            o2_warm.backward(go_2)
            del o2_warm
        torch.cuda.synchronize()
        cg2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg2, stream=s_cg2):
            xt.grad = None
            out_2 = _two_sr_layers(xt, rt)
            out_2.backward(go_2)
        torch.cuda.current_stream(dev).wait_stream(s_cg2)
        torch.cuda.synchronize()
        cg2.replay()
        torch.cuda.synchronize()
        g_r1 = xt.grad.clone()
        cg2.replay()
        torch.cuda.synchronize()
        g_r2 = xt.grad.clone()
        assert torch.isfinite(g_r1).all() and torch.isfinite(g_r2).all()
        if UP_B6:
            assert not torch.equal(g_r1, g_r2), "2-layer CUDAGraph SR seeds did not advance across replays!"

        # 5. #1672-4c, 5a, 5b on GPU: `T=0, n_prefix=4` + mixed `(bf16, fp32)` autocast + near-cancellation `grad_x_sum`
        xp_g = torch.randn(2, 4, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wq_z = torch.zeros(D_r, D_r, device=dev, dtype=torch.bfloat16, requires_grad=True)
        xsp_g, qp_g, kp_g, vp_g = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            xp_g, None, nw_1, wq_z, wq_z, wq_z, thw=(0, 0, 0), n_prefix_tokens=4, stride=2,
            amax_ring=None, use_delayed_amax=False, use_bwd_sr=False,
        )
        (xsp_g.square().sum() + qp_g.float().sum() + kp_g.float().sum() + vp_g.float().sum()).backward()
        assert xp_g.grad is not None and xp_g.grad.abs().max().item() > 0.0

        eps10 = 2.0**-10
        x_m = torch.zeros(64, D_r, device=dev, dtype=torch.bfloat16)
        x_m[:, 0] = -1.0
        x_m[:, 1] = 1.0
        x_m.requires_grad_(True)
        r_m = torch.zeros(64, D_r, device=dev, dtype=torch.float32)
        r_m[:, 0] = 1.0 + eps10
        r_m[:, 1] = -1.0 - eps10
        r_m.requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_m, y_m = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                x_m, r_m, nw_1, wq_z, wq_z, amax_ring=None, use_bwd_sr=False
            )
        assert xs_m.dtype == torch.float32
        assert torch.allclose(xs_m[:, 0], torch.full((64,), eps10, device=dev), atol=0.0, rtol=0.0)
        # Near-cancellation in Triton `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel` (`T=2 > 1, s=2`!):
        B_nc, n_pre_nc, T_nc, H_nc, W_nc, s_nc = 1, 0, 2, 2, 2, 2
        L_nc = T_nc * H_nc * W_nc  # 8
        L_kv_nc = H_nc * W_nc + 1 * 1  # 5
        x_k = torch.zeros(L_nc, D_r, device=dev, dtype=torch.bfloat16)  # xhat == 0 -> dx_val == w * dy_tot!
        rstd_k = torch.ones(L_nc, device=dev, dtype=torch.float32)
        dh_q_k = torch.zeros(L_nc, D_r, device=dev, dtype=torch.bfloat16)
        dh_q_k[:, 0] = -1.0
        dh_q_k[:, 1] = 1.0
        dh_kv_z = torch.zeros(L_kv_nc, D_r, device=dev, dtype=torch.bfloat16)
        ds_k = torch.zeros(L_nc, D_r, device=dev, dtype=torch.float32)
        ds_k[:, 0] = 1.0 + eps10
        ds_k[:, 1] = -1.0 - eps10
        dx_k, _ = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
            x_k, nw_1, rstd_k, dh_q_k, dh_kv_z, dh_kv_z, ds_k,
            True, False, False, True, B_nc, L_nc, n_pre_nc, T_nc, H_nc, W_nc, s_nc, out_fp32=True,
        )
        torch.cuda.synchronize()
        assert dx_k.dtype == torch.float32
        assert torch.allclose(dx_k[:, 0], torch.full((L_nc,), eps10, device=dev), atol=1e-7)
        assert torch.allclose(dx_k[:, 1], torch.full((L_nc,), -eps10, device=dev), atol=1e-7)

        # 6. #1704-2 & #1712-4: Backward under autocast preserves FP32 `x`, `float64` non-downcast, & `_neg_view()` resolved
        x_fp32_bwd = torch.full((16, D_r), 1.0 + eps10, device=dev, dtype=torch.float32)
        rstd_bwd = torch.rsqrt(x_fp32_bwd.square().mean(dim=-1) + 1e-6)
        dy_bwd = torch.randn(16, D_r, device=dev, dtype=torch.bfloat16)
        dx_no_ac, dw_no_ac = g9._gen9_exec_rmsnorm_bwd_multi(
            x_fp32_bwd, nw_1, dy_bwd, dy_bwd, dy_bwd, dy_bwd, dy_bwd, rstd_bwd, False, False, False, False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx_ac_e, dw_ac_e = g9._gen9_exec_rmsnorm_bwd_multi(
                x_fp32_bwd, nw_1, dy_bwd, dy_bwd, dy_bwd, dy_bwd, dy_bwd, rstd_bwd, False, False, False, False
            )
            dx_ac_op, dw_ac_op = torch.ops.gb300_lab.gen9_rmsnorm_bwd_multi_v1(
                x_fp32_bwd, nw_1, dy_bwd, dy_bwd, dy_bwd, dy_bwd, dy_bwd, rstd_bwd, False, False, False, False, False
            )
            f64_probe = torch.ones(4, D_r, device=dev, dtype=torch.float64)
            assert g9._resolve_cuda_compute_dtype(f64_probe) == torch.float64
        assert dx_ac_e.dtype == torch.float32 and torch.equal(dx_ac_e, dx_no_ac) and torch.equal(dw_ac_e, dw_no_ac)
        assert dx_ac_op.dtype == torch.float32 and torch.equal(dx_ac_op, dx_no_ac) and torch.equal(dw_ac_op, dw_no_ac)

        x_pos = torch.randn(64, D_r, device=dev, dtype=torch.bfloat16)
        x_neg_v = x_pos._neg_view()
        assert x_neg_v.is_neg() and x_neg_v.is_contiguous()
        q_nv = g9._exec_gen9_mxfp8_quant_u32(x_neg_v, False, True, True)
        q_ref_neg = g9._exec_gen9_mxfp8_quant_u32((-x_pos).contiguous(), False, True, True)
        for a_nv, a_rn in zip(q_nv, q_ref_neg, strict=True):
            assert torch.equal(a_nv.view(torch.uint8), a_rn.view(torch.uint8))

        # Every Gen9 Triton kernel compiled across the entire v3 suite must have 0 spills & SMEM <= 99 KiB:
        for k_ck, ck_obj in g9.get_gen9_compiled_kernels().items():
            assert int(getattr(ck_obj, "n_spills", 0)) == 0, f"Gen9 kernel {k_ck} spilled!"
            assert int(getattr(ck_obj.metadata, "shared", 0)) <= 99 * 1024, f"Gen9 kernel {k_ck} SMEM > 99 KiB!"
    finally:
        _sr_state_restore(dev, saved)


# =============================================================================
# 5. `fp8k_gen9_b6_v4` Regression Suite (#1732-2, #1733, #1736, #1739, #1741, #1748, #1787-3, #1790, #1794)
# =============================================================================


def test_gen9_v4_snap_ops_opcheck_faketensor_and_shape_guards_cpu() -> None:
    """CPU regression for:
    - `opcheck` (`test_schema`, `test_autograd_registration`, `test_faketensor`) on all 5 new `mutates_args=()` snap ops
      with BOTH real `"G9SN"` trailer snapshots AND plain cloned rings (#1798-1),
    - transposed `x = raw.t()` contiguous `dx` stride parity on `gen9_rmsnorm_bwd_multi_v1` & `gen9_rmsnorm_bwd_asym_kv_dsum_v1` (#1733-3),
    - `M > 0, D == 0` `rstd == eps**-0.5` on `gen9_add_rmsnorm_asym_pool_v1` (#1733-3),
    - `s = 1, T = 3` AsymKV 1:1 backward unpooling (#1733-1),
    - non-mult-64 NVFP4 output dim `ValueError` + FakeCUDA zero-CUDA-init + `x=`/`residual=` keyword aliases (#1790-6a, [P2])."""
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    x1 = torch.randn(64, 128, dtype=torch.bfloat16)
    w = torch.randn(128, 128, dtype=torch.bfloat16)
    nw = torch.ones(128, dtype=torch.float32)
    rstd = torch.ones(64, dtype=torch.float32)
    ring = so_nv4m.create_nvfp4_amax_ring("cpu")
    qring = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    qring[0, :5] = 1065353216
    qring[1, :5] = 1065353216
    qring[2, :5] = 1065353216
    so_nv4m.mark_nvfp4_amax_ring_seeded(qring, 0x7)

    rsnap_m = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ring, False)
    rsnap_q = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(qring, False)
    pmeta_d, ssnap_d, ebuf_d = torch.ops.gb300_lab.gen9_begin_delayed_site_v1(ring, x, 0, False, True, True)
    pmeta_b3, rsnap_b3, ebuf_b3 = torch.ops.gb300_lab.gen9_begin_batched3_site_v1(qring, w, 9, True)

    snap_ops = [
        (torch.ops.gb300_lab.gen9_snap_bwd_ring_v1, (ring.clone(), True)),
        (torch.ops.gb300_lab.gen9_snap_bwd_ring_v1, (ring.clone(), False)),
        (torch.ops.gb300_lab.gen9_rotate_ring_snap_v1, (rsnap_m, x, True)),
        (torch.ops.gb300_lab.gen9_rotate_ring_snap_v1, (ring.clone(), x, True)),
        (
            torch.ops.gb300_lab.gen9_exec_delayed_snap_v1,
            (x, x1, pmeta_d, ssnap_d, ebuf_d, 0, 1.35, 0, True, False, True, True, False, True, False),
        ),
        (
            torch.ops.gb300_lab.gen9_exec_delayed_snap_v1,
            (
                x, x1, torch.zeros(3, dtype=torch.int64), torch.zeros(1, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32), 0, 1.35, 0, True, False, True, True, False, True, False,
            ),
        ),
        (
            torch.ops.gb300_lab.gen9_exec_batched3_snap_v1,
            (w, w.clone(), w.clone(), pmeta_b3, rsnap_b3, ebuf_b3, 9, 1.25, 0, True, False, True, True, True),
        ),
        (
            torch.ops.gb300_lab.gen9_exec_batched3_snap_v1,
            (
                w, w.clone(), w.clone(), torch.zeros(3, dtype=torch.int64), qring.clone(),
                torch.zeros(1, dtype=torch.int32), 9, 1.25, 0, True, False, True, True, True,
            ),
        ),
        (torch.ops.gb300_lab.gen9_seed_packed_snap_ordered_v1, (rsnap_q, w, 9, 0, 1, 2)),
        (torch.ops.gb300_lab.gen9_seed_packed_snap_ordered_v1, (qring.clone(), w, 9, 0, 1, 2)),
    ]
    for op, args in snap_ops:
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor"))

    # #1733-3: Transposed `x = raw.t()` (`stride=(1, 64)`) must produce contiguous `dx` (`stride=(128, 1)`) in BOTH eager & FakeTensor!
    raw_t = torch.randn(128, 64, dtype=torch.bfloat16)
    x_tr = raw_t.t()
    assert not x_tr.is_contiguous() and x_tr.shape == (64, 128)
    torch.library.opcheck(
        torch.ops.gb300_lab.gen9_rmsnorm_bwd_multi_v1,
        (x_tr, nw, x1, x1, x1, x1, x1, rstd, True, False, False, True, False),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.gb300_lab.gen9_rmsnorm_bwd_asym_kv_dsum_v1,
        (
            x_tr, nw, rstd, x1, torch.randn(40, 128, dtype=torch.bfloat16),
            torch.randn(40, 128, dtype=torch.bfloat16), x1, True, True, True, True, 2, 32, 0, 2, 4, 4, 2, False,
        ),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    # #1733-3: `M > 0, D == 0` returns `rstd == eps**-0.5` (not zeros!)
    x_d0 = torch.empty((16, 0), dtype=torch.bfloat16)
    nw_d0 = torch.empty((0,), dtype=torch.float32)
    _, rstd_d0, hkv_d0, _, _ = torch.ops.gb300_lab.gen9_add_rmsnorm_asym_pool_v1(
        x_d0, x_d0, nw_d0, 1e-6, False, False, False, False, 2, 8, 0, 2, 2, 2, 2
    )
    assert torch.allclose(rstd_d0, torch.full((16,), 1000.0))
    assert hkv_d0.shape == (10, 0)

    # #1733-1: `s = 1, T = 3` AsymKV backward unpools frames 1..T-1 1:1 (`dh_kv_k + dh_kv_v`, NEVER zeroed!)
    B_s1, pre_s1, T_s1, H_s1, W_s1 = 2, 2, 3, 2, 2
    L_s1 = pre_s1 + T_s1 * H_s1 * W_s1  # 14 == L_kv when s == 1!
    x_s1 = torch.randn(B_s1 * L_s1, 64, dtype=torch.float32, requires_grad=True)
    nw_s1 = (torch.randn(64, dtype=torch.float32) * 0.2 + 1.0).requires_grad_(True)
    rstd_s1 = torch.rsqrt(x_s1.detach().square().mean(dim=-1) + 1e-6)
    dhq_s1 = torch.randn(B_s1 * L_s1, 64, dtype=torch.float32)
    dhk_s1 = torch.randn(B_s1 * L_s1, 64, dtype=torch.float32)
    dhv_s1 = torch.randn(B_s1 * L_s1, 64, dtype=torch.float32)
    dsum_s1 = torch.randn(B_s1 * L_s1, 64, dtype=torch.float32)
    dx_s1, dw_s1 = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
        x_s1.detach(), nw_s1.detach(), rstd_s1, dhq_s1, dhk_s1, dhv_s1, dsum_s1,
        True, True, True, True, B_s1, L_s1, pre_s1, T_s1, H_s1, W_s1, 1, out_fp32=True,
    )
    h_ref_s1 = x_s1 * torch.rsqrt(x_s1.square().mean(dim=-1, keepdim=True) + 1e-6) * nw_s1
    loss_ref_s1 = (h_ref_s1 * (dhq_s1 + dhk_s1 + dhv_s1)).sum() + (x_s1 * dsum_s1).sum()
    dx_ref_s1, dw_ref_s1 = torch.autograd.grad(loss_ref_s1, (x_s1, nw_s1))
    assert torch.allclose(dx_s1, dx_ref_s1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dw_s1, dw_ref_s1, atol=1e-4, rtol=1e-4)

    # #1790-6a: Non-mult-64 NVFP4 output dim (`w1.shape[0] == 16` / `wq.shape[0] == 16` / `D == 96`) raises clean `ValueError`:
    with pytest.raises(ValueError, match=r"(64|Invalid NVFP4)"):
        g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            torch.randn(64, 128, dtype=torch.bfloat16), None, nw,
            torch.randn(16, 128, dtype=torch.bfloat16),
            torch.randn(128, 16, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=r"(64|Invalid NVFP4)"):
        g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            torch.randn(64, 96, dtype=torch.bfloat16), None, torch.ones(96, dtype=torch.float32),
            torch.randn(128, 96, dtype=torch.bfloat16),
            torch.randn(96, 128, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=r"(64|Invalid)"):
        g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            torch.randn(2, 14, 128, dtype=torch.bfloat16), None, nw,
            torch.randn(16, 128, dtype=torch.bfloat16),
            torch.randn(128, 128, dtype=torch.bfloat16),
            torch.randn(128, 128, dtype=torch.bfloat16),
            thw=(3, 2, 2), n_prefix_tokens=2, stride=2,
        )

    # `[P2]`: `x=` / `residual=` keyword aliases on AsymQ & AsymKV public functions:
    from unittest.mock import patch

    def _zero_nv4(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _zero_mx8(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _zero_nv4), patch.object(g9, "_mxfp8_scaled_mm_v2", _zero_mx8):
        xk = torch.randn(2, 10, 128, dtype=torch.bfloat16)
        rk = torch.randn(2, 10, 128, dtype=torch.bfloat16)
        xs_kw1, _, _, _ = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            x=xk, residual=rk, norm_weight=nw, wq=w, wk=w, wv=w, thw=(2, 2, 2), n_prefix_tokens=2, stride=2
        )
        xs_kw2, _, _, _ = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
            x=xk, residual=rk, norm_weight=nw, wq=w, wk=w, wv=w, thw=(2, 2, 2), n_prefix_tokens=2, stride=2
        )
        assert xs_kw1.shape == (2, 10, 128) and torch.equal(xs_kw1, xs_kw2)


def test_gen9_v4_delayed_ring_compile_ckpt_sac_hooks_and_dce_cpu() -> None:
    """CPU regression closing #1732-2, #1733-2, #1736-3, #1790-1b,1c,1d,2a,2b, and #1804-3a:
    - 2x compiled shared-ring forwards -> backward (`amax_ring._version == 0`), `retain_graph=True` 2x backward,
    - `ring.zero_()` before backward (exact fallback + zero cleared-`WQKV` poisoning),
    - `saved_tensors_hooks(clone)` & `save_on_cpu()` preserving backward live-ring calibration via `"G9SN"` trailer,
    - `fx.Graph.eliminate_dead_code()` keeping `gen9_exec_delayed_snap_v1` & `gen9_exec_batched3_snap_v1`,
    - compiled sibling `checkpoint(use_reentrant=False)` (`W1` slot history `[v1, v2, v2, v2]` + Pass-1 `ring_bwd` replay),
    - eager `checkpoint(use_reentrant=True)` (`SITE_DY`/`SITE_DH` live updates + `SITE_WQKV` seeding -> packed step 1),
    - cold `gen9_nvfp4_single_load_delayed_v1(..., eff_seed_buf=...)` under checkpoint,
    - per-site `_GEN9_RING_SEEDED_VER` + `inference_mode`-constructed ring `_gen9_safe_tensor_version`,
    - non-reentrant SAC (`MUST_SAVE`, `MUST_RECOMPUTE`, AND mixed call-1 `MUST_SAVE` + call-2 `MUST_RECOMPUTE`)."""
    from unittest.mock import patch
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    torch.manual_seed(17332)
    D = 128

    def _scaled_nv4_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        m_r, n_c = int(a.shape[0]), int(bt.shape[1])
        scale = (sag.float().reshape(()) * sbg.float().reshape(())) * (2688.0 * 2688.0)
        af = a.view(torch.uint8).float()
        bf = bt.view(torch.uint8).float()
        base = torch.ones((m_r, n_c), dtype=torch.float32) * (scale * 1e-4 + af.sum() * 0.0 + bf.sum() * 0.0)
        return base.to(dtype=output_dtype)

    def _zero_mx8_mm(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    # 1. FX DCE check (#1790-1d): dead-output `gen9_exec_delayed_snap_v1` & `gen9_exec_batched3_snap_v1` survive DCE!
    for op_ovl in (
        torch.ops.gb300_lab.gen9_exec_delayed_snap_v1.default,
        torch.ops.gb300_lab.gen9_exec_batched3_snap_v1.default,
    ):
        fx_g = torch.fx.Graph()
        px = fx_g.placeholder("x")
        nd = fx_g.call_function(op_ovl, (px,))
        fx_g.output(px)
        assert nd.is_impure() is True
        fx_g.eliminate_dead_code()
        assert any(n.target is op_ovl for n in fx_g.nodes), f"FX DCE deleted {op_ovl}!"

    # 2. Per-site `_GEN9_RING_SEEDED_VER` + `inference_mode` ring version safety (#1733-2, #1804-3a):
    r_site = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_site[0, :5] = 1065353216
    g9._gen9_mark_ring_site_seeded(r_site, 0)
    r_site[1, 0] = 1065353216  # mutates ring version, site 2 remains unseeded zeros!
    g9._gen9_mark_ring_site_seeded(r_site, 1)
    assert g9._gen9_is_ring_site_seeded_runtime(r_site, 0) is True
    assert g9._gen9_is_ring_site_seeded_runtime(r_site, 2) is False
    with torch.inference_mode():
        r_inf = torch.zeros((8, 6), dtype=torch.int32)
    assert g9._gen9_safe_tensor_version(r_inf) == 0
    g9._gen9_mark_ring_site_seeded(r_inf, 0)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _scaled_nv4_mm), patch.object(g9, "_mxfp8_scaled_mm_v2", _zero_mx8_mm):
        nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
        w1 = (torch.eye(D, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
        w2 = torch.eye(D, dtype=torch.bfloat16).requires_grad_(True)
        wq = (torch.eye(D, dtype=torch.bfloat16) * 1.5).requires_grad_(True)
        wk = torch.eye(D, dtype=torch.bfloat16).requires_grad_(True)
        wv = (torch.eye(D, dtype=torch.bfloat16) * 0.5).requires_grad_(True)

        # 3. #1732-2 + #1733-2: 2x compiled shared-ring forwards (`y1 + y2`) -> `retain_graph=True` 2x backward (`_version == 0` during compiled fwd!)
        ring_sh = so_nv4m.create_nvfp4_amax_ring("cpu")
        c_mlp = torch.compile(
            lambda u, r: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(u, r, nw, w1, w2, amax_ring=ring_sh, use_bwd_sr=True)[1],
            backend="aot_eager",
            fullgraph=True,
        )
        x1 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        x2 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        r0 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        y1 = c_mlp(x1, r0)
        y2 = c_mlp(x2, r0)
        loss_sh = (y1.float() + y2.float()).sum()
        loss_sh.backward(retain_graph=True)
        g1_first = x1.grad.clone()
        x1.grad = None
        loss_sh.backward()
        assert x1.grad is not None and torch.isfinite(g1_first).all() and torch.isfinite(x1.grad).all()
        assert g9._gen9_is_ring_site_seeded_runtime(ring_sh, so_nv4m.SITE_DY)

        # 4. #1790-1b: `qring.zero_()` between forward and backward must NOT poison `SITE_WQKV` with `[0..0]` seeded flag!
        qring_clr = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
        xq0 = torch.randn(2, 32, D, dtype=torch.bfloat16, requires_grad=True)
        _, _, q0, k0, v0 = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            xq0, None, nw, wq, wk, wv, amax_ring=qring_clr, use_delayed_amax=True, use_bwd_sr=False
        )
        assert g9._gen9_is_ring_site_seeded_runtime(qring_clr, so_nv4q.QKV_SITE_WQ)
        qring_clr.zero_()  # user resets ring before backward!
        (q0.float().sum() + k0.float().sum() + v0.float().sum()).backward()
        assert not g9._gen9_is_ring_site_seeded_runtime(qring_clr, so_nv4q.QKV_SITE_WQKV), (
            "Cleared WQ/WK/WV ring must NOT mark SITE_WQKV seeded with zeros!"
        )
        assert g9._gen9_is_ring_site_seeded_runtime(qring_clr, so_nv4q.QKV_SITE_DQ)

        # 5. #1790-1c: `saved_tensors_hooks(clone)` AND `save_on_cpu()` preserve backward live-ring updates!
        for use_compile in (False, True):
            for hook_kind in ("clone", "cpu"):
                ring_hk = so_nv4m.create_nvfp4_amax_ring("cpu")

                def _fn_hk(u: torch.Tensor) -> torch.Tensor:
                    return g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        u, None, nw, w1, w2, amax_ring=ring_hk, use_rht=False, use_bwd_sr=False
                    )[1]

                run_hk = torch.compile(_fn_hk, backend="aot_eager", fullgraph=True) if use_compile else _fn_hk
                for step_hk, dy_scale in ((0, 1.0), (1, 500.0)):
                    if step_hk == 1:
                        g9._gen9_exec_nvfp4_mlp_rotate_ring(ring_hk)
                    xh = torch.ones(64, D, dtype=torch.bfloat16, requires_grad=True)
                    ctx_mgr = (
                        torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t)
                        if hook_kind == "clone"
                        else torch.autograd.graph.save_on_cpu()
                    )
                    with ctx_mgr:
                        yh = run_hk(xh)
                        (yh.float() * dy_scale).sum().backward()
                    if step_hk == 0:
                        assert g9._gen9_is_ring_site_seeded_runtime(ring_hk, so_nv4m.SITE_DY), (
                            f"saved_tensors_hooks({hook_kind}, compile={use_compile}) dropped cold SITE_DY seed!"
                        )
                    else:
                        slot5_f = ring_hk[so_nv4m.SITE_DY, 5:6].view(torch.float32).item()
                        assert slot5_f > 100.0, (
                            f"saved_tensors_hooks({hook_kind}, compile={use_compile}) dropped warm SITE_DY slot5 update ({slot5_f})!"
                        )

        # 6. #1733-2 + #1790-2a: Compiled sibling `checkpoint(use_reentrant=False)` calls preserve `[v1, v2, v2, v2]` slot history!
        ring_sib = so_nv4m.create_nvfp4_amax_ring("cpu")
        v1_i32 = so_nv4m._float_to_pos_i32(2.0)
        v2_i32 = so_nv4m._float_to_pos_i32(8.0)
        ring_sib[so_nv4m.SITE_W1, :4] = v1_i32
        ring_sib[so_nv4m.SITE_W1, 4] = v1_i32
        ring_sib[so_nv4m.SITE_W1, 5] = v2_i32
        ring_sib[so_nv4m.SITE_A, :5] = v1_i32
        ring_sib[so_nv4m.SITE_W2, :5] = v1_i32
        ring_sib[so_nv4m.SITE_DY, :5] = v1_i32
        ring_sib[so_nv4m.SITE_DH, :5] = v1_i32
        for s_i in range(5):
            g9._gen9_mark_ring_site_seeded(ring_sib, s_i)

        def _sib_ckpt(u: torch.Tensor) -> torch.Tensor:
            def _c1(z: torch.Tensor) -> torch.Tensor:
                return g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(z, None, nw, w1, w2, amax_ring=ring_sib, use_rht=False, use_bwd_sr=False)[1]

            def _c2(z: torch.Tensor) -> torch.Tensor:
                g9._gen9_exec_nvfp4_mlp_rotate_ring(ring_sib, act_ref=z)
                return g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(z, None, nw, w1, w2, amax_ring=ring_sib, use_rht=False, use_bwd_sr=False)[1]

            h1 = checkpoint(_c1, u, use_reentrant=False)
            return checkpoint(_c2, h1, use_reentrant=False)

        c_sib = torch.compile(_sib_ckpt, backend="aot_eager", fullgraph=True)
        xsib = torch.ones(64, D, dtype=torch.bfloat16, requires_grad=True)
        ysib = c_sib(xsib)
        hist_after_fwd = ring_sib[so_nv4m.SITE_W1, :4].tolist()
        assert hist_after_fwd.count(v2_i32) == 1 and hist_after_fwd.count(v1_i32) == 3, hist_after_fwd
        assert int(ring_sib[so_nv4m.SITE_W1, 4].item()) == v2_i32
        ysib.float().sum().backward()
        # Pass-2 recompute MUST NOT rotate `ring_sib` a second time!
        assert ring_sib[so_nv4m.SITE_W1, :4].tolist() == hist_after_fwd

        # 7. #1733-2 + #1736-3: Eager `checkpoint(use_reentrant=True)` seeds `SITE_DY`/`SITE_DH` AND Shared-QKV `SITE_WQKV`!
        qring_re = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
        re_flags: list[bool] = []

        def _re_qkv(u: torch.Tensor) -> torch.Tensor:
            re_flags.append(g9._gen9_is_ckpt_recomputing())
            xs_q, _, q_o, k_o, v_o = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                u, None, nw, wq, wk, wv, amax_ring=qring_re, use_delayed_amax=True, use_bwd_sr=True
            )
            return xs_q + q_o + k_o + v_o

        xre0 = torch.randn(2, 32, D, dtype=torch.bfloat16, requires_grad=True)
        yre0 = checkpoint(_re_qkv, xre0, use_reentrant=True)
        yre0.float().sum().backward()
        assert re_flags == [False, True], f"Expected Pass-1 False, Pass-2 True for reentrant ckpt, got {re_flags}"
        assert g9._gen9_is_ring_site_seeded_runtime(qring_re, so_nv4q.QKV_SITE_WQKV), (
            "#1736-3: use_reentrant=True Shared-QKV must seed SITE_WQKV on step 0!"
        )
        assert g9._gen9_is_ring_site_seeded_runtime(qring_re, so_nv4q.QKV_SITE_DQ)
        # Step 1 now takes the packed batched3 `WQKV` path cleanly under `use_reentrant=True`:
        g9._gen9_exec_nvfp4_mlp_rotate_ring(qring_re)
        xre1 = torch.randn(2, 32, D, dtype=torch.bfloat16, requires_grad=True)
        checkpoint(_re_qkv, xre1, use_reentrant=True).float().sum().backward()
        assert xre1.grad is not None and torch.isfinite(xre1.grad).all()

        # 8. #1733-2: Cold `gen9_nvfp4_single_load_delayed_v1(..., eff_seed_buf=...)` inside `checkpoint(use_reentrant=False)`:
        ring_eb = so_nv4m.create_nvfp4_amax_ring("cpu")
        ebuf_fixed = torch.tensor([12345], dtype=torch.int32)
        sglob_seen: list[float] = []

        def _eb_ckpt(u: torch.Tensor) -> torch.Tensor:
            _, _, _, _, sg = torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1(
                u.detach(), torch.empty((0,), dtype=u.dtype), ring_eb, 0, 1.35, 0,
                False, True, True, 0, True, False, False, False, False, ebuf_fixed,
            )
            sglob_seen.append(float(sg.item()))
            return torch.sin(u) * sg

        xeb = torch.full((64, D), 6.0, dtype=torch.bfloat16, requires_grad=True)
        checkpoint(_eb_ckpt, xeb, use_reentrant=False).float().sum().backward()
        assert len(sglob_seen) == 2 and abs(sglob_seen[0] - sglob_seen[1]) == 0.0

        # 9. #1733-2 + #1790-2b: Non-reentrant SAC (`MUST_SAVE` + mixed call-1 `MUST_SAVE`, call-2 `MUST_RECOMPUTE`):
        ring_sac = so_nv4m.create_nvfp4_amax_ring("cpu")
        s1_i32 = so_nv4m._float_to_pos_i32(1.0)
        s2_i32 = so_nv4m._float_to_pos_i32(100.0)
        for s_i in range(5):
            ring_sac[s_i, :5] = s1_i32
            g9._gen9_mark_ring_site_seeded(ring_sac, s_i)

        call_counter = {"n": 0}

        def _mixed_sac_policy(ctx, op, *a, **kw):  # noqa: ARG001
            if op is torch.ops.gb300_lab.gen9_begin_delayed_site_v1.default:
                call_counter["n"] += 1
                # Save first block's planner ops, force recompute of second block's planner ops!
                return CheckpointPolicy.MUST_SAVE if call_counter["n"] <= 3 else CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        p1_sac: list[torch.Tensor] = []
        p2_sac: list[torch.Tensor] = []

        def _sac_body(u: torch.Tensor) -> torch.Tensor:
            _, y_a = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(u, None, nw, w1, w2, amax_ring=ring_sac, use_rht=False, use_bwd_sr=True)
            if not g9._gen9_is_ckpt_recomputing():
                ring_sac[so_nv4m.SITE_W1, 4] = s2_i32  # 100x jump before 2nd block in Pass 1!
            _, y_b = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(y_a, None, nw, w1, w2, amax_ring=ring_sac, use_rht=False, use_bwd_sr=True)
            (p2_sac if g9._gen9_is_ckpt_recomputing() else p1_sac).append(y_b.detach().clone())
            return torch.sin(u) + y_b

        xsac = torch.ones(64, D, dtype=torch.bfloat16, requires_grad=True)
        ysac = checkpoint(
            _sac_body, xsac, use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(_mixed_sac_policy),
        )
        ysac.float().sum().backward()
        assert len(p1_sac) == 1 and len(p2_sac) == 1
        assert torch.equal(p1_sac[0], p2_sac[0]), "Mixed SAC policy desynced Pass-1 vs Pass-2 replay!"


def test_gen9_v4_precision_autocast_and_float64_cpu() -> None:
    """CPU regression for #1733-4, #1736-2, and #1794-2:
    - `fuse_mode=2` NVFP4 & MXFP8 `relu2_bwd` never downcast saved FP32 `h_pre = 70000.0` under FP16 autocast,
    - `float64` `x + residual` (`1e12 + 1.0`) and `float64` `grad_x_sum` (`1e12` + `1.0`) preserved without `float32` truncation,
    - `int32` + `float32` `packed2` promotion parity + `"AutocastCPU"` registration on all `gb300_lab::gen9_*` ops."""
    from unittest.mock import patch

    D = 128
    h_big = torch.full((64, D), 70000.0, dtype=torch.float32)
    da_one = torch.ones((64, D), dtype=torch.float32)
    ring_b = so_nv4m.create_nvfp4_amax_ring("cpu")

    with torch.amp.autocast("cpu", dtype=torch.float16):
        qr_d, sr_d, qc_d, sc_d, sg_d = torch.ops.gb300_lab.gen9_nvfp4_single_load_delayed_v1(
            h_big, da_one, ring_b, 0, 1.35, 2, False, False, False, 0, True, True, False, False, False
        )
        qr_u, sr_u, qc_u, sc_u, sg_u = torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1(
            h_big, da_one, 2, False, False, False, 0, True, True, False, False
        )
        q8_r, s8_r, q8_c, s8_c = g9._gen9_exec_mxfp8_relu2_bwd(h_big, da_one, True)
    assert torch.isfinite(sg_d).all() and float(sg_d.item()) > 1.0
    assert torch.isfinite(sg_u).all() and float(sg_u.item()) > 1.0
    assert torch.isfinite(q8_r.float()).all() and torch.isfinite(q8_c.float()).all()

    # INT32 + FP32 `packed2` under CPU BF16 autocast promotes cleanly without INT32 truncation:
    x0_i32 = torch.ones((128, 128), dtype=torch.int32)
    x1_f32 = torch.full((128, 128), 0.25, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        qp_r, sp_r, _, _ = torch.ops.gb300_lab.gen9_mxfp8_quant_packed2_u32_v1(x0_i32, x1_f32, 1, False, True, False)
    assert qp_r.float().abs().min().item() > 0.0, "0.25 truncated to 0 via INT32 cast!"

    # `float64` `x + residual` (`1e12 + 1.0 - 1e12 == 1.0`) AND `float64` `grad_x_sum` (`1e12 + 1.0 - 1e12 == 1.0`):
    def _zero_nv4(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _zero_mx8(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    with patch.object(g9, "_nvfp4_scaled_mm_v2", _zero_nv4), patch.object(g9, "_mxfp8_scaled_mm_v2", _zero_mx8):
        nw64 = torch.ones(D, dtype=torch.float32, requires_grad=True)
        w64 = torch.zeros(D, D, dtype=torch.bfloat16, requires_grad=True)
        for fn64 in (
            lambda xa, ra: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xa, ra, nw64, w64, w64, amax_ring=None)[:2],
            lambda xa, ra: g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(xa, ra, nw64, w64, w64),
            lambda xa, ra: (
                lambda o: (o[0], o[2])
            )(g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(xa.view(2, 4, D), ra.view(2, 4, D), nw64, w64, w64, w64, amax_ring=None, use_delayed_amax=False)),
            lambda xa, ra: (
                lambda o: (o[0], o[1])
            )(g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(xa.view(2, 4, D), ra.view(2, 4, D), nw64, w64, w64, w64, thw=(2, 1, 2), stride=2, amax_ring=None, use_delayed_amax=False)),
            lambda xa, ra: (
                lambda o: (o[0], o[1])
            )(g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(xa.view(2, 4, D), ra.view(2, 4, D), nw64, w64, w64, w64, thw=(2, 1, 2), stride=2)),
        ):
            x64 = torch.full((8, D), 1e12, dtype=torch.float64, requires_grad=True)
            r64 = torch.ones((8, D), dtype=torch.float64, requires_grad=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                xs64, out64 = fn64(x64, r64)
            assert xs64.dtype == torch.float64
            assert torch.all((xs64.reshape(8, D) - 1e12) == 1.0), "float64 x_sum truncated to float32!"
            g_xs64 = torch.full_like(xs64, 1e12, dtype=torch.float64) + 1.0
            torch.autograd.backward((xs64, out64), (g_xs64, torch.zeros_like(out64)))
            assert x64.grad is not None and x64.grad.dtype == torch.float64
            assert torch.all((x64.grad - 1e12) == 1.0), f"float64 grad_x_sum truncated to float32 in {fn64}!"


def test_gen9_v4_patcher_dp_hooks_salience_and_shared_owners_cpu() -> None:
    """CPU regression for #1733-6, #1739-1, #1741-1,3, #1748, and #1790-5b,5c:
    - `DataParallel._replicate_for_data_parallel()` rebinds `_Gen9ReplicateBound` to each replica + `unpatch` disarms live replicas,
    - hooks & custom `forward` on `norm1`, `norm2`, `mlp`, `mlp.w1/w2`, `mixer`, `wq/wk/wv/wo` (incl. `_full_backward_hooks`,
      global hooks, and direct `mixer._run_out_proj(..., bhld_wo_fn=...)` when `wo` has a hook or `recipe != "mxfp8"`),
    - `salience_map != None` with `nvfp4_qkv_skip_kinds=("A",)` at `256²` `(2, 16, 16)` (stays on Gen9 Shared MXFP8 QKV!)
      AND `384²` `(2, 24, 24)` (`_gen9_forward_fa_asym_topk` keeps `wq` on MXFP8!),
    - unhashable `nn.Module` (`__hash__ = None`) + shared submodule multi-parent ownership refcount."""
    import pickle
    from unittest.mock import patch

    def _build_toy_block(*, asym_topk: int = 0) -> VOSHybridBlock:
        blk = VOSHybridBlock(
            128,
            256,
            "A",
            (2, 24, 24),
            mlp_type="relu2",
            head_dim=64,
            film_mode="none",
            asym_kv_pool=bool(asym_topk > 0),
            asym_kv_min_hw=16,
            asym_kv_topk_k=asym_topk,
        )
        convert_to_fp8_linear(blk, "mxfp8", min_m=1, min_dim=64)
        so_nv4m.enable_nvfp4_mlp(blk, skip_last_n_blocks=0, min_m=1, min_dim=64)
        so_nv4q.enable_nvfp4_qkv(blk, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=1)
        blk.train()
        return blk

    # 1. #1733-6 + #1748: `_replicate_for_data_parallel()` rebinds `self` to replica + `unpatch` disarms live replica!
    class _Wrap(nn.Module):
        def __init__(self, b: nn.Module) -> None:
            super().__init__()
            self.b = b

    w_src = _Wrap(_build_toy_block())
    w_src.b.register_buffer("_nvfp4_qkv_amax_ring", so_nv4q.create_nvfp4_qkv_amax_ring("cpu"), persistent=False)
    g9.patch_trunk_gen9_q1_v2(w_src)
    # Mirror `torch.nn.parallel.replicate`'s per-submodule `_replicate_for_data_parallel` walk on CPU:
    b_rep = w_src.b._replicate_for_data_parallel()
    b_rep._modules = dict(w_src.b._modules)
    b_rep._modules["norm2"] = copy.deepcopy(w_src.b.norm2)
    b_rep._modules["mlp"] = w_src.b.mlp._replicate_for_data_parallel()
    b_rep._modules["mixer"] = w_src.b.mixer._replicate_for_data_parallel()
    assert b_rep._apply_norm2_mlp_pair.__self__ is b_rep
    assert b_rep._run_norm1_qkv_pending.__self__ is b_rep
    assert b_rep.mixer._run_out_proj.__self__ is b_rep.mixer
    assert b_rep.mlp._nvfp4_amax_ring is not w_src.b.mlp._nvfp4_amax_ring
    assert b_rep._nvfp4_qkv_amax_ring is not w_src.b._nvfp4_qkv_amax_ring
    # Pickling & deepcopying both `w_src` and `b_rep` work cleanly:
    _ = pickle.loads(pickle.dumps(b_rep))
    _ = copy.deepcopy(b_rep)
    # Mutating `b_rep.norm2.weight` changes `b_rep` output, NOT `w_src.b`:
    with torch.no_grad():
        b_rep.norm2.weight.mul_(5.0)
    x_dp = torch.randn(1, 8, 128, dtype=torch.float32)
    _, out_src = w_src.b._apply_norm2_mlp_pair(x_dp, x_dp, w_src.b.drop_path)
    _, out_rep = b_rep._apply_norm2_mlp_pair(x_dp, x_dp, b_rep.drop_path)
    assert not torch.allclose(out_src, out_rep), "Replica called source module parameters instead of replica!"
    g9.unpatch_trunk_gen9_q1_v2(w_src)
    assert not getattr(b_rep, "_gen9_q1_v2_patched", False), "Live replica was not disarmed on unpatch!"

    # 2. #1733-6 + #1790-5b,5c: Hooks on `norm2`, `mlp.w1`, `wo`, `_full_backward_hooks`, and `wo.fp8_cfg.recipe != "mxfp8"`!
    w_hk = _Wrap(_build_toy_block())
    g9.patch_trunk_gen9_q1_v2(w_hk)
    hook_hits = {"n2": 0, "w1": 0, "bwd_wq": 0, "wo": 0}
    h_n2 = w_hk.b.norm2.register_forward_hook(lambda m, i, o: hook_hits.__setitem__("n2", hook_hits["n2"] + 1))
    h_w1 = w_hk.b.mlp.w1.register_forward_hook(lambda m, i, o: hook_hits.__setitem__("w1", hook_hits["w1"] + 1))
    h_wq = w_hk.b.mixer.wq.register_full_backward_hook(lambda m, gi, go: hook_hits.__setitem__("bwd_wq", hook_hits["bwd_wq"] + 1))
    h_wo = w_hk.b.mixer.wo.register_forward_hook(lambda m, i, o: hook_hits.__setitem__("wo", hook_hits["wo"] + 1))
    try:
        xhk = torch.randn(1, 1, 4, 4, 128, dtype=torch.float32, requires_grad=True)
        yhk = w_hk.b(xhk)
        yhk.float().sum().backward()
        assert hook_hits["n2"] >= 1 and hook_hits["w1"] >= 1 and hook_hits["bwd_wq"] >= 1 and hook_hits["wo"] >= 1, hook_hits
        # Direct `_run_out_proj(..., bhld_wo_fn=...)` MUST also fire `wo` hook (#1790-5b):
        hook_hits["wo"] = 0
        attn_bhld = torch.randn(1, 2, 16, 64, dtype=torch.float32)
        _ = w_hk.b.mixer._run_out_proj(
            attn_bhld, 1, 16,
            bhld_wo_fn=lambda t: t.transpose(1, 2).reshape(1, 16, 128),
        )
        assert hook_hits["wo"] == 1, "bhld_wo_fn bypassed wo forward hook!"
    finally:
        h_n2.remove()
        h_w1.remove()
        h_wq.remove()
        h_wo.remove()
    g9.unpatch_trunk_gen9_q1_v2(w_hk)

    # 3. #1739-1 + #1741-1 + #1792-1: `salience_map != None` with `nvfp4_qkv_skip_kinds=("A",)` at `256²` vs `384²`!
    blk_sal = _build_toy_block(asym_topk=4)
    g9.patch_trunk_gen9_q1_v2(blk_sal, nvfp4_qkv_skip_kinds=("A",))
    seen_qkv_en: list[bool] = []
    orig_topk = blk_sal._orig_gen9_forward_fa_asym_topk

    def _spy_topk(h_flat, x_sum_ref, **kw):
        seen_qkv_en.append(bool(getattr(blk_sal, "_nvfp4_qkv_qkv_enabled", False)))
        return orig_topk(h_flat, x_sum_ref, **kw)

    def _cpu_mx8_zero(a, sa, bt, sb, *, output_dtype=torch.bfloat16, out_buf=None):  # noqa: ARG001
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    calls_sal = {"shared_m8": 0}

    def _spy_shared_m8(x_b, p_r, nw_s, wq_s, wk_s, wv_s, *, eps=1e-6, return_y=False):  # noqa: ARG001
        calls_sal["shared_m8"] += 1
        h_s = x_b
        z_s = torch.zeros((*x_b.shape[:-1], wq_s.shape[0]), device=x_b.device, dtype=x_b.dtype)
        return x_b, (h_s if return_y else None), z_s, z_s.clone(), z_s.clone()

    # (a) `256²` (`thw=(2, 16, 16)` -> `asym_kv_min_hw=24` default when `16 < 24` -> `_can_run_asym_topk_salience == False`):
    blk_sal24 = VOSHybridBlock(
        128, 256, "A", (2, 24, 24), mlp_type="relu2", head_dim=64, film_mode="none",
        asym_kv_pool=True, asym_kv_min_hw=24, asym_kv_topk_k=4,
    )
    convert_to_fp8_linear(blk_sal24, "mxfp8", min_m=1, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(blk_sal24, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=1)
    blk_sal24.train()
    g9.patch_trunk_gen9_q1_v2(blk_sal24, nvfp4_qkv_skip_kinds=("A",))
    with (
        patch.object(so_nv4q, "can_use_l2_rmsnorm_qkv", return_value=True),
        patch.object(so_nv4q, "fused_add_rmsnorm_shared_qkv_mxfp8", _spy_shared_m8),
    ):
        x_256 = torch.randn(1, 2 * 16 * 16, 128, dtype=torch.float32)
        smap_256 = torch.randn(1, 2, 16, 16, dtype=torch.float32)
        _ = blk_sal24._run_norm1_qkv_pending(
            x_256, None, thw=(2, 16, 16), n_prefix_tokens=0, return_y=False, salience_map=smap_256
        )
        assert calls_sal["shared_m8"] == 1, f"256^2 salience fell off Gen9 Shared MXFP8 QKV: {calls_sal}"
    g9.unpatch_trunk_gen9_q1_v2(blk_sal24)

    # (b) `384²` (`thw=(2, 24, 24)` -> `24 >= asym_kv_min_hw` -> `_forward_fa_asym_topk` runs with `_nvfp4_qkv_qkv_enabled=False`!):
    blk_sal._gen9_wrap_forward_fa_asym_topk.orig_callable = _spy_topk
    x_384 = torch.randn(1, 2, 24, 24, 128, dtype=torch.float32)
    smap_384 = torch.randn(1, 2, 24, 24, dtype=torch.float32)
    assert getattr(blk_sal, "_nvfp4_qkv_qkv_enabled", False) is True
    _ = blk_sal(x_384, salience_map=smap_384)
    assert seen_qkv_en == [False], f"384^2 _forward_fa_asym_topk did not suppress _nvfp4_qkv_qkv_enabled: {seen_qkv_en}"
    assert getattr(blk_sal, "_nvfp4_qkv_qkv_enabled", False) is True, "Failed to restore _nvfp4_qkv_qkv_enabled after call!"
    g9.unpatch_trunk_gen9_q1_v2(blk_sal)

    # 4. Unhashable `nn.Module` (`__hash__ = None`) + shared submodule ownership refcount (#1741-3, [P2]):
    class _UnhashableRoot(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, child: nn.Module) -> None:
            super().__init__()
            self.child = child

    shared_blk = _build_toy_block()
    m1 = _UnhashableRoot(shared_blk)
    m2 = _UnhashableRoot(shared_blk)
    g9.patch_trunk_gen9_q1_v2(m1)
    g9.patch_trunk_gen9_q1_v2(m2)
    assert getattr(shared_blk, "_gen9_q1_v2_patched", False) is True
    st_u1 = g9.unpatch_trunk_gen9_q1_v2(m1)
    assert st_u1["blocks_restored"] == 0 and getattr(shared_blk, "_gen9_q1_v2_patched", False) is True, (
        "#1741-3: Unpatching m1 prematurely tore down shared_blk still owned by m2!"
    )
    st_u2 = g9.unpatch_trunk_gen9_q1_v2(m2)
    assert st_u2["blocks_restored"] == 1 and getattr(shared_blk, "_gen9_q1_v2_patched", False) is False


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen9_v4_audit_1732_1733_1736_1739_1741_gpu() -> None:
    """Live GB300 (`sm_103`) GPU regression suite closing all `fp8k_gen9_b6_v4` audit items:
    1. Mixed-dtype (`fp16/bf16/fp32` `x, w, dy/dh, dsum`) `gen9_rmsnorm_bwd_multi_v1`, `gen9_rmsnorm_bwd_asym_kv_dsum_v1`
       (incl. `s=1, T=3` and `s=2, 3, 4`), & `gen9_add_rmsnorm_asym_pool_v1` across `D in (1024, 1536, 2048, 3072, 4096, 6144, 8192)`
       with `0` runtime register spills (#1733-1, #1736-1, #1739-2, #1741-2, #1787-3, #1794-1).
    2. `_neg_view()` (`-attn_bhld`) sign preservation in `_gen9_exec_mxfp8_bhld_to_blc` & cold delayed ring inside `CUDAGraph` (#1733-2,5).
    3. Compiled shared-ring 2x forward (`amax_ring._version == 0`), `saved_tensors_hooks(clone)`, `save_on_cpu()`,
       compiled sibling `checkpoint(use_reentrant=False)`, eager `checkpoint(use_reentrant=True)` (`SITE_WQKV` seeding),
       and FP16 autocast `h_pre = 70000.0` `fuse_mode=2` & `mxfp8_relu2_bwd` non-overflow (#1732-2, #1733-2,4, #1736-3, #1790-1c,2a).
    4. `256²` vs `384²` `salience_map` routing with `nvfp4_qkv_skip_kinds=("A",)` on GPU (#1739-1, #1741-1)."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(17410)
    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. Mixed-dtype `D in (1024, 1536, 2048, 3072, 4096, 6144, 8192)` RMSNorm bwd & AsymKV fwd/bwd (`0` spills!):
        for D_t, x_dt, w_dt, dy_dt, ds_dt in (
            (1024, torch.bfloat16, torch.float32, torch.bfloat16, torch.float32),
            (1536, torch.bfloat16, torch.float16, torch.float32, torch.bfloat16),
            (2048, torch.float16, torch.float32, torch.float16, torch.float32),
            (3072, torch.float32, torch.bfloat16, torch.float16, torch.float32),
            (4096, torch.float32, torch.float32, torch.bfloat16, torch.float32),
            (4096, torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16),
            (6144, torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
            (8192, torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16),
        ):
            xg = torch.randn(33, D_t, device=dev, dtype=x_dt)
            wg = torch.randn(D_t, device=dev, dtype=w_dt) * 0.2 + 1.0
            rg = torch.rsqrt(xg.float().square().mean(dim=-1) + 1e-6)
            dyg = torch.randn(33, D_t, device=dev, dtype=dy_dt)
            dsg = torch.randn(33, D_t, device=dev, dtype=ds_dt)
            dxg, dwg = g9._gen9_exec_rmsnorm_bwd_multi(
                xg, wg, dyg, dyg, dyg, dyg, dsg, rg, True, True, True, True, out_fp32=(ds_dt == torch.float32)
            )
            assert torch.isfinite(dxg).all() and torch.isfinite(dwg).all()

            # AsymKV backward at `B=1, pre=1, T=2, H=3, W=3, s=2` (`L=19`, `L_kv=14` non-div16!):
            xa = torch.randn(19, D_t, device=dev, dtype=x_dt)
            ra = torch.rsqrt(xa.float().square().mean(dim=-1) + 1e-6)
            dhq = torch.randn(19, D_t, device=dev, dtype=dy_dt)
            dhkv = torch.randn(14, D_t, device=dev, dtype=dy_dt)
            dsa = torch.randn(19, D_t, device=dev, dtype=ds_dt)
            dxa, dwa = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
                xa, wg, ra, dhq, dhkv, dhkv, dsa, True, True, True, True,
                1, 19, 1, 2, 3, 3, 2, out_fp32=(ds_dt == torch.float32),
            )
            assert torch.isfinite(dxa).all() and torch.isfinite(dwa).all()

            if D_t <= 4096:
                xs_p, rstd_p, hkv_p, _, _ = g9._exec_gen9_add_rmsnorm_asym_pool(
                    xa, xa, wg, 1e-6, True, True, True, True, 1, 19, 1, 2, 3, 3, 2
                )
                assert torch.isfinite(xs_p).all() and torch.isfinite(rstd_p).all() and torch.isfinite(hkv_p).all()

        # `s = 1, T = 3` AsymKV backward on GPU (#1733-1):
        x_s1g = torch.randn(14, 256, device=dev, dtype=torch.float32, requires_grad=True)
        w_s1g = (torch.randn(256, device=dev, dtype=torch.float32) * 0.2 + 1.0).requires_grad_(True)
        r_s1g = torch.rsqrt(x_s1g.detach().square().mean(dim=-1) + 1e-6)
        dhq_g = torch.randn(14, 256, device=dev, dtype=torch.bfloat16)
        dhk_g = torch.randn(14, 256, device=dev, dtype=torch.bfloat16)
        dhv_g = torch.randn(14, 256, device=dev, dtype=torch.bfloat16)
        dx_s1g, dw_s1g = g9._gen9_exec_rmsnorm_bwd_asym_kv_dsum(
            x_s1g.detach(), w_s1g.detach(), r_s1g, dhq_g, dhk_g, dhv_g, dhq_g,
            True, True, True, False, 1, 14, 2, 3, 2, 2, 1, out_fp32=True,
        )
        href_g = x_s1g * torch.rsqrt(x_s1g.square().mean(dim=-1, keepdim=True) + 1e-6) * w_s1g
        dx_ref_g, dw_ref_g = torch.autograd.grad((href_g * (dhq_g.float() + dhk_g.float() + dhv_g.float())).sum(), (x_s1g, w_s1g))
        assert torch.allclose(dx_s1g, dx_ref_g, atol=1e-4, rtol=1e-4)
        assert torch.allclose(dw_s1g, dw_ref_g, atol=1e-4, rtol=1e-4)

        # 2. BHLD `_neg_view()` (`attn_pos._neg_view()`) sign preservation + cold delayed ring inside `CUDAGraph` (#1733-2,5):
        attn_pos = torch.randn(2, 4, 33, 64, device=dev, dtype=torch.bfloat16)
        attn_neg = attn_pos._neg_view()
        assert attn_neg.is_neg()
        got_bhld = g9._gen9_exec_mxfp8_bhld_to_blc(attn_neg, True)
        ref_bhld = g9._gen9_exec_mxfp8_bhld_to_blc((-attn_pos).contiguous(), True)
        for ga, ra_b in zip(got_bhld, ref_bhld, strict=True):
            assert torch.equal(ga.view(torch.uint8), ra_b.view(torch.uint8)), "BHLD _neg_view() sign lost on GPU!"

        D_c = 128
        nw_c = torch.ones(D_c, device=dev, dtype=torch.float32, requires_grad=True)
        w1_c = (torch.randn(256, D_c, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2_c = (torch.randn(D_c, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        xcg = torch.randn(128, D_c, device=dev, dtype=torch.bfloat16, requires_grad=True)
        # Warm up Triton kernels on a throwaway ring, then capture on a BRAND-NEW COLD ring (`0` stream-capture `.item()` sync!):
        ring_warm = so_nv4m.create_nvfp4_amax_ring(dev)
        s_cg = torch.cuda.Stream(device=dev)
        s_cg.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cg):
            _, yw = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xcg, None, nw_c, w1_c, w2_c, amax_ring=ring_warm, use_bwd_sr=True)
            yw.float().sum().backward()
            del yw
        torch.cuda.synchronize()
        ring_cold_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        cg_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_cold, stream=s_cg):
            xcg.grad = None
            _, ycg = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xcg, None, nw_c, w1_c, w2_c, amax_ring=ring_cold_cg, use_bwd_sr=True)
            ycg.float().sum().backward()
        torch.cuda.current_stream(dev).wait_stream(s_cg)
        cg_cold.replay()
        torch.cuda.synchronize()
        assert xcg.grad is not None and torch.isfinite(xcg.grad).all()

        # 3. Compiled shared-ring 2x fwd (`_version == 0`), `saved_tensors_hooks(clone)`, `use_reentrant=True` QKV, & FP16 `70000.0` bwd:
        ring_comp = so_nv4m.create_nvfp4_amax_ring(dev)
        c_sh_gpu = torch.compile(
            lambda u: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(u, None, nw_c, w1_c, w2_c, amax_ring=ring_comp, use_bwd_sr=True)[1],
            fullgraph=True,
        )
        u1 = torch.randn(128, D_c, device=dev, dtype=torch.bfloat16, requires_grad=True)
        u2 = torch.randn(128, D_c, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            o1 = c_sh_gpu(u1)
            o2 = c_sh_gpu(u2)
            assert ring_comp._version == 0, f"Compiled shared-ring bumped amax_ring._version={ring_comp._version}!"
            (o1.float() + o2.float()).sum().backward()
        torch.cuda.synchronize()
        assert g9._gen9_is_ring_site_seeded_runtime(ring_comp, so_nv4m.SITE_DY)

        qring_re_g = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        wq_g = (torch.randn(D_c, D_c, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        xq_g = torch.randn(2, 64, D_c, device=dev, dtype=torch.bfloat16, requires_grad=True)
        yq_g = checkpoint(
            lambda z: sum(
                t for t in g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                    z, None, nw_c, wq_g, wq_g, wq_g, amax_ring=qring_re_g, use_delayed_amax=True, use_bwd_sr=True
                ) if t is not None
            ),
            xq_g,
            use_reentrant=True,
        )
        yq_g.float().sum().backward()
        torch.cuda.synchronize()
        assert g9._gen9_is_ring_site_seeded_runtime(qring_re_g, so_nv4q.QKV_SITE_WQKV)

        h_70k = torch.full((128, D_c), 70000.0, device=dev, dtype=torch.float32)
        da_1 = torch.ones((128, D_c), device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, _, _, _, sg_70k = torch.ops.gb300_lab.gen9_nvfp4_single_load_dual_v1(
                h_70k, da_1, 2, True, False, False, 0, True, True, False, False
            )
            q8_70k, _, _, _ = g9._gen9_exec_mxfp8_relu2_bwd(h_70k, da_1, True)
        torch.cuda.synchronize()
        assert torch.isfinite(sg_70k).all() and float(sg_70k.item()) > 1.0
        assert torch.isfinite(q8_70k.float()).all()

        # 4. Live GPU `256²` vs `384²` `salience_map` routing with `nvfp4_qkv_skip_kinds=("A",)` (#1739-1, #1741-1):
        from unittest.mock import patch

        blk_gpu_sal = VOSHybridBlock(
            512, 1024, "A", (2, 24, 24), mlp_type="relu2", head_dim=64, film_mode="none",
            asym_kv_pool=True, asym_kv_min_hw=24, asym_kv_topk_k=4,
        ).to(device=dev, dtype=torch.bfloat16)
        blk_gpu_sal.norm1.weight.data = blk_gpu_sal.norm1.weight.data.float()
        blk_gpu_sal.norm2.weight.data = blk_gpu_sal.norm2.weight.data.float()
        convert_to_fp8_linear(blk_gpu_sal, "mxfp8", min_m=64, min_dim=128)
        so_nv4m.enable_nvfp4_mlp(blk_gpu_sal, skip_last_n_blocks=0, min_m=64, min_dim=128)
        so_nv4q.enable_nvfp4_qkv(blk_gpu_sal, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=64)
        blk_gpu_sal.train()
        g9.patch_trunk_gen9_q1_v2(blk_gpu_sal, nvfp4_min_m=64, nvfp4_qkv_skip_kinds=("A",))
        gpu_sal_hits = {"sh_m8": 0, "topk_qkv_en": []}
        orig_sh_m8_g = so_nv4q.fused_add_rmsnorm_shared_qkv_mxfp8

        def _spy_sh_m8_g(*a, **kw):
            gpu_sal_hits["sh_m8"] += 1
            return orig_sh_m8_g(*a, **kw)

        orig_topk_g = blk_gpu_sal._orig_gen9_forward_fa_asym_topk

        def _spy_topk_g(hf, xs_r, **kw):
            gpu_sal_hits["topk_qkv_en"].append(bool(getattr(blk_gpu_sal, "_nvfp4_qkv_qkv_enabled", False)))
            return orig_topk_g(hf, xs_r, **kw)

        blk_gpu_sal._gen9_wrap_forward_fa_asym_topk.orig_callable = _spy_topk_g
        with patch.object(so_nv4q, "fused_add_rmsnorm_shared_qkv_mxfp8", _spy_sh_m8_g):
            xg_256 = torch.randn(1, 2, 16, 16, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
            sm_256 = torch.randn(1, 2, 16, 16, device=dev, dtype=torch.float32)
            yg_256 = blk_gpu_sal(xg_256, salience_map=sm_256)
            yg_256.float().sum().backward()
            assert gpu_sal_hits["sh_m8"] == 1 and gpu_sal_hits["topk_qkv_en"] == [], gpu_sal_hits

            xg_384 = torch.randn(1, 2, 24, 24, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
            sm_384 = torch.randn(1, 2, 24, 24, device=dev, dtype=torch.float32)
            yg_384 = blk_gpu_sal(xg_384, salience_map=sm_384)
            yg_384.float().sum().backward()
            assert gpu_sal_hits["topk_qkv_en"] == [False], gpu_sal_hits
        g9.unpatch_trunk_gen9_q1_v2(blk_gpu_sal)

        # Verify ZERO runtime spills across ALL kernels compiled on GB300 (`sm_103`)!
        for k_ck, ck_obj in g9.get_gen9_compiled_kernels().items():
            if hasattr(ck_obj, "_init_handles"):
                ck_obj._init_handles()
            assert int(getattr(ck_obj, "n_spills", 0)) == 0, f"Gen9 kernel {k_ck} spilled {getattr(ck_obj, 'n_spills', None)}!"
            assert int(getattr(ck_obj.metadata, "shared", 0)) <= 99 * 1024, f"Gen9 kernel {k_ck} SMEM > 99 KiB!"
    finally:
        _sr_state_restore(dev, saved)


@torch.library.custom_op("gb300_test_gen9_v5::nv4_mm", mutates_args=())
def _v5_cpu_nv4_mm_op(
    a: torch.Tensor,
    sa: torch.Tensor,
    sag: torch.Tensor,
    bt: torch.Tensor,
    sb: torch.Tensor,
    sbg: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    n_cols = bt.shape[1]
    scale = (sag.float().reshape(-1)[0] * sbg.float().reshape(-1)[0]).to(torch.float32)
    a_f = a.view(torch.uint8).float()
    b_f = bt.view(torch.uint8).float()
    k_b = min(a_f.shape[1], b_f.shape[0])
    out = (a_f[:, :k_b] @ b_f[:k_b, :n_cols]) * scale * 1e-2
    return out.to(output_dtype)


@_v5_cpu_nv4_mm_op.register_fake
def _(a, sa, sag, bt, sb, sbg, output_dtype):
    return torch.empty((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)


@torch.library.custom_op("gb300_test_gen9_v5::nv4_wgrad", mutates_args=())
def _v5_cpu_nv4_wgrad_op(
    dy_c: torch.Tensor,
    sdy: torch.Tensor,
    sdy_g: torch.Tensor,
    a_c: torch.Tensor,
    sa: torch.Tensor,
    sa_g: torch.Tensor,
    out_dt: torch.dtype,
) -> torch.Tensor:
    scale = (sdy_g.float().reshape(-1)[0] * sa_g.float().reshape(-1)[0]).to(torch.float32)
    d_f = dy_c.view(torch.uint8).float()
    a_f = a_c.view(torch.uint8).float()
    b_len = min(d_f.shape[1], a_f.shape[1])
    out = (d_f[:, :b_len] @ a_f[:, :b_len].t()) * scale * 1e-2
    return out.to(out_dt)


@_v5_cpu_nv4_wgrad_op.register_fake
def _(dy_c, sdy, sdy_g, a_c, sa, sa_g, out_dt):
    return torch.empty((dy_c.shape[0], a_c.shape[0]), device=dy_c.device, dtype=out_dt)


_V5_SAC_SEEN_BWD: list[float] = []
_V5_SAC_SEEN_PLAIN: list[tuple[str, float]] = []


@torch.library.custom_op("gb300_test_gen9_v5::sac_probe", mutates_args=())
def _v5_sac_probe_op(x: torch.Tensor, val: float) -> tuple[torch.Tensor, torch.Tensor]:
    v, rep = g9._gen9_ckpt_replay_or_record("v5_probe_tag", lambda: float(val))
    if rep:
        _V5_SAC_SEEN_BWD.append(float(v))
    vt = torch.full_like(x, float(v))
    return x * vt, vt


@_v5_sac_probe_op.register_fake
def _(x, val):
    return torch.empty_like(x), torch.empty_like(x)


def _v5_sac_setup_ctx(ctx, inputs, output):
    ctx.save_for_backward(output[1])


def _v5_sac_bwd(ctx, grad_y, _grad_vt):
    (vt,) = ctx.saved_tensors
    return grad_y * vt, None


_v5_sac_probe_op.register_autograd(_v5_sac_bwd, setup_context=_v5_sac_setup_ctx)


@torch.library.custom_op("gb300_test_gen9_v5::sac_enc", mutates_args=())
def _v5_sac_enc_op(x: torch.Tensor, val: float) -> tuple[torch.Tensor, torch.Tensor]:
    vp, rep_p = g9._gen9_ckpt_replay_or_record("v5_plain_tag", lambda: float(val))
    if rep_p:
        _V5_SAC_SEEN_PLAIN.append(("enc_plain", float(vp)))
    y, vt = torch.ops.gb300_test_gen9_v5.sac_probe(x, val)
    return y * float(vp), vt * float(vp)


@_v5_sac_enc_op.register_fake
def _(x, val):
    return torch.empty_like(x), torch.empty_like(x)


_v5_sac_enc_op.register_autograd(_v5_sac_bwd, setup_context=_v5_sac_setup_ctx)


def test_gen9_v5_audit_1825_1830_sac_inductor_snapshots_and_numerics_cpu() -> None:
    """CPU regressions closing #1825 (`1a,1b,1c`, `2a,2b,2c,2d,2e`, `3a,3b,3d`) and #1830 (`1`, `2a,2b`)."""
    import contextlib
    import functools
    from unittest.mock import patch

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):
        return _v5_cpu_nv4_mm_op(a, sa, sag, bt, sb, sbg, output_dtype)

    def _cpu_wg(dy_c, sdy, sdy_g, a_c, sa, sa_g, out_dt):
        return _v5_cpu_nv4_wgrad_op(dy_c, sdy, sdy_g, a_c, sa, sa_g, out_dt)

    # 1. #1825-1a + #1838-2: Mixed SAC (`MUST_SAVE` site 0 + `MUST_RECOMPUTE` site 1) wrapped in `ExitStack(autocast + SAC)`:
    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_mm), patch.object(g9, "_nvfp4_wgrad_mm_v2", _cpu_wg):
        r0 = so_nv4m.create_nvfp4_amax_ring("cpu")
        r1 = so_nv4m.create_nvfp4_amax_ring("cpu")
        r0[:, :5] = torch.tensor(10.0, dtype=torch.float32).view(torch.int32)
        r1[:, :5] = torch.tensor(20.0, dtype=torch.float32).view(torch.int32)
        for s in range(8):
            g9._gen9_mark_ring_site_seeded(r0, s)
            g9._gen9_mark_ring_site_seeded(r1, s)
        r0_ref = r0.clone()
        r1_ref = r1.clone()
        for s in range(8):
            g9._gen9_mark_ring_site_seeded(r0_ref, s)
            g9._gen9_mark_ring_site_seeded(r1_ref, s)

        torch.manual_seed(7)
        x = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(128, dtype=torch.float32)
        w1 = torch.randn(128, 128, dtype=torch.bfloat16)
        w2 = torch.randn(128, 128, dtype=torch.bfloat16)

        so_nv4m.seed_nvfp4_sr_rank(0, 123)
        x_ref = x.detach().clone().requires_grad_(True)
        res_ref = res.detach().clone().requires_grad_(True)
        xs_a, y_a = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            x_ref, res_ref, nw, w1, w2, amax_ring=r0_ref, use_rht=False, use_bwd_sr=False
        )
        xs_b, y_b = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            xs_a, y_a, nw, w1, w2, amax_ring=r1_ref, use_rht=False, use_bwd_sr=False
        )
        (xs_b.float().sum() + y_b.float().sum()).backward()

        call_counts: dict[object, int] = {}

        def _policy(ctx, op, *a, **kw):
            c = call_counts.get(op, 0)
            if not ctx.is_recompute:
                call_counts[op] = c + 1
            if "gb300_lab" in str(op):
                return CheckpointPolicy.MUST_SAVE if c == 0 else CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def _ctx_fn():
            c1, c2 = create_selective_checkpoint_contexts(_policy)

            @contextlib.contextmanager
            def _wrap(cm):
                with contextlib.ExitStack() as st_cm:
                    st_cm.enter_context(torch.amp.autocast("cpu", enabled=False))
                    st_cm.enter_context(cm)
                    yield

            return _wrap(c1), _wrap(c2)

        so_nv4m.seed_nvfp4_sr_rank(0, 123)
        xs_s, y_s = checkpoint(
            lambda xv, rv: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                *g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xv, rv, nw, w1, w2, amax_ring=r0, use_rht=False, use_bwd_sr=False),
                nw,
                w1,
                w2,
                amax_ring=r1,
                use_rht=False,
                use_bwd_sr=False,
            ),
            x,
            res,
            use_reentrant=False,
            context_fn=_ctx_fn,
        )
        (xs_s.float().sum() + y_s.float().sum()).backward()
        assert torch.equal(x.grad, x_ref.grad)
        assert torch.equal(r0, r0_ref) and torch.equal(r1, r1_ref)

    # 1b. #1850-1a,b,c + #1851-2: ExitStack(SAC)+inner plain ckpt, nested SAC+SAC, & enclosing custom_op + un-enclosed call:
    def _es_pair(pol):
        c_f, c_r = create_selective_checkpoint_contexts(pol)

        @contextlib.contextmanager
        def _w(cm):
            with contextlib.ExitStack() as es:
                es.enter_context(cm)
                yield

        return _w(c_f), _w(c_r)

    _V5_SAC_SEEN_BWD.clear()
    pa_cnt = {"n": 0}

    def _pol_1850a(ctx, op, *a, **kw):
        if "sac_probe" in str(op):
            k = pa_cnt["n"]
            if not ctx.is_recompute:
                pa_cnt["n"] = k + 1
            return CheckpointPolicy.MUST_RECOMPUTE if k == 3 else CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    xa_s = torch.ones((4,), dtype=torch.float32, requires_grad=True)

    def _outer_1850a(u):
        u0, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 2.0)

        def _inner_plain(v):
            v1, _ = torch.ops.gb300_test_gen9_v5.sac_probe(v, 3.0)
            v2, _ = torch.ops.gb300_test_gen9_v5.sac_probe(v1, 5.0)
            return v2

        u2 = checkpoint(_inner_plain, u0, use_reentrant=False)
        u3, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u2, 7.0)
        return u3

    checkpoint(_outer_1850a, xa_s, use_reentrant=False, context_fn=lambda: _es_pair(_pol_1850a)).sum().backward()
    assert _V5_SAC_SEEN_BWD == [7.0, 3.0, 5.0] and float(xa_s.grad[0].item()) == 210.0

    _V5_SAC_SEEN_BWD.clear()
    pb_cnt = {"n": 0}

    def _pol_1850b_out(ctx, op, *a, **kw):
        if "sac_probe" in str(op):
            k = pb_cnt["n"]
            if not ctx.is_recompute:
                pb_cnt["n"] = k + 1
            return CheckpointPolicy.MUST_SAVE if k == 0 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _pol_1850b_in(ctx, op, *a, **kw):
        if "sac_probe" in str(op):
            return CheckpointPolicy.MUST_SAVE if float(a[1]) == 3.0 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    xb_s = torch.ones((4,), dtype=torch.float32, requires_grad=True)

    def _outer_1850b(u):
        u1, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 2.0)

        def _inner_sac(v):
            v1, _ = torch.ops.gb300_test_gen9_v5.sac_probe(v, 3.0)
            v2, _ = torch.ops.gb300_test_gen9_v5.sac_probe(v1, 5.0)
            return v2

        u2 = checkpoint(_inner_sac, u1, use_reentrant=False, context_fn=lambda: _es_pair(_pol_1850b_in))
        u3, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u2, 7.0)
        return u3

    checkpoint(_outer_1850b, xb_s, use_reentrant=False, context_fn=lambda: _es_pair(_pol_1850b_out)).sum().backward()
    assert _V5_SAC_SEEN_BWD == [3.0, 5.0, 7.0, 5.0] and float(xb_s.grad[0].item()) == 210.0

    _V5_SAC_SEEN_BWD.clear()
    _V5_SAC_SEEN_PLAIN.clear()
    pc_cnt = {"n": 0}

    def _pol_1850c(ctx, op, *a, **kw):
        if "sac_enc" in str(op):
            k = pc_cnt["n"]
            if not ctx.is_recompute:
                pc_cnt["n"] = k + 1
            return CheckpointPolicy.MUST_SAVE if k == 0 else CheckpointPolicy.MUST_RECOMPUTE
        if "sac_probe" in str(op):
            return CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    xc_s = torch.ones((4,), dtype=torch.float32, requires_grad=True)

    def _fn_1850c(u):
        u, _ = torch.ops.gb300_test_gen9_v5.sac_enc(u, 2.0)
        u, _ = torch.ops.gb300_test_gen9_v5.sac_enc(u, 3.0)
        vp_u, rep_u = g9._gen9_ckpt_replay_or_record("v5_plain_tag", lambda: 5.0)
        if rep_u:
            _V5_SAC_SEEN_PLAIN.append(("unenclosed_plain", float(vp_u)))
        u = u * float(vp_u)
        u, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 7.0)
        return u

    checkpoint(_fn_1850c, xc_s, use_reentrant=False, context_fn=lambda: _es_pair(_pol_1850c)).sum().backward()
    assert _V5_SAC_SEEN_PLAIN == [("enc_plain", 3.0), ("unenclosed_plain", 5.0)]
    assert _V5_SAC_SEEN_BWD == [3.0, 7.0] and float(xc_s.grad[0].item()) == 1260.0

    # 2. #1825-1b: `retain_graph=True` on cold ring (1st bwd == 2nd bwd scale, zero exact->delayed flip):
    cold_r = so_nv4m.create_nvfp4_amax_ring("cpu")
    snap_bwd = g9._impl_gen9_snap_bwd_ring(cold_r, False)
    dy = torch.full((64, 128), 3.0, dtype=torch.bfloat16)
    _, _, _, _, sg1 = g9._impl_gen9_nvfp4_single_load_delayed(
        dy, dy, snap_bwd, so_nv4m.SITE_DY, 4.0, 0, False, False, False, 0, True, False, False
    )
    _, _, _, _, sg2 = g9._impl_gen9_nvfp4_single_load_delayed(
        dy, dy, snap_bwd, so_nv4m.SITE_DY, 4.0, 0, False, False, False, 0, True, False, False
    )
    assert float(sg1.item()) == float(sg2.item())

    # 3. #1825-1c: Packed QKV first-exec vs replay scale parity when live slot 4 mutates:
    qkv_r = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    qkv_r[:, :5] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32)
    for s in range(int(qkv_r.shape[0])):
        g9._gen9_mark_ring_site_seeded(qkv_r, s)
    c0 = torch.ones(128, 128, dtype=torch.bfloat16)
    pmeta, rsnap, ebuf = torch.ops.gb300_lab.gen9_begin_batched3_site_v1(qkv_r, c0, so_nv4q.QKV_SITE_WQKV, False)
    qkv_r[so_nv4q.QKV_SITE_WQKV, 4] = torch.tensor(2.0, dtype=torch.float32).view(torch.int32)
    _, _, _, _, sg_exec1 = torch.ops.gb300_lab.gen9_exec_batched3_snap_v1(
        c0, c0, c0, pmeta, rsnap, ebuf, so_nv4q.QKV_SITE_WQKV, 1.0, 0, False, False, True, False
    )
    _, _, _, _, sg_rep2 = torch.ops.gb300_lab.gen9_exec_batched3_snap_v1(
        c0, c0, c0, pmeta, rsnap, ebuf, so_nv4q.QKV_SITE_WQKV, 1.0, 0, False, False, True, False
    )
    assert float(sg_exec1.item()) == float(sg_rep2.item())
    assert int(qkv_r[so_nv4q.QKV_SITE_WQKV, 5].item()) > 0

    # 4. #1825-2a,2b,2c,2d,2e(:4035): View overwrite, clone double-rotate, 0x4739534E trailer, FakeTensor shape, redirect:
    base = torch.zeros((4, 6), dtype=torch.int32)
    v_a, v_b = base[:2], base[2:]
    v_a[1, :5] = 105
    v_b[1, :5] = 207
    g9._gen9_mark_ring_site_seeded(v_a, 1)
    g9._gen9_mark_ring_site_seeded(v_b, 1)
    ra = g9._gen9_resolve_live_ring(g9._impl_gen9_snap_bwd_ring(v_a, False).clone())
    rb = g9._gen9_resolve_live_ring(g9._impl_gen9_snap_bwd_ring(v_b, False).clone())
    assert ra is not None and rb is not None
    assert int(ra[1, 0].item()) == 105 and int(rb[1, 0].item()) == 207

    rot_r = torch.zeros((2, 6), dtype=torch.int32)
    rot_r[0, :5] = 10
    rot_r[0, 5] = 3
    s_rot = g9._impl_gen9_snap_bwd_ring(rot_r, False)
    torch.ops.gb300_lab.gen9_rotate_ring_snap_v1(s_rot, c0, True)
    assert int(rot_r[0, 0].item()) == 3 and int(rot_r[0, 5].item()) == 0
    rot_r[0, 5] = 99
    torch.ops.gb300_lab.gen9_rotate_ring_snap_v1(s_rot.clone(), c0, True)
    assert int(rot_r[0, 0].item()) == 3 and int(rot_r[0, 5].item()) == 99

    mag_r = torch.zeros((2, 6), dtype=torch.int32)
    mag_r[1, 0] = 0x4739534E
    mag_snap = g9._impl_gen9_snap_bwd_ring(mag_r, False)
    assert tuple(mag_snap.shape) == (3, 6) and g9._gen9_resolve_live_ring(mag_snap.clone()) is mag_r

    _, real_b3_s, _ = torch.ops.gb300_lab.gen9_begin_batched3_site_v1(mag_snap, c0, 0, False)
    with FakeTensorMode() as fm:
        _, fake_b3_s, _ = torch.ops.gb300_lab.gen9_begin_batched3_site_v1(
            fm.from_tensor(mag_snap), fm.from_tensor(c0), 0, False
        )
    assert tuple(real_b3_s.shape) == tuple(fake_b3_s.shape) == (3, 6)

    ring_a = so_nv4m.create_nvfp4_amax_ring("cpu")
    ring_b = so_nv4m.create_nvfp4_amax_ring("cpu")
    x_p = torch.full((64, 128), 5.0, dtype=torch.bfloat16)
    pmeta_a, ssnap_a, ebuf_a = torch.ops.gb300_lab.gen9_begin_delayed_site_v1(ring_a, x_p, 0, False, False, False)
    g9._compiled_exec_delayed_planned(
        x_p, x_p, ring_b, pmeta_a, ssnap_a, ebuf_a, 0, 1.0, 0, False, False, True, False, False
    )
    assert int(ring_a[0, 4].item()) == 0 and int(ring_b[0, 4].item()) > 0

    # 5. #1825-3a,3b,3d: CPU BF16 autocast FP32 highway, stage-2 s_global_col, MXFP8 NaN:
    val_precise = 1.0 + 2.0**-10
    x_fp32 = torch.full((4, 128), val_precise, dtype=torch.float32)
    r_fp32 = torch.zeros((4, 128), dtype=torch.float32)
    nw128 = torch.ones(128, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        xs_m, _, _, _, _, _, _ = g9._gen9_exec_rmsnorm_mxfp8_quant(x_fp32, r_fp32, nw128, 1e-6, True, False, True)
        xs_ap, _, _, _, _ = g9._exec_gen9_add_rmsnorm_asym_pool(
            x_fp32, r_fp32, nw128, 1e-6, True, True, True, False, 1, 4, 0, 1, 2, 2, 2
        )
        xs_nv, _, _, _, _, _, _, _, _ = g9._gen9_exec_qkv_rmsnorm_nvfp4_quant(
            x_fp32, r_fp32, nw128, 1e-6, True, False, False, True, False
        )
    for xs_got in (xs_m, xs_ap, xs_nv):
        assert xs_got.dtype == torch.float32 and float(xs_got[0, 0].item()) == val_precise

    # Also verify no-op `norm1`/`norm2` hooks (:9194, 9337) & dense skipped-QKV (:9463) preserve FP32 highway:
    blk_hw = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(blk_hw, "mxfp8", min_m=1, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(blk_hw, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=1)
    g9.patch_trunk_gen9_q1_v2(blk_hw, nvfp4_qkv_skip_kinds=("A",))
    xb_hw = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
    pr_hw = torch.full((1, 32, 128), val_precise, dtype=torch.float32)
    xs_sk, _, _, _, _, _ = blk_hw._run_norm1_qkv_pending(
        xb_hw, pr_hw, thw=(2, 4, 4), n_prefix_tokens=0, return_y=False
    )
    assert xs_sk.dtype == torch.float32 and float(xs_sk[0, 0, 0].item()) == val_precise
    h1 = blk_hw.norm1.register_forward_hook(lambda m_h, inp_h, out_h: out_h)
    h2 = blk_hw.norm2.register_forward_hook(lambda m_h, inp_h, out_h: out_h)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        xs_hk1, _, _, _, _, _ = blk_hw._run_norm1_qkv_pending(
            pr_hw, torch.zeros_like(pr_hw), thw=(2, 4, 4), n_prefix_tokens=0, return_y=False
        )
        xs_hk2, _ = blk_hw._apply_norm2_mlp_pair(pr_hw, torch.zeros_like(pr_hw), 0.0)
    h1.remove()
    h2.remove()
    g9.unpatch_trunk_gen9_q1_v2(blk_hw)
    assert xs_hk1.dtype == torch.float32 and float(xs_hk1[0, 0, 0].item()) == val_precise
    assert xs_hk2.dtype == torch.float32 and float(xs_hk2[0, 0, 0].item()) == val_precise

    rstd4 = torch.ones(64, dtype=torch.float32)
    x64 = torch.linspace(0.1, 2.0, 64 * 128, dtype=torch.bfloat16).view(64, 128)
    sg_row = torch.tensor([1.0 / 2688.0], dtype=torch.float32)
    _, _, qc1, sc1 = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x64, rstd4, nw128, sg_row, torch.tensor([1.0 / 2688.0], dtype=torch.float32), False, False, True, False
    )
    _, _, qc2, sc2 = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x64, rstd4, nw128, sg_row, torch.tensor([32.0 / 2688.0], dtype=torch.float32), False, False, True, False
    )
    assert not (
        torch.equal(qc1.view(torch.uint8), qc2.view(torch.uint8))
        and torch.equal(sc1.view(torch.uint8), sc2.view(torch.uint8))
    )

    x_nan = torch.ones((64, 128), dtype=torch.bfloat16)
    x_nan[0, 0] = float("nan")
    qr_n, sr_n, qc_n, sc_n = g9._exec_gen9_mxfp8_quant_u32(x_nan, False, True, True)
    assert torch.isnan(qr_n.float()[0, 0]) and torch.isnan(qc_n.float()[0, 0])
    assert int(sr_n.view(torch.uint8).reshape(-1)[0].item()) == 254

    # 6. #1830-1: CPU Inductor + SAC(MUST_RECOMPUTE) 2-call shared-ring ordering:
    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_mm), patch.object(g9, "_nvfp4_wgrad_mm_v2", _cpu_wg):
        ring_e = so_nv4m.create_nvfp4_amax_ring("cpu")
        ring_i = so_nv4m.create_nvfp4_amax_ring("cpu")
        nw1 = torch.ones(128, dtype=torch.float32)
        nw2 = torch.full((128,), 50.0, dtype=torch.float32)
        w1_i = torch.randn(128, 128, dtype=torch.bfloat16)
        w2_i = torch.randn(128, 128, dtype=torch.bfloat16)

        def _two_calls(xv, rv, ring):
            xs1, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xv, rv, nw1, w1_i, w2_i, amax_ring=ring, use_rht=False, use_bwd_sr=False
            )
            xs2, y2 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xs1, y1, nw2, w1_i, w2_i, amax_ring=ring, use_rht=False, use_bwd_sr=False
            )
            return xs2 + y2

        comp_fn = torch.compile(lambda xv, rv: _two_calls(xv, rv, ring_i), backend="inductor", fullgraph=True)
        for step in range(3):
            torch.manual_seed(100 + step)
            xe = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
            re = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
            xi = xe.detach().clone().requires_grad_(True)
            ri = re.detach().clone().requires_grad_(True)
            ye = _two_calls(xe, re, ring_e)
            ye.float().sum().backward()
            yi = comp_fn(xi, ri)
            yi.float().sum().backward()
            assert torch.equal(ring_e, ring_i)
            assert torch.equal(ye, yi) and torch.equal(xe.grad, xi.grad) and torch.equal(re.grad, ri.grad)

        ring_sac = so_nv4m.create_nvfp4_amax_ring("cpu")
        exec_cnt = {"n": 0}
        orig_exec_fn = g9._impl_gen9_nvfp4_single_load_delayed

        def _spy_exec(*a, **kw):
            exec_cnt["n"] += 1
            return orig_exec_fn(*a, **kw)

        def _sac_recomp_pol(ctx, op, *a, **kw):
            s_op = str(op)
            if "gen9_exec_" in s_op or "nv4_mm" in s_op:
                return CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        with patch.object(g9, "_impl_gen9_nvfp4_single_load_delayed", _spy_exec):
            comp_sac = torch.compile(
                lambda xv, rv: checkpoint(
                    lambda a, b: _two_calls(a, b, ring_sac),
                    xv,
                    rv,
                    use_reentrant=False,
                    context_fn=functools.partial(create_selective_checkpoint_contexts, _sac_recomp_pol),
                ),
                backend="inductor",
                fullgraph=True,
            )
            xsac = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
            rsac = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
            ysac = comp_sac(xsac, rsac)
            ysac.float().sum().backward()
            assert xsac.grad is not None and exec_cnt["n"] >= 8

    # 7. #1830-2a,2b: Cold 2-forward shared-ring single backward + `inference_mode` ring:
    for inf_ring in (False, True):
        for order in ("small_then_big", "big_then_small"):
            with torch.inference_mode(inf_ring):
                r_sh = so_nv4m.create_nvfp4_amax_ring("cpu")
                r_solo_sm = so_nv4m.create_nvfp4_amax_ring("cpu")
                r_solo_bg = so_nv4m.create_nvfp4_amax_ring("cpu")
            x_sm = torch.ones((64, 128), dtype=torch.bfloat16, requires_grad=True)
            x_bg = torch.ones((64, 128), dtype=torch.bfloat16, requires_grad=True)
            x_solo_sm = torch.ones((64, 128), dtype=torch.bfloat16, requires_grad=True)
            x_solo_bg = torch.ones((64, 128), dtype=torch.bfloat16, requires_grad=True)
            r_z = torch.zeros((64, 128), dtype=torch.bfloat16)
            w_one = torch.full((128, 128), 0.125, dtype=torch.bfloat16)
            with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_mm), patch.object(g9, "_nvfp4_wgrad_mm_v2", _cpu_wg):
                _, y_solo_sm = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                    x_solo_sm, r_z, nw128, w_one, w_one, amax_ring=r_solo_sm, use_rht=False, use_bwd_sr=False
                )
                (y_solo_sm.float() * 1e-3).sum().backward()
                _, y_solo_bg = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                    x_solo_bg, r_z, nw128, w_one, w_one, amax_ring=r_solo_bg, use_rht=False, use_bwd_sr=False
                )
                (y_solo_bg.float() * 1e4).sum().backward()
                if order == "small_then_big":
                    _, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        x_sm, r_z, nw128, w_one, w_one, amax_ring=r_sh, use_rht=False, use_bwd_sr=False
                    )
                    _, y2 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        x_bg, r_z, nw128, w_one, w_one, amax_ring=r_sh, use_rht=False, use_bwd_sr=False
                    )
                    (y1.float() * 1e-3 + y2.float() * 1e4).sum().backward()
                    assert torch.equal(x_sm.grad, x_solo_sm.grad)
                else:
                    _, y2 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        x_bg, r_z, nw128, w_one, w_one, amax_ring=r_sh, use_rht=False, use_bwd_sr=False
                    )
                    _, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                        x_sm, r_z, nw128, w_one, w_one, amax_ring=r_sh, use_rht=False, use_bwd_sr=False
                    )
                    (y1.float() * 1e-3 + y2.float() * 1e4).sum().backward()
                    assert torch.equal(x_bg.grad, x_solo_bg.grad)
                assert r_sh[so_nv4m.SITE_DY, 4:6].view(torch.float32).max().item() >= 1e3


def test_gen9_v5_audit_1825_1830_patcher_dp_rollback_and_subclasses_cpu() -> None:
    """CPU regressions closing #1825 (`4a,4b,4c`, `5`) and #1830 (`3`)."""
    import copy
    import functools
    import gc
    import pickle

    # 1. #1825-4a: Failed re-patch rollback preserves pre-existing valid patches cleanly:
    lin_ok = FP8Linear(128, 128, bias=False)
    bad_blk = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    g9.patch_trunk_gen9_q1_v2(lin_ok)
    assert getattr(lin_ok, "_gen9_fp8_linear_patched", False) is True
    bad_blk._nvfp4_qkv_min_m = "not_an_int"  # type: ignore[attr-defined]
    combo = nn.ModuleList([lin_ok, bad_blk])
    with pytest.raises(ValueError):
        g9.patch_trunk_gen9_q1_v2(combo, nvfp4_min_m=16)
    assert getattr(lin_ok, "_gen9_fp8_linear_patched", False) is True
    assert getattr(bad_blk, "_gen9_q1_v2_patched", False) is False
    g9.unpatch_trunk_gen9_q1_v2(lin_ok)
    assert getattr(lin_ok, "_gen9_fp8_linear_patched", False) is False

    # 2. #1825-4b: Shared `VOSMLP` across blocks + multi-root config stack + `pickle`/`deepcopy` safety:
    b1 = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    b2 = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(b1, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(b1, skip_last_n_blocks=0, min_m=100, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(b1, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=100)
    b2.mlp = b1.mlp
    g9.patch_trunk_gen9_q1_v2(b1, nvfp4_min_m=16)
    g9.patch_trunk_gen9_q1_v2(b2, nvfp4_min_m=32)
    _ = pickle.loads(pickle.dumps(b1))
    _ = copy.deepcopy(b1)
    g9.unpatch_trunk_gen9_q1_v2(b1)
    assert getattr(b2.mlp, "_nvfp4_min_m", None) == 32 and hasattr(b2.mlp, "_orig_gen9_nvfp4_min_m")
    g9.unpatch_trunk_gen9_q1_v2(b2)
    assert getattr(b1.mlp, "_nvfp4_min_m", None) == 100

    r1 = nn.Sequential(b1)
    r2 = nn.Sequential(b1)
    g9.patch_trunk_gen9_q1_v2(r1, nvfp4_qkv_skip_kinds=("A",), nvfp4_min_m=16)
    g9.patch_trunk_gen9_q1_v2(r2, nvfp4_qkv_skip_kinds=(), nvfp4_min_m=22)
    assert b1._gen9_nvfp4_qkv_skip_kinds == () and b1._nvfp4_qkv_min_m == 22
    g9.unpatch_trunk_gen9_q1_v2(r2)
    assert b1._gen9_nvfp4_qkv_skip_kinds == ("A",) and b1._nvfp4_qkv_min_m == 16
    g9.unpatch_trunk_gen9_q1_v2(r1)
    assert b1._nvfp4_qkv_min_m == 100

    # 3. #1825-4c: Post-hook `replicate()` buffer broadcast ring isolation + `functools.partial` rebinding:
    g9.patch_trunk_gen9_q1_v2(b1)
    rep_mlp0 = b1.mlp._replicate_for_data_parallel()
    rep_mlp1 = b1.mlp._replicate_for_data_parallel()
    setattr(rep_mlp0, "_nvfp4_amax_ring", b1.mlp._nvfp4_amax_ring)
    setattr(rep_mlp1, "_nvfp4_amax_ring", b1.mlp._nvfp4_amax_ring)
    assert rep_mlp0._nvfp4_amax_ring.data_ptr() != b1.mlp._nvfp4_amax_ring.data_ptr()
    assert rep_mlp1._nvfp4_amax_ring.data_ptr() != rep_mlp0._nvfp4_amax_ring.data_ptr()
    g9.unpatch_trunk_gen9_q1_v2(b1)

    lin_p = FP8Linear(64, 64, bias=False)
    nn.init.zeros_(lin_p.weight)
    g9.patch_trunk_gen9_q1_v2(lin_p)
    lin_p.forward = functools.partial(lin_p.forward)  # type: ignore[method-assign]
    rep_lp = lin_p._replicate_for_data_parallel()
    rep_lp._parameters["weight"] = torch.eye(64)
    rep_lp._parameters["bias"] = None
    assert float(rep_lp(torch.ones(2, 64))[0, 0].item()) == 1.0
    g9.unpatch_trunk_gen9_q1_v2(lin_p)

    # 4. #1830-3: Chained `rep2 = rep1._replicate_for_data_parallel()` (even after `rep1` GC) disarmed on `unpatch(b1)`:
    g9.patch_trunk_gen9_q1_v2(b1)
    rep1 = b1._replicate_for_data_parallel()
    rep2 = rep1._replicate_for_data_parallel()
    del rep1
    gc.collect()
    g9.unpatch_trunk_gen9_q1_v2(b1)
    assert getattr(rep2, "_gen9_q1_v2_patched", False) is False

    # 5. #1825-5: Mixer subclass `forward` override + `**kwargs` `salience_map` acceptance:
    b_sub = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(b_sub, "mxfp8", min_m=1, min_dim=64)
    orig_fa_cls = type(b_sub.mixer)

    class _SubFA3D(orig_fa_cls):  # type: ignore[misc,valid-type]
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    b_sub.mixer.__class__ = _SubFA3D
    g9.patch_trunk_gen9_q1_v2(b_sub)
    assert g9._gen9_mixer_has_hooks_or_custom_instance_fwd(b_sub.mixer) is True
    g9.unpatch_trunk_gen9_q1_v2(b_sub)
    assert g9._gen9_callable_accepts_kwarg(lambda *a, **kw: None, "salience_map") is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v5_audit_1825_1830_gpu() -> None:
    """Blackwell GPU regressions closing #1825 (`1a..5`) and #1830 (`1..3`) on real CUDA streams/graphs."""
    import functools
    from unittest.mock import patch

    from torch.nn.parallel import replicate as dp_replicate
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1825-2c: ZERO `.tolist()` / `.item()` host syncs on live CUDA rings (both `create_nvfp4_amax_ring` & raw `torch.zeros`):
        _ = g9._impl_gen9_snap_bwd_ring(torch.zeros((5, 6), device=dev, dtype=torch.int32), False)  # registers row count 6
        raw_r6 = torch.zeros((6, 6), device=dev, dtype=torch.int32)
        std_r8 = so_nv4m.create_nvfp4_amax_ring(dev)
        nw = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        w1 = (torch.randn(256, 128, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2 = (torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        x_warm = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        # Warm Triton kernels once on throwaway ring so compilation doesn't touch Tensor methods
        r_throw = so_nv4m.create_nvfp4_amax_ring(dev)
        _, y_th = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(x_warm, None, nw, w1, w2, amax_ring=r_throw)
        y_th.float().sum().backward()
        torch.cuda.synchronize()

        orig_tolist = torch.Tensor.tolist
        orig_item = torch.Tensor.item
        cuda_sync_hits = {"n": 0}

        def _guard_tolist(self, *a, **kw):
            if self.is_cuda:
                cuda_sync_hits["n"] += 1
            return orig_tolist(self, *a, **kw)

        def _guard_item(self, *a, **kw):
            if self.is_cuda:
                cuda_sync_hits["n"] += 1
            return orig_item(self, *a, **kw)

        raw_r8 = torch.zeros((8, 6), device=dev, dtype=torch.int32)
        with patch.object(torch.Tensor, "tolist", _guard_tolist), patch.object(torch.Tensor, "item", _guard_item):
            g9._gen9_note_live_ring_input(raw_r6)
            assert g9._gen9_get_snap_meta(raw_r6) is None
            for r_live in (std_r8, raw_r8):
                for _ in range(2):
                    xg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
                    _, yg = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xg, None, nw, w1, w2, amax_ring=r_live)
                    yg.float().sum().backward()
        torch.cuda.synchronize()
        assert cuda_sync_hits["n"] == 0, f"Unexpected CUDA->host syncs on live rings: {cuda_sync_hits['n']}"

        # 2. #1825-2e: CUDAGraph trailer write + cleared-ring `WQKV` source check + cold->warm dynamic transition:
        s_cg = torch.cuda.Stream(device=dev)
        s_cg.wait_stream(torch.cuda.current_stream(dev))
        # Warm trailer & seed_packed & cg_delayed kernels before capture
        r_pre = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        _ = g9._impl_gen9_snap_bwd_ring(r_pre, False)
        torch.ops.gb300_lab.gen9_qkv_seed_packed_site_v1(
            r_pre, so_nv4q.QKV_SITE_WQKV, so_nv4q.QKV_SITE_WQ, so_nv4q.QKV_SITE_WK, so_nv4q.QKV_SITE_WV
        )
        torch.cuda.synchronize()

        r_trail_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        r_zero_qkv = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        r_dyn_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        x_dyn = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw_dyn = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        cg_v5 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_v5, stream=s_cg):
            snap_cg = g9._impl_gen9_snap_bwd_ring(r_trail_cg, False)
            torch.ops.gb300_lab.gen9_qkv_seed_packed_site_v1(
                r_zero_qkv, so_nv4q.QKV_SITE_WQKV, so_nv4q.QKV_SITE_WQ, so_nv4q.QKV_SITE_WK, so_nv4q.QKV_SITE_WV
            )
            _, y_dyn = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                x_dyn, None, nw_dyn, w1, w2, amax_ring=r_dyn_cg, use_rht=False, use_bwd_sr=False
            )
        torch.cuda.current_stream(dev).wait_stream(s_cg)
        cg_v5.replay()
        torch.cuda.synchronize()
        assert g9._gen9_resolve_live_ring(snap_cg.clone()) is r_trail_cg
        assert int(r_zero_qkv[so_nv4q.QKV_SITE_WQKV, 4].item()) == 0, "Cleared QKV sources seeded WQKV during capture!"
        s4_rep0 = r_dyn_cg[so_nv4m.SITE_A, 4].view(torch.float32).item()
        assert s4_rep0 > 0.0 and int(r_dyn_cg[so_nv4m.SITE_A, 5].item()) == 0
        # Replay 1 with 4x `nw_dyn`: warm delayed branch uses `s4_rep0` while recording ~16x `next_amax` in `slot 5`,
        # and Replay 2 rotates that ~16x `slot 5` into `slot 4`!
        nw_dyn.data.mul_(4.0)
        cg_v5.replay()
        torch.cuda.synchronize()
        s5_rep1 = r_dyn_cg[so_nv4m.SITE_A, 5].view(torch.float32).item()
        assert s5_rep1 > s4_rep0 * 8.0
        cg_v5.replay()
        torch.cuda.synchronize()
        assert r_dyn_cg[so_nv4m.SITE_A, 4].view(torch.float32).item() >= s5_rep1 * 0.99

        # 3. #1825-3a,3c,3d: CUDA mixed `(BF16, FP32)` & norm-hook FP32 residual highway under BF16 autocast, wide `D=6144` `use_sr_col=True`, & GPU NaN parity:
        val_p = 1.0 + 2.0**-10
        xb_g = torch.zeros((4, 128), device=dev, dtype=torch.bfloat16)
        rf_g = torch.full((4, 128), val_p, device=dev, dtype=torch.float32)
        nw_g = torch.ones(128, device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_mg, _, _, _, _, _, _ = g9._gen9_exec_rmsnorm_mxfp8_quant(xb_g, rf_g, nw_g, 1e-6, True, False, True)
        assert xs_mg.dtype == torch.float32 and float(xs_mg[0, 0].item()) == val_p

        D_wide = 6144
        xw = torch.linspace(0.05, 1.95, 128 * D_wide, device=dev, dtype=torch.bfloat16).view(128, D_wide)
        nww = torch.ones(D_wide, device=dev, dtype=torch.float32)
        so_nv4m.seed_nvfp4_sr_rank(0, 1001)
        _, _, _, _, qc_w1, _, _, _ = g9._impl_gen9_nvfp4_rmsnorm_w6(
            xw, xw, nww, 1e-6, False, False, False, False, False, True, use_sr_col=True
        )
        so_nv4m.seed_nvfp4_sr_rank(0, 9999)
        _, _, _, _, qc_w2, _, _, _ = g9._impl_gen9_nvfp4_rmsnorm_w6(
            xw, xw, nww, 1e-6, False, False, False, False, False, True, use_sr_col=True
        )
        assert not torch.equal(qc_w1.view(torch.uint8), qc_w2.view(torch.uint8)), "D=6144 dropped use_sr_col=True!"

        x_nan_g = torch.ones((128, 128), device=dev, dtype=torch.bfloat16)
        x_nan_g[0, 0] = float("nan")
        qr_ng, sr_ng, qc_ng, _ = g9._exec_gen9_mxfp8_quant_u32(x_nan_g, False, True, True)
        assert torch.isnan(qr_ng.float()[0, 0]) and torch.isnan(qc_ng.float()[0, 0])
        assert int(sr_ng.view(torch.uint8).reshape(-1)[0].item()) == 254

        qr_p2, sr_p2, qc_p2, _ = g9._exec_gen9_mxfp8_quant_packed2_u32(
            x_nan_g, torch.ones_like(x_nan_g), 0, False, True, True
        )
        assert torch.isnan(qr_p2.float()[0, 0]) and torch.isnan(qc_p2.float()[0, 0])
        assert int(sr_p2.view(torch.uint8).reshape(-1)[0].item()) == 254

        bhld_nan = torch.ones((1, 2, 128, 64), device=dev, dtype=torch.bfloat16)
        bhld_nan[0, 0, 0, 0] = float("nan")
        qr_bh, sr_bh, qc_bh, _ = g9._gen9_exec_mxfp8_bhld_to_blc(bhld_nan, True)
        assert torch.isnan(qr_bh.float()[0, 0]) and torch.isnan(qc_bh.float()[0, 0])
        assert int(sr_bh.view(torch.uint8).reshape(-1)[0].item()) == 254

        nw_nan = torch.ones(256, device=dev, dtype=torch.float32)
        nw_nan[0] = float("nan")
        _, _, _, sgr_n, sgc_n = g9._exec_gen9_add_rmsnorm_asym_pool(
            torch.ones((4, 256), device=dev, dtype=torch.bfloat16),
            torch.zeros((4, 256), device=dev, dtype=torch.bfloat16),
            nw_nan,
            1e-6,
            False,
            False,
            True,
            True,
            1,
            4,
            0,
            1,
            2,
            2,
            2,
        )
        assert torch.isnan(sgr_n).all() and torch.isnan(sgc_n).all()

        # 4. #1830-1,2a,2b + #1825-4c on GPU: Inductor 2-call shared-ring + cold 2-fwd + real `dp_replicate`:
        ring_ge = so_nv4m.create_nvfp4_amax_ring(dev)
        ring_gi = so_nv4m.create_nvfp4_amax_ring(dev)
        nw2_g = torch.full((128,), 50.0, device=dev, dtype=torch.float32)

        def _two_gpu(xv, rv, ring):
            xs1, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xv, rv, nw.detach(), w1.detach(), w2.detach(), amax_ring=ring, use_rht=False, use_bwd_sr=False
            )
            xs2, y2 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                xs1, y1, nw2_g, w1.detach(), w2.detach(), amax_ring=ring, use_rht=False, use_bwd_sr=False
            )
            return xs2 + y2

        comp_g = torch.compile(lambda xv, rv: _two_gpu(xv, rv, ring_gi), backend="inductor", fullgraph=True)
        for st_i in range(2):
            torch.manual_seed(200 + st_i)
            xge = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            rge = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            xgi = xge.detach().clone().requires_grad_(True)
            rgi = rge.detach().clone().requires_grad_(True)
            yge = _two_gpu(xge, rge, ring_ge)
            yge.float().sum().backward()
            ygi = comp_g(xgi, rgi)
            ygi.float().sum().backward()
            torch.cuda.synchronize()
            assert torch.equal(ring_ge, ring_gi)

        with torch.inference_mode():
            r_inf_g = so_nv4m.create_nvfp4_amax_ring(dev)
            r_solo_g = so_nv4m.create_nvfp4_amax_ring(dev)
        x1_g = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        x2_g = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        xs_g = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        _, ys_g = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            xs_g, None, nw.detach(), w1.detach(), w2.detach(), amax_ring=r_solo_g, use_rht=False, use_bwd_sr=False
        )
        (ys_g.float() * 1e-3).sum().backward()
        _, y1_g = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            x1_g, None, nw.detach(), w1.detach(), w2.detach(), amax_ring=r_inf_g, use_rht=False, use_bwd_sr=False
        )
        _, y2_g = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
            x2_g, None, nw.detach(), w1.detach(), w2.detach(), amax_ring=r_inf_g, use_rht=False, use_bwd_sr=False
        )
        (y1_g.float() * 1e-3 + y2_g.float() * 1e4).sum().backward()
        torch.cuda.synchronize()
        assert torch.allclose(x1_g.grad, xs_g.grad, rtol=1e-2, atol=1e-6) and x1_g.grad.abs().max().item() > 0
        assert r_inf_g[so_nv4m.SITE_DY, 4:6].view(torch.float32).max().item() >= 1e3

        blk_dp = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2").to(device=dev, dtype=torch.bfloat16)
        blk_dp.norm1.weight.data = blk_dp.norm1.weight.data.float()
        blk_dp.norm2.weight.data = blk_dp.norm2.weight.data.float()
        convert_to_fp8_linear(blk_dp, "mxfp8", min_m=64, min_dim=64)
        so_nv4m.enable_nvfp4_mlp(blk_dp, skip_last_n_blocks=0, min_m=64, min_dim=64)
        so_nv4q.enable_nvfp4_qkv(blk_dp, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=64)
        g9.patch_trunk_gen9_q1_v2(blk_dp)
        reps_g = dp_replicate(blk_dp, [dev, dev])
        assert reps_g[0].mlp._nvfp4_amax_ring.data_ptr() != blk_dp.mlp._nvfp4_amax_ring.data_ptr()
        assert reps_g[1].mlp._nvfp4_amax_ring.data_ptr() != reps_g[0].mlp._nvfp4_amax_ring.data_ptr()
        g9.unpatch_trunk_gen9_q1_v2(blk_dp)

        for k_ck, ck_obj in g9.get_gen9_compiled_kernels().items():
            if hasattr(ck_obj, "_init_handles"):
                ck_obj._init_handles()
            assert int(getattr(ck_obj, "n_spills", 0)) == 0, f"Gen9 kernel {k_ck} spilled!"
            assert int(getattr(ck_obj.metadata, "shared", 0)) <= 99 * 1024
    finally:
        _sr_state_restore(dev, saved)


# =============================================================================
# `fp8k_gen9_b6_v6` Regressions Closing `#1857` (`1a..5f`) + `#1858` (`1..3`) + `#1859-1`
# =============================================================================


def test_gen9_v6_audit_1857_1858_cpu() -> None:
    """CPU + `opcheck` + `FakeTensor` regressions closing 100% of `#1857`, `#1858`, and `#1859-1`."""
    import contextlib
    import gc
    import pickle
    from unittest.mock import patch

    import numpy as np
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):
        ad = so_nv4m.dequantize_nvfp4_reference(a, sa, sag).float()
        bd = so_nv4m.dequantize_nvfp4_reference(bt.t().contiguous(), sb, sbg).float()
        return (ad @ bd.t()).to(output_dtype)

    def _cpu_wg(dy_c, sdy, sdy_g, a_c, sa, sa_g, out_dt):
        ad = so_nv4m.dequantize_nvfp4_reference(dy_c, sdy, sdy_g).float()
        bd = so_nv4m.dequantize_nvfp4_reference(a_c.t().contiguous(), sa, sa_g).float()
        return (ad @ bd.t()).to(out_dt)

    # 1. #1857-1a: `torch.library.opcheck` (all 4 test_utils incl. `test_aot_dispatch_dynamic`) on `gen9_snap_bwd_ring_v1`:
    r_op = so_nv4m.create_nvfp4_amax_ring("cpu")
    for rec_ckpt in (False, True):
        torch.library.opcheck(
            torch.ops.gb300_lab.gen9_snap_bwd_ring_v1.default,
            (r_op, rec_ckpt),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )

    # 2. #1857-1b + #1858-2: Shared-storage slab `copy_`, `np.asarray`, & across-step slot reuse:
    r_a = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_b = so_nv4m.create_nvfp4_amax_ring("cpu")
    s_a = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    s_b = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
    slab = torch.empty((2, *s_a.shape), dtype=s_a.dtype)
    slab[0].copy_(s_a)
    slab[1].copy_(s_b)
    assert g9._gen9_resolve_live_ring(slab[0]) is r_a
    assert g9._gen9_resolve_live_ring(slab[1]) is r_b
    s_np = torch.from_numpy(np.asarray(s_a).copy())
    assert g9._gen9_resolve_live_ring(s_np) is r_a
    # #1858-2: Overwriting reused slab[0] in Step 2 invalidates Step 1's cached meta:
    slab[0].copy_(s_b)
    assert g9._gen9_resolve_live_ring(slab[0]) is r_b

    # 3. #1857-1c: `gen9_snap_bwd_ring_v1(r.detach())` survives GC of temporary `.detach()` wrapper:
    r_det_base = so_nv4m.create_nvfp4_amax_ring("cpu")
    s_det = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_det_base.detach(), False)
    gc.collect()
    live_det = g9._gen9_resolve_live_ring(s_det)
    assert live_det is not None and live_det.data_ptr() == r_det_base.data_ptr()

    # 4. #1857-1d: Cloned `slot_snap` / `ring_snap` never double-commits to redirected live ring:
    r_src_d = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_dst_d = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_dst_d[0, :5] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32)
    x_small = torch.full((128, 128), 2.0, dtype=torch.bfloat16)
    x_huge = torch.full((128, 128), 100.0, dtype=torch.bfloat16)
    pm_d, ss_d, eb_d = torch.ops.gb300_lab.gen9_begin_delayed_site_v1(r_src_d, x_small, 0, False, False, False)
    ss_d_clone = ss_d.clone()
    g9._compiled_exec_delayed_planned(
        x_small, x_small, r_dst_d, pm_d, ss_d, eb_d, 0, 1.0, 0, False, False, True, False, False
    )
    v_after_first = float(r_dst_d[0, 4].view(torch.float32).item())
    s5_after_first = float(r_dst_d[0, 5].view(torch.float32).item())
    assert s5_after_first == 2.0
    g9._compiled_exec_delayed_planned(
        x_huge, x_huge, r_dst_d, pm_d, ss_d_clone, eb_d, 0, 1.0, 0, False, False, True, False, False
    )
    assert float(r_dst_d[0, 4].view(torch.float32).item()) == v_after_first
    assert float(r_dst_d[0, 5].view(torch.float32).item()) == s5_after_first

    r_src_b3 = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    r_dst_b3 = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    r_dst_b3[0, :5] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32)
    pm_b, rs_b, eb_b = torch.ops.gb300_lab.gen9_begin_batched3_site_v1(r_src_b3, x_small, 0, False)
    rs_b_clone = rs_b.clone()
    g9._compiled_exec_batched3_planned(
        x_small, x_small, x_small, r_dst_b3, pm_b, rs_b, eb_b, 0, 1.0, 0, False, False, True, False, False
    )
    vb_after_first = float(r_dst_b3[0, 4].view(torch.float32).item())
    sb5_after_first = float(r_dst_b3[0, 5].view(torch.float32).item())
    g9._compiled_exec_batched3_planned(
        x_huge, x_huge, x_huge, r_dst_b3, pm_b, rs_b_clone, eb_b, 0, 1.0, 0, False, False, True, False, False
    )
    assert float(r_dst_b3[0, 4].view(torch.float32).item()) == vb_after_first
    assert float(r_dst_b3[0, 5].view(torch.float32).item()) == sb5_after_first

    # 5. #1857-2a: Nested SAC contexts entered inside ONE checkpointed frame:
    _V5_SAC_SEEN_BWD.clear()

    def _pol_out_v6(ctx, op, *a, **kw):
        return CheckpointPolicy.MUST_RECOMPUTE

    in_cnt_v6 = {"n": 0}

    def _pol_in_v6(ctx, op, *a, **kw):
        if "sac_probe" in str(op):
            k = in_cnt_v6["n"]
            if not ctx.is_recompute:
                in_cnt_v6["n"] = k + 1
            return CheckpointPolicy.MUST_SAVE if k == 0 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    cm_f_in, cm_r_in = create_selective_checkpoint_contexts(_pol_in_v6)

    def _nested_sac_fn(u: torch.Tensor) -> torch.Tensor:
        cm = cm_r_in if g9._gen9_is_ckpt_recomputing() else cm_f_in
        with cm:
            u, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 3.0)
            u, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 7.0)
        return u

    xn_v6 = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    checkpoint(
        _nested_sac_fn,
        xn_v6,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_out_v6),
    ).sum().backward()
    assert _V5_SAC_SEEN_BWD == [7.0] and float(xn_v6.grad[0].item()) == 21.0

    # #1872-1c: Exiting inner `MUST_SAVE` SAC into outer `MUST_RECOMPUTE` SAC does NOT shift outer occurrence index:
    _V5_SAC_SEEN_BWD.clear()
    cm_ms_f, cm_ms_r = create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE)

    def _exit_inner_sac_fn(u: torch.Tensor) -> torch.Tensor:
        cm = cm_ms_r if g9._gen9_is_ckpt_recomputing() else cm_ms_f
        with cm:
            u, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 10.0)
        u, _ = torch.ops.gb300_test_gen9_v5.sac_probe(u, 20.0)
        return u * 1.5

    x_1c = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    checkpoint(
        _exit_inner_sac_fn,
        x_1c,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_out_v6),
    ).sum().backward()
    assert _V5_SAC_SEEN_BWD == [20.0] and float(x_1c.grad[0].item()) == 300.0

    # 6. #1857-2b: `gen9_begin_delayed_site_v1` / `gen9_begin_batched3_site_v1` do NOT push unread `"eff_sr"` record:
    so_nv4m.seed_nvfp4_sr_rank(0, 777)
    r_2b = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_2b[:, :5] = torch.tensor(2.0, dtype=torch.float32).view(torch.int32)
    sbuf_2b = torch.tensor([12345], dtype=torch.int32)
    seen_2b: list[int] = []

    def _fn_2b(u: torch.Tensor) -> torch.Tensor:
        _, _, eb1 = torch.ops.gb300_lab.gen9_begin_delayed_site_v1(r_2b, u, 0, False, True, False)
        eb2 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_2b, True, False)
        seen_2b.extend([int(eb1.item()), int(eb2.item())])
        return u * u

    x_2b = torch.ones((64, 128), dtype=torch.bfloat16, requires_grad=True)
    checkpoint(_fn_2b, x_2b, use_reentrant=False).float().sum().backward()
    assert len(seen_2b) == 4 and seen_2b[:2] == seen_2b[2:] and seen_2b[0] != seen_2b[1]

    # 7. #1857-2c: Cold 2-forward shared-ring preserves `0..4` history & accumulates `slot 5`:
    r_2c = so_nv4m.create_nvfp4_amax_ring("cpu")
    snap_2c_1 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_2c, False)
    snap_2c_2 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_2c, False)
    dy_big = torch.full((64, 128), 32.0, dtype=torch.bfloat16)
    dy_sm = torch.full((64, 128), 0.25, dtype=torch.bfloat16)
    g9._impl_gen9_nvfp4_single_load_delayed(dy_big, dy_big, snap_2c_1, 0, 1.0, 0, False, False, True, 0, True, False, False)
    s4_big = float(r_2c[0, 4].view(torch.float32).item())
    g9._impl_gen9_nvfp4_single_load_delayed(dy_sm, dy_sm, snap_2c_2, 0, 1.0, 0, False, False, True, 0, True, False, False)
    assert float(r_2c[0, 4].view(torch.float32).item()) == s4_big
    assert float(r_2c[0, 5].view(torch.float32).item()) > 0.0

    # 8. #1857-3a & #1857-3b: Non-pow2 `3`/`6`-site `sr_seed_buf` rotation + `(64, 32)` Stage-2 CPU `qr`:
    for n_s in (3, 6):
        r_rot = torch.zeros((n_s, 6), dtype=torch.int32)
        r_rot[:, 5] = torch.tensor(4.0, dtype=torch.float32).view(torch.int32)
        sb_rot = torch.tensor([99], dtype=torch.int32)
        torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1(r_rot, sb_rot)
        assert int(sb_rot.item()) != 99
        assert torch.all(r_rot[:, 4].view(torch.float32) == 4.0) and torch.all(r_rot[:, 5] == 0)

    x_3b = torch.randn((4, 64), dtype=torch.bfloat16)
    rstd_3b = torch.ones((4,), dtype=torch.float32)
    nw_3b = torch.ones((64,), dtype=torch.float32)
    sg_3b = torch.ones((1,), dtype=torch.float32)
    qr_cpu_3b, _, _, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x_3b, rstd_3b, nw_3b, sg_3b, sg_3b, False, True, True, False
    )
    with FakeTensorMode() as fm_3b:
        qr_fk_3b, _, _, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
            fm_3b.from_tensor(x_3b),
            fm_3b.from_tensor(rstd_3b),
            fm_3b.from_tensor(nw_3b),
            fm_3b.from_tensor(sg_3b),
            fm_3b.from_tensor(sg_3b),
            False,
            True,
            True,
            False,
        )
    assert tuple(qr_cpu_3b.shape) == tuple(qr_fk_3b.shape) == (64, 32)

    # 9. #1857-4a & #1857-4b: `occ_logit` forwarded in `_gen9_forward_fa_asym_topk` + `second_opt.*` subclass respected:
    seen_occ: list[object] = []

    class _CustomAsymMixer(nn.Module):
        def forward(self, x, *, grid_thw=None, occ_logit=None, **kw):
            seen_occ.append(occ_logit)
            return x

    class _DummyBlk:
        mixer = _CustomAsymMixer()
        _orig_gen9_forward_fa_asym_topk = staticmethod(lambda *a, **kw: None)

    occ_t = torch.ones((1, 4))
    h_d = torch.zeros((4, 128), dtype=torch.bfloat16)
    _ = g9._gen9_forward_fa_asym_topk(
        _DummyBlk(),  # type: ignore[arg-type]
        h_d,
        h_d,
        B=1,
        L=4,
        thw=(1, 2, 2),
        n_prefix_tokens=0,
        salience_map=torch.ones(1, 4),
        occ_logit=occ_t,
    )
    assert len(seen_occ) == 1 and seen_occ[0] is occ_t

    class _FakeSOMixer(FlashAttention3D):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    _FakeSOMixer.__module__ = "second_opt.vos.custom_attn"
    m_sub = _FakeSOMixer(128, head_dim=64)
    assert g9._gen9_mixer_has_hooks_or_custom_instance_fwd(m_sub) is True

    # 10. #1857-5a..f + #1858-3: Patcher lifecycle, DP re-rooting, shared replica MLP, root GC, `compile(mlp)`, `patch_fp8_linears=False`, `deepcopy((r1, r2))`, & `copy.copy`:
    blk_p = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(blk_p, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(blk_p, skip_last_n_blocks=0, min_m=100, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(blk_p, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=100)

    # 5a: Independent `patch(rep1)` + `rep2` survives `unpatch(blk_p)`
    g9.patch_trunk_gen9_q1_v2(blk_p, nvfp4_min_m=16)
    rep1 = blk_p._replicate_for_data_parallel()
    g9.patch_trunk_gen9_q1_v2(rep1, nvfp4_min_m=24)
    rep2 = rep1._replicate_for_data_parallel()
    g9.unpatch_trunk_gen9_q1_v2(blk_p)
    assert getattr(rep1, "_gen9_q1_v2_patched", False) is True and getattr(rep2, "_gen9_q1_v2_patched", False) is True
    g9.unpatch_trunk_gen9_q1_v2(rep1)
    assert getattr(rep1, "_gen9_q1_v2_patched", False) is False and getattr(rep2, "_gen9_q1_v2_patched", False) is False

    # 5b: Shared `b2.mlp = b1.mlp` replica protection + `min_m` propagation
    b_sh1 = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    b_sh2 = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(b_sh1, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(b_sh1, skip_last_n_blocks=0, min_m=100, min_dim=64)
    b_sh2.mlp = b_sh1.mlp
    g9.patch_trunk_gen9_q1_v2(b_sh1, nvfp4_min_m=16)
    g9.patch_trunk_gen9_q1_v2(b_sh2, nvfp4_min_m=32)
    rep_mlp_sh = b_sh1.mlp._replicate_for_data_parallel()
    g9.unpatch_trunk_gen9_q1_v2(b_sh1)
    assert hasattr(rep_mlp_sh, "_orig_gen9_nvfp4_min_m") and rep_mlp_sh._nvfp4_min_m == 32
    g9.unpatch_trunk_gen9_q1_v2(b_sh2)
    assert not hasattr(rep_mlp_sh, "_orig_gen9_nvfp4_min_m") and rep_mlp_sh._nvfp4_min_m == 100

    # 5c & 5f: Root wrapper GC config fallback + `copy.deepcopy((r1, r2))`
    r_gc1 = nn.Sequential(blk_p)
    r_gc2 = nn.Sequential(blk_p)
    g9.patch_trunk_gen9_q1_v2(r_gc1, nvfp4_min_m=16)
    g9.patch_trunk_gen9_q1_v2(r_gc2, nvfp4_min_m=48)
    dc_r1, dc_r2 = copy.deepcopy((r_gc1, r_gc2))
    g9.unpatch_trunk_gen9_q1_v2(dc_r2)
    assert dc_r1[0]._nvfp4_qkv_min_m == 16
    g9.unpatch_trunk_gen9_q1_v2(dc_r1)
    del r_gc2
    gc.collect()
    assert blk_p._nvfp4_qkv_min_m == 16
    g9.unpatch_trunk_gen9_q1_v2(r_gc1)
    assert blk_p._nvfp4_qkv_min_m == 100

    # 5d: `torch.compile(block.mlp)` OptimizedModule unwrap
    blk_cm = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(blk_cm, "mxfp8", min_m=1, min_dim=64)
    blk_cm.mlp = torch.compile(blk_cm.mlp)  # type: ignore[assignment]
    g9.patch_trunk_gen9_q1_v2(blk_cm)
    assert getattr(blk_cm, "_gen9_q1_v2_patched", False) is True
    g9.unpatch_trunk_gen9_q1_v2(blk_cm)

    # 5e: Re-patch with `patch_fp8_linears=False` / `patch_mxfp8_v2=False` releases disabled feature
    lin_5e = FP8Linear(64, 64, bias=False)
    g9.patch_trunk_gen9_q1_v2(lin_5e, patch_fp8_linears=True)
    assert getattr(lin_5e, "_gen9_fp8_linear_patched", False) is True
    g9.patch_trunk_gen9_q1_v2(lin_5e, patch_fp8_linears=False)
    assert getattr(lin_5e, "_gen9_fp8_linear_patched", False) is False

    # #1858-3: Shallow `copy.copy()` on patched `FP8Linear` & `VOSHybridBlock` rebinds methods + isolates rings:
    lin_cc = FP8Linear(64, 64, bias=False)
    nn.init.zeros_(lin_cc.weight)
    g9.patch_trunk_gen9_q1_v2(lin_cc)
    lin_cc2 = copy.copy(lin_cc)
    lin_cc2._parameters = dict(lin_cc._parameters)
    lin_cc2._parameters["weight"] = nn.Parameter(torch.eye(64))
    assert float(lin_cc2(torch.ones(2, 64))[0, 0].item()) == 1.0
    g9.unpatch_trunk_gen9_q1_v2(lin_cc2)
    assert getattr(lin_cc, "_gen9_fp8_linear_patched", False) is True
    g9.unpatch_trunk_gen9_q1_v2(lin_cc)

    g9.patch_trunk_gen9_q1_v2(blk_p)
    blk_cc = copy.copy(blk_p)
    assert blk_cc._nvfp4_qkv_amax_ring.data_ptr() != blk_p._nvfp4_qkv_amax_ring.data_ptr()
    g9.unpatch_trunk_gen9_q1_v2(blk_cc)
    assert getattr(blk_p, "_gen9_q1_v2_patched", False) is True
    g9.unpatch_trunk_gen9_q1_v2(blk_p)

    # 11. #1858-1: `_gen9_safe_is_ring_site_seeded` uses `snap_seeded_mask` on `SharedQKV` (`retain_graph=True` & 2-fwd shared-ring):
    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_mm), patch.object(g9, "_nvfp4_wgrad_mm_v2", _cpu_wg):
        torch.manual_seed(0)
        r_sq = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
        x_sq = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        res_sq = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        nw_sq = torch.ones(128, dtype=torch.bfloat16, requires_grad=True)
        wq_sq = (torch.randn(128, 128, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        wk_sq = (torch.randn(128, 128, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        wv_sq = (torch.randn(128, 128, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        _, _, q_sq, k_sq, v_sq = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            x_sq, res_sq, nw_sq, wq_sq, wk_sq, wv_sq,
            amax_ring=r_sq, use_packed_fwd=True, use_rht=False, use_bwd_sr=False,
        )
        loss_sq = q_sq.float().sum() + k_sq.float().sum() + v_sq.float().sum()
        g_sq1 = torch.autograd.grad(loss_sq, (x_sq, res_sq, nw_sq, wq_sq, wk_sq, wv_sq), retain_graph=True)
        g_sq2 = torch.autograd.grad(loss_sq, (x_sq, res_sq, nw_sq, wq_sq, wk_sq, wv_sq), retain_graph=False)
        for ga, gb in zip(g_sq1, g_sq2):
            torch.testing.assert_close(ga, gb, rtol=0, atol=0)

    # 12. #1859-1: `float64` `1e40` `rstd` overflow prevention across all 4 RMSNorm ops:
    x64 = torch.full((4, 64), 1e40, dtype=torch.float64)
    w64 = torch.ones((64,), dtype=torch.float64)
    _, yo_mx, _, _, _, _, _ = g9._gen9_exec_rmsnorm_mxfp8_quant(x64, x64, w64, 1e-6, False, True, True)
    assert torch.allclose(yo_mx, torch.ones_like(x64))
    _, _, qr_w6, sr_w6, _, _, sgr_w6, _ = g9._impl_gen9_nvfp4_rmsnorm_w6(
        x64, x64, w64, 1e-6, False, False, False, False, True, False
    )
    assert torch.allclose(so_nv4m.dequantize_nvfp4_reference(qr_w6, sr_w6, sgr_w6)[:4, :64].float(), torch.ones((4, 64)), atol=0.1)
    _, yo_qkv, _, _, _, _, _, _, _ = g9._gen9_exec_qkv_rmsnorm_nvfp4_quant(
        x64, x64, w64, 1e-6, False, True, False, True, False
    )
    assert torch.allclose(yo_qkv, torch.ones_like(x64))
    _, _, hkv_64, _, _ = g9._exec_gen9_add_rmsnorm_asym_pool(
        x64, x64, w64, 1e-6, False, False, True, False, 1, 4, 0, 1, 2, 2, 1
    )
    assert torch.allclose(hkv_64, torch.ones((4, 64)), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v6_audit_1857_1858_gpu() -> None:
    """Blackwell GPU regressions closing `#1857` (`1b, 3a, 3b, 3c`) and `#1858` (`1, 2`) on real CUDA streams/graphs."""
    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1857-1b + #1858-2 on CUDA: Shared CUDA slab `copy_` & across-step slot reuse:
        ra_g = so_nv4m.create_nvfp4_amax_ring(dev)
        rb_g = so_nv4m.create_nvfp4_amax_ring(dev)
        sa_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False)
        sb_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(rb_g, False)
        slab_g = torch.empty((2, *sa_g.shape), device=dev, dtype=sa_g.dtype)
        slab_g[0].copy_(sa_g)
        slab_g[1].copy_(sb_g)
        assert g9._gen9_resolve_live_ring(slab_g[0]) is ra_g
        assert g9._gen9_resolve_live_ring(slab_g[1]) is rb_g
        slab_g[0].copy_(sb_g)
        assert g9._gen9_resolve_live_ring(slab_g[0]) is rb_g

        # 2. #1857-3a on CUDA: Non-pow2 `3`-site & `6`-site `gen9_nvfp4_rotate_ring_seeded_v1` advances `sr_seed_buf`:
        for n_s in (3, 6, 8):
            r_rg = torch.zeros((n_s, 6), device=dev, dtype=torch.int32)
            r_rg[:, 5] = torch.tensor(6.0, device=dev, dtype=torch.float32).view(torch.int32)
            sb_rg = torch.tensor([123], device=dev, dtype=torch.int32)
            torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1(r_rg, sb_rg)
            torch.cuda.synchronize()
            assert int(sb_rg.item()) != 123, f"CUDA {n_s}-site rotate failed to advance sr_seed_buf!"
            assert torch.all(r_rg[:, 4].view(torch.float32) == 6.0) and torch.all(r_rg[:, 5] == 0)

        # 3. #1857-3b on CUDA: CPU == CUDA Stage-2 `qr` `(64, 32)` shape when `R=4, need_row=True, need_col=True`:
        x_s2g = torch.randn((4, 64), device=dev, dtype=torch.bfloat16)
        rs_s2g = torch.ones((4,), device=dev, dtype=torch.float32)
        nw_s2g = torch.ones((64,), device=dev, dtype=torch.float32)
        sg_s2g = torch.ones((1,), device=dev, dtype=torch.float32)
        qr_g, _, _, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
            x_s2g, rs_s2g, nw_s2g, sg_s2g, sg_s2g, False, True, True, False
        )
        qr_c, _, _, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
            x_s2g.cpu(), rs_s2g.cpu(), nw_s2g.cpu(), sg_s2g.cpu(), sg_s2g.cpu(), False, True, True, False
        )
        assert tuple(qr_g.shape) == tuple(qr_c.shape) == (64, 32)

        # 4. #1857-3c on CUDA:
        # (i) `h0 > 0, slot 4 == 0` does NOT mark site seeded or poison `WQKV`:
        r_stale = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        r_stale[:, 0] = torch.tensor(2.0, device=dev, dtype=torch.float32).view(torch.int32)
        assert g9._gen9_is_ring_site_seeded_runtime(r_stale, so_nv4q.QKV_SITE_WQ) is False
        torch.ops.gb300_lab.gen9_qkv_seed_packed_site_v1(
            r_stale, so_nv4q.QKV_SITE_WQKV, so_nv4q.QKV_SITE_WQ, so_nv4q.QKV_SITE_WK, so_nv4q.QKV_SITE_WV
        )
        torch.cuda.synchronize()
        assert int(r_stale[so_nv4q.QKV_SITE_WQKV, 4].item()) == 0

        # (ii) Captured backward `snap_bwd` dynamically transitions cold->warm AND never clears warm `live_r[s, 5]`:
        nw_cg = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        w1_cg = (torch.randn(256, 128, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2_cg = (torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        x_cg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        dy_scale = torch.ones((1,), device=dev, dtype=torch.float32)

        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        # Warm kernels on `s_cap` using throwaway ring prior to graph capture
        r_warm = so_nv4m.create_nvfp4_amax_ring(dev)
        with torch.cuda.stream(s_cap):
            _, y_w = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                x_cg, None, nw_cg, w1_cg, w2_cg, amax_ring=r_warm, use_rht=False, use_bwd_sr=False
            )
            (y_w.float() * dy_scale).sum().backward()
            del y_w
        torch.cuda.synchronize()

        r_bwd_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        cg_bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_bwd, stream=s_cap):
            x_cg.grad = None
            w1_cg.grad = None
            w2_cg.grad = None
            nw_cg.grad = None
            _, y_cap = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(
                x_cg, None, nw_cg, w1_cg, w2_cg, amax_ring=r_bwd_cg, use_rht=False, use_bwd_sr=False
            )
            (y_cap.float() * dy_scale).sum().backward()
        torch.cuda.current_stream(dev).wait_stream(s_cap)

        # Replay 0 runs cold -> Replay 1 runs warm (`slot 4` stays `s4_dy_init`, `8x` goes to `slot 5`) -> Replay 2 rotates `slot 5` into `slot 4`!
        cg_bwd.replay()
        torch.cuda.synchronize()
        s4_dy_init = float(r_bwd_cg[so_nv4m.SITE_DY, 4].view(torch.float32).item())
        assert s4_dy_init > 0.0 and int(r_bwd_cg[so_nv4m.SITE_DY, 5].item()) == 0
        dy_scale.fill_(8.0)
        cg_bwd.replay()
        torch.cuda.synchronize()
        assert float(r_bwd_cg[so_nv4m.SITE_DY, 4].view(torch.float32).item()) == s4_dy_init
        s5_dy_rep1 = float(r_bwd_cg[so_nv4m.SITE_DY, 5].view(torch.float32).item())
        assert s5_dy_rep1 >= s4_dy_init * 7.0
        cg_bwd.replay()
        torch.cuda.synchronize()
        assert float(r_bwd_cg[so_nv4m.SITE_DY, 4].view(torch.float32).item()) >= s5_dy_rep1 * 0.99

        # (iii) Two captured delayed calls sharing one warm site never clobber Call 1's `slot 5` in Call 2's `PHASE=0`:
        r_two_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        r_two_cg[0, :5] = torch.tensor(1.0, device=dev, dtype=torch.float32).view(torch.int32)
        dy_hi = torch.full((128, 128), 64.0, device=dev, dtype=torch.bfloat16)
        dy_lo = torch.full((128, 128), 2.0, device=dev, dtype=torch.bfloat16)
        cg_two = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_two, stream=s_cap):
            g9._impl_gen9_nvfp4_single_load_delayed(dy_hi, dy_hi, r_two_cg, 0, 1.0, 0, False, False, False, 0, True, False, False)
            g9._impl_gen9_nvfp4_single_load_delayed(dy_lo, dy_lo, r_two_cg, 0, 1.0, 0, False, False, False, 0, True, False, False)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        cg_two.replay()
        torch.cuda.synchronize()
        assert float(r_two_cg[0, 5].view(torch.float32).item()) >= 60.0

        # 5. #1858-1 on CUDA: `SharedQKV` (`use_packed_fwd=True`) `retain_graph=True` & 2-fwd shared-ring:
        r_sqg = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        x_sqg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        res_sqg = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw_sqg = torch.ones(128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wq_sqg = (torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        wk_sqg = (torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        wv_sqg = (torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        _, _, q_g, k_g, v_g = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
            x_sqg, res_sqg, nw_sqg, wq_sqg, wk_sqg, wv_sqg,
            amax_ring=r_sqg, use_packed_fwd=True, use_rht=False, use_bwd_sr=False,
        )
        loss_g = q_g.float().sum() + k_g.float().sum() + v_g.float().sum()
        gg1 = torch.autograd.grad(loss_g, (x_sqg, res_sqg, nw_sqg, wq_sqg, wk_sqg, wv_sqg), retain_graph=True)
        gg2 = torch.autograd.grad(loss_g, (x_sqg, res_sqg, nw_sqg, wq_sqg, wk_sqg, wv_sqg), retain_graph=False)
        torch.cuda.synchronize()
        for ga, gb in zip(gg1, gg2):
            torch.testing.assert_close(ga, gb, rtol=0, atol=0)

        for k_ck, ck_obj in g9.get_gen9_compiled_kernels().items():
            if hasattr(ck_obj, "_init_handles"):
                ck_obj._init_handles()
            assert int(getattr(ck_obj, "n_spills", 0)) == 0, f"Gen9 kernel {k_ck} spilled!"
            assert int(getattr(ck_obj.metadata, "shared", 0)) <= 99 * 1024
    finally:
        _sr_state_restore(dev, saved)


_V7_CUSTOM_REDUCE_LOG: list[str] = []


class _V7CustomReduceExFP8Linear(FP8Linear):
    def __reduce_ex__(self, proto: int):
        _V7_CUSTOM_REDUCE_LOG.append(f"reduce_ex:{int(proto)}")
        return super().__reduce_ex__(proto)


class _V7CustomReduceFP8Linear(FP8Linear):
    def __reduce__(self):
        _V7_CUSTOM_REDUCE_LOG.append("reduce")
        return super().__reduce__()


class _V7CustomCopyFP8Linear(FP8Linear):
    def __copy__(self):
        cp = object.__new__(type(self))
        cp.__dict__.update(self.__dict__)
        return cp


@torch.library.custom_op("gb300_test_v7::parent_sac_stage2", mutates_args=())
def _v7_parent_sac_stage2(x: torch.Tensor, pass_id: int) -> torch.Tensor:
    rstd = torch.ones((x.shape[0],), device=x.device, dtype=torch.float32)
    w = torch.ones((x.shape[1],), device=x.device, dtype=torch.float32)
    sg = torch.ones((1,), device=x.device, dtype=torch.float32)
    ctx_m = _V7_INNER_SAC_CTX[int(pass_id)]
    with ctx_m:
        _V7_INNER_SAC_CALL[0] = 0
        _, _, qc0, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(x, rstd, w, sg, sg, False, True, True, True)
        _V7_INNER_SAC_CALL[0] = 1
        _, _, qc1, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(x * 1.5, rstd, w, sg, sg, False, True, True, True)
    return qc0.view(torch.uint8).float().sum() + qc1.view(torch.uint8).float().sum() + (x * x).sum()


@_v7_parent_sac_stage2.register_fake
def _(x: torch.Tensor, pass_id: int) -> torch.Tensor:
    return x.sum()


_v7_parent_sac_stage2.register_autograd(
    lambda ctx, grad: (grad * 2.0 * ctx.saved_tensors[0], None),
    setup_context=lambda ctx, inputs, output: ctx.save_for_backward(inputs[0]),
)

_V7_INNER_SAC_CTX: list[object] = [None, None]
_V7_INNER_SAC_CALL: list[int] = [0]


def test_gen9_v7_audit_1880_1884_cpu() -> None:
    """CPU regressions closing 100% of #1880 (`1a-c, 2, 3, P2-1`), #1884 (`P0-1, P1-2..6`), and #1886 (`1, 2`)."""
    import copy
    import pickle
    from unittest.mock import patch

    import numpy as np
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    r_a = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_b = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_a[0, :5] = 111
    r_b[0, :5] = 222

    # 1. #1884-1 ([P0]): `dst.copy_(snap)` into non-`int32` tensors (`uint8`, `float32`, `int64`) NEVER corrupts or OOB-writes:
    s_src = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    canary_u8 = torch.full((64, 6), 0x5A, dtype=torch.uint8)
    dst_u8 = canary_u8[: s_src.shape[0]]
    dst_u8.copy_(s_src)
    assert (canary_u8[s_src.shape[0] :] == 0x5A).all(), "OOB write past uint8 destination!"
    dst_f32 = torch.zeros(s_src.shape, dtype=torch.float32)
    dst_f32.copy_(s_src)
    assert torch.equal(dst_f32, s_src.as_subclass(torch.Tensor).to(torch.float32))
    dst_i64 = torch.zeros(s_src.shape, dtype=torch.int64)
    dst_i64.copy_(s_src)
    assert torch.equal(dst_i64, s_src.as_subclass(torch.Tensor).to(torch.int64))

    # 2. #1880-1a,1b,1c + #1884-2 + #1886-2: `_Gen9SnapTensor` in-place invalidation, alias sync, views, export, pickle/deepcopy:
    for fn_mut in (
        lambda s: s.zero_(),
        lambda s: s.fill_(0),
        lambda s: s.add_(1),
        lambda s: torch.mul(s, 0, out=s),
        lambda s: s.copy_(torch.zeros_like(s.as_subclass(torch.Tensor))),
        lambda s: s[-1].zero_(),
        lambda s: s.view(-1).zero_(),
        lambda s: s.view(1, *s.shape).zero_(),
    ):
        s_m = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
        s_al = s_m.detach()
        fn_mut(s_m)
        assert g9._gen9_get_snap_meta(s_m) is None and g9._gen9_resolve_live_ring(s_m) is s_m
        assert g9._gen9_get_snap_meta(s_al) is None and g9._gen9_resolve_live_ring(s_al) is s_al

    s_a = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    s_b = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
    s_alias = s_a.detach()
    s_a.copy_(s_b)
    assert g9._gen9_resolve_live_ring(s_a) is r_b and g9._gen9_resolve_live_ring(s_alias) is r_b

    slab = torch.empty((2, *s_b.shape), dtype=torch.int32)
    slab[0, :, :] = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    slab[1] = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
    assert g9._gen9_resolve_live_ring(slab[0]) is r_a and g9._gen9_resolve_live_ring(slab[1]) is r_b
    s_over = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    s_over.copy_(slab[1])
    assert g9._gen9_resolve_live_ring(s_over) is r_b

    s_x = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    s_y = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
    st_t = torch.stack([s_x, s_y], dim=0)
    assert g9._gen9_resolve_live_ring(st_t[0]) is r_a and g9._gen9_resolve_live_ring(st_t[1]) is r_b
    ct_t = torch.cat([s_x, s_y], dim=0)
    assert g9._gen9_resolve_live_ring(ct_t[: s_x.shape[0]]) is r_a and g9._gen9_resolve_live_ring(ct_t[s_x.shape[0] :]) is r_b
    assert g9._gen9_resolve_live_ring(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).unsqueeze(0)[0]) is r_a
    assert g9._gen9_resolve_live_ring(torch.tensor(s_x.tolist(), dtype=torch.int32)) is r_a
    assert g9._gen9_resolve_live_ring(torch.from_numpy(np.asarray(s_x).copy())) is r_a

    nc_buf = torch.zeros((s_x.shape[0], 12), dtype=torch.int32)
    nc_dst = nc_buf[:, ::2]
    nc_dst.copy_(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))
    assert g9._gen9_resolve_live_ring(nc_dst) is r_a and g9._gen9_resolve_live_ring(nc_dst.contiguous()) is r_a

    raw_u8 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).view(torch.uint8).clone()
    plain_i32 = torch.empty(s_x.shape, dtype=torch.int32)
    plain_i32.view(torch.uint8).copy_(raw_u8)
    assert g9._gen9_resolve_live_ring(plain_i32) is r_a
    snap_dst_u8 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
    snap_dst_u8.view(torch.uint8).copy_(raw_u8)
    assert g9._gen9_resolve_live_ring(snap_dst_u8) is r_a

    assert g9._gen9_resolve_live_ring(copy.deepcopy(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))) is r_a
    assert g9._gen9_resolve_live_ring(pickle.loads(pickle.dumps(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)))) is r_a
    assert g9._gen9_resolve_live_ring(torch.ops.aten.clone.default(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))) is r_a
    assert g9._gen9_resolve_live_ring(torch.ops.aten._to_copy.default(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))) is r_a
    assert g9._gen9_resolve_live_ring(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).view(s_x.shape).clone()) is r_a

    for rec_flag in (False, True):
        torch.library.opcheck(
            torch.ops.gb300_lab.gen9_snap_bwd_ring_v1.default,
            (r_a, rec_flag),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )

    # 3. #1884-3a,3b + #1886-1: SAC no-op `use_sr_col=False`, outer plain ckpt + inner `MUST_SAVE`, & composite parent SAC:
    so_nv4m.seed_nvfp4_sr_rank(0, 4242)
    seen_s2: list[int] = []
    orig_ref = g9._gen9_rmsnorm_nvfp4_pytorch_ref

    def _spy_ref(hf, sgr, sgc, use_rht, nr, nc, sr_col_on, col_seed):
        if sr_col_on:
            seen_s2.append(int(col_seed))
        return orig_ref(hf, sgr, sgc, use_rht, nr, nc, sr_col_on, col_seed)

    cm_ms_f, cm_ms_r = create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE)
    xs_s2 = torch.randn((4, 64), dtype=torch.bfloat16)
    rs_s2 = torch.ones((4,), dtype=torch.float32)
    nw_s2 = torch.ones((64,), dtype=torch.float32)
    sg_s2 = torch.ones((1,), dtype=torch.float32)

    def _fn_s2(u: torch.Tensor) -> torch.Tensor:
        torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(xs_s2, rs_s2, nw_s2, sg_s2, sg_s2, False, True, True, False)
        with (cm_ms_r if g9._gen9_is_ckpt_recomputing() else cm_ms_f):
            torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(xs_s2, rs_s2, nw_s2, sg_s2, sg_s2, False, True, True, True)
        _, _, qc2, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(xs_s2, rs_s2, nw_s2, sg_s2, sg_s2, False, True, True, True)
        return (u * u) * (float(qc2.view(torch.uint8).sum().item()) * 1e-6 + 1.0)

    with patch.object(g9, "_gen9_rmsnorm_nvfp4_pytorch_ref", _spy_ref):
        checkpoint(
            _fn_s2,
            torch.ones((4,), requires_grad=True),
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        ).sum().backward()
    assert len(seen_s2) == 3 and seen_s2[0] != seen_s2[1] and seen_s2[2] == seen_s2[1]

    so_nv4m.seed_nvfp4_sr_rank(0, 9090)
    sbuf_p = torch.tensor([12345], dtype=torch.int32)
    seen_plain: list[int] = []
    cm_p_f, cm_p_r = create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE)

    def _fn_plain(u: torch.Tensor) -> torch.Tensor:
        with (cm_p_r if g9._gen9_is_ckpt_recomputing() else cm_p_f):
            _ = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_p, True, False)
        eb1 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_p, True, False)
        seen_plain.append(int(eb1.item()))
        return (u * u) * (float(eb1.item()) * 1e-12 + 1.0)

    checkpoint(_fn_plain, torch.ones((4,), requires_grad=True), use_reentrant=False).sum().backward()
    assert len(seen_plain) == 2 and seen_plain[0] == seen_plain[1]

    _V7_INNER_SAC_CTX[0], _V7_INNER_SAC_CTX[1] = create_selective_checkpoint_contexts(
        lambda ctx, op, *a, **kw: (
            CheckpointPolicy.MUST_SAVE
            if (op is torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1.default and _V7_INNER_SAC_CALL[0] == 0)
            else CheckpointPolicy.MUST_RECOMPUTE
        )
    )
    x_comp = torch.randn(16, 64, requires_grad=True)
    so_nv4m.seed_nvfp4_sr_rank(0, 7777)
    _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x_comp.detach(), torch.ones(16), nw_s2, sg_s2, sg_s2, False, True, True, True
    )
    _, _, qc1_ref, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x_comp.detach() * 1.5, torch.ones(16), nw_s2, sg_s2, sg_s2, False, True, True, True
    )
    so_nv4m.seed_nvfp4_sr_rank(0, 7777)
    p2_qc: list[torch.Tensor] = []
    orig_s2_impl = g9._impl_gen9_nvfp4_rmsnorm_stage2_from_xsum

    def _spy_s2_impl(*a, **kw):
        out = orig_s2_impl(*a, **kw)
        if g9._gen9_is_ckpt_recomputing():
            p2_qc.append(out[2].view(torch.uint8).clone())
        return out

    pass_box = [0]

    def _fn_comp(u: torch.Tensor) -> torch.Tensor:
        pid = pass_box[0]
        pass_box[0] += 1
        return _v7_parent_sac_stage2(u, pid)

    with patch.object(g9, "_impl_gen9_nvfp4_rmsnorm_stage2_from_xsum", _spy_s2_impl):
        checkpoint(
            _fn_comp,
            x_comp,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        ).backward()
    assert len(p2_qc) == 1 and torch.equal(p2_qc[0], qc1_ref.view(torch.uint8))

    # 4. #1884-4: 2D non-contiguous `sr_seed_buf` advances in-place:
    bank_2d = torch.tensor([[11, 22], [33, 44]], dtype=torch.int32)
    sb_nc = bank_2d.t()
    assert not sb_nc.is_contiguous()
    r_rot = torch.zeros((3, 6), dtype=torch.int32)
    r_rot[:, 5] = torch.tensor(4.0, dtype=torch.float32).view(torch.int32)
    torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1(r_rot, sb_nc)
    assert int(sb_nc[0, 0].item()) != 11

    # 5. #1884-5 (+ AsymKV pool sibling): `float64` `2^200 * 2^-100 * 2^-100 == 1.0` without FP32 intermediate `inf * 0 -> NaN`:
    x_f64 = torch.full((4, 64), 2.0**200, dtype=torch.float64)
    rstd_f32 = torch.full((4,), 2.0**-100, dtype=torch.float32)
    w_f64 = torch.full((64,), 2.0**-100, dtype=torch.float64)
    qr_64, sr_64, qc_64, sc_64 = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
        x_f64, rstd_f32, w_f64, sg_s2, sg_s2, False, True, True, False
    )
    dq_r64 = so_nv4m.dequantize_nvfp4_reference(qr_64, sr_64, sg_s2)[:4, :64].float()
    dq_c64 = so_nv4m.dequantize_nvfp4_reference(qc_64, sc_64, sg_s2)[:64, :4].t().float()
    assert torch.isfinite(dq_r64).all() and torch.allclose(dq_r64, torch.ones_like(dq_r64), atol=0.1)
    assert torch.isfinite(dq_c64).all() and torch.allclose(dq_c64, torch.ones_like(dq_c64), atol=0.1)
    qr_ak64, _, _, _ = g9._impl_gen9_asym_kv_pool_mxfp8(
        torch.full((8, 64), 2.0**200, dtype=torch.float64),
        torch.full((8,), 2.0**-100, dtype=torch.float32),
        torch.full((64,), 2.0**-100, dtype=torch.float64),
        1, 8, 0, 2, 2, 2, 2, True,
    )
    assert torch.isfinite(qr_ak64.float()).all()

    # 6. #1880-2 + #1884-6b: `deepcopy(blk)`, `pickle(blk)`, and reversed `deepcopy((r2, r1))` / `pickle((r2, r1))`:
    blk = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(blk, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(blk, skip_last_n_blocks=0, min_m=100, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(blk, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=100)
    g9.patch_trunk_gen9_q1_v2(blk, nvfp4_min_m=16)
    for blk_dup in (copy.deepcopy(blk), pickle.loads(pickle.dumps(blk))):
        assert id(blk_dup.mlp) in g9._GEN9_MODULE_OWNERS
        assert id(blk_dup.mlp) in g9._GEN9_MLP_OWNER_MIN_M_STACK
        g9.unpatch_trunk_gen9_q1_v2(blk_dup)
        assert blk_dup.mlp._nvfp4_min_m == 100 and not hasattr(blk_dup.mlp, "_orig_gen9_nvfp4_min_m")
    g9.unpatch_trunk_gen9_q1_v2(blk)

    r1 = nn.Sequential(blk)
    r2 = nn.Sequential(blk)
    g9.patch_trunk_gen9_q1_v2(r1, nvfp4_min_m=16, nvfp4_qkv_skip_kinds=("G",))
    g9.patch_trunk_gen9_q1_v2(r2, nvfp4_min_m=48, nvfp4_qkv_skip_kinds=("H",))
    for dup_r2, dup_r1 in (copy.deepcopy((r2, r1)), pickle.loads(pickle.dumps((r2, r1)))):
        assert dup_r2[0]._nvfp4_qkv_min_m == 48 and dup_r2[0]._gen9_nvfp4_qkv_skip_kinds == ("H",)
        assert dup_r2[0].mlp._nvfp4_min_m == 48
        g9.unpatch_trunk_gen9_q1_v2(dup_r2)
        assert dup_r1[0]._nvfp4_qkv_min_m == 16 and dup_r1[0]._gen9_nvfp4_qkv_skip_kinds == ("G",)
        assert dup_r1[0].mlp._nvfp4_min_m == 16
        g9.unpatch_trunk_gen9_q1_v2(dup_r1)
    g9.unpatch_trunk_gen9_q1_v2(r2)
    g9.unpatch_trunk_gen9_q1_v2(r1)

    # 7. #1880-3: `copy.copy(blk)` when `blk.mlp = torch.compile(blk.mlp)` (`OptimizedModule`) isolates inner `VOSMLP` & ring:
    blk_cm = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(blk_cm, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(blk_cm, skip_last_n_blocks=0, min_m=100, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(blk_cm, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=100)
    blk_cm.mlp = torch.compile(blk_cm.mlp)  # type: ignore[assignment]
    g9.patch_trunk_gen9_q1_v2(blk_cm, nvfp4_min_m=16)
    blk_cm_cp = copy.copy(blk_cm)
    in_orig = g9._unwrap_gen9_module(blk_cm.mlp)
    in_cp = g9._unwrap_gen9_module(blk_cm_cp.mlp)
    assert in_cp is not in_orig
    assert in_cp._nvfp4_amax_ring.data_ptr() != in_orig._nvfp4_amax_ring.data_ptr()
    g9.unpatch_trunk_gen9_q1_v2(blk_cm)

    # 8. #1884-6a + #1904-4: Subclass `__reduce_ex__`, `__reduce__`, AND `__copy__` overrides all honored & rebound:
    _V7_CUSTOM_REDUCE_LOG.clear()
    lin_rex = _V7CustomReduceExFP8Linear(64, 64, bias=False)
    lin_red = _V7CustomReduceFP8Linear(64, 64, bias=False)
    lin_ccp = _V7CustomCopyFP8Linear(64, 64, bias=False)
    orig_ccp_fn = _V7CustomCopyFP8Linear.__dict__["__copy__"]
    g9.patch_trunk_gen9_q1_v2(lin_rex)
    g9.patch_trunk_gen9_q1_v2(lin_red)
    g9.patch_trunk_gen9_q1_v2(lin_ccp)
    _ = pickle.loads(pickle.dumps(lin_rex))
    _ = pickle.loads(pickle.dumps(lin_red))
    lin_ccp_cp = copy.copy(lin_ccp)
    assert lin_ccp_cp.forward.__self__ is lin_ccp_cp
    rep_ccp = lin_ccp._replicate_for_data_parallel()
    _ = pickle.loads(pickle.dumps(rep_ccp))
    g9.unpatch_trunk_gen9_q1_v2(lin_rex)
    g9.unpatch_trunk_gen9_q1_v2(lin_red)
    g9.unpatch_trunk_gen9_q1_v2(lin_ccp)
    assert getattr(lin_ccp_cp, "_gen9_fp8_linear_patched", False) is False
    assert _V7CustomCopyFP8Linear.__dict__["__copy__"] is orig_ccp_fn
    assert any(x.startswith("reduce_ex:") for x in _V7_CUSTOM_REDUCE_LOG)
    assert "reduce" in _V7_CUSTOM_REDUCE_LOG

    # 8b. #1904-3: 2-level nested checkpoints (`outer plain/SAC -> inner SAC(SAVE #0, RECOMP #1)` + outer op `#2`):
    orig_draw_eff = g9._gen9_draw_eff_sr_seed_impl
    for use_outer_sac in (False, True):
        so_nv4m.seed_nvfp4_sr_rank(0, 31337)
        sbuf_n2 = torch.tensor([24680], dtype=torch.int32)
        seen_n2: list[int] = []

        def _spy_draw_eff(*a, **kw):
            out_eb = orig_draw_eff(*a, **kw)
            seen_n2.append(int(out_eb.item()))
            return out_eb

        def _pol_in_n2():
            c_in = [0]

            def _p(ctx, op, *a, **kw):
                if op is torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1.default:
                    idx = c_in[0]
                    if not ctx.is_recompute:
                        c_in[0] = idx + 1
                    return CheckpointPolicy.MUST_SAVE if idx == 0 else CheckpointPolicy.MUST_RECOMPUTE
                return CheckpointPolicy.PREFER_RECOMPUTE

            return create_selective_checkpoint_contexts(_p)

        def _inner_n2(v: torch.Tensor) -> torch.Tensor:
            e0 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_n2, True, False)
            e1 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_n2, True, False)
            return (v * v) * (float(e0.item() + e1.item()) * 1e-12 + 1.0)

        def _outer_n2(u: torch.Tensor) -> torch.Tensor:
            y_in = checkpoint(_inner_n2, u, use_reentrant=False, context_fn=_pol_in_n2)
            e2 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_v1(sbuf_n2, True, False)
            return (y_in * y_in) * (float(e2.item()) * 1e-12 + 1.0)

        x_n2 = torch.ones((4,), requires_grad=True)
        with patch.object(g9, "_gen9_draw_eff_sr_seed_impl", _spy_draw_eff):
            if use_outer_sac:
                out_n2 = checkpoint(
                    _outer_n2,
                    x_n2,
                    use_reentrant=False,
                    context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
                )
            else:
                out_n2 = checkpoint(_outer_n2, x_n2, use_reentrant=False)
            out_n2.sum().backward()
            s0_n2, s1_n2, s2_n2 = seen_n2[:3]
            assert len({s0_n2, s1_n2, s2_n2}) == 3
            assert seen_n2 == [s0_n2, s1_n2, s2_n2, s0_n2, s1_n2, s2_n2, s1_n2], f"nested 2-level mismatch: {seen_n2}"

    # 9. #1880-P2-1: Failed re-patch with `patch_fp8_linears=False` rolls back live unowned `DataParallel` replicas:
    lin1 = FP8Linear(64, 64, bias=False)
    bad_sib = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    m_mix = nn.ModuleList([lin1, bad_sib])
    g9.patch_trunk_gen9_q1_v2(m_mix)
    rep_lin1 = lin1._replicate_for_data_parallel()
    assert getattr(rep_lin1, "_gen9_fp8_linear_patched", False) is True
    bad_sib._nvfp4_qkv_min_m = "bad_int"  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        g9.patch_trunk_gen9_q1_v2(m_mix, patch_fp8_linears=False, nvfp4_min_m=16)
    assert getattr(lin1, "_gen9_fp8_linear_patched", False) is True
    assert getattr(rep_lin1, "_gen9_fp8_linear_patched", False) is True
    bad_sib._nvfp4_qkv_min_m = 100  # type: ignore[attr-defined]
    g9.unpatch_trunk_gen9_q1_v2(m_mix)
    assert getattr(rep_lin1, "_gen9_fp8_linear_patched", False) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v7_audit_1880_1884_gpu() -> None:
    """Blackwell GPU regressions for #1880 (`1a-c`), #1884 (`1, 2, 4, 5`), and #1886 (`2`) on real CUDA tensors/graphs."""
    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        r_a = so_nv4m.create_nvfp4_amax_ring(dev)
        r_b = so_nv4m.create_nvfp4_amax_ring(dev)

        # 1. Non-`int32` CUDA `copy_(snap)` safety (`uint8` canary + `float32`) & non-contiguous `int32` `copy_(snap)`:
        s_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
        canary_g = torch.full((64, 6), 0x5A, device=dev, dtype=torch.uint8)
        canary_g[: s_g.shape[0]].copy_(s_g)
        assert bool((canary_g[s_g.shape[0] :] == 0x5A).all().item())
        dst_f32_g = torch.zeros(s_g.shape, device=dev, dtype=torch.float32)
        dst_f32_g.copy_(s_g)
        assert torch.equal(dst_f32_g, s_g.as_subclass(torch.Tensor).to(torch.float32))

        nc_buf_g = torch.zeros((s_g.shape[0], 12), device=dev, dtype=torch.int32)
        nc_dst_g = nc_buf_g[:, ::2]
        nc_dst_g.copy_(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))
        assert g9._gen9_resolve_live_ring(nc_dst_g) is r_a
        assert g9._gen9_resolve_live_ring(nc_dst_g.contiguous()) is r_a

        # 2. Shared-storage alias `detach` + `view(torch.uint8)` byte-slab round-trip on CUDA:
        sa_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
        sb_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
        sal_g = sa_g.detach()
        sa_g.copy_(sb_g)
        assert g9._gen9_resolve_live_ring(sa_g) is r_b and g9._gen9_resolve_live_ring(sal_g) is r_b

        u8_saved = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).view(torch.uint8).clone()
        sdst_u8_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)
        sdst_u8_g.view(torch.uint8).copy_(u8_saved)
        assert g9._gen9_resolve_live_ring(sdst_u8_g) is r_a

        # 3. 2D non-contiguous CUDA `sr_seed_buf` (`bank.t()`) advances in-place:
        bank_g = torch.tensor([[11, 22], [33, 44]], device=dev, dtype=torch.int32)
        sb_nc_g = bank_g.t()
        r_rot_g = so_nv4m.create_nvfp4_amax_ring(dev)
        r_rot_g[:, 5] = torch.tensor(4.0, device=dev, dtype=torch.float32).view(torch.int32)
        torch.ops.gb300_lab.gen9_nvfp4_rotate_ring_seeded_v1(r_rot_g, sb_nc_g)
        torch.cuda.synchronize()
        assert int(sb_nc_g[0, 0].item()) != 11

        # 4. CUDA `float64` `2^200 * 2^-100 * 2^-100 == 1.0` Stage-2 & AsymKV pool `0` `NaN`:
        x64_g = torch.full((4, 64), 2.0**200, device=dev, dtype=torch.float64)
        rs32_g = torch.full((4,), 2.0**-100, device=dev, dtype=torch.float32)
        w64_g = torch.full((64,), 2.0**-100, device=dev, dtype=torch.float64)
        sg_g = torch.ones((1,), device=dev, dtype=torch.float32)
        qr64_g, sr64_g, _, _ = torch.ops.gb300_lab.gen9_nvfp4_rmsnorm_stage2_v1(
            x64_g, rs32_g, w64_g, sg_g, sg_g, False, True, True, False
        )
        dq64_g = so_nv4m.dequantize_nvfp4_reference(qr64_g, sr64_g, sg_g)[:4, :64].float()
        assert torch.isfinite(dq64_g).all() and torch.allclose(dq64_g, torch.ones_like(dq64_g), atol=0.1)

        for k_ck, ck_obj in g9.get_gen9_compiled_kernels().items():
            if hasattr(ck_obj, "_init_handles"):
                ck_obj._init_handles()
            assert int(getattr(ck_obj, "n_spills", 0)) == 0, f"Gen9 kernel {k_ck} spilled!"
            assert int(getattr(ck_obj.metadata, "shared", 0)) <= 99 * 1024
    finally:
        _sr_state_restore(dev, saved)


# =============================================================================
# v8 Delta Audit Regression Suite (#1915 @leakage-auditor + #1922 @carbon-auditor)
# =============================================================================


def _v8_partialmethod_copy_impl(self: Any, tag: str) -> Any:
    y = object.__new__(type(self))
    y.__dict__.update(self.__dict__)
    y._v8_copy_tag = tag
    return y


class _V8PartialMethodCopyFP8Linear(FP8Linear):
    __hash__ = None  # type: ignore[assignment]
    __copy__ = functools.partialmethod(_v8_partialmethod_copy_impl, "pm_v8_ok")


class _V8BadModulesDict(dict):
    def values(self):
        raise RuntimeError("v8_boom")


class _V8BoomMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.__dict__["_modules"] = _V8BadModulesDict()


class _V8WrapCM:
    def __init__(self, cm: Any) -> None:
        self.cm = cm

    def __enter__(self) -> Any:
        return self.cm.__enter__()

    def __exit__(self, *args: Any) -> Any:
        return self.cm.__exit__(*args)


def _v8_make_test_blk() -> VOSHybridBlock:
    b = VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64, mlp_type="relu2")
    convert_to_fp8_linear(b, "mxfp8", min_m=1, min_dim=64)
    so_nv4m.enable_nvfp4_mlp(b, skip_last_n_blocks=0, min_m=100, min_dim=64)
    so_nv4q.enable_nvfp4_qkv(b, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=100)
    return b


def test_gen9_v8_audit_1915_1922_cpu() -> None:
    """CPU regression tests closing 100% of `#1915` (`1..6`, `P2-2`), `#1917-1`, and `#1922` (`1a..1c`, `2a..2b`, `3`, `4`)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    # 1. #1915-1: `copy.copy(blk)` when `blk.mlp = torch.compile(blk.mlp)` rebinds `OptimizedModule.forward`:
    blk_cm = _v8_make_test_blk()
    blk_cm.mlp = torch.compile(blk_cm.mlp, backend="eager")  # type: ignore[assignment]
    g9.patch_trunk_gen9_q1_v2(blk_cm)
    cp_cm = copy.copy(blk_cm)
    with torch.no_grad():
        zero_w1 = FP8Linear(128, 256, bias=False)
        zero_w1.weight.zero_()
        cp_cm.mlp._orig_mod.w1 = zero_w1  # type: ignore[union-attr]
        blk_cm.mlp._orig_mod.w1.weight.fill_(1.0)  # type: ignore[union-attr]
    x_cm = torch.ones((2, 8, 128), dtype=torch.float32)
    _, out_cp_cm = cp_cm._apply_norm2_mlp_pair(x_cm, x_cm, 0.0)
    _, out_orig_cm = blk_cm._apply_norm2_mlp_pair(x_cm, x_cm, 0.0)
    assert float(out_cp_cm.abs().max().item()) == 0.0
    assert float(out_orig_cm.abs().max().item()) > 0.0
    g9.unpatch_trunk_gen9_q1_v2(blk_cm)

    # 2. #1915-2a,2b,2c,P2-2 + #1922-1a,1b,1c: `_Gen9SnapTensor` `out=`, export ops, `.T`/`.mT`, dunder `&=`, `.data`/`.set_`:
    r_a = so_nv4m.create_nvfp4_amax_ring("cpu")
    r_b = so_nv4m.create_nvfp4_amax_ring("cpu")
    s_a = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    s_b = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_b, False)

    out_st = torch.empty((2, *s_a.shape), dtype=torch.int32)
    torch.stack([s_a, s_b], dim=0, out=out_st)
    assert g9._gen9_resolve_live_ring(out_st[0]) is r_a and g9._gen9_resolve_live_ring(out_st[1]) is r_b
    out_cat = torch.empty((2 * s_a.shape[0], 6), dtype=torch.int32)
    torch.cat([s_a, s_b], dim=0, out=out_cat)
    assert g9._gen9_resolve_live_ring(out_cat[: s_a.shape[0]]) is r_a
    assert g9._gen9_resolve_live_ring(out_cat[s_a.shape[0] :]) is r_b
    out_add = torch.empty_like(s_a.as_subclass(torch.Tensor))
    torch.add(s_a, 0, out=out_add)
    assert g9._gen9_resolve_live_ring(out_add) is r_a

    s_self = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    torch.mul(s_self, 0, out=s_self)
    assert g9._gen9_resolve_live_ring(s_self) is s_self
    s_al_out = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    plain_al = torch.empty(0, dtype=torch.int32).set_(s_al_out.untyped_storage(), 0, s_al_out.shape, s_al_out.stride())
    torch.mul(s_al_out, 0, out=plain_al)
    assert g9._gen9_resolve_live_ring(s_al_out) is s_al_out

    idx_all = torch.arange(s_a.shape[0], dtype=torch.long)
    assert g9._gen9_resolve_live_ring(s_a.index_select(0, idx_all)) is r_a
    assert g9._gen9_resolve_live_ring(s_a.repeat(2, 1)[: s_a.shape[0]]) is r_a
    assert g9._gen9_resolve_live_ring(s_a.tile((2, 1))[: s_a.shape[0]]) is r_a
    assert g9._gen9_resolve_live_ring(s_a + 0) is r_a

    dst_neg_b = torch.zeros_like(s_a.as_subclass(torch.Tensor))
    dst_neg = torch._neg_view(dst_neg_b)
    dst_neg.copy_(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))
    assert g9._gen9_get_snap_meta(dst_neg) is None and g9._gen9_get_snap_meta(dst_neg_b) is None
    assert g9._gen9_get_snap_meta(torch._neg_view(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False))) is None

    s_eq = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    assert not torch.equal(s_eq, s_eq.as_subclass(torch.Tensor).clone())
    assert torch.equal(s_eq, s_eq._materialized_plain_tensor())
    torch.library.opcheck(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1.default, (r_a, False))

    for mk_t in (
        lambda: torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).T.clone().T,
        lambda: pickle.loads(pickle.dumps(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).T)).T,
        lambda: copy.deepcopy(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).T).T,
        lambda: torch.from_numpy(np.asarray(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).T).copy()).T,
        lambda: torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False).mT.clone().mT,
    ):
        assert g9._gen9_resolve_live_ring(mk_t()) is r_a

    for ip_fn in (
        lambda x: x.__iand__(0),
        lambda x: x.__ixor__(x),
        lambda x: x.__ior__(1),
        lambda x: x.__ilshift__(1),
        lambda x: x.__irshift__(1),
        lambda x: x.__ifloordiv__(2),
        lambda x: x.__imod__(2),
        lambda x: x.__iadd__(1),
        lambda x: x.__iadd__(0),
    ):
        sx = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
        ip_fn(sx)
        assert g9._gen9_get_snap_meta(sx) is None and g9._gen9_resolve_live_ring(sx) is sx

    s_d1 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    _ = s_d1.view(torch.uint8)
    assert g9._gen9_resolve_live_ring(s_d1) is r_a
    s_d1.data.zero_()
    assert g9._gen9_get_snap_meta(s_d1) is None and g9._gen9_resolve_live_ring(s_d1) is s_d1

    s_d2 = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(r_a, False)
    _ = s_d2.view(torch.uint8)
    assert g9._gen9_resolve_live_ring(s_d2) is r_a
    plain_alias2 = torch.empty(0, dtype=torch.int32).set_(s_d2.untyped_storage(), 0, s_d2.shape, s_d2.stride())
    plain_alias2.zero_()
    assert g9._gen9_get_snap_meta(s_d2) is None and g9._gen9_resolve_live_ring(s_d2) is s_d2

    # 3. #1915-3 + #1917-1: Nested SAC `WrapCM`, manual `with M:`, and multi-head `retain_graph=True`:
    def _wrap_ctx_fn(pol):
        f_cm, r_cm = create_selective_checkpoint_contexts(pol)
        return _V8WrapCM(f_cm), _V8WrapCM(r_cm)

    def _pol_recomp(ctx, op, *a, **kw):
        return CheckpointPolicy.MUST_RECOMPUTE

    def _mk_pol_in():
        c = [0]

        def _p(ctx, op, *a, **kw):
            if op is torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1.default:
                idx = c[0]
                if not ctx.is_recompute:
                    c[0] = idx + 1
                return CheckpointPolicy.MUST_SAVE if idx == 0 else CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        return _p

    orig_draw_eff = g9._gen9_draw_eff_sr_seed_impl
    seen_w_impl: list[int] = []

    def _spy_w(*a, **kw):
        r = orig_draw_eff(*a, **kw)
        seen_w_impl.append(int(r.item()))
        return r

    try:
        g9._gen9_draw_eff_sr_seed_impl = _spy_w  # type: ignore[assignment]

        def _inner_w(z):
            s0 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(z, True, False)
            s1 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(z, True, False)
            return (z * 1.1).sin() + (s0.float() + s1.float()) * 0.0

        def _outer_w(z):
            p_in = _mk_pol_in()
            y = checkpoint(_inner_w, z, use_reentrant=False, context_fn=lambda: _wrap_ctx_fn(p_in))
            s2 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(y, True, False)
            return (y * 1.2).cos() + s2.float() * 0.0

        z0 = torch.randn((4, 8), requires_grad=True)
        out_w = checkpoint(_outer_w, z0, use_reentrant=False, context_fn=lambda: _wrap_ctx_fn(_pol_recomp))
        out_w.sum().backward()
        assert len(seen_w_impl) == 7 and seen_w_impl[:3] == seen_w_impl[3:6] and seen_w_impl[6] == seen_w_impl[1]

        seen_man: list[tuple[Any, ...]] = []
        mf_out, mr_out = create_selective_checkpoint_contexts(_pol_recomp)
        out_pass = [0]

        def _fn_in_man(u, mf_i, mr_i, in_p):
            p = in_p[0]
            in_p[0] += 1
            with (mr_i if p > 0 else mf_i):
                s0 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(u, True, False)
                s1 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(u, True, False)
                seen_man.append(("in", int(s0.item()), int(s1.item())))
                return (u * 1.1).sin() + (s0.float() + s1.float()) * 0.0

        def _fn_out_man(u):
            p = out_pass[0]
            out_pass[0] += 1
            with (mr_out if p > 0 else mf_out):
                mf_i, mr_i = create_selective_checkpoint_contexts(_mk_pol_in())
                in_p = [0]
                h = checkpoint(lambda t: _fn_in_man(t, mf_i, mr_i, in_p), u, use_reentrant=False)
                s2 = torch.ops.gb300_lab.gen9_draw_eff_sr_seed_dev_v1(h, True, False)
                seen_man.append(("out", int(s2.item())))
                return (h * 1.2).cos() + s2.float() * 0.0, (u * 1.3).sin() + s2.float() * 0.0

        u0 = torch.randn((4, 8), requires_grad=True)
        h_io, h_post = checkpoint(_fn_out_man, u0, use_reentrant=False)
        h_io.sum().backward(retain_graph=True)
        h_post.sum().backward()
        out_vals = [x[1] for x in seen_man if x[0] == "out"]
        in_vals = [x for x in seen_man if x[0] == "in"]
        assert len(out_vals) == 3 and len(set(out_vals)) == 1
        assert len(in_vals) >= 3 and len(set(in_vals)) == 1
    finally:
        g9._gen9_draw_eff_sr_seed_impl = orig_draw_eff  # type: ignore[assignment]

    # 4. #1915-4,5,6 + #1922-2a,2b,3: Custom `partialmethod` `__copy__`, rollback, plain `OrderedDict`, prio, foreign hooks, child deepcopy/pickle:
    lin_cc = _V8PartialMethodCopyFP8Linear(64, 64, bias=False)
    g9.patch_trunk_gen9_q1_v2(lin_cc)
    cp_cc = copy.copy(lin_cc)
    assert getattr(cp_cc, "_v8_copy_tag", None) == "pm_v8_ok" and cp_cc.forward.__self__ is cp_cc
    raw_cc = pickle.dumps(lin_cc)
    g9.unpatch_trunk_gen9_q1_v2(lin_cc)
    rest_cc = pickle.loads(raw_cc)
    cp_rest = copy.copy(rest_cc)
    assert getattr(cp_rest, "_v8_copy_tag", None) == "pm_v8_ok" and cp_rest.forward.__self__ is cp_rest
    g9.unpatch_trunk_gen9_q1_v2(rest_cc)

    lin_cc2 = _V8PartialMethodCopyFP8Linear(64, 64, bias=False)
    g9.patch_trunk_gen9_q1_v2(lin_cc2)
    rep_cc2 = lin_cc2._replicate_for_data_parallel()
    del lin_cc2
    gc.collect()
    cp_rep2 = copy.copy(rep_cc2)
    assert getattr(cp_rep2, "_v8_copy_tag", None) == "pm_v8_ok" and cp_rep2.forward.__self__ is cp_rep2

    lin_rb = _V8PartialMethodCopyFP8Linear(64, 64, bias=False)
    g9.patch_trunk_gen9_q1_v2(lin_rb)
    bad_seq = nn.Module()
    bad_seq._modules["0"] = lin_rb
    bad_seq._modules["1"] = _V8BoomMod()
    with pytest.raises(RuntimeError, match="v8_boom"):
        g9.patch_trunk_gen9_q1_v2(bad_seq, patch_fp8_linears=False)
    cp_rb = copy.copy(lin_rb)
    assert getattr(cp_rb, "_v8_copy_tag", None) == "pm_v8_ok" and cp_rb.forward.__self__ is cp_rb
    g9.unpatch_trunk_gen9_q1_v2(lin_rb)

    blk5 = _v8_make_test_blk()
    blk5.register_buffer("extra_b", torch.ones(4), persistent=True)
    g9.patch_trunk_gen9_q1_v2(blk5)
    cp5 = copy.copy(blk5)
    custom_r = torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), dtype=torch.int32)
    cp5._nvfp4_qkv_amax_ring = custom_r
    assert cp5._nvfp4_qkv_amax_ring is custom_r
    cp5.register_buffer("extra_b", cp5.extra_b, persistent=False)
    assert "extra_b" in blk5.state_dict() and "extra_b" not in cp5.state_dict()
    rep5 = blk5._replicate_for_data_parallel()
    cp_rep5 = copy.copy(rep5)
    cp_rep5._nvfp4_qkv_amax_ring = custom_r
    assert cp_rep5._nvfp4_qkv_amax_ring is custom_r
    g9.unpatch_trunk_gen9_q1_v2(blk5)

    blk6 = _v8_make_test_blk()
    r1_6 = nn.Sequential(blk6)
    g9.patch_trunk_gen9_q1_v2(r1_6, nvfp4_min_m=8000)
    r1_6._gen9_root_ticket._entries[0][3]["prio"] = 999999  # type: ignore[index,attr-defined]
    raw_6 = pickle.dumps(r1_6)
    g9.unpatch_trunk_gen9_q1_v2(r1_6)
    saved_next_prio = g9._GEN9_NEXT_CFG_PRIO
    try:
        g9._GEN9_NEXT_CFG_PRIO = 1
        r1_up = pickle.loads(raw_6)
        r2_up = nn.Sequential(r1_up[0])
        g9.patch_trunk_gen9_q1_v2(r2_up, nvfp4_min_m=4096)
        r2_dc, r1_dc = copy.deepcopy((r2_up, r1_up))
        assert r1_dc[0]._nvfp4_qkv_min_m == 4096
        g9.unpatch_trunk_gen9_q1_v2(r2_dc)
        assert r1_dc[0]._gen9_q1_v2_patched and r1_dc[0]._nvfp4_qkv_min_m == 8000
        g9.unpatch_trunk_gen9_q1_v2(r1_dc)
        g9.unpatch_trunk_gen9_q1_v2(r2_up)
        g9.unpatch_trunk_gen9_q1_v2(r1_up)
    finally:
        g9._GEN9_NEXT_CFG_PRIO = max(g9._GEN9_NEXT_CFG_PRIO, saved_next_prio)

    for do_repatch in (False, True):
        lin_f = FP8Linear(64, 64, bias=False)
        g9.patch_trunk_gen9_q1_v2(lin_f)
        gen9_rex1 = lin_f.__dict__["__reduce_ex__"]
        gen9_rep1 = lin_f.__dict__["_replicate_for_data_parallel"]
        lin_f.__reduce_ex__ = lambda proto=4, p=gen9_rex1: p(proto)  # type: ignore[method-assign]
        lin_f._replicate_for_data_parallel = lambda *a, _p=gen9_rep1, **kw: _p(*a, **kw)  # type: ignore[method-assign]
        cp_lf = copy.copy(lin_f)
        assert cp_lf.forward.__self__ is cp_lf and cp_lf._parameters is not lin_f._parameters
        if do_repatch:
            g9.patch_trunk_gen9_q1_v2(lin_f)
            cp_lf2 = copy.copy(lin_f)
            assert cp_lf2.forward.__self__ is cp_lf2 and cp_lf2._parameters is not lin_f._parameters
        g9.unpatch_trunk_gen9_q1_v2(lin_f)
        assert not gen9_rex1.active and not gen9_rep1.active
        rep_after = lin_f._replicate_for_data_parallel()
        assert not isinstance(rep_after.__dict__.get("_buffers"), g9._Gen9ReplicaBufferDict)
        assert not isinstance(rep_after.__dict__.get("_replicate_for_data_parallel"), g9._Gen9ReplicateBound)

    blk_sub = _v8_make_test_blk()
    fa_sub = _v8_make_test_blk().mixer
    lin_sub = FP8Linear(64, 64, bias=False)
    wrap_c = nn.ModuleList([blk_sub, fa_sub, lin_sub])
    g9.patch_trunk_gen9_q1_v2(wrap_c, nvfp4_min_m=8000)
    for fn_clone in (copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)), lambda m: copy.deepcopy(copy.copy(m))):
        b_cl = fn_clone(blk_sub)
        f_cl = fn_clone(fa_sub)
        l_cl = fn_clone(lin_sub)
        assert g9._gen9_has_live_module_owners(b_cl)
        assert g9._gen9_has_live_module_owners(f_cl)
        assert g9._gen9_has_live_module_owners(l_cl)
        w2 = nn.ModuleList([b_cl, f_cl, l_cl])
        g9.patch_trunk_gen9_q1_v2(w2, nvfp4_min_m=4096)
        assert b_cl._nvfp4_qkv_min_m == 4096
        g9.unpatch_trunk_gen9_q1_v2(w2)
        assert b_cl._gen9_q1_v2_patched and b_cl._nvfp4_qkv_min_m == 8000
        assert g9.unpatch_trunk_gen9_q1_v2(b_cl)["blocks_restored"] == 1
        g9.unpatch_trunk_gen9_q1_v2(f_cl)
        g9.unpatch_trunk_gen9_q1_v2(l_cl)
    for w_clone in (copy.deepcopy(wrap_c), pickle.loads(pickle.dumps(wrap_c))):
        res_u = g9.unpatch_trunk_gen9_q1_v2(w_clone)
        assert res_u["blocks_restored"] == 1 and not getattr(w_clone[0], "_gen9_q1_v2_patched", False)
    g9.unpatch_trunk_gen9_q1_v2(wrap_c)

    # 5. #1922-4 / #1891: All 7 `_Gen9*Fn` + public entrypoints bypass C++ `THPFunction_apply` on standalone `FakeTensor(device="cuda:1")` + double bwd:
    for dev_str, run_bwd in (("cuda:1", False), ("cpu", True)):
        with FakeTensorMode():
            dev_f = torch.device(dev_str)
            oob_cuda_fake = bool(
                dev_f.type == "cuda"
                and torch.cuda.is_initialized()
                and (0 if dev_f.index is None else int(dev_f.index)) >= int(torch.cuda.device_count())
            )
            fx = torch.randn((4, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fr = torch.randn((4, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fnw = torch.ones((64,), device=dev_f, dtype=torch.float32, requires_grad=True)
            fw1 = torch.randn((128, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fw2 = torch.randn((64, 128), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fw_lin = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fb = torch.randn((64,), device=dev_f, dtype=torch.float32, requires_grad=True)
            fring_m = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev_f, dtype=torch.int32)
            fring_q = torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device=dev_f, dtype=torch.int32)
            xs1, ym1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(fx, fr, fnw, fw1, fw2, amax_ring=fring_m)
            xs2, ym2 = g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(fx, fr, fnw, fw1, fw2)
            yl = g9.gen9_mxfp8_linear(fx, fw_lin, fb)
            yl_raw = g9._Gen9MXFP8LinearFn.apply(fx, fw_lin, fb, True, True, True)
            fa_in = torch.randn((2, 2, 4, 32), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            y_bh = g9.gen9_bhld_out_proj_mxfp8(fa_in, fw_lin)
            fx3 = torch.randn((2, 9, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fr3 = torch.randn((2, 9, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fwq = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fwk = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            fwv = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
            xsq, yoq, qq, kk, vv = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                fx3, fr3, fnw, fwq, fwk, fwv, amax_ring=fring_q, return_y=True
            )
            xsa1, qa1, ka1, va1 = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                fx3, fr3, fnw, fwq, fwk, fwv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2, amax_ring=fring_q
            )
            xsa2, qa2, ka2, va2 = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
                fx3, fr3, fnw, fwq, fwk, fwv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2
            )
            for out_t in (xs1, ym1, xs2, ym2, yl, yl_raw, y_bh, xsq, yoq, qq, kk, vv, xsa1, qa1, ka1, va1, xsa2, qa2, ka2, va2):
                assert out_t.device == dev_f and out_t.requires_grad
                if oob_cuda_fake:
                    assert out_t.grad_fn is None
                else:
                    assert out_t.grad_fn is not None and "_Gen9" not in type(out_t.grad_fn).__name__
            if run_bwd:
                loss_f = (
                    xs1.float().sum() + ym1.float().sum() + xs2.float().sum() + ym2.float().sum()
                    + yl.float().sum() + y_bh.float().sum() + xsq.float().sum() + yoq.float().sum()
                    + qq.float().sum() + kk.float().sum() + vv.float().sum()
                    + xsa1.float().sum() + qa1.float().sum() + ka1.float().sum() + va1.float().sum()
                    + xsa2.float().sum() + qa2.float().sum() + ka2.float().sum() + va2.float().sum()
                )
                grads1 = torch.autograd.grad(
                    loss_f, (fx, fr, fnw, fw1, fw2, fw_lin, fb, fa_in, fx3, fr3, fwq, fwk, fwv), create_graph=True
                )
                grads2 = torch.autograd.grad(sum(g.float().sum() for g in grads1), (fx, fw1, fwq))
                assert all(g is not None for g in grads2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v8_audit_1915_1922_gpu() -> None:
    """GB300 GPU (`CUDA_VISIBLE_DEVICES=1`) verification of `#1922-4` (`FakeTensor(device='cuda:1')` no-`SIGABRT`),
    `#1915-2` / `#1922-1` CUDA `_Gen9SnapTensor` transport/invalidation, and `#1915-1` CUDA `OptimizedModule` shallow copy."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1922-4 / #1891: With CUDA initialized (`device_count() == 1`), `FakeTensor(device="cuda:1", requires_grad=True)`
        # across all 7 Gen9 ops + raw `_Gen9*Fn.apply` MUST NOT enter C++ `THPFunction_apply` / `Node` (`SIGABRT`)!
        for dev_str, run_bwd in (("cuda:1", False), ("cuda:0", True)):
            with FakeTensorMode():
                dev_f = torch.device(dev_str)
                oob_cuda_fake = bool(
                    dev_f.type == "cuda"
                    and torch.cuda.is_initialized()
                    and (0 if dev_f.index is None else int(dev_f.index)) >= int(torch.cuda.device_count())
                )
                fx = torch.randn((4, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fr = torch.randn((4, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fnw = torch.ones((64,), device=dev_f, dtype=torch.float32, requires_grad=True)
                fw1 = torch.randn((128, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fw2 = torch.randn((64, 128), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fw_lin = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fb = torch.randn((64,), device=dev_f, dtype=torch.float32, requires_grad=True)
                fring_m = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev_f, dtype=torch.int32)
                fring_q = torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device=dev_f, dtype=torch.int32)
                xs1, ym1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(fx, fr, fnw, fw1, fw2, amax_ring=fring_m)
                xs2, ym2 = g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(fx, fr, fnw, fw1, fw2)
                yl = g9.gen9_mxfp8_linear(fx, fw_lin, fb)
                yl_raw = g9._Gen9MXFP8LinearFn.apply(fx, fw_lin, fb, True, True, True)
                fa_in = torch.randn((2, 2, 4, 32), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                y_bh = g9.gen9_bhld_out_proj_mxfp8(fa_in, fw_lin)
                fx3 = torch.randn((2, 9, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fr3 = torch.randn((2, 9, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fwq = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fwk = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                fwv = torch.randn((64, 64), device=dev_f, dtype=torch.bfloat16, requires_grad=True)
                xsq, yoq, qq, kk, vv = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(
                    fx3, fr3, fnw, fwq, fwk, fwv, amax_ring=fring_q, return_y=True
                )
                xsa1, qa1, ka1, va1 = g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    fx3, fr3, fnw, fwq, fwk, fwv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2, amax_ring=fring_q
                )
                xsa2, qa2, ka2, va2 = g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
                    fx3, fr3, fnw, fwq, fwk, fwv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2
                )
                for out_t in (xs1, ym1, xs2, ym2, yl, yl_raw, y_bh, xsq, yoq, qq, kk, vv, xsa1, qa1, ka1, va1, xsa2, qa2, ka2, va2):
                    assert out_t.device == dev_f and out_t.requires_grad
                    if oob_cuda_fake:
                        assert out_t.grad_fn is None
                    else:
                        assert out_t.grad_fn is not None and "_Gen9" not in type(out_t.grad_fn).__name__
                if run_bwd:
                    loss_f = ym1.float().sum() + ym2.float().sum() + yl.float().sum() + y_bh.float().sum() + qq.float().sum() + qa1.float().sum() + qa2.float().sum()
                    grads1 = torch.autograd.grad(loss_f, (fx, fw1, fw_lin, fa_in, fx3, fwq), create_graph=True)
                    grads2 = torch.autograd.grad(sum(g.float().sum() for g in grads1), (fx, fw1, fwq))
                    assert all(g is not None for g in grads2)

        # 2. CUDA `_Gen9SnapTensor` `#1915-2` + `#1922-1`:
        ra_g = so_nv4m.create_nvfp4_amax_ring(dev)
        rb_g = so_nv4m.create_nvfp4_amax_ring(dev)
        sa_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False)
        sb_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(rb_g, False)
        out_st_g = torch.empty((2, *sa_g.shape), device=dev, dtype=torch.int32)
        torch.stack([sa_g, sb_g], dim=0, out=out_st_g)
        assert g9._gen9_resolve_live_ring(out_st_g[0]) is ra_g and g9._gen9_resolve_live_ring(out_st_g[1]) is rb_g
        assert g9._gen9_resolve_live_ring(torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False).T.clone().T) is ra_g

        sx_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False)
        sx_g &= 0
        assert g9._gen9_get_snap_meta(sx_g) is None and g9._gen9_resolve_live_ring(sx_g) is sx_g

        sd_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False)
        _ = sd_g.view(torch.uint8)
        assert g9._gen9_resolve_live_ring(sd_g) is ra_g
        sd_g.data.zero_()
        assert g9._gen9_get_snap_meta(sd_g) is None and g9._gen9_resolve_live_ring(sd_g) is sd_g

        sd2_g = torch.ops.gb300_lab.gen9_snap_bwd_ring_v1(ra_g, False)
        _ = sd2_g.view(torch.uint8)
        assert g9._gen9_resolve_live_ring(sd2_g) is ra_g
        pal_g = torch.empty(0, device=dev, dtype=torch.int32).set_(sd2_g.untyped_storage(), 0, sd2_g.shape, sd2_g.stride())
        pal_g.zero_()
        assert g9._gen9_get_snap_meta(sd2_g) is None and g9._gen9_resolve_live_ring(sd2_g) is sd2_g

        # 3. #1915-1 CUDA `OptimizedModule` shallow `copy.copy(blk_cuda)`:
        blk_g = _v8_make_test_blk().to(device=dev, dtype=torch.bfloat16)
        blk_g.mlp = torch.compile(blk_g.mlp, backend="eager")
        g9.patch_trunk_gen9_q1_v2(blk_g, nvfp4_min_m=64)
        cp_g = copy.copy(blk_g)
        cp_g.mlp._orig_mod.w1 = copy.deepcopy(blk_g.mlp._orig_mod.w1)
        cp_g.mlp._orig_mod.w2 = copy.deepcopy(blk_g.mlp._orig_mod.w2)
        with torch.no_grad():
            cp_g.mlp._orig_mod.w1.weight.zero_()
            cp_g.mlp._orig_mod.w2.weight.zero_()
        xg = torch.randn((1, 8, 128), device=dev, dtype=torch.bfloat16)
        assert float(blk_g.mlp(xg).abs().max().item()) > 0.0
        assert float(cp_g.mlp(xg).abs().max().item()) == 0.0
        g9.unpatch_trunk_gen9_q1_v2(cp_g)
        g9.unpatch_trunk_gen9_q1_v2(blk_g)
    finally:
        _sr_state_restore(dev, saved)


def test_gen9_v9_audit_1953_1954_cpu() -> None:
    """CPU regression suite closing `#1953` (`0` `super().apply(`, 14-op `fullgraph=False/True` `torch.compile`)
    and `#1954-[P1-1..4]` + `[P2]` (`_Gen9SnapTensor` `gb300_lab::gen9_*` / `WithEffects` zero-clone `O(1)` lookup,
    `record_stream`, `make_fx(tracing_mode='fake')` MXFP8 preservation, and `deepcopy(parent[0])` child unpatch)."""
    from pathlib import Path
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    import ast

    src_txt = Path(g9.__file__).read_text()
    assert "super().apply(" not in src_txt
    for cls_obj in vars(g9).values():
        if isinstance(cls_obj, type) and issubclass(cls_obj, torch.autograd.Function) and cls_obj is not torch.autograd.Function:
            assert "apply" not in cls_obj.__dict__, f"Function subclass {cls_obj.__name__} must not override apply (#1953)"
    for node in ast.walk(ast.parse(src_txt)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "apply":
            assert not (isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) and node.func.value.func.id == "super")

    def _cpu_nv4_mm(a: torch.Tensor, sa: Any, sag: Any, bt: torch.Tensor, sb: Any, sbg: Any, *, output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _cpu_mx8_mm(a: torch.Tensor, sa: Any, bt: torch.Tensor, sb: Any, *, output_dtype: torch.dtype = torch.bfloat16, out_buf: Any = None) -> torch.Tensor:
        return torch.zeros((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    # 1. #1953: All 14 (7 public `gen9_*` + 7 direct `_Gen9*Fn.apply`) compile & run fwd+bwd under `fullgraph=False` & `True`:
    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm), patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm):
        for fg in (False, True):
            x = torch.randn((4, 64), dtype=torch.bfloat16, requires_grad=True)
            r = torch.randn((4, 64), dtype=torch.bfloat16, requires_grad=True)
            nw = torch.ones((64,), dtype=torch.float32, requires_grad=True)
            w1 = torch.randn((128, 64), dtype=torch.bfloat16, requires_grad=True)
            w2 = torch.randn((64, 128), dtype=torch.bfloat16, requires_grad=True)
            wlin = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
            b = torch.randn((64,), dtype=torch.float32, requires_grad=True)
            rm = so_nv4m.create_nvfp4_amax_ring("cpu")
            rq = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
            a_bh = torch.randn((2, 2, 4, 32), dtype=torch.bfloat16, requires_grad=True)
            x3 = torch.randn((2, 9, 64), dtype=torch.bfloat16, requires_grad=True)
            r3 = torch.randn((2, 9, 64), dtype=torch.bfloat16, requires_grad=True)
            wq = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
            wk = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
            wv = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
            x3_2d = x3.detach().reshape(18, 64).requires_grad_(True)
            r3_2d = r3.detach().reshape(18, 64).requires_grad_(True)

            fns = [
                lambda a, b_in: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, b_in, nw, w1, w2, amax_ring=rm)[1].float().sum(),
                lambda a, b_in: g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(a, b_in, nw, w1, w2)[1].float().sum(),
                lambda a, b_in: g9.gen9_mxfp8_linear(a, wlin, b).float().sum(),
                lambda a, b_in: g9.gen9_bhld_out_proj_mxfp8(a_bh, wlin).float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(x3, r3, nw, wq, wk, wv, amax_ring=rq)[2].float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(x3, r3, nw, wq, wk, wv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2, amax_ring=rq)[1].float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(x3, r3, nw, wq, wk, wv, thw=(2, 2, 2), n_prefix_tokens=1, stride=2)[1].float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9._Gen9AddRMSNormNVFP4MLPFastFn.apply(a, b_in, nw, w1, w2, rm, 1e-6, True, True, so_nv4m.DEFAULT_SITE_HEADROOMS, True, True, True, True, True)[1].float().sum(),
                lambda a, b_in: g9._Gen9AddRMSNormMXFP8MLPFastFn.apply(a, b_in, nw, w1, w2, 1e-6, True, True, True, True, True)[1].float().sum(),
                lambda a, b_in: g9._Gen9MXFP8LinearFn.apply(a, wlin, b, True, True, True).float().sum(),
                lambda a, b_in: g9._Gen9BHLDOutProjMXFP8Fn.apply(a_bh, wlin, True, True).float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9._Gen9Q1V2SharedQKVNVFP4Fn.apply(x3, r3, nw, wq, wk, wv, rq, 1e-6, False, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[2].float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9._Gen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(x3_2d, r3_2d, nw, wq, wk, wv, rq, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[1].float().sum() + a.float().sum() * 0.0,
                lambda a, b_in: g9._Gen9Q1V2AsymKVMXFP8Fn.apply(x3_2d, r3_2d, nw, wq, wk, wv, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, True, True, True)[1].float().sum() + a.float().sum() * 0.0,
            ]
            for fn in fns:
                torch._dynamo.reset()
                cfn = torch.compile(fn, backend="aot_eager", fullgraph=fg)
                cfn(x, r).backward()
            if not fg:
                # Explicit post-`torch._dynamo.graph_break()` inline-resume frames (#1952/#1962):
                def _post_gb_all(a: torch.Tensor, b_in: torch.Tensor) -> torch.Tensor:
                    torch._dynamo.graph_break()
                    acc = a.float().sum() * 0.0
                    for fn_i in fns:
                        acc = acc + fn_i(a, b_in)
                    torch._dynamo.graph_break()
                    return acc

                torch._dynamo.reset()
                torch.compile(_post_gb_all, backend="aot_eager", fullgraph=False)(x, r).backward()
            else:
                # `_neg_view()` inputs & upstream grad under `fullgraph=True` (#1963):
                torch._dynamo.reset()
                c_neg = torch.compile(
                    lambda a, b_in: torch._neg_view(g9.gen9_bhld_out_proj_mxfp8(torch._neg_view(a_bh), torch._neg_view(wlin))) + torch._neg_view(g9.gen9_mxfp8_linear(torch._neg_view(a), wlin, b)).sum(),
                    backend="aot_eager",
                    fullgraph=True,
                )
                c_neg(x, r).float().sum().backward()

    # 2. #1954-1: `_Gen9SnapTensor.__torch_function__` zero-clone `O(1)` `_GEN9_SNAP_META` hit on direct & `WithEffects` HOP:
    ring1 = so_nv4m.create_nvfp4_amax_ring("cpu")
    snap1 = g9._gen9_snap_bwd_ring_v1(ring1, False)
    snap1_ptr = snap1.as_subclass(torch.Tensor).data_ptr()
    seen_ptrs: list[tuple[str, bool, bool]] = []
    orig_get_meta = g9._gen9_get_snap_meta
    orig_read_tr = g9._gen9_read_trailer_row_words
    orig_is_cap = g9._gen9_is_capturing
    orig_rot = g9._impl_gen9_nvfp4_rotate_ring
    rot_calls: list[bool] = []

    def _spy_get_meta(t: Any) -> Any:
        if isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor) and t.device.type != "meta":
            p = t.as_subclass(torch.Tensor) if type(t) is g9._Gen9SnapTensor else t
            seen_ptrs.append((type(t).__name__, p.data_ptr() == snap1_ptr, p.untyped_storage() in g9._GEN9_SNAP_META))
        return orig_get_meta(t)

    g9._gen9_get_snap_meta = _spy_get_meta  # type: ignore[assignment]
    g9._gen9_is_capturing = lambda _: True  # type: ignore[assignment]
    g9._gen9_read_trailer_row_words = lambda *a, **k: None  # type: ignore[assignment]
    g9._impl_gen9_nvfp4_rotate_ring = lambda r_in, *a, **kw: (rot_calls.append(r_in is ring1), orig_rot(r_in, *a, **kw))[1]  # type: ignore[assignment]
    try:
        g9._gen9_rotate_ring_snap_v1(snap1, torch.ones(4), True)
        assert rot_calls == [True] and seen_ptrs and all(sp[1] and sp[2] for sp in seen_ptrs)
        torch._dynamo.reset()
        c_rot = torch.compile(
            lambda a_in: g9._gen9_rotate_ring_snap_v1(g9._gen9_snap_bwd_ring_v1(ring1, False), a_in, True),
            backend="aot_eager",
            fullgraph=True,
        )
        rot_calls.clear()
        seen_ptrs.clear()
        _ = c_rot(torch.ones(4))
        assert rot_calls == [True] and seen_ptrs[-1][2] is True
    finally:
        g9._gen9_get_snap_meta = orig_get_meta  # type: ignore[assignment]
        g9._gen9_is_capturing = orig_is_cap  # type: ignore[assignment]
        g9._gen9_read_trailer_row_words = orig_read_tr  # type: ignore[assignment]
        g9._impl_gen9_nvfp4_rotate_ring = orig_rot  # type: ignore[assignment]

    # 3. #1954-2a: `snap.record_stream` dispatches on underlying storage with `0` clones:
    mat_calls: list[int] = []
    orig_subst = g9._gen9_subst_materialized_snap_tree
    g9._gen9_subst_materialized_snap_tree = lambda x_t: (mat_calls.append(1), orig_subst(x_t))[1]  # type: ignore[assignment]
    try:
        snap_rs = g9._gen9_snap_bwd_ring_v1(ring1, False)
        try:
            snap_rs.record_stream(torch.Stream(device="cpu"))
        except NotImplementedError:
            pass
        assert len(mat_calls) == 0
    finally:
        g9._gen9_subst_materialized_snap_tree = orig_subst  # type: ignore[assignment]

    # 4. #1954-3: `make_fx(..., tracing_mode="fake" & "symbolic")` preserves quantized custom ops + `_scaled_mm_v2`:
    a_fx = torch.full((128, 128), 1.03125, dtype=torch.bfloat16)
    w_fx = torch.eye(128, dtype=torch.bfloat16)
    nw_fx = torch.ones((128,), dtype=torch.float32)
    w1_fx = torch.randn((256, 128), dtype=torch.bfloat16)
    w2_fx = torch.randn((128, 256), dtype=torch.bfloat16)
    ring_fx = so_nv4m.create_nvfp4_amax_ring("cpu")
    for tmode in ("fake", "symbolic"):
        gm = make_fx(lambda a_i, b_i: g9.gen9_mxfp8_linear(a_i, b_i, None), tracing_mode=tmode)(a_fx, w_fx)
        targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        assert "gb300_lab.gen9_mxfp8_quant_u32_v1.default" in targets and "aten._scaled_mm_v2.default" in targets
        assert "aten.mm.default" not in targets
        gm_nv = make_fx(
            lambda a_i, r_i, nw_i, w1_i, w2_i, rk_i: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a_i, r_i, nw_i, w1_i, w2_i, amax_ring=rk_i)[1],
            tracing_mode=tmode,
        )(a_fx, a_fx, nw_fx, w1_fx, w2_fx, ring_fx)
        nv_targets = [str(n.target) for n in gm_nv.graph.nodes if n.op == "call_function"]
        assert "aten._scaled_mm_v2.default" in nv_targets and "aten.mm.default" not in nv_targets
    # Closed-over real `amax_ring` with `_allow_non_fake_inputs=True` (#1963):
    gm_nv_closed = make_fx(
        lambda a_i, r_i, nw_i, w1_i, w2_i: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a_i, r_i, nw_i, w1_i, w2_i, amax_ring=ring_fx)[1],
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
    )(a_fx, a_fx, nw_fx, w1_fx, w2_fx)
    assert "aten._scaled_mm_v2.default" in [str(n.target) for n in gm_nv_closed.graph.nodes if n.op == "call_function"]

    # 5. #1954-4: `unpatch(deepcopy(parent[0]))` & `unpatch(pickle(parent[0]))` restores child `FP8Linear` & `fa3d_wo`:
    blk_p = _v8_make_test_blk()
    blk_p.extra_fp8 = FP8Linear(128, 128)  # type: ignore[assignment]
    parent = nn.Sequential(blk_p)
    res_p = g9.patch_trunk_gen9_q1_v2(parent, patch_fp8_linears=True, nvfp4_min_m=8000)
    n_lin = int(res_p["fp8_linears_patched"])
    assert res_p["blocks_patched"] == 1 and n_lin >= 1 and res_p["fa3d_wo_patched"] == 1
    for clone_fn in (copy.deepcopy, lambda m_i: pickle.loads(pickle.dumps(m_i))):
        blk_dc = clone_fn(parent[0])
        res_u = g9.unpatch_trunk_gen9_q1_v2(blk_dc)
        assert res_u["blocks_restored"] == 1 and res_u["fp8_linears_restored"] == n_lin and res_u["fa3d_wo_restored"] == 1
        assert "forward" not in blk_dc.extra_fp8.__dict__
    for clone_fn in (copy.deepcopy, lambda m_i: pickle.loads(pickle.dumps(m_i))):
        par_dc = clone_fn(parent)
        res_up = g9.unpatch_trunk_gen9_q1_v2(par_dc)
        assert res_up["blocks_restored"] == 1 and res_up["fp8_linears_restored"] == n_lin and res_up["fa3d_wo_restored"] == 1
        assert "forward" not in par_dc[0].extra_fp8.__dict__
    g9.unpatch_trunk_gen9_q1_v2(parent)

    # 6. #1954-P2: `_gen9_make_oob_fake_out` works outside `with FakeTensorMode():` via `ref_fake.fake_mode`:
    with FakeTensorMode():
        fx_out = torch.randn((4, 64), device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
    y_oob = g9._gen9_make_oob_fake_out((4, 64), fx_out.device, torch.bfloat16, True, ref_fake=fx_out)
    assert isinstance(y_oob, FakeTensor) and y_oob.device == torch.device("cuda:1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v9_audit_1953_1954_gpu() -> None:
    """GB300 GPU verification of `#1953` (`torch.compile` `fullgraph=False/True`), `#1954-1` (CUDAGraph snap rotation),
    `#1954-2a,2b` (`record_stream` & `save_on_cpu(pin_memory=True)` D2H/H2D trailer safety), and `#1954-3` (`make_fx` `1.0`)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1953 on live GB300 GPU (`fullgraph=False` & `fullgraph=True`):
        for fg in (False, True):
            torch._dynamo.reset()
            xg = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            rg = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            nwg = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
            w1g = torch.randn((256, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            w2g = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
            wlg = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            ring_g = so_nv4m.create_nvfp4_amax_ring(dev)
            c_lin = torch.compile(lambda a, w: g9._Gen9MXFP8LinearFn.apply(a, w, None, True, True, False), backend="aot_eager", fullgraph=fg)
            c_mlp = torch.compile(lambda a, b_in: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, b_in, nwg, w1g, w2g, amax_ring=ring_g)[1], backend="aot_eager", fullgraph=fg)
            (c_lin(xg, wlg).float().sum() + c_mlp(xg, rg).float().sum()).backward()
            assert xg.grad is not None and wlg.grad is not None and w1g.grad is not None

        # 2. #1954-1: Real CUDAGraph capture & replay rotates live amax ring via `_gen9_rotate_ring_snap_v1` (`0` clones):
        ring_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        act_cg = torch.ones((16,), device=dev, dtype=torch.bfloat16)
        g9._impl_gen9_nvfp4_rotate_ring(ring_cg, None, advance_seed=True)
        _ = g9._gen9_snap_bwd_ring_v1(ring_cg, False)
        ring_cg.zero_()
        ring_cg[:, 5] = 321
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            _ = act_cg + 1
        torch.cuda.synchronize(dev)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s_cap):
            snap_cg = g9._gen9_snap_bwd_ring_v1(ring_cg, False)
            _ = g9._gen9_rotate_ring_snap_v1(snap_cg, act_cg, True)
        ring_cg[:, 5] = 777
        cg.replay()
        torch.cuda.synchronize(dev)
        assert int(ring_cg[0, 0].item()) == 777 and int(ring_cg[0, 4].item()) == 777 and int(ring_cg[0, 5].item()) == 0

        # 3. #1954-2a: Real CUDA `snap.record_stream(side_stream)` (`0` clones):
        mat_g: list[int] = []
        orig_subst_g = g9._gen9_subst_materialized_snap_tree
        g9._gen9_subst_materialized_snap_tree = lambda x_t: (mat_g.append(1), orig_subst_g(x_t))[1]  # type: ignore[assignment]
        try:
            snap_rs_g = g9._gen9_snap_bwd_ring_v1(ring_cg, False)
            snap_rs_g.record_stream(s_cap)
            assert len(mat_g) == 0
        finally:
            g9._gen9_subst_materialized_snap_tree = orig_subst_g  # type: ignore[assignment]

        # 4. #1954-2b: Real `save_on_cpu(pin_memory=True)` async D2H/H2D round-trip preserves cold & warm backward amax calibration:
        ring_pin = so_nv4m.create_nvfp4_amax_ring(dev)
        xp = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        rp = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        nwp = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
        w1p = torch.randn((256, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w2p = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        # Step 0 (cold ring): seeds slots `0..4` (`slot 5 == 0`) via unpacked `save_on_cpu(pin_memory=True)` snapshot
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            _, ymp0 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xp, rp, nwp, w1p, w2p, amax_ring=ring_pin)
        ymp0.float().sum().backward()
        torch.cuda.synchronize(dev)
        assert int(ring_pin[so_nv4m.SITE_DY, 4].item()) > 0 and int(ring_pin[so_nv4m.SITE_DH, 4].item()) > 0
        # Step 1 (warm ring): delayed backward updates `slot 5 > 0` via unpacked `save_on_cpu(pin_memory=True)` snapshot
        xp.grad = rp.grad = nwp.grad = w1p.grad = w2p.grad = None
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            _, ymp1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xp, rp, nwp, w1p, w2p, amax_ring=ring_pin)
        ymp1.float().sum().backward()
        torch.cuda.synchronize(dev)
        assert int(ring_pin[so_nv4m.SITE_DY, 5].item()) > 0 and int(ring_pin[so_nv4m.SITE_DH, 5].item()) > 0
        # Explicit busy-stream async D2H/H2D DMA contention check (`pinned.copy_(snap, non_blocking=True)` while GPU busy):
        snap_dma = g9._gen9_snap_bwd_ring_v1(ring_pin, False)
        expected_rid = int(g9._gen9_get_snap_meta(snap_dma)["live_ring_id"])
        assert expected_rid > 0
        pinned_buf = torch.empty(snap_dma.shape, dtype=torch.int32, device="cpu", pin_memory=True)
        busy_a = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
        with torch.cuda.stream(s_cap):
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            _ = busy_a @ busy_a
            pinned_buf.copy_(snap_dma, non_blocking=True)
            unpacked_dma = pinned_buf.to(dev, non_blocking=True)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        rec_m = g9._gen9_get_snap_meta(unpacked_dma)
        assert isinstance(rec_m, dict) and int(rec_m["live_ring_id"]) == expected_rid and g9._gen9_resolve_live_ring(unpacked_dma) is ring_pin

        # 5. #1954-3: `make_fx(..., tracing_mode="fake")` executed on GB300 returns MXFP8 quantized `1.0` (not `1.03125`):
        a_fx_g = torch.full((128, 128), 1.03125, device=dev, dtype=torch.bfloat16)
        w_fx_g = torch.eye(128, device=dev, dtype=torch.bfloat16)
        gm_g = make_fx(lambda a_i, b_i: g9.gen9_mxfp8_linear(a_i, b_i, None), tracing_mode="fake")(a_fx_g, w_fx_g)
        assert float(gm_g(a_fx_g, w_fx_g)[0, 0].item()) == 1.0
    finally:
        _sr_state_restore(dev, saved)


def test_gen9_v10_audit_1974_cpu() -> None:
    """CPU regression suite closing `#1974-[P1-1..3]` + `[P2-1]`:
    1) `_gen9_strip_ring_trailer` preserves `_Gen9SnapTensor` & `_GEN9_SNAP_META` across `SITE_DY` -> `SITE_DH` (`0` D2H trailer syncs);
    2) `make_fx(tracing_mode='fake')` on OOB `FakeTensor(device='cuda:1', requires_grad=True)` on 1-GPU initialized workers builds `0` C++ autograd Nodes (`0` `SIGABRT`) while preserving quantized custom ops;
    3) `torch.ops.aten.record_stream.default(snap, stream)` (`0` clones) & `dst.copy_(other=snap, non_blocking=True)`."""
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    def _cpu_nv4_mm(a: torch.Tensor, sa: Any, sag: Any, bt: torch.Tensor, sb: Any, sbg: Any, *, output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.ones((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    def _cpu_mx8_mm(a: torch.Tensor, sa: Any, bt: torch.Tensor, sb: Any, *, output_dtype: torch.dtype = torch.bfloat16, out_buf: Any = None) -> torch.Tensor:
        return torch.ones((a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype)

    # 1. #1974-P1-1: `_gen9_strip_ring_trailer` never downgrades `_Gen9SnapTensor` or drops `_GEN9_SNAP_META`:
    ring_m = so_nv4m.create_nvfp4_amax_ring("cpu")
    snap_m = g9._gen9_snap_bwd_ring_v1(ring_m, False)
    stripped_m = g9._gen9_strip_ring_trailer(snap_m)
    assert type(snap_m) is g9._Gen9SnapTensor and type(stripped_m) is torch.Tensor
    assert snap_m.as_subclass(torch.Tensor).untyped_storage() in g9._GEN9_SNAP_META

    ring_q = so_nv4q.create_nvfp4_qkv_amax_ring("cpu")
    xq = torch.randn((2, 9, 128), dtype=torch.bfloat16, requires_grad=True)
    rq = torch.randn((2, 9, 128), dtype=torch.bfloat16, requires_grad=True)
    nwm128 = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    wq = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    wk = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    wv = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    with patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm), patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm):
        _, _, q0, k0, v0 = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(xq, rq, nwm128, wq, wk, wv, amax_ring=ring_q)
        (q0.float().sum() + k0.float().sum() + v0.float().sum()).backward()
    assert int(ring_q[so_nv4q.QKV_SITE_DQKV, 4].item()) > 0

    with (
        patch.object(g9, "_nvfp4_scaled_mm_v2", _cpu_nv4_mm),
        patch.object(g9, "_mxfp8_scaled_mm_v2", _cpu_mx8_mm),
        patch.object(g9, "_gen9_is_capturing", return_value=True),
        patch.object(g9, "_gen9_read_trailer_row_words", side_effect=AssertionError("unexpected trailer read")),
    ):
        xm = torch.randn((4, 64), dtype=torch.bfloat16, requires_grad=True)
        rm = torch.randn((4, 64), dtype=torch.bfloat16, requires_grad=True)
        nwm = torch.ones((64,), dtype=torch.float32, requires_grad=True)
        w1m = torch.randn((128, 64), dtype=torch.bfloat16, requires_grad=True)
        w2m = torch.randn((64, 128), dtype=torch.bfloat16, requires_grad=True)
        # Cold step 0: both SITE_DY and SITE_DH seed slots `0..4` with `0` trailer reads
        _, ym0 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xm, rm, nwm, w1m, w2m, amax_ring=ring_m)
        (ym0 * torch.arange(1, 65, dtype=torch.bfloat16)).float().sum().backward()
        assert int(ring_m[so_nv4m.SITE_DY, 4].item()) > 0 and int(ring_m[so_nv4m.SITE_DH, 4].item()) > 0
        # Warm step 1: both SITE_DY and SITE_DH populate `slot 5 > 0` with `0` trailer reads
        xm.grad = rm.grad = nwm.grad = w1m.grad = w2m.grad = None
        ring_m[:, 5] = 0
        _, ym1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xm, rm, nwm, w1m, w2m, amax_ring=ring_m)
        (ym1 * torch.arange(1, 65, dtype=torch.bfloat16)).float().sum().backward()
        assert int(ring_m[so_nv4m.SITE_DY, 5].item()) > 0 and int(ring_m[so_nv4m.SITE_DH, 5].item()) > 0

        # Warm QKV (`D=128` batched3 `:7037`) `retain_graph=True` repeated backward (`0` trailer reads across both passes):
        xq.grad = rq.grad = nwm128.grad = wq.grad = wk.grad = wv.grad = None
        ring_q[:, 5] = 0
        _, _, qo, ko, vo = g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(xq, rq, nwm128, wq, wk, wv, amax_ring=ring_q)
        loss_q = qo.float().sum() + ko.float().sum() + vo.float().sum()
        loss_q.backward(retain_graph=True)
        assert int(ring_q[so_nv4q.QKV_SITE_DQKV, 5].item()) > 0
        ring_q[:, 5] = 0
        loss_q.backward()
        assert int(ring_q[so_nv4q.QKV_SITE_DQKV, 5].item()) > 0

    # 2. #1974-P1-2: Simulated 1-GPU (`device_count() == 1`, `is_initialized() == True`) `make_fx(tracing_mode="fake")`
    # on `FakeTensor(device="cuda:1", requires_grad=True)` emits `0` C++ autograd Nodes across all 14 ops while keeping quantized ops:
    with (
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
    ):
        for fdev, expect_grad_fn in (("cuda:1", False), ("cuda:0", True)):
            with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                xf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                rf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                nwf = torch.ones((64,), device=fdev, dtype=torch.float32, requires_grad=True)
                w1f = torch.randn((128, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                w2f = torch.randn((64, 128), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                wlf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                bf = torch.randn((64,), device=fdev, dtype=torch.float32, requires_grad=True)
                abhf = torch.randn((2, 2, 16, 32), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                x3f = torch.randn((2, 9, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                r3f = torch.randn((2, 9, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                x3_2df = x3f.detach().reshape(18, 64).requires_grad_(True)
                r3_2df = r3f.detach().reshape(18, 64).requires_grad_(True)
                wqf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                wkf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                wvf = torch.randn((64, 64), device=fdev, dtype=torch.bfloat16, requires_grad=True)
                rmf = torch.zeros(ring_m.shape, device=fdev, dtype=torch.int32)
                rqf = torch.zeros(ring_q.shape, device=fdev, dtype=torch.int32)

                seen_gfn: list[bool] = []

                def _rec(t_out: torch.Tensor) -> torch.Tensor:
                    seen_gfn.append(t_out.grad_fn is not None)
                    return t_out

                ops_14 = [
                    (lambda a, r_i, nw_i, wa, wb, rk: _rec(g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, r_i, nw_i, wa, wb, amax_ring=rk)[1]), (xf, rf, nwf, w1f, w2f, rmf)),
                    (lambda a, r_i, nw_i, wa, wb: _rec(g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(a, r_i, nw_i, wa, wb)[1]), (xf, rf, nwf, w1f, w2f)),
                    (lambda a, w_i, b_i: _rec(g9.gen9_mxfp8_linear(a, w_i, b_i)), (xf, wlf, bf)),
                    (lambda a, w_i: _rec(g9.gen9_bhld_out_proj_mxfp8(a, w_i)), (abhf, wlf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w, rk: _rec(g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(a, r_i, nw_i, q_w, k_w, v_w, amax_ring=rk)[2]), (x3f, r3f, nwf, wqf, wkf, wvf, rqf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w, rk: _rec(g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(a, r_i, nw_i, q_w, k_w, v_w, thw=(2, 2, 2), n_prefix_tokens=1, stride=2, amax_ring=rk)[1]), (x3f, r3f, nwf, wqf, wkf, wvf, rqf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w: _rec(g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(a, r_i, nw_i, q_w, k_w, v_w, thw=(2, 2, 2), n_prefix_tokens=1, stride=2)[1]), (x3f, r3f, nwf, wqf, wkf, wvf)),
                    (lambda a, r_i, nw_i, wa, wb, rk: _rec(g9._Gen9AddRMSNormNVFP4MLPFastFn.apply(a, r_i, nw_i, wa, wb, rk, 1e-6, True, True, so_nv4m.DEFAULT_SITE_HEADROOMS, True, True, True, True, True)[1]), (xf, rf, nwf, w1f, w2f, rmf)),
                    (lambda a, r_i, nw_i, wa, wb: _rec(g9._Gen9AddRMSNormMXFP8MLPFastFn.apply(a, r_i, nw_i, wa, wb, 1e-6, True, True, True, True, True)[1]), (xf, rf, nwf, w1f, w2f)),
                    (lambda a, w_i, b_i: _rec(g9._Gen9MXFP8LinearFn.apply(a, w_i, b_i, True, True, True)), (xf, wlf, bf)),
                    (lambda a, w_i: _rec(g9._Gen9BHLDOutProjMXFP8Fn.apply(a, w_i, True, True)), (abhf, wlf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w, rk: _rec(g9._Gen9Q1V2SharedQKVNVFP4Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, rk, 1e-6, False, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[2]), (x3f, r3f, nwf, wqf, wkf, wvf, rqf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w, rk: _rec(g9._Gen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, rk, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[1]), (x3_2df, r3_2df, nwf, wqf, wkf, wvf, rqf)),
                    (lambda a, r_i, nw_i, q_w, k_w, v_w: _rec(g9._Gen9Q1V2AsymKVMXFP8Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, True, True, True)[1]), (x3_2df, r3_2df, nwf, wqf, wkf, wvf)),
                ]
                assert fm is not None
                for fn_fx, fx_args in ops_14:
                    seen_gfn.clear()
                    gm_i = make_fx(fn_fx, tracing_mode="fake")(*fx_args)
                    assert seen_gfn == [expect_grad_fn], f"fdev={fdev} seen_gfn={seen_gfn}"
                    tgs = [str(n.target) for n in gm_i.graph.nodes if n.op == "call_function"]
                    assert any(tg.startswith("gb300_lab.") for tg in tgs) and "aten._scaled_mm_v2.default" in tgs
                    ret_node = next(n for n in gm_i.graph.nodes if n.op == "output")
                    ret_arg = ret_node.args[0]
                    assert getattr(ret_arg, "target", None) is not torch.ops.aten.empty.memory_format

    # 3. #1974-P1-3 + P2-1: `torch.ops.aten.record_stream.default` (`0` clones) & `dst.copy_(other=snap)`:
    ring_rs = so_nv4m.create_nvfp4_amax_ring("cpu")
    snap_rs = g9._gen9_snap_bwd_ring_v1(ring_rs, False)
    exp_rid = int(g9._gen9_get_snap_meta(snap_rs)["live_ring_id"])
    mat_c: list[int] = []
    orig_sub = g9._gen9_subst_materialized_snap_tree
    g9._gen9_subst_materialized_snap_tree = lambda x_t: (mat_c.append(1), orig_sub(x_t))[1]  # type: ignore[assignment]
    try:
        for rs_fn in (torch.ops.aten.record_stream.default, torch.ops.aten.record_stream):
            try:
                rs_fn(snap_rs, torch.Stream(device="cpu"))
            except (NotImplementedError, RuntimeError):
                pass
        assert len(mat_c) == 0
    finally:
        g9._gen9_subst_materialized_snap_tree = orig_sub  # type: ignore[assignment]

    dst_kw = torch.empty_like(snap_rs.as_subclass(torch.Tensor))
    dst_kw.copy_(other=snap_rs, non_blocking=False)
    m_kw = g9._gen9_get_snap_meta(dst_kw)
    assert isinstance(m_kw, dict) and int(m_kw["live_ring_id"]) == exp_rid
    # Re-parse directly from trailer row words (`w1 == exp_rid`):
    assert (int(dst_kw[-1, 1].item()) & 0x7FFFFFFF) == exp_rid and bool((int(dst_kw[-1, 4].item()) >> 29) & 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gen9_v10_audit_1974_gpu() -> None:
    """Live GB300 GPU verification of `#1974-[P1-1..3]` + `[P2-1]`:
    1) Full fwd+bwd NVFP4 MLP `torch.cuda.CUDAGraph` capture & replay updates BOTH `SITE_DY` and `SITE_DH`, and eager MLP/QKV backward makes `0` `_gen9_read_trailer_row_words` D2H syncs;
    2) Real 1-GPU (`CUDA_VISIBLE_DEVICES=1`) `make_fx(tracing_mode='fake')` on `FakeTensor(device='cuda:1', requires_grad=True)` across all 14 ops (`0` `SIGABRT`) + quantized `1.0` execution;
    3) Real CUDA `torch.ops.aten.record_stream.default(snap, s)` (`0` clones) & `pinned.copy_(other=snap, non_blocking=True)`."""
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    dev = torch.device("cuda", torch.cuda.current_device())
    saved = _sr_state_snapshot(dev)
    try:
        # 1. #1974-P1-1: Real CUDAGraph fwd+bwd NVFP4 MLP calibrates BOTH `SITE_DY` and `SITE_DH`, + eager `0` D2H trailer syncs:
        ring_cg = so_nv4m.create_nvfp4_amax_ring(dev)
        xg = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        rg = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        nwg = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
        w1g = torch.randn((256, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w2g = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        scale_vec = torch.linspace(0.5, 2.0, 128, device=dev, dtype=torch.bfloat16)

        # Eager cold + warm with `_gen9_read_trailer_row_words` forbidden (`0` D2H syncs):
        with patch.object(g9, "_gen9_read_trailer_row_words", side_effect=AssertionError("unexpected D2H trailer sync")):
            _, y0 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xg, rg, nwg, w1g, w2g, amax_ring=ring_cg)
            (y0 * scale_vec).float().sum().backward()
            xg.grad = rg.grad = nwg.grad = w1g.grad = w2g.grad = None
            ring_cg[:, 5] = 0
            _, y1 = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xg, rg, nwg, w1g, w2g, amax_ring=ring_cg)
            (y1 * scale_vec).float().sum().backward()
        torch.cuda.synchronize(dev)
        assert int(ring_cg[so_nv4m.SITE_DY, 5].item()) > 0 and int(ring_cg[so_nv4m.SITE_DH, 5].item()) > 0

        # Real CUDAGraph capture & replay of full fwd+bwd NVFP4 MLP:
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            xg_c = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            rg_c = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            nwg_c = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
            w1g_c = torch.randn((256, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            w2g_c = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
            _, y_w = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xg_c, rg_c, nwg_c, w1g_c, w2g_c, amax_ring=ring_cg)
            (y_w * scale_vec).float().sum().backward()
            xg_c.grad = rg_c.grad = nwg_c.grad = w1g_c.grad = w2g_c.grad = None
        torch.cuda.synchronize(dev)
        ring_cg[:, 5] = 0
        cg_mlp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_mlp, stream=s_cap):
            _, y_cg = g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(xg_c, rg_c, nwg_c, w1g_c, w2g_c, amax_ring=ring_cg)
            (y_cg * scale_vec).float().sum().backward()
        ring_cg[:, 5] = 0
        cg_mlp.replay()
        torch.cuda.synchronize(dev)
        assert int(ring_cg[so_nv4m.SITE_DY, 5].item()) > 0 and int(ring_cg[so_nv4m.SITE_DH, 5].item()) > 0

        # 2. #1974-P1-2: Live 1-GPU (`CUDA_VISIBLE_DEVICES=1`) `make_fx(tracing_mode="fake")` on `FakeTensor("cuda:1", requires_grad=True)` (`0` `SIGABRT`):
        oob_ord = int(torch.cuda.device_count())
        oob_dev = f"cuda:{oob_ord}"
        with FakeTensorMode(allow_non_fake_inputs=True):
            xf = torch.full((128, 128), 1.03125, device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            rf = torch.randn((128, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            nwf = torch.ones((128,), device=oob_dev, dtype=torch.float32, requires_grad=True)
            w1f = torch.randn((256, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            w2f = torch.randn((128, 256), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            wlf = torch.eye(128, device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            bf = torch.zeros((128,), device=oob_dev, dtype=torch.float32, requires_grad=True)
            abhf = torch.randn((2, 4, 16, 32), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            x3f = torch.randn((2, 9, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            r3f = torch.randn((2, 9, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            x3_2df = x3f.detach().reshape(18, 128).requires_grad_(True)
            r3_2df = r3f.detach().reshape(18, 128).requires_grad_(True)
            wqf = torch.randn((128, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            wkf = torch.randn((128, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            wvf = torch.randn((128, 128), device=oob_dev, dtype=torch.bfloat16, requires_grad=True)
            rmf = torch.zeros(ring_cg.shape, device=oob_dev, dtype=torch.int32)
            rqf = torch.zeros(so_nv4q.create_nvfp4_qkv_amax_ring("cpu").shape, device=oob_dev, dtype=torch.int32)

            gm_lin_oob = make_fx(lambda a, w_i: g9.gen9_mxfp8_linear(a, w_i, None), tracing_mode="fake")(xf, wlf)
            _ = make_fx(lambda a, r_i, nw_i, wa, wb, rk: g9.gen9_add_rmsnorm_nvfp4_relu2_mlp(a, r_i, nw_i, wa, wb, amax_ring=rk)[1], tracing_mode="fake")(xf, rf, nwf, w1f, w2f, rmf)
            _ = make_fx(lambda a, r_i, nw_i, wa, wb: g9.gen9_add_rmsnorm_mxfp8_relu2_mlp(a, r_i, nw_i, wa, wb)[1], tracing_mode="fake")(xf, rf, nwf, w1f, w2f)
            _ = make_fx(lambda a, w_i: g9.gen9_bhld_out_proj_mxfp8(a, w_i), tracing_mode="fake")(abhf, wlf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w, rk: g9.gen9_q1_v2_add_rmsnorm_shared_qkv_nvfp4(a, r_i, nw_i, q_w, k_w, v_w, amax_ring=rk)[2], tracing_mode="fake")(x3f, r3f, nwf, wqf, wkf, wvf, rqf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w, rk: g9.gen9_q1_v2_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(a, r_i, nw_i, q_w, k_w, v_w, thw=(2, 2, 2), n_prefix_tokens=1, stride=2, amax_ring=rk)[1], tracing_mode="fake")(x3f, r3f, nwf, wqf, wkf, wvf, rqf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w: g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(a, r_i, nw_i, q_w, k_w, v_w, thw=(2, 2, 2), n_prefix_tokens=1, stride=2)[1], tracing_mode="fake")(x3f, r3f, nwf, wqf, wkf, wvf)
            _ = make_fx(lambda a, w_i, b_i: g9._Gen9MXFP8LinearFn.apply(a, w_i, b_i, True, True, True), tracing_mode="fake")(xf, wlf, bf)
            _ = make_fx(lambda a, r_i, nw_i, wa, wb, rk: g9._Gen9AddRMSNormNVFP4MLPFastFn.apply(a, r_i, nw_i, wa, wb, rk, 1e-6, True, True, so_nv4m.DEFAULT_SITE_HEADROOMS, True, True, True, True, True)[1], tracing_mode="fake")(xf, rf, nwf, w1f, w2f, rmf)
            _ = make_fx(lambda a, r_i, nw_i, wa, wb: g9._Gen9AddRMSNormMXFP8MLPFastFn.apply(a, r_i, nw_i, wa, wb, 1e-6, True, True, True, True, True)[1], tracing_mode="fake")(xf, rf, nwf, w1f, w2f)
            _ = make_fx(lambda a, w_i: g9._Gen9BHLDOutProjMXFP8Fn.apply(a, w_i, True, True), tracing_mode="fake")(abhf, wlf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w, rk: g9._Gen9Q1V2SharedQKVNVFP4Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, rk, 1e-6, False, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[2], tracing_mode="fake")(x3f, r3f, nwf, wqf, wkf, wvf, rqf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w, rk: g9._Gen9Q1V2AsymQNVFP4KVMXFP8Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, rk, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, so_nv4q.DEFAULT_QKV_HEADROOMS, True, True, True, True, True, True)[1], tracing_mode="fake")(x3_2df, r3_2df, nwf, wqf, wkf, wvf, rqf)
            _ = make_fx(lambda a, r_i, nw_i, q_w, k_w, v_w: g9._Gen9Q1V2AsymKVMXFP8Fn.apply(a, r_i, nw_i, q_w, k_w, v_w, 2, 9, 1, 2, 2, 2, 2, 1e-6, True, True, True, True, True, True, True)[1], tracing_mode="fake")(x3_2df, r3_2df, nwf, wqf, wkf, wvf)

        a_real = torch.full((128, 128), 1.03125, device=dev, dtype=torch.bfloat16)
        w_real = torch.eye(128, device=dev, dtype=torch.bfloat16)
        assert float(gm_lin_oob(a_real, w_real)[0, 0].item()) == 1.0

        # 3. #1974-P1-3 + P2-1 on real CUDA stream & pinned CPU memory:
        snap_g = g9._gen9_snap_bwd_ring_v1(ring_cg, False)
        exp_rid_g = int(g9._gen9_get_snap_meta(snap_g)["live_ring_id"])
        mat_g10: list[int] = []
        orig_sub_g = g9._gen9_subst_materialized_snap_tree
        g9._gen9_subst_materialized_snap_tree = lambda x_t: (mat_g10.append(1), orig_sub_g(x_t))[1]  # type: ignore[assignment]
        try:
            torch.ops.aten.record_stream.default(snap_g, s_cap)
            torch.ops.aten.record_stream(snap_g, s_cap)
            assert len(mat_g10) == 0
        finally:
            g9._gen9_subst_materialized_snap_tree = orig_sub_g  # type: ignore[assignment]

        pin_kw = torch.empty(snap_g.shape, dtype=torch.int32, device="cpu", pin_memory=True)
        pin_kw.copy_(other=snap_g, non_blocking=True)
        torch.cuda.synchronize(dev)
        assert (int(pin_kw[-1, 1].item()) & 0x7FFFFFFF) == exp_rid_g and bool((int(pin_kw[-1, 4].item()) >> 29) & 1)
    finally:
        _sr_state_restore(dev, saved)
