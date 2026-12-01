"""Comprehensive CPU + `FakeTensorMode` + Live `1716a62` GB300 (`sm_103`) test suite for:
- `gb300_speedup_lab/fp8_trunk/gen9_q1_v2_mxfp8_fast.py` (`B1` + `B2` `Q1-v2` + `C1`),
- `S15b` upgrades in `fa3d_fused_fp8_sdpa.py` (`640²` `(12808, 4408)` + strided `BLHD<->BHLD` `dO` quant + `#470` fallback),
- `#474` native `1716a62` `_nvfp4_amax_ring` reset fix in `nvfp4_shared_qkv_crossblock.py`.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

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
        hkv_ref = torch.cat([h_full, hp.permute(0, 2, 3, 1).reshape(B, -1, D)], dim=1).reshape(-1, D).to(torch.bfloat16)
        if has_res:
            assert torch.equal(xs, x_sum_ref)
        assert (rstd - rstd_ref).abs().max().item() < 1e-5
        assert (hkv.float() - hkv_ref.float()).abs().max().item() <= 1e-2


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
    hkv_ref = torch.cat([h_full, hp.permute(0, 2, 3, 1).reshape(B, -1, D)], dim=1).reshape(-1, D).to(torch.bfloat16)
    if has_res:
        assert torch.equal(xs, x_sum_ref)
    assert (rstd - rstd_ref).abs().max().item() < 1e-5
    assert (hkv.float() - hkv_ref.float()).abs().max().item() <= 1.6e-2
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
    assert any(isinstance(k, tuple) and k[0] == "s15_do_strided" for k in ks_s15), "S15b strided dO kernel not compiled!"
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
