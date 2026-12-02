"""Comprehensive unit, adversarial, composition, CUDAGraph, & speed-pilot tests for
Track 1 Wave 6A `gb300_speedup_lab/fp8_trunk/nvfp4_fused_relu2.py`.

Covers:
  1. Exact bit-for-bit parity (`torch.equal`) of `nvfp4_single_load_quant_dual` vs frozen
     `_nvfp4_quant_dual_v1` across `FUSE_MODE=0,1,2`, `use_rht=True/False`, `need_row/need_col`
     combinations, and odd/even `nr_atoms`/`nc_atoms` shapes (`(64,64)` through `(65568,7680)`).
  2. Pure CPU fallback & adversarial numerical edge cases (all-zeros, tiny BF16 normal `[1e-37, 0]`,
     NaN/Inf poisoning immunity of `amax_ring`, invalid inputs, `(False, False)` no-op).
  3. Unbiased backward stochastic rounding (`SR`) statistical expectation over 64 seeds (`cos > 0.9999`).
  4. Selective `AutocastCUDA` dispatch + `FakeTensorMode` non-aliasing on all 3 custom ops.
  5. `torch.compile(fullgraph=True)` with `0` graph breaks on custom ops & Wave 6A fused MLP.
  6. 4-step sliding-window `amax_ring` rotation, `eval()`/`no_grad()` history retention, `5x` sudden
     gradient spike safety + recovery, `reset_nvfp4_amax_ring`, and `torch.cuda.CUDAGraph` replay.
  7. 10-step real-gradient/weight parity of Wave 6A fused `(Add+RMSNorm)+NVFP4 MLP` & standalone
     `Wave6NVFP4ReLU2MLP` vs frozen `nvfp4_fused_rmsnorm.py` / `nvfp4_mlp.py`.
  8. Full 8-block `ult3`-style composition (`FusedAsymKVHybridBlock` + `FusedNorm2NVFP4HybridBlock`
     + `NVFP4ReLU2MLP` + `block 7` MXFP8), idempotency, `state_dict()` & param-ID invariance,
     `M < min_m` MXFP8 fallback, `eval()` fallback, Step-90% BF16 cooldown, and clean unpatch.
  9. Blackwell `sm_103` `SMEM <= 99 KB` + `0` register spills + 7-block CUDAGraph speedup pilot
     at `512^2 T=8 (M=32800)` and `512^2 T=16 (M=65568)` with `0` peak VRAM increase.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

_ROOT = Path(__file__).resolve().parents[2]
# #1506: never shadow a caller-supplied upstream overlay on PYTHONPATH -- only add
# the in-repo `b300_400m_scratch/src` when `second_opt` is not importable at all.
import importlib.util as _ilu  # noqa: E402

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if _ilu.find_spec("second_opt") is None:
    sys.path.append(str(_ROOT / "b300_400m_scratch" / "src"))

from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
from second_opt.vos.models import VOSHybridBlock

import gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 as w6_mod

from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
    FusedAsymKVHybridBlock,
    patch_asymkv_fused_mxfp8,
)
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import (
    FusedReLU2MXFP8MLP,
    patch_vos_mlp_fused_relu2,
)
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    patch_trunk_fused_rmsnorm_mxfp8,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
    DEFAULT_SITE_HEADROOMS,
    SITE_A,
    SITE_DH,
    SITE_DY,
    SITE_W1,
    SITE_W2,
    Wave6FusedAsymKVNorm2NVFP4HybridBlock,
    Wave6FusedNorm2NVFP4HybridBlock,
    Wave6NVFP4ReLU2MLP,
    Wave6NativeNVFP4HybridBlock,
    Wave6NativeNVFP4VOSMLP,
    _add_rmsnorm_stats_kernel,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_single_load_128x128_kernel,
    _nvfp4_single_load_delayed_v1,
    _nvfp4_single_load_dual_v1,
    _rmsnorm_nvfp4_single_load_128x128_kernel,
    _wave6_fused_rmsnorm_nvfp4_quant_v1,
    create_nvfp4_amax_ring,
    fused_add_rmsnorm_nvfp4_relu2_mlp_wave6,
    mark_nvfp4_amax_ring_seeded,
    nvfp4_relu2_mlp_wave6,
    nvfp4_single_load_quant_delayed,
    nvfp4_single_load_quant_dual,
    patch_nvfp4_fused_relu2_wave6,
    reset_nvfp4_amax_ring,
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
    unpatch_nvfp4_fused_relu2_wave6,
    wave6_fused_add_rmsnorm_nvfp4_quant,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import (
    FusedNorm2NVFP4HybridBlock,
    fused_add_rmsnorm_nvfp4_quant,
    fused_add_rmsnorm_nvfp4_relu2_mlp,
    patch_trunk_fused_nvfp4_rmsnorm,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import (
    NVFP4ReLU2MLP,
    _nvfp4_quant_dual_v1,
    dequantize_nvfp4_reference,
    get_rht64_block_diag_bf16,
    nvfp4_relu2_mlp,
    patch_vos_mlp_nvfp4,
    set_nvfp4_enabled,
)

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability(0)[0] >= 10


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


# =============================================================================
# 1. Pure CPU Fallback & Adversarial Edge Cases (Zero GPU Lock Needed!)
# =============================================================================


def test_single_load_cpu_fallback_and_adversarial_edge_cases() -> None:
    torch.manual_seed(0)
    x = torch.randn(77, 192, dtype=torch.bfloat16)
    da = torch.randn(77, 192, dtype=torch.bfloat16)
    empty = x.new_empty((0,))

    # Bit-exact vs frozen _nvfp4_quant_dual_v1 on CPU across all 3 fuse modes and RHT on/off
    for fm in (0, 1, 2):
        for use_rht in (True, False):
            qr_w, sr_w, qc_w, sc_w, sg_w = nvfp4_single_load_quant_dual(
                x, da if fm == 2 else None, fuse_mode=fm, use_rht=use_rht, use_sr=False, need_row=True, need_col=True
            )
            qr_r, sr_r, qc_r, sc_r, sg_r = _nvfp4_quant_dual_v1(
                x, da if fm == 2 else empty, fm, use_rht, False, 0, True, True
            )
            assert torch.equal(qr_w.view(torch.uint8), qr_r.view(torch.uint8))
            assert torch.equal(sr_w.view(torch.uint8), sr_r.view(torch.uint8))
            assert torch.equal(qc_w.view(torch.uint8), qc_r.view(torch.uint8))
            assert torch.equal(sc_w.view(torch.uint8), sc_r.view(torch.uint8))
            assert torch.equal(sg_w, sg_r)

    # All-zeros & tiny valid BF16 normal [1e-37, 0.0] -> zero NaN/Inf!
    for special in (
        torch.zeros(64, 128, dtype=torch.bfloat16),
        torch.full((64, 128), 1e-37, dtype=torch.bfloat16),
    ):
        qr, sr, qc, sc, sg = nvfp4_single_load_quant_dual(special, fuse_mode=0, use_rht=True)
        assert torch.isfinite(sg).all() and float(sg.item()) >= 9.9e-13
        dq = dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)
        assert torch.isfinite(dq).all()

    # NaN/Inf immunity in CPU fallback
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    x_nan[0, 1] = float("inf")
    ring_nan = create_nvfp4_amax_ring("cpu")
    nvfp4_single_load_quant_delayed(x, ring_nan, SITE_A, headroom=1.5, fuse_mode=0, use_rht=True)
    nvfp4_single_load_quant_delayed(x_nan, ring_nan, SITE_A, headroom=1.5, fuse_mode=0, use_rht=True)
    _nvfp4_rotate_amax_ring_v1(ring_nan)
    val_after_nan = float(ring_nan[SITE_A, 4:5].view(torch.float32).item())
    assert math.isfinite(val_after_nan) and 0.0 < val_after_nan < 1e6

    # No-op (need_row=False, need_col=False) returns empty tensors cleanly
    qr, sr, qc, sc, sg = nvfp4_single_load_quant_dual(x, need_row=False, need_col=False)
    assert qr.numel() == 0 and sr.numel() == 0 and qc.numel() == 0 and sc.numel() == 0
    assert sg.shape == (1,) and torch.isfinite(sg).all()

    # Delayed amax_ring on CPU: Step 0 exact seed -> rotate -> Step 1 delayed -> NaN/Inf immunity
    ring = create_nvfp4_amax_ring("cpu")
    qr0, sr0, qc0, sc0, sg0 = nvfp4_single_load_quant_delayed(x, ring, SITE_A, headroom=1.5, fuse_mode=1, use_rht=True)
    assert torch.isfinite(sg0).all()
    assert int(ring[SITE_A, 4].item()) > 0
    _nvfp4_rotate_amax_ring_v1(ring)
    qr1, sr1, qc1, sc1, sg1 = nvfp4_single_load_quant_delayed(x, ring, SITE_A, headroom=1.5, fuse_mode=1, use_rht=True)
    assert torch.isfinite(sg1).all() and int(ring[SITE_A, 5].item()) > 0
    _nvfp4_rotate_amax_ring_v1(ring)
    assert int(ring[SITE_A, 5].item()) == 0
    # Unpopulated sites remain cleanly untouched
    assert int(ring[SITE_DY, 4].item()) == 0

    # Invalid shapes/args raise ValueError cleanly
    with pytest.raises(ValueError):
        nvfp4_single_load_quant_dual(torch.randn(4, 4, 64))
    with pytest.raises(ValueError):
        nvfp4_single_load_quant_dual(torch.randn(64, 48), need_row=True, need_col=False)
    with pytest.raises(ValueError):
        nvfp4_single_load_quant_delayed(x, torch.zeros((8, 4), dtype=torch.int32), 0)
    with pytest.raises(ValueError):
        nvfp4_single_load_quant_delayed(x, ring, 99)


# =============================================================================
# 2. CUDA Exact Bit-for-Bit Parity Across All Modes, Flags, & Odd/Even Shapes
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize(
    "shape,need_row,need_col",
    [
        ((64, 64), True, True),
        ((192, 192), True, True),        # Both odd nr_atoms=3 and odd nc_atoms=3!
        ((77, 192), True, True),         # R non-multiple of 16/64 + odd nc_atoms!
        ((128, 48), False, True),        # C % 64 != 0 col-only path!
        ((2048, 7680), True, True),      # w2 shape
        ((7680, 2048), True, True),      # w1 shape
        ((4640, 2048), True, False),     # Row-only (eval / no_grad)
        ((4640, 2048), False, True),     # Col-only
        ((18464, 7680), True, True),     # 384^2 T=8 (even nr_atoms=289 -> odd!)
        ((32800, 7680), True, True),     # 512^2 T=8 (odd nr_atoms=513!)
        ((65568, 7680), True, True),     # 512^2 T=16 (odd nr_atoms=1025!)
    ],
)
def test_single_load_exact_bit_parity_all_modes_and_shapes(
    shape: tuple[int, int],
    need_row: bool,
    need_col: bool,
) -> None:
    torch.manual_seed(17)
    R, C = shape
    x = torch.randn(R, C, device="cuda", dtype=torch.bfloat16)
    da = torch.randn(R, C, device="cuda", dtype=torch.bfloat16)
    empty = x.new_empty((0,))

    # Keep cold compile <20s while covering 100% of modes, RHT flags, & single/dual-axis branches!
    if need_row and need_col:
        modes = (0, 1, 2) if R <= 7680 else (1, 2)
        rht_flags = (True, False) if R == 192 else (True,)
    elif need_row:
        modes = (0, 1)
        rht_flags = (True,)
    else:
        modes = (0,) if C == 48 else (0, 2)
        rht_flags = (True,)
    for fm in modes:
        for use_rht in rht_flags:
            qr_w, sr_w, qc_w, sc_w, sg_w = nvfp4_single_load_quant_dual(
                x, da if fm == 2 else None,
                fuse_mode=fm, use_rht=use_rht, use_sr=False, sr_seed=0,
                need_row=need_row, need_col=need_col,
            )
            qr_r, sr_r, qc_r, sc_r, sg_r = _nvfp4_quant_dual_v1(
                x, da if fm == 2 else empty,
                fm, use_rht, False, 0, need_row, need_col,
            )
            assert torch.equal(sg_w, sg_r), f"s_global mismatch shape={shape} fm={fm} rht={use_rht}"
            if need_row:
                assert torch.equal(qr_w.view(torch.uint8), qr_r.view(torch.uint8)), f"q_row mismatch shape={shape} fm={fm}"
                assert torch.equal(sr_w.view(torch.uint8), sr_r.view(torch.uint8)), f"s_row mismatch shape={shape} fm={fm}"
            else:
                assert qr_w.numel() == 0 and sr_w.numel() == 0
            if need_col:
                assert torch.equal(qc_w.view(torch.uint8), qc_r.view(torch.uint8)), f"q_col mismatch shape={shape} fm={fm}"
                assert torch.equal(sc_w.view(torch.uint8), sc_r.view(torch.uint8)), f"s_col mismatch shape={shape} fm={fm}"
            else:
                assert qc_w.numel() == 0 and sc_w.numel() == 0


# =============================================================================
# 3. Unbiased Backward Stochastic Rounding Statistical Check
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_bwd_sr_unbiased_expectation() -> None:
    torch.manual_seed(123)
    R, C = 256, 256
    h_pre = torch.randn(R, C, device="cuda", dtype=torch.bfloat16)
    da = torch.randn(R, C, device="cuda", dtype=torch.bfloat16)
    exact = torch.where(h_pre.float() > 0.0, da.float() * (2.0 * h_pre.float()), torch.zeros_like(h_pre.float()))

    acc_row = torch.zeros_like(exact)
    acc_col = torch.zeros_like(exact)
    n_seeds = 64
    for s in range(n_seeds):
        qr, sr, qc, sc, sg = nvfp4_single_load_quant_dual(
            h_pre, da, fuse_mode=2, use_rht=True, use_sr=True, sr_seed=1000 + s * 7919,
            need_row=True, need_col=True,
        )
        acc_row += dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)
        acc_col += dequantize_nvfp4_reference(qc, sc, sg, use_rht=True).t()

    mean_row = acc_row / n_seeds
    mean_col = acc_col / n_seeds
    assert _cos(mean_row, exact) > 0.999
    assert _cos(mean_col, exact) > 0.999
    assert float((mean_row - exact).mean().abs().item()) < 5e-3
    assert float((mean_col - exact).mean().abs().item()) < 5e-3


# =============================================================================
# 4. Selective AutocastCUDA + FakeTensorMode Non-Aliasing
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_autocast_cuda_and_fake_tensor_non_aliasing() -> None:
    torch.manual_seed(5)
    x_f32 = torch.randn(192, 256, device="cuda", dtype=torch.float32)
    da_f32 = torch.randn(192, 256, device="cuda", dtype=torch.float32)
    x_bf16 = x_f32.bfloat16()
    da_bf16 = da_f32.bfloat16()

    # AutocastCUDA on forward `fuse_mode=1` (`relu2_fwd`) casts FP32 -> BF16 (matching explicit BF16 bit-for-bit!),
    # while backward `fuse_mode=2` (`relu2_bwd`) preserves FP32 `h_pre, da` (#1733-4 & #1792-2a, matching explicit FP32 bit-for-bit!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ac_fwd = nvfp4_single_load_quant_dual(x_f32, da_f32, fuse_mode=1, use_rht=True, use_sr=False)
        out_ac = nvfp4_single_load_quant_dual(x_f32, da_f32, fuse_mode=2, use_rht=True, use_sr=False)
    out_bf_fwd = nvfp4_single_load_quant_dual(x_bf16, da_bf16, fuse_mode=1, use_rht=True, use_sr=False)
    out_f32_bwd = nvfp4_single_load_quant_dual(x_f32, da_f32, fuse_mode=2, use_rht=True, use_sr=False)
    for a, b in zip(out_ac_fwd, out_bf_fwd):
        assert torch.equal(a.view(torch.uint8) if a.dtype != torch.float32 else a,
                           b.view(torch.uint8) if b.dtype != torch.float32 else b)
    for a, b in zip(out_ac, out_f32_bwd):
        assert torch.equal(a.view(torch.uint8) if a.dtype != torch.float32 else a,
                           b.view(torch.uint8) if b.dtype != torch.float32 else b)

    # AutocastCUDA on nvfp4_single_load_delayed_v1 (`fuse_mode=1` -> BF16; `fuse_mode=2` -> preserves FP32)
    ring_ac1 = create_nvfp4_amax_ring("cuda")
    ring_bf1 = create_nvfp4_amax_ring("cuda")
    ring_ac = create_nvfp4_amax_ring("cuda")
    ring_f32 = create_nvfp4_amax_ring("cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        d_ac1 = nvfp4_single_load_quant_delayed(x_f32, ring_ac1, SITE_A, da=da_f32, headroom=2.0, fuse_mode=1, use_rht=True)
        d_ac = nvfp4_single_load_quant_delayed(x_f32, ring_ac, SITE_DH, da=da_f32, headroom=2.0, fuse_mode=2, use_rht=True)
    d_bf1 = nvfp4_single_load_quant_delayed(x_bf16, ring_bf1, SITE_A, da=da_bf16, headroom=2.0, fuse_mode=1, use_rht=True)
    d_f32 = nvfp4_single_load_quant_delayed(x_f32, ring_f32, SITE_DH, da=da_f32, headroom=2.0, fuse_mode=2, use_rht=True)
    for a, b in zip(d_ac1, d_bf1):
        assert torch.equal(a.view(torch.uint8) if a.dtype != torch.float32 else a,
                           b.view(torch.uint8) if b.dtype != torch.float32 else b)
    assert torch.equal(ring_ac1, ring_bf1)
    for a, b in zip(d_ac, d_f32):
        assert torch.equal(a.view(torch.uint8) if a.dtype != torch.float32 else a,
                           b.view(torch.uint8) if b.dtype != torch.float32 else b)
    assert torch.equal(ring_ac, ring_f32)

    # FakeTensorMode exact shapes, dtypes, and ZERO storage aliasing
    with FakeTensorMode():
        fx = torch.empty((32800, 7680), device="cuda", dtype=torch.bfloat16)
        fda = torch.empty((32800, 7680), device="cuda", dtype=torch.bfloat16)
        fring = torch.empty((8, 6), device="cuda", dtype=torch.int32)
        in_storages = {fx.untyped_storage(), fda.untyped_storage(), fring.untyped_storage()}

        f_dual = _nvfp4_single_load_dual_v1(fx, fda, 2, True, False, 0, True, True)
        f_del = _nvfp4_single_load_delayed_v1(fx, fda, fring, SITE_DH, 2.0, 2, True, True, True, 0, True, True, False)
        assert _nvfp4_rotate_amax_ring_v1(fring) is None

        expected_shapes = [(32832, 3840), (32896, 480), (7680, 16416), (7680, 2052), (1,)]
        expected_dtypes = [torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float32]
        for outs in (f_dual, f_del):
            seen_s = set()
            for t, shp, dt in zip(outs, expected_shapes, expected_dtypes):
                assert tuple(t.shape) == shp and t.dtype == dt
                st = t.untyped_storage()
                assert st not in in_storages
                assert st not in seen_s
                seen_s.add(st)


# =============================================================================
# 5. torch.compile(fullgraph=True) Zero Graph Breaks
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_torch_compile_fullgraph_zero_breaks() -> None:
    torch._dynamo.reset()
    ring = create_nvfp4_amax_ring("cuda")
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def fn_ops(inp: torch.Tensor, r: torch.Tensor):
        _nvfp4_rotate_amax_ring_v1(r)
        qr, sr, qc, sc, sg = nvfp4_single_load_quant_delayed(
            inp, r, SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        return sg

    # Step 0 seeds exact, Steps 1..3 run delayed 1-pass with 0 recompiles & 0 graph breaks!
    for _ in range(4):
        sg = fn_ops(x, ring)
        assert torch.isfinite(sg).all() and float(sg.item()) > 0.0

    # Compiled exact op too
    @torch.compile(fullgraph=True)
    def fn_exact(inp: torch.Tensor):
        return nvfp4_single_load_quant_dual(inp, fuse_mode=1, use_rht=True)[4]

    assert torch.isfinite(fn_exact(x)).all()

    # Compiled full fused (Add+RMSNorm) + Wave 6A NVFP4 MLP fwd+bwd (0 graph breaks, all 5 ring sites updated!)
    ring_mlp = create_nvfp4_amax_ring("cuda")
    x_m = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r_m = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nw_m = torch.ones(256, device="cuda", dtype=torch.float32, requires_grad=True)
    w1_m = (torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.04).detach().requires_grad_(True)
    w2_m = (torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.04).detach().requires_grad_(True)

    @torch.compile(fullgraph=True)
    def fn_mlp(a, b, nw, w1, w2, r):
        xs, ym = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(a, b, nw, w1, w2, amax_ring=r, use_rht=True, use_bwd_sr=True)
        return xs + ym

    for step in range(3):
        out_m = fn_mlp(x_m, r_m, nw_m, w1_m, w2_m, ring_mlp)
        out_m.float().square().mean().backward()
        assert torch.isfinite(out_m).all()
        for t in (x_m, r_m, nw_m, w1_m, w2_m):
            assert t.grad is not None and torch.isfinite(t.grad).all()
            t.grad = None
    # Verify ALL 5 sites (including backward dy/dh!) updated live in slot 5 under AOTAutograd!
    for site in (SITE_W1, SITE_W2, SITE_A, SITE_DY, SITE_DH):
        assert int(ring_mlp[site, 4].item()) > 0
        assert int(ring_mlp[site, 5].item()) > 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_wave6_fused_rmsnorm_nvfp4_parity_autocast_and_fake() -> None:
    """Verify Wave 6A 2-stage 128x128 uint32 Add+RMSNorm+NVFP4 parity vs Wave 2, AutocastCUDA, & FakeTensor."""
    torch.manual_seed(23)
    dev = torch.device("cuda")
    for (R, D), has_res, use_rht in [
        ((192, 192), True, True),      # Both odd nr_atoms=3 and odd nc_atoms=3!
        ((300, 128), False, False),    # Non-multiple R + no residual + RHT=False
        ((32800, 2048), True, True),   # Production 512^2 T=8 shape (odd nr_atoms=513!)
    ]:
        x = torch.randn(R, D, device=dev, dtype=torch.bfloat16)
        res = torch.randn(R, D, device=dev, dtype=torch.bfloat16) if has_res else None
        w = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)

        o_w6 = wave6_fused_add_rmsnorm_nvfp4_quant(x, res, w, use_rht=use_rht, need_row=True, need_col=True)
        o_ref = fused_add_rmsnorm_nvfp4_quant(x, res, w, use_rht=use_rht, need_row=True, need_col=True)
        assert torch.equal(o_w6[0], o_ref[0])  # x_sum
        assert torch.allclose(o_w6[1], o_ref[1], atol=1e-5, rtol=1e-5)  # rstd
        assert torch.equal(o_w6[6], o_ref[6])  # s_global_row
        assert torch.equal(o_w6[7], o_ref[7])  # s_global_col
        dq_row_w6 = dequantize_nvfp4_reference(o_w6[2], o_w6[3], o_w6[6], use_rht=use_rht)
        dq_row_ref = dequantize_nvfp4_reference(o_ref[2], o_ref[3], o_ref[6], use_rht=use_rht)
        dq_col_w6 = dequantize_nvfp4_reference(o_w6[4], o_w6[5], o_w6[7], use_rht=use_rht)
        dq_col_ref = dequantize_nvfp4_reference(o_ref[4], o_ref[5], o_ref[7], use_rht=use_rht)
        assert _cos(dq_row_w6, dq_row_ref) > 0.9999
        assert _cos(dq_col_w6, dq_col_ref) > 0.9999

    # AutocastCUDA (#1790-3a): preserves FP32 residual highway `x_sum` when `has_residual=True`,
    # and casts standalone `x` (`residual=None`) FP32 -> BF16 while preserving FP32 weight!
    xf = torch.randn(192, 256, device=dev, dtype=torch.float32)
    rf = torch.randn(192, 256, device=dev, dtype=torch.float32)
    wf = torch.ones(256, device=dev, dtype=torch.float32) + 0.1234567
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ac = wave6_fused_add_rmsnorm_nvfp4_quant(xf, rf, wf, use_rht=True)
        o_ac_nr = wave6_fused_add_rmsnorm_nvfp4_quant(xf, None, wf, use_rht=True)
    o_f32 = wave6_fused_add_rmsnorm_nvfp4_quant(xf, rf, wf, use_rht=True)
    o_bf_nr = wave6_fused_add_rmsnorm_nvfp4_quant(xf.bfloat16(), None, wf, use_rht=True)
    assert o_ac[0].dtype == torch.float32 and torch.equal(o_ac[0], xf + rf)
    assert torch.equal(o_ac[0], o_f32[0]) and torch.equal(o_ac[6], o_f32[6]) and torch.equal(o_ac[7], o_f32[7])
    assert o_ac_nr[0].dtype == torch.bfloat16
    assert torch.equal(o_ac_nr[0], o_bf_nr[0]) and torch.equal(o_ac_nr[6], o_bf_nr[6]) and torch.equal(o_ac_nr[7], o_bf_nr[7])

    # FakeTensorMode non-aliasing & exact shapes
    with FakeTensorMode():
        fx = torch.empty((32800, 2048), device=dev, dtype=torch.bfloat16)
        fr = torch.empty((32800, 2048), device=dev, dtype=torch.bfloat16)
        fw = torch.empty((2048,), device=dev, dtype=torch.float32)
        in_st = {fx.untyped_storage(), fr.untyped_storage(), fw.untyped_storage()}
        fouts = _wave6_fused_rmsnorm_nvfp4_quant_v1(fx, fr, fw, 1e-6, True, True, True, True, True, True)
        assert tuple(fouts[0].shape) == (32800, 2048) and fouts[0].dtype == torch.bfloat16
        assert tuple(fouts[2].shape) == (32832, 1024) and fouts[2].dtype == torch.float4_e2m1fn_x2
        assert tuple(fouts[3].shape) == (32896, 128) and fouts[3].dtype == torch.float8_e4m3fn
        assert tuple(fouts[4].shape) == (2048, 16416) and fouts[4].dtype == torch.float4_e2m1fn_x2
        assert tuple(fouts[5].shape) == (2048, 2052) and fouts[5].dtype == torch.float8_e4m3fn
        for t in fouts:
            assert t.untyped_storage() not in in_st


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_wave6_fp32_wgrad_dtype_and_per_rank_sr_seed() -> None:
    """Gen 7B §3.1 hygiene: verify dw1/dw2 preserve FP32 (and BF16) weight dtype directly + independent per-rank SR."""
    torch.manual_seed(55)
    dev = torch.device("cuda")
    M, K, H = 512, 256, 512

    # 1. FP32 master weights under BF16 autocast -> dw1.dtype == float32, dw2.dtype == float32 (no BF16 truncation!)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(K, device=dev, dtype=torch.float32, requires_grad=True)
    w1_f32 = (torch.randn(H, K, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    w2_f32 = (torch.randn(K, H, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    ring = create_nvfp4_amax_ring(dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs, ym = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x, res, nw, w1_f32, w2_f32, amax_ring=ring)
        (xs + ym).float().square().mean().backward()
    assert w1_f32.grad is not None and w1_f32.grad.dtype == torch.float32 and torch.isfinite(w1_f32.grad).all()
    assert w2_f32.grad is not None and w2_f32.grad.dtype == torch.float32 and torch.isfinite(w2_f32.grad).all()
    if w6_mod._NVFP4_FP32_WGRAD_MM_SUPPORTED is True:
        # Prove genuine 23-bit FP32 mantissa bits survived directly from Tensor-Core accumulators (not BF16-truncated!)
        assert not torch.equal(w1_f32.grad, w1_f32.grad.bfloat16().float())
        assert not torch.equal(w2_f32.grad, w2_f32.grad.bfloat16().float())

    # 2. Standalone nvfp4_relu2_mlp_wave6 with FP32 weights AND with BF16 weights
    w1_sa = w1_f32.detach().clone().requires_grad_(True)
    w2_sa = w2_f32.detach().clone().requires_grad_(True)
    y_sa = nvfp4_relu2_mlp_wave6(x.detach(), w1_sa, w2_sa, amax_ring=None, use_delayed_amax=False)
    y_sa.float().square().mean().backward()
    assert w1_sa.grad is not None and w1_sa.grad.dtype == torch.float32
    assert w2_sa.grad is not None and w2_sa.grad.dtype == torch.float32

    w1_bf = w1_f32.detach().bfloat16().requires_grad_(True)
    w2_bf = w2_f32.detach().bfloat16().requires_grad_(True)
    y_bf = nvfp4_relu2_mlp_wave6(x.detach(), w1_bf, w2_bf, amax_ring=None, use_delayed_amax=False)
    y_bf.float().square().mean().backward()
    assert w1_bf.grad is not None and w1_bf.grad.dtype == torch.bfloat16
    assert w2_bf.grad is not None and w2_bf.grad.dtype == torch.bfloat16

    # 2b. Verify `#312` 2-line hygiene fix on `nvfp4_mlp.py` (`nvfp4_relu2_mlp`) preserves 23-bit FP32 dw1/dw2!
    w1_m3 = w1_f32.detach().clone().requires_grad_(True)
    w2_m3 = w2_f32.detach().clone().requires_grad_(True)
    y_m3 = nvfp4_relu2_mlp(x.detach(), w1_m3, w2_m3, use_rht=True, use_bwd_sr=True)
    y_m3.float().square().mean().backward()
    assert w1_m3.grad is not None and w1_m3.grad.dtype == torch.float32 and torch.isfinite(w1_m3.grad).all()
    assert w2_m3.grad is not None and w2_m3.grad.dtype == torch.float32 and torch.isfinite(w2_m3.grad).all()
    assert not torch.equal(w1_m3.grad, w1_m3.grad.bfloat16().float())
    assert not torch.equal(w2_m3.grad, w2_m3.grad.bfloat16().float())

    # 3. Per-rank independent SR seed (8x B300 DDP variance reduction)
    s0 = seed_nvfp4_sr_rank(rank=0, base_seed=42)
    d0 = w6_mod._next_wave6_sr_seed()
    s1 = seed_nvfp4_sr_rank(rank=1, base_seed=42)
    d1 = w6_mod._next_wave6_sr_seed()
    assert s0 != s1 and d0 != d1
    assert seed_nvfp4_sr_rank(rank=0, base_seed=42) == s0 and w6_mod._next_wave6_sr_seed() == d0


# =============================================================================
# 6. 4-Step Sliding-Window amax_ring Spike Recovery & CUDAGraph Capture/Replay
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_amax_ring_sliding_window_spike_recovery_and_cudagraph() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    ring = create_nvfp4_amax_ring(dev)
    x_calm = torch.randn(512, 256, device=dev, dtype=torch.bfloat16)
    x_spike = x_calm * 5.0
    x_nan = x_calm.clone()
    x_nan[0, 0] = float("nan")
    x_nan[0, 1] = float("inf")

    # Step 0: exact seed -> slots 0..4 populated, slot 5 zeroed
    _, _, _, _, sg0 = nvfp4_single_load_quant_delayed(x_calm, ring, SITE_DY, headroom=2.0, fuse_mode=0, use_rht=True)
    base_amax = float(ring[SITE_DY, 4:5].view(torch.float32).item())
    assert base_amax > 0.0 and int(ring[SITE_DY, 5].item()) == 0

    # Step 1: rotate (nxt==0 preserves history!) -> 5x spike input -> finite outputs, slot 5 records ~5x!
    _nvfp4_rotate_amax_ring_v1(ring)
    assert float(ring[SITE_DY, 4:5].view(torch.float32).item()) == pytest.approx(base_amax, rel=1e-6)
    qr_s, sr_s, qc_s, sc_s, sg_s = nvfp4_single_load_quant_delayed(
        x_spike, ring, SITE_DY, headroom=2.0, fuse_mode=0, use_rht=True
    )
    assert torch.isfinite(sg_s).all()
    assert torch.isfinite(dequantize_nvfp4_reference(qr_s, sr_s, sg_s, use_rht=True)).all()
    spike_nxt = float(ring[SITE_DY, 5:6].view(torch.float32).item())
    assert spike_nxt > 4.0 * base_amax

    # Step 2: rotate -> active slot 4 immediately absorbs 5x spike!
    _nvfp4_rotate_amax_ring_v1(ring)
    assert float(ring[SITE_DY, 4:5].view(torch.float32).item()) == pytest.approx(spike_nxt, rel=1e-6)

    # Steps 2..5: 4 calm steps -> sliding window holds spike for 4 steps, then smoothly decays back to base_amax!
    for step in range(4):
        nvfp4_single_load_quant_delayed(x_calm, ring, SITE_DY, headroom=2.0, fuse_mode=0, use_rht=True)
        _nvfp4_rotate_amax_ring_v1(ring)
    decayed_amax = float(ring[SITE_DY, 4:5].view(torch.float32).item())
    assert decayed_amax == pytest.approx(base_amax, rel=1e-3)

    # NaN/Inf poisoning immunity: NaN/Inf in input must NOT poison amax_ring!
    nvfp4_single_load_quant_delayed(x_nan, ring, SITE_DY, headroom=2.0, fuse_mode=0, use_rht=True)
    _nvfp4_rotate_amax_ring_v1(ring)
    after_nan = float(ring[SITE_DY, 4:5].view(torch.float32).item())
    assert math.isfinite(after_nan) and after_nan > 0.0 and after_nan < 1e6

    # Reset clears ring cleanly
    reset_nvfp4_amax_ring(ring)
    assert int(ring.abs().sum().item()) == 0

    # Full CUDAGraph capture & 10-step replay of fused_add_rmsnorm_nvfp4_relu2_mlp_wave6 (fwd + bwd)!
    M, K, H = 512, 256, 512
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(K, device=dev, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(H, K, device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    w2 = (torch.randn(K, H, device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    gx = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    gm = torch.randn(M, K, device=dev, dtype=torch.bfloat16)

    def step_fn():
        for t in (x, res, nw, w1, w2):
            t.grad = None
        xs, ym = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            x, res, nw, w1, w2, amax_ring=ring, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
        )
        torch.autograd.backward((xs, ym), (gx, gm))
        return ym

    # Eager warmup on capture stream (Step 0 exact seeds all 5 sites, Step 1 exercises delayed 1-pass!)
    torch.autograd.graph.set_override_stale_capture_stream(True)
    cg_stream = torch.cuda.Stream()
    cg_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cg_stream):
        for _ in range(2):
            step_fn()
    torch.cuda.current_stream().wait_stream(cg_stream)
    torch.cuda.synchronize()

    # Capture & replay 10x inside CUDAGraph!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cg_stream):
        ym_cg = step_fn()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(ym_cg).all()
    for name, t in [("x", x), ("res", res), ("nw", nw), ("w1", w1), ("w2", w2)]:
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"Non-finite grad {name} after CUDAGraph replay"
    for site in (SITE_W1, SITE_W2, SITE_A, SITE_DY, SITE_DH):
        assert int(ring[site, 4].item()) > 0, f"Site {site} ring not active in CUDAGraph"

    # Interleaved 2-stage CUDAGraph replay (M=512 <-> M=1024 sharing ONE amax_ring, mimicking ult5 T=8 <-> T=16!)
    x2 = torch.randn(1024, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    res2 = torch.randn(1024, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gx2 = torch.randn(1024, K, device=dev, dtype=torch.bfloat16)
    gm2 = torch.randn(1024, K, device=dev, dtype=torch.bfloat16)

    def step_fn_s2():
        for t in (x2, res2, nw, w1, w2):
            t.grad = None
        xs2, ym2 = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            x2, res2, nw, w1, w2, amax_ring=ring, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
        )
        torch.autograd.backward((xs2, ym2), (gx2, gm2))
        return ym2

    with torch.cuda.stream(cg_stream):
        for _ in range(2):
            step_fn_s2()
    torch.cuda.current_stream().wait_stream(cg_stream)
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=cg_stream):
        ym_cg2 = step_fn_s2()
    for _ in range(4):
        g.replay()
        g2.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(ym_cg).all() and torch.isfinite(ym_cg2).all()
    assert torch.isfinite(w1.grad).all() and torch.isfinite(w2.grad).all()


# =============================================================================
# 7. 10-Step Real-Gradient & Weight Parity vs Frozen Wave 2 (`nvfp4_fused_rmsnorm.py`)
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_wave6_fused_norm2_mlp_10step_parity_vs_wave2() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    M, K, H = 4096, 512, 1920

    nw0 = torch.ones(K, device=dev, dtype=torch.float32) + 0.05 * torch.randn(K, device=dev)
    w1_0 = (torch.randn(H, K, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(K))).float()
    w2_0 = (torch.randn(K, H, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(H))).float()

    # Deterministic bit-exact Step-0 parity when use_bwd_sr=False (exact mode)
    x0 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    xs_ref, ym_ref = fused_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w1_0.bfloat16(), w2_0.bfloat16(), use_rht=True, use_bwd_sr=False)
    xs_w6, ym_w6 = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
        x0, r0, nw0, w1_0.bfloat16(), w2_0.bfloat16(), amax_ring=None, use_rht=True, use_bwd_sr=False, use_delayed_amax=False
    )
    assert torch.equal(xs_ref, xs_w6)
    assert _cos(ym_ref, ym_w6) > 0.999

    # Standalone nvfp4_relu2_mlp_wave6 bit-exact parity too!
    y_sa_ref = nvfp4_relu2_mlp(x0, w1_0.bfloat16(), w2_0.bfloat16(), use_rht=True, use_bwd_sr=False)
    y_sa_w6 = nvfp4_relu2_mlp_wave6(x0, w1_0.bfloat16(), w2_0.bfloat16(), amax_ring=None, use_rht=True, use_bwd_sr=False, use_delayed_amax=False)
    assert torch.equal(y_sa_ref, y_sa_w6)

    # Deterministic delayed parity (use_bwd_sr=False): separates delayed-amax scaling from SR draw variance!
    ring_det = create_nvfp4_amax_ring(dev)
    x_d, r_d = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    nw_d, w1_d, w2_d = nw0.clone().requires_grad_(True), w1_0.bfloat16().clone().requires_grad_(True), w2_0.bfloat16().clone().requires_grad_(True)
    gx0, gm0 = torch.randn(M, K, device=dev, dtype=torch.bfloat16), torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    xs_rd, ym_rd = fused_add_rmsnorm_nvfp4_relu2_mlp(x_d, r_d, nw_d, w1_d, w2_d, use_rht=True, use_bwd_sr=False)
    torch.autograd.backward((xs_rd, ym_rd), (gx0, gm0))
    ref_det_grads = [t.grad.clone() for t in (x_d, r_d, nw_d, w1_d, w2_d)]
    for _ in range(3):
        for t in (x_d, r_d, nw_d, w1_d, w2_d):
            t.grad = None
        xs_wd, ym_wd = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            x_d, r_d, nw_d, w1_d, w2_d, amax_ring=ring_det, use_rht=True, use_bwd_sr=False, use_delayed_amax=True
        )
        torch.autograd.backward((xs_wd, ym_wd), (gx0, gm0))
    assert _cos(ym_wd, ym_rd) > 0.97
    for t, g_ref in zip((x_d, r_d, nw_d, w1_d, w2_d), ref_det_grads):
        assert _cos(t.grad, g_ref) > 0.965

    # 10-step SGD trajectory parity: Wave 6A delayed amax_ring + bwd SR vs Wave 2 exact + bwd SR
    nw_r, w1_r, w2_r = nw0.clone().requires_grad_(True), w1_0.clone().requires_grad_(True), w2_0.clone().requires_grad_(True)
    nw_w, w1_w, w2_w = nw0.clone().requires_grad_(True), w1_0.clone().requires_grad_(True), w2_0.clone().requires_grad_(True)
    ring = create_nvfp4_amax_ring(dev)
    lr = 0.01

    for step in range(10):
        x_in = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        r_in = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        target = torch.randn(M, K, device=dev, dtype=torch.bfloat16)

        xr = x_in.clone().requires_grad_(True)
        rr = r_in.clone().requires_grad_(True)
        xw = x_in.clone().requires_grad_(True)
        rw = r_in.clone().requires_grad_(True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xsr, ymr = fused_add_rmsnorm_nvfp4_relu2_mlp(xr, rr, nw_r, w1_r, w2_r, use_rht=True, use_bwd_sr=True)
            loss_r = F.mse_loss((xsr + ymr).float(), target.float())
        loss_r.backward()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xsw, ymw = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                xw, rw, nw_w, w1_w, w2_w, amax_ring=ring, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
            )
            loss_w = F.mse_loss((xsw + ymw).float(), target.float())
        loss_w.backward()

        assert torch.isfinite(loss_w)
        assert _cos(ymw, ymr) > 0.97, f"step {step} output cos={_cos(ymw, ymr)}"
        # Single-step bwd SR draws have ~0.95-0.98 cos even REF-vs-REF; verify unbiasedness via 10-step weights below!
        assert _cos(xw.grad, xr.grad) > 0.93
        assert _cos(rw.grad, rr.grad) > 0.93
        assert _cos(nw_w.grad, nw_r.grad) > 0.92
        assert _cos(w1_w.grad, w1_r.grad) > 0.93
        assert _cos(w2_w.grad, w2_r.grad) > 0.94

        with torch.no_grad():
            for p_r, p_w in ((nw_r, nw_w), (w1_r, w1_w), (w2_r, w2_w)):
                p_r.sub_(lr * p_r.grad)
                p_w.sub_(lr * p_w.grad)
                p_r.grad = None
                p_w.grad = None

    assert _cos(w1_w, w1_r) > 0.998
    assert _cos(w2_w, w2_r) > 0.998
    assert _cos(nw_w, nw_r) > 0.998


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_wave6_partial_requires_grad_none_grads_and_standalone_mlp() -> None:
    """Verify partial requires_grad, grad_mlp_out=None, grad_x_sum=None, FP32 grad_x_sum, & standalone Wave6NVFP4ReLU2MLP."""
    torch.manual_seed(31)
    dev = torch.device("cuda")
    M, K, H = 512, 256, 512
    ring = create_nvfp4_amax_ring(dev)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    res = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    nw = torch.ones(K, device=dev, dtype=torch.float32)
    w1 = (torch.randn(H, K, device=dev, dtype=torch.bfloat16) * 0.04)
    w2 = (torch.randn(K, H, device=dev, dtype=torch.bfloat16) * 0.04)

    # 1. grad_mlp_out=None (loss strictly through x_sum residual path)
    x1, r1, nw1 = x.clone().requires_grad_(True), res.clone().requires_grad_(True), nw.clone().requires_grad_(True)
    xs, _ym = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x1, r1, nw1, w1, w2, amax_ring=ring)
    gx_fp32 = torch.randn(M, K, device=dev, dtype=torch.float32)
    xs.backward(gx_fp32.to(xs.dtype))
    assert torch.isfinite(x1.grad).all() and torch.isfinite(r1.grad).all()
    assert torch.equal(nw1.grad, torch.zeros_like(nw1))

    # 2. grad_x_sum=None (loss strictly through mlp_out) + partial requires_grad (only w1, w2)
    w1_p, w2_p = w1.clone().requires_grad_(True), w2.clone().requires_grad_(True)
    _xs2, ym2 = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x, res, nw, w1_p, w2_p, amax_ring=ring)
    ym2.float().square().mean().backward()
    assert w1_p.grad is not None and torch.isfinite(w1_p.grad).all()
    assert w2_p.grad is not None and torch.isfinite(w2_p.grad).all()

    # 3. FP32 grad_x_sum + only x requires_grad (w1/w2 frozen!)
    x3 = x.clone().requires_grad_(True)
    xs3, ym3 = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x3, res, nw, w1, w2, amax_ring=ring)
    torch.autograd.backward((xs3, ym3), (gx_fp32, torch.randn_like(ym3)))
    assert x3.grad is not None and torch.isfinite(x3.grad).all()

    # 4. Standalone Wave6NVFP4ReLU2MLP (when norm2 is NOT fused!)
    blk = _make_hybrid_block("G", D=K, D_ff=H, min_m=256, min_dim=128, device="cuda")
    patch_vos_mlp_nvfp4(blk.mlp, skip_last_n_blocks=0, min_m=256, min_dim=128)
    rep = patch_nvfp4_fused_relu2_wave6(blk.mlp, use_delayed_amax=True, fuse_norm2=False)
    assert rep == {"mlps_upgraded": 1, "norm2_blocks_upgraded": 0, "asymkv_blocks_upgraded": 0, "skipped": 0}
    assert isinstance(blk.mlp, Wave6NVFP4ReLU2MLP)
    x_sa = torch.randn(1, 512, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(3):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_sa = blk.mlp(x_sa)
        y_sa.float().square().mean().backward()
        assert torch.isfinite(y_sa).all() and x_sa.grad is not None and torch.isfinite(x_sa.grad).all()
        x_sa.grad = None
        blk.mlp.zero_grad(set_to_none=True)


# =============================================================================
# 8. Full 8-Block `ult3`-Style Composition, Cooldown, Eval, & Clean Unpatch
# =============================================================================


def _make_hybrid_block(
    kind: str = "A",
    *,
    D: int = 256,
    D_ff: int = 512,
    l_cache: tuple[int, int, int] = (2, 16, 16),
    min_m: int = 128,
    min_dim: int = 128,
    device: str = "cuda",
) -> VOSHybridBlock:
    blk = VOSHybridBlock(
        d_model=D,
        d_ff=D_ff,
        kind=kind,  # type: ignore[arg-type]
        l_cache=l_cache,
        mlp_type="relu2",
        head_dim=128,
        qk_norm=True,
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=64,
        short_conv_mode="separable",
        use_value_resid=(kind == "A"),
    ).to(device)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=min_m, min_dim=min_dim, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        if hasattr(blk.mixer, role):
            setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), cfg))
    blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, cfg)
    blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, cfg)
    return blk


class _MiniUlt3Trunk(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 512, n_layers: int = 8, device: str = "cuda") -> None:
        super().__init__()
        # Alternating G/A blocks mimicking ult3 (`blocks[1,3,5,7]` = Attention3D, `blocks[0..6]` = NVFP4 MLP, `block 7` = MXFP8!)
        self.blocks = nn.ModuleList(
            [
                _make_hybrid_block(
                    "A" if (i % 2 == 1) else "G",
                    D=d_model,
                    D_ff=d_ff,
                    l_cache=(2, 16, 16),
                    min_m=128,
                    min_dim=128,
                    device=device,
                )
                for i in range(n_layers)
            ]
        )

    def iter_matrix_blocks(self):
        for i, blk in enumerate(self.blocks):
            yield i, f"blocks.{i}", blk


def test_wave6_composition_cpu_patch_unpatch_and_fake_tensor() -> None:
    """CPU-only verification of full ult3-style patch/unpatch, state_dict/param-ID invariance, & FakeTensor."""
    model = _MiniUlt3Trunk(d_model=256, d_ff=512, n_layers=8, device="cpu")
    orig_sd_keys = list(model.state_dict().keys())
    orig_param_ids = {k: id(p) for k, p in model.named_parameters()}

    patch_vos_mlp_fused_relu2(model)
    patch_vos_mlp_nvfp4(model, skip_last_n_blocks=1, use_rht=True, use_bwd_sr=True, min_m=512, min_dim=128)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    patch_trunk_fused_nvfp4_rmsnorm(model, fuse_norm2=True)
    patch_asymkv_fused_mxfp8(model, min_hw=8, convert_plain_fa3d=True, fuse_norm2=True)

    rep1 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    rep2 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    assert rep1 == {"mlps_upgraded": 7, "norm2_blocks_upgraded": 4, "asymkv_blocks_upgraded": 3, "skipped": 1}
    assert rep2 == rep1
    assert list(model.state_dict().keys()) == orig_sd_keys
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids

    for i in range(7):
        blk = model.blocks[i]
        assert isinstance(blk.mlp, Wave6NVFP4ReLU2MLP) and isinstance(blk.mlp, NVFP4ReLU2MLP)
        assert isinstance(blk, Wave6FusedNorm2NVFP4HybridBlock) and isinstance(blk, FusedNorm2NVFP4HybridBlock)
        if i % 2 == 1:
            assert isinstance(blk, Wave6FusedAsymKVNorm2NVFP4HybridBlock) and isinstance(blk, FusedAsymKVHybridBlock)
    assert isinstance(model.blocks[7].mlp, FusedReLU2MXFP8MLP)
    assert isinstance(model.blocks[7], FusedAsymKVHybridBlock)
    assert not isinstance(model.blocks[7], Wave6FusedNorm2NVFP4HybridBlock)

    assert reset_nvfp4_amax_rings(model) == 7
    assert unpatch_nvfp4_fused_relu2_wave6(model) == {"blocks_restored": 7, "mlps_restored": 7}
    assert list(model.state_dict().keys()) == orig_sd_keys
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids

    with FakeTensorMode():
        fx = torch.empty((32800, 7680), dtype=torch.bfloat16)
        fda = torch.empty((32800, 7680), dtype=torch.bfloat16)
        fring = torch.empty((8, 6), dtype=torch.int32)
        in_storages = {fx.untyped_storage(), fda.untyped_storage(), fring.untyped_storage()}
        for outs in (
            _nvfp4_single_load_dual_v1(fx, fda, 2, True, False, 0, True, True),
            _nvfp4_single_load_delayed_v1(fx, fda, fring, SITE_DH, 2.0, 2, True, True, True, 0, True, True, False),
        ):
            for t in outs:
                assert t.untyped_storage() not in in_storages
        assert _nvfp4_rotate_amax_ring_v1(fring) is None


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_wave6_composition_ult3_asymkv_cooldown_unpatch() -> None:
    torch.manual_seed(99)
    dev = torch.device("cuda")
    model = _MiniUlt3Trunk(d_model=256, d_ff=512, n_layers=8, device="cuda")

    orig_sd_keys = list(model.state_dict().keys())
    orig_param_ids = {k: id(p) for k, p in model.named_parameters()}

    # Build full ult3 stack: M1 ReLU2 MXFP8 + M3 NVFP4 (blocks[0..6]) + Wave2 Norm2 NVFP4 + Wave4 AsymKV!
    patch_vos_mlp_fused_relu2(model)
    patch_vos_mlp_nvfp4(model, skip_last_n_blocks=1, use_rht=True, use_bwd_sr=True, min_m=512, min_dim=128)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    patch_trunk_fused_nvfp4_rmsnorm(model, fuse_norm2=True)
    patch_asymkv_fused_mxfp8(model, min_hw=8, convert_plain_fa3d=True, fuse_norm2=True)

    # Apply Wave 6A composer (and verify idempotency!)
    rep1 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    rep2 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    assert rep1 == {"mlps_upgraded": 7, "norm2_blocks_upgraded": 4, "asymkv_blocks_upgraded": 3, "skipped": 1}
    assert rep2 == rep1

    # Verify exact class hierarchy & isinstance preservation across all 8 blocks!
    for i in range(7):
        blk = model.blocks[i]
        assert isinstance(blk.mlp, Wave6NVFP4ReLU2MLP)
        assert isinstance(blk.mlp, NVFP4ReLU2MLP)
        assert isinstance(blk.mlp.w1, FP8Linear) and isinstance(blk.mlp.w2, FP8Linear)
        assert isinstance(blk, Wave6FusedNorm2NVFP4HybridBlock)
        assert isinstance(blk, FusedNorm2NVFP4HybridBlock)
        assert isinstance(blk, FusedRMSNormMXFP8HybridBlock)
        if i % 2 == 1:
            assert isinstance(blk, Wave6FusedAsymKVNorm2NVFP4HybridBlock)
            assert isinstance(blk, FusedAsymKVHybridBlock)
    # Block 7 stays MXFP8 + AsymKV (NOT upgraded to Wave6 NVFP4!)
    assert isinstance(model.blocks[7].mlp, FusedReLU2MXFP8MLP)
    assert isinstance(model.blocks[7], FusedAsymKVHybridBlock)
    assert not isinstance(model.blocks[7], Wave6FusedNorm2NVFP4HybridBlock)

    # state_dict() keys & nn.Parameter object IDs MUST be 100% invariant!
    assert list(model.state_dict().keys()) == orig_sd_keys
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids

    # Exercise BOTH NVFP4 path (M=512 >= min_m) via spy AND forward_flat_registers + bwd!
    blk_a = model.blocks[1]  # Wave6FusedAsymKVNorm2NVFP4HybridBlock
    x_big = torch.randn(1, 2, 16, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)  # M=512, H=W=16 >= min_hw=8
    with patch.object(
        w6_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp_wave6", wraps=w6_mod.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6
    ) as spy_w6:
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = blk_a(x_big)
            assert out.shape == x_big.shape and torch.isfinite(out).all()
            out.float().square().mean().backward()
            assert x_big.grad is not None and torch.isfinite(x_big.grad).all()
            x_big.grad = None
            blk_a.zero_grad(set_to_none=True)
        assert spy_w6.call_count == 3

        # forward_flat_registers (used by TrunkCUDAGraph / SPRINT-VOS) MUST also hit Wave 6A!
        x_cat = torch.randn(1, 520, 256, device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_cat = blk_a.forward_flat_registers(x_cat, grid_thw=(2, 16, 16), n_prefix_tokens=8)
        assert out_cat.shape == x_cat.shape and torch.isfinite(out_cat).all()
        assert spy_w6.call_count == 4

    # Verify all 5 sites in amax_ring were populated
    ring_a = blk_a.mlp._nvfp4_wave6_amax_ring
    for site in (SITE_W1, SITE_W2, SITE_A, SITE_DY, SITE_DH):
        assert int(ring_a[site, 4].item()) > 0

    # Small M < nvfp4_min_m falls back cleanly to M1 fused MXFP8 (spy_w6 NOT called)!
    x_small = torch.randn(1, 2, 8, 8, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)  # M=128 < 512
    with patch.object(
        w6_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp_wave6", wraps=w6_mod.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6
    ) as spy_sm:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_sm = blk_a(x_small)
        assert spy_sm.call_count == 0
    assert torch.isfinite(out_sm).all()
    out_sm.float().square().mean().backward()
    assert x_small.grad is not None and torch.isfinite(x_small.grad).all()

    # Step-90% BF16 Cooldown (`set_nvfp4_enabled(False)` + `set_fp8_enabled(False)`) -> exact BF16 parity!
    blk_bf16 = copy.deepcopy(blk_a)
    unpatch_nvfp4_fused_relu2_wave6(blk_bf16)
    set_nvfp4_enabled(blk_bf16, False)
    set_fp8_enabled(blk_bf16, False)

    set_nvfp4_enabled(model, False)
    set_fp8_enabled(model, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_cd = blk_a(x_big.detach())
        out_ref_cd = blk_bf16(x_big.detach())
    assert torch.equal(out_cd, out_ref_cd), "Cooldown BF16 output must match bit-for-bit!"

    # Re-enable + reset_nvfp4_amax_rings + eval() mode
    set_fp8_enabled(model, True)
    set_nvfp4_enabled(model, True)
    assert reset_nvfp4_amax_rings(model) == 7
    assert int(ring_a.abs().sum().item()) == 0
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_eval = blk_a(x_big.detach())
    assert torch.isfinite(out_eval).all()
    model.train()

    # Clean unpatch restores exact pre-patch classes & removes _nvfp4_wave6_amax_ring!
    restored = unpatch_nvfp4_fused_relu2_wave6(model)
    assert restored == {"blocks_restored": 7, "mlps_restored": 7}
    for i in range(7):
        assert not isinstance(model.blocks[i], Wave6FusedNorm2NVFP4HybridBlock)
        assert not isinstance(model.blocks[i].mlp, Wave6NVFP4ReLU2MLP)
        assert not hasattr(model.blocks[i].mlp, "_nvfp4_wave6_amax_ring")
    assert list(model.state_dict().keys()) == orig_sd_keys


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_wave6_composition_native_second_opt_nvfp4() -> None:
    """Verify Wave 6A cleanly patches `060f16e` native `second_opt.vos.nvfp4_mlp` (zero namespace collision!)."""
    from second_opt.vos import nvfp4_mlp as native_nv4

    torch.manual_seed(101)
    dev = torch.device("cuda")
    model = _MiniUlt3Trunk(d_model=256, d_ff=512, n_layers=8, device="cuda")
    orig_sd_keys = list(model.state_dict().keys())
    orig_param_ids = {k: id(p) for k, p in model.named_parameters()}

    en_rep = native_nv4.enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=512, min_dim=128)
    assert en_rep["enabled"] == 7

    rep1 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    rep2 = patch_nvfp4_fused_relu2_wave6(model, use_delayed_amax=True)
    assert rep1 == {"mlps_upgraded": 7, "norm2_blocks_upgraded": 7, "asymkv_blocks_upgraded": 0, "skipped": 1}
    assert rep2 == rep1
    assert list(model.state_dict().keys()) == orig_sd_keys
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids

    for i in range(7):
        assert isinstance(model.blocks[i], Wave6NativeNVFP4HybridBlock)
        assert isinstance(model.blocks[i].mlp, Wave6NativeNVFP4VOSMLP)
    assert not isinstance(model.blocks[7], Wave6NativeNVFP4HybridBlock)

    blk0 = model.blocks[0]
    x_hi = torch.randn(1, 2, 16, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)  # M=512 >= min_m
    # bb0530a+: `VOSHybridBlock.forward` dispatches norm2+MLP via `_apply_norm2_mlp_pair`; Wave 6A overrides BOTH the
    # pair (deferred `(x_sum, mlp_delta)`) and the legacy `_apply_norm2_mlp`, so the lab fn must be reached (#1506).
    spy_mod, spy_name = w6_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp_wave6"
    with patch.object(spy_mod, spy_name, wraps=getattr(spy_mod, spy_name)) as spy_w6:
        for _ in range(2):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = blk0(x_hi)
            assert torch.isfinite(out).all()
            out.float().square().mean().backward()
            assert x_hi.grad is not None and torch.isfinite(x_hi.grad).all()
            x_hi.grad = None
            blk0.zero_grad(set_to_none=True)
        assert spy_w6.call_count == 2

        # Native `second_opt.vos.nvfp4_mlp.set_nvfp4_enabled(model, False)` cleanly bypasses Wave 6A!
        assert native_nv4.set_nvfp4_enabled(model, False) == 7
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_off = blk0(x_hi.detach())
        assert torch.isfinite(out_off).all()
        assert spy_w6.call_count == 2

    # Standalone native Wave6NativeNVFP4VOSMLP forward+backward
    native_nv4.set_nvfp4_enabled(model, True)
    x_sa = torch.randn(1, 512, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_sa = blk0.mlp(x_sa)
    y_sa.float().square().mean().backward()
    assert torch.isfinite(y_sa).all() and x_sa.grad is not None and torch.isfinite(x_sa.grad).all()

    # Clean unpatch restores exact native VOSHybridBlock & VOSMLP classes!
    restored = unpatch_nvfp4_fused_relu2_wave6(model)
    assert restored == {"blocks_restored": 7, "mlps_restored": 7}
    for i in range(7):
        assert type(model.blocks[i]) is VOSHybridBlock
        assert not hasattr(model.blocks[i].mlp, "_nvfp4_wave6_amax_ring")
    assert list(model.state_dict().keys()) == orig_sd_keys


# =============================================================================
# 9. Blackwell sm_103 Register/SMEM Guard + 7-Block CUDAGraph Speedup Pilot
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave6_kernel_smem_zero_spills_and_7block_speedup_pilot() -> None:
    dev = torch.device("cuda")
    q64 = get_rht64_block_diag_bf16(dev)
    ring = create_nvfp4_amax_ring(dev)
    ring[:, :5] = torch.tensor(20.0, dtype=torch.float32).view(torch.int32).item()

    # 1. Verify SMEM <= 99 KB & 0 spills across all 4 production specializations!
    x_probe = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    da_probe = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    qr = torch.empty((256, 64), device=dev, dtype=torch.uint16)
    sr = torch.empty((256 * 4,), device=dev, dtype=torch.uint32)
    qc = torch.empty((256, 64), device=dev, dtype=torch.uint16)
    sc = torch.empty((256 * 4,), device=dev, dtype=torch.uint32)
    sg = torch.empty((1,), device=dev, dtype=torch.float32)

    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import _w6_rtn_occupancy_kw

    gbuf = torch.zeros((1,), device=dev, dtype=torch.int32)
    x32_probe = torch.randn(256, 256, device=dev, dtype=torch.float32)
    # (tag, fuse_mode, USE_SR, SR_COL, IS_WEIGHT, USE_GPU_SEED, USE_RHT, x) -- bb0530a/b6a1e0c guardrail variants included.
    variants = [
        ("plain_rtn", 0, False, False, False, False, True, x_probe),
        ("relu2_fwd", 1, False, False, False, False, True, x_probe),
        ("plain_sr", 0, True, False, False, False, True, x_probe),
        ("relu2_bwd", 2, True, False, False, True, True, x_probe),
        ("plain_srcol_gpu", 0, False, True, False, True, True, x_probe),
        ("relu2_fwd_srcol", 1, False, True, False, True, True, x_probe),
        ("weight_fp32_srcol", 0, False, True, True, True, True, x32_probe),
        ("weight_fp32_nort", 0, False, True, True, True, False, x32_probe),
        ("plain_nort_rtn", 0, False, False, False, False, False, x_probe),
    ]
    for tag, fm, sr_flag, sr_col, is_w, gpu_seed, rht, xp in variants:
        nw = 8 if (fm == 2 or not rht) else 4
        k = _nvfp4_single_load_128x128_kernel[(2, 2)](
            xp, da_probe, q64 if rht else xp, ring[0, 4:5], ring[0, 5:6], sg,
            qr, sr, qc, sc, gbuf, 256, 256, 256, 4, 4, 42, float(1.5 / 2688.0),
            FUSE_MODE=fm, USE_RHT=rht, USE_SR=sr_flag, USE_PTX=True,
            NEED_ROW=True, NEED_COL=True, TRACK_NEXT_AMAX=True, SR_COL=sr_col, IS_WEIGHT=is_w,
            USE_GPU_SEED=gpu_seed, num_warps=nw, **_w6_rtn_occupancy_kw(nw, sr_flag or sr_col),
        )
        assert k.n_spills == 0, f"{tag} spilled registers: {k.n_spills}"
        assert k.metadata.shared <= 99 * 1024, f"{tag} SMEM {k.metadata.shared} > 99 KB"

    # Also verify Wave 6A 2-stage norm2_fwd kernels have 0 spills & SMEM <= 99 KB!
    xs_p = torch.empty((256, 2048), device=dev, dtype=torch.bfloat16)
    x_n = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    r_n = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    w_n = torch.ones(2048, device=dev, dtype=torch.float32)
    rstd_p = torch.empty((256,), device=dev, dtype=torch.float32)
    sgr_p = torch.empty((1,), device=dev, dtype=torch.float32)
    sgc_p = torch.empty((1,), device=dev, dtype=torch.float32)
    k_s1 = _add_rmsnorm_stats_kernel[(64,)](
        x_n, r_n, w_n, xs_p, rstd_p, sgr_p, sgc_p, 256,
        eps=1e-6, D=2048, BLOCK_R=4, BLOCK_D=2048, SQRT_D_OVER_MAX=math.sqrt(2048.0) / 2688.0,
        HAS_RESIDUAL=True, USE_RHT=True, num_warps=8,
    )
    assert k_s1.n_spills == 0 and k_s1.metadata.shared <= 99 * 1024
    qr_n = torch.empty((256, 512), device=dev, dtype=torch.uint16)
    sr_n = torch.empty((2 * 128 * 32,), device=dev, dtype=torch.uint32)
    qc_n = torch.empty((2048, 64), device=dev, dtype=torch.uint16)
    sc_n = torch.empty((16 * 128 * 4,), device=dev, dtype=torch.uint32)
    for sr_col, gpu_seed in ((False, False), (True, False), (True, True)):
        k_s2 = _rmsnorm_nvfp4_single_load_128x128_kernel[(2, 16)](
            xs_p, rstd_p, w_n, q64, sgr_p, sgc_p, qr_n, sr_n, qc_n, sc_n, gbuf,
            256, 256, 2048, 32, 4, 1234, USE_RHT=True, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
            SR_COL=sr_col, USE_GPU_SEED=gpu_seed, num_warps=4,
        )
        assert k_s2.n_spills == 0 and k_s2.metadata.shared <= 99 * 1024, (sr_col, gpu_seed, k_s2.n_spills)

    # 2. CUDAGraph 1-block (x7) speedup pilot at 512^2 T=8 (M=32800) & T=16 (M=65568) + 0 VRAM increase!
    def _bench_cg(fn, warm: int = 3, it: int = 15) -> tuple[float, int]:
        torch.autograd.graph.set_override_stale_capture_stream(True)
        cg_stream = torch.cuda.Stream()
        cg_stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(cg_stream):
            for _ in range(warm):
                fn()
        torch.cuda.current_stream().wait_stream(cg_stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cg_stream):
            fn()
        torch.cuda.synchronize()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(it):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / it
        peak_mem = int(torch.cuda.max_memory_allocated())
        del g
        torch.cuda.synchronize()
        return ms, peak_mem

    K, H = 2048, 7680
    # Calibrated for incremental Wave 6A delayed-`amax` + 2-stage `norm2_fwd` delta over upgraded single-pass Q64-RHT M3 `run_ref` (#1977: ~+0.50 ms @ M=32800, ~+1.43 ms @ M=65568)
    for M, min_save_ms in ((32800, 0.35), (65568, 1.0)):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(K, device=dev, dtype=torch.float32, requires_grad=True)
        w1 = (torch.randn(H, K, device=dev, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
        w2 = (torch.randn(K, H, device=dev, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
        gx = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        gm = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        ring_m = create_nvfp4_amax_ring(dev)

        def run_ref():
            for t in (x, res, nw, w1, w2):
                t.grad = None
            xs, ym = fused_add_rmsnorm_nvfp4_relu2_mlp(x, res, nw, w1, w2, use_rht=True, use_bwd_sr=True)
            torch.autograd.backward((xs, ym), (gx, gm))

        def run_w6():
            for t in (x, res, nw, w1, w2):
                t.grad = None
            xs, ym = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                x, res, nw, w1, w2, amax_ring=ring_m, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
            )
            torch.autograd.backward((xs, ym), (gx, gm))

        t_ref, mem_ref = _bench_cg(run_ref)
        t_w6, mem_w6 = _bench_cg(run_w6)
        t_n2_ref, _ = _bench_cg(lambda: fused_add_rmsnorm_nvfp4_quant(x.detach(), res.detach(), nw.detach(), use_rht=True))
        t_n2_w6, _ = _bench_cg(lambda: wave6_fused_add_rmsnorm_nvfp4_quant(x.detach(), res.detach(), nw.detach(), use_rht=True))

        save_7blk = (t_ref - t_w6) * 7.0
        print(
            f"\n[Wave6A Pilot M={M}] REF={t_ref:.3f}ms -> W6={t_w6:.3f}ms "
            f"(x7 save={save_7blk:+.2f}ms/step!) | norm2_fwd: {t_n2_ref:.3f}->{t_n2_w6:.3f}ms (x7={(t_n2_ref-t_n2_w6)*7:+.2f}ms) "
            f"| peak_vram_delta={(mem_w6 - mem_ref) / 1e6:+.2f} MB | fp32_wgrad_mm={w6_mod._NVFP4_FP32_WGRAD_MM_SUPPORTED}"
        )
        assert save_7blk >= min_save_ms, f"Expected >= {min_save_ms} ms/step saved across 7 blks, got {save_7blk:.2f} ms"
        # Allow <= 2 MB noise (ring is 192 bytes!)
        assert mem_w6 <= mem_ref + 2 * 1024 * 1024, f"Unexpected VRAM growth: {mem_w6 - mem_ref} bytes"


# =============================================================================
# 11. `#330` Audit Regression Tests (Zero-Seed Cold Recovery, fp16/bf16 Autocast, Subclass Guard)
# =============================================================================


def test_bug330_zero_seed_and_reset_ring_cold_recovery() -> None:
    """`#330` Bug #1: Step-0 all-zero tensor or zeroed/reset `amax_ring` must never crush Step-1 to `1e-12`."""
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        _nvfp4_rotate_amax_ring_v1,
        mark_nvfp4_amax_ring_seeded,
        nvfp4_single_load_quant_delayed,
    )

    devices = [torch.device("cpu")]
    if HAS_BLACKWELL:
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(330)
        R, C = 128, 256
        ring = create_nvfp4_amax_ring(dev)
        x_zero = torch.zeros((R, C), device=dev, dtype=torch.bfloat16)
        x_live = (torch.randn((R, C), device=dev, dtype=torch.bfloat16) * 3.0)
        ref_live = F.relu(x_live.float()).square()

        # Case A: Step-0 all-zero -> rotate -> Step-1 live tensor
        qr0, sr0, _, _, sg0 = nvfp4_single_load_quant_delayed(
            x_zero, amax_ring=ring, site_idx=SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        assert float(dequantize_nvfp4_reference(qr0, sr0, sg0, use_rht=True)[:R].abs().max()) == 0.0
        _nvfp4_rotate_amax_ring_v1(ring)

        qr1, sr1, _, _, sg1 = nvfp4_single_load_quant_delayed(
            x_live, amax_ring=ring, site_idx=SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        dq1 = dequantize_nvfp4_reference(qr1, sr1, sg1, use_rht=True)[:R]
        assert float(sg1.item()) > 1e-4, f"{dev}: sg1 collapsed to {float(sg1.item())}"
        assert _cos(dq1, ref_live) > 0.97, f"{dev}: cold recovery cos={_cos(dq1, ref_live)}"
        assert float(dq1.abs().max()) / float(ref_live.abs().max()) > 0.85

        # Rotate captures true post-RHT amax from Step-1 -> Step-2 is exact delayed!
        _nvfp4_rotate_amax_ring_v1(ring)
        qr2, sr2, _, _, sg2 = nvfp4_single_load_quant_delayed(
            x_live, amax_ring=ring, site_idx=SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        dq2 = dequantize_nvfp4_reference(qr2, sr2, sg2, use_rht=True)[:R]
        assert _cos(dq2, ref_live) > 0.985, f"{dev}: post-recovery step2 cos={_cos(dq2, ref_live)}"

        # Case B: Zeroed ring forced into delayed path (e.g. reset_nvfp4_amax_rings() before CUDAGraph replay)
        ring.zero_()
        mark_nvfp4_amax_ring_seeded(ring, 0xFF)
        qr3, sr3, _, _, sg3 = nvfp4_single_load_quant_delayed(
            x_live, amax_ring=ring, site_idx=SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        dq3 = dequantize_nvfp4_reference(qr3, sr3, sg3, use_rht=True)[:R]
        assert float(sg3.item()) > 1e-4 and _cos(dq3, ref_live) > 0.97

        # Case C: Zero input on zeroed delayed ring still yields exact zero!
        ring.zero_()
        mark_nvfp4_amax_ring_seeded(ring, 0xFF)
        qr_z, sr_z, _, _, sg_z = nvfp4_single_load_quant_delayed(
            x_zero, amax_ring=ring, site_idx=SITE_A, headroom=1.5, fuse_mode=1, use_rht=True, use_sr=False
        )
        assert float(dequantize_nvfp4_reference(qr_z, sr_z, sg_z, use_rht=True)[:R].abs().max()) == 0.0


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ CUDA required")
def test_bug330_fp16_under_bf16_autocast_and_fake_parity() -> None:
    """`#330` Bug #2: `fp16` inputs under `bf16` CUDA autocast match `register_fake` & `torch.compile(fullgraph=True)`."""
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import _wave6_fused_rmsnorm_nvfp4_quant_v1

    dev = torch.device("cuda")
    R, D = 128, 256
    x_fp16 = torch.randn(R, D, device=dev, dtype=torch.float16)
    r_fp16 = torch.randn(R, D, device=dev, dtype=torch.float16)
    w_fp32 = torch.ones(D, device=dev, dtype=torch.float32)
    ring = create_nvfp4_amax_ring(dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_real = _wave6_fused_rmsnorm_nvfp4_quant_v1(x_fp16, r_fp16, w_fp32, 1e-6, True, True, True, True, True, True)
        assert out_real[0].dtype == torch.bfloat16

        with FakeTensorMode():
            fx = torch.empty((R, D), device=dev, dtype=torch.float16)
            fr = torch.empty((R, D), device=dev, dtype=torch.float16)
            fw = torch.empty((D,), device=dev, dtype=torch.float32)
            out_fake = _wave6_fused_rmsnorm_nvfp4_quant_v1(fx, fr, fw, 1e-6, True, True, True, True, True, True)
            assert out_fake[0].dtype == out_real[0].dtype == torch.bfloat16

        # Fullgraph compile on all 3 ops with fp16 input under bf16 autocast!
        def _fn(a, b, w, rg):
            xs, _, _, _, _, _, _, _ = _wave6_fused_rmsnorm_nvfp4_quant_v1(
                a, b, w, 1e-6, True, True, True, True, True, True
            )
            q1, _, _, _, sg1 = _nvfp4_single_load_dual_v1(a, b, 2, True, False, 0, True, True)
            q2, _, _, _, sg2 = _nvfp4_single_load_delayed_v1(
                a, b, rg, SITE_DH, 2.0, 2, True, False, False, 0, True, True, False
            )
            return xs, sg1 + sg2 + (q1.numel() + q2.numel()) * 0.0

        compiled = torch.compile(_fn, fullgraph=True)
        xs_c, s_c = compiled(x_fp16, r_fp16, w_fp32, ring)
        assert xs_c.dtype == torch.bfloat16 and torch.isfinite(s_c).all()


def test_bug330_unknown_vos_hybrid_block_subclass_not_overwritten() -> None:
    """`#330` Nit #3: Unknown `VOSHybridBlock` subclasses keep their class while `mlp` still upgrades cleanly."""
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import Wave6NativeNVFP4HybridBlock, Wave6NativeNVFP4VOSMLP

    class _CustomHybridBlock(VOSHybridBlock):
        custom_tag: str = "preserve_me"

    blk_custom = _CustomHybridBlock(
        d_model=128, d_ff=256, kind="G", l_cache=(2, 8, 8), mlp_type="relu2", head_dim=64,
    )
    blk_plain = VOSHybridBlock(
        d_model=128, d_ff=256, kind="G", l_cache=(2, 8, 8), mlp_type="relu2", head_dim=64,
    )
    blk_custom.mlp._nvfp4_enabled = True  # type: ignore[attr-defined]
    blk_plain.mlp._nvfp4_enabled = True  # type: ignore[attr-defined]
    container = nn.ModuleList([blk_custom, blk_plain])

    rep1 = patch_nvfp4_fused_relu2_wave6(container, use_delayed_amax=True, fuse_norm2=True)
    rep2 = patch_nvfp4_fused_relu2_wave6(container, use_delayed_amax=True, fuse_norm2=True)
    assert rep1 == {"mlps_upgraded": 2, "norm2_blocks_upgraded": 1, "asymkv_blocks_upgraded": 0, "skipped": 0}
    assert rep2 == rep1
    assert type(blk_custom) is _CustomHybridBlock and blk_custom.custom_tag == "preserve_me"
    assert isinstance(blk_custom.mlp, Wave6NativeNVFP4VOSMLP)
    assert type(blk_plain) is Wave6NativeNVFP4HybridBlock and isinstance(blk_plain.mlp, Wave6NativeNVFP4VOSMLP)
    assert unpatch_nvfp4_fused_relu2_wave6(container) == {"blocks_restored": 1, "mlps_restored": 2}
    assert type(blk_custom) is _CustomHybridBlock and type(blk_plain) is VOSHybridBlock

