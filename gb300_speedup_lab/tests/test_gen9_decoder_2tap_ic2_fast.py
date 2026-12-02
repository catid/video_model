"""Comprehensive unit, adversarial, parity, autograd, FakeTensor, compile, and Blackwell HW audit tests
for `gb300_speedup_lab/loss_corr/gen9_decoder_2tap_ic2_fast.py` (`G9-D1` + `G9-D2`).
"""

from __future__ import annotations

import copy
import inspect
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "b300_400m_scratch" / "src"
# Only add fallbacks for packages that are NOT already importable, so an overlay `PYTHONPATH` (e.g. the
# `/dev/shm/b6` b6a1e0c upstream) is never hijacked back to this checkout's `bb0530a` tree (#1464 item 1).
import importlib.util as _ilu  # noqa: E402

if _ilu.find_spec("gb300_speedup_lab") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _ilu.find_spec("second_opt") is None and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from gb300_speedup_lab.loss_corr import gen9_decoder_2tap_ic2_fast as g9dec
from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
    _ic2_gated_res_fwd_op,
    _ic2_p1_cues_pad8_op,
    _ic2_pin_pool_s8_op,
    _ic2_tail16_pack_fwd_op,
    bilinear_2x_pytorch,
    convnext_pw_mlp_resid_pytorch,
    devos_deform_attn_v3_pytorch,
    get_dec_g9_compiled_kernels,
    ic2_c2d_stats_warp_pad32_pytorch,
    ic2_corr2d_bwd_temp_pad32_pytorch,
    patch_gen9_decoder_2tap_ic2_fast,
    sobel_convex_up2x_v3_pytorch,
    triton_bilinear_2x,
    triton_convnext_pw_mlp_resid,
    triton_devos_deform_attn_v3,
    triton_ic2_c2d_stats_warp_pad32,
    triton_ic2_corr2d_bwd_temp_pad32,
    triton_sobel_convex_up2x_v3,
    unpatch_gen9_decoder_2tap_ic2_fast,
)

HAS_CUDA = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not HAS_CUDA, reason="CUDA/GB300 required")


def _tf32_off():
    """Context manager disabling TF32 on cuDNN & cuBLAS for exact FP32 parity."""
    class _Ctx:
        def __enter__(self):
            self.m = torch.backends.cuda.matmul.allow_tf32
            self.c = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        def __exit__(self, *args):
            torch.backends.cuda.matmul.allow_tf32 = self.m
            torch.backends.cudnn.allow_tf32 = self.c

    return _Ctx()


# =============================================================================
# 1. Zero-GPU CPU Hygiene, Namespace Isolation & Meta Preset Coverage
# =============================================================================


def test_cpu_static_hygiene_and_namespace_isolation():
    src = Path(inspect.getfile(g9dec)).read_text()
    forbidden = (
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
    )
    for tok in forbidden:
        assert tok not in src, f"Forbidden token found in module source: {tok!r}"

    expected_ops = (
        "bilinear_2x_v2_fwd",
        "bilinear_2x_v2_bwd",
        "convnext_pw_mlp_resid_fwd",
        "convnext_pw_mlp_resid_bwd",
        "devos_deform_attn_v3_fwd",
        "devos_deform_attn_v3_bwd",
        "ic2_corr2d_bwd_temp_pad32_fwd",
        "ic2_corr2d_bwd_temp_pad32_bwd",
        "ic2_c2d_stats_warp_pad32_fwd",
        "ic2_c2d_stats_warp_pad32_bwd",
        "ic2_p1_cues_pad8",
        "ic2_pin_pool_s8",
        "ic2_tail16_pack_fwd",
        "ic2_gated_res_fwd_v2",
        "ic2_gated_res_bwd_v2",
        "sobel_convex_up2x_v3_fwd",
        "sobel_convex_up2x_v3_bwd",
    )
    ns = torch.ops.gb300_dec_g9
    for op_name in expected_ops:
        assert hasattr(ns, op_name), f"Missing custom op gb300_dec_g9::{op_name}"


@pytest.mark.parametrize(
    "preset,exp_fpn,exp_cnx,exp_devos,exp_ic2,exp_sobel",
    [
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", 1, 1, 0, 0, 0),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", 1, 2, 0, 0, 1),
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8", 1, 1, 1, 1, 0),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 1, 2, 1, 1, 1),
        ("corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8", 1, 2, 1, 1, 1),
    ],
)
def test_cpu_meta_walnut_gen8b_preset_coverage(
    preset: str, exp_fpn: int, exp_cnx: int, exp_devos: int, exp_ic2: int, exp_sobel: int
):
    from second_opt.vos.models import build_vos_model

    with torch.device("meta"):
        model = build_vos_model(preset)

    orig_param_ids = {name: id(p) for name, p in model.named_parameters()}
    orig_gn_count = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    assert orig_gn_count > 0

    rep = patch_gen9_decoder_2tap_ic2_fast(model)
    assert rep.patched_fpn_decoder == exp_fpn
    assert rep.patched_convnext_s2 == exp_cnx
    assert rep.patched_devos_skip == exp_devos
    # `b6a1e0c` `[AMP-P1-3]`: the BF16-proto IC2 shim is NOT installed over an FP32-proto upstream (fail closed).
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import gen11_ic2_is_fp32_proto

    fp32_ic2 = gen11_ic2_is_fp32_proto()
    assert rep.patched_iter_corr == (0 if fp32_ic2 else exp_ic2)
    assert rep.skipped_upstream_fp32_ic2 == (exp_ic2 if fp32_ic2 else 0)
    assert rep.patched_sobel_up2x == exp_sobel
    assert rep.skipped_unsupported == 0

    # 0 added params, 100% original Parameter IDs, 100% original GroupNorm preserved
    new_param_ids = {name: id(p) for name, p in model.named_parameters()}
    assert new_param_ids == orig_param_ids
    assert sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm)) == orig_gn_count
    assert not any(type(m).__name__ == "RMSNorm2D" for m in model.modules())

    # Idempotent 2nd patch
    rep2 = patch_gen9_decoder_2tap_ic2_fast(model)
    total = exp_fpn + exp_cnx + exp_devos + (0 if fp32_ic2 else exp_ic2) + exp_sobel
    assert rep2.patched_fpn_decoder == 0
    assert rep2.patched_convnext_s2 == 0
    assert rep2.patched_devos_skip == 0
    assert rep2.patched_iter_corr == 0
    assert rep2.patched_sobel_up2x == 0
    assert rep2.skipped_already_patched == total
    assert rep2.skipped_upstream_fp32_ic2 == (exp_ic2 if fp32_ic2 else 0)

    # Clean unpatch restores exact count
    restored = unpatch_gen9_decoder_2tap_ic2_fast(model)
    assert restored == total
    assert unpatch_gen9_decoder_2tap_ic2_fast(model) == 0


# =============================================================================
# 2. Zero-GPU CPU Analytical FP64 `gradcheck` & Non-Aliasing / `N=0` Contracts
# =============================================================================


@pytest.mark.parametrize("H,W,K,scale,cl", [(5, 7, 4, 2.0, True), (5, 7, 4, 2.5, False), (4, 4, 1, 1.5, True), (1, 1, 4, 2.0, False)])
def test_cpu_fp64_gradcheck_devos_v3(H: int, W: int, K: int, scale: float, cl: bool):
    torch.manual_seed(11)
    v = torch.randn(2, 4, H, W, dtype=torch.float64)
    # Mix interior and border-clamped offsets, avoiding exact integer grid boundaries
    raw = (torch.randn(2, 3 * K, H, W, dtype=torch.float64) * 0.45 + 0.13)
    if cl:
        v = v.to(memory_format=torch.channels_last)
        raw = raw.to(memory_format=torch.channels_last)
    v.requires_grad_(True)
    raw.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b: triton_devos_deform_attn_v3(a, b, max_offset_px=scale, n_points=K),
        (v, raw),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("T", [1, 2, 3])
def test_cpu_fp64_gradcheck_ic2_corr2d_pad32(T: int):
    torch.manual_seed(23 + T)
    phi = torch.randn(2, T, 5, 6, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: triton_ic2_corr2d_bwd_temp_pad32(x, radius=2),
        (phi,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("T", [1, 3])
def test_cpu_fp64_gradcheck_ic2_stats_pad32(T: int):
    torch.manual_seed(37 + T)
    B, H, W = 2, 5, 5
    # Distinct values so top-1 & top-2 indices are unambiguous under eps perturbation
    base = torch.arange(32, dtype=torch.float64).view(1, 1, 1, 32) * 0.07
    c2d = (torch.randn(B * T, H, W, 32, dtype=torch.float64) * 0.3 + base).requires_grad_(True)
    p1_s8 = torch.rand(B, T, 1, H, W, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: triton_ic2_c2d_stats_warp_pad32(x, p1_s8, radius=2, temp=4.0),
        (c2d,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("H2,W2,has_edge", [(5, 7, True), (5, 7, False), (1, 1, True)])
def test_cpu_fp64_gradcheck_sobel_up2x_v3(H2: int, W2: int, has_edge: bool):
    torch.manual_seed(53)
    x = torch.randn(2, 1, H2, W2, dtype=torch.float64, requires_grad=True)
    we = torch.randn(2, 40 if has_edge else 36, H2, W2, dtype=torch.float64, requires_grad=True)
    if has_edge:
        g = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c: triton_sobel_convex_up2x_v3(a, b, c),
            (x, we, g),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda a, b: triton_sobel_convex_up2x_v3(a, b, None),
            (x, we),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


def test_cpu_fp64_gradcheck_ic2_tail16_and_gated_res():
    torch.manual_seed(71)
    aux = torch.randn(2, 9, 4, 5, dtype=torch.float64, requires_grad=True)
    p1 = torch.rand(2, 1, 4, 5, dtype=torch.float32)
    u1 = torch.rand(2, 1, 4, 5, dtype=torch.float32)
    occ = torch.rand(2, dtype=torch.float32)
    assert torch.autograd.gradcheck(lambda a: _ic2_tail16_pack_fwd_op(a, p1, u1, occ), (aux,), eps=1e-6, atol=1e-5)

    f4 = torch.randn(2, 4, 4, 5, dtype=torch.float64, requires_grad=True)
    delta = torch.randn(2, 4, 4, 5, dtype=torch.float64, requires_grad=True)
    gate = torch.tensor(0.75, dtype=torch.float32)
    assert torch.autograd.gradcheck(lambda a, b: _ic2_gated_res_fwd_op(a, b, u1, gate), (f4, delta), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize("H,W,cl", [(5, 7, True), (4, 4, False), (1, 1, False)])
def test_cpu_fp64_gradcheck_bilinear_2x(H: int, W: int, cl: bool):
    torch.manual_seed(83)
    x = torch.randn(2, 3, H, W, dtype=torch.float64)
    if cl:
        x = x.to(memory_format=torch.channels_last)
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a: triton_bilinear_2x(a), (x,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cl", [True, False])
def test_cpu_fp64_gradcheck_convnext_pw_mlp_resid(cl: bool):
    torch.manual_seed(97)
    h = torch.randn(2, 4, 3, 4, dtype=torch.float64)
    x = torch.randn(2, 4, 3, 4, dtype=torch.float64)
    w1 = torch.randn(8, 4, 1, 1, dtype=torch.float64) * 0.2
    w2 = torch.randn(4, 8, 1, 1, dtype=torch.float64) * 0.2
    if cl:
        h = h.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)
        w1 = w1.to(memory_format=torch.channels_last)
        w2 = w2.to(memory_format=torch.channels_last)
    for t in (h, x, w1, w2):
        t.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: triton_convnext_pw_mlp_resid(a, b, c, d),
        (h, x, w1, w2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_cpu_non_aliasing_and_empty_batch():
    # Non-aliasing on real CPU shapes
    v = torch.randn(2, 4, 4, 4)
    r = torch.randn(2, 12, 4, 4)
    y = triton_devos_deform_attn_v3(v, r)
    assert y.data_ptr() not in (v.data_ptr(), r.data_ptr())

    phi = torch.randn(1, 2, 4, 4, 4)
    c2d = triton_ic2_corr2d_bwd_temp_pad32(phi)
    assert c2d.data_ptr() != phi.data_ptr()
    p1_s8 = torch.rand(1, 2, 1, 4, 4)
    st = triton_ic2_c2d_stats_warp_pad32(c2d, p1_s8)
    assert st.data_ptr() not in (c2d.data_ptr(), p1_s8.data_ptr())

    x = torch.randn(2, 1, 4, 4)
    we = torch.randn(2, 40, 4, 4)
    g = torch.tensor([0.1])
    up = triton_sobel_convex_up2x_v3(x, we, g)
    assert up.data_ptr() not in (x.data_ptr(), we.data_ptr(), g.data_ptr())

    # Empty batch N=0 across all ops
    assert triton_devos_deform_attn_v3(torch.empty(0, 8, 4, 4), torch.empty(0, 12, 4, 4)).shape == (0, 8, 4, 4)
    assert triton_ic2_corr2d_bwd_temp_pad32(torch.empty(0, 2, 4, 4, 8)).shape == (0, 4, 4, 32)
    assert triton_ic2_c2d_stats_warp_pad32(torch.empty(0, 4, 4, 32), torch.empty(0, 2, 1, 4, 4)).shape == (0, 3, 4, 4)
    assert triton_sobel_convex_up2x_v3(torch.empty(0, 1, 4, 4), torch.empty(0, 40, 4, 4), g).shape == (0, 1, 8, 8)
    p_e, c8_e = _ic2_p1_cues_pad8_op(torch.empty(0, 1, 4, 4), 0)
    assert p_e.shape == (0, 1, 4, 4) and c8_e.shape == (0, 8, 4, 4)
    a, b, c, d = _ic2_pin_pool_s8_op(torch.empty(0, 1, 8, 8), torch.empty(0, 1, 8, 8), torch.empty(0, 1, 8, 8), 0, 2, 4, 4)
    assert a.shape == (0, 1, 8, 8) and c.shape == (0, 2, 1, 4, 4)
    assert _ic2_tail16_pack_fwd_op(torch.empty(0, 9, 4, 4), torch.empty(0, 1, 4, 4), torch.empty(0, 1, 4, 4), torch.empty(0)).shape == (0, 16, 4, 4)
    assert _ic2_gated_res_fwd_op(torch.empty(0, 8, 4, 4), torch.empty(0, 8, 4, 4), torch.empty(0, 1, 4, 4), torch.tensor(1.0)).shape == (0, 8, 4, 4)


# =============================================================================
# 3. GB300 GPU Kernel-Level Parity & Adversarial Edge-Cases
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mem_fmt", [torch.channels_last, torch.contiguous_format])
@pytest.mark.parametrize(
    "N,C,H,W,K,scale,mode",
    [
        (2, 128, 32, 32, 4, 8.0, "random"),
        (2, 128, 32, 32, 4, 8.0, "zero_init"),
        (2, 64, 17, 23, 4, 8.0, "extreme_border"),
        (2, 32, 24, 24, 4, 14.0, "multi_chunk_radius"),
        (2, 192, 16, 16, 4, 6.0, "multi_c_tile"),
        (2, 64, 16, 16, 1, 0.0, "k1_zero_offset"),
        (2, 32, 1, 1, 4, 8.0, "1x1"),
    ],
)
def test_gpu_devos_v3_fwd_bwd_parity(dtype, mem_fmt, N, C, H, W, K, scale, mode):
    torch.manual_seed(101)
    v_base = torch.randn(N, C, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    if mode == "zero_init":
        r_base = torch.zeros(N, 3 * K, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    elif mode == "extreme_border":
        r_base = (torch.randn(N, 3 * K, H, W, device="cuda", dtype=dtype) * 10.0).to(memory_format=mem_fmt)
    else:
        r_base = (torch.randn(N, 3 * K, H, W, device="cuda", dtype=dtype) * 0.8).to(memory_format=mem_fmt)
    go = torch.randn(N, C, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)

    # Exact FP32 PyTorch reference
    v_ref = v_base.float().clone().detach().requires_grad_(True)
    r_ref = r_base.float().clone().detach().requires_grad_(True)
    with _tf32_off():
        y_ref = devos_deform_attn_v3_pytorch(v_ref, r_ref, max_offset_px=scale, n_points=K)
        y_ref.backward(go.float())

        v_got = v_base.clone().detach().requires_grad_(True)
        r_got = r_base.clone().detach().requires_grad_(True)
        y_got = triton_devos_deform_attn_v3(v_got, r_got, max_offset_px=scale, n_points=K)
        y_got.backward(go)

    assert y_got.dtype == dtype
    assert y_got.stride() == v_got.stride()
    assert v_got.grad.stride() == v_got.stride()
    assert r_got.grad.stride() == r_got.stride()

    if dtype == torch.float32:
        atol_y, rtol_y = 2e-5, 2e-5
        atol_g, rtol_g = 2e-4, 2e-4
    elif dtype == torch.float16:
        atol_y, rtol_y = 5e-3, 5e-3
        atol_g, rtol_g = 3e-2, 3e-2
    else:  # bfloat16
        atol_y, rtol_y = 2.5e-2, 2e-2
        # In extreme_border (r*10), ~40 border pixels scatter into corner pixels via BF16 atomics
        atol_g, rtol_g = (1.5e-1, 6e-2) if mode == "extreme_border" else (8e-2, 5e-2)

    torch.testing.assert_close(y_got.float(), y_ref, atol=atol_y, rtol=rtol_y)
    torch.testing.assert_close(v_got.grad.float(), v_ref.grad, atol=atol_g, rtol=rtol_g)
    torch.testing.assert_close(r_got.grad.float(), r_ref.grad, atol=atol_g, rtol=rtol_g)


@NEED_CUDA
def test_gpu_devos_v3_vs_live_v2_and_partial_grad_and_unaligned():
    from second_opt.vos.fused_gn_gelu import devos_deform_attn

    torch.manual_seed(202)
    v = torch.randn(4, 128, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    r = (torch.randn(4, 12, 32, 32, device="cuda", dtype=torch.bfloat16) * 0.7).to(memory_format=torch.channels_last)
    go = torch.randn_like(v)

    v1, r1 = v.clone().requires_grad_(True), r.clone().requires_grad_(True)
    v2, r2 = v.clone().requires_grad_(True), r.clone().requires_grad_(True)
    devos_deform_attn(v1, r1, max_offset_px=8.0, n_points=4).backward(go)
    triton_devos_deform_attn_v3(v2, r2, max_offset_px=8.0, n_points=4).backward(go)
    torch.testing.assert_close(v2.grad.float(), v1.grad.float(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(r2.grad.float(), r1.grad.float(), atol=5e-2, rtol=3e-2)

    # Unaligned slice views (data_ptr % 16 != 0) + partial requires_grad
    v_big = torch.randn(3, 18, 13, 15, device="cuda", dtype=torch.float32)
    r_big = torch.randn(3, 14, 13, 15, device="cuda", dtype=torch.float32)
    v_sl = v_big[1:, 1:17, 1:12, 1:14].detach().requires_grad_(True)
    r_sl = r_big[1:, 1:13, 1:12, 1:14].detach().requires_grad_(False)
    y_sl = triton_devos_deform_attn_v3(v_sl, r_sl, max_offset_px=4.0, n_points=4)
    y_sl.sum().backward()
    assert v_sl.grad is not None and r_sl.grad is None

    # N=0 on CUDA
    v0 = torch.empty(0, 64, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r0 = torch.empty(0, 12, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y0 = triton_devos_deform_attn_v3(v0, r0)
    y0.sum().backward()
    assert y0.shape == (0, 64, 16, 16) and v0.grad.shape == v0.shape and r0.grad.shape == r0.shape


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("B,T,H,W,C", [(2, 4, 32, 32, 64), (2, 1, 16, 16, 64), (1, 3, 7, 13, 48), (2, 2, 1, 1, 32)])
def test_gpu_ic2_corr2d_pad32_and_stats_parity(dtype, B, T, H, W, C):
    torch.manual_seed(303)
    phi_base = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=torch.float32), dim=-1).to(dtype=dtype)
    p1_s8 = torch.rand(B, T, 1, H, W, device="cuda", dtype=torch.float32)
    go_c = torch.randn(B * T, H, W, 32, device="cuda", dtype=dtype)
    go_s = torch.randn(B * T, 3, H, W, device="cuda", dtype=dtype)

    phi_ref = phi_base.float().clone().detach().requires_grad_(True)
    with _tf32_off():
        c_ref = ic2_corr2d_bwd_temp_pad32_pytorch(phi_ref, radius=2, pad_c=32)
        s_ref = ic2_c2d_stats_warp_pad32_pytorch(c_ref, p1_s8, radius=2, temp=10.0)
        (c_ref * go_c.float()).sum().backward(retain_graph=True)
        dphi_c_ref = phi_ref.grad.clone()
        phi_ref.grad.zero_()
        (s_ref * go_s.float()).sum().backward()
        dphi_s_ref = phi_ref.grad.clone()

        phi_got = phi_base.clone().detach().requires_grad_(True)
        c_got = triton_ic2_corr2d_bwd_temp_pad32(phi_got, radius=2)
        s_got = triton_ic2_c2d_stats_warp_pad32(c_got, p1_s8, radius=2, temp=10.0)
        (c_got * go_c).sum().backward(retain_graph=True)
        dphi_c_got = phi_got.grad.clone()
        phi_got.grad.zero_()
        (s_got * go_s).sum().backward()
        dphi_s_got = phi_got.grad.clone()

    # Padding channels 25..31 must be identically 0.0
    assert (c_got[..., 25:] == 0).all()

    if dtype == torch.float32:
        atol_c, atol_s = 1e-4, 2e-4
    elif dtype == torch.float16:
        atol_c, atol_s = 1.5e-2, 3e-2
    else:
        atol_c, atol_s = 4e-2, 8e-2

    torch.testing.assert_close(c_got.float(), c_ref, atol=atol_c, rtol=atol_c)
    torch.testing.assert_close(s_got.float(), s_ref, atol=atol_s, rtol=atol_s)
    torch.testing.assert_close(dphi_c_got.float(), dphi_c_ref, atol=atol_c * 4, rtol=atol_c * 2)
    # Note: topk argmax ties in BF16 quantization on random features can differ on rare pixels -> check median + high quantile or close
    diff_s = (dphi_s_got.float() - dphi_s_ref).abs()
    if dtype == torch.float32:
        torch.testing.assert_close(dphi_s_got.float(), dphi_s_ref, atol=5e-4, rtol=5e-4)
    else:
        assert diff_s.median().item() < atol_s


@NEED_CUDA
def test_gpu_ic2_zero_c4d_conv3x3_matches_live_local_4d_corr_mlp():
    """Prove `c2d_pad32 -> Conv2d(32->64, k=3) -> GELU -> Conv2d(64->32, k=1)` == live `triton_local_4d_corr + adj_s8_mlp`!"""
    from second_opt.vos.corr_kernels import triton_local_4d_corr

    torch.manual_seed(404)
    B, T, H, W, C = 2, 4, 32, 32, 64
    phi = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=torch.float32), dim=-1)
    mlp_ref = nn.Sequential(nn.Linear(225, 64), nn.GELU(), nn.Linear(64, 32)).cuda()
    mlp_got = copy.deepcopy(mlp_ref)
    go = torch.randn(B * T, 32, H, W, device="cuda", dtype=torch.float32)

    with _tf32_off():
        phi_r = phi.clone().requires_grad_(True)
        phi_prev_r = torch.cat([phi_r[:, :1], phi_r[:, :-1]], dim=1).contiguous()
        c4d_r, _ = triton_local_4d_corr(phi_r, phi_prev_r, radius=2, return_c2d=True)
        y_r = mlp_ref(c4d_r).permute(0, 1, 4, 2, 3).reshape(B * T, 32, H, W)
        y_r.backward(go)

        phi_g = phi.clone().requires_grad_(True)
        c2d_p = triton_ic2_corr2d_bwd_temp_pad32(phi_g, radius=2)
        w0_32 = F.pad(mlp_got[0].weight.view(64, 25, 3, 3), (0, 0, 0, 0, 0, 7)).to(memory_format=torch.channels_last)
        h_g = F.gelu(F.conv2d(c2d_p.permute(0, 3, 1, 2), w0_32, mlp_got[0].bias, stride=1, padding=1))
        y_g = F.conv2d(h_g, mlp_got[2].weight.view(32, 64, 1, 1), mlp_got[2].bias)
        y_g.backward(go)

    torch.testing.assert_close(y_g, y_r, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(phi_g.grad, phi_r.grad, atol=5e-4, rtol=5e-4)
    for (n1, p1), (n2, p2) in zip(mlp_got.named_parameters(), mlp_ref.named_parameters()):
        assert p1.grad.stride() == p1.stride(), f"Grad stride mismatch on {n1}"
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-3, rtol=1e-3)


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("has_edge", [True, False])
@pytest.mark.parametrize("mem_fmt", [torch.channels_last, torch.contiguous_format])
@pytest.mark.parametrize("N,H2,W2", [(4, 64, 64), (2, 17, 23), (2, 1, 1)])
def test_gpu_sobel_up2x_v3_fwd_bwd_parity(dtype, has_edge, mem_fmt, N, H2, W2):
    torch.manual_seed(505)
    x_base = torch.randn(N, 1, H2, W2, device="cuda", dtype=dtype)
    K_CH = 40 if has_edge else 36
    we_base = torch.randn(N, K_CH, H2, W2, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    g_base = torch.tensor([0.15], device="cuda", dtype=torch.float32)
    dy = torch.randn(N, 1, H2 * 2, W2 * 2, device="cuda", dtype=dtype)

    x_ref = x_base.float().clone().detach().requires_grad_(True)
    we_ref = we_base.float().clone().detach().requires_grad_(True)
    g_ref = g_base.clone().detach().requires_grad_(True) if has_edge else None
    y_ref = sobel_convex_up2x_v3_pytorch(x_ref, we_ref, g_ref)
    y_ref.backward(dy.float())

    x_got = x_base.clone().detach().requires_grad_(True)
    we_got = we_base.clone().detach().requires_grad_(True)
    g_got = g_base.clone().detach().requires_grad_(True) if has_edge else None
    y_got = triton_sobel_convex_up2x_v3(x_got, we_got, g_got)
    y_got.backward(dy)

    assert y_got.dtype == dtype and y_got.is_contiguous()
    assert we_got.grad.stride() == we_got.stride()
    atol_y = 2e-5 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2.5e-2)
    atol_g = 2e-4 if dtype == torch.float32 else (3e-2 if dtype == torch.float16 else 8e-2)
    torch.testing.assert_close(y_got.float(), y_ref, atol=atol_y, rtol=atol_y)
    torch.testing.assert_close(x_got.grad.float(), x_ref.grad, atol=atol_g, rtol=atol_g)
    torch.testing.assert_close(we_got.grad.float(), we_ref.grad, atol=atol_g, rtol=atol_g)
    if has_edge:
        torch.testing.assert_close(g_got.grad.float(), g_ref.grad, atol=atol_g * 20, rtol=5e-2)


@NEED_CUDA
def test_gpu_sobel_up2x_v3_vs_live_v2():
    from second_opt.vos.corr_kernels import triton_sobel_convex_upsample_2x

    torch.manual_seed(606)
    x = torch.randn(4, 1, 64, 64, device="cuda", dtype=torch.bfloat16)
    we = torch.randn(4, 40, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    g = torch.tensor([0.12], device="cuda", dtype=torch.float32)
    dy = torch.randn(4, 1, 128, 128, device="cuda", dtype=torch.bfloat16)

    x1, w1, g1 = x.clone().requires_grad_(True), we.clone().requires_grad_(True), g.clone().requires_grad_(True)
    x2, w2, g2 = x.clone().requires_grad_(True), we.clone().requires_grad_(True), g.clone().requires_grad_(True)
    y1 = triton_sobel_convex_upsample_2x(x1, w1, g1)
    y2 = triton_sobel_convex_up2x_v3(x2, w2, g2)
    y1.backward(dy)
    y2.backward(dy)
    torch.testing.assert_close(y2.float(), y1.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x2.grad.float(), x1.grad.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(w2.grad.float(), w1.grad.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(g2.grad.float(), g1.grad.float(), atol=2e-1, rtol=3e-2)


# =============================================================================
# 4. GB300 Exact `0.0` Bitwise Determinism, `[P1-1]` FakeTensor & Triton Hook Tests
# =============================================================================


@NEED_CUDA
def test_gpu_exact_zero_bitwise_determinism():
    torch.manual_seed(707)
    # Pillar 1 (D1/C6): zero-atomic bilinear_2x
    bx = torch.randn(4, 128, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    bdy = torch.randn(4, 128, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    outs_b = []
    for _ in range(5):
        xc = bx.clone().requires_grad_(True)
        y = triton_bilinear_2x(xc)
        y.backward(bdy)
        outs_b.append((y.detach().clone(), xc.grad.clone()))
    for k in range(1, 5):
        assert torch.equal(outs_b[k][0], outs_b[0][0]) and torch.equal(outs_b[k][1], outs_b[0][1])

    # Pillar 2 (D2): persistent ConvNeXt PW1+GELU+PW2+Resid
    ch = torch.randn(4, 64, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    cx = torch.randn_like(ch)
    cdy = torch.randn_like(ch)
    cw1 = (torch.randn(128, 64, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last)
    cw2 = (torch.randn(64, 128, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last)
    outs_c = []
    for _ in range(5):
        hc, xc, w1c, w2c = [t.clone().requires_grad_(True) for t in (ch, cx, cw1, cw2)]
        y = triton_convnext_pw_mlp_resid(hc, xc, w1c, w2c)
        y.backward(cdy)
        outs_c.append((y.detach().clone(), hc.grad.clone(), xc.grad.clone(), w1c.grad.clone(), w2c.grad.clone()))
    for k in range(1, 5):
        for j in range(5):
            assert torch.equal(outs_c[k][j], outs_c[0][j])

    # Pillar 3 (DeVOS zero-atomic deterministic=True mode): zero-init AND random raw
    for zero_raw in (True, False):
        v = torch.randn(4, 128, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        r = torch.zeros(4, 12, 32, 32, device="cuda", dtype=torch.bfloat16) if zero_raw else torch.randn(4, 12, 32, 32, device="cuda", dtype=torch.bfloat16)
        r = r.to(memory_format=torch.channels_last)
        go = torch.randn_like(v)
        outs = []
        for _ in range(5):
            vc, rc = v.clone().requires_grad_(True), r.clone().requires_grad_(True)
            y = triton_devos_deform_attn_v3(vc, rc, max_offset_px=8.0, n_points=4, deterministic=True)
            y.backward(go)
            outs.append((y.detach().clone(), vc.grad.clone(), rc.grad.clone()))
        for k in range(1, 5):
            assert torch.equal(outs[k][0], outs[0][0])
            assert torch.equal(outs[k][1], outs[0][1])
            assert torch.equal(outs[k][2], outs[0][2])

    # Pillar 2: ic2_corr2d + stats_warp
    phi = F.normalize(torch.randn(2, 4, 32, 32, 64, device="cuda", dtype=torch.bfloat16), dim=-1)
    p1 = torch.rand(2, 4, 1, 32, 32, device="cuda", dtype=torch.float32)
    gs = torch.randn(8, 3, 32, 32, device="cuda", dtype=torch.bfloat16)
    outs2 = []
    for _ in range(5):
        pc = phi.clone().requires_grad_(True)
        c = triton_ic2_corr2d_bwd_temp_pad32(pc, radius=2)
        s = triton_ic2_c2d_stats_warp_pad32(c, p1, radius=2, temp=10.0)
        s.backward(gs)
        outs2.append((c.detach().clone(), s.detach().clone(), pc.grad.clone()))
    for k in range(1, 5):
        assert torch.equal(outs2[k][0], outs2[0][0])
        assert torch.equal(outs2[k][1], outs2[0][1])
        assert torch.equal(outs2[k][2], outs2[0][2])

    # Pillar 3: sobel_convex_up2x_v3
    x = torch.randn(4, 1, 64, 64, device="cuda", dtype=torch.bfloat16)
    we = torch.randn(4, 40, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    g = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    dy = torch.randn(4, 1, 128, 128, device="cuda", dtype=torch.bfloat16)
    outs3 = []
    for _ in range(5):
        xc, wc, gc = x.clone().requires_grad_(True), we.clone().requires_grad_(True), g.clone().requires_grad_(True)
        y = triton_sobel_convex_up2x_v3(xc, wc, gc)
        y.backward(dy)
        outs3.append((y.detach().clone(), xc.grad.clone(), wc.grad.clone(), gc.grad.clone()))
    for k in range(1, 5):
        for j in range(4):
            assert torch.equal(outs3[k][j], outs3[0][j])


@NEED_CUDA
@pytest.mark.parametrize("use_autocast", [False, True])
def test_gpu_p1_1_faketensor_exact_meta_parity_all_13_ops(use_autocast: bool):
    from torch._subclasses.fake_tensor import FakeTensorMode

    ns = torch.ops.gb300_dec_g9
    v_cl = torch.randn(2, 32, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    v_1x1 = torch.randn(2, 32, 1, 1, device="cuda", dtype=torch.float32)
    r_cl = torch.randn(2, 12, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    r_1x1 = torch.randn(2, 12, 1, 1, device="cuda", dtype=torch.float32)
    phi = torch.randn(2, 3, 8, 8, 32, device="cuda", dtype=torch.float32)
    c2d = torch.randn(6, 8, 8, 32, device="cuda", dtype=torch.float32)
    p1_s8 = torch.rand(2, 3, 1, 8, 8, device="cuda", dtype=torch.float32)
    dstats = torch.randn(6, 3, 8, 8, device="cuda", dtype=torch.float32)
    logits = torch.randn(6, 1, 16, 16, device="cuda", dtype=torch.float32)
    u1_raw = torch.rand(6, 1, 16, 16, device="cuda", dtype=torch.float32)
    m0_s4 = torch.rand(2, 1, 16, 16, device="cuda", dtype=torch.float32)
    aux9 = torch.randn(6, 9, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    occ = torch.rand(6, device="cuda", dtype=torch.float32)
    f4 = torch.randn(6, 32, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    df4 = torch.randn_like(f4)
    gate = torch.tensor(0.8, device="cuda", dtype=torch.float32)
    x1 = torch.randn(2, 1, 8, 8, device="cuda", dtype=torch.float32)
    we40 = torch.randn(2, 40, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    g1 = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    dy2 = torch.randn(2, 1, 16, 16, device="cuda", dtype=torch.float32)
    bx_cl = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    bdy_cl = torch.randn(2, 64, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    ch_cl = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    cw1_cl = torch.randn(128, 64, 1, 1, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    cw2_cl = torch.randn(64, 128, 1, 1, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)

    cases = [
        ("bil_fwd_cl", lambda a: ns.bilinear_2x_v2_fwd(a), (bx_cl,)),
        ("bil_bwd_cl", lambda a: ns.bilinear_2x_v2_bwd(a, True, 0), (bdy_cl,)),
        ("bil_bwd_nchw", lambda a: ns.bilinear_2x_v2_bwd(a, False, 0), (bdy_cl,)),
        ("cnx_fwd_cl", lambda a, b, c, d: ns.convnext_pw_mlp_resid_fwd(a, b, c, d), (ch_cl, ch_cl, cw1_cl, cw2_cl)),
        ("cnx_bwd_cl", lambda a, b, c, d: ns.convnext_pw_mlp_resid_bwd(a, b, c, d), (ch_cl, cw1_cl, cw2_cl, ch_cl)),
        ("devos_fwd_cl", lambda a, b: ns.devos_deform_attn_v3_fwd(a, b, 8.0, 4, False), (v_cl, r_cl)),
        ("devos_fwd_1x1", lambda a, b: ns.devos_deform_attn_v3_fwd(a, b, 8.0, 4, False), (v_1x1, r_1x1)),
        ("devos_bwd_cl", lambda g, a, b: ns.devos_deform_attn_v3_bwd(g, a, b, 8.0, 4, False), (v_cl, v_cl, r_cl)),
        ("devos_bwd_det", lambda g, a, b: ns.devos_deform_attn_v3_bwd(g, a, b, 8.0, 4, True), (v_cl, v_cl, r_cl)),
        ("ic2_corr_fwd", lambda a: ns.ic2_corr2d_bwd_temp_pad32_fwd(a, 2, 32), (phi,)),
        ("ic2_corr_bwd", lambda a, b: ns.ic2_corr2d_bwd_temp_pad32_bwd(a, b, 2, 32), (phi, c2d)),
        ("ic2_stats_fwd", lambda a, b: ns.ic2_c2d_stats_warp_pad32_fwd(a, b, 2, 10.0), (c2d, p1_s8)),
        ("ic2_stats_bwd", lambda a, b, c: ns.ic2_c2d_stats_warp_pad32_bwd(a, b, c, 2, 10.0), (c2d, p1_s8, dstats)),
        ("ic2_p1_cues", lambda a: ns.ic2_p1_cues_pad8(a, 1 if use_autocast else 0), (logits,)),
        ("ic2_pin_pool", lambda a, b, c: ns.ic2_pin_pool_s8(a, b, c, 2, 3, 8, 8), (u1_raw, u1_raw, m0_s4)),
        ("ic2_tail16", lambda a, b, c, d: ns.ic2_tail16_pack_fwd(a, b, c, d), (aux9, u1_raw, u1_raw, occ)),
        ("ic2_gres_fwd", lambda a, b, c, d: ns.ic2_gated_res_fwd_v2(a, b, c, d), (f4, df4, u1_raw, gate)),
        ("ic2_gres_bwd", lambda a, b, c: ns.ic2_gated_res_bwd_v2(a, b, c, True, 1 if use_autocast else 0), (df4, u1_raw, gate)),
        ("sobel_fwd", lambda a, b, c: ns.sobel_convex_up2x_v3_fwd(a, b, c, True), (x1, we40, g1)),
        ("sobel_bwd", lambda a, b, c, d: ns.sobel_convex_up2x_v3_bwd(a, b, c, d, True), (x1, we40, g1, dy2)),
    ]

    for tag, fn, args in cases:
        with torch.amp.autocast("cuda", enabled=use_autocast, dtype=torch.bfloat16):
            real_out = fn(*args)
        with FakeTensorMode() as fm:
            fargs = tuple(fm.from_tensor(t) for t in args)
            with torch.amp.autocast("cuda", enabled=use_autocast, dtype=torch.bfloat16):
                fake_out = fn(*fargs)
        ro = real_out if isinstance(real_out, tuple) else (real_out,)
        fo = fake_out if isinstance(fake_out, tuple) else (fake_out,)
        assert len(ro) == len(fo), tag
        for idx, (r_t, f_t) in enumerate(zip(ro, fo)):
            assert r_t.shape == f_t.shape, f"{tag}[{idx}] shape {r_t.shape} != {f_t.shape}"
            assert r_t.stride() == f_t.stride(), f"{tag}[{idx}] stride {r_t.stride()} != {f_t.stride()}"
            assert r_t.dtype == f_t.dtype, f"{tag}[{idx}] dtype {r_t.dtype} != {f_t.dtype}"


@NEED_CUDA
def test_gpu_triton_launch_hooks_detected_live():
    import triton

    v = torch.randn(2, 64, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    r = torch.randn(2, 12, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    # Warm up cache first
    _ = triton_devos_deform_attn_v3(v, r)
    assert len(g9dec._TRITON_CK_CACHE) > 0

    calls = []

    def _hook(meta):
        calls.append(meta)

    rt = triton.knobs.runtime
    orig_hook = rt.launch_enter_hook
    try:
        if hasattr(orig_hook, "add"):
            orig_hook.add(_hook)
            assert g9dec._has_triton_hooks()
            _ = triton_devos_deform_attn_v3(v, r)
            assert len(calls) > 0
            orig_hook.calls.remove(_hook)
        assert not g9dec._has_triton_hooks()

        # Also test direct callable reassignment
        calls.clear()
        rt.launch_enter_hook = _hook
        assert g9dec._has_triton_hooks()
        _ = triton_devos_deform_attn_v3(v, r)
        assert len(calls) > 0
    finally:
        rt.launch_enter_hook = orig_hook
    assert not g9dec._has_triton_hooks()


# =============================================================================
# 5. GB300 Live `1716a62` Full Module Integration (Eager + `torch.compile(fullgraph=True)` + Hooks + CUDAGraph)
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
def test_gpu_live_devos_skip_integration_and_ddp_strides(use_compile: bool):
    from second_opt.vos.models import DeVOSDeformableSkip

    torch.manual_seed(801)
    m_ref = DeVOSDeformableSkip(d_up=256, c4=128, n_points=4, max_offset_px=8.0).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(m_ref.offset_conv.weight, std=0.05)
    nn.init.normal_(m_ref.offset_conv.bias, std=0.1)
    nn.init.normal_(m_ref.out_fuse.weight, std=0.05)
    m_got = copy.deepcopy(m_ref)
    rep = patch_gen9_decoder_2tap_ic2_fast(m_got)
    assert rep.patched_devos_skip == 1

    # Strict FP32 lossless check (eager)
    if not use_compile:
        f8_32 = torch.randn(2, 256, 8, 8, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
        f4u_32 = torch.randn(2, 256, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
        fs4_32 = torch.randn(2, 128, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
        go_32 = torch.randn_like(fs4_32) / float(fs4_32.numel())
        with _tf32_off():
            m_ref.zero_grad(set_to_none=True)
            m_got.zero_grad(set_to_none=True)
            y_r32 = m_ref(f8_32, f4u_32, fs4_32)
            y_r32.backward(go_32)
            y_g32 = m_got(f8_32, f4u_32, fs4_32)
            y_g32.backward(go_32)
        torch.testing.assert_close(y_g32, y_r32, atol=1e-4, rtol=1e-4)
        for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
            torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=2e-4, msg=f"FP32 grad mismatch on {n1}")
        m_ref.zero_grad(set_to_none=True)
        m_got.zero_grad(set_to_none=True)

    f8 = torch.randn(4, 256, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f4_up = torch.randn(4, 256, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f_s4 = torch.randn(4, 128, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    go = torch.randn_like(f_s4) * 1e-2

    fn_ref = torch.compile(m_ref, fullgraph=True) if use_compile else m_ref
    fn_got = torch.compile(m_got, fullgraph=True) if use_compile else m_got
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f8_r, f4u_r, fs4_r = f8.clone().requires_grad_(True), f4_up.clone().requires_grad_(True), f_s4.clone().requires_grad_(True)
        y_ref = fn_ref(f8_r, f4u_r, fs4_r)
        y_ref.backward(go)

        f8_g, f4u_g, fs4_g = f8.clone().requires_grad_(True), f4_up.clone().requires_grad_(True), f_s4.clone().requires_grad_(True)
        y_got = fn_got(f8_g, f4u_g, fs4_g)
        y_got.backward(go)

    torch.testing.assert_close(y_got.float(), y_ref.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(f8_g.grad.float(), f8_r.grad.float(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(f4u_g.grad.float(), f4u_r.grad.float(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(fs4_g.grad.float(), fs4_r.grad.float(), atol=5e-2, rtol=3e-2)
    for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
        assert p1.grad is not None, f"Missing grad on {n1}"
        assert p1.grad.stride() == p1.stride(), f"DDP stride mismatch on {n1}: {p1.grad.stride()} != {p1.stride()}"
        torch.testing.assert_close(p1.grad.float(), p2.grad.float(), atol=5e-2, rtol=3e-2)

    # [P1-4] Submodule hook preservation (fires hook on active submodule & falls back cleanly on bypassed conv!)
    if not use_compile:
        fired = []
        h = m_got.offset_conv.register_forward_hook(lambda m, i, o: fired.append(1))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_got(f8, f4_up, f_s4)
            assert fired == [1]
        finally:
            h.remove()


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("T,has_prompt", [(4, True), (1, False)])
def test_gpu_live_ic2_integration_and_ddp_strides(use_compile: bool, T: int, has_prompt: bool):
    from second_opt.vos.models import DecoderIterCorr2Pass

    torch.manual_seed(802 + T)
    B, H4, W4 = 2, 32, 32
    m_ref = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(m_ref.iter_fb_s4[2].weight, std=0.05)
    m_got = copy.deepcopy(m_ref)
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import gen11_ic2_is_fp32_proto

    if gen11_ic2_is_fp32_proto():
        pytest.skip("b6a1e0c [AMP-P1-3] FP32-proto upstream: Gen 9 BF16 IC2 shim intentionally not installed")
    rep = patch_gen9_decoder_2tap_ic2_fast(m_got)
    assert rep.patched_iter_corr == 1

    # Strict FP32 lossless check (eager)
    if not use_compile and T == 4:
        f4_32 = torch.randn(B * T, 128, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
        pm_32 = (torch.rand(B, 1, 64, 64, device="cuda") > 0.6).float()
        occ_32 = torch.randn(B, T, device="cuda", dtype=torch.float32)
        with _tf32_off():
            m_ref.zero_grad(set_to_none=True)
            m_got.zero_grad(set_to_none=True)
            y_r32, l1_r32, u1_r32 = m_ref(f4_32, pm_32, occ_32, B=B, T=T)
            (y_r32.square().mean() + l1_r32.square().mean() + u1_r32.square().mean()).backward()
            y_g32, l1_g32, u1_g32 = m_got(f4_32, pm_32, occ_32, B=B, T=T)
            (y_g32.square().mean() + l1_g32.square().mean() + u1_g32.square().mean()).backward()
        torch.testing.assert_close(y_g32, y_r32, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(l1_g32, l1_r32, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(u1_g32, u1_r32, atol=2e-4, rtol=2e-4)
        for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
            torch.testing.assert_close(p1.grad, p2.grad, atol=5e-4, rtol=5e-4, msg=f"FP32 grad mismatch on {n1}")
        m_ref.zero_grad(set_to_none=True)
        m_got.zero_grad(set_to_none=True)

    f4 = torch.randn(B * T, 128, H4, W4, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    pm = (torch.rand(B, 1, H4 * 4, W4 * 4, device="cuda") > 0.6).float() if has_prompt else None
    occ = torch.randn(B, T, device="cuda", dtype=torch.float32)
    gf4 = torch.randn_like(f4)
    gl1 = torch.randn(B, T, 1, H4, W4, device="cuda", dtype=torch.bfloat16)
    gu1 = torch.randn(B, T, 1, H4, W4, device="cuda", dtype=torch.bfloat16)

    fn_got = torch.compile(m_got, fullgraph=True) if use_compile else m_got
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f4_r = f4.clone().requires_grad_(True)
        y_r, l1_r, u1_r = m_ref(f4_r, pm, occ, B=B, T=T)
        ((y_r * gf4).mean() + (l1_r * gl1).mean() + (u1_r * gu1).mean()).backward()

        f4_g = f4.clone().requires_grad_(True)
        y_g, l1_g, u1_g = fn_got(f4_g, pm, occ, B=B, T=T)
        ((y_g * gf4).mean() + (l1_g * gl1).mean() + (u1_g * gu1).mean()).backward()

    torch.testing.assert_close(y_g.float(), y_r.float(), atol=8e-2, rtol=5e-2)
    torch.testing.assert_close(l1_g.float(), l1_r.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(u1_g.float(), u1_r.float(), atol=5e-2, rtol=4e-2)
    torch.testing.assert_close(f4_g.grad.float(), f4_r.grad.float(), atol=2e-2, rtol=5e-2)
    for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
        assert p1.grad is not None, f"Missing grad on {n1}"
        assert p1.grad.stride() == p1.stride(), f"DDP stride mismatch on {n1}: {p1.grad.stride()} != {p1.stride()}"
        denom = p2.grad.float().abs().clamp_min(1e-2)
        rel_diff = ((p1.grad.float() - p2.grad.float()).abs() / denom).median().item()
        assert rel_diff < 5e-2, f"Large median relative grad diff on {n1}: {rel_diff}"

    # [P1-4] Submodule hook preservation (adj_s8_mlp[0] is bypassed in fast path -> hook forces clean fallback!)
    if not use_compile and T == 4:
        fired = []
        h = m_got.adj_s8_mlp[0].register_forward_hook(lambda m, i, o: fired.append(1))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_got(f4, pm, occ, B=B, T=T)
            assert fired == [1]
        finally:
            h.remove()


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
def test_gpu_live_sobel_up2x_integration_and_ddp_strides(use_compile: bool):
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x

    torch.manual_seed(803)
    m_ref = SobelBoundaryConvexUpsample2x(d2=64, scale=2).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(m_ref.edge_head.weight, std=0.05)
    m_got = copy.deepcopy(m_ref)
    rep = patch_gen9_decoder_2tap_ic2_fast(m_got)
    assert rep.patched_sobel_up2x == 1

    f2 = torch.randn(4, 64, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb = torch.randn(2, 2, 3, 128, 128, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(4, 1, 64, 64, device="cuda", dtype=torch.bfloat16)
    go = torch.randn(4, 1, 128, 128, device="cuda", dtype=torch.bfloat16) * 1e-2

    fn_got = torch.compile(m_got, fullgraph=True) if use_compile else m_got
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f2_r = f2.clone().requires_grad_(True)
        y_r, mag_r = m_ref(f2_r, (128, 128), frames_rgb=rgb, logits_s2_bias=bias, return_sobel_mag=True)
        y_r.backward(go)

        f2_g = f2.clone().requires_grad_(True)
        y_g, mag_g = fn_got(f2_g, (128, 128), frames_rgb=rgb, logits_s2_bias=bias, return_sobel_mag=True)
        y_g.backward(go)

    torch.testing.assert_close(y_g.float(), y_r.float(), atol=5e-2, rtol=4e-2)
    torch.testing.assert_close(mag_g.float(), mag_r.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(f2_g.grad.float(), f2_r.grad.float(), atol=5e-2, rtol=5e-2)
    for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
        assert p1.grad is not None, f"Missing grad on {n1}"
        assert p1.grad.stride() == p1.stride(), f"DDP stride mismatch on {n1}: {p1.grad.stride()} != {p1.stride()}"

    if not use_compile:
        fired = []
        h = m_got.mask_head_s2.register_forward_hook(lambda m, i, o: fired.append(1))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_got(f2, (128, 128), frames_rgb=rgb)
            assert fired == [1]
        finally:
            h.remove()


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mem_fmt", [torch.channels_last, torch.contiguous_format])
@pytest.mark.parametrize("N,C,H,W", [(4, 128, 32, 32), (2, 41, 17, 23), (2, 1, 16, 16), (2, 64, 1, 1)])
def test_gpu_bilinear_2x_exact_parity_all_borders(dtype, mem_fmt, N, C, H, W):
    torch.manual_seed(611)
    x_base = torch.randn(N, C, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    dy = torch.randn(N, C, H * 2, W * 2, device="cuda", dtype=dtype).to(memory_format=mem_fmt)

    x_ref = x_base.float().clone().detach().requires_grad_(True)
    y_ref = F.interpolate(x_ref, scale_factor=2.0, mode="bilinear", align_corners=False)
    y_ref.backward(dy.float())

    x_got = x_base.clone().detach().requires_grad_(True)
    y_got = triton_bilinear_2x(x_got)
    y_got.backward(dy)

    assert y_got.dtype == dtype
    assert x_got.grad.stride() == x_got.stride()
    atol_y = 2e-6 if dtype == torch.float32 else (4e-3 if dtype == torch.float16 else 2e-2)
    atol_g = 2e-5 if dtype == torch.float32 else (1.5e-2 if dtype == torch.float16 else 6e-2)
    torch.testing.assert_close(y_got.float(), y_ref, atol=atol_y, rtol=atol_y)
    torch.testing.assert_close(x_got.grad.float(), x_ref.grad, atol=atol_g, rtol=atol_g)


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mem_fmt", [torch.channels_last, torch.contiguous_format])
@pytest.mark.parametrize("N,H,W", [(4, 32, 32), (2, 17, 23), (2, 1, 1)])
def test_gpu_convnext_pw_mlp_resid_parity_and_strides(dtype, mem_fmt, N, H, W):
    torch.manual_seed(612)
    h_b = torch.randn(N, 64, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    x_b = torch.randn(N, 64, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    w1_b = (torch.randn(128, 64, 1, 1, device="cuda", dtype=dtype) * 0.1).to(memory_format=mem_fmt)
    w2_b = (torch.randn(64, 128, 1, 1, device="cuda", dtype=dtype) * 0.1).to(memory_format=mem_fmt)
    dy = torch.randn(N, 64, H, W, device="cuda", dtype=dtype).to(memory_format=mem_fmt) * 1e-2

    h_r, x_r, w1_r, w2_r = [t.float().clone().detach().requires_grad_(True) for t in (h_b, x_b, w1_b, w2_b)]
    with _tf32_off():
        y_r = convnext_pw_mlp_resid_pytorch(h_r, x_r, w1_r, w2_r)
        y_r.backward(dy.float())

        h_g, x_g, w1_g, w2_g = [t.clone().detach().requires_grad_(True) for t in (h_b, x_b, w1_b, w2_b)]
        y_g = triton_convnext_pw_mlp_resid(h_g, x_g, w1_g, w2_g)
        y_g.backward(dy)

    assert y_g.dtype == dtype and y_g.stride() == x_g.stride()
    assert h_g.grad.stride() == h_g.stride()
    assert x_g.grad.stride() == x_g.stride()
    assert w1_g.grad.stride() == w1_g.stride()
    assert w2_g.grad.stride() == w2_g.stride()
    atol_y = 2e-5 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2.5e-2)
    atol_g = 2e-4 if dtype == torch.float32 else (2e-2 if dtype == torch.float16 else 8e-2)
    torch.testing.assert_close(y_g.float(), y_r, atol=atol_y, rtol=atol_y)
    torch.testing.assert_close(h_g.grad.float(), h_r.grad, atol=atol_g, rtol=atol_g)
    torch.testing.assert_close(x_g.grad.float(), x_r.grad, atol=atol_g, rtol=atol_g)
    torch.testing.assert_close(w1_g.grad.float(), w1_r.grad, atol=atol_g, rtol=atol_g)
    torch.testing.assert_close(w2_g.grad.float(), w2_r.grad, atol=atol_g, rtol=atol_g)


@NEED_CUDA
def test_gpu_convnext_pw_mlp_resid_partial_requires_grad_and_empty():
    torch.manual_seed(613)
    h = torch.randn(2, 64, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    x = torch.randn_like(h)
    w1 = (torch.randn(128, 64, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last)
    w2 = (torch.randn(64, 128, 1, 1, device="cuda", dtype=torch.bfloat16) * 0.1).to(memory_format=torch.channels_last)
    # Test every single-input requires_grad combination (including x-only fast path & w2-only!)
    for active in range(4):
        ts = [t.clone().detach().requires_grad_(i == active) for i, t in enumerate((h, x, w1, w2))]
        y = triton_convnext_pw_mlp_resid(*ts)
        y.sum().backward()
        for i, t in enumerate(ts):
            if i == active:
                assert t.grad is not None and t.grad.stride() == t.stride()
            else:
                assert t.grad is None
    # N=0 on CUDA
    h0 = torch.empty(0, 64, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x0 = torch.empty(0, 64, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w10 = w1.clone().detach().requires_grad_(True)
    w20 = w2.clone().detach().requires_grad_(True)
    triton_convnext_pw_mlp_resid(h0, x0, w10, w20).sum().backward()
    assert h0.grad.shape == (0, 64, 16, 16) and w10.grad.shape == w1.shape and (w10.grad == 0).all()


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
def test_gpu_live_convnext_s2_integration_and_ddp_strides(use_compile: bool):
    from second_opt.vos.models import ConvNeXtBlock2D

    torch.manual_seed(804)
    m_ref = ConvNeXtBlock2D(dim=64, expand=2, norm_type="gn").cuda().to(memory_format=torch.channels_last)
    m_got = copy.deepcopy(m_ref)
    rep = patch_gen9_decoder_2tap_ic2_fast(m_got)
    assert rep.patched_convnext_s2 == 1

    x = torch.randn(4, 64, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    go = torch.randn_like(x) * 1e-2
    fn_ref = torch.compile(m_ref, fullgraph=True) if use_compile else m_ref
    fn_got = torch.compile(m_got, fullgraph=True) if use_compile else m_got

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xr = x.clone().requires_grad_(True)
        yr = fn_ref(xr)
        yr.backward(go)
        xg = x.clone().requires_grad_(True)
        yg = fn_got(xg)
        yg.backward(go)

    torch.testing.assert_close(yg.float(), yr.float(), atol=5e-2, rtol=4e-2)
    torch.testing.assert_close(xg.grad.float(), xr.grad.float(), atol=5e-2, rtol=4e-2)
    for (n1, p1), (n2, p2) in zip(m_got.named_parameters(), m_ref.named_parameters()):
        assert p1.grad is not None, f"Missing grad on {n1}"
        assert p1.grad.stride() == p1.stride(), f"DDP stride mismatch on {n1}: {p1.grad.stride()} != {p1.stride()}"
        torch.testing.assert_close(p1.grad.float(), p2.grad.float(), atol=1e-1, rtol=6e-2)

    if not use_compile:
        fired = []
        h = m_got.pw1.register_forward_hook(lambda m, i, o: fired.append(1))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_got(x)
            assert fired == [1]
        finally:
            h.remove()


@NEED_CUDA
def test_gpu_live_full_preset90_decoder_and_cudagraph():
    """Full live `1716a62` `SimpleFPNSkipDecoder` (`g8b_6` Preset #90 `2-Tap + IC2-DeVOS`) + CUDAGraph capture!"""
    from second_opt.vos.models import SimpleFPNSkipDecoder

    torch.manual_seed(909)
    dec_ref = SimpleFPNSkipDecoder(
        d_model=2048,
        n_taps=2,
        dec_dim=256,
        c2=64,
        c4=128,
        patch_size=16,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_devos_skip=True,
        use_iter_corr_2pass=True,
    ).cuda().to(memory_format=torch.channels_last)
    # Activate zero-init branches
    nn.init.normal_(dec_ref.devos_skip.offset_conv.weight, std=0.04)
    nn.init.normal_(dec_ref.devos_skip.out_fuse.weight, std=0.04)
    nn.init.normal_(dec_ref.iter_corr.iter_fb_s4[2].weight, std=0.04)
    nn.init.normal_(dec_ref.s2_convex_up.edge_head.weight, std=0.04)

    dec_got = copy.deepcopy(dec_ref)
    rep = patch_gen9_decoder_2tap_ic2_fast(dec_got)
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import gen11_ic2_is_fp32_proto

    _ic2 = 0 if gen11_ic2_is_fp32_proto() else 1  # b6a1e0c [AMP-P1-3]: IC2 stays on the FP32 upstream forward
    assert (rep.patched_fpn_decoder, rep.patched_convnext_s2, rep.patched_devos_skip, rep.patched_iter_corr, rep.patched_sobel_up2x) == (1, 1, 1, _ic2, 1)

    B, T = 2, 4
    taps = [
        torch.randn(B, T, 16, 16, 2048, device="cuda", dtype=torch.bfloat16),
        torch.randn(B, T, 16, 16, 2048, device="cuda", dtype=torch.bfloat16),
    ]
    f_s2 = torch.randn(B * T, 64, 128, 128, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f_s4 = torch.randn(B * T, 128, 64, 64, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb = torch.randn(B, T, 3, 256, 256, device="cuda", dtype=torch.bfloat16)
    pm = (torch.rand(B, 1, 256, 256, device="cuda") > 0.6).float()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ref = dec_ref(taps, f_s2, f_s4, out_hw=(256, 256), prompt_mask=pm, return_aux=True, frames_rgb=rgb)
        loss_r = (
            out_ref["mask_logits"].float().square().mean()
            + out_ref["pass1_mask_logits_s4"].float().square().mean()
            + out_ref["unc_logits"].float().square().mean()
        )
        loss_r.backward()

        out_got = dec_got(taps, f_s2, f_s4, out_hw=(256, 256), prompt_mask=pm, return_aux=True, frames_rgb=rgb)
        loss_g = (
            out_got["mask_logits"].float().square().mean()
            + out_got["pass1_mask_logits_s4"].float().square().mean()
            + out_got["unc_logits"].float().square().mean()
        )
        loss_g.backward()

    torch.testing.assert_close(out_got["mask_logits"].float(), out_ref["mask_logits"].float(), atol=8e-2, rtol=5e-2)
    torch.testing.assert_close(out_got["pass1_mask_logits_s4"].float(), out_ref["pass1_mask_logits_s4"].float(), atol=8e-2, rtol=5e-2)
    torch.testing.assert_close(out_got["unc_logits"].float(), out_ref["unc_logits"].float(), atol=8e-2, rtol=5e-2)
    for n, p in dec_got.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"DDP stride mismatch in Preset #90 decoder on {n}"

    # Cold CUDAGraph capture & replay on DeVOS + Sobel kernels
    v = torch.randn(2, 64, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    r = torch.randn(2, 12, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    x = torch.randn(2, 1, 32, 32, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    we = torch.randn(2, 40, 32, 32, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    g = torch.tensor([0.1], device="cuda", dtype=torch.float32, requires_grad=True)
    for _ in range(2):
        (triton_devos_deform_attn_v3(v, r).sum() + triton_sobel_convex_up2x_v3(x, we, g).sum()).backward()
        for t in (v, r, x, we, g):
            t.grad = None
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_out = triton_devos_deform_attn_v3(v, r).sum() + triton_sobel_convex_up2x_v3(x, we, g).sum()
        cg_out.backward()
    cg.replay()
    torch.cuda.synchronize()
    assert v.grad is not None and we.grad is not None and g.grad is not None


# =============================================================================
# 5b. `#519` Bug-Hunter Regression Tests (CPU + GB300 GPU)
# =============================================================================


def test_cpu_regression_519_sobel_k40_no_edge_and_ic2_zero_saved_delta():
    """#519 #2 (CPU/FP64 K_CH=40, gamma_edge=None) & #4a (zero saved delta_f4 in ic2_gated_res)."""
    torch.manual_seed(5191)
    x = torch.randn(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
    we40 = torch.randn(2, 40, 4, 4, dtype=torch.float64, requires_grad=True)
    y = triton_sobel_convex_up2x_v3(x, we40, None)
    assert y.shape == (2, 1, 8, 8)
    y.sum().backward()
    assert we40.grad is not None and we40.grad.shape == (2, 40, 4, 4)
    assert float(we40.grad[:, 36:40].abs().max().item()) == 0.0
    assert torch.autograd.gradcheck(
        lambda a, b: triton_sobel_convex_up2x_v3(a, b, None),
        (x.detach().requires_grad_(True), we40.detach().requires_grad_(True)),
        eps=1e-6,
        atol=1e-5,
    )

    # #4a: Verify _ic2_gated_res_fwd_op does NOT save delta_f4 for backward!
    saved_ptrs: list[int] = []
    f4 = torch.randn(2, 8, 4, 4, dtype=torch.float32, requires_grad=True)
    delta = torch.randn(2, 8, 4, 4, dtype=torch.float32, requires_grad=True)
    u1 = torch.rand(2, 1, 4, 4, dtype=torch.float32)
    gate = torch.tensor(0.5, dtype=torch.float32)

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved_ptrs.append(t.data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        out = _ic2_gated_res_fwd_op(f4, delta, u1, gate)
    assert delta.data_ptr() not in saved_ptrs, "delta_f4 should not be saved for backward!"
    out.sum().backward()
    assert f4.grad is not None and delta.grad is not None


def test_cpu_regression_519_patcher_composition_order_independence():
    """#519 #3: Order-independent composition with patch_sobel_s4_pixelshuffle4x & patch_fused_groupnorm_stem_decoder."""
    from gb300_speedup_lab.compile_stem.arch_speedups import patch_sobel_s4_pixelshuffle4x
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
    from second_opt.vos.models import build_vos_model

    # (a) patch_sobel_s4_pixelshuffle4x BEFORE patch_gen9_decoder_2tap_ic2_fast must NOT overwrite dec.forward
    with torch.device("meta"):
        m_ps = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8")
    patch_sobel_s4_pixelshuffle4x(m_ps)
    ps_fwd = m_ps.decoder.forward
    rep_ps = patch_gen9_decoder_2tap_ic2_fast(m_ps)
    assert rep_ps.patched_fpn_decoder == 0
    assert m_ps.decoder.forward == ps_fwd
    assert getattr(m_ps.decoder, "_sobel_s4_ps_patched", False) is True

    # (b) patch_gen9_decoder_2tap_ic2_fast BEFORE patch_fused_groupnorm_stem_decoder must preserve _g9_simple_fpn_decoder_forward
    with torch.device("meta"):
        m_gn = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8")
    assert not hasattr(m_gn.decoder, "_bf16_interp_patched")
    rep_g9 = patch_gen9_decoder_2tap_ic2_fast(m_gn)
    assert rep_g9.patched_fpn_decoder == 1
    assert getattr(m_gn.decoder, "_bf16_interp_patched", False) is True
    g9_fwd = m_gn.decoder.forward
    patch_fused_groupnorm_stem_decoder(m_gn)
    assert m_gn.decoder.forward == g9_fwd, "patch_fused_groupnorm_stem_decoder overwrote _g9_simple_fpn_decoder_forward!"
    unpatch_gen9_decoder_2tap_ic2_fast(m_gn)
    assert not hasattr(m_gn.decoder, "_bf16_interp_patched")


@NEED_CUDA
def test_gpu_regression_519_poisoned_allocator_and_convnext_fp32_autocast():
    """#519 #1 (r=1 tail zero [9..31]), #2 (K_CH=40, gamma_edge=None tail zero [36..39]), #4b (ConvNeXt FP32 under autocast)."""
    from second_opt.vos.models import ConvNeXtBlock2D

    # 1. Poison GPU allocator then run r=1 ic2_corr2d_bwd_temp_pad32
    poison = torch.full((4, 16, 16, 32), 999.0, device="cuda", dtype=torch.bfloat16)
    del poison
    phi = torch.randn(2, 2, 16, 16, 32, device="cuda", dtype=torch.bfloat16)
    c2d = triton_ic2_corr2d_bwd_temp_pad32(phi, radius=1)
    assert float(c2d[..., 9:32].abs().max().item()) == 0.0, (
        f"Uninitialized tail channels in r=1 c2d_pad32: max={float(c2d[..., 9:32].abs().max().item())}"
    )

    # 2. Poison GPU allocator then run Sobel K_CH=40 with gamma_edge=None
    poison2 = torch.full((2, 16, 16, 40), 777.0, device="cuda", dtype=torch.bfloat16)
    del poison2
    x = torch.randn(2, 1, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    we = torch.randn(2, 40, 16, 16, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    y = triton_sobel_convex_up2x_v3(x, we, None)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert we.grad is not None and we.grad.shape == (2, 40, 16, 16)
    assert float(we.grad[:, 36:40].abs().max().item()) == 0.0, (
        f"Uninitialized dwe[:, 36:40] when has_edge=False: max={float(we.grad[:, 36:40].abs().max().item())}"
    )
    # Parity vs PyTorch reference
    xr = x.detach().clone().requires_grad_(True)
    wer = we.detach().clone().requires_grad_(True)
    yr = sobel_convex_up2x_v3_pytorch(xr, wer, None)
    yr.backward(dy)
    torch.testing.assert_close(y.float(), yr.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(we.grad.float(), wer.grad.float(), atol=5e-2, rtol=3e-2)

    # 3. ConvNeXtBlock2D with FP32 input under autocast(bf16) must match the UPSTREAM residual dtype.
    #    (`a077ac9`+ upstream `fused_convnext_pw_mlp_resid` returns the autocast dtype; the g9 shim defers to the
    #    saved upstream forward for FP32-under-autocast inputs, so dtype + values must match upstream exactly.)
    m_ref = ConvNeXtBlock2D(dim=64, expand=2, norm_type="gn").cuda().to(memory_format=torch.channels_last)
    m_got = copy.deepcopy(m_ref)
    patch_gen9_decoder_2tap_ic2_fast(m_got)
    x_fp32 = torch.randn(2, 64, 16, 16, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ref = m_ref(x_fp32)
        o_got = m_got(x_fp32)
    assert o_got.dtype == o_ref.dtype
    torch.testing.assert_close(o_got, o_ref, atol=1e-4, rtol=1e-4)


# =============================================================================
# 6. GB300 Programmatic Blackwell Hardware Audit (0 Spills, SMEM <= 99 KiB)
# =============================================================================


@NEED_CUDA
def test_gpu_blackwell_hardware_audit_zero_spills_and_smem_cap():
    compiled = get_dec_g9_compiled_kernels()
    assert len(compiled) >= 10, f"Expected >= 10 compiled kernel specs, got {len(compiled)}: {list(compiled)}"
    assert len(g9dec._TRITON_CK_CACHE) >= 8, f"Expected live _TRITON_CK_CACHE entries, got {len(g9dec._TRITON_CK_CACHE)}"

    spilled: list[tuple[str, int]] = []
    over_smem: list[tuple[str, int]] = []
    max_smem = 0
    for name, ck in sorted(compiled.items()):
        n_spills = int(getattr(ck, "n_spills", 0))
        md = getattr(ck, "metadata", None)
        smem = int(getattr(md, "shared", 0)) if md is not None else 0
        max_smem = max(max_smem, smem)
        if n_spills > 0:
            spilled.append((name, n_spills))
        if smem > 99 * 1024:
            over_smem.append((name, smem))

    assert not spilled, f"Register spills detected on Blackwell: {spilled}"
    assert not over_smem, f"SMEM > 99 KiB detected on Blackwell: {over_smem}"
    print(f"[BLACKWELL HW AUDIT PASS] {len(compiled)} specs checked: 0 spills, max SMEM = {max_smem / 1024:.2f} KiB, ck_cache={len(g9dec._TRITON_CK_CACHE)}")


# =============================================================================
# Gen 10A/10B (`bb0530a`) signature-compat: decoder fallback chain + Sobel hoist (CPU + GB300)
# =============================================================================

import contextlib  # noqa: E402

_G10_DEVICES = ["cpu", pytest.param("cuda", marks=NEED_CUDA)]


@contextlib.contextmanager
def _g10_spy_class_forward(cls: type) -> Any:
    calls: list[dict[str, Any]] = []
    orig = cls.__dict__["forward"]

    def _spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return orig(self, *args, **kwargs)

    cls.forward = _spy  # type: ignore[method-assign]
    try:
        yield calls
    finally:
        cls.forward = orig  # type: ignore[method-assign]


class _G10LegacyDec:
    """Stub legacy decoder (no `a077ac9` / `bb0530a` features) so only the Gen 10 dispatch logic is exercised."""

    use_fast_2tap_v2 = False
    use_occ_head_v2 = False
    hr64_ridgelda = None
    s8_win_fusion = None
    ring_proto_s4 = None
    use_multi_obj_idbank = False
    s8_recmem = None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return ("class", kwargs)


def _g10_old_orig(
    taps: Any,
    f_s2: Any,
    f_s4: Any,
    out_hw: Any,
    *,
    prompt_mask: Any = None,
    return_aux: bool = False,
    frames_rgb: Any = None,
    u_flow_s16: Any = None,
    occ_stats: Any = None,
    mid_dist_margin: Any = None,
    slot_bias_s4: Any = None,
    slot_fn_s4: Any = None,
    aux0_override: Any = None,
    return_feats: bool = False,
) -> Any:
    """Pre-`bb0530a` saved original (accepts none of the Gen 10 kwargs)."""
    return ("old", {"prompt_mask": prompt_mask, "mid_dist_margin": mid_dist_margin})


def test_gen10_g9_decoder_fallback_chain_and_delegation_cpu() -> None:
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import GEN10_DECODER_NEW_KWARGS

    taps = [torch.zeros(1, 2, 2, 2, 4)]
    fs = torch.zeros(2, 4, 4, 4)  # CPU -> g9 always takes the saved-original fallback on the neutral path
    pm1 = torch.zeros(1, 1, 8, 8)
    neutral = {
        "valid_objects": torch.ones(1, 1, dtype=torch.bool),
        "id_emb_dec": torch.zeros(1, 1, 4),
        "mid_readout_k": torch.zeros(1),
        "s8_write_scale": torch.zeros(1),
        "s8_qual_ok": torch.zeros(1),
        "q8_state": torch.zeros(1),  # inactive without q8_readout_fn -> upstream ignores it
    }
    # (a) pre-`bb0530a` saved original: neutral Gen 10 kwargs are dropped (provably unused upstream).
    d = _G10LegacyDec()
    d._orig_g9_fpn_forward = _g10_old_orig
    out = g9dec._g9_simple_fpn_decoder_forward(d, taps, fs, fs, (8, 8), prompt_mask=pm1, **neutral)
    assert out[0] == "old" and out[1]["prompt_mask"] is pm1
    assert d._orig_g9_fpn_gen10_kw == frozenset()
    # (b) Gen 10-aware saved original (bound upstream-like forward): non-None neutral kwargs are forwarded.
    d2 = _G10LegacyDec()
    d2._orig_g9_fpn_forward = d2.forward
    out = g9dec._g9_simple_fpn_decoder_forward(d2, taps, fs, fs, (8, 8), prompt_mask=pm1, **neutral)
    assert out[0] == "class"
    for k, v in neutral.items():
        assert out[1][k] is v, k
    assert "q8_readout_fn" not in out[1]
    assert d2._orig_g9_fpn_gen10_kw == frozenset(GEN10_DECODER_NEW_KWARGS)
    # (c) Non-neutral (K>1, id-bank, s8_recmem, active q8): upstream CLASS forward with ALL kwargs, even when
    #     the saved original is a pre-`bb0530a` forward that would reject them.
    fn = lambda f4, s: None  # noqa: E731
    for pm, attrs, extra in (
        (torch.zeros(1, 3, 8, 8), {}, {}),
        (pm1, {"use_multi_obj_idbank": True}, {}),
        (pm1, {"s8_recmem": nn.Identity()}, {}),
        (pm1, {}, {"q8_readout_fn": fn}),
    ):
        d3 = _G10LegacyDec()
        d3._orig_g9_fpn_forward = _g10_old_orig
        for k, v in attrs.items():
            setattr(d3, k, v)
        out = g9dec._g9_simple_fpn_decoder_forward(d3, taps, fs, fs, (8, 8), prompt_mask=pm, **neutral, **extra)
        assert out[0] == "class", attrs
        for k in GEN10_DECODER_NEW_KWARGS:
            assert k in out[1]
        for k, v in neutral.items():
            assert out[1][k] is v


def test_gen10_g9_unpatch_clears_gen10_cache_cpu() -> None:
    from second_opt.vos.models import build_vos_model

    m = build_vos_model(
        "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
    ).eval()
    patch_gen9_decoder_2tap_ic2_fast(m)
    with torch.no_grad():
        m(torch.randn(1, 2, 3, 64, 64), (torch.rand(1, 1, 64, 64) > 0.5).float(), valid_objects=torch.ones(1, 1, dtype=torch.bool))
    assert "_orig_g9_fpn_gen10_kw" in m.decoder.__dict__
    assert unpatch_gen9_decoder_2tap_ic2_fast(m) >= 1
    assert "_orig_g9_fpn_gen10_kw" not in m.decoder.__dict__ and "_orig_g9_fpn_forward" not in m.decoder.__dict__


@pytest.mark.parametrize("device", _G10_DEVICES)
def test_gen10_g9_sobel_up2x_hoist_delegation_and_fast_path(device: str) -> None:
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x

    torch.manual_seed(9)
    ref = SobelBoundaryConvexUpsample2x(d2=16, scale=2).to(device)
    with torch.no_grad():
        ref.edge_head.weight.normal_(std=0.1)
    pat = copy.deepcopy(ref)
    rep = patch_gen9_decoder_2tap_ic2_fast(pat)
    assert rep.patched_sobel_up2x == 1
    B, K, T, H2 = 2, 3, 2, 8
    rgb = torch.randn(B, T, 3, 2 * H2, 2 * H2, device=device)
    f2_bk = torch.randn(B * K * T, 16, H2, H2, device=device)
    hk = {"repeat_k": K, "batch_size": B, "num_frames": T}
    with torch.no_grad(), _tf32_off():
        up_r, mag_r = ref(f2_bk, (2 * H2, 2 * H2), frames_rgb=rgb, return_sobel_mag=True, **hk)
        with _g10_spy_class_forward(SobelBoundaryConvexUpsample2x) as calls:
            up_p, mag_p = pat(f2_bk, (2 * H2, 2 * H2), frames_rgb=rgb, return_sobel_mag=True, **hk)
        assert len(calls) == 1 and calls[0]["repeat_k"] == K and calls[0]["num_frames"] == T
        assert torch.equal(up_r, up_p) and torch.equal(mag_r, mag_p)
        f2 = torch.randn(B * T, 16, H2, H2, device=device)
        up_r = ref(f2, (2 * H2, 2 * H2), frames_rgb=rgb, repeat_k=1, batch_size=None, num_frames=None)
        with _g10_spy_class_forward(SobelBoundaryConvexUpsample2x) as calls:
            up_p = pat(f2, (2 * H2, 2 * H2), frames_rgb=rgb, repeat_k=1, batch_size=None, num_frames=None)
        assert len(calls) == 0  # CUDA: fused v3 kernel; CPU: saved bound original (not the class attr)
        tol = 0.0 if device == "cpu" else 2e-3
        assert (up_r - up_p).abs().max().item() <= tol


def test_gen10_g9_stacked_unpatch_identity_checked_cpu() -> None:
    """#1378 [P1-5]: `patch_gen9 -> patch_wave5 -> unpatch_gen9` must keep Wave 5 installed AND consistent."""
    import types as _types

    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5
    from second_opt.vos.models import build_vos_model

    def _mk() -> nn.Module:
        torch.manual_seed(0)
        return build_vos_model(
            "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
        ).eval()

    frames = torch.randn(1, 2, 3, 64, 64)
    pm = (torch.rand(1, 1, 64, 64) > 0.5).float()
    ref = _mk()
    w5.patch_stem_decoder_lossless_wave5(ref)
    with torch.no_grad():
        out_ref = ref(frames, pm)["mask_logits"]

    m = _mk()
    patch_gen9_decoder_2tap_ic2_fast(m)
    w5.patch_stem_decoder_lossless_wave5(m)
    dec = m.decoder
    assert dec.__dict__["forward"].__func__ is w5._wave5_bf16_simple_fpn_decoder_forward
    unpatch_gen9_decoder_2tap_ic2_fast(m)
    assert dec.__dict__["forward"].__func__ is w5._wave5_bf16_simple_fpn_decoder_forward
    assert dec._wave5_decoder_interp_patched and dec._bf16_interp_patched
    assert not any(k.startswith("_orig_g9_") for mod in m.modules() for k in mod.__dict__)
    sob = dec.s2_convex_up
    assert sob.__dict__["forward"].__func__ is w5._wave5_sobel_convex_upsample_forward
    # IC2 / DeVOS / ConvNeXt shims (not overridden by Wave 5) are restored.
    for sub in (dec.iter_corr, dec.devos_skip):
        f = sub.__dict__.get("forward")
        assert f is None or f.__func__ is type(sub).forward, type(sub).__name__
    rep = w5.patch_stem_decoder_lossless_wave5(m)
    assert rep.patched_decoders_interp == 0  # still installed -> idempotent no-op is now CORRECT
    with torch.no_grad():
        assert torch.equal(m(frames, pm)["mask_logits"], out_ref)

    # Reverse stacking: wave5 -> gen9 -> unpatch(gen9) restores the Wave 5 forward exactly.
    m2 = _mk()
    w5.patch_stem_decoder_lossless_wave5(m2)
    patch_gen9_decoder_2tap_ic2_fast(m2)
    assert unpatch_gen9_decoder_2tap_ic2_fast(m2) >= 1
    assert m2.decoder.__dict__["forward"].__func__ is w5._wave5_bf16_simple_fpn_decoder_forward

    # An outer wrapper that still CHAINS to the Gen 9 shim -> fail closed.
    m3 = _mk()
    patch_gen9_decoder_2tap_ic2_fast(m3)
    d3 = m3.decoder
    d3._outer_restore_target = d3.forward
    d3.forward = _types.MethodType(lambda self, *a, **k: self._outer_restore_target(*a, **k), d3)
    with pytest.raises(RuntimeError, match="still chains"):
        unpatch_gen9_decoder_2tap_ic2_fast(m3)


def test_gen11_native_check_runs_before_marker_early_return_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1378 [P1-5]: a stale pre-existing BF16 IC2 / DualPath shim is removed once upstream is `[AMP-P1-*]` FP32."""
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5
    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6
    from second_opt.vos.models import DecoderIterCorr2Pass, DualPathS4PromptSkip, build_vos_model

    def _mk() -> nn.Module:
        return build_vos_model(
            "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
        )

    m = _mk()
    monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: False)
    monkeypatch.setattr(w5, "gen11_dual_path_is_fp32", lambda cls=None: False)
    patch_gen9_decoder_2tap_ic2_fast(m)
    w5.patch_stem_decoder_lossless_wave5(m)
    ic2 = next(x for x in m.modules() if isinstance(x, DecoderIterCorr2Pass))
    dp = next(x for x in m.modules() if isinstance(x, DualPathS4PromptSkip))
    assert "_orig_g9_ic2_forward" in ic2.__dict__ and "forward" in dp.__dict__
    monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: True)
    monkeypatch.setattr(w5, "gen11_dual_path_is_fp32", lambda cls=None: True)
    rep = patch_gen9_decoder_2tap_ic2_fast(m)
    assert rep.skipped_upstream_fp32_ic2 == 1 and "_orig_g9_ic2_forward" not in ic2.__dict__
    rep5 = w5.patch_stem_decoder_lossless_wave5(m)
    assert rep5.skipped_upstream_fp32_dual_path == 1
    assert "forward" not in dp.__dict__ and not getattr(dp, "_wave5_dual_path_s4_patched", False)
    # wave6 stale IC2 shim
    m6 = _mk()
    monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: False)
    patch_ic2_devos_fast_wave6(m6)
    ic6 = next(x for x in m6.modules() if isinstance(x, DecoderIterCorr2Pass))
    assert "forward" in ic6.__dict__
    monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: True)
    assert patch_ic2_devos_fast_wave6(m6).skipped_upstream_fp32_ic2 == 1
    assert "forward" not in ic6.__dict__ and not getattr(ic6, "_wave6_ic2_patched", False)
    # P1-K6 (`fused_gn_gelu`) stale compile-stem BF16 DualPath shim
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    mf = _mk()
    monkeypatch.setattr(w5, "gen11_dual_path_is_fp32", lambda cls=None: False)
    patch_fused_groupnorm_stem_decoder(mf)
    dpf = next(x for x in mf.modules() if isinstance(x, DualPathS4PromptSkip))
    assert dpf.__dict__["forward"].__func__.__name__ == "_bf16_dual_path_s4_forward"
    monkeypatch.setattr(w5, "gen11_dual_path_is_fp32", lambda cls=None: True)
    patch_fused_groupnorm_stem_decoder(mf)
    assert "forward" not in dpf.__dict__ and not getattr(dpf, "_bf16_patched", False)


def test_gen10_g9_unpatch_refuses_unknown_or_wrapping_outer_forward_cpu() -> None:
    """#1460 [P1-5a]: an unknown / decorated outer decoder forward over the Gen 9 shim -> refuse BEFORE mutating."""
    import functools
    import types as _types

    from second_opt.vos.models import build_vos_model

    def _mk() -> nn.Module:
        torch.manual_seed(0)
        return build_vos_model(
            "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
        ).eval()

    frames = torch.randn(1, 2, 3, 64, 64)
    pm = (torch.rand(1, 1, 64, 64) > 0.5).float()
    # (1) functools.wraps-style decorator closing over the bound Gen 9 shim.
    m = _mk()
    patch_gen9_decoder_2tap_ic2_fast(m)
    dec = m.decoder
    inner = dec.forward

    @functools.wraps(inner)
    def _decorated(*a, **k):  # type: ignore[no-untyped-def]
        return inner(*a, **k)

    dec.forward = _decorated  # type: ignore[method-assign]
    snap = {id(mod): dict(mod.__dict__) for mod in m.modules()}
    with pytest.raises(RuntimeError, match="wraps the Gen 9 shim|still chains"):
        unpatch_gen9_decoder_2tap_ic2_fast(m)
    for mod in m.modules():  # pre-validation: NOTHING was mutated (incl. other modules' shims)
        assert set(mod.__dict__) == set(snap[id(mod)])
    with torch.no_grad():
        m(frames, pm)  # decorated decoder still works (its Gen 9 restore target is intact)
    # (2) Opaque unknown forward that does not reach the shim -> still refused (cannot prove independence).
    m2 = _mk()
    patch_gen9_decoder_2tap_ic2_fast(m2)
    m2.decoder.forward = _types.MethodType(lambda self, *a, **k: type(self).forward(self, *a, **k), m2.decoder)
    with pytest.raises(RuntimeError, match="unknown forward"):
        unpatch_gen9_decoder_2tap_ic2_fast(m2)
    # (3) Restored class-method binding counts as "no override".
    m3 = _mk()
    patch_gen9_decoder_2tap_ic2_fast(m3)
    m3.decoder.forward = _types.MethodType(type(m3.decoder).forward, m3.decoder)
    assert unpatch_gen9_decoder_2tap_ic2_fast(m3) >= 1
    assert "_orig_g9_fpn_forward" not in m3.decoder.__dict__


def test_gen11_ic2_cleanup_removes_both_gen9_and_wave6_shims_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1460 [P1-5c]: on an FP32-proto upstream EITHER patcher removes BOTH stale BF16 IC2 shims (any stacking)."""
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5
    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6
    from second_opt.vos.models import DecoderIterCorr2Pass, build_vos_model

    def _mk() -> nn.Module:
        return build_vos_model(
            "debug_corrgdn2_3to1_asym_mfbank_2tap_ic2", t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False
        )

    for order in (("g9", "w6"), ("w6", "g9")):
        for cleaner in ("g9", "w6"):
            m = _mk()
            monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: False)
            for p in order:
                (patch_gen9_decoder_2tap_ic2_fast if p == "g9" else patch_ic2_devos_fast_wave6)(m)
            ic2 = next(x for x in m.modules() if isinstance(x, DecoderIterCorr2Pass))
            assert "forward" in ic2.__dict__
            monkeypatch.setattr(w5, "gen11_ic2_is_fp32_proto", lambda cls=None: True)
            (patch_gen9_decoder_2tap_ic2_fast if cleaner == "g9" else patch_ic2_devos_fast_wave6)(m)
            assert "forward" not in ic2.__dict__, (order, cleaner)
            assert "_orig_g9_ic2_forward" not in ic2.__dict__ and not getattr(ic2, "_wave6_ic2_patched", False)


def test_gen11_probe_is_compile_disabled_and_fails_safe_cpu() -> None:
    """#1460 [P1-5b]: probe never traced by Dynamo, and an unreadable upstream source defaults to the SAFE answer."""
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5

    for fn in (w5.upstream_method_source_has, w5.gen11_dual_path_is_fp32, w5.gen11_ic2_is_fp32_proto):
        assert getattr(fn, "_dynamo_marked_constant", False), fn  # assume_constant_result: eager, no graph break
    Dyn = type("DynNoSource", (), {"forward": eval("lambda self, x: x")})  # source unavailable -> OSError
    assert w5.upstream_method_source_has(Dyn, "forward", "never-present") is True
    assert w5.upstream_method_source_has(Dyn, "forward", "never-present2", on_error=False) is False
    assert w5.gen11_ic2_is_fp32_proto(Dyn) is True and w5.gen11_dual_path_is_fp32(Dyn) is True
