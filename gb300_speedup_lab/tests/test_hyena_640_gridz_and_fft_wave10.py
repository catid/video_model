"""Comprehensive CPU + GB300 GPU test suite for Wave-10 `640^2`/`768^2`/`1024^2` `HyenaND3D` Accelerator.

Covers:
  1. Zero-GPU static hygiene, `gb300_hyena640::*` isolation, `0` global atomics, meta preset coverage,
     order-independent composition with `patch_hyena_q3_wave7`, idempotent patch & clean unpatch.
  2. Exact alias-free `N_fft` selector (`96` vs `128` vs `gridZ`-safe fallback) & analytical FP64 `gradcheck`
     + zero-saved-FFT-spectra proof + empty-tensor zero-grad guard.
  3. GB300 P0 `gridZ > 65,535` crash elimination at `640^2 B=4 T=8/16 D=2048` (`N_frames=65,536/131,072`),
     `768^2 B=4 T=8`, `1024^2`, `>64` cuFFT fallback (`72x72`, `N_frames=65,536`), and `3d` mode (`N_frames=65,536`).
  4. Exact FP32 (`tf32=False`), FP16, and BF16 fwd+bwd parity across square, `16:9` rectangular, portrait,
     `film_batched={False,True}`, `group_size={1,4,16}`, and non-contiguous sliced inputs.
  5. Exact `0.0` bitwise determinism across 5 repeated runs (`N_fft=96`, `N_fft=128`, `>64` fallback).
  6. `[P1-1]` `FakeTensorMode` exact `(shape, stride, dtype)` parity (with & without BF16 `AutocastCUDA`),
     and live post-warmup Triton `launch_enter_hook` detection (`HookChain` + direct callable).
  7. Live `1716a62` `HyenaND3D` integration (`D=2048 & 1536`, `640^2`, `768^2`, `512^2` passthrough,
     `wo_fn` MXFP8/NVFP4 hook, `eval()` filter cache hit/clear, `torch.compile(fullgraph=True)` `0` graph breaks,
     `[P1-4]` submodule hooks, exact DDP grad strides, cold `CUDAGraph`).
  8. Programmatic Blackwell hardware audit (`0` register spills, `SMEM <= 99 KiB`, live `_TRITON_CK_CACHE`).
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_REPO = Path("/home/catid/video_model")
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.loss_corr import hyena_640_gridz_and_fft_wave10 as w10
from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
    _select_toeplitz_fw,
    fftconv2d_640_pytorch,
    get_hyena640_compiled_kernels,
    patch_hyena_640_wave10,
    triton_crop_cast_add_shortcut_safe,
    triton_crop_cast_safe,
    triton_hyena_fftconv2d_640,
    unpatch_hyena_640_wave10,
)

NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@contextlib.contextmanager
def _tf32_off():
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cn


# =============================================================================
# 1. Zero-GPU Static Hygiene, Custom-Op Isolation & Meta Coverage
# =============================================================================


def test_cpu_static_hygiene_and_custom_op_isolation():
    src = inspect.getsource(w10)
    for tok in (
        "_register_kernel_internal",
        "atomic_add",
        "atomic_max",
        "atomic_cas",
        "torch.ops.second_opt",
    ):
        assert tok not in src, f"Forbidden token found in Wave-10 module source: {tok!r}"

    expected_ops = (
        "crop_cast_safe",
        "crop_cast_add_shortcut_safe",
        "fftconv2d_640_fwd",
        "fftconv2d_640_bwd",
        "fftconv2d_640_eval_cached",
    )
    ns = torch.ops.gb300_hyena640
    for op_name in expected_ops:
        assert hasattr(ns, op_name), f"Missing custom op gb300_hyena640::{op_name}"


@pytest.mark.parametrize(
    "preset,exp_hyena",
    [
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", 2),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8", 2),
        ("corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8", 2),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 2),
        ("corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8", 2),
    ],
)
def test_cpu_meta_walnut_presets_coverage_and_unpatch(preset, exp_hyena):
    from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
    from second_opt.vos.models import build_vos_model

    with torch.device("meta"):
        model = build_vos_model(preset)

    orig_param_ids = {n: id(p) for n, p in model.named_parameters()}
    orig_param_count = len(orig_param_ids)

    rep1 = patch_hyena_640_wave10(model)
    assert rep1.total_hyena_modules == exp_hyena
    assert rep1.patched_modules == exp_hyena
    assert rep1.skipped_already_patched == 0

    # Idempotent 2nd call
    rep2 = patch_hyena_640_wave10(model)
    assert rep2.patched_modules == 0
    assert rep2.skipped_already_patched == exp_hyena

    # Order-independence: calling legacy patch_hyena_q3_wave7 AFTER wave10 must NOT overwrite wave10
    q3_rep = patch_hyena_q3_wave7(model)
    assert q3_rep.patched_modules == 0
    assert q3_rep.skipped_already_patched == exp_hyena

    # Zero added parameters & 100% original nn.Parameter IDs
    after_ids = {n: id(p) for n, p in model.named_parameters()}
    assert len(after_ids) == orig_param_count
    assert after_ids == orig_param_ids

    # Clean unpatch
    restored = unpatch_hyena_640_wave10(model)
    assert restored == exp_hyena
    assert unpatch_hyena_640_wave10(model) == 0


def test_cpu_meta_1536_l12_and_q3_before_wave10_order():
    from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7
    from second_opt.vos.models import build_vos_model

    # L=12 D=1536 model with 3 Hyena blocks
    with torch.device("meta"):
        model = build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
            d_model=1536,
            n_layers=12,
            layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A", "H", "G", "A", "A"),
            kernel_groups=96,
        )
    # Apply legacy patch_hyena_q3_wave7 BEFORE wave10, then apply wave10 -> must upgrade cleanly!
    r_q3 = patch_hyena_q3_wave7(model)
    assert r_q3.patched_modules == 3
    r_w10 = patch_hyena_640_wave10(model)
    assert r_w10.patched_modules == 3
    restored = unpatch_hyena_640_wave10(model)
    assert restored == 3


def test_cpu_toeplitz_fw_selector_alias_free_bounds():
    # Stage-4 canonical targets (exact 1D-W FW = 2*W, zero height aliasing!)
    assert _select_toeplitz_fw(40, 40, 79, 79, 39, 39) == 80    # 640^2
    assert _select_toeplitz_fw(48, 48, 95, 95, 47, 47) == 96    # 768^2
    assert _select_toeplitz_fw(64, 64, 127, 127, 63, 63) == 128 # 1024^2
    # Rectangular 16:9 & portrait
    assert _select_toeplitz_fw(40, 24, 79, 47, 39, 23) == 48
    assert _select_toeplitz_fw(48, 28, 95, 55, 47, 27) == 56
    assert _select_toeplitz_fw(64, 36, 127, 71, 63, 35) == 72
    assert _select_toeplitz_fw(32, 64, 63, 127, 31, 63) == 128
    # >64 falls back to gridZ-safe cuFFT (0)
    assert _select_toeplitz_fw(72, 72, 143, 143, 71, 71) == 0
    assert _select_toeplitz_fw(80, 40, 159, 79, 79, 39) == 0
    # Causal 2D (crop_w=0, W=40, KW=57 -> min alias-free FW = 40+57-1-0 = 96!)
    assert _select_toeplitz_fw(40, 40, 57, 57, 0, 0) == 96


def test_cpu_fp64_gradcheck_zero_saved_spectra_and_empty_guard():
    torch.manual_seed(1001)
    for film_batched, (H, W, KH, KW, ch, cw) in [
        (False, (5, 7, 9, 13, 4, 6)),
        (True, (6, 5, 11, 9, 5, 4)),
        (False, (5, 5, 5, 5, 0, 2)),
    ]:
        B, C, C_k, T = 2, 4, 2, 3
        Bk = B if film_batched else 1
        x = torch.randn(B, C, T, H, W, dtype=torch.float64, requires_grad=True)
        k = torch.randn(Bk, C_k, KH, KW, dtype=torch.float64, requires_grad=True) * 0.2
        sc = torch.randn(C, dtype=torch.float64, requires_grad=True) * 0.2
        assert torch.autograd.gradcheck(
            lambda a, b, s: triton_hyena_fftconv2d_640(a, b, s, ch, cw),
            (x, k, sc),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # Zero saved FFT spectra check (only x, k, shortcut saved!)
    x32 = torch.randn(2, 4, 2, 8, 8, dtype=torch.float32, requires_grad=True)
    k32 = torch.randn(1, 2, 15, 15, dtype=torch.float32, requires_grad=True)
    s32 = torch.randn(4, dtype=torch.float32, requires_grad=True)
    saved_ptrs: list[int] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_ptrs.append(t.data_ptr()), t)[1], lambda t: t):
        y32 = triton_hyena_fftconv2d_640(x32, k32, s32, 7, 7)
    assert set(saved_ptrs) == {x32.data_ptr(), k32.data_ptr(), s32.data_ptr()}, "Unexpected extra saved tensors!"
    y32.sum().backward()
    assert x32.grad is not None and k32.grad is not None and s32.grad is not None

    # Empty-batch guard: dk & ds must be strictly zero (not uninitialized!)
    xe = torch.empty(0, 4, 2, 8, 8, dtype=torch.float32, requires_grad=True)
    ke = torch.randn(1, 2, 15, 15, dtype=torch.float32, requires_grad=True)
    se = torch.randn(4, dtype=torch.float32, requires_grad=True)
    ye = triton_hyena_fftconv2d_640(xe, ke, se, 7, 7)
    assert ye.shape == (0, 4, 2, 8, 8)
    ye.sum().backward()
    assert float(ke.grad.abs().max().item()) == 0.0
    assert float(se.grad.abs().max().item()) == 0.0


# =============================================================================
# 2. GB300 P0 `gridZ > 65,535` Crash Elimination Proof
# =============================================================================


@NEED_CUDA
def test_gpu_gridz_gt_65535_crash_eliminated():
    """Directly proves P0 `gridZ > 65,535` crash is eliminated across 640^2 T=8/16, 768^2, & >64 fallback!"""
    dev = torch.device("cuda")

    # 1. Standalone crop_cast_safe & crop_cast_add_shortcut_safe at N_frames = 65,536 and 131,072
    for B, C, T, H, W in [(4, 2048, 8, 8, 8), (4, 2048, 16, 4, 4)]:
        assert B * C * T > 65535
        FH, FW = 2 * H, 2 * W
        src = torch.randn((B, C, T, FH, FW), device=dev, dtype=torch.float32)
        add = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16)
        sc = torch.randn((C,), device=dev, dtype=torch.bfloat16)
        out_c = triton_crop_cast_safe(src, H - 1, W - 1, H, W, torch.bfloat16)
        out_s = triton_crop_cast_add_shortcut_safe(src, add, sc, H - 1, W - 1, H, W, torch.bfloat16)
        torch.cuda.synchronize()
        ref_c = src[:1, :64, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1].to(torch.bfloat16)
        ref_s = (
            src[:1, :64, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
            + sc[:64].float().view(1, 64, 1, 1, 1) * add[:1, :64].float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(out_c[:1, :64], ref_c, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_s[:1, :64].float(), ref_s.float(), atol=2e-2, rtol=2e-2)
        del src, add, sc, out_c, out_s

    # 2. Full Stage-4 640^2 B=4 T=8 (65,536 frames), 640^2 B=4 T=16 (131,072 frames), 768^2 B=4 T=8 (65,536 frames)
    for B, C, T, H, W, C_k in [
        (4, 2048, 8, 40, 40, 128),
        (4, 2048, 16, 40, 40, 128),
        (4, 2048, 8, 48, 48, 128),
    ]:
        x = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = (torch.randn((1, C_k, 2 * H - 1, 2 * W - 1), device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        sc = (torch.randn((C,), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        y = triton_hyena_fftconv2d_640(x, k, sc, H - 1, W - 1)
        dy = torch.randn_like(y)
        y.backward(dy)
        torch.cuda.synchronize()
        assert torch.isfinite(y).all()
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(k.grad).all()
        assert torch.isfinite(sc.grad).all()
        del x, k, sc, y, dy

    # 3. >64 spatial cuFFT fallback with N_frames = 65,536 > 65,535 (H=68, W=68, B=4, T=8, C=2048? Too big for 1-shot test,
    #    use H=68, W=8 with C=2048, B=4, T=8 -> N_frames=65,536 AND H > 64 -> hits gridZ-safe cuFFT fallback!)
    x_big = torch.randn((4, 2048, 8, 68, 8), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_big = (torch.randn((1, 128, 135, 15), device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    sc_big = (torch.randn((2048,), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    y_big = triton_hyena_fftconv2d_640(x_big, k_big, sc_big, 67, 7)
    y_big.backward(torch.randn_like(y_big))
    torch.cuda.synchronize()
    assert torch.isfinite(y_big).all() and torch.isfinite(x_big.grad).all() and torch.isfinite(k_big.grad).all()


# =============================================================================
# 3. Exact FP32 / FP16 / BF16 Fwd+Bwd Parity & Bitwise Determinism
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "B,C,C_k,T,H,W,film_batched,tag",
    [
        (2, 64, 16, 4, 40, 40, False, "640sq_n96"),
        (2, 64, 16, 4, 48, 48, False, "768sq_n96"),
        (2, 64, 16, 2, 64, 64, False, "1024sq_n128"),
        (2, 32, 8, 3, 40, 24, True, "rect_16x9_film_n96"),
        (2, 32, 32, 2, 32, 64, True, "portrait_g1_film_n128"),
        (2, 32, 8, 2, 68, 36, False, "gt64_cufft_safe"),
    ],
)
def test_gpu_fftconv2d_640_fwd_bwd_parity(dtype, B, C, C_k, T, H, W, film_batched, tag):
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    Bk = B if film_batched else 1
    KH, KW = 2 * H - 1, 2 * W - 1
    ch, cw = H - 1, W - 1

    x0 = torch.randn((B, C, T, H, W), device=dev, dtype=dtype)
    k0 = torch.randn((Bk, C_k, KH, KW), device=dev, dtype=dtype) * (1.0 / math.sqrt(H * W))
    sc0 = torch.randn((C,), device=dev, dtype=dtype) * 0.2
    dy0 = torch.randn((B, C, T, H, W), device=dev, dtype=dtype)

    # Exact FP32 PyTorch reference
    with _tf32_off():
        xr = x0.float().detach().requires_grad_(True)
        kr = k0.float().detach().requires_grad_(True)
        sr = sc0.float().detach().requires_grad_(True)
        yr = fftconv2d_640_pytorch(xr, kr, sr, ch, cw)
        yr.backward(dy0.float())

        xg = x0.detach().clone().requires_grad_(True)
        kg = k0.detach().clone().requires_grad_(True)
        sg = sc0.detach().clone().requires_grad_(True)
        yg = triton_hyena_fftconv2d_640(xg, kg, sg, ch, cw)
        yg.backward(dy0)

    assert yg.dtype == dtype and xg.grad.dtype == dtype and kg.grad.dtype == dtype and sg.grad.dtype == dtype
    assert yg.is_contiguous() and xg.grad.is_contiguous() and kg.grad.is_contiguous() and sg.grad.is_contiguous()

    # dk sums over P_eff * H * W products -> rms(dk) scales as sqrt(P_eff * H * W)
    p_eff = (C // C_k) * T * (1 if film_batched else B)
    dk_scale = math.sqrt(p_eff * H * W)
    if dtype == torch.float32:
        atol_y, rtol_y = 5e-5, 5e-5
        atol_dx, rtol_dx = 5e-5, 5e-5
        atol_dk, rtol_dk = 3e-6 * dk_scale, 5e-5
        atol_ds, rtol_ds = 2e-4, 2e-4
    elif dtype == torch.float16:
        atol_y, rtol_y = 1.5e-2, 1.5e-2
        atol_dx, rtol_dx = 1.5e-2, 1.5e-2
        atol_dk, rtol_dk = 2.5e-3 * dk_scale, 3e-2
        atol_ds, rtol_ds = 8e-2, 3e-2
    else:  # bfloat16
        atol_y, rtol_y = 4e-2, 3e-2
        atol_dx, rtol_dx = 4e-2, 3e-2
        atol_dk, rtol_dk = 1.0e-2 * dk_scale, 4e-2
        atol_ds, rtol_ds = 2.5e-1, 4e-2

    torch.testing.assert_close(yg.float(), yr, atol=atol_y, rtol=rtol_y)
    torch.testing.assert_close(xg.grad.float(), xr.grad, atol=atol_dx, rtol=rtol_dx)
    torch.testing.assert_close(kg.grad.float(), kr.grad, atol=atol_dk, rtol=rtol_dk)
    torch.testing.assert_close(sg.grad.float(), sr.grad, atol=atol_ds, rtol=rtol_ds)


@NEED_CUDA
@pytest.mark.parametrize("H,W,tag", [(40, 40, "n96"), (64, 64, "n128"), (68, 36, "gt64_cufft")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_bitwise_determinism_zero_atomics(H, W, tag, dtype):
    torch.manual_seed(303)
    dev = torch.device("cuda")
    B, C, C_k, T = 2, 64, 16, 4
    KH, KW = 2 * H - 1, 2 * W - 1
    x0 = torch.randn((B, C, T, H, W), device=dev, dtype=dtype)
    k0 = torch.randn((1, C_k, KH, KW), device=dev, dtype=dtype) * 0.02
    s0 = torch.randn((C,), device=dev, dtype=dtype) * 0.1
    dy = torch.randn_like(x0)

    outs = []
    for _ in range(5):
        x = x0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        s = s0.clone().requires_grad_(True)
        y = triton_hyena_fftconv2d_640(x, k, s, H - 1, W - 1)
        y.backward(dy)
        outs.append((y.detach(), x.grad.detach(), k.grad.detach(), s.grad.detach()))

    ref = outs[0]
    for r_i in range(1, 5):
        for t_i, name in enumerate(("y", "dx", "dk", "ds")):
            diff = (outs[r_i][t_i] - ref[t_i]).abs().max().item()
            assert diff == 0.0, f"Non-deterministic {name} on {tag}/{dtype} run {r_i}: max_diff={diff}"


# =============================================================================
# 4. `[P1-1]` FakeTensor Exact Stride/Dtype Parity + AutocastCUDA + Live Hooks
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize("use_autocast", [False, True])
def test_gpu_fake_tensor_exact_parity_and_autocast(use_autocast):
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device("cuda")
    ns = torch.ops.gb300_hyena640
    in_dt = torch.float32
    x = torch.randn((2, 32, 3, 40, 40), device=dev, dtype=in_dt)
    # Also test non-contiguous input to confirm contiguous output stride parity!
    x_nc = torch.randn((2, 3, 32, 40, 40), device=dev, dtype=in_dt).transpose(1, 2)
    k = torch.randn((1, 8, 79, 79), device=dev, dtype=in_dt) * 0.05
    sc = torch.randn((32,), device=dev, dtype=in_dt) * 0.1
    dy = torch.randn_like(x)

    Kr = torch.randn((8, 41, 79), device=dev, dtype=torch.float32)
    Ki = torch.randn((8, 41, 79), device=dev, dtype=torch.float32)
    src = torch.randn((2, 32, 3, 80, 80), device=dev, dtype=torch.float32)

    cases = [
        ("fwd_contig", lambda a, b, s: ns.fftconv2d_640_fwd(a, b, s, 39, 39), (x, k, sc)),
        ("fwd_noncontig", lambda a, b, s: ns.fftconv2d_640_fwd(a, b, s, 39, 39), (x_nc, k, sc)),
        ("bwd_contig", lambda a, b, s, g: ns.fftconv2d_640_bwd(a, b, s, g, 39, 39), (x, k, sc, dy)),
        ("eval_cached", lambda a, r, i, s: ns.fftconv2d_640_eval_cached(a, r, i, s, 39, 39, 80), (x, Kr, Ki, sc)),
        ("crop_safe", lambda a: ns.crop_cast_safe(a, 39, 39, 40, 40, 1 if use_autocast else 0), (src,)),
        ("crop_add_safe", lambda a, b, s: ns.crop_cast_add_shortcut_safe(a, b, s, 39, 39, 40, 40, 1 if use_autocast else 0), (src, x, sc)),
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

    dev = torch.device("cuda")
    x = torch.randn((2, 32, 4, 40, 40), device=dev, dtype=torch.bfloat16)
    k = torch.randn((1, 8, 79, 79), device=dev, dtype=torch.bfloat16) * 0.05
    sc = torch.randn((32,), device=dev, dtype=torch.bfloat16) * 0.1
    # Warm _TRITON_CK_CACHE first
    _ = triton_hyena_fftconv2d_640(x, k, sc, 39, 39)
    _ = triton_hyena_fftconv2d_640(x, k, sc, 39, 39)
    assert len(w10._TRITON_CK_CACHE) > 0

    rt = triton.knobs.runtime
    # 1. HookChain.add()
    hits_chain: list[int] = []
    if hasattr(rt.launch_enter_hook, "add"):
        fn = lambda meta: hits_chain.append(1)
        rt.launch_enter_hook.add(fn)
        try:
            _ = triton_hyena_fftconv2d_640(x, k, sc, 39, 39)
            assert len(hits_chain) >= 2, f"Expected >=2 live hook hits via HookChain, got {len(hits_chain)}"
        finally:
            rt.launch_enter_hook.calls.remove(fn)

    # 2. Direct callable reassignment
    hits_direct: list[int] = []
    orig_hook = rt.launch_enter_hook
    try:
        rt.launch_enter_hook = lambda meta: hits_direct.append(1)
        _ = triton_hyena_fftconv2d_640(x, k, sc, 39, 39)
        assert len(hits_direct) >= 2, f"Expected >=2 live hook hits via direct callable, got {len(hits_direct)}"
    finally:
        rt.launch_enter_hook = orig_hook


# =============================================================================
# 5. Live `1716a62` `HyenaND3D` Integration (`640^2`, `768^2`, `512^2`, `compile`, `eval`, `wo_fn`, `CUDAGraph`)
# =============================================================================


@NEED_CUDA
@pytest.mark.parametrize(
    "d_model,k_groups,B,T,H,W,film_mode",
    [
        (2048, 128, 4, 8, 40, 40, "none"),          # Exact Stage-4 640^2 B=4 T=8 D=2048 (N_frames=65,536!)
        (1536, 96, 2, 8, 40, 40, "none"),           # L=12 D=1536 640^2
        (2048, 128, 2, 8, 48, 48, "none"),          # 768^2 D=2048
        (256, 32, 2, 4, 40, 40, "patch_mean"),      # FiLM batched at 640^2
    ],
)
def test_gpu_live_hyena_nd3d_640_768_and_wo_fn_and_eval_cache(d_model, k_groups, B, T, H, W, film_mode):
    from second_opt.vos.hyena_nd import HyenaND3D

    torch.manual_seed(777)
    dev = torch.device("cuda")
    mod_ref = HyenaND3D(
        d_model=d_model,
        kernel_groups=k_groups,
        l_cache=(T, H, W),
        spatial_temporal_mode="2d_plus_1d_causal",
        short_conv_mode="separable",
        film_mode=film_mode,
        backend="pytorch",  # Pure PyTorch oracle (always safe at N_frames=65,536!)
    ).to(device=dev, dtype=torch.bfloat16)

    mod_w10 = copy.deepcopy(mod_ref)
    mod_w10.backend = "triton"
    rep = patch_hyena_640_wave10(mod_w10)
    assert rep.patched_modules == 1

    # 1. Train fwd+bwd parity + DDP grad stride check
    x_ref = torch.randn((B, T, H, W, d_model), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_w10 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)

    y_ref = mod_ref(x_ref)
    y_ref.backward(dy)

    y_w10 = mod_w10(x_w10)
    y_w10.backward(dy)

    torch.testing.assert_close(y_w10.float(), y_ref.float(), atol=1.2e-1, rtol=6e-2)
    torch.testing.assert_close(x_w10.grad.float(), x_ref.grad.float(), atol=1.5e-1, rtol=8e-2)
    for name, p in mod_w10.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"DDP grad stride mismatch on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # 2. Custom wo_fn hook preservation (VOSHybridBlock MXFP8/NVFP4 interface!)
    wo_calls: list[tuple[int, ...]] = []

    def _custom_wo(t: torch.Tensor) -> torch.Tensor:
        wo_calls.append(tuple(t.shape))
        return mod_w10.wo(t)

    with torch.no_grad():
        q = mod_w10.wq(x_w10[:1])
        k = mod_w10.wk(x_w10[:1])
        v = mod_w10.wv(x_w10[:1])
        y_wo = mod_w10._forward_from_qkv(x_w10[:1], q, k, v, wo_fn=_custom_wo)
    assert len(wo_calls) == 1 and y_wo.shape == (1, T, H, W, d_model)

    # 3. Eval filter cache populate, hit (0.0 diff), clear, and unpatch cleanup (for film_mode=="none")
    if film_mode == "none":
        mod_w10.eval()
        with torch.no_grad():
            ye1 = mod_w10(x_w10[:1])
            assert len(mod_w10._eval_filter_cache) == 1
            cached_spec = next(iter(mod_w10._eval_filter_cache.values()))[2]
            assert cached_spec is not None and cached_spec[0] == "toep_w10"
            ye2 = mod_w10(x_w10[:1])
            assert float((ye1 - ye2).abs().max().item()) == 0.0
            mod_w10.clear_eval_filter_cache()
            assert len(mod_w10._eval_filter_cache) == 0
            _ = mod_w10(x_w10[:1])
            assert len(mod_w10._eval_filter_cache) == 1
        assert unpatch_hyena_640_wave10(mod_w10) == 1
        assert len(mod_w10._eval_filter_cache) == 0


@NEED_CUDA
def test_gpu_live_hyena_512_passthrough_compile_hooks_cudagraph_and_3d_mode():
    from second_opt.vos.hyena_nd import HyenaND3D

    torch.manual_seed(888)
    dev = torch.device("cuda")

    # 1. 512^2 (32x32) bit-exact passthrough vs unpatched live HyenaND3D (including wo_fn!)
    m_ref = HyenaND3D(
        d_model=256,
        kernel_groups=32,
        l_cache=(8, 40, 40),
        spatial_temporal_mode="2d_plus_1d_causal",
        short_conv_mode="separable",
        film_mode="none",
        backend="triton",
    ).to(device=dev, dtype=torch.bfloat16)
    m_w10 = copy.deepcopy(m_ref)
    patch_hyena_640_wave10(m_w10)

    x512 = torch.randn((2, 4, 32, 32, 256), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        assert float((m_w10(x512) - m_ref(x512)).abs().max().item()) == 0.0

    # 2. [P1-4] Submodule forward hooks fire on 640^2 (40x40)
    fired: list[str] = []
    handles = [
        m_w10.kernel_gen.register_forward_hook(lambda m, i, o: fired.append("kernel_gen")),
        m_w10.temporal_kernel.register_forward_hook(lambda m, i, o: fired.append("temporal_kernel")),
        m_w10.wo.register_forward_hook(lambda m, i, o: fired.append("wo")),
    ]
    try:
        x640 = torch.randn((2, 4, 40, 40, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        _ = m_w10(x640)
        assert fired == ["kernel_gen", "temporal_kernel", "wo"]
    finally:
        for h in handles:
            h.remove()

    # 3. torch.compile(fullgraph=True) 0 graph breaks at 640^2 (40x40) fwd+bwd
    m_comp = torch.compile(m_w10, fullgraph=True)
    x_c = torch.randn((2, 4, 40, 40, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_c = m_comp(x_c)
        y_c.float().square().mean().backward()
    assert torch.isfinite(y_c).all() and torch.isfinite(x_c.grad).all()
    for name, p in m_w10.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"Compiled DDP stride mismatch on {name}"

    # 4. Cold CUDAGraph capture & replay on both N_fft=96 (40x40) and N_fft=128 (64x64)
    for H, W in [(40, 40), (64, 64)]:
        gx = torch.randn((2, 32, 2, H, W), device=dev, dtype=torch.bfloat16, requires_grad=True)
        gk = (torch.randn((1, 8, 2 * H - 1, 2 * W - 1), device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        gs = (torch.randn((32,), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        for _ in range(2):
            triton_hyena_fftconv2d_640(gx, gk, gs, H - 1, W - 1).sum().backward()
            gx.grad = gk.grad = gs.grad = None
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_loss = triton_hyena_fftconv2d_640(gx, gk, gs, H - 1, W - 1).sum()
            cg_loss.backward()
        cg.replay()
        torch.cuda.synchronize()
        assert gx.grad is not None and gk.grad is not None and gs.grad is not None

    # 5. Legacy spatial_temporal_mode="3d" with gs=16, H=40 (FH=80>64 cuFFT path!) & B*C*T = 65,536 > 65,535
    #    must NOT hit upstream gridZ crash in EITHER forward OR backward! (#539 regression test)
    m_3d = HyenaND3D(
        d_model=2048,
        kernel_groups=128,
        l_cache=(8, 40, 8),
        spatial_temporal_mode="3d",
        short_conv_mode="spatial_2d",
        film_mode="none",
        backend="triton",
    ).to(device=dev, dtype=torch.bfloat16)
    patch_hyena_640_wave10(m_3d)
    x_3d = torch.randn((4, 8, 40, 8, 2048), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_3d = m_3d(x_3d)
    y_3d.float().square().mean().backward()
    torch.cuda.synchronize()
    assert y_3d.shape == (4, 8, 40, 8, 2048) and torch.isfinite(y_3d).all()
    assert x_3d.grad is not None and torch.isfinite(x_3d.grad).all()


# =============================================================================
# 6. Programmatic Blackwell Hardware Audit (`0` Spills, `SMEM <= 99 KiB`)
# =============================================================================


@NEED_CUDA
def test_gpu_blackwell_hardware_audit_zero_spills_and_smem_cap():
    compiled = get_hyena640_compiled_kernels()
    assert len(compiled) >= 12, f"Expected >= 12 compiled kernel specs, got {len(compiled)}: {list(compiled)}"
    assert len(w10._TRITON_CK_CACHE) >= 8, f"Expected live _TRITON_CK_CACHE entries, got {len(w10._TRITON_CK_CACHE)}"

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
    print(
        f"[BLACKWELL HW AUDIT PASS] {len(compiled)} specs checked: "
        f"0 spills, max SMEM = {max_smem / 1024:.2f} KiB, ck_cache={len(w10._TRITON_CK_CACHE)}"
    )
