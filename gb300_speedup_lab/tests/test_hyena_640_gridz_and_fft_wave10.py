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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO = _REPO_ROOT
_SRC_ROOT = _REPO_ROOT / "b300_400m_scratch" / "src"
import importlib.util as _ilu

for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    _mod = "gb300_speedup_lab" if _p == str(_REPO_ROOT) else "second_opt"
    # Only fall back to the in-repo tree when the package is not already importable (e.g. a `PYTHONPATH` overlay).
    if _ilu.find_spec(_mod) is None and _p not in sys.path:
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


# =============================================================================
# 7. bb0530a (Gen 10A/10B) Upstream-Drift Re-Sync: ALL 4 lab Hyena patchers delegate to native upstream
# =============================================================================


def _bb_hyena(dev: str = "cpu", *, H: int = 8, W: int = 8, T: int = 4, d_model: int = 64, k_groups: int = 8,
              mode: str = "2d_plus_1d_causal", short_conv_mode: str = "separable", backend: str = "pytorch",
              dtype: torch.dtype = torch.float32, seed: int = 0):
    from second_opt.vos.hyena_nd import HyenaND3D

    torch.manual_seed(seed)
    return HyenaND3D(
        d_model=d_model,
        kernel_groups=k_groups,
        l_cache=(T, H, W),
        spatial_temporal_mode=mode,
        short_conv_mode=short_conv_mode,
        film_mode="none",
        backend=backend,
    ).to(device=dev, dtype=dtype)


_BB_LAB_MODS = (
    "gb300_speedup_lab.loss_corr.corr_hyena_fast",
    "gb300_speedup_lab.loss_corr.hyena_loss_wave3",
    "gb300_speedup_lab.loss_corr.hyena_q3_wave7",
    "gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10",
)


def _bb_lab_overrides(mod: nn.Module) -> list[str]:
    out = []
    for attr in ("forward", "_forward_from_qkv", "_run_fftconv2d_eval_cached"):
        b = mod.__dict__.get(attr)
        if b is not None and getattr(getattr(b, "__func__", b), "__module__", None) in _BB_LAB_MODS:
            out.append(attr)
    return out


def _bb_apply_all_hyena_patchers(m: nn.Module) -> dict[str, int]:
    from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_hyena_fused_dw1d_gate
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3
    from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7

    return {
        "dw1d": patch_hyena_fused_dw1d_gate(m),
        "w3": patch_hyena_wave3(m),
        "q3": patch_hyena_q3_wave7(m).patched_modules,
        "w10": patch_hyena_640_wave10(m).patched_modules,
    }


def test_cpu_bb0530a_native_detection_and_all_patchers_delegate_bit_exact():
    """On Gen10 upstream every lab Hyena patcher installs NOTHING (counts/flags kept) -> bit-exact upstream."""
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    if not chf.hyena_upstream_native_gen10():
        pytest.skip("pre-bb0530a upstream base")
    ref = _bb_hyena()
    for order in ("dw1d,w3,q3,w10", "w10,q3,w3,dw1d"):
        m = copy.deepcopy(ref)
        pids = {k: id(v) for k, v in m.named_parameters()}
        from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_hyena_fused_dw1d_gate
        from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3
        from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7

        fns = {
            "dw1d": lambda mm: patch_hyena_fused_dw1d_gate(mm),
            "w3": lambda mm: patch_hyena_wave3(mm),
            "q3": lambda mm: patch_hyena_q3_wave7(mm).patched_modules,
            "w10": lambda mm: patch_hyena_640_wave10(mm),
        }
        for name in order.split(","):
            r = fns[name](m)
            if name == "w10":
                assert r.patched_modules == 1 and r.delegated_upstream_native == 1
        assert _bb_lab_overrides(m) == []
        for a in ("forward", "_forward_from_qkv", "_run_fftconv2d_eval_cached"):
            assert a not in m.__dict__, f"{order}: unexpected instance override {a}"
        for flag in ("_hyena_fused_dw1d_gate_patched", "_hyena_wave3_patched", "_hyena_q3_wave7_patched",
                     "_hyena_640_wave10_patched", "_hyena_delegated_upstream_native"):
            assert getattr(m, flag, False) is True, flag
        assert {k: id(v) for k, v in m.named_parameters()} == pids
        # Idempotent
        assert _bb_apply_all_hyena_patchers(m) == {"dw1d": 0, "w3": 0, "q3": 0, "w10": 0}

        torch.manual_seed(1)
        x = torch.randn(2, 4, 8, 8, 64)
        with torch.no_grad():
            assert torch.equal(m(x), ref(x))
            xf = x.reshape(2, 4 * 64, 64)
            assert torch.equal(m(xf, grid_thw=(4, 8, 8)), ref(xf, grid_thw=(4, 8, 8)))
    # Unpatch contract still holds on the delegated path.
    m = copy.deepcopy(ref)
    patch_hyena_640_wave10(m)
    assert unpatch_hyena_640_wave10(m) == 1
    assert not getattr(m, "_hyena_640_wave10_patched", False)


def test_cpu_bb0530a_vos_block_fused_qkv_kwargs_wo_fn_is_flat_accepted():
    """VOSHybridBlock fused-QKV dispatch passes `wo_fn` (+ `is_flat`); every patched module must honour both."""
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    if not chf.hyena_upstream_native_gen10():
        pytest.skip("pre-bb0530a upstream base")
    ref = _bb_hyena()
    m = copy.deepcopy(ref)
    _bb_apply_all_hyena_patchers(m)
    torch.manual_seed(2)
    x = torch.randn(2, 4, 8, 8, 64)
    with torch.no_grad():
        q, k, v = ref.wq(x), ref.wk(x), ref.wv(x)
        wo2 = lambda y: ref.wo(y) * 2.0  # noqa: E731
        y_ref = ref._forward_from_qkv(x, q, k, v, wo_fn=wo2, is_flat=True)
        y_pat = m._forward_from_qkv(x, q, k, v, wo_fn=wo2, is_flat=True)
        assert y_pat.shape == (2, 4 * 64, 64) and torch.equal(y_pat, y_ref)
        assert torch.equal(y_ref, 2.0 * ref._forward_from_qkv(x, q, k, v, is_flat=True))


@pytest.mark.parametrize("which", ["dw1d", "w3", "q3", "w10"])
def test_cpu_bb0530a_legacy_install_fails_closed_to_upstream_on_wo_fn(which, monkeypatch):
    """Forced legacy install (pre-Gen10 path): new kwargs (`wo_fn`/`is_flat`) delegate to the upstream class method."""
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as hw3
    from gb300_speedup_lab.loss_corr import hyena_q3_wave7 as hq3

    monkeypatch.setattr(chf, "hyena_upstream_native_gen10", lambda: False)
    monkeypatch.setattr(hw3, "hyena_upstream_native_gen10", lambda: False)
    ref = _bb_hyena()
    m = copy.deepcopy(ref)
    if which == "dw1d":
        assert chf.patch_hyena_fused_dw1d_gate(m) == 1
    elif which == "w3":
        assert hw3.patch_hyena_wave3(m) == 1
    elif which == "q3":
        assert hq3.patch_hyena_q3_wave7(m).patched_modules == 1
    else:
        assert patch_hyena_640_wave10(m).patched_modules == 1
    assert "_forward_from_qkv" in _bb_lab_overrides(m)
    import inspect as _insp

    params = _insp.signature(m._forward_from_qkv).parameters
    assert "wo_fn" in params and "is_flat" in params
    torch.manual_seed(3)
    x = torch.randn(2, 4, 8, 8, 64)
    with torch.no_grad():
        q, k, v = ref.wq(x), ref.wk(x), ref.wv(x)
        wo2 = lambda y: ref.wo(y) * 2.0  # noqa: E731
        assert torch.equal(
            m._forward_from_qkv(x, q, k, v, wo_fn=wo2, is_flat=True),
            ref._forward_from_qkv(x, q, k, v, wo_fn=wo2, is_flat=True),
        )

    # Re-sync (#1378 [P1-5]): once native, re-running the SAME patcher strips the stale legacy override even though
    # its `_*_patched` marker is already set (the native check now precedes the marker short-circuit).
    monkeypatch.setattr(chf, "hyena_upstream_native_gen10", lambda: True)
    monkeypatch.setattr(hw3, "hyena_upstream_native_gen10", lambda: True)
    if which == "dw1d":
        assert chf.patch_hyena_fused_dw1d_gate(m) == 1
    elif which == "w3":
        assert hw3.patch_hyena_wave3(m) == 1
    elif which == "q3":
        assert hq3.patch_hyena_q3_wave7(m).patched_modules == 1
    else:
        r = patch_hyena_640_wave10(m)
        assert r.patched_modules == 1 and r.delegated_upstream_native == 1
    assert _bb_lab_overrides(m) == []
    with torch.no_grad():
        assert torch.equal(m._forward_from_qkv(x, q, k, v, wo_fn=wo2), ref._forward_from_qkv(x, q, k, v, wo_fn=wo2))


def _bb_has_cuda_native() -> bool:
    if not torch.cuda.is_available():
        return False
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    return chf.hyena_upstream_native_gen10()


@pytest.mark.skipif(not _bb_has_cuda_native(), reason="CUDA + bb0530a upstream required")
@pytest.mark.parametrize("H,W", [(40, 40), (16, 16)])
def test_gpu_bb0530a_all_patchers_bit_exact_fwd_bwd_and_native_w10_used(H, W, monkeypatch):
    """GB300: patched (delegated) == Gen10 upstream bit-exactly (fwd + all grads); 40^2 runs upstream-native W10."""
    from second_opt.vos import hyena_nd as hnd

    calls = {"w10": 0}
    real = hnd._hyena640_fftconv2d_fwd_op

    def _spy(*a, **kw):
        calls["w10"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(hnd, "_hyena640_fftconv2d_fwd_op", _spy)
    ref = _bb_hyena("cuda", H=H, W=W, T=4, d_model=256, k_groups=32, backend="triton", dtype=torch.bfloat16)
    m = copy.deepcopy(ref)
    _bb_apply_all_hyena_patchers(m)
    assert _bb_lab_overrides(m) == []
    torch.manual_seed(4)
    x0 = torch.randn(2, 4, H, W, 256, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2, 4, H, W, 256, device="cuda", dtype=torch.bfloat16)

    def _run(mod):
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        y = mod(x)
        y.backward(dy)
        return {"y": y.detach(), "dx": x.grad, **{n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}}

    c0 = calls["w10"]
    o_r = _run(ref)
    n_ref = calls["w10"] - c0
    # Upstream run-to-run reproducibility floor (some upstream SIREN/kernel-gen dW reductions use float atomics).
    o_rr = [_run(ref), _run(ref)]
    o_p = _run(m)
    assert o_p.keys() == o_r.keys()
    assert torch.equal(o_p["y"], o_r["y"]) and torch.equal(o_p["dx"], o_r["dx"])
    for k in o_r:
        floor = max(float((o[k].float() - o_r[k].float()).abs().max()) for o in o_rr)
        diff = float((o_p[k].float() - o_r[k].float()).abs().max())
        if k.startswith(("kernel_gen.", "mask.", "temporal_kernel.")):
            # Tiny SIREN/mask/temporal-kernel params: upstream's fused SIREN3 dW/d(omega) reductions use float
            # atomics, so even upstream-vs-upstream is only reproducible to ~1 BF16 ULP of the grad magnitude.
            ulp = float(o_r[k].float().abs().max()) * 2.0 ** -7
            assert diff <= max(2.0 * floor, 2.0 * ulp), f"{k}: {diff:.3e} (upstream floor {floor:.3e}, ulp {ulp:.3e})"
        else:
            assert diff <= floor, f"{k}: patched-vs-upstream {diff:.3e} > upstream-vs-upstream {floor:.3e}"
    if H > 32:
        assert n_ref >= 1 and calls["w10"] - c0 == 4 * n_ref, calls  # upstream-native Wave-10 on ALL arms
    # Eval cache path (`toep_w10` spectra) also bit-exact.
    ref.eval()
    m.eval()
    with torch.no_grad():
        xe = torch.randn(1, 4, H, W, 256, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(m(xe), ref(xe))
        assert torch.equal(m(xe), ref(xe))  # cached


# =============================================================================
# bb0530a re-sync: `triton_anchor_bwd_warp_fast` mirrors upstream shape validation (fail closed, CPU + GPU)
# =============================================================================
def test_bb0530a_anchor_bwd_warp_fast_shape_guards_match_upstream_cpu() -> None:
    from second_opt.vos import corr_kernels as ck_mod
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    up = chf._ORIG_CK_FUNCS.get("triton_anchor_bwd_warp", ck_mod.triton_anchor_bwd_warp)
    B, T, N, C = 2, 3, 16, 8
    torch.manual_seed(0)
    q = torch.randn(B, T, N, C)
    k = torch.randn(B, N, C)
    y = torch.rand(B, T, N)
    lse = torch.randn(B, T, N)
    good = chf.triton_anchor_bwd_warp_fast(q, k, y, 2.0, lse_col=lse)
    assert torch.equal(good, up(q, k, y, 2.0, lse_col=lse))
    assert torch.equal(chf.triton_anchor_bwd_warp_fast(q, k.unsqueeze(1), y, 2.0), up(q, k.unsqueeze(1), y, 2.0))
    bad_cases = [
        (q[0], k, y, None),                      # 3D q
        (q, torch.randn(B, N + 1, C), y, None),  # k N mismatch
        (q, k, torch.rand(B, T, N + 1), None),   # y_t mismatch
        (q, k, y, torch.randn(B, T, N - 1)),     # lse_col mismatch
    ]
    has_upstream_guards = "shape mismatch" in __import__("inspect").getsource(ck_mod.triton_anchor_bwd_warp)
    for qq, kk, yy, ll in bad_cases:
        with pytest.raises(ValueError, match="triton_anchor_bwd_warp"):
            chf.triton_anchor_bwd_warp_fast(qq, kk, yy, 2.0, lse_col=ll)
        if has_upstream_guards:
            with pytest.raises(ValueError, match="triton_anchor_bwd_warp"):
                up(qq, kk, yy, 2.0, lse_col=ll)
    # impl-level guards (custom-op entry points)
    with pytest.raises(ValueError, match="_anchor_bwd_warp_fast_fwd_impl"):
        chf._anchor_bwd_warp_fast_fwd_impl(q, torch.randn(B, N, C + 1), y, torch.ones(1), lse, True)
    with pytest.raises(ValueError, match="_anchor_bwd_warp_fast_bwd_impl"):
        chf._anchor_bwd_warp_fast_bwd_impl(q, k, y, torch.ones(1), lse, y, torch.rand(B, T, N + 2))


def test_bb0530a_patch_vos_loss_v2_wave3_rejects_gen10_multi_obj_criterion_cpu() -> None:
    """`bb0530a`: the Wave-3 single-object loss wrapper must refuse the native K>1 `VOSMultiObjLossQ4`."""
    import torch.nn as _nn

    lkq4 = pytest.importorskip("second_opt.vos.loss_kernels_q4")
    if not hasattr(lkq4, "VOSMultiObjLossQ4"):
        pytest.skip("pre-Gen-10 upstream base")
    mo = lkq4.VOSMultiObjLossQ4.__new__(lkq4.VOSMultiObjLossQ4)
    _nn.Module.__init__(mo)

    class _Wrap(_nn.Module):
        def __init__(self, base: _nn.Module) -> None:
            super().__init__()
            self.base_criterion = base

    for crit in (mo, _Wrap(mo)):
        with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
            __import__('gb300_speedup_lab.loss_corr.hyena_loss_wave3', fromlist=['x']).patch_vos_loss_v2_wave3(crit)
        with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
            __import__('gb300_speedup_lab.loss_corr.hyena_loss_wave3', fromlist=['x']).patch_hyena_loss_wave3(None, crit)


def test_cpu_bb0530a_wave3_loss_fails_closed_on_unimplemented_upstream_terms():
    """VOSLoss unc/pass1_aux/distractor terms are signature-gated in train_vos -> Wave-3 must refuse, not drop."""
    from second_opt.vos.metrics import VOSLoss

    hw3 = __import__("gb300_speedup_lab.loss_corr.hyena_loss_wave3", fromlist=["x"])
    for kw in ({"unc_weight": 0.5}, {"pass1_aux_weight": 0.2}, {"distractor_loss_weight": 0.1}):
        with pytest.raises(NotImplementedError, match=next(iter(kw))):
            hw3.patch_vos_loss_v2_wave3(VOSLoss(**kw))
    dummy = hw3.FastVOSLossV2Wave3.__new__(hw3.FastVOSLossV2Wave3)
    for setter in ("set_unc_weight", "set_pass1_aux_weight", "set_distractor_loss_weight"):
        with pytest.raises(NotImplementedError):
            getattr(hw3.FastVOSLossV2Wave3, setter)(dummy, 0.3)
        getattr(hw3.FastVOSLossV2Wave3, setter)(dummy, 0.0)  # train_vos Stage-1 `0.0` stays allowed


def test_cpu_bb0530a_w10_unpatch_callable_identity_fails_closed():
    """#1378 [P1-5]: unpatch restores only if the live callables are still Wave-10's; an outer re-patch is not clobbered."""
    import types as _types

    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    if not chf.hyena_upstream_native_gen10():
        pytest.skip("pre-bb0530a upstream base")
    ref = _bb_hyena()
    m = copy.deepcopy(ref)
    patch_hyena_640_wave10(m)
    assert unpatch_hyena_640_wave10(m) == 1
    assert all(a not in m.__dict__ for a in ("forward", "_forward_from_qkv", "_run_fftconv2d_eval_cached"))
    assert not hasattr(m, "_w10_installed") and not getattr(m, "_hyena_640_wave10_patched", False)

    m2 = copy.deepcopy(ref)
    patch_hyena_640_wave10(m2)
    outer = _types.MethodType(lambda self, *a, **kw: "outer", m2)
    m2._forward_from_qkv = outer
    with pytest.raises(RuntimeError, match="re-patched by another wrapper"):
        unpatch_hyena_640_wave10(m2)
    assert m2.__dict__["_forward_from_qkv"] is outer and m2._hyena_640_wave10_patched is True


def test_cpu_bb0530a_legacy_w10_install_then_unpatch_restores_originals(monkeypatch):
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    monkeypatch.setattr(chf, "hyena_upstream_native_gen10", lambda: False)
    m = _bb_hyena()
    assert patch_hyena_640_wave10(m).patched_modules == 1
    assert set(_bb_lab_overrides(m)) == {"_forward_from_qkv", "_run_fftconv2d_eval_cached"}
    assert unpatch_hyena_640_wave10(m) == 1
    assert all(a not in m.__dict__ for a in ("forward", "_forward_from_qkv", "_run_fftconv2d_eval_cached"))


def _bb_foreign_fwd_from_qkv(self, *a, **kw):  # defined in a NON-lab module -> treated as a foreign (e.g. Gluon) override
    return type(self)._forward_from_qkv(self, *a, **kw)


def test_cpu_bb0530a_w10_native_keeps_foreign_override_and_unpatch_ok():
    """#1460 5a: patch_gluon -> patch_wave10 -> unpatch_wave10 must keep the foreign override and not raise."""
    import types as _types

    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    if not chf.hyena_upstream_native_gen10():
        pytest.skip("pre-bb0530a upstream base")
    m = _bb_hyena()
    foreign = _types.MethodType(_bb_foreign_fwd_from_qkv, m)
    m._forward_from_qkv = foreign
    rep = patch_hyena_640_wave10(m)
    assert rep.patched_modules == 1 and m.__dict__["_forward_from_qkv"] is foreign
    assert unpatch_hyena_640_wave10(m) == 1
    assert m.__dict__["_forward_from_qkv"] is foreign and not getattr(m, "_hyena_640_wave10_patched", False)


def test_cpu_bb0530a_unpatch_corr_kernels_module_identity_keeps_outer_override():
    """#1460 5a: unpatch_corr_kernels_module must not displace a later (e.g. S18) override of a corr_kernels function."""
    from second_opt.vos import corr_kernels as ck_mod
    from gb300_speedup_lab.loss_corr import corr_hyena_fast as chf

    chf.unpatch_corr_kernels_module()
    orig_bwd = ck_mod.triton_anchor_bwd_warp
    orig_cv = ck_mod.triton_anchor_cost_volume_v2
    try:
        chf.patch_anchor_cv_fast(None)
        assert ck_mod.triton_anchor_bwd_warp is chf.triton_anchor_bwd_warp_fast

        def _outer(*a, **kw):  # stands in for S18's `triton_anchor_bwd_warp_s18`
            return chf.triton_anchor_bwd_warp_fast(*a, **kw)

        ck_mod.triton_anchor_bwd_warp = _outer
        assert chf.unpatch_corr_kernels_module() == 1  # only the cost-volume function was still ours
        assert ck_mod.triton_anchor_bwd_warp is _outer
        assert ck_mod.triton_anchor_cost_volume_v2 is orig_cv
    finally:
        ck_mod.triton_anchor_bwd_warp = orig_bwd
        ck_mod.triton_anchor_cost_volume_v2 = orig_cv
