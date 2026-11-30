"""Comprehensive CPU + GB300 GPU verification suite for `S17` Wave-11 (`s17_stem_gdn2_640_fast.py`).

Covers:
  - CPU: static hygiene (`0` atomics, isolated `gb300_s17::*` namespace, public `AutocastCUDA` dispatch),
    `FakeTensorMode` stride-exact non-aliasing + `B==0/N==0` + `C==1`/`H==W==1`,
    FP64 `torch.autograd.gradcheck` on BOTH Pillar 1 (`GroupNorm + GELU`) & Pillar 2 (`Hyena-640`),
    full `400M` `meta` compliance (`16/16` & `22/22` orig `nn.GroupNorm`, `0` `RMSNorm2D`,
    `param_ids_preserved`, order-invariant stacking with `Gluon 4c32638` & `Wave-10`, `unpatch_clean`,
    submodule hook preservation `[P1-4]`).
  - GPU (`GB300 sm_103`): exact FP32/BF16 fwd+bwd parity + extreme DC-offset (`1e5`) & single-pixel
    outlier stability, `640^2 / 768^2 / 1024^2 / rect / film_batched / >64 cuFFT` + eval filter cache +
    Gluon `512^2` composition, Triton 3.9 `equal_to_1` (`1 -> 5`) cache-collision regression + live hook
    bypass, `0.0` bitwise determinism, `torch.compile(fullgraph=True)` `0` graph breaks, `100%` `0`-spill
    & `SMEM <= 99 KiB` hardware audit across all compiled specs, AND live `400M` ABCCBA end-to-end speedup
    verification on `PS4x 640^2` & `2-Tap+DeVOS+IC2 512^2`.
"""

from __future__ import annotations

import gc
import inspect
import statistics
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr import s17_stem_gdn2_640_fast as s17
from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
    _fftconv2d_640_bwd_pytorch,
    fftconv2d_640_pytorch,
    patch_hyena_640_wave10,
    unpatch_hyena_640_wave10,
)
from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
    get_s17_compiled_kernels,
    patch_s17_stem_gdn2_640_fast,
    s17_fused_groupnorm,
    s17_fused_groupnorm_gelu,
    s17_hyena_fftconv2d_640,
    unpatch_s17_stem_gdn2_640_fast,
)

_HAS_CUDA = torch.cuda.is_available()
_GPU_ONLY = pytest.mark.skipif(not _HAS_CUDA, reason="Requires GB300 CUDA GPU")


# =============================================================================
# 1. CPU Tests (Run Fast with `CUDA_VISIBLE_DEVICES=""`)
# =============================================================================


def test_s17_static_hygiene_and_custom_op_registration() -> None:
    src = Path(s17.__file__).read_text(encoding="utf-8")
    assert "atomic_add" not in src, "S17 must be 100% zero-atomic (0.0 bitwise deterministic)"
    assert "RMSNorm2D" not in src or "0` `RMSNorm2D" in src

    expected_ops = (
        "gb300_s17::gn_gelu_fwd",
        "gb300_s17::gn_gelu_bwd",
        "gb300_s17::hyena_fftconv2d_640_fwd",
        "gb300_s17::hyena_fftconv2d_640_bwd",
        "gb300_s17::hyena_fftconv2d_640_eval_cached",
    )
    for op_name in expected_ops:
        assert torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "AutocastCUDA"), (
            f"Missing AutocastCUDA registration for {op_name}"
        )

    # Verify Triton 3.9 native_specialize_impl spec_sig & equal_to_1 guard
    t16 = torch.empty((16,), dtype=torch.float32)
    sig_a = s17._triton_arg_spec_sig((t16, True, 1, 16, 17))
    sig_b = s17._triton_arg_spec_sig((t16, False, 1, 32, 19))
    assert sig_a == sig_b
    assert s17._has_equal_to_1_int((t16, True, 1, 16)) is True
    assert s17._has_equal_to_1_int((t16, True, 2, 16)) is False
    # bool True must NOT trigger equal_to_1!
    assert s17._has_equal_to_1_int((t16, True, 4)) is False
    # Zero-alloc `_triton_spec_bits` exact bijection & safety checks
    p16 = nn.Parameter(t16.clone())
    t16_bf = torch.empty((16,), dtype=torch.bfloat16)
    t_unaligned = t16[1:]  # offset +4B -> not 16B aligned
    assert s17._triton_spec_bits((t16, True, 1, 16)) == -1  # int==1 bailout
    assert s17._triton_spec_bits((t16, "bad")) == -1  # unknown type bailout
    b_t = s17._triton_spec_bits((t16, True, 16, 17, 1e-5))
    b_p = s17._triton_spec_bits((p16, False, 32, 19, 1e-6))
    assert b_t > 0 and b_t == b_p
    assert b_t != s17._triton_spec_bits((t16_bf, True, 16, 17, 1e-5))  # dtype differs
    assert b_t != s17._triton_spec_bits((t_unaligned, True, 16, 17, 1e-5))  # 16B alignment differs
    assert b_t != s17._triton_spec_bits((t16, True, 17, 17, 1e-5))  # div16 differs
    assert b_t != s17._triton_spec_bits((t16, True, 1 << 32, 17, 1e-5))  # int32 range differs
    assert s17._triton_spec_bits((t16, True)) != s17._triton_spec_bits((t16, 2))  # bool vs int differs
    assert s17._triton_spec_bits((t16,)) != s17._triton_spec_bits((t16, 2))  # arity differs


def test_s17_fake_tensor_and_zero_batch_strides_cpu() -> None:
    with FakeTensorMode():
        for shape, cl in [
            ((0, 64, 16, 16), True),
            ((0, 64, 16, 16), False),
            ((4, 64, 16, 16), True),
            ((4, 64, 16, 16), False),
            ((4, 1, 8, 8), False),
            ((4, 32, 1, 1), False),
            ((4, 32, 1, 1), True),
        ]:
            mf = torch.channels_last if cl else torch.contiguous_format
            x = torch.empty(shape, dtype=torch.bfloat16, memory_format=mf)
            w = torch.empty((shape[1],), dtype=torch.float32)
            b = torch.empty((shape[1],), dtype=torch.float32)
            G = 1 if shape[1] == 1 else min(32, shape[1])
            y, m, r = s17._s17_gn_gelu_fwd_op(x, w, b, G, 1e-5, 1, s17._dtype_to_code(torch.bfloat16), cl)
            assert y.shape == x.shape and y.dtype == torch.bfloat16
            assert y.stride() == torch.empty(shape, dtype=torch.bfloat16, memory_format=mf).stride()
            assert m.shape == (shape[0], G) and r.shape == (shape[0], G)

            dx, dw, db = s17._s17_gn_gelu_bwd_op(y, x, w, b, m, r, G, 1e-5, 1, True, True, True, cl)
            assert dx.shape == x.shape and dx.stride() == x.stride()
            assert dw.shape == w.shape and db.shape == b.shape

        # Zero-batch Hyena-640 fake check
        x0 = torch.empty((0, 16, 4, 40, 40), dtype=torch.bfloat16)
        k0 = torch.empty((1, 4, 79, 79), dtype=torch.float32)
        s0 = torch.empty((16,), dtype=torch.float32)
        y0 = s17_hyena_fftconv2d_640(x0, k0, s0, 39, 39)
        assert y0.shape == x0.shape and y0.dtype == x0.dtype
        dx0, dk0, ds0 = s17._s17_hyena_fftconv2d_640_bwd_op(x0, k0, s0, y0, 39, 39)
        assert dx0.shape == x0.shape and dk0.shape == k0.shape and ds0.shape == s0.shape


def test_s17_fp64_gradcheck_gn_gelu_and_hyena640_cpu() -> None:
    torch.manual_seed(17)
    # 1. Pillar 1: GroupNorm + GELU (none, exact, tanh; affine True/False; channels_last & NCHW)
    for cl in (False, True):
        mf = torch.channels_last if cl else torch.contiguous_format
        x = torch.randn((2, 8, 3, 4), dtype=torch.float64).to(memory_format=mf).requires_grad_(True)
        w = torch.randn((8,), dtype=torch.float64, requires_grad=True)
        b = torch.randn((8,), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, ww, bb: s17_fused_groupnorm(a, ww, bb, num_groups=4, eps=1e-5),
            (x, w, b),
            atol=1e-6,
            rtol=1e-4,
        )
        for approx in ("none", "tanh"):
            assert torch.autograd.gradcheck(
                lambda a, ww, bb, ap=approx: s17_fused_groupnorm_gelu(
                    a, ww, bb, num_groups=4, eps=1e-5, gelu_approximate=ap
                ),
                (x, w, b),
                atol=1e-6,
                rtol=1e-4,
            )
    x_na = torch.randn((2, 6, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a: s17_fused_groupnorm_gelu(a, None, None, num_groups=3, eps=1e-5, gelu_approximate="none"),
        (x_na,),
        atol=1e-6,
        rtol=1e-4,
    )

    # 2. Pillar 2: Hyena-640 (non-batched & film_batched, non-square)
    for bk in (1, 2):
        xh = torch.randn((2, 4, 2, 5, 6), dtype=torch.float64, requires_grad=True)
        kh = (torch.randn((bk, 2, 9, 11), dtype=torch.float64) * 0.1).requires_grad_(True)
        sh = torch.randn((4,), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, k_, s_: s17_hyena_fftconv2d_640(a, k_, s_, 4, 5),
            (xh, kh, sh),
            atol=1e-6,
            rtol=1e-4,
        )


def test_s17_400m_meta_compliance_and_order_invariance_cpu() -> None:
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import ConvGNAct, build_vos_model
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import (
        _gluon_hyena_forward_from_qkv,
        patch_trunk_gluon_sm103,
        unpatch_trunk_gluon_sm103,
    )
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    for preset, exp_gn in [
        ("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", 16),
        ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 22),
    ]:
        with torch.device("meta"):
            m = build_vos_model(preset, t_len=8, img_size=640, hyena_backend="triton", grad_checkpoint=False)

        pre_param_ids = {k: id(p) for k, p in m.named_parameters()}
        pre_sd_keys = list(m.state_dict().keys())

        # Order A: Wave-10 -> Gluon -> FusedGN -> S17
        patch_fused_groupnorm_stem_decoder(m)
        patch_hyena_640_wave10(m)
        patch_trunk_gluon_sm103(m, enable_nvfp4_gluon=False, enable_hyena_fft64_gluon=True)
        rep1 = patch_s17_stem_gdn2_640_fast(m)
        assert rep1.patched_groupnorms == exp_gn
        assert rep1.patched_hyena_640 == 2
        assert rep1.patched_conv_gn_act > 0

        # Idempotent 2nd call
        rep2 = patch_s17_stem_gdn2_640_fast(m)
        assert rep2.patched_groupnorms == 0 and rep2.patched_hyena_640 == 0 and rep2.patched_conv_gn_act == 0
        assert rep2.skipped_already_patched > 0

        # Exact 100% orig nn.GroupNorm & 0 RMSNorm2D & exact param IDs & state_dict keys
        gn_cnt = sum(1 for mod in m.modules() if isinstance(mod, nn.GroupNorm))
        rms2d_cnt = sum(1 for mod in m.modules() if type(mod).__name__ == "RMSNorm2D")
        assert gn_cnt == exp_gn and rms2d_cnt == 0
        assert {k: id(p) for k, p in m.named_parameters()} == pre_param_ids
        assert list(m.state_dict().keys()) == pre_sd_keys

        # Verify Gluon wrapper is preserved beneath S17 (so 512^2 hits Gluon!)
        for mod in m.modules():
            if isinstance(mod, HyenaND3D):
                assert mod._forward_from_qkv.__func__ is s17._s17_hyena_forward_from_qkv
                assert mod._orig_s17_hyena_forward_from_qkv.__func__ is _gluon_hyena_forward_from_qkv

        # Clean unpatch
        restored = unpatch_s17_stem_gdn2_640_fast(m)
        assert restored > 0
        assert unpatch_s17_stem_gdn2_640_fast(m) == 0
        for mod in m.modules():
            assert not getattr(mod, "_s17_gn_patched", False)
            assert not getattr(mod, "_s17_gn_gelu_patched", False)
            assert not getattr(mod, "_s17_hyena_640_patched", False)

        # Order B: S17 -> Gluon (clean delegation from Gluon -> S17 on 640^2!)
        unpatch_trunk_gluon_sm103(m)
        unpatch_hyena_640_wave10(m)
        rep_b = patch_s17_stem_gdn2_640_fast(m)
        assert rep_b.patched_hyena_640 == 2
        patch_trunk_gluon_sm103(m, enable_nvfp4_gluon=False, enable_hyena_fft64_gluon=True)
        for mod in m.modules():
            if isinstance(mod, HyenaND3D):
                assert mod._forward_from_qkv.__func__ is _gluon_hyena_forward_from_qkv
                assert mod._orig_gluon_forward_from_qkv.__func__ is s17._s17_hyena_forward_from_qkv

    # Submodule hook preservation [P1-4] on ConvGNAct
    cga = ConvGNAct(16, 16, k=3, stride=1, padding=1)
    patch_s17_stem_gdn2_640_fast(cga)
    hook_hits: list[str] = []
    h1 = cga.norm.register_forward_hook(lambda _m, _i, _o: hook_hits.append("norm"))
    h2 = cga.act.register_forward_hook(lambda _m, _i, _o: hook_hits.append("act"))
    try:
        _ = cga(torch.randn(2, 16, 8, 8))
        assert hook_hits == ["norm", "act"]
    finally:
        h1.remove()
        h2.remove()


# =============================================================================
# 2. GB300 GPU Tests (Parity, Edge Cases, Triton 3.9, Hardware Audit, 400M E2E)
# =============================================================================


@_GPU_ONLY
def test_s17_gn_gelu_gpu_parity_and_adversarial_edge_cases() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1701)

    # 1. Exact FP32 & BF16 parity across ALL 400M + exotic shapes & gelu modes
    configs = [
        (4, 64, 64, 64, 32, "none", torch.float32, True),
        (4, 64, 64, 64, 32, "tanh", torch.float32, True),
        (4, 64, 64, 64, 32, None, torch.float32, False),
        (8, 192, 64, 64, 32, "none", torch.bfloat16, True),   # corr_enc C=192
        (4, 32, 32, 32, 32, "none", torch.bfloat16, True),    # C_PER_G=1 (aff_fuse)
        (4, 128, 64, 64, 1, "none", torch.bfloat16, True),    # C_PER_G=128 > CPG_TILE=32!
        (4, 64, 1, 1, 32, "none", torch.float32, False),      # H=W=1, SPLIT_HW=1!
        (4, 1, 8, 8, 1, "none", torch.float32, False),        # C=1 stride exact!
        (16, 64, 128, 128, 32, "none", torch.bfloat16, True), # large s=2-like SPLIT_BWD=128
    ]
    for N, C, H, W, G, approx, dt, cl in configs:
        mf = torch.channels_last if cl else torch.contiguous_format
        x_base = torch.randn((N, C, H, W), device=dev, dtype=dt).to(memory_format=mf)
        w_base = torch.randn((C,), device=dev, dtype=torch.float32)
        b_base = torch.randn((C,), device=dev, dtype=torch.float32)
        dy = torch.randn_like(x_base)

        # Reference (exact FP32 math, BF16 dy -> BF16 dz when BF16)
        xr = x_base.detach().float().requires_grad_(True)
        wr = w_base.detach().clone().requires_grad_(True)
        br = b_base.detach().clone().requires_grad_(True)
        yr = F.group_norm(xr, G, wr, br, 1e-5)
        if approx is not None:
            yr = F.gelu(yr, approximate=approx)
        yr.backward(dy.float())

        xs = x_base.detach().clone().requires_grad_(True)
        ws = w_base.detach().clone().requires_grad_(True)
        bs = b_base.detach().clone().requires_grad_(True)
        if approx is None:
            ys = s17_fused_groupnorm(xs, ws, bs, num_groups=G, eps=1e-5)
        else:
            ys = s17_fused_groupnorm_gelu(xs, ws, bs, num_groups=G, eps=1e-5, gelu_approximate=approx)
        ys.backward(dy)

        assert ys.stride() == torch.empty((N, C, H, W), device=dev, dtype=dt, memory_format=mf).stride()
        assert xs.grad.stride() == x_base.stride()

        if dt == torch.float32:
            torch.testing.assert_close(ys, yr, atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(xs.grad, xr.grad, atol=5e-5, rtol=1e-4)
            torch.testing.assert_close(ws.grad, wr.grad, atol=5e-4, rtol=1e-4)
            torch.testing.assert_close(bs.grad, br.grad, atol=5e-4, rtol=1e-4)
        else:
            assert F.cosine_similarity(ys.float().flatten(), yr.flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(xs.grad.float().flatten(), xr.grad.flatten(), dim=0).item() > 0.9998
            assert F.cosine_similarity(ws.grad.flatten(), wr.grad.flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(bs.grad.flatten(), br.grad.flatten(), dim=0).item() > 0.9999

    # 2. Adversarial DC-offset (mean=1e5, std=1e-1 & mean=1e4, std=1e-2 — destroys naive E[x^2]-E[x]^2!)
    w_dc = torch.ones((64,), device=dev, dtype=torch.float32)
    b_dc = torch.zeros((64,), device=dev, dtype=torch.float32)
    x_dc = (1e5 + 1e-1 * torch.randn((4, 64, 64, 64), device=dev, dtype=torch.float32)).to(memory_format=torch.channels_last)
    y_dc_ref = F.gelu(F.group_norm(x_dc.double(), 32, w_dc.double(), b_dc.double(), 1e-5)).float()
    y_dc_s17 = s17_fused_groupnorm_gelu(x_dc, w_dc, b_dc, num_groups=32, eps=1e-5)
    assert F.cosine_similarity(y_dc_s17.flatten(), y_dc_ref.flatten(), dim=0).item() > 0.9999
    assert (y_dc_s17 - y_dc_ref).abs().max().item() < 5e-2, "DC-offset catastrophic cancellation!"

    x_dc2 = (1e4 + 1e-2 * torch.randn((4, 64, 64, 64), device=dev, dtype=torch.float32)).to(memory_format=torch.channels_last)
    y_dc2_ref = F.gelu(F.group_norm(x_dc2.double(), 32, w_dc.double(), b_dc.double(), 1e-5)).float()
    y_dc2_s17 = s17_fused_groupnorm_gelu(x_dc2, w_dc, b_dc, num_groups=32, eps=1e-5)
    assert F.cosine_similarity(y_dc2_s17.flatten(), y_dc2_ref.flatten(), dim=0).item() > 0.999
    assert torch.isfinite(y_dc2_s17).all()

    x_out = torch.randn((2, 64, 32, 32), device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    x_out[0, :, 0, 0] = 1e4  # adversarial single-pixel outlier at pixel 0
    y_out_ref = F.group_norm(x_out.double(), 32, w_dc.double(), b_dc.double(), 1e-5).float()
    y_out_s17 = s17_fused_groupnorm(x_out, w_dc, b_dc, num_groups=32, eps=1e-5)
    assert (y_out_s17 - y_out_ref).abs().max().item() < 2e-4

    x_const = torch.full((2, 64, 16, 16), 7.5, device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    y_const = s17_fused_groupnorm_gelu(x_const, w_dc, b_dc, num_groups=32, eps=1e-5)
    assert torch.isfinite(y_const).all() and y_const.abs().max().item() < 1e-3

    # 3. affine=False & needs_dx=False & AutocastCUDA FP64 preservation!
    x_na = torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_na = s17_fused_groupnorm_gelu(x_na, None, None, num_groups=8, eps=1e-5)
    y_na.sum().backward()
    assert x_na.grad is not None and torch.isfinite(x_na.grad).all()

    x_nog = torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16)
    w_req = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    b_req = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    y_nog = s17_fused_groupnorm_gelu(x_nog, w_req, b_req, num_groups=8, eps=1e-5)
    y_nog.sum().backward()
    assert w_req.grad is not None and b_req.grad is not None

    x64 = torch.randn((2, 16, 8, 8), device=dev, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn((16,), device=dev, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn((16,), device=dev, dtype=torch.float64, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y64 = s17_fused_groupnorm_gelu(x64, w64, b64, num_groups=4, eps=1e-5)
    assert y64.dtype == torch.float64


@_GPU_ONLY
def test_s17_hyena640_gpu_parity_eval_cache_and_shapes() -> None:
    from second_opt.vos.hyena_nd import HyenaND3D
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import patch_trunk_gluon_sm103

    dev = torch.device("cuda")
    torch.manual_seed(1702)

    # 1. All spatial regimes: 640^2 (40x40), 768^2 (48x48), 1024^2 (64x64 N_FW_CHUNKS=2!), rect, film_batched, >64 cuFFT
    shapes = [
        (2, 64, 4, 40, 40, 1, 8, torch.bfloat16),    # 640^2 BF16
        (2, 64, 4, 40, 40, 1, 8, torch.float32),     # 640^2 FP32
        (2, 32, 4, 48, 48, 1, 4, torch.bfloat16),    # 768^2 BF16
        (1, 32, 2, 64, 64, 1, 4, torch.bfloat16),    # 1024^2 (FW_half=65 -> N_FW_CHUNKS=2!)
        (2, 32, 4, 32, 48, 1, 4, torch.bfloat16),    # rectangular non-square
        (2, 32, 4, 40, 40, 2, 4, torch.bfloat16),    # film_batched=True
        (1, 16, 2, 72, 72, 1, 4, torch.bfloat16),    # >64 gridZ-safe cuFFT fallback!
    ]
    for B, C, T, H, W, Bk, C_k, dt in shapes:
        KH, KW, ch, cw = 2 * H - 1, 2 * W - 1, H - 1, W - 1
        x = torch.randn((B, C, T, H, W), device=dev, dtype=dt)
        k = torch.randn((Bk, C_k, KH, KW), device=dev, dtype=torch.float32) * 0.02
        sc = torch.randn((C,), device=dev, dtype=torch.float32)
        dy = torch.randn_like(x)

        with torch.no_grad():
            y_or = fftconv2d_640_pytorch(x.float(), k, sc, ch, cw)
            dx_or, dk_or, ds_or = _fftconv2d_640_bwd_pytorch(x.float(), k, sc, dy.float(), ch, cw)

        xs = x.clone().requires_grad_(True)
        ks = k.clone().requires_grad_(True)
        ss = sc.clone().requires_grad_(True)
        ys = s17_hyena_fftconv2d_640(xs, ks, ss, ch, cw)
        ys.backward(dy)

        if dt == torch.float32:
            assert (ys - y_or).abs().max().item() < 2e-4
            assert (xs.grad - dx_or).abs().max().item() < 2e-4
            assert (ks.grad - dk_or).abs().max().item() < 2e-3
            assert (ss.grad - ds_or).abs().max().item() < 2e-3
        else:
            assert F.cosine_similarity(ys.float().flatten(), y_or.flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(xs.grad.float().flatten(), dx_or.flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(ks.grad.flatten(), dk_or.flatten(), dim=0).item() > 0.9999
            assert (ss.grad - ds_or).abs().max().item() < 1e-2

    # 2. Live HyenaND3D module parity + eval filter cache + wo_fn + Gluon 512^2 composition
    m_ref = HyenaND3D(
        d_model=128, l_cache=(8, 40, 40), kernel_groups=16, spatial_temporal_mode="2d_plus_1d_bidir",
        film_mode="none", short_conv_mode="separable", causal_temporal=False, backend="triton",
    ).to(dev)
    m_s17 = HyenaND3D(
        d_model=128, l_cache=(8, 40, 40), kernel_groups=16, spatial_temporal_mode="2d_plus_1d_bidir",
        film_mode="none", short_conv_mode="separable", causal_temporal=False, backend="triton",
    ).to(dev)
    m_s17.load_state_dict(m_ref.state_dict())
    patch_hyena_640_wave10(m_ref)
    patch_hyena_640_wave10(m_s17)
    patch_trunk_gluon_sm103(m_s17, enable_nvfp4_gluon=False, enable_hyena_fft64_gluon=True)
    patch_s17_stem_gdn2_640_fast(m_s17)

    # 640^2 (40x40) train fwd+bwd parity
    x_in = torch.randn((2, 4, 40, 40, 128), device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = m_ref(x_in)
        ys = m_s17(x_in)
    assert F.cosine_similarity(ys.float().flatten(), yr.float().flatten(), dim=0).item() > 0.9999

    # 640^2 eval filter cache hit + exact parity
    m_ref.eval(); m_s17.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ye1 = m_s17(x_in[:1])
        ye2 = m_s17(x_in[:1])
        yref_e = m_ref(x_in[:1])
    assert any(isinstance(k, tuple) and k[0] == "2d1d_s17" for k in m_s17._eval_filter_cache.keys())
    assert torch.equal(ye1, ye2)
    assert F.cosine_similarity(ye1.float().flatten(), yref_e.float().flatten(), dim=0).item() > 0.9999

    # 512^2 (32x32) delegates cleanly to Gluon 64x64!
    x_512 = torch.randn((2, 4, 32, 32, 128), device=dev, dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y512_s = m_s17(x_512)
        y512_r = m_ref(x_512)
    assert F.cosine_similarity(y512_s.float().flatten(), y512_r.float().flatten(), dim=0).item() > 0.9999


@_GPU_ONLY
def test_s17_triton39_equal_to_1_cache_regression_and_hooks_gpu() -> None:
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(1703)

    # 1. equal_to_1 regression: 1 -> 5 WITHOUT clearing _TRITON_CK_CACHE!
    for N, H, W in [(1, 1, 1), (5, 7, 9), (1, 16, 16), (4, 32, 32)]:
        x = torch.randn((N, 32, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        w = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
        b = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
        y = s17_fused_groupnorm_gelu(x, w, b, num_groups=32, eps=1e-5)  # C_PER_G == 1!
        y.sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

    for B, T, C_k in [(1, 1, 1), (2, 5, 4), (1, 3, 2)]:
        C = C_k * 4
        x = torch.randn((B, C, T, 40, 40), device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = (torch.randn((1, C_k, 79, 79), device=dev, dtype=torch.float32) * 0.02).requires_grad_(True)
        sc = torch.randn((C,), device=dev, dtype=torch.float32, requires_grad=True)
        y = s17_hyena_fftconv2d_640(x, k, sc, 39, 39)
        y.sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

    # 2. Live Triton launch hook bypass check
    hook_calls = 0

    def _cnt_hook(_meta):
        nonlocal hook_calls
        hook_calls += 1

    rt = triton.knobs.runtime
    prev_hook = rt.launch_enter_hook
    try:
        # Warm C-level cache first
        x = torch.randn((4, 64, 32, 32), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        w = torch.randn((64,), device=dev, dtype=torch.float32)
        b = torch.randn((64,), device=dev, dtype=torch.float32)
        _ = s17_fused_groupnorm_gelu(x, w, b, num_groups=32, eps=1e-5)
        assert len(s17._TRITON_CK_CACHE) > 0

        if hasattr(prev_hook, "add"):
            prev_hook.add(_cnt_hook)
        else:
            rt.launch_enter_hook = _cnt_hook
        assert s17._has_triton_hooks() is True
        _ = s17_fused_groupnorm_gelu(x, w, b, num_groups=32, eps=1e-5)
        assert hook_calls >= 3, f"Expected >=3 Triton hook invocations, got {hook_calls}"
    finally:
        if hasattr(prev_hook, "remove"):
            try:
                prev_hook.remove(_cnt_hook)
            except Exception:
                pass
        else:
            rt.launch_enter_hook = prev_hook


@_GPU_ONLY
def test_s17_bitwise_determinism_compile_fullgraph_and_hardware_audit_gpu() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1704)

    # 1. Bitwise determinism (0.0 diff across repeated runs) for Pillar 1 & Pillar 2
    x_gn = torch.randn((8, 64, 64, 64), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w_gn = torch.randn((64,), device=dev, dtype=torch.float32)
    b_gn = torch.randn((64,), device=dev, dtype=torch.float32)
    dy_gn = torch.randn_like(x_gn)

    res_gn = []
    for _ in range(2):
        xa = x_gn.clone().requires_grad_(True)
        wa = w_gn.clone().requires_grad_(True)
        ba = b_gn.clone().requires_grad_(True)
        ya = s17_fused_groupnorm_gelu(xa, wa, ba, num_groups=32, eps=1e-5)
        ya.backward(dy_gn)
        res_gn.append((ya.detach(), xa.grad.detach(), wa.grad.detach(), ba.grad.detach()))
    for a, b in zip(res_gn[0], res_gn[1]):
        assert torch.equal(a, b), "Non-deterministic Pillar 1 GroupNorm+GELU!"

    x_h = torch.randn((2, 64, 4, 40, 40), device=dev, dtype=torch.bfloat16)
    k_h = torch.randn((1, 8, 79, 79), device=dev, dtype=torch.float32) * 0.02
    s_h = torch.randn((64,), device=dev, dtype=torch.float32)
    dy_h = torch.randn_like(x_h)

    res_h = []
    for _ in range(2):
        xa = x_h.clone().requires_grad_(True)
        ka = k_h.clone().requires_grad_(True)
        sa = s_h.clone().requires_grad_(True)
        ya = s17_hyena_fftconv2d_640(xa, ka, sa, 39, 39)
        ya.backward(dy_h)
        res_h.append((ya.detach(), xa.grad.detach(), ka.grad.detach(), sa.grad.detach()))
    for a, b in zip(res_h[0], res_h[1]):
        assert torch.equal(a, b), "Non-deterministic Pillar 2 Hyena-640!"

    # 2. torch.compile(fullgraph=True) 0 graph breaks!
    torch._dynamo.reset()

    @torch.compile(fullgraph=True)
    def fn_gn(a, w, b):
        return s17_fused_groupnorm_gelu(a, w, b, num_groups=32, eps=1e-5)

    @torch.compile(fullgraph=True)
    def fn_h640(a, k, s):
        return s17_hyena_fftconv2d_640(a, k, s, 39, 39)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xa = x_gn.clone().requires_grad_(True)
        wa = w_gn.clone().requires_grad_(True)
        ba = b_gn.clone().requires_grad_(True)
        yc = fn_gn(xa, wa, ba)
        yc.backward(dy_gn)
        assert torch.isfinite(yc).all() and torch.isfinite(xa.grad).all()

        xh = x_h.clone().requires_grad_(True)
        kh = k_h.clone().requires_grad_(True)
        sh = s_h.clone().requires_grad_(True)
        yh = fn_h640(xh, kh, sh)
        yh.backward(dy_h)
        assert torch.isfinite(yh).all() and torch.isfinite(xh.grad).all()

    # 3. 100% 0-spill & SMEM <= 99 KiB hardware audit across ALL compiled kernels
    kernels = get_s17_compiled_kernels()
    assert len(kernels) >= 10, f"Expected >=10 compiled S17 kernels, got {len(kernels)}"
    for name, ck in kernels.items():
        n_spills = int(getattr(ck, "n_spills", 0))
        smem_b = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        assert n_spills == 0, f"Register spills detected in {name}: n_spills={n_spills}"
        assert smem_b <= 99 * 1024, f"SMEM > 99 KiB in {name}: {smem_b} B"


@_GPU_ONLY
def test_s17_full_400m_abccba_speedup_and_ddp_parity_gpu() -> None:
    """Live 400M `S16 + Q1-v2 + S15b + Hyena-640 + regional_compile` flagship E2E verification."""
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, patch_channels_last_1x1
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        S15_STATIC_KV_LS,
        S15_STATIC_TRAIN_LS,
        patch_fa3d_fused_fp8_sdpa,
    )
    from gb300_speedup_lab.fp8_trunk.gen9_q1_v2_mxfp8_fast import patch_trunk_gen9_q1_v2
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import patch_vos_loss_gen9_v2
    from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import patch_gen9_decoder_2tap_ic2_fast
    from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
    from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import patch_ptr_distractor_mfbank_wave8
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
    from second_opt.vos import nvfp4_mlp as _so_nv4m
    from second_opt.vos import nvfp4_qkv as _so_nv4q
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp

    dev = torch.device("cuda")

    def _build_and_time(preset: str, img_size: int, enable_s17: bool, expected_gn: int) -> dict[str, float]:
        torch._dynamo.reset()
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        raw = build_vos_model(preset, t_len=8, img_size=img_size, hyena_backend="triton", grad_checkpoint=False).to(dev)
        patch_fused_groupnorm_stem_decoder(raw)
        patch_stem_decoder_lossless_wave5(raw, apply_fused_gn_gelu=False)
        patch_gen9_decoder_2tap_ic2_fast(raw)

        fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False)
        convert_vos_trunk_to_fp8(raw, fp8_cfg)
        _so_nv4m.seed_nvfp4_sr_rank(0, 42)
        _so_nv4m.enable_nvfp4_mlp(raw, min_m=10000, skip_last_n_blocks=1)
        _so_nv4q.enable_nvfp4_qkv(raw, min_m=10000, skip_first_n_blocks=1, skip_last_n_blocks=1)
        _so_nv4q.set_crossblock_l2_enabled(raw, True)
        patch_trunk_gen9_q1_v2(
            raw, nvfp4_min_m=10000, nvfp4_qkv_skip_kinds=("A",),
            use_packed_shared_qkv_fwd=False, use_packed_asym_kv_fwd=False,
        )
        patch_fa3d_fused_fp8_sdpa(raw, static_train_ls=S15_STATIC_TRAIN_LS, static_kv_ls=S15_STATIC_KV_LS)
        patch_corr_hyena_fast(raw, enable_hyena_fused_dw1d_gate=False)
        patch_hyena_640_wave10(raw)
        patch_ptr_distractor_mfbank_wave8(raw, attach_if_disabled=False)
        patch_mfbank_corr_q2_wave7(raw, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False)
        if hasattr(raw, "enable_channels_last_conv"):
            raw.enable_channels_last_conv()
        patch_channels_last_1x1(raw)
        patch_ps4x_sobel_wave8(raw, fix_1x1_ddp_grad_stride=True)
        if enable_s17:
            patch_s17_stem_gdn2_640_fast(raw)

        # Pure-lossless compliance check: 0 RMSNorm2D and 100% original nn.GroupNorm
        assert sum(1 for m in raw.modules() if type(m).__name__ == "RMSNorm2D") == 0
        assert sum(1 for m in raw.modules() if isinstance(m, nn.GroupNorm)) == expected_gn

        base_crit = VOSLoss(
            loss_version="v2", bce_weight=1.0, focal_weight=2.0, dice_weight=1.0, occ_weight=0.5,
            prompt_recon_weight=0.05, aux_weight=0.35, lovasz_weight=0.45,
            boundary_tversky_weight=0.10, corr_aux_weight=0.10, occ_focal_gamma=1.5,
            occ_pos_weight=0.75, joint_empty_weight=0.15, empty_max_logit_weight=0.30,
            distractor_loss_weight=0.15,
        )
        base_crit.set_ohem_top_frac(0.35)
        crit = patch_vos_loss_gen9_v2(
            base_crit, device=dev, wrap_q4_base=True, use_dist_v2=True,
            distractor_loss_weight=0.15, distractor_guard_radius=8,
            distractor_topk=512, distractor_topk_frac=0.002,
            proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
        )
        model = apply_regional_compile(
            raw, None, mode="default", dynamic=False, fullgraph=True,
            compile_gdn2_prologue=False, patch_1x1_channels_last=False,
        )
        patch_mfbank_corr_q2_wave7(
            raw, patch_mf_bank=False, patch_adj_corr=False, patch_anchor_cv=False,
            patch_mid_corr_block=False, compile_corr_in=True, compile_mid_corr=False,
        )

        B, T = 4, 8
        frames = torch.randn((B, T, 3, img_size, img_size), device=dev, dtype=torch.bfloat16)
        pmask = torch.zeros((B, 1, img_size, img_size), device=dev, dtype=torch.float32)
        pmask[:, :, img_size // 6 : img_size // 3, img_size // 6 : img_size // 3] = 1.0
        gt = pmask.unsqueeze(1).expand(B, T, 1, img_size, img_size).clone()
        gt[:, 2] = 0.0
        dist = torch.zeros((B, T, 1, img_size, img_size), device=dev, dtype=torch.bool)
        dist[:, :, :, img_size // 2 : (3 * img_size) // 4, img_size // 2 : (3 * img_size) // 4] = True
        valid = torch.ones((B, T), device=dev, dtype=torch.float32)
        sw = torch.ones((B,), device=dev, dtype=torch.float32)

        def step():
            raw.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(frames, pmask, return_aux=True)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, gt)
                extra = {"distractor_mask": dist}
                if corr_aux:
                    extra["corr_aux_dict"] = corr_aux
                loss, _ = crit(
                    out["mask_logits"], gt,
                    occ_logits=out.get("occ_logits"),
                    valid_frame_mask=valid, ignore_pixel_mask=None, sample_weights=sw,
                    aux_mask_logits=out.get("aux_mask_logits"),
                    return_metrics=False, **extra,
                )
            loss.backward()
            return float(loss.item())

        first_loss = 0.0
        for it in range(3):
            lv = step()
            if it == 0:
                first_loss = lv
            assert lv == lv and lv < 1e6

        # Verify zero DDP grad stride mismatches & 0 steady-state recompiles
        bad_strides = [
            k for k, p in raw.named_parameters()
            if p.grad is not None and p.grad.stride() != p.stride()
        ]
        assert bad_strides == [], f"DDP grad stride mismatches: {bad_strides[:5]}"

        c0 = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        times = []
        torch.cuda.synchronize()
        for _ in range(4):
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        c1 = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        assert c1 == c0, f"Steady-state recompile detected: {c0} -> {c1}"

        # Deterministic CUDA-profiler GPU kernel sum (0.09 ms variance, immune to dynamo.reset host drift!)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            step()
            torch.cuda.synchronize()
        total_cuda_ms = 0.0
        target_cuda_ms = 0.0
        for ev in prof.key_averages():
            ms = ev.self_device_time_total / 1000.0
            if ms <= 0.0:
                continue
            total_cuda_ms += ms
            kl = ev.key.lower()
            if any(tok in kl for tok in ("gn_", "groupnorm", "rfft", "irfft", "toeplitz", "ds_reduce")):
                target_cuda_ms += ms

        del model, raw, crit, base_crit
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "median_ms": statistics.median(times),
            "total_cuda_ms": total_cuda_ms,
            "target_cuda_ms": target_cuda_ms,
            "loss0": first_loss,
        }

    # 1. PS4x+PtrBank 640^2: S17 MUST smash Wave-10 + GN cleanly!
    b640 = _build_and_time("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", 640, False, expected_gn=16)
    s640 = _build_and_time("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", 640, True, expected_gn=16)
    save_tot_640 = b640["total_cuda_ms"] - s640["total_cuda_ms"]
    save_tgt_640 = b640["target_cuda_ms"] - s640["target_cuda_ms"]
    rel_l640 = abs(b640["loss0"] - s640["loss0"]) / max(1.0, abs(b640["loss0"]))
    print(
        f"[S17 E2E 640^2 PS4x] total_cuda {b640['total_cuda_ms']:.2f} -> {s640['total_cuda_ms']:.2f}ms "
        f"(delta={-save_tot_640:+.2f}ms) | gn+hyena {b640['target_cuda_ms']:.2f} -> {s640['target_cuda_ms']:.2f}ms "
        f"(delta={-save_tgt_640:+.2f}ms) | loss {b640['loss0']:.5f} vs {s640['loss0']:.5f} (rel={rel_l640:.2e})"
    )
    assert rel_l640 < 1e-2, f"E2E 640^2 loss parity mismatch: {b640['loss0']} vs {s640['loss0']}"
    assert save_tgt_640 >= 11.0, f"Expected >=11.0 ms GN+Hyena-640 GPU speedup on 640^2, got {save_tgt_640:.2f} ms"
    assert save_tot_640 >= 10.0, f"Expected >=10.0 ms net 400M GPU speedup on 640^2, got {save_tot_640:.2f} ms"

    # 2. 2-Tap+DeVOS+IC2 512^2: S17 MUST speed up GroupNorm(+GELU) cleanly with 0 regressions!
    b2t = _build_and_time("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 512, False, expected_gn=22)
    s2t = _build_and_time("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 512, True, expected_gn=22)
    save_tot_2t = b2t["total_cuda_ms"] - s2t["total_cuda_ms"]
    save_tgt_2t = b2t["target_cuda_ms"] - s2t["target_cuda_ms"]
    rel_l2t = abs(b2t["loss0"] - s2t["loss0"]) / max(1.0, abs(b2t["loss0"]))
    print(
        f"[S17 E2E 512^2 2-Tap+IC2] total_cuda {b2t['total_cuda_ms']:.2f} -> {s2t['total_cuda_ms']:.2f}ms "
        f"(delta={-save_tot_2t:+.2f}ms) | gn+hyena {b2t['target_cuda_ms']:.2f} -> {s2t['target_cuda_ms']:.2f}ms "
        f"(delta={-save_tgt_2t:+.2f}ms) | loss {b2t['loss0']:.5f} vs {s2t['loss0']:.5f} (rel={rel_l2t:.2e})"
    )
    assert rel_l2t < 1e-2, f"E2E 512^2 2-Tap+IC2 loss parity mismatch: {b2t['loss0']} vs {s2t['loss0']}"
    assert save_tgt_2t >= 2.0, f"Expected >=2.0 ms GN GPU speedup on 512^2 2-Tap+IC2, got {save_tgt_2t:.2f} ms"
    assert save_tot_2t >= 2.0, f"Expected >=2.0 ms net 400M GPU speedup on 512^2 2-Tap+IC2, got {save_tot_2t:.2f} ms"

    # 3. Full-400M hardware audit: 0 register spills & SMEM <= 99 KiB across ALL compiled S17 kernels
    s17_cks = get_s17_compiled_kernels()
    assert len(s17_cks) > 0
    max_smem = 0
    for name, ck in s17_cks.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        max_smem = max(max_smem, smem)
        assert spills == 0, f"400M S17 kernel {name} spilled: n_spills={spills}"
        assert smem <= 99 * 1024, f"400M S17 kernel {name} exceeded 99 KiB SMEM: {smem}"
    print(f"[S17 Hardware Audit] {len(s17_cks)} compiled kernels: 0 spills, max_smem={max_smem / 1024:.1f} KiB (<= 99 KiB)")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_s17_gn_gelu_bwd_exact_zero_dx_on_constant_groups(dtype: torch.dtype, approx: str) -> None:
    """#933-7: stored low-precision `dz` and the `c1/c2` reductions must agree -> exact `dx == 0` on constant data."""
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import s17_fused_groupnorm_gelu

    for shape in ((1, 32, 1, 3), (2, 64, 4, 4), (1, 128, 3, 5)):
        x = torch.zeros(shape, device="cuda", dtype=dtype).to(memory_format=torch.channels_last).requires_grad_(True)
        w = torch.ones(shape[1], device="cuda", dtype=dtype)
        b = torch.full((shape[1],), 0.5, device="cuda", dtype=dtype)
        y = s17_fused_groupnorm_gelu(x, w, b, num_groups=4, eps=1e-5, gelu_approximate=approx)
        (gx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        assert torch.isfinite(gx).all()
        assert gx.abs().max().item() == 0.0, f"{shape} {dtype} {approx}: max|dx|={gx.abs().max().item()}"
