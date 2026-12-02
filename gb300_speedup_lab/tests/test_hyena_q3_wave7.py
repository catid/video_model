"""Comprehensive tests for Track 1 Wave 7C Gen 8 `Q3` `HyenaND3D` Pre/Post-FFT Fusion."""

from __future__ import annotations

import copy
from pathlib import Path
import re

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_hyena_fused_dw1d_gate
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3
from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import (
    HyenaQ3Wave7PatchReport,
    _post_fft_ref_fwd,
    _pre_fft_ref_fwd,
    get_q3_compiled_kernels,
    hyena_q3_post_fft,
    hyena_q3_pre_fft,
    patch_hyena_q3_wave7,
)
from second_opt.vos.hyena_nd import HyenaND3D

_HAS_CUDA = torch.cuda.is_available()
_SRC_PATH = Path(__file__).resolve().parents[1] / "loss_corr" / "hyena_q3_wave7.py"


def _make_hyena(
    d_model: int = 64,
    kernel_group_size: int = 4,
    *,
    causal_temporal: bool = False,
    film_mode: str = "none",
    spatial_temporal_mode: str | None = None,
    short_conv_mode: str = "separable",
    backend: str = "auto",
) -> HyenaND3D:
    if spatial_temporal_mode is None:
        spatial_temporal_mode = "2d_plus_1d_causal" if causal_temporal else "2d_plus_1d_bidir"
    return HyenaND3D(
        d_model=d_model,
        d_in=d_model,
        kernel_groups=d_model // kernel_group_size,
        causal_temporal=causal_temporal,
        film_mode=film_mode,
        spatial_temporal_mode=spatial_temporal_mode,
        short_conv_mode=short_conv_mode,
        backend=backend,
    )


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).abs().max().item() / (bf.abs().max().item() + 1e-6)


# =============================================================================
# 1. Zero-GPU Meta, Hygiene, Composition, FakeTensor & CPU FP64 Gradcheck
# =============================================================================


def test_hygiene_no_forbidden_symbols_and_isolated_namespace() -> None:
    src = _SRC_PATH.read_text(encoding="utf-8")
    assert ".amax(" not in src, "Forbidden .amax( symbol found"
    assert "QuACK" not in src and "quack" not in src.lower(), "Forbidden QuACK symbol found"
    assert "/home/catid/second" not in src, "Forbidden external path found"
    assert "_ExcludeDispatchKeyGuard" not in src, "Forbidden private _ExcludeDispatchKeyGuard found"
    assert "_lib.impl" not in src, "Forbidden private _lib.impl found"
    assert "_opoverload" not in src, "Forbidden private _opoverload found"
    assert not re.search(r'custom_op\("second_opt::', src), "Must not register under second_opt::"

    for op_name in ("pre_fft_fwd", "pre_fft_bwd", "post_fft_fwd", "post_fft_bwd"):
        assert hasattr(torch.ops.gb300_hyena_q3, op_name), f"Missing gb300_hyena_q3::{op_name}"

    # Verify cross-module Library("...", "IMPL") coexistence across all 3 walnut Gen 8A modules!
    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as _gdn2_w6  # noqa: F401
    import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as _stem_w5  # noqa: F401
    for mod_check in (_gdn2_w6, _stem_w5):
        msrc = Path(mod_check.__file__).read_text(encoding="utf-8")
        assert "_ExcludeDispatchKeyGuard" not in msrc
        assert "_lib.impl" not in msrc
        assert "_opoverload" not in msrc


def test_cpu_patch_idempotency_order_invariance_and_param_ids() -> None:
    torch.manual_seed(11)
    base = _make_hyena(d_model=32, kernel_group_size=4, backend="pytorch")
    orig_param_ids = {k: id(p) for k, p in base.named_parameters()}
    orig_keys = list(base.state_dict().keys())
    orig_tags = base.hyena_param_group_tags()

    # Order 1: direct + idempotent repeat
    m1 = copy.deepcopy(base)
    m1_ids = {k: id(p) for k, p in m1.named_parameters()}
    rep1 = patch_hyena_q3_wave7(m1)
    assert isinstance(rep1, HyenaQ3Wave7PatchReport)
    assert rep1.patched_modules == 1
    assert rep1.skipped_already_patched == 0
    assert rep1.seam1_eligible == 1 and rep1.seam2_eligible == 1
    rep1b = patch_hyena_q3_wave7(m1)
    assert rep1b.patched_modules == 0 and rep1b.skipped_already_patched == 1
    assert {k: id(p) for k, p in m1.named_parameters()} == m1_ids
    assert list(m1.state_dict().keys()) == orig_keys
    assert set(m1.hyena_param_group_tags().keys()) == set(orig_tags.keys())

    # Order 2: wave3 BEFORE q3_wave7 -> q3_wave7 upgrades cleanly
    m2 = copy.deepcopy(base)
    assert patch_hyena_wave3(m2) == 1
    rep2 = patch_hyena_q3_wave7(m2)
    assert rep2.patched_modules == 1
    assert getattr(m2, "_hyena_q3_wave7_patched", False) is True

    # Order 3: q3_wave7 BEFORE wave3 & fused_dw1d_gate -> neither overwrites q3_wave7
    m3 = copy.deepcopy(base)
    assert patch_hyena_q3_wave7(m3).patched_modules == 1
    assert patch_hyena_wave3(m3) == 0
    assert patch_hyena_fused_dw1d_gate(m3) == 0
    assert getattr(m3, "_hyena_q3_wave7_patched", False) is True

    # Order 4: fused_dw1d_gate BEFORE q3_wave7 -> q3_wave7 upgrades cleanly
    m4 = copy.deepcopy(base)
    assert patch_hyena_fused_dw1d_gate(m4) == 1
    assert patch_hyena_q3_wave7(m4).patched_modules == 1

    # Exact CPU fwd+bwd parity across all orders
    x = torch.randn(2, 3, 4, 5, 32)
    dy = torch.randn_like(x)
    y_ref = base(x)
    y_ref.backward(dy)
    for mod in (m1, m2, m3, m4):
        xm = x.detach().clone().requires_grad_(True)
        ym = mod(xm)
        ym.backward(dy)
        assert torch.allclose(ym, y_ref, atol=1e-6, rtol=1e-6)
        for (kn, pr), (_, pm) in zip(base.named_parameters(), mod.named_parameters()):
            assert torch.allclose(pm.grad, pr.grad, atol=1e-6, rtol=1e-6), f"Grad mismatch on {kn}"
    assert len(orig_param_ids) > 0


def test_cpu_fp64_autograd_gradcheck_seams() -> None:
    torch.manual_seed(7)
    # Seam 1 FP64 gradcheck (causal=False and causal=True)
    B, T, H, W, C = 2, 3, 3, 4, 4
    for causal in (False, True):
        q = torch.randn(B, T, H, W, C, dtype=torch.float64, requires_grad=True)
        k = torch.randn(B, T, H, W, C, dtype=torch.float64, requires_grad=True)
        v = torch.randn(B, T, H, W, C, dtype=torch.float64, requires_grad=True)
        w2 = (torch.randn(3 * C, 1, 1, 3, 3, dtype=torch.float64) * 0.2).requires_grad_(True)
        wt = (torch.randn(3 * C, 1, 3, 1, 1, dtype=torch.float64) * 0.2).requires_grad_(True)
        inw = torch.randn(C, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda qq, kk, vv, ww2, wwt, iiw: hyena_q3_pre_fft(qq, kk, vv, ww2, wwt, iiw, 1e-6, causal),
            (q, k, v, w2, wt, inw),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    # Seam 2 FP64 gradcheck (shared & FiLM-batched, causal & non-causal)
    for causal, bk in ((False, 1), (True, B)):
        KT = T if causal else (2 * T - 1)
        h_hw = torch.randn(B, C, T, H, W, dtype=torch.float64, requires_grad=True)
        kt = (torch.randn(bk, 2, KT, dtype=torch.float64) * 0.2).requires_grad_(True)
        st = (torch.randn(C, dtype=torch.float64) * 0.2).requires_grad_(True)
        v = torch.randn(B, T, H, W, C, dtype=torch.float64, requires_grad=True)
        ow = torch.randn(C, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda hh, kkt, sst, vv, oow: hyena_q3_post_fft(hh, kkt, sst, vv, oow, 1e-6, causal),
            (h_hw, kt, st, v, ow),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


def test_faketensor_non_aliasing_and_stride_exactness() -> None:
    B, T, H, W, C, Ck = 2, 4, 6, 7, 32, 8
    with FakeTensorMode():
        # Non-contiguous QKV slices via chunk(3, dim=-1)
        qkv = torch.empty((B, T, H, W, 3 * C), dtype=torch.bfloat16)
        q, k, v = qkv.chunk(3, dim=-1)
        assert not q.is_contiguous()
        w2 = torch.empty((3 * C, 1, 1, 3, 3), dtype=torch.bfloat16)
        wt = torch.empty((3 * C, 1, 3, 1, 1), dtype=torch.bfloat16)
        inw = torch.empty((C,), dtype=torch.bfloat16)

        z, vo, iq, rs = torch.ops.gb300_hyena_q3.pre_fft_fwd(q, k, v, w2, wt, inw, 1e-6, False)
        assert z.shape == (B, C, T, H, W) and z.is_contiguous() and z.dtype == torch.bfloat16
        assert vo.shape == (B, T, H, W, C) and vo.is_contiguous() and vo.dtype == torch.bfloat16
        assert iq.shape == (B, T, H * W) and iq.dtype == torch.float32
        assert rs.shape == (B, T, H * W) and rs.dtype == torch.float32
        in_storages = {t.untyped_storage()._cdata for t in (q, k, v, w2, wt, inw)}
        for out in (z, vo, iq, rs):
            assert out.untyped_storage()._cdata not in in_storages and not out._is_view()

        dq, dk, dv, dw2, dwt, diw = torch.ops.gb300_hyena_q3.pre_fft_bwd(
            q, k, v, w2, wt, inw, z, iq, rs, z, vo, 1e-6, False
        )
        for g, ref in ((dq, q), (dk, k), (dv, v), (dw2, w2), (dwt, wt), (diw, inw)):
            assert g.shape == ref.shape and g.dtype == ref.dtype and g.is_contiguous()
            assert g.untyped_storage()._cdata not in in_storages and not g._is_view()

        # Seam 2 FakeTensor non-aliasing + stride-exactness
        h_hw = torch.empty((B, C, T, W, H), dtype=torch.bfloat16).transpose(3, 4)  # non-contiguous!
        assert not h_hw.is_contiguous()
        kt = torch.empty((1, Ck, 2 * T - 1), dtype=torch.bfloat16)
        st = torch.empty((C,), dtype=torch.bfloat16)
        ow = torch.empty((C,), dtype=torch.bfloat16)
        y, rso = torch.ops.gb300_hyena_q3.post_fft_fwd(h_hw, kt, st, vo, ow, 1e-6, False)
        assert y.shape == (B, T, H, W, C) and y.is_contiguous() and y.dtype == torch.bfloat16
        assert rso.shape == (B, T, H * W) and rso.dtype == torch.float32
        in2_storages = {t.untyped_storage()._cdata for t in (h_hw, kt, st, vo, ow)}
        assert y.untyped_storage()._cdata not in in2_storages and not y._is_view()

        dh, dkt, dst, dv2, dow = torch.ops.gb300_hyena_q3.post_fft_bwd(
            h_hw, kt, st, vo, ow, y, rso, y, 1e-6, False
        )
        for g, ref in ((dh, h_hw), (dkt, kt), (dst, st), (dv2, vo), (dow, ow)):
            assert g.shape == ref.shape and g.dtype == ref.dtype and g.is_contiguous()
            assert g.untyped_storage()._cdata not in in2_storages and not g._is_view()


# =============================================================================
# 2. CUDA Seam 1 & Seam 2 Parity, Edge Cases, & Direct CUDA FD Gradcheck
# =============================================================================


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,C,causal,dtype,noncontig",
    [
        (2, 1, 7, 9, 48, False, torch.float32, False),
        (2, 2, 7, 9, 48, True, torch.float32, True),
        (2, 3, 9, 7, 64, False, torch.float32, True),
        (2, 3, 9, 7, 64, True, torch.bfloat16, False),
        (2, 8, 24, 24, 256, False, torch.bfloat16, True),
        (2, 8, 24, 24, 256, True, torch.bfloat16, False),
        (2, 16, 16, 16, 128, False, torch.bfloat16, False),
    ],
)
def test_seam1_fp32_bf16_parity_shapes_and_causal(
    B: int, T: int, H: int, W: int, C: int, causal: bool, dtype: torch.dtype, noncontig: bool
) -> None:
    torch.manual_seed(101 + T + H)
    if noncontig:
        qkv = torch.randn((B, T, H, W, 3 * C), device="cuda", dtype=dtype)
        q0, k0, v0 = qkv.chunk(3, dim=-1)
    else:
        q0 = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)
        k0 = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)
        v0 = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)
    w20 = torch.randn((3 * C, 1, 1, 3, 3), device="cuda", dtype=dtype) * 0.15
    wt0 = torch.randn((3 * C, 1, 3, 1, 1), device="cuda", dtype=dtype) * 0.15
    inw0 = torch.randn((C,), device="cuda", dtype=dtype) * 0.5 + 1.0
    dz = torch.randn((B, C, T, H, W), device="cuda", dtype=dtype)
    dv = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)

    # Reference (PyTorch FP32)
    qr, kr, vr = q0.detach().clone().requires_grad_(True), k0.detach().clone().requires_grad_(True), v0.detach().clone().requires_grad_(True)
    w2r, wtr, inwr = w20.detach().clone().requires_grad_(True), wt0.detach().clone().requires_grad_(True), inw0.detach().clone().requires_grad_(True)
    z_ref, v_ref, _, _ = _pre_fft_ref_fwd(qr, kr, vr, w2r, wtr, inwr, 1e-6, causal)
    torch.autograd.backward((z_ref, v_ref), (dz, dv))

    # Q3 Triton
    qt, kt, vt = q0.detach().requires_grad_(True), k0.detach().requires_grad_(True), v0.detach().requires_grad_(True)
    w2t, wtt, inwt = w20.detach().clone().requires_grad_(True), wt0.detach().clone().requires_grad_(True), inw0.detach().clone().requires_grad_(True)
    z_q3, v_q3 = hyena_q3_pre_fft(qt, kt, vt, w2t, wtt, inwt, 1e-6, causal)
    torch.autograd.backward((z_q3, v_q3), (dz, dv))

    tol = 2e-5 if dtype == torch.float32 else 2.5e-2
    assert _rel_err(z_q3, z_ref) < tol
    assert _rel_err(v_q3, v_ref) < tol
    for name, gq, gr in (
        ("dq", qt.grad, qr.grad),
        ("dk", kt.grad, kr.grad),
        ("dv", vt.grad, vr.grad),
        ("dw2", w2t.grad, w2r.grad),
        ("dwt", wtt.grad, wtr.grad),
        ("dinw", inwt.grad, inwr.grad),
    ):
        assert _rel_err(gq, gr) < tol, f"Seam1 {name} rel_err={_rel_err(gq, gr):.3e} >= {tol}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_seam1_adversarial_zero_norm_w_near_zero_q_and_partial_bwd() -> None:
    torch.manual_seed(202)
    B, T, H, W, C = 2, 4, 8, 8, 64
    q0 = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)
    # Near-zero q (triggers ||q||_2 < 1e-12 clamp!) + exact zero slice
    q0[0, 0, :, :, :] = 0.0
    q0[1, 1, :, :, :] *= 1e-15
    k0 = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)
    v0 = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)
    w20 = torch.randn((3 * C, 1, 1, 3, 3), device="cuda", dtype=torch.float32) * 0.1
    wt0 = torch.randn((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.float32) * 0.1
    inw0 = torch.randn((C,), device="cuda", dtype=torch.float32)
    inw0[::4] = 0.0  # Exact zeros in in_norm_w!
    dz = torch.randn((B, C, T, H, W), device="cuda", dtype=torch.float32)
    dv = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)

    qr, kr, vr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    w2r, wtr, inwr = w20.clone().requires_grad_(True), wt0.clone().requires_grad_(True), inw0.clone().requires_grad_(True)
    zr, vr_o, _, _ = _pre_fft_ref_fwd(qr, kr, vr, w2r, wtr, inwr, 1e-6, False)
    torch.autograd.backward((zr, vr_o), (dz, dv))

    qt, kt, vt = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    w2t, wtt, inwt = w20.clone().requires_grad_(True), wt0.clone().requires_grad_(True), inw0.clone().requires_grad_(True)
    zq, vq = hyena_q3_pre_fft(qt, kt, vt, w2t, wtt, inwt, 1e-6, False)
    torch.autograd.backward((zq, vq), (dz, dv))

    assert _rel_err(zq, zr) < 2e-5
    for gq, gr in ((qt.grad, qr.grad), (kt.grad, kr.grad), (vt.grad, vr.grad), (w2t.grad, w2r.grad), (wtt.grad, wtr.grad), (inwt.grad, inwr.grad)):
        assert torch.isfinite(gq).all()
        assert _rel_err(gq, gr) < 2e-5

    # Partial backward (only z backpropagated, dv_blh=None -> must not crash!)
    qt2, kt2, vt2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    zq2, _ = hyena_q3_pre_fft(qt2, kt2, vt2, w20.clone().requires_grad_(True), wt0.clone().requires_grad_(True), inw0.clone().requires_grad_(True), 1e-6, False)
    zq2.backward(dz)
    assert torch.isfinite(qt2.grad).all() and (vt2.grad == 0).all()


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,C,Ck,bk,causal,dtype",
    [
        (2, 1, 7, 9, 48, 16, 1, False, torch.float32),
        (2, 2, 7, 9, 48, 16, 2, True, torch.float32),
        (2, 3, 9, 7, 64, 64, 1, False, torch.float32),  # G=1
        (2, 3, 9, 7, 48, 16, 2, True, torch.bfloat16),  # G=3 odd + FiLM batched!
        (2, 8, 24, 24, 256, 32, 1, False, torch.bfloat16),  # G=8
        (2, 8, 24, 24, 256, 32, 2, True, torch.bfloat16),   # G=8 + FiLM batched + causal
        (2, 16, 16, 16, 128, 16, 1, False, torch.bfloat16),
        (2, 24, 8, 8, 64, 16, 1, False, torch.bfloat16),    # T_PAD=32!
    ],
)
def test_seam2_fp32_bf16_parity_groups_film_and_causal(
    B: int, T: int, H: int, W: int, C: int, Ck: int, bk: int, causal: bool, dtype: torch.dtype
) -> None:
    torch.manual_seed(303 + T + Ck)
    KT = T if causal else (2 * T - 1)
    h0 = torch.randn((B, C, T, H, W), device="cuda", dtype=dtype)
    kt0 = torch.randn((bk, Ck, KT), device="cuda", dtype=dtype) * 0.15
    st0 = torch.randn((C,), device="cuda", dtype=dtype) * 0.15
    v0 = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)
    ow0 = torch.randn((C,), device="cuda", dtype=dtype) * 0.5 + 1.0
    ow0[::5] = 0.0  # Exact zeros in out_norm_w!
    dy = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)

    hr, ktr, str_, vr, owr = (
        h0.clone().requires_grad_(True),
        kt0.clone().requires_grad_(True),
        st0.clone().requires_grad_(True),
        v0.clone().requires_grad_(True),
        ow0.clone().requires_grad_(True),
    )
    y_ref, _ = _post_fft_ref_fwd(hr, ktr, str_, vr, owr, 1e-6, causal)
    y_ref.backward(dy)

    ht, ktt, stt, vt, owt = (
        h0.clone().requires_grad_(True),
        kt0.clone().requires_grad_(True),
        st0.clone().requires_grad_(True),
        v0.clone().requires_grad_(True),
        ow0.clone().requires_grad_(True),
    )
    y_q3 = hyena_q3_post_fft(ht, ktt, stt, vt, owt, 1e-6, causal)
    y_q3.backward(dy)

    tol = 2e-5 if dtype == torch.float32 else 2.5e-2
    assert _rel_err(y_q3, y_ref) < tol
    for name, gq, gr in (
        ("dh", ht.grad, hr.grad),
        ("dkt", ktt.grad, ktr.grad),
        ("dst", stt.grad, str_.grad),
        ("dv", vt.grad, vr.grad),
        ("dow", owt.grad, owr.grad),
    ):
        assert _rel_err(gq, gr) < tol, f"Seam2 {name} rel_err={_rel_err(gq, gr):.3e} >= {tol}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_fd_gradcheck_both_seams(causal: bool) -> None:
    """Direct CUDA FP32 central finite-difference gradcheck on ALL inputs & weights of Seam 1 & Seam 2."""
    torch.manual_seed(404 + int(causal))
    B, T, H, W, C, Ck = 2, 3, 4, 5, 16, 4
    delta = 1e-3

    # Seam 1 FD gradcheck
    q = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32, requires_grad=True)
    w2 = (torch.randn((3 * C, 1, 1, 3, 3), device="cuda", dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    wt = (torch.randn((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    inw = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.5 + 1.0).detach().requires_grad_(True)
    dz = torch.randn((B, C, T, H, W), device="cuda", dtype=torch.float32)
    dv = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)

    z, vo = hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, causal)
    loss = (z * dz).sum() + (vo * dv).sum()
    loss.backward()

    def _s1_scalar(qq, kk, vv, ww2, wwt, iiw):
        zz, vvo = hyena_q3_pre_fft(qq, kk, vv, ww2, wwt, iiw, 1e-6, causal)
        return ((zz * dz).sum() + (vvo * dv).sum()).item()

    for name, t in (("q", q), ("k", k), ("v", v), ("w2", w2), ("wt", wt), ("inw", inw)):
        g_ana = t.grad.detach().reshape(-1)
        flat = t.detach().reshape(-1)
        idxs = torch.linspace(0, flat.numel() - 1, steps=min(10, flat.numel())).long()
        for idx in idxs.tolist():
            orig = flat[idx].item()
            flat[idx] = orig + delta
            lp = _s1_scalar(q.detach(), k.detach(), v.detach(), w2.detach(), wt.detach(), inw.detach())
            flat[idx] = orig - delta
            lm = _s1_scalar(q.detach(), k.detach(), v.detach(), w2.detach(), wt.detach(), inw.detach())
            flat[idx] = orig
            fd = (lp - lm) / (2.0 * delta)
            ga = g_ana[idx].item()
            assert abs(fd - ga) <= 3e-3 + 2e-2 * abs(fd), f"Seam1 FD {name}[{idx}]: fd={fd:.5f} ana={ga:.5f}"

    # Seam 2 FD gradcheck
    KT = T if causal else (2 * T - 1)
    bk = B if causal else 1
    h_hw = torch.randn((B, C, T, H, W), device="cuda", dtype=torch.float32, requires_grad=True)
    kt = (torch.randn((bk, Ck, KT), device="cuda", dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    st = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    v2 = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32, requires_grad=True)
    ow = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.5 + 1.0).detach().requires_grad_(True)
    dy = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.float32)

    y = hyena_q3_post_fft(h_hw, kt, st, v2, ow, 1e-6, causal)
    (y * dy).sum().backward()

    def _s2_scalar(hh, kkt, sst, vv, oow):
        yy = hyena_q3_post_fft(hh, kkt, sst, vv, oow, 1e-6, causal)
        return (yy * dy).sum().item()

    for name, t in (("h_hw", h_hw), ("kt", kt), ("st", st), ("v", v2), ("ow", ow)):
        g_ana = t.grad.detach().reshape(-1)
        flat = t.detach().reshape(-1)
        idxs = torch.linspace(0, flat.numel() - 1, steps=min(10, flat.numel())).long()
        for idx in idxs.tolist():
            orig = flat[idx].item()
            flat[idx] = orig + delta
            lp = _s2_scalar(h_hw.detach(), kt.detach(), st.detach(), v2.detach(), ow.detach())
            flat[idx] = orig - delta
            lm = _s2_scalar(h_hw.detach(), kt.detach(), st.detach(), v2.detach(), ow.detach())
            flat[idx] = orig
            fd = (lp - lm) / (2.0 * delta)
            ga = g_ana[idx].item()
            assert abs(fd - ga) <= 3e-3 + 2e-2 * abs(fd), f"Seam2 FD {name}[{idx}]: fd={fd:.5f} ana={ga:.5f}"


# =============================================================================
# 3. Full `HyenaND3D` Parity, Eval Cache, Autocast, Compile, Determinism, SMEM & VRAM
# =============================================================================


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize(
    "film_mode,causal,mode_3d,is_flat,dtype",
    [
        ("none", False, "2d_plus_1d_bidir", False, torch.float32),
        ("none", True, "2d_plus_1d_causal", True, torch.bfloat16),
        ("patch_mean", False, "2d_plus_1d_bidir", False, torch.bfloat16),
        ("external", True, "2d_plus_1d_causal", False, torch.bfloat16),
        ("none", False, "3d", False, torch.bfloat16),
    ],
)
def test_full_hyena_module_parity_vs_060f16e_and_pytorch(
    film_mode: str, causal: bool, mode_3d: str, is_flat: bool, dtype: torch.dtype
) -> None:
    torch.manual_seed(505 + int(causal))
    B, T, H, W, C = 2, 4, 16, 16, 128

    m_base = _make_hyena(
        d_model=C,
        kernel_group_size=8,
        causal_temporal=causal,
        film_mode=film_mode,
        spatial_temporal_mode=mode_3d,
        backend="auto",
    ).cuda().to(dtype=dtype)
    m_q3 = copy.deepcopy(m_base)
    m_pt = copy.deepcopy(m_base)
    m_pt.backend = "pytorch"
    patch_hyena_q3_wave7(m_q3)

    x_5d = torch.randn((B, T, H, W, C), device="cuda", dtype=dtype)
    x_in = x_5d.view(B, T * H * W, C) if is_flat else x_5d
    cond = torch.randn((B, C), device="cuda", dtype=dtype) if film_mode == "external" else None
    dy = torch.randn_like(x_in)

    def _run(mod: HyenaND3D):
        mod.zero_grad(set_to_none=True)
        xin = x_in.detach().clone().requires_grad_(True)
        y = mod(xin, grid_thw=(T, H, W) if is_flat else None, conditioning=cond)
        y.backward(dy)
        return y.detach(), xin.grad.detach(), {k: p.grad.detach() for k, p in mod.named_parameters() if p.grad is not None}

    y_b, dx_b, gp_b = _run(m_base)
    y_q, dx_q, gp_q = _run(m_q3)
    y_p, dx_p, gp_p = _run(m_pt)

    tol = 5e-5 if dtype == torch.float32 else 3.5e-2
    assert _rel_err(y_q, y_b) < tol and _rel_err(y_q, y_p) < tol
    assert _rel_err(dx_q, dx_b) < tol and _rel_err(dx_q, dx_p) < tol
    assert set(gp_q.keys()) == set(gp_b.keys())
    for k in gp_b:
        assert _rel_err(gp_q[k], gp_b[k]) < tol, f"Param {k} vs 060f16e err={_rel_err(gp_q[k], gp_b[k]):.3e}"
        assert _rel_err(gp_q[k], gp_p[k]) < tol, f"Param {k} vs pytorch err={_rel_err(gp_q[k], gp_p[k]):.3e}"

    # Also test VOSHybridBlock fused-QKV direct `_forward_from_qkv(None, q, k, v)` path when film_mode=="none"!
    if film_mode == "none" and not is_flat:
        with torch.no_grad():
            q_p, k_p, v_p = m_q3.wq(x_5d), m_q3.wk(x_5d), m_q3.wv(x_5d)
            y_direct = m_q3._forward_from_qkv(None, q_p, k_p, v_p)
            assert _rel_err(y_direct, y_q) < 1e-6


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_eval_filter_cache_parity() -> None:
    torch.manual_seed(606)
    m_base = _make_hyena(d_model=128, kernel_group_size=8, causal_temporal=False).cuda().to(torch.bfloat16).eval()
    m_q3 = copy.deepcopy(m_base)
    patch_hyena_q3_wave7(m_q3)

    x = torch.randn((2, 8, 32, 32, 128), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        yb1 = m_base(x)
        yq1 = m_q3(x)
        assert len(m_q3._eval_filter_cache) == 1
        yq2 = m_q3(x)  # Cache hit!
        assert len(m_q3._eval_filter_cache) == 1
        assert torch.equal(yq1, yq2)
        assert _rel_err(yq1, yb1) < 2e-2


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.float16])
def test_autocast_cuda_fp32_and_fp16_under_bf16(in_dtype: torch.dtype) -> None:
    torch.manual_seed(707)
    B, T, H, W, C, Ck = 2, 4, 8, 8, 64, 16
    q = torch.randn((B, T, H, W, C), device="cuda", dtype=in_dtype, requires_grad=True)
    k = torch.randn((B, T, H, W, C), device="cuda", dtype=in_dtype, requires_grad=True)
    v = torch.randn((B, T, H, W, C), device="cuda", dtype=in_dtype, requires_grad=True)
    w2 = (torch.randn((3 * C, 1, 1, 3, 3), device="cuda", dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    wt = (torch.randn((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    inw = torch.ones((C,), device="cuda", dtype=torch.float32, requires_grad=True)

    h_hw = torch.randn((B, C, T, H, W), device="cuda", dtype=in_dtype, requires_grad=True)
    kt = (torch.randn((1, Ck, 2 * T - 1), device="cuda", dtype=in_dtype) * 0.1).detach().requires_grad_(True)
    st = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    ow = torch.ones((C,), device="cuda", dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z, vo = hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, False)
        assert z.dtype == torch.bfloat16 and vo.dtype == torch.bfloat16
        y = hyena_q3_post_fft(h_hw, kt, st, vo, ow, 1e-6, False)
        assert y.dtype == torch.bfloat16
        (z.float().sum() + y.float().sum()).backward()

        # Also test direct custom_op AutocastCUDA dispatch (eager AND FakeTensorMode!)
        z_op, vo_op, _, _ = torch.ops.gb300_hyena_q3.pre_fft_fwd(q.detach(), k.detach(), v.detach(), w2.detach(), wt.detach(), inw.detach(), 1e-6, False)
        assert z_op.dtype == torch.bfloat16 and vo_op.dtype == torch.bfloat16
        y_op, _ = torch.ops.gb300_hyena_q3.post_fft_fwd(h_hw.detach(), kt.detach(), st.detach(), vo_op, ow.detach(), 1e-6, False)
        assert y_op.dtype == torch.bfloat16

        with FakeTensorMode():
            qf = torch.empty((B, T, H, W, C), device="cuda", dtype=in_dtype)
            kf = torch.empty((B, T, H, W, C), device="cuda", dtype=in_dtype)
            vf = torch.empty((B, T, H, W, C), device="cuda", dtype=in_dtype)
            w2f = torch.empty((3 * C, 1, 1, 3, 3), device="cuda", dtype=torch.float32)
            wtf = torch.empty((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.float32)
            iwf = torch.empty((C,), device="cuda", dtype=torch.float32)
            zf, vof, _, _ = torch.ops.gb300_hyena_q3.pre_fft_fwd(qf, kf, vf, w2f, wtf, iwf, 1e-6, False)
            assert zf.dtype == torch.bfloat16 and vof.dtype == torch.bfloat16

    assert q.grad.dtype == in_dtype and w2.grad.dtype == torch.float32
    assert h_hw.grad.dtype == in_dtype and ow.grad.dtype == torch.float32


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_torch_compile_fullgraph_zero_breaks() -> None:
    torch.manual_seed(808)
    B, T, H, W, C = 2, 4, 16, 16, 128
    m_eager = _make_hyena(d_model=C, kernel_group_size=8, causal_temporal=False).cuda().to(torch.bfloat16)
    patch_hyena_q3_wave7(m_eager)
    m_comp = copy.deepcopy(m_eager)

    compiled = torch.compile(m_comp, fullgraph=True)
    x = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    # Eager reference
    xe = x.clone().requires_grad_(True)
    ye = m_eager(xe)
    ye.backward(dy)

    # Compiled (2 runs -> 0 graph breaks & BF16 Inductor parity vs eager)
    for _ in range(2):
        m_comp.zero_grad(set_to_none=True)
        xc = x.clone().requires_grad_(True)
        yc = compiled(xc)
        yc.backward(dy)
        assert _rel_err(yc, ye) < 1.5e-2
        assert _rel_err(xc.grad, xe.grad) < 1.5e-2
        for (_, pe), (_, pc) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
            if pe.grad is not None:
                assert _rel_err(pc.grad, pe.grad) < 2.5e-2

    # Also verify standalone Q3 seams compile fullgraph=True with exact 0.0 parity vs eager!
    def _seams_fn(q, k, v, w2, wt, inw, kt, st, ow):
        z, vo = hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, False)
        return hyena_q3_post_fft(z, kt, st, vo, ow, 1e-6, False)

    seams_comp = torch.compile(_seams_fn, fullgraph=True)
    q0 = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    w20 = torch.randn((3 * C, 1, 1, 3, 3), device="cuda", dtype=torch.bfloat16) * 0.1
    wt0 = torch.randn((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.bfloat16) * 0.1
    inw0 = torch.ones((C,), device="cuda", dtype=torch.bfloat16)
    kt0 = torch.randn((1, C // 8, 2 * T - 1), device="cuda", dtype=torch.bfloat16) * 0.1
    st0 = torch.randn((C,), device="cuda", dtype=torch.bfloat16) * 0.1
    ow0 = torch.ones((C,), device="cuda", dtype=torch.bfloat16)

    args_e = [t.clone().requires_grad_(True) for t in (q0, k0, v0, w20, wt0, inw0, kt0, st0, ow0)]
    args_c = [t.clone().requires_grad_(True) for t in (q0, k0, v0, w20, wt0, inw0, kt0, st0, ow0)]
    ye_s = _seams_fn(*args_e)
    ye_s.backward(dy)
    yc_s = seams_comp(*args_c)
    yc_s.backward(dy)
    assert (yc_s - ye_s).abs().max().item() == 0.0
    for te, tc in zip(args_e, args_c):
        assert (tc.grad - te.grad).abs().max().item() == 0.0


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_zero_atomic_bit_for_bit_determinism() -> None:
    torch.manual_seed(909)
    B, T, H, W, C = 2, 8, 24, 24, 256
    m = _make_hyena(d_model=C, kernel_group_size=8, causal_temporal=False).cuda().to(torch.bfloat16)
    patch_hyena_q3_wave7(m)
    x = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    ref_y = None
    ref_dx = None
    ref_gp = None
    for _ in range(3):
        m.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_(True)
        yi = m(xi)
        yi.backward(dy)
        if ref_y is None:
            ref_y = yi.detach().clone()
            ref_dx = xi.grad.detach().clone()
            ref_gp = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
        else:
            assert (yi - ref_y).abs().max().item() == 0.0
            assert (xi.grad - ref_dx).abs().max().item() == 0.0
            for k, g_ref in ref_gp.items():
                g_cur = dict(m.named_parameters())[k].grad
                assert (g_cur - g_ref).abs().max().item() == 0.0, f"Non-deterministic grad on {k}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_blackwell_smem_and_zero_spills_audit() -> None:
    """Exercise all Q3 Seam 1 & Seam 2 kernels on production 400M dims and assert SMEM <= 99 KiB & 0 spills."""
    torch.manual_seed(1010)
    B, T, H, W, C = 2, 8, 32, 32, 2048
    m = _make_hyena(d_model=C, kernel_group_size=8, causal_temporal=False).cuda().to(torch.bfloat16)
    patch_hyena_q3_wave7(m)
    x = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = m(x)
    y.backward(torch.randn_like(y))
    torch.cuda.synchronize()

    kernels = get_q3_compiled_kernels()
    expected = {
        "s1_dw2d_fwd",
        "s1_dw1d_qk_fwd",
        "s1_dw1d_v_fwd",
        "s1_in_norm_bhl",
        "s1_crms_bhl",
        "s1_dw1d_qk_gate_bwd",
        "s1_dw1d_v_bwd",
        "s1_dw2d_bwd_dx",
        "s1_dw2d_bwd_dw",
        "s2_conv1d_t_fwd",
        "s2_outer_gate_fwd",
        "s2_rms_scale_blh",
        "s2_crms_blh",
        "s2_outer_gate_bwd",
        "s2_conv1d_t_bwd",
        "s2_dM_to_dst",
        "s2_dM_to_dkt",
    }
    assert expected.issubset(set(kernels.keys())), f"Missing kernels: {expected - set(kernels.keys())}"
    for name, comp in kernels.items():
        smem = comp.metadata.shared
        spills = getattr(comp, "n_spills", 0)
        assert smem <= 99 * 1024, f"{name} exceeded 99 KiB SMEM: {smem} B"
        assert spills == 0, f"{name} spilled registers: n_spills={spills}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_saved_activation_vram_reduction_2x_hyena() -> None:
    """Verify real CUDA saved-activation VRAM drop across 2x HyenaND3D (512^2 B=4 T=8 C=2048) >= 1.0 GiB."""
    torch.manual_seed(1111)
    B, T, H, W, C = 4, 8, 32, 32, 2048

    def _measure_saved_mb(use_q3: bool) -> float:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        m1 = _make_hyena(d_model=C, kernel_group_size=8).cuda().to(torch.bfloat16)
        m2 = _make_hyena(d_model=C, kernel_group_size=8).cuda().to(torch.bfloat16)
        if use_q3:
            patch_hyena_q3_wave7(m1)
            patch_hyena_q3_wave7(m2)
        x = torch.randn((B, T, H, W, C), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        y = m2(m1(x))
        torch.cuda.synchronize()
        saved_mb = (torch.cuda.memory_allocated() - base_mem) / (1024.0 * 1024.0)
        y.backward(torch.randn_like(y))
        del m1, m2, x, y
        torch.cuda.empty_cache()
        return saved_mb

    from gb300_speedup_lab.loss_corr import corr_hyena_fast as _chf

    if _chf.hyena_upstream_native_gen10():
        # bb0530a+: upstream HyenaND3D natively runs Q3 pre/post-FFT, so the "pre-Q3" reference no longer exists and
        # `patch_hyena_q3_wave7` delegates. Guard instead: delegated == upstream, and upstream-native is at least as
        # lean as the legacy lab Q3 shim (forced install).
        mb_up = _measure_saved_mb(False)
        mb_pat = _measure_saved_mb(True)
        # Same code path -> only caching-allocator noise (measured 4.3 MiB of 3117 MiB on GB300).
        assert abs(mb_pat - mb_up) <= 0.01 * mb_up + 8.0, f"delegated q3 != upstream: {mb_pat:.1f} vs {mb_up:.1f} MiB"
        _orig_native = _chf.hyena_upstream_native_gen10
        _chf.hyena_upstream_native_gen10 = lambda: False  # type: ignore[assignment]
        try:
            mb_leg = _measure_saved_mb(True)
        finally:
            _chf.hyena_upstream_native_gen10 = _orig_native  # type: ignore[assignment]
        assert mb_up <= mb_leg + 0.01 * mb_leg + 8.0, f"upstream-native {mb_up:.1f} MiB > legacy lab Q3 {mb_leg:.1f} MiB"
        return

    mb_060 = _measure_saved_mb(False)
    mb_q3 = _measure_saved_mb(True)
    saved_delta_mb = mb_060 - mb_q3
    # Theoretical: 2 * 4 * 134.22 MiB = 1073.74 MiB (-1.05 GiB)
    assert saved_delta_mb >= 1000.0, (
        f"Expected >= 1000 MiB saved activation VRAM drop across 2xH (512^2 T=8), "
        f"got 060f16e={mb_060:.1f} MiB vs q3={mb_q3:.1f} MiB (delta={saved_delta_mb:.1f} MiB)"
    )
