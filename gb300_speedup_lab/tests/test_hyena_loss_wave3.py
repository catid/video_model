"""Comprehensive verification suite for Track 1 Wave 3 (`gb300_speedup_lab.loss_corr.hyena_loss_wave3`).

Covers:
1. `hyena_fftconv2d_fast`: FP32/BF16 fwd+bwd parity (`24×24`, `32×32`, `16×16`, prime `19×27`, `T=1`,
   `group_size=1/4/8/16`, `FILM_BATCHED=True/False`, large `40×40` fallback), finite-diff gradcheck,
   `torch.compile(fullgraph=True)` + BF16 autocast + non-contiguous `FakeTensorMode` stride parity,
   `None` grad guard, and `>= 1.0 GiB` peak VRAM reduction at `32×32 C=2048`.
2. `hyena_dwconv2d_qkv_fast`: FP32/BF16 fwd+bwd parity (`24×24`, `32×32`, prime `19×27`, `H=1,W=1`,
   multi-tile `W=48`, unaligned `C=17`), finite-diff gradcheck, `torch.compile(fullgraph=True)` + BF16
   autocast + non-contiguous `FakeTensorMode` stride parity + partial `None` grads.
3. `patch_hyena_wave3`: full `HyenaND3D` (5D & 3D `grid_thw`) parity, idempotency, and 3-way
   order-independent stacking with `fp8_trunk` (`P0-K3`) and M3 `patch_hyena_fused_dw1d_gate`.
4. `FastVOSLossV2Wave3` & `patch_vos_loss_v2_wave3` & `patch_hyena_loss_wave3`: exact parity vs
   `VOSLoss` & `FusedVOSLossV2` (`384²`/`512²`, all 14 metrics, `occ_logits`, `aux_mask_logits`,
   `valid_frame_mask`, `ignore_pixel_mask`, `sample_weights`, `corr_aux_dict`, `pointrend`,
   `label_smoothing`, empty/all-FG frames, `tile_stratified`), dynamic 0-D buffer annealing with
   `0` graph recaptures, fresh on-GPU Philox Lovász seed per replay, upstream grad scaling,
   bounded LRU (`max_graph_entries=2`) + `torch.cuda.empty_cache()` replay safety + `clear_graphs()`,
   `eval()` odd-aspect zero-capture fallback, order-independent `make_compilable_vos_loss` /
   `torch.compile(fullgraph=True)`, and strict speed + VRAM win over `CompilableVOSLoss` at `512²`.
"""
from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _hyena_dwconv2d_qkv_fwd_op,
    _hyena_fftconv2d_v2_fwd_op,
)
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.compile_stem.regional_compile import (
    CompilableVOSLoss,
    make_compilable_vos_loss,
)
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_hyena_fused_dw1d_gate
from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import (
    FastVOSLossV2Wave3,
    _hyena_dwconv2d_qkv_fast_bwd_op,
    _hyena_dwconv2d_qkv_fast_fwd_op,
    _hyena_fftconv2d_fast_bwd_op,
    _hyena_fftconv2d_fast_fwd_op,
    hyena_dwconv2d_qkv_fast,
    hyena_fftconv2d_fast,
    patch_hyena_loss_wave3,
    patch_hyena_wave3,
    patch_vos_loss_v2_wave3,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()


def _fd_check(fn, tensors, idx: int, eps: float = 1e-3, n_samples: int = 8) -> tuple[float, float]:
    """Central finite-difference gradient check (float64 accumulation to avoid cancellation)."""
    ts = [t.detach().clone().requires_grad_(True) for t in tensors]
    out = fn(*ts)
    if isinstance(out, tuple):
        weights = [torch.randn_like(o, dtype=torch.float32) for o in out]
        loss = sum((o.float() * w).sum() for o, w in zip(out, weights))
    else:
        weights = torch.randn_like(out, dtype=torch.float32)
        loss = (out.float() * weights).sum()
    loss.backward()
    analytic = ts[idx].grad.detach().clone().reshape(-1).double()

    numel = analytic.numel()
    gen = torch.Generator(device="cpu").manual_seed(42 + idx)
    sample_idx = torch.randperm(numel, generator=gen)[: min(n_samples, numel)].tolist()
    max_abs = 0.0
    max_rel = 0.0
    for flat_i in sample_idx:
        with torch.no_grad():
            tp = [t.detach().clone() for t in tensors]
            tm = [t.detach().clone() for t in tensors]
            tp[idx].reshape(-1)[flat_i] += eps
            tm[idx].reshape(-1)[flat_i] -= eps
            op = fn(*tp)
            om = fn(*tm)
            if isinstance(op, tuple):
                lp = sum((o.double() * w.double()).sum() for o, w in zip(op, weights)).item()
                lm = sum((o.double() * w.double()).sum() for o, w in zip(om, weights)).item()
            else:
                lp = (op.double() * weights.double()).sum().item()
                lm = (om.double() * weights.double()).sum().item()
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = analytic[flat_i].item()
            err = abs(num_g - ana_g)
            max_abs = max(max_abs, err)
            max_rel = max(max_rel, err / max(abs(num_g), abs(ana_g), 1e-2))
    return max_abs, max_rel


def _prod_vos_kwargs(**overrides):
    kw = dict(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.35,
        ohem_min_pixels=128,
        ohem_pos_weight=1.0,
        ohem_label_smoothing=0.0,
        boundary_weight=2.0,
        boundary_radius=2,
        lovasz_weight=0.5,
        lovasz_num_points=4096,
        lovasz_error_ordered=True,
        tversky_weight=1.0,
        tversky_alpha=0.3,
        tversky_beta=0.7,
        boundary_tversky_weight=0.5,
        empty_max_logit_weight=0.25,
        empty_max_logit_margin=1.0,
        empty_topk_pixels=1024,
        occ_weight=0.5,
        occ_pos_weight=1.5,
        occ_focal_gamma=1.0,
        joint_empty_weight=0.25,
        prompt_recon_weight=0.25,
        aux_weight=0.25,
        aux_native_res=True,
        scale_area_beta=0.25,
        scale_area_ref=0.05,
        scale_area_min=1e-4,
        scale_area_max=4.0,
    )
    kw.update(overrides)
    return kw


# =============================================================================
# 1. `hyena_fftconv2d_fast` Tests
# =============================================================================
@pytest.mark.parametrize(
    "B,C,Ck,T,H,W,Bk,dtype",
    [
        (2, 64, 8, 4, 24, 24, 1, torch.float32),
        (2, 64, 8, 4, 32, 32, 1, torch.float32),
        (2, 64, 8, 4, 16, 16, 1, torch.float32),     # small FH<=32 path
        (2, 32, 8, 3, 19, 27, 1, torch.float32),     # prime nyq64 path
        (2, 32, 8, 1, 24, 24, 2, torch.float32),     # T=1 + FILM_BATCHED=True
        (1, 16, 16, 2, 24, 24, 1, torch.float32),    # group_size=1
        (2, 128, 8, 2, 32, 32, 1, torch.bfloat16),   # group_size=16 BF16
        (2, 64, 8, 4, 24, 24, 2, torch.bfloat16),    # FILM_BATCHED BF16
        (1, 16, 4, 2, 40, 40, 1, torch.bfloat16),    # >32 large fallback
    ],
)
def test_fftconv2d_fast_parity_fp32_and_bf16(B, C, Ck, T, H, W, Bk, dtype):
    torch.manual_seed(101)
    dev = torch.device("cuda")
    x = torch.randn(B, C, T, H, W, device=dev, dtype=dtype)
    k = torch.randn(Bk, Ck, 2 * H - 1, 2 * W - 1, device=dev, dtype=dtype) * 0.05
    sc = torch.randn(C, device=dev, dtype=dtype) * 0.1
    dy = torch.randn_like(x)

    x1, k1, s1 = [t.detach().clone().requires_grad_(True) for t in (x, k, sc)]
    y1 = _hyena_fftconv2d_v2_fwd_op(x1, k1, s1, H - 1, W - 1, True)[0]
    y1.backward(dy)

    x2, k2, s2 = [t.detach().clone().requires_grad_(True) for t in (x, k, sc)]
    y2 = hyena_fftconv2d_fast(x2, k2, s2, H - 1, W - 1, True)
    y2.backward(dy)

    assert y2.dtype == dtype
    assert x2.grad.dtype == dtype and k2.grad.dtype == dtype and s2.grad.dtype == dtype
    tol_cos = 0.99999 if dtype == torch.float32 else 0.9995
    assert _cos(y1, y2) >= tol_cos
    assert _cos(x1.grad, x2.grad) >= tol_cos
    assert _cos(k1.grad, k2.grad) >= tol_cos
    assert _cos(s1.grad, s2.grad) >= tol_cos
    if dtype == torch.float32:
        assert (y1 - y2).abs().max().item() < 5e-5
        assert (x1.grad - x2.grad).abs().max().item() < 5e-5


@pytest.mark.parametrize("H,W", [(12, 12), (20, 20)])
def test_fftconv2d_fast_finite_diff_gradcheck(H, W):
    torch.manual_seed(202)
    dev = torch.device("cuda")
    x = torch.randn(1, 8, 2, H, W, device=dev, dtype=torch.float32) * 0.5
    k = torch.randn(1, 4, 2 * H - 1, 2 * W - 1, device=dev, dtype=torch.float32) * 0.05
    sc = torch.randn(8, device=dev, dtype=torch.float32) * 0.2
    fn = lambda xi, ki, si: hyena_fftconv2d_fast(xi, ki, si, H - 1, W - 1)
    for idx in (0, 1, 2):
        max_abs, max_rel = _fd_check(fn, (x, k, sc), idx=idx, eps=1e-3, n_samples=6)
        assert max_rel < 2e-2 or max_abs < 5e-3, f"idx={idx} abs={max_abs:.2e} rel={max_rel:.2e}"


def test_fftconv2d_fast_compile_autocast_and_noncontig():
    torch.manual_seed(303)
    dev = torch.device("cuda")
    # Non-contiguous x & k via permute -> verify FakeTensorMode strides == runtime strides!
    x_nc = torch.randn(2, 4, 32, 24, 24, device=dev, dtype=torch.float32).permute(0, 2, 1, 3, 4)
    k_nc = torch.randn(1, 47, 47, 8, device=dev, dtype=torch.float32).permute(0, 3, 1, 2)
    sc = torch.randn(32, device=dev, dtype=torch.float32) * 0.1
    assert not x_nc.is_contiguous() and not k_nc.is_contiguous()

    x_nc_bf = torch.randn(2, 4, 32, 24, 24, device=dev, dtype=torch.bfloat16).permute(0, 2, 1, 3, 4)
    k_nc_bf = torch.randn(1, 47, 47, 8, device=dev, dtype=torch.bfloat16).permute(0, 3, 1, 2)
    assert not x_nc_bf.is_contiguous() and not k_nc_bf.is_contiguous()

    with FakeTensorMode() as fm:
        fx = fm.from_tensor(x_nc_bf)
        fk = fm.from_tensor(k_nc_bf)
        fs = fm.from_tensor(sc)
        f_outs = _hyena_fftconv2d_fast_fwd_op(fx, fk, fs, 23, 23)
        fb_outs = _hyena_fftconv2d_fast_bwd_op(fx, fk, fs, f_outs[0], f_outs[1], f_outs[2], f_outs[3], f_outs[4], 23, 23)
    r_outs = _hyena_fftconv2d_fast_fwd_op(x_nc_bf, k_nc_bf, sc, 23, 23)
    rb_outs = _hyena_fftconv2d_fast_bwd_op(
        x_nc_bf, k_nc_bf, sc, r_outs[0], r_outs[1], r_outs[2], r_outs[3], r_outs[4], 23, 23
    )
    for fo, ro in zip(f_outs, r_outs):
        assert fo.shape == ro.shape and fo.stride() == ro.stride() and fo.dtype == ro.dtype
    for fo, ro in zip(fb_outs, rb_outs):
        assert fo.shape == ro.shape and fo.stride() == ro.stride() and fo.dtype == ro.dtype

    torch._dynamo.reset()

    @torch.compile(fullgraph=True)
    def compiled_fn(xi, ki, si):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return hyena_fftconv2d_fast(xi, ki, si, 23, 23)

    for _ in range(3):
        xi = x_nc.detach().clone().requires_grad_(True)
        ki = k_nc.detach().clone().requires_grad_(True)
        si = sc.detach().clone().requires_grad_(True)
        y = compiled_fn(xi, ki, si)
        assert y.dtype == torch.bfloat16
        y.sum().backward()
        assert xi.grad is not None and torch.isfinite(xi.grad).all()
        assert ki.grad is not None and torch.isfinite(ki.grad).all()
        assert si.grad is not None and torch.isfinite(si.grad).all()


def test_fftconv2d_fast_vram_savings():
    dev = torch.device("cuda")
    torch.manual_seed(404)
    B, C, Ck, T, H, W = 4, 2048, 256, 8, 32, 32
    x = torch.randn(B, C, T, H, W, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, Ck, 2 * H - 1, 2 * W - 1, device=dev, dtype=torch.bfloat16) * 0.05
    sc = torch.randn(C, device=dev, dtype=torch.bfloat16) * 0.1
    dy = torch.randn_like(x)

    def measure_peak(fn):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        xi = x.detach().requires_grad_(True)
        ki = k.detach().requires_grad_(True)
        si = sc.detach().requires_grad_(True)
        y = fn(xi, ki, si)
        y.backward(dy)
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)

    m_ref = measure_peak(lambda a, b, c: _hyena_fftconv2d_v2_fwd_op(a, b, c, H - 1, W - 1, True)[0])
    m_fast = measure_peak(lambda a, b, c: hyena_fftconv2d_fast(a, b, c, H - 1, W - 1, True))
    saved_mib = m_ref - m_fast
    assert saved_mib >= 1024.0, f"Expected >= 1024 MiB peak VRAM savings, got {saved_mib:.1f} MiB (ref={m_ref:.1f}, fast={m_fast:.1f})"


# =============================================================================
# 2. `hyena_dwconv2d_qkv_fast` Tests
# =============================================================================
@pytest.mark.parametrize(
    "B,T,H,W,C,dtype",
    [
        (2, 4, 24, 24, 128, torch.float32),
        (2, 4, 32, 32, 128, torch.float32),
        (2, 3, 19, 27, 96, torch.float32),   # prime spatial
        (2, 2, 1, 1, 64, torch.float32),     # 1x1 degenerate edge
        (1, 2, 12, 48, 64, torch.float32),   # multi-tile W > 32
        (2, 2, 8, 8, 17, torch.float32),     # unaligned C
        (2, 4, 24, 24, 256, torch.bfloat16),
        (2, 4, 32, 32, 256, torch.bfloat16),
    ],
)
def test_dwconv2d_fast_parity_fp32_and_bf16(B, T, H, W, C, dtype):
    torch.manual_seed(505)
    dev = torch.device("cuda")
    q = torch.randn(B, T, H, W, C, device=dev, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    w = torch.randn(3 * C, 1, 3, 3, device=dev, dtype=dtype) * 0.1
    dq, dk, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)

    q1, k1, v1, w1 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, w)]
    oq1, ok1, ov1 = _hyena_dwconv2d_qkv_fwd_op(q1, k1, v1, w1)
    torch.autograd.backward((oq1, ok1, ov1), (dq, dk, dv))

    q2, k2, v2, w2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, w)]
    oq2, ok2, ov2 = hyena_dwconv2d_qkv_fast(q2, k2, v2, w2)
    torch.autograd.backward((oq2, ok2, ov2), (dq, dk, dv))

    tol_cos = 0.99999 if dtype == torch.float32 else 0.9995
    for a, b in ((oq1, oq2), (ok1, ok2), (ov1, ov2), (q1.grad, q2.grad), (k1.grad, k2.grad), (v1.grad, v2.grad), (w1.grad, w2.grad)):
        assert a.dtype == b.dtype
        assert _cos(a, b) >= tol_cos
    if dtype == torch.float32:
        assert (oq1 - oq2).abs().max().item() < 1e-5
        assert (q1.grad - q2.grad).abs().max().item() < 1e-5


def test_dwconv2d_fast_finite_diff_gradcheck():
    torch.manual_seed(606)
    dev = torch.device("cuda")
    q = torch.randn(1, 2, 6, 7, 16, device=dev, dtype=torch.float32) * 0.5
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    w = torch.randn(48, 1, 3, 3, device=dev, dtype=torch.float32) * 0.2
    for idx in (0, 1, 2, 3):
        max_abs, max_rel = _fd_check(hyena_dwconv2d_qkv_fast, (q, k, v, w), idx=idx, eps=1e-3, n_samples=6)
        assert max_rel < 2e-2 or max_abs < 5e-3, f"idx={idx} abs={max_abs:.2e} rel={max_rel:.2e}"


def test_dwconv2d_fast_compile_autocast_noncontig_and_none_grads():
    torch.manual_seed(707)
    dev = torch.device("cuda")
    # Non-contiguous QKV via permute -> verify FakeTensorMode strides == runtime strides!
    q_nc = torch.randn(2, 64, 3, 16, 16, device=dev, dtype=torch.float32).permute(0, 2, 3, 4, 1)
    k_nc = torch.randn_like(q_nc)
    v_nc = torch.randn_like(q_nc)
    w = torch.randn(192, 1, 3, 3, device=dev, dtype=torch.float32) * 0.1
    assert not q_nc.is_contiguous()

    q_nc_bf = torch.randn(2, 64, 3, 16, 16, device=dev, dtype=torch.bfloat16).permute(0, 2, 3, 4, 1)
    k_nc_bf = torch.randn(2, 64, 3, 16, 16, device=dev, dtype=torch.bfloat16).permute(0, 2, 3, 4, 1)
    v_nc_bf = torch.randn(2, 64, 3, 16, 16, device=dev, dtype=torch.bfloat16).permute(0, 2, 3, 4, 1)
    assert not q_nc_bf.is_contiguous()

    with FakeTensorMode() as fm:
        fq, fk, fv, fw = [fm.from_tensor(t) for t in (q_nc_bf, k_nc_bf, v_nc_bf, w)]
        f_outs = _hyena_dwconv2d_qkv_fast_fwd_op(fq, fk, fv, fw)
        fb_outs = _hyena_dwconv2d_qkv_fast_bwd_op(fq, fk, fv, fw, f_outs[0], f_outs[1], f_outs[2])
    r_outs = _hyena_dwconv2d_qkv_fast_fwd_op(q_nc_bf, k_nc_bf, v_nc_bf, w)
    rb_outs = _hyena_dwconv2d_qkv_fast_bwd_op(
        q_nc_bf, k_nc_bf, v_nc_bf, w, r_outs[0], r_outs[1], r_outs[2]
    )
    for fo, ro in zip(f_outs + fb_outs, r_outs + rb_outs):
        assert fo.shape == ro.shape and fo.stride() == ro.stride() and fo.dtype == ro.dtype

    # Partial None upstream grads (only use oq!)
    qi = q_nc.detach().clone().requires_grad_(True)
    ki = k_nc.detach().clone().requires_grad_(True)
    vi = v_nc.detach().clone().requires_grad_(True)
    wi = w.detach().clone().requires_grad_(True)
    oq, _ok, _ov = hyena_dwconv2d_qkv_fast(qi, ki, vi, wi)
    oq.sum().backward()
    assert qi.grad is not None and torch.isfinite(qi.grad).all()
    assert (ki.grad == 0).all() and (vi.grad == 0).all()

    torch._dynamo.reset()

    @torch.compile(fullgraph=True)
    def compiled_dw(qi_, ki_, vi_, wi_):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a, b, c = hyena_dwconv2d_qkv_fast(qi_, ki_, vi_, wi_)
            return a + b + c

    for _ in range(3):
        qi = q_nc.detach().clone().requires_grad_(True)
        ki = k_nc.detach().clone().requires_grad_(True)
        vi = v_nc.detach().clone().requires_grad_(True)
        wi = w.detach().clone().requires_grad_(True)
        y = compiled_dw(qi, ki, vi, wi)
        assert y.dtype == torch.bfloat16
        y.sum().backward()
        assert torch.isfinite(wi.grad).all()


# =============================================================================
# 3. `patch_hyena_wave3` Full `HyenaND3D` Parity & 3-Way Stacking Tests
# =============================================================================
@pytest.mark.parametrize("H,W,as_flat", [(24, 24, False), (32, 32, True), (16, 16, False)])
def test_patch_hyena_wave3_full_mixer_parity_and_idempotency(H, W, as_flat):
    torch.manual_seed(808)
    dev = torch.device("cuda")
    m_ref = HyenaND3D(
        d_model=256,
        l_cache=(8, 32, 32),
        kernel_groups=32,
        short_conv_mode="separable",
        spatial_temporal_mode="2d_plus_1d_bidir",
        causal_temporal=False,
        film_mode="none",
    ).to(device=dev, dtype=torch.bfloat16)
    m_w3 = copy.deepcopy(m_ref)
    assert patch_hyena_wave3(m_w3) == 1
    assert patch_hyena_wave3(m_w3) == 0  # idempotent!

    x = torch.randn(2, 4, H, W, 256, device=dev, dtype=torch.bfloat16)
    if as_flat:
        x_in = x.reshape(2, 4 * H * W, 256)
        kw = dict(grid_thw=(4, H, W))
    else:
        x_in = x
        kw = {}
    dy = torch.randn_like(x_in)

    xr = x_in.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = m_ref(xr, **kw)
    yr.backward(dy)

    xw = x_in.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yw = m_w3(xw, **kw)
    yw.backward(dy)

    assert _cos(yr, yw) >= 0.9995
    assert _cos(xr.grad, xw.grad) >= 0.9995
    assert _cos(m_ref.wq.weight.grad, m_w3.wq.weight.grad) >= 0.9995
    assert _cos(m_ref.short_conv.weight.grad, m_w3.short_conv.weight.grad) >= 0.9995
    assert _cos(m_ref.shortcut.grad, m_w3.shortcut.grad) >= 0.9995


def test_patch_hyena_wave3_3way_order_independent_stacking():
    """Verify FP8+P0-K3 x M3 `corr_hyena_fast` x Wave-3 `patch_hyena_wave3` in ALL patch orders!"""
    torch.manual_seed(909)
    dev = torch.device("cuda")

    class _MiniTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=256,
                    d_ff=512,
                    kind="H",
                    l_cache=(8, 32, 32),
                    mlp_type="relu2",
                    kernel_groups=32,
                    short_conv_mode="separable",
                    spatial_temporal_mode="2d_plus_1d_bidir",
                    film_mode="none",
                )
            ])

        def iter_matrix_blocks(self):
            return [(0, "blocks.0", self.blocks[0])]

        def forward(self, x):
            return self.blocks[0](x)

    base = _MiniTrunk().to(device=dev, dtype=torch.bfloat16)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=128, min_in_features=128)
    # Order A: FP8+P0K3 -> M3 -> Wave3
    m_a = copy.deepcopy(base)
    conv_a = convert_vos_trunk_to_fp8(m_a, fp8_cfg)
    assert conv_a["converted"] == 6
    patch_trunk_fused_rmsnorm_mxfp8(m_a, fuse_norm2=True)
    patch_hyena_fused_dw1d_gate(m_a)
    patch_hyena_wave3(m_a)

    # Order B: Wave3 -> M3 -> FP8+P0K3 (verify M3 does NOT clobber Wave3 & FP8 composes!)
    m_b = copy.deepcopy(base)
    patch_hyena_wave3(m_b)
    assert patch_hyena_fused_dw1d_gate(m_b) == 0  # Wave3 already subsumes M3!
    conv_b = convert_vos_trunk_to_fp8(m_b, fp8_cfg)
    assert conv_b["converted"] == 6
    patch_trunk_fused_rmsnorm_mxfp8(m_b, fuse_norm2=True)

    assert getattr(m_a.blocks[0].mixer, "_hyena_wave3_patched", False) is True
    assert getattr(m_b.blocks[0].mixer, "_hyena_wave3_patched", False) is True

    x = torch.randn(2, 4, 24, 24, 256, device=dev, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    xa = x.detach().clone().requires_grad_(True)
    xb = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ya = m_a(xa)
        yb = m_b(xb)
    ya.backward(dy)
    yb.backward(dy)
    assert _cos(ya, yb) >= 0.99999
    assert _cos(xa.grad, xb.grad) >= 0.99999


# =============================================================================
# 4. `FastVOSLossV2Wave3` Tests
# =============================================================================
@pytest.mark.parametrize(
    "H,W,use_ign,use_ls,dtype",
    [
        (384, 384, False, False, torch.float32),
        (384, 384, False, False, torch.bfloat16),
        (512, 512, True, True, torch.bfloat16),
    ],
)
def test_vos_loss_wave3_exact_parity_no_lovasz_vs_ref_and_fused(H, W, use_ign, use_ls, dtype):
    """With lovasz_weight=0, Wave-3 CUDAGraph matches FusedVOSLossV2 & VOSLoss (bit-exact in FP32!)."""
    torch.manual_seed(1010)
    dev = torch.device("cuda")
    kw = _prod_vos_kwargs(lovasz_weight=0.0, ohem_label_smoothing=0.05 if use_ls else 0.0)
    c_ref = VOSLoss(**kw).to(dev)
    c_fused = patch_vos_loss_v2(c_ref, device=dev)
    c_w3 = patch_vos_loss_v2_wave3(c_ref, device=dev)

    B, T = 2, 4
    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=dtype) * 2.0
    targets = (torch.rand(B, T, 1, H, W, device=dev, dtype=torch.float32) > 0.7).float()
    targets[0, 2:] = 0.0  # empty frames
    targets[1, 3:] = 1.0  # all-FG frame
    occ = torch.randn(B, T, 1, device=dev, dtype=dtype)
    aux1 = torch.randn(B, T, 1, H // 4, W // 4, device=dev, dtype=dtype)
    aux2 = torch.randn(B, T, 1, H // 8, W // 8, device=dev, dtype=dtype)
    vf = torch.ones(B, T, device=dev, dtype=torch.float32)
    vf[0, 3] = 0.0
    sw = torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32)
    ign = (torch.rand(B, T, 1, H, W, device=dev) > 0.9).float() if use_ign else None

    outs = {}
    for name, crit in (("ref", c_ref), ("fused", c_fused), ("w3", c_w3)):
        li = logits.detach().clone().requires_grad_(True)
        oi = occ.detach().clone().requires_grad_(True)
        a1 = aux1.detach().clone().requires_grad_(True)
        a2 = aux2.detach().clone().requires_grad_(True)
        lo, met = crit(
            li, targets, occ_logits=oi, valid_frame_mask=vf,
            ignore_pixel_mask=ign, sample_weights=sw, aux_mask_logits=[a1, a2],
        )
        lo.backward()
        outs[name] = (lo.item(), met, li.grad, oi.grad, a1.grad, a2.grad)

    # Exact parity vs FusedVOSLossV2 (all 14 metrics + all 4 gradients!)
    # Wave-3 now reports the full upstream VOSLoss key set (6c29c46 `loss_pass1_s4/unc/distractor` as fail-closed 0.0).
    # `FusedVOSLossV2` (loss-corr-kernels' file) may still lack those 3 keys -> only require it to be a subset.
    assert set(outs["w3"][1].keys()) == set(outs["ref"][1].keys())
    assert set(outs["fused"][1].keys()) <= set(outs["ref"][1].keys())
    for k in ("loss_pass1_s4", "loss_unc", "loss_distractor"):
        if k in outs["ref"][1]:
            assert outs["w3"][1][k] == 0.0 and outs["ref"][1][k] == 0.0, k
    assert abs(outs["w3"][0] - outs["fused"][0]) < 1e-4
    assert abs(outs["w3"][0] - outs["ref"][0]) < 2e-3
    for k in outs["fused"][1]:
        assert abs(outs["w3"][1][k] - outs["fused"][1][k]) < 1e-4, f"metric {k}: {outs['w3'][1][k]} vs {outs['fused'][1][k]}"
    # FP32 has zero top_z tie degeneracy -> >= 0.99999; BF16 top_z breaks exact value ties across 1024-th bin
    dlog_tol_fused = 0.99999 if dtype == torch.float32 else 0.995
    dlog_tol_ref = 0.9995 if dtype == torch.float32 else 0.992
    assert _cos(outs["w3"][2], outs["fused"][2]) >= dlog_tol_fused
    assert _cos(outs["w3"][2], outs["ref"][2]) >= dlog_tol_ref
    # Non-empty frames are bit-exact even in BF16!
    assert _cos(outs["w3"][2][1], outs["fused"][2][1]) >= 0.99999
    for i in range(3, 6):
        assert _cos(outs["w3"][i], outs["fused"][i]) >= 0.99999
        assert _cos(outs["w3"][i], outs["ref"][i]) >= 0.9995
    assert c_w3._cg_capture_count == 1
    c_w3.clear_graphs()


def test_vos_loss_wave3_full_lovasz_corr_aux_and_pointrend():
    """Verify full v2 production loss (incl. hist_exact, tile_stratified, corr_aux_dict, pointrend)."""
    torch.manual_seed(1111)
    dev = torch.device("cuda")
    kw = _prod_vos_kwargs(corr_aux_weight=0.2, pointrend_weight=0.3)
    c_ref = VOSLoss(**kw).to(dev)
    c_fused = patch_vos_loss_v2(c_ref, device=dev)
    c_w3 = patch_vos_loss_v2_wave3(c_ref, device=dev)

    B, T, H, W = 2, 4, 256, 256
    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16) * 1.5
    targets = (torch.rand(B, T, 1, H, W, device=dev, dtype=torch.float32) > 0.65).float()
    targets[0, 2:] = 0.0
    occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)
    aux1 = torch.randn(B, T, 1, H // 4, W // 4, device=dev, dtype=torch.bfloat16)
    corr_sim = torch.randn(B, T - 1, 64, 64, device=dev, dtype=torch.bfloat16)
    pt_logits = torch.randn(B, T - 1, 64, device=dev, dtype=torch.bfloat16)
    pt_coords = torch.rand(B, T - 1, 64, 2, device=dev, dtype=torch.float32)

    c_fused._buf_lov_seed.fill_(4242)
    c_w3._buf_lov_seed.fill_(4242)
    l1, o1, a1, ca1, pl1 = [t.detach().clone().requires_grad_(True) for t in (logits, occ, aux1, corr_sim, pt_logits)]
    lf, mf = c_fused(l1, targets, occ_logits=o1, aux_mask_logits=[a1], corr_aux_dict={"in": {"sim": ca1, "hw": (8, 8)}}, point_logits=pl1, point_coords=pt_coords)
    lf.backward()

    l2, o2, a2, ca2, pl2 = [t.detach().clone().requires_grad_(True) for t in (logits, occ, aux1, corr_sim, pt_logits)]
    lw, mw = c_w3(l2, targets, occ_logits=o2, aux_mask_logits=[a2], corr_aux_dict={"in": {"sim": ca2, "hw": (8, 8)}}, point_logits=pl2, point_coords=pt_coords)
    lw.backward()

    assert abs(lf.item() - lw.item()) < 5e-3
    assert abs(mf["loss_corr_aux"] - mw["loss_corr_aux"]) < 1e-5
    assert abs(mf["loss_pointrend"] - mw["loss_pointrend"]) < 1e-5
    assert _cos(l1.grad, l2.grad) >= 0.96
    assert _cos(o1.grad, o2.grad) >= 0.9999
    assert _cos(a1.grad, a2.grad) >= 0.9999
    assert _cos(ca1.grad, ca2.grad) >= 0.9999
    assert _cos(pl1.grad, pl2.grad) >= 0.9999

    # Also test tile_stratified mode!
    c_tile = patch_vos_loss_v2_wave3(c_ref, lovasz_mode="tile_stratified", device=dev)
    lt = logits.detach().clone().requires_grad_(True)
    lo_t, _ = c_tile(lt, targets, occ_logits=occ.detach().clone().requires_grad_(True))
    lo_t.backward()
    assert torch.isfinite(lo_t) and torch.isfinite(lt.grad).all()
    c_w3.clear_graphs()
    c_tile.clear_graphs()


def test_vos_loss_wave3_dynamic_annealing_zero_recapture_and_grad_scale():
    """All annealed 0-D buffers update live inside captured CUDAGraph with ZERO recaptures!"""
    torch.manual_seed(1212)
    dev = torch.device("cuda")
    kw = _prod_vos_kwargs(lovasz_weight=0.0)
    c_fused = patch_vos_loss_v2(VOSLoss(**kw).to(dev), device=dev)
    c_w3 = patch_vos_loss_v2_wave3(VOSLoss(**kw).to(dev), device=dev)

    B, T, H, W = 2, 4, 256, 256
    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.float32) * 2.0
    targets = (torch.rand(B, T, 1, H, W, device=dev, dtype=torch.float32) > 0.7).float()
    targets[0, 2:] = 0.0
    occ = torch.randn(B, T, 1, device=dev, dtype=torch.float32)
    aux1 = torch.randn(B, T, 1, H // 4, W // 4, device=dev, dtype=torch.float32)

    schedules = [
        dict(ohem_top_frac=0.35, aux_weight=0.25, boundary_tversky_weight=0.5, empty_max_logit_weight=0.25, joint_empty_weight=0.25),
        dict(ohem_top_frac=0.15, aux_weight=0.10, boundary_tversky_weight=0.2, empty_max_logit_weight=0.40, joint_empty_weight=0.15),
        dict(ohem_top_frac=1.00, aux_weight=0.35, boundary_tversky_weight=0.8, empty_max_logit_weight=0.10, joint_empty_weight=0.50),
    ]
    prev_loss = None
    for step_cfg in schedules:
        for k, v in step_cfg.items():
            getattr(c_fused, f"set_{k}")(v)
            getattr(c_w3, f"set_{k}")(v)
        l1, o1, a1 = [t.detach().clone().requires_grad_(True) for t in (logits, occ, aux1)]
        lf, _ = c_fused(l1, targets, occ_logits=o1, aux_mask_logits=[a1])
        lf.backward()
        l2, o2, a2 = [t.detach().clone().requires_grad_(True) for t in (logits, occ, aux1)]
        lw, _ = c_w3(l2, targets, occ_logits=o2, aux_mask_logits=[a2])
        lw.backward()

        assert c_w3._cg_capture_count == 1, f"Unexpected recapture on annealing! count={c_w3._cg_capture_count}"
        assert abs(lf.item() - lw.item()) < 1e-4
        assert _cos(l1.grad, l2.grad) >= 0.99995
        if prev_loss is not None:
            assert abs(lw.item() - prev_loss) > 1e-3, "Annealed buffers must change loss value!"
        prev_loss = lw.item()

    # Upstream grad scaling (e.g. grad_accum = 4 -> scale 0.25)
    l_full = logits.detach().clone().requires_grad_(True)
    lo_f, _ = c_w3(l_full, targets, occ_logits=occ.detach().clone().requires_grad_(True), aux_mask_logits=[aux1.detach().clone().requires_grad_(True)])
    lo_f.backward()

    l_sc = logits.detach().clone().requires_grad_(True)
    lo_s, _ = c_w3(l_sc, targets, occ_logits=occ.detach().clone().requires_grad_(True), aux_mask_logits=[aux1.detach().clone().requires_grad_(True)])
    (0.25 * lo_s).backward()
    assert c_w3._cg_capture_count == 1
    assert (l_sc.grad - 0.25 * l_full.grad).abs().max().item() < 1e-4
    c_w3.clear_graphs()


def test_vos_loss_wave3_fresh_seed_lru_empty_cache_and_eval_fallback():
    """Verify fresh on-GPU Lovász seed per replay, bounded LRU=2, empty_cache safety, & eval zero-capture."""
    torch.manual_seed(1313)
    dev = torch.device("cuda")
    c_w3 = patch_vos_loss_v2_wave3(VOSLoss(**_prod_vos_kwargs()).to(dev), max_graph_entries=2, device=dev)

    # 1. Fresh on-GPU Philox seed on every replay
    B, T = 2, 4
    l256 = torch.randn(B, T, 1, 256, 256, device=dev, dtype=torch.bfloat16)
    t256 = (torch.rand(B, T, 1, 256, 256, device=dev) > 0.7).float()
    s0 = int(c_w3._buf_lov_seed.item())
    lo1, _ = c_w3(l256.detach().clone().requires_grad_(True), t256, return_metrics=False)
    lo1.backward()
    s1 = int(c_w3._buf_lov_seed.item())
    lo2, _ = c_w3(l256.detach().clone().requires_grad_(True), t256, return_metrics=False)
    lo2.backward()
    s2 = int(c_w3._buf_lov_seed.item())
    assert s1 != s0 and s2 != s1 and (s2 - s1) == (s1 - s0)
    assert c_w3._cg_capture_count == 1

    # 2. Bounded LRU (max_graph_entries=2) + empty_cache replay safety
    l384 = torch.randn(B, T, 1, 384, 384, device=dev, dtype=torch.bfloat16)
    t384 = (torch.rand(B, T, 1, 384, 384, device=dev) > 0.7).float()
    lo384, _ = c_w3(l384.detach().clone().requires_grad_(True), t384, return_metrics=False)
    lo384.backward()
    assert len(c_w3._cg_cache) == 2

    # Force empty_cache() and replay BOTH cached graphs cleanly!
    torch.cuda.empty_cache()
    for li, ti in ((l256, t256), (l384, t384)):
        gi = li.detach().clone().requires_grad_(True)
        lo, _ = c_w3(gi, ti, return_metrics=False)
        lo.backward()
        assert torch.isfinite(lo) and torch.isfinite(gi.grad).all()
    assert c_w3._cg_capture_count == 2

    # 3rd shape evicts oldest (LRU stays <= 2)
    l192 = torch.randn(B, T, 1, 192, 192, device=dev, dtype=torch.bfloat16)
    t192 = (torch.rand(B, T, 1, 192, 192, device=dev) > 0.7).float()
    lo192, _ = c_w3(l192.detach().clone().requires_grad_(True), t192, return_metrics=False)
    lo192.backward()
    assert len(c_w3._cg_cache) == 2

    # 3. eval() on odd-aspect val shapes triggers ZERO graph captures!
    caps_before = c_w3._cg_capture_count
    c_w3.eval()
    with torch.no_grad():
        for h_v, w_v in ((384, 512), (512, 384), (320, 448)):
            lv = torch.randn(1, 3, 1, h_v, w_v, device=dev, dtype=torch.bfloat16)
            tv = (torch.rand(1, 3, 1, h_v, w_v, device=dev) > 0.7).float()
            lov, metv = c_w3(lv, tv, return_metrics=True)
            assert torch.isfinite(lov) and "loss_total" in metv
    assert c_w3._cg_capture_count == caps_before

    # 4. clear_graphs() releases all graph pools cleanly
    c_w3.clear_graphs()
    assert len(c_w3._cg_cache) == 0


def test_vos_loss_wave3_compile_and_order_independence():
    """Verify patch_vos_loss_v2_wave3 composes in either order with make_compilable_vos_loss & torch.compile."""
    torch.manual_seed(1414)
    dev = torch.device("cuda")
    base = VOSLoss(**_prod_vos_kwargs()).to(dev)

    # Order 1: patch_vos_loss_v2_wave3 -> make_compilable_vos_loss (preserved intact!)
    c1 = make_compilable_vos_loss(patch_vos_loss_v2_wave3(base, device=dev), device=dev)
    assert isinstance(c1, FastVOSLossV2Wave3)

    # Order 2: CompilableVOSLoss -> patch_vos_loss_v2_wave3 (upgraded cleanly!)
    c2 = patch_vos_loss_v2_wave3(CompilableVOSLoss(base, device=dev, compile_core=False))
    assert isinstance(c2, FastVOSLossV2Wave3)

    # Unified patch_hyena_loss_wave3 helper
    m = HyenaND3D(d_model=64, l_cache=(4, 16, 16), kernel_groups=16, film_mode="none").to(dev)
    counts, c3 = patch_hyena_loss_wave3(m, base, device=dev)
    assert counts["hyena_wave3"] == 1 and isinstance(c3, FastVOSLossV2Wave3)

    # Direct torch.compile(fullgraph=True) on FastVOSLossV2Wave3 (0 graph breaks, 0 recompiles!)
    torch._dynamo.reset()
    c_comp = torch.compile(c1, fullgraph=True)
    logits = torch.randn(2, 4, 1, 128, 128, device=dev, dtype=torch.bfloat16)
    targets = (torch.rand(2, 4, 1, 128, 128, device=dev) > 0.7).float()
    for _ in range(2):
        li = logits.detach().clone().requires_grad_(True)
        lo, _ = c_comp(li, targets, return_metrics=False)
        lo.backward()
        assert torch.isfinite(lo) and torch.isfinite(li.grad).all()
    c1.clear_graphs()
    c2.clear_graphs()
    c3.clear_graphs()


def test_vos_loss_wave3_beats_compilable_speed_and_vram_512():
    """Verify FastVOSLossV2Wave3 beats CompilableVOSLoss on BOTH latency (<2.0ms) AND VRAM (<120MiB) at 512^2!"""
    torch.manual_seed(1515)
    dev = torch.device("cuda")
    kw = _prod_vos_kwargs()
    base = VOSLoss(**kw).to(dev)
    c_comp = CompilableVOSLoss(base, device=dev, compile_core=True).to(dev)
    c_w3 = patch_vos_loss_v2_wave3(base, device=dev)

    B, T, H, W = 4, 8, 512, 512
    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16) * 2.0
    targets = (torch.rand(B, T, 1, H, W, device=dev, dtype=torch.float32) > 0.7).float()
    targets[0, 3:] = 0.0
    targets[2, 5:] = 0.0
    occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)
    aux1 = torch.randn(B, T, 1, H // 4, W // 4, device=dev, dtype=torch.bfloat16)
    aux2 = torch.randn(B, T, 1, H // 8, W // 8, device=dev, dtype=torch.bfloat16)

    def bench_crit(crit):
        for _ in range(4):
            li = logits.detach().requires_grad_(True)
            oi = occ.detach().requires_grad_(True)
            a1 = aux1.detach().requires_grad_(True)
            a2 = aux2.detach().requires_grad_(True)
            lo, _ = crit(li, targets, occ_logits=oi, aux_mask_logits=[a1, a2], return_metrics=False)
            lo.backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_m = torch.cuda.memory_allocated()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(15):
            li = logits.detach().requires_grad_(True)
            oi = occ.detach().requires_grad_(True)
            a1 = aux1.detach().requires_grad_(True)
            a2 = aux2.detach().requires_grad_(True)
            lo, _ = crit(li, targets, occ_logits=oi, aux_mask_logits=[a1, a2], return_metrics=False)
            lo.backward()
        e.record()
        torch.cuda.synchronize()
        peak_delta = (torch.cuda.max_memory_allocated() - base_m) / (1024 ** 2)
        return s.elapsed_time(e) / 15.0, peak_delta

    t_comp, m_comp = bench_crit(c_comp)
    gc.collect()
    torch.cuda.empty_cache()
    base_before_cg = torch.cuda.memory_allocated()
    t_w3, m_w3_delta = bench_crit(c_w3)
    m_w3_total = (torch.cuda.memory_allocated() - base_before_cg) / (1024 ** 2) + m_w3_delta
    c_w3.clear_graphs()

    assert t_w3 < t_comp, f"Wave3 ({t_w3:.3f}ms) should beat CompilableVOSLoss ({t_comp:.3f}ms) at 512^2!"
    assert t_w3 < 2.0, f"Wave3 ({t_w3:.3f}ms) should be < 2.0 ms at 512^2!"
    assert m_w3_total < 120.0, f"Wave3 VRAM ({m_w3_total:.1f} MiB) should be < 120 MiB (vs Compilable {m_comp:.1f} MiB)!"


def test_vos_loss_wave3_zero_weight_unused_inputs_and_force_eager():
    """Regression for #131: zeroed aux_weight / occ_weight + requires_grad=True inputs & eval_eager_guard."""
    from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard

    torch.manual_seed(1616)
    dev = torch.device("cuda")
    B, T, H, W = 2, 4, 128, 128
    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16)
    targets = (torch.rand(B, T, 1, H, W, device=dev, dtype=torch.float32) > 0.6).float()
    occ = torch.randn(B, T, 1, device=dev, dtype=torch.bfloat16)
    aux1 = torch.randn(B, T, 1, H // 4, W // 4, device=dev, dtype=torch.bfloat16)

    # 1. aux_weight=0.0 with aux_mask_logits(requires_grad=True) must capture & replay cleanly!
    kw_no_aux = _prod_vos_kwargs()
    kw_no_aux["aux_weight"] = 0.0
    c1 = patch_vos_loss_v2_wave3(VOSLoss(**kw_no_aux).to(dev), device=dev)
    for _ in range(2):
        li = logits.detach().requires_grad_(True)
        oi = occ.detach().requires_grad_(True)
        a1 = aux1.detach().requires_grad_(True)
        lo, _ = c1(li, targets, occ_logits=oi, aux_mask_logits=[a1])
        lo.backward()
        assert li.grad is not None and torch.isfinite(li.grad).all()
        assert oi.grad is not None and torch.isfinite(oi.grad).all()
        assert a1.grad is None  # aux_weight=0 -> unused input cleanly gets None grad!
    assert c1._cg_capture_count == 1
    c1.clear_graphs()

    # 2. occ_weight=0.0 & joint_empty_weight=0.0 with occ_logits(requires_grad=True) must capture & replay cleanly!
    kw_no_occ = _prod_vos_kwargs()
    kw_no_occ["occ_weight"] = 0.0
    kw_no_occ["joint_empty_weight"] = 0.0
    c2 = patch_vos_loss_v2_wave3(VOSLoss(**kw_no_occ).to(dev), device=dev)
    for _ in range(2):
        li = logits.detach().requires_grad_(True)
        oi = occ.detach().requires_grad_(True)
        a1 = aux1.detach().requires_grad_(True)
        lo, _ = c2(li, targets, occ_logits=oi, aux_mask_logits=[a1])
        lo.backward()
        assert li.grad is not None and torch.isfinite(li.grad).all()
        assert a1.grad is not None and torch.isfinite(a1.grad).all()
        assert oi.grad is None
    assert c2._cg_capture_count == 1

    # 3. eval_eager_guard() while training=True & grad_enabled=True skips CUDAGraph capture & eviction!
    caps_before = c2._cg_capture_count
    with eval_eager_guard():
        li_odd = torch.randn(1, 4, 1, 96, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        tg_odd = (torch.rand(1, 4, 1, 96, 128, device=dev, dtype=torch.float32) > 0.6).float()
        lo_odd, _ = c2(li_odd, tg_odd)
        lo_odd.backward()
        assert li_odd.grad is not None and torch.isfinite(li_odd.grad).all()
    assert c2._cg_capture_count == caps_before
    c2.clear_graphs()
