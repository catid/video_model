"""Comprehensive GPU parity, autocast, FakeTensor, gradcheck, cooldown, AsymKV-FA3D,
HyenaND3D eval filter cache, and native `_forward_from_qkv` tests for:
  - `src/second_opt/vos/fp8_fused.py`
  - `src/second_opt/vos/attention_3d.py` (`AsymKV-FA3D` + `_forward_from_qkv`)
  - `src/second_opt/vos/gdn2.py` (`_forward_from_qkv`)
  - `src/second_opt/vos/hyena_nd.py` (`_forward_from_qkv` + eval static filter cache)
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.model import RMSNorm, _relu2
from second_opt.vos.attention_3d import FlashAttention3D, build_3d_rope_cos_sin, set_fov_norm_rope
from second_opt.vos.fp8_fused import (
    _FusedAddRMSNormLinearMXFP8Fn,
    _FusedAddRMSNormReLU2MLPMXFP8Fn,
    _fused_rmsnorm_mxfp8_quant_v1,
    _mxfp8_relu2_bwd_quant_v1,
    _mxfp8_relu2_fwd_quant_v1,
    _rmsnorm_bwd_multi_v1,
    can_use_fused_add_rmsnorm_mlp,
    can_use_fused_relu2_mxfp8_mlp,
    can_use_fused_rmsnorm_qkv,
    fused_add_rmsnorm_linear_mxfp8,
    fused_add_rmsnorm_mxfp8_quant,
    fused_add_rmsnorm_relu2_mxfp8_mlp,
    fused_relu2_mxfp8_mlp,
    fused_rmsnorm_mxfp8_quant,
    fused_rmsnorm_shared_qkv_mxfp8,
    mxfp8_relu2_bwd_quant,
    mxfp8_relu2_fwd_quant,
    rmsnorm_bwd_multi,
)
from second_opt.vos.fp8_linear import (
    FP8Config,
    FP8Linear,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    set_fp8_enabled,
)
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.hyena_nd import HyenaND3D, invalidate_eval_filter_cache
from second_opt.vos.models import VOSHybridBlock, VOSMLP


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.norm().item() < 1e-12 and bf.norm().item() < 1e-12:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    return diff if denom < 1e-12 else diff / denom


# =============================================================================
# 1. Bit-Exact Kernel Parity: Fused ReLU^2 + Dual-Axis SWIZZLE_32_4_4 MXFP8
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape",
    [
        (4616, 1024),   # 384^2 L=4616 (R%32=8)
        (8200, 1024),   # 512^2 L=8200 (R%32=8)
        (6152, 512),    # variable-aspect 384x512
        (160, 5184),    # non-128-multiple C=5184
        (135, 96),      # unaligned R=135, C=96
    ],
)
@pytest.mark.parametrize("dual_axis", [False, True])
def test_mxfp8_relu2_fwd_bwd_quant_bit_exact(shape: tuple[int, int], dual_axis: bool) -> None:
    device = torch.device("cuda")
    torch.manual_seed(101)
    R, C = shape
    R_pad = _pad_up(R, 32)

    h_pre = torch.randn(R, C, device=device, dtype=torch.bfloat16) * 2.0
    da = torch.randn(R, C, device=device, dtype=torch.bfloat16) * 1.5
    h_pre[0].zero_()
    h_pre[min(1, R - 1)] = -5.0
    h_pre[:, 0] = 0.0
    h_pre[min(3, R - 1), 7] = 12.0

    q_row, s_row, q_col_t, s_col = mxfp8_relu2_fwd_quant(h_pre, dual_axis)
    a_ref = F.relu(h_pre.float()).square()
    a_pad = F.pad(a_ref, (0, 0, 0, R_pad - R)) if R_pad != R else a_ref
    ref_qr, ref_sr = _quantize_mxfp8_axis_pytorch(a_pad, out_is_e5m2=False)

    assert q_row.shape == (R_pad, C) and q_row.dtype == torch.float8_e4m3fn
    assert torch.equal(s_row.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(q_row.view(torch.uint8), ref_qr.view(torch.uint8))

    if dual_axis:
        ref_qc, ref_sc = _quantize_mxfp8_axis_pytorch(a_pad.t().contiguous(), out_is_e5m2=False)
        assert torch.equal(s_col.view(torch.uint8), ref_sc.view(torch.uint8))
        assert torch.equal(q_col_t.view(torch.uint8), ref_qc.view(torch.uint8))
    else:
        assert q_col_t.numel() == 0 and s_col.numel() == 0

    dq_row, ds_row, dq_col_t, ds_col = mxfp8_relu2_bwd_quant(h_pre, da, dual_axis)
    hf = h_pre.float()
    dh_ref = torch.where(hf > 0.0, da.float() * (2.0 * hf), torch.zeros_like(hf))
    dh_pad = F.pad(dh_ref, (0, 0, 0, R_pad - R)) if R_pad != R else dh_ref
    ref_dqr, ref_dsr = _quantize_mxfp8_axis_pytorch(dh_pad, out_is_e5m2=False)

    assert torch.equal(ds_row.view(torch.uint8), ref_dsr.view(torch.uint8))
    assert torch.equal(dq_row.view(torch.uint8), ref_dqr.view(torch.uint8))
    if dual_axis:
        ref_dqc, ref_dsc = _quantize_mxfp8_axis_pytorch(dh_pad.t().contiguous(), out_is_e5m2=False)
        assert torch.equal(ds_col.view(torch.uint8), ref_dsc.view(torch.uint8))
        assert torch.equal(dq_col_t.view(torch.uint8), ref_dqc.view(torch.uint8))


# =============================================================================
# 2. Fused (Add+)RMSNorm + Dual-Axis MXFP8 + Multi-Way RMSNorm Bwd Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape",
    [
        (4616, 2048),
        (18464, 2048),
        (32800, 2048),
        (6152, 512),
        (135, 160),
    ],
)
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("write_y", [False, True])
@pytest.mark.parametrize("dual_axis", [False, True])
def test_fused_rmsnorm_mxfp8_quant_parity(
    shape: tuple[int, int], add_residual: bool, write_y: bool, dual_axis: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(109)
    R, D = shape
    R_pad = _pad_up(R, 32)
    eps = 1e-6

    x = torch.randn(R, D, device=device, dtype=torch.bfloat16)
    res = torch.randn(R, D, device=device, dtype=torch.bfloat16)
    w = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    x[0].zero_()
    res[0].zero_()

    if add_residual:
        x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col = fused_add_rmsnorm_mxfp8_quant(
            x, res, w, eps, write_y=write_y, dual_axis=dual_axis
        )
        ref_sum = (x.float() + res.float()).to(torch.bfloat16)
        assert torch.equal(x_sum, ref_sum)
        sf = ref_sum.float()
    else:
        y_out, rstd, q_row, s_row, q_col_t, s_col = fused_rmsnorm_mxfp8_quant(
            x, w, eps, write_y=write_y, dual_axis=dual_axis
        )
        sf = x.float()

    ref_rstd = torch.rsqrt(sf.square().mean(dim=-1) + eps)
    ref_yf = sf * ref_rstd.unsqueeze(-1) * w.float().unsqueeze(0)
    assert torch.allclose(rstd, ref_rstd, rtol=1e-5, atol=1e-5)
    if write_y:
        assert y_out.shape == (R, D) and y_out.dtype == torch.bfloat16
        assert _rel_l2(y_out, ref_yf.to(torch.bfloat16)) < 1e-3
    else:
        assert y_out.numel() == 0

    y_pad = F.pad(ref_yf, (0, 0, 0, R_pad - R)) if R_pad != R else ref_yf
    ref_qr, ref_sr = _quantize_mxfp8_axis_pytorch(y_pad, out_is_e5m2=False)

    assert q_row.shape == (R_pad, D) and s_row.shape == ref_sr.shape
    assert not (s_row.view(torch.uint8) == 255).any()
    assert _rel_l2(q_row.float(), ref_qr.float()) < 2e-3
    assert (s_row.view(torch.uint8) != ref_sr.view(torch.uint8)).float().mean().item() < 1e-4

    num_r_tiles = (R_pad + 127) // 128
    if num_r_tiles * 128 > R_pad:
        ref_sr_u8 = ref_sr.view(torch.uint8)
        s_row_u8 = s_row.view(torch.uint8)
        zero_mask = ref_sr_u8 == 0
        assert torch.equal(s_row_u8[zero_mask], ref_sr_u8[zero_mask])

    if dual_axis:
        ref_qc, ref_sc = _quantize_mxfp8_axis_pytorch(y_pad.t().contiguous(), out_is_e5m2=False)
        assert q_col_t.shape == (D, R_pad) and s_col.shape == ref_sc.shape
        assert not (s_col.view(torch.uint8) == 255).any()
        assert _rel_l2(q_col_t.float(), ref_qc.float()) < 2e-3
        assert (s_col.view(torch.uint8) != ref_sc.view(torch.uint8)).float().mean().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_ways", [1, 2, 3, 4])
@pytest.mark.parametrize("has_dsum", [False, True])
@pytest.mark.parametrize("D", [512, 2048])
def test_rmsnorm_bwd_multi_exact_parity(n_ways: int, has_dsum: bool, D: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(113 + n_ways * 7 + int(has_dsum))
    N = 1037
    eps = 1e-6

    x_base = torch.randn(N, D, device=device, dtype=torch.float32)
    w_base = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    dys = [torch.randn(N, D, device=device, dtype=torch.float32) for _ in range(n_ways)]
    dsum = torch.randn(N, D, device=device, dtype=torch.float32) if has_dsum else None

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    rstd_ref = torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + eps)
    y_ref = x_ref * rstd_ref * w_ref
    loss = sum((y_ref * d).sum() for d in dys)
    if dsum is not None:
        loss = loss + (x_ref * dsum).sum()
    loss.backward()

    dx_tri, dw_tri = rmsnorm_bwd_multi(
        x_base, w_base, rstd_ref.squeeze(-1).detach(), dys, dsum=dsum
    )
    assert torch.allclose(dx_tri, x_ref.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(dw_tri, w_ref.grad, rtol=1e-4, atol=1e-4)


# =============================================================================
# 3. Custom-Op Autocast Compliance & FakeTensorMode (Zero Aliasing)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_custom_ops_autocast_and_fake_tensor_no_aliasing() -> None:
    device = torch.device("cuda")
    R, D = 128, 512
    x_fp32 = torch.randn(R, D, device=device, dtype=torch.float32)
    res_fp32 = torch.randn(R, D, device=device, dtype=torch.float32)
    da_fp32 = torch.randn(R, D, device=device, dtype=torch.float32)
    w_fp32 = torch.ones(D, device=device, dtype=torch.float32)
    rstd_fp32 = torch.ones(R, device=device, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col = _fused_rmsnorm_mxfp8_quant_v1(
            x_fp32, res_fp32, w_fp32, 1e-6, True, True, True
        )
        assert x_sum.dtype == torch.bfloat16
        assert y_out.dtype == torch.bfloat16
        assert rstd.dtype == torch.float32
        assert q_row.dtype == torch.float8_e4m3fn and q_col_t.dtype == torch.float8_e4m3fn
        assert s_row.dtype == torch.float8_e8m0fnu and s_col.dtype == torch.float8_e8m0fnu
        for t in (x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col):
            assert t.data_ptr() != x_fp32.data_ptr()
            assert t.data_ptr() != res_fp32.data_ptr()

        dx, dw = _rmsnorm_bwd_multi_v1(
            x_fp32, w_fp32, da_fp32, da_fp32, da_fp32, da_fp32, res_fp32, rstd_fp32,
            True, True, False, True,
        )
        assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32

    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fx = torch.empty((R, D), device="cuda", dtype=torch.float32)
        fres = torch.empty((R, D), device="cuda", dtype=torch.float32)
        fw = torch.empty((D,), device="cuda", dtype=torch.float32)
        frstd = torch.empty((R,), device="cuda", dtype=torch.float32)
        outs = _fused_rmsnorm_mxfp8_quant_v1(fx, fres, fw, 1e-6, True, True, True)
        assert outs[0].dtype == torch.bfloat16 and outs[1].dtype == torch.bfloat16
        assert outs[2].dtype == torch.float32
        fdx, fdw = _rmsnorm_bwd_multi_v1(fx, fw, fx, fx, fx, fx, fres, frstd, True, False, False, True)
        assert fdx.dtype == torch.bfloat16 and fdw.dtype == torch.float32
        fq = _mxfp8_relu2_fwd_quant_v1(fx, True)
        fdq = _mxfp8_relu2_bwd_quant_v1(fx, fres, True)
        assert fq[0].dtype == torch.float8_e4m3fn and fdq[0].dtype == torch.float8_e4m3fn


# =============================================================================
# 4. Autograd Finite-Diff Checks, Partial Frozen Params & Guard Single-Source-of-Truth
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_finite_diff_gradient_checks_and_guards() -> None:
    device = torch.device("cuda")
    torch.manual_seed(503)
    M, D, D_ff = 256, 256, 512

    x = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    res = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)).requires_grad_(True)
    w1 = (torch.randn(D_ff, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
    w2 = (torch.randn(D, D_ff, device=device, dtype=torch.float32) * (D_ff ** -0.5)).requires_grad_(True)
    wq = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
    wk = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
    wv = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)

    u_y = torch.randn(M, D, device=device, dtype=torch.float32)
    u_s = torch.randn(M, D, device=device, dtype=torch.float32)
    eps_fd = 1e-3

    xs_m, mlp_m = fused_add_rmsnorm_relu2_mxfp8_mlp(x, res, nw, w1, w2, eps=1e-6)
    (xs_m.float() * u_s + mlp_m.float() * u_y).sum().backward()

    def _ref_addnorm_mlp(xf, rf, nwf, w1f, w2f):
        xs = xf + rf
        rstd = torch.rsqrt(xs.square().mean(dim=-1, keepdim=True) + 1e-6)
        h2 = xs * rstd * nwf.unsqueeze(0)
        mlp = F.linear(F.relu(F.linear(h2, w1f)).square(), w2f)
        return (xs * u_s.double() + mlp * u_y.double()).sum()

    params = [x, res, nw, w1, w2]
    base_f64 = [p.detach().double() for p in params]
    ref_vars = [b.clone().requires_grad_(True) for b in base_f64]
    _ref_addnorm_mlp(*ref_vars).backward()
    for idx, name in enumerate(["x", "res", "nw", "w1", "w2"]):
        g_ana = params[idx].grad.detach().double()
        g_exact = ref_vars[idx].grad.detach()
        assert _cos_sim(g_ana, g_exact) >= 0.995, f"{name} cos={_cos_sim(g_ana, g_exact)}"
        v_dir = g_ana / g_ana.norm().clamp_min(1e-12)
        pp, pm = list(base_f64), list(base_f64)
        pp[idx] = base_f64[idx] + eps_fd * v_dir
        pm[idx] = base_f64[idx] - eps_fd * v_dir
        fd_val = (_ref_addnorm_mlp(*pp) - _ref_addnorm_mlp(*pm)).item() / (2.0 * eps_fd)
        ana_val = (g_ana * v_dir).sum().item()
        assert abs(ana_val - fd_val) / max(abs(fd_val), 1e-6) <= 0.10

    # Also test fused_relu2_mxfp8_mlp and fused_add_rmsnorm_linear_mxfp8 and fused_rmsnorm_shared_qkv_mxfp8
    x2 = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    y_mlp = fused_relu2_mxfp8_mlp(x2, w1.detach().clone().requires_grad_(True), w2.detach().clone().requires_grad_(True))
    y_mlp_ref = F.linear(F.relu(F.linear(x2.float(), w1.detach().float())).square(), w2.detach().float())
    assert _cos_sim(y_mlp, y_mlp_ref) >= 0.998

    xs_lin, h_pre = fused_add_rmsnorm_linear_mxfp8(x2, res.detach(), nw.detach(), w1.detach())
    assert xs_lin.shape == (M, D) and h_pre.shape == (M, D_ff)

    # Guard single-source-of-truth: cooldown + min_in_features + hooks + asym_kv_pool
    blk = VOSHybridBlock(d_model=512, d_ff=1024, kind="A", l_cache=(4, 16, 16), mlp_type="relu2", head_dim=128).to(device)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=512, min_in_features=512, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), cfg))
    blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, cfg)
    blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, cfg)

    xb = torch.randn(2, 4, 8, 8, 512, device=device, dtype=torch.bfloat16)
    blk.train()
    assert can_use_fused_relu2_mxfp8_mlp(blk.mlp, xb)
    assert can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, xb)
    assert can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, xb) == (True, True)

    # 90% BF16 cooldown via set_fp8_enabled(False) disables ALL fused paths automatically!
    set_fp8_enabled(blk, False)
    assert not can_use_fused_relu2_mxfp8_mlp(blk.mlp, xb)
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, xb)
    assert can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, xb) == (False, False)
    set_fp8_enabled(blk, True)
    assert can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, xb)

    # min_in_features=1024 skips dim=512 hi_blocks cleanly!
    cfg_hi = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=512, min_in_features=1024, fp8_eval=False)
    blk.mlp.w1.fp8_cfg = cfg_hi
    blk.mixer.wq.fp8_cfg = cfg_hi
    assert not can_use_fused_relu2_mxfp8_mlp(blk.mlp, xb)
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, xb)
    blk.mlp.w1.fp8_cfg = cfg
    blk.mixer.wq.fp8_cfg = cfg

    # K-FAC hook disables fusion automatically!
    hk = blk.mlp.w1.register_forward_hook(lambda m, i, o: None)
    assert not can_use_fused_relu2_mxfp8_mlp(blk.mlp, xb)
    assert can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, xb) == (False, False)
    hk.remove()
    assert can_use_fused_relu2_mxfp8_mlp(blk.mlp, xb)

    # AsymKV disables shared QKV fusion (since wk/wv use pooled x_kv!) while keeping norm2+MLP fused!
    blk.mixer.asym_kv_pool = True
    blk.mixer.asym_kv_min_hw = 0
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, xb)
    assert can_use_fused_add_rmsnorm_mlp(blk.norm2, blk.mlp, xb) == (True, True)


# =============================================================================
# 5. Native `_forward_from_qkv` Parity Across FlashAttention3D, GDN2 & HyenaND3D
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["A", "G", "H"])
def test_native_forward_from_qkv_and_fused_norm1_parity(kind: str) -> None:
    device = torch.device("cuda")
    torch.manual_seed(303)
    B, T, H, W, D, R = 2, 4, 16, 16, 512, 8

    norm1 = RMSNorm(D).to(device)
    if kind == "A":
        mixer = FlashAttention3D(D, head_dim=128, default_grid_thw=(T, H, W), rope_mode="2d_spatial").to(device)
    elif kind == "G":
        mixer = FrameChunkGatedDeltaNet2(D, head_dim=128, default_grid_thw=(T, H, W)).to(device)
    else:
        mixer = HyenaND3D(
            D, l_cache=(T, H, W), film_mode="none", spatial_temporal_mode="2d_plus_1d_bidir", short_conv_mode="separable"
        ).to(device)

    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=512, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(mixer, role, FP8Linear.from_linear(getattr(mixer, role), cfg))

    if kind == "H":
        x_base = torch.randn(B, T, H, W, D, device=device, dtype=torch.bfloat16) * 0.4
    else:
        x_base = torch.randn(B, R + T * H * W, D, device=device, dtype=torch.bfloat16) * 0.4

    xr = x_base.clone().requires_grad_(True)
    xf = x_base.clone().requires_grad_(True)
    norm_ref = copy.deepcopy(norm1)
    mix_ref = copy.deepcopy(mixer)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hr = norm_ref(xr)
        if kind == "H":
            yr = mix_ref(hr)
        else:
            yr = mix_ref(hr, grid_thw=(T, H, W), n_prefix_tokens=R)

        need_y = (kind == "G") or (kind == "H" and mixer.film_mode != "none")
        hf, qf, kf, vf = fused_rmsnorm_shared_qkv_mxfp8(
            xf, norm1.weight, mixer.wq.weight, mixer.wk.weight, mixer.wv.weight, eps=norm1.eps, return_y=need_y
        )
        if kind == "H":
            yf = mixer._forward_from_qkv(hf, qf, kf, vf, is_flat=False)
        elif kind == "G":
            assert hf is not None
            yf = mixer._forward_from_qkv(
                hf, qf, kf, vf, B=B, L=R + T * H * W, thw=(T, H, W), is_5d=False, n_prefix_tokens=R
            )
        else:
            yf = mixer._forward_from_qkv(
                qf, kf, vf, B=B, L=R + T * H * W, thw=(T, H, W), is_5d=False, n_prefix_tokens=R
            )

    assert _cos_sim(yf, yr) >= 0.999
    g = torch.randn_like(yr)
    (yr * g).sum().backward()
    (yf * g).sum().backward()
    assert _cos_sim(xf.grad, xr.grad) >= 0.998
    assert _cos_sim(norm1.weight.grad, norm_ref.weight.grad) >= 0.998
    assert _cos_sim(mixer.wq.weight.grad, mix_ref.wq.weight.grad) >= 0.998


# =============================================================================
# 6. AsymKV-FA3D: Centered `2j+0.5` RoPE, Odd (H,W), FOV-Norm, v0_resid & M%32==0
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_thw", [(8, 32, 32), (8, 24, 24), (4, 15, 21), (1, 16, 16)])
@pytest.mark.parametrize("fov_norm", [False, True])
def test_asymkv_fa3d_centered_rope_v0_resid_and_grad(
    grid_thw: tuple[int, int, int], fov_norm: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(601)
    T, H, W = grid_thw
    B, D, R = 2, 256, 8

    fa = FlashAttention3D(
        D,
        head_dim=128,
        rope_mode="2d_spatial",
        default_grid_thw=(8, 32, 32),
        fov_norm_rope=fov_norm,
        rope_ref_hw=(32, 32),
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=0,
    ).to(device)

    # Verify exact centered 2j+0.5 RoPE positions for even grid & FOV scaling
    if T > 1:
        cos_q, sin_q = fa._get_rope(grid_thw, device)
        cos_kv, sin_kv = fa._get_asym_kv_rope(grid_thw, device, stride=2)
        H_k = (H + 1) // 2
        W_k = (W + 1) // 2
        assert cos_kv.shape == (H * W + (T - 1) * H_k * W_k, 64)
        # Frame t=0 KV RoPE MUST be bit-identical to Frame t=0 Q RoPE!
        assert torch.equal(cos_kv[: H * W], cos_q[: H * W])
        assert torch.equal(sin_kv[: H * W], sin_q[: H * W])
        # For even H, W: pooled center angle must equal midpoint of angles at 2j and 2j+1
        if H % 2 == 0 and W % 2 == 0:
            # Check cell (0, 0) center vs midpoint of (0,0) and (1,1)
            q_ang00 = torch.atan2(sin_q[0], cos_q[0])
            q_ang11 = torch.atan2(sin_q[W + 1], cos_q[W + 1])
            kv_ang00 = torch.atan2(sin_kv[H * W], cos_kv[H * W])
            # Compare cos/sin directly to avoid branch-cut wrap
            ref_mid_ang = 0.5 * (q_ang00 + q_ang11)
            # Verify via exact build_3d_rope_cos_sin center formula
            c_ref, s_ref = build_3d_rope_cos_sin(
                (1, H_k, W_k),
                128,
                rope_mode="2d_spatial",
                ref_hw=(32, 32) if fov_norm else None,
                spatial_stride=2.0,
                spatial_offset=0.5,
                spatial_full_hw=(H, W),
                device=device,
            )
            assert torch.allclose(cos_kv[H * W : H * W + H_k * W_k], c_ref, atol=1e-6)
            assert torch.allclose(sin_kv[H * W : H * W + H_k * W_k], s_ref, atol=1e-6)

    # Verify M%32==0 on standard B300 shapes (512^2 B=4 T=8 R=8 -> 11296; 384^2 B=8 T=8 R=8 -> 12736)
    assert (4 * (8 + 32 * 32 + 7 * 16 * 16)) % 32 == 0
    assert (8 * (8 + 24 * 24 + 7 * 12 * 12)) % 32 == 0
    assert (4 * (8 + 32 * 32 + 15 * 16 * 16)) % 32 == 0

    # End-to-end forward + return_kv + v0_resid + backward under BF16 autocast
    x = (torch.randn(B, R + T * H * W, D, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out1, (k1, v1) = fa(x, grid_thw=grid_thw, n_prefix_tokens=R, return_kv=True)
        H_k = (H + 1) // 2
        W_k = (W + 1) // 2
        exp_lkv = R + T * H * W if T <= 1 else (R + H * W + (T - 1) * H_k * W_k)
        assert out1.shape == x.shape
        assert k1.shape == (B, exp_lkv, fa.n_kv_heads, fa.head_dim)
        assert v1.shape == (B, exp_lkv, fa.n_kv_heads, fa.head_dim)

        # Second layer reusing v1 as v0_resid (and also test full-res v0_resid auto-pooling!)
        lam = torch.tensor(0.0, device=device, requires_grad=True)
        out2 = fa(out1, grid_thw=grid_thw, n_prefix_tokens=R, v0_resid=v1, v_resid_lambda=lam)
        assert out2.shape == x.shape

        v0_full = torch.randn(B, R + T * H * W, fa.n_kv_heads, fa.head_dim, device=device, dtype=torch.bfloat16)
        out3 = fa(out1, grid_thw=grid_thw, n_prefix_tokens=R, v0_resid=v0_full, v_resid_lambda=0.0)
        assert out3.shape == x.shape

    (out2.float().square().mean() + out3.float().square().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert lam.grad is not None and torch.isfinite(lam.grad).all()

    # set_fov_norm_rope clears _asym_rope_tables
    if T > 1:
        assert len(fa._asym_rope_tables) >= 1
        set_fov_norm_rope(fa, not fov_norm)
        assert len(fa._asym_rope_tables) == 0


# =============================================================================
# 7. HyenaND3D Eval-Mode Static SIREN+Mask+FFT Filter Cache Parity & Invalidation
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("st_mode", ["2d_plus_1d_bidir", "2d_plus_1d_causal", "3d"])
@pytest.mark.parametrize("grid_thw", [(8, 32, 32), (4, 16, 16)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_hyena_eval_static_filter_cache_parity_and_invalidation(
    st_mode: str, grid_thw: tuple[int, int, int], dtype: torch.dtype
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(707)
    T, H, W = grid_thw
    B, D = 2, 128

    hy = HyenaND3D(
        D,
        l_cache=(8, 32, 32),
        film_mode="none",
        spatial_temporal_mode=st_mode,
        short_conv_mode="separable" if st_mode != "3d" else "3d",
    ).to(device)
    hy.eval()

    x = torch.randn(B, T, H, W, D, device=device, dtype=dtype) * 0.5
    use_ac = dtype == torch.bfloat16

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        hy._eval_filter_cache_enabled = False
        y_ref = hy(x)
        assert len(hy._eval_filter_cache) == 0

        hy._eval_filter_cache_enabled = True
        y_c1 = hy(x)
        assert len(hy._eval_filter_cache) == 1
        y_c2 = hy(x)

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(y_c1, y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(y_c2, y_c1, atol=0.0, rtol=0.0)

    # Must also work seamlessly under @torch.inference_mode()!
    assert invalidate_eval_filter_cache(hy) == 1
    assert len(hy._eval_filter_cache) == 0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        y_inf1 = hy(x)
        y_inf2 = hy(x)
    assert len(hy._eval_filter_cache) == 1
    torch.testing.assert_close(y_inf1, y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(y_inf2, y_inf1, atol=0.0, rtol=0.0)

    # Weight update (like EMA.swap_in) followed by invalidate_eval_filter_cache MUST refresh output!
    with torch.no_grad():
        hy.kernel_gen.out_linear.weight.mul_(2.0)
    assert invalidate_eval_filter_cache(hy) == 1
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        hy._eval_filter_cache_enabled = False
        y_ref_new = hy(x)
        hy._eval_filter_cache_enabled = True
        y_c_new = hy(x)
    torch.testing.assert_close(y_c_new, y_ref_new, atol=atol, rtol=atol)
    assert (y_c_new.float() - y_c1.float()).abs().max().item() > 1e-4

    # train(True) MUST auto-clear cache and never populate during training!
    hy.train(True)
    assert len(hy._eval_filter_cache) == 0
    x_tr = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        y_tr = hy(x_tr)
    assert len(hy._eval_filter_cache) == 0
    y_tr.float().square().mean().backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()


# =============================================================================
# 8. Gen 6E S5a: Fused FA3D QKV Prep + Fused BHLD->BLC MXFP8 `wo` + Cooldown
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_thw", [(4, 16, 16), (8, 24, 24), (4, 20, 30)])
@pytest.mark.parametrize("asym_kv_pool", [False, True])
def test_s5a_fa3d_qkv_prep_fused_wo_parity_compile_and_cooldown(
    grid_thw: tuple[int, int, int], asym_kv_pool: bool
) -> None:
    """Verify S5a vos_fa3d_qkv_prep_v1 + fused_bhld_out_proj_mxfp8 parity, fullgraph compile, BF16 cooldown & FakeTensor."""
    from second_opt.vos.attention_3d import (
        _mxfp8_quant_bhld_to_blc_v1,
        _vos_fa3d_qkv_prep_v1_fwd,
        fused_bhld_out_proj_mxfp8,
        vos_fa3d_qkv_prep_v1,
    )

    device = torch.device("cuda")
    torch.manual_seed(909)
    T, H, W = grid_thw
    B, D, H_Q, HD, R = 2, 512, 4, 128, 8
    L = R + T * H * W

    # 1. Direct fused_bhld_out_proj_mxfp8 parity vs transpose+reshape+FP8Linear(wo)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=512, fp8_eval=False)
    wo_ref = FP8Linear.from_linear(nn.Linear(D, D, bias=False, device=device), cfg)
    wo_fus = copy.deepcopy(wo_ref)
    a_base = torch.randn(B, H_Q, L, HD, device=device, dtype=torch.bfloat16) * 0.5
    a_ref = a_base.clone().requires_grad_(True)
    a_fus = a_base.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = wo_ref(a_ref.transpose(1, 2).reshape(B, L, D).contiguous())
        y_fus = fused_bhld_out_proj_mxfp8(a_fus, wo_fus.weight)
    assert y_fus.shape == (B, L, D) and y_fus.dtype == torch.bfloat16
    assert _cos_sim(y_fus, y_ref) >= 0.9999
    g = torch.randn_like(y_ref)
    (y_ref.float() * g.float()).sum().backward()
    (y_fus.float() * g.float()).sum().backward()
    assert _cos_sim(a_fus.grad, a_ref.grad) >= 0.9995
    assert _cos_sim(wo_fus.weight.grad, wo_ref.weight.grad) >= 0.9995

    # 2. Direct vos_fa3d_qkv_prep_v1 parity (incl. QK-Norm, RoPE, n_prefix=8, v0_resid + learnable v_resid_lambda)
    if not asym_kv_pool:
        q0 = torch.randn(B, L, H_Q, HD, device=device, dtype=torch.float32)
        k0 = torch.randn(B, L, H_Q, HD, device=device, dtype=torch.float32)
        v0_in = torch.randn(B, L, H_Q, HD, device=device, dtype=torch.float32)
        v0_res = torch.randn(B, L, H_Q, HD, device=device, dtype=torch.float32)
        qn = (1.0 + 0.1 * torch.randn(HD, device=device)).requires_grad_(True)
        kn = (1.0 + 0.1 * torch.randn(HD, device=device)).requires_grad_(True)
        vl = torch.tensor([-0.3, 0.2, 0.5, -0.7], device=device, requires_grad=True)
        cos, sin = build_3d_rope_cos_sin(grid_thw, HD, rope_mode="2d_spatial", device=device)

        qf, kf, vf, v0f = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
        q_o, k_o, v_o = vos_fa3d_qkv_prep_v1(
            qf, kf, vf, v0_resid=v0f, q_norm_w=qn, k_norm_w=kn, v_resid_lambda=vl,
            cos=cos, sin=sin, eps=1e-6, n_prefix_tokens=R, out_bhld=True,
        )
        # Reference
        qr, kr, vr, v0r = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
        qnr, knr, vlr = qn.detach().clone().requires_grad_(True), kn.detach().clone().requires_grad_(True), vl.detach().clone().requires_grad_(True)
        from second_opt.vos.attention_3d import apply_3d_rope_pytorch
        q_rn = qr * torch.rsqrt(qr.square().mean(-1, keepdim=True) + 1e-6) * qnr
        k_rn = kr * torch.rsqrt(kr.square().mean(-1, keepdim=True) + 1e-6) * knr
        q_rp = torch.cat([q_rn[:, :R], apply_3d_rope_pytorch(q_rn[:, R:], cos, sin)], dim=1).transpose(1, 2)
        k_rp = torch.cat([k_rn[:, :R], apply_3d_rope_pytorch(k_rn[:, R:], cos, sin)], dim=1).transpose(1, 2)
        lam_r = torch.sigmoid(vlr).view(1, 1, H_Q, 1)
        v_rp = ((1.0 - lam_r) * vr + lam_r * v0r).transpose(1, 2)
        assert _rel_l2(q_o, q_rp) < 2e-5 and _rel_l2(k_o, k_rp) < 2e-5 and _rel_l2(v_o, v_rp) < 2e-5
        gq, gk, gv = torch.randn_like(q_o), torch.randn_like(k_o), torch.randn_like(v_o)
        ((q_o * gq).sum() + (k_o * gk).sum() + (v_o * gv).sum()).backward()
        ((q_rp * gq).sum() + (k_rp * gk).sum() + (v_rp * gv).sum()).backward()
        for a, b in ((qf.grad, qr.grad), (kf.grad, kr.grad), (vf.grad, vr.grad), (v0f.grad, v0r.grad), (qn.grad, qnr.grad), (kn.grad, knr.grad), (vl.grad, vlr.grad)):
            assert _rel_l2(a, b) < 5e-5

    # 3. Full FlashAttention3D (dense & AsymKV) + MXFP8 + fullgraph compile + BF16 cooldown toggle
    fa_tri = FlashAttention3D(
        D, head_dim=HD, rope_mode="2d_spatial", default_grid_thw=grid_thw,
        asym_kv_pool=asym_kv_pool, asym_kv_stride=2, asym_kv_min_hw=0, backend="triton",
    ).to(device)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(fa_tri, role, FP8Linear.from_linear(getattr(fa_tri, role), copy.deepcopy(cfg)))
    fa_ref = copy.deepcopy(fa_tri)
    fa_ref.backend = "pytorch"
    set_fp8_enabled(fa_ref, False)

    x_base = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.4
    torch._dynamo.reset()
    fn = torch.compile(lambda inp: fa_tri(inp, grid_thw=grid_thw, n_prefix_tokens=R), fullgraph=True)

    # MXFP8 ON
    x_fp8 = x_base.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_fp8 = fn(x_fp8)
    assert y_fp8.shape == x_base.shape and y_fp8.dtype == torch.bfloat16 and torch.isfinite(y_fp8).all()
    y_fp8.float().square().mean().backward()
    assert x_fp8.grad is not None and torch.isfinite(x_fp8.grad).all()

    # BF16 cooldown toggle via set_fp8_enabled(False)
    set_fp8_enabled(fa_tri, False)
    x_bf16 = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_bf16 = fn(x_bf16)
        y_ref_bf = fa_ref(x_ref, grid_thw=grid_thw, n_prefix_tokens=R)
    assert _cos_sim(y_bf16, y_ref_bf) >= 0.999
    (y_bf16.float() * g.float()).sum().backward()
    (y_ref_bf.float() * g.float()).sum().backward()
    assert _cos_sim(x_bf16.grad, x_ref.grad) >= 0.998

    # 4. FakeTensorMode + autocast(bf16)
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fq = torch.empty((B, L, H_Q, HD), device="cuda", dtype=torch.float32)
        fw = torch.empty((HD,), device="cuda", dtype=torch.float32)
        fvl = torch.empty((H_Q,), device="cuda", dtype=torch.float32)
        fcs = torch.empty((T * H * W, HD // 2), device="cuda", dtype=torch.float32)
        fo = _vos_fa3d_qkv_prep_v1_fwd(fq, fq, fq, fq, fw, fw, fvl, fcs, fcs, 1e-6, R, True, True, True, True, True, True, True)
        assert fo[0].dtype == torch.bfloat16 and fo[3].dtype == torch.float32
        fb = torch.empty((B, H_Q, L, HD), device="cuda", dtype=torch.float32)
        fqm = _mxfp8_quant_bhld_to_blc_v1(fb, True)
        assert fqm[0].dtype == torch.float8_e4m3fn and fqm[2].dtype == torch.float8_e4m3fn


# =============================================================================
# 9. Gen 6E 600s: Fused AsymKV Q/KV Prep (`fp8_fused.py` + `attention_3d.py`)
# =============================================================================


def _dequant_mxfp8_row_ref(q_fp8: torch.Tensor, s_swiz: torch.Tensor) -> torch.Tensor:
    """Unswizzle SWIZZLE_32_4_4 E8M0 scales and dequantize `[R_pad, C]` MXFP8 back to FP32."""
    R_pad, C = q_fp8.shape
    nr = (R_pad + 127) // 128
    nc = (C + 127) // 128
    u8 = s_swiz.view(torch.uint8).reshape(nr, nc, 32, 4, 4)
    # Inverse of (outer % 32) * 16 + (outer // 32) * 4 + s_idx
    s_grid = u8.permute(0, 3, 2, 1, 4).reshape(nr * 128, nc * 4)
    s_valid = s_grid[:R_pad, : C // 32].to(torch.int32)
    assert (s_valid != 255).all(), "Found NaN/255 E8M0 scale byte"
    scale_f32 = torch.where(
        s_valid > 0,
        (s_valid.clamp_min(1) << 23).view(torch.float32),
        torch.zeros_like(s_valid, dtype=torch.float32),
    )
    q_f32 = q_fp8.to(torch.float32).reshape(R_pad, C // 32, 32)
    return (q_f32 * scale_f32.unsqueeze(-1)).reshape(R_pad, C)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "grid_thw,n_prefix,dual_axis,D",
    [
        ((8, 32, 32), 8, True, 256),
        ((8, 24, 24), 8, True, 256),
        ((4, 15, 21), 0, True, 256),
        ((4, 15, 21), 8, False, 256),
        ((16, 32, 32), 8, True, 256),
        ((4, 16, 16), 8, True, 2048),
    ],
)
def test_asym_kv_pool_mxfp8_quant_and_rmsnorm_bwd_exact_parity(
    grid_thw: tuple[int, int, int], n_prefix: int, dual_axis: bool, D: int
) -> None:
    """Verify `_asym_kv_pool_mxfp8_quant_v1` & `_rmsnorm_bwd_asym_kv_v1` bit/math parity incl. odd (15,21) & T=16."""
    from second_opt.vos.fp8_fused import (
        _asym_kv_pool_mxfp8_quant_v1,
        _rmsnorm_bwd_asym_kv_v1,
    )

    device = torch.device("cuda")
    torch.manual_seed(651)
    T, H, W = grid_thw
    B = 2
    R = n_prefix
    L = R + T * H * W
    M = B * L
    s = 2
    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_kv = R + H * W + (T - 1) * H_k * W_k
    M_kv = B * L_kv
    M_kv_pad = _pad_up(M_kv, 32)

    x_bf16 = torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.7
    w = 1.0 + 0.2 * torch.randn(D, device=device, dtype=torch.float32)
    eps = 1e-6

    # 1. Forward quant parity: _asym_kv_pool_mxfp8_quant_v1 vs PyTorch RMSNorm -> _pool_asym_kv_tokens -> _quantize_mxfp8_axis_pytorch
    _, _, rstd, _, _, _, _ = _fused_rmsnorm_mxfp8_quant_v1(
        x_bf16, x_bf16.new_empty((0,)), w, eps, False, False, False
    )
    q_row, s_row, q_col_t, s_col = _asym_kv_pool_mxfp8_quant_v1(
        x_bf16, rstd, w, B, L, R, T, H, W, s, dual_axis
    )
    assert q_row.shape == (M_kv_pad, D) and q_row.dtype == torch.float8_e4m3fn
    assert (s_row.view(torch.uint8) != 255).all()

    xf = x_bf16.float()
    rstd_ref = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    h_ref = (xf * rstd_ref * w).view(B, L, D)
    x_kv_ref = FlashAttention3D._pool_asym_kv_tokens(h_ref, B, grid_thw, R, s).reshape(M_kv, D)
    x_kv_pad = F.pad(x_kv_ref, (0, 0, 0, M_kv_pad - M_kv)) if M_kv_pad != M_kv else x_kv_ref
    q_row_ref, s_row_ref = _quantize_mxfp8_axis_pytorch(x_kv_pad, out_is_e5m2=False)

    deq_tri = _dequant_mxfp8_row_ref(q_row, s_row)
    deq_ref = _dequant_mxfp8_row_ref(q_row_ref, s_row_ref)
    assert _rel_l2(deq_tri[:M_kv], deq_ref[:M_kv]) < 2e-3
    if M_kv_pad > M_kv:
        assert (deq_tri[M_kv:] == 0).all(), "Trailing pad rows must be exact zeros"
        assert (q_row[M_kv:].to(torch.float32) == 0).all()

    if dual_axis:
        assert q_col_t.shape == (D, M_kv_pad) and q_col_t.dtype == torch.float8_e4m3fn
        assert (s_col.view(torch.uint8) != 255).all()
        q_col_ref, s_col_ref = _quantize_mxfp8_axis_pytorch(x_kv_pad.t().contiguous(), out_is_e5m2=False)
        deq_col_tri = _dequant_mxfp8_row_ref(q_col_t, s_col)
        deq_col_ref = _dequant_mxfp8_row_ref(q_col_ref, s_col_ref)
        assert _rel_l2(deq_col_tri[:, :M_kv], deq_col_ref[:, :M_kv]) < 2e-3
        if M_kv_pad > M_kv:
            assert (deq_col_tri[:, M_kv:] == 0).all()
    else:
        assert q_col_t.numel() == 0 and s_col.numel() == 0

    # 2. Backward parity: _rmsnorm_bwd_asym_kv_v1 vs exact PyTorch autograd (zero atomics!)
    dh_q = torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5
    dh_k = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16) * 0.5
    dh_v = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16) * 0.5
    for has_q, has_k, has_v in ((True, True, True), (False, True, True), (True, False, True)):
        dx_tri, dw_tri = _rmsnorm_bwd_asym_kv_v1(
            x_bf16, w, rstd,
            dh_q if has_q else x_bf16.new_empty((0,)),
            dh_k if has_k else x_bf16.new_empty((0,)),
            dh_v if has_v else x_bf16.new_empty((0,)),
            has_q, has_k, has_v, B, L, R, T, H, W, s,
        )
        xr = x_bf16.float().detach().requires_grad_(True)
        wr = w.float().detach().requires_grad_(True)
        hr = (xr * torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + eps) * wr).view(B, L, D)
        xkv = FlashAttention3D._pool_asym_kv_tokens(hr, B, grid_thw, R, s).reshape(M_kv, D)
        loss = torch.zeros((), device=device, dtype=torch.float32)
        if has_q:
            loss = loss + (hr.reshape(M, D) * dh_q.float()).sum()
        if has_k:
            loss = loss + (xkv * dh_k.float()).sum()
        if has_v:
            loss = loss + (xkv * dh_v.float()).sum()
        dx_ref, dw_ref = torch.autograd.grad(loss, (xr, wr))
        torch.testing.assert_close(dx_tri.float(), dx_ref.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2)
        assert _rel_l2(dx_tri.float(), dx_ref) < 5e-3
        torch.testing.assert_close(dw_tri.float(), dw_ref, rtol=1e-3, atol=1e-2)
        assert _rel_l2(dw_tri.float(), dw_ref) < 2e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_s5a_asym_fa3d_qkv_prep_v1_exact_parity(out_bhld: bool, dtype: torch.dtype) -> None:
    """Direct parity & FakeTensor test for asymmetric `L_q != L_kv` `vos_fa3d_qkv_prep_v1`."""
    from second_opt.vos.attention_3d import (
        _vos_fa3d_asym_qkv_prep_v1_bwd,
        _vos_fa3d_asym_qkv_prep_v1_fwd,
        apply_3d_rope_pytorch,
        vos_fa3d_qkv_prep_v1,
    )

    device = torch.device("cuda")
    torch.manual_seed(652)
    B, T, H, W, R = 2, 4, 15, 21, 8
    H_Q, H_KV, HD = 8, 4, 128
    L_q = R + T * H * W
    H_k, W_k = (H + 1) // 2, (W + 1) // 2
    L_kv = R + H * W + (T - 1) * H_k * W_k

    fa_tmp = FlashAttention3D(H_Q * HD, n_heads=H_Q, n_kv_heads=H_KV, head_dim=HD, rope_mode="2d_spatial", asym_kv_pool=True).to(device)
    q_cos, q_sin = fa_tmp._get_rope((T, H, W), device)
    k_cos, k_sin = fa_tmp._get_asym_kv_rope((T, H, W), device, stride=2)

    q0 = torch.randn(B, L_q, H_Q, HD, device=device, dtype=dtype) * 0.5
    k0 = torch.randn(B, L_kv, H_KV, HD, device=device, dtype=dtype) * 0.5
    v0_in = torch.randn(B, L_kv, H_KV, HD, device=device, dtype=dtype) * 0.5
    v0_res = torch.randn(B, L_kv, H_KV, HD, device=device, dtype=dtype) * 0.5
    qn = (1.0 + 0.1 * torch.randn(HD, device=device, dtype=torch.float32)).requires_grad_(True)
    kn = (1.0 + 0.1 * torch.randn(HD, device=device, dtype=torch.float32)).requires_grad_(True)
    vl = torch.tensor([-0.4, 0.2, 0.7, -0.5], device=device, dtype=torch.float32, requires_grad=True)

    qf, kf, vf, v0f = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
    q_o, k_o, v_o = vos_fa3d_qkv_prep_v1(
        qf, kf, vf,
        q_norm_w=qn, k_norm_w=kn,
        cos=q_cos, sin=q_sin, k_cos=k_cos, k_sin=k_sin,
        v0_resid=v0f, v_resid_lambda=vl,
        eps=1e-6, n_prefix_tokens=R, out_bhld=out_bhld,
    )
    assert q_o.shape == ((B, H_Q, L_q, HD) if out_bhld else (B, L_q, H_Q, HD))
    assert k_o.shape == ((B, H_KV, L_kv, HD) if out_bhld else (B, L_kv, H_KV, HD))
    assert v_o.shape == k_o.shape

    qr, kr, vr, v0r = [t.float().detach().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
    qnr, knr, vlr = qn.detach().clone().requires_grad_(True), kn.detach().clone().requires_grad_(True), vl.detach().clone().requires_grad_(True)
    q_rn = qr * torch.rsqrt(qr.square().mean(-1, keepdim=True) + 1e-6) * qnr
    k_rn = kr * torch.rsqrt(kr.square().mean(-1, keepdim=True) + 1e-6) * knr
    q_rp = torch.cat([q_rn[:, :R], apply_3d_rope_pytorch(q_rn[:, R:], q_cos, q_sin)], dim=1)
    k_rp = torch.cat([k_rn[:, :R], apply_3d_rope_pytorch(k_rn[:, R:], k_cos, k_sin)], dim=1)
    lam_r = torch.sigmoid(vlr).view(1, 1, H_KV, 1)
    v_rp = (1.0 - lam_r) * vr + lam_r * v0r
    if out_bhld:
        q_rp, k_rp, v_rp = q_rp.transpose(1, 2), k_rp.transpose(1, 2), v_rp.transpose(1, 2)

    fwd_tol = 2e-5 if dtype == torch.float32 else 2e-2
    bwd_tol = 5e-5 if dtype == torch.float32 else 2e-2
    assert _rel_l2(q_o, q_rp) < fwd_tol
    assert _rel_l2(k_o, k_rp) < fwd_tol
    assert _rel_l2(v_o, v_rp) < fwd_tol

    gq = torch.randn_like(q_o)
    gk = torch.randn_like(k_o)
    gv = torch.randn_like(v_o)
    ((q_o.float() * gq.float()).sum() + (k_o.float() * gk.float()).sum() + (v_o.float() * gv.float()).sum()).backward()
    ((q_rp * gq.float()).sum() + (k_rp * gk.float()).sum() + (v_rp * gv.float()).sum()).backward()
    for a, b in (
        (qf.grad, qr.grad),
        (kf.grad, kr.grad),
        (vf.grad, vr.grad),
        (v0f.grad, v0r.grad),
        (qn.grad, qnr.grad),
        (kn.grad, knr.grad),
        (vl.grad, vlr.grad),
    ):
        assert _rel_l2(a, b) < bwd_tol

    if out_bhld and dtype == torch.bfloat16:
        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fq = torch.empty((B, L_q, H_Q, HD), device="cuda", dtype=torch.float32)
            fk = torch.empty((B, L_kv, H_KV, HD), device="cuda", dtype=torch.float32)
            fw = torch.empty((HD,), device="cuda", dtype=torch.float32)
            fvl = torch.empty((H_KV,), device="cuda", dtype=torch.float32)
            fqcs = torch.empty((T * H * W, HD // 2), device="cuda", dtype=torch.float32)
            fkcs = torch.empty((L_kv - R, HD // 2), device="cuda", dtype=torch.float32)
            fo = _vos_fa3d_asym_qkv_prep_v1_fwd(
                fq, fk, fk, fk, fw, fw, fvl, fqcs, fqcs, fkcs, fkcs,
                1e-6, R, True, True, True, True, True, True, True,
            )
            assert fo[0].shape == (B, H_Q, L_q, HD) and fo[0].dtype == torch.bfloat16
            assert fo[1].shape == (B, H_KV, L_kv, HD) and fo[3].dtype == torch.float32 and fo[4].dtype == torch.float32
            fb = _vos_fa3d_asym_qkv_prep_v1_bwd(
                fq, fk, fk, fk, fw, fw, fvl, fo[3], fo[4], fqcs, fqcs, fkcs, fkcs,
                fo[0], fo[1], fo[2], R, True, True, True, True, True, True, True,
            )
            assert fb[0].shape == (B, L_q, H_Q, HD) and fb[0].dtype == torch.bfloat16
            assert fb[1].shape == (B, L_kv, H_KV, HD) and fb[4].dtype == torch.float32 and fb[6].dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_rmsnorm_asym_kv_qkv_mxfp8_block_cooldown_and_faketensor() -> None:
    """Full VOSHybridBlock AsymKV fused Q/KV parity (flat S5b + 5D, v0_resid), cooldown, hooks, SPRINT, min_m, compile, FakeTensor."""
    import second_opt.vos.models as vos_models
    from second_opt.vos.fp8_fused import (
        _asym_kv_pool_mxfp8_quant_v1,
        _rmsnorm_bwd_asym_kv_v1,
        can_use_fused_rmsnorm_asym_qkv,
    )
    from second_opt.vos.fp8_linear import replace_linear_with_fp8

    device = torch.device("cuda")
    torch.manual_seed(653)
    B, T, H, W, R, D = 2, 4, 16, 16, 8, 512
    L_cat = R + T * H * W
    L_kv = R + H * W + (T - 1) * (H // 2) * (W // 2)

    blk = VOSHybridBlock(
        d_model=D, d_ff=1024, kind="A", l_cache=(T, H, W), mlp_type="relu2",
        head_dim=128, rope_mode="2d_spatial", use_value_resid=True, asym_kv_pool=True, asym_kv_min_hw=0,
    ).to(device)
    replace_linear_with_fp8(blk, FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False))
    blk_ref = copy.deepcopy(blk)

    # 1. Flat register path (S5b) with v0_resid + learnable v_resid_logit
    x_cat = torch.randn(B, L_cat, D, device=device, dtype=torch.bfloat16) * 0.4
    v0 = torch.randn(B, L_kv, blk.mixer.n_kv_heads, blk.mixer.head_dim, device=device, dtype=torch.bfloat16) * 0.4
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x_cat)
    assert can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)

    xf = x_cat.clone().requires_grad_(True)
    v0f = v0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yf = blk.forward_flat_registers(xf, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0f)

    xu = x_cat.clone().requires_grad_(True)
    v0u = v0.clone().requires_grad_(True)
    orig_get = vos_models._get_fp8_fused
    vos_models._get_fp8_fused = lambda: None
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yu = blk_ref.forward_flat_registers(xu, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0u)
    finally:
        vos_models._get_fp8_fused = orig_get

    assert _cos_sim(yf, yu) >= 0.999
    g = torch.randn_like(yf)
    (yf.float() * g.float()).sum().backward()
    (yu.float() * g.float()).sum().backward()
    assert _cos_sim(xf.grad, xu.grad) >= 0.998
    assert _cos_sim(v0f.grad, v0u.grad) >= 0.998
    for name in ("norm1.weight", "mixer.wq.weight", "mixer.wk.weight", "mixer.wv.weight", "mixer.wo.weight", "v_resid_logit"):
        pf = dict(blk.named_parameters())[name]
        pu = dict(blk_ref.named_parameters())[name]
        assert pf.grad is not None and pu.grad is not None
        assert _cos_sim(pf.grad, pu.grad) >= 0.998, f"{name} grad cos={_cos_sim(pf.grad, pu.grad):.5f}"

    # 2. 5D path (`registers is None`) parity
    blk.zero_grad(set_to_none=True)
    blk_ref.zero_grad(set_to_none=True)
    x5 = torch.randn(B, T, H, W, D, device=device, dtype=torch.bfloat16) * 0.4
    assert can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x5, thw=(T, H, W), n_prefix_tokens=0)
    x5f = x5.clone().requires_grad_(True)
    x5u = x5.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y5f = blk(x5f)
    vos_models._get_fp8_fused = lambda: None
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y5u = blk_ref(x5u)
    finally:
        vos_models._get_fp8_fused = orig_get
    assert _cos_sim(y5f, y5u) >= 0.999
    g5 = torch.randn_like(y5f)
    (y5f.float() * g5.float()).sum().backward()
    (y5u.float() * g5.float()).sum().backward()
    assert _cos_sim(x5f.grad, x5u.grad) >= 0.998

    # 3. Guard checks: K-FAC hook, SPRINT `_skip_fused_shared_qkv`, `min_m` on M_kv, BF16 cooldown
    h_hook = blk.mixer.wk.register_forward_hook(lambda _m, _i, o: o)
    assert not can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)
    h_hook.remove()
    assert can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)

    blk.mixer._skip_fused_shared_qkv = True
    assert not can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)
    blk.mixer._skip_fused_shared_qkv = False

    # min_m between M_kv and M_q MUST opt out cleanly!
    import dataclasses
    orig_cfg = blk.mixer.wk.fp8_cfg
    blk.mixer.wk.fp8_cfg = dataclasses.replace(orig_cfg, min_m=B * L_kv + 32)
    assert not can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)
    blk.mixer.wk.fp8_cfg = orig_cfg

    # 4. torch.compile(fullgraph=True) + BF16 cooldown toggle (`set_fp8_enabled(False)`)
    torch._dynamo.reset()
    fn = torch.compile(
        lambda inp, v0_in: blk.forward_flat_registers(inp, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0_in),
        fullgraph=True,
    )
    xc1 = x_cat.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yc1 = fn(xc1, v0)
    yc1.float().square().mean().backward()
    assert torch.isfinite(yc1).all() and xc1.grad is not None and torch.isfinite(xc1.grad).all()

    set_fp8_enabled(blk, False)
    set_fp8_enabled(blk_ref, False)
    assert not can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yc_cd = fn(x_cat, v0)
        vos_models._get_fp8_fused = lambda: None
        try:
            yu_cd = blk_ref.forward_flat_registers(x_cat, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0)
        finally:
            vos_models._get_fp8_fused = orig_get
    assert _cos_sim(yc_cd, yu_cd) >= 0.9999

    # 5. FakeTensorMode + autocast(bf16)
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fx = torch.empty((B * L_cat, D), device="cuda", dtype=torch.float32)
        frstd = torch.empty((B * L_cat,), device="cuda", dtype=torch.float32)
        fw = torch.empty((D,), device="cuda", dtype=torch.float32)
        fdhq = torch.empty((B * L_cat, D), device="cuda", dtype=torch.bfloat16)
        fdhk = torch.empty((B * L_kv, D), device="cuda", dtype=torch.bfloat16)
        fq_row, fs_row, fq_col_t, fs_col = _asym_kv_pool_mxfp8_quant_v1(fx, frstd, fw, B, L_cat, R, T, H, W, 2, True)
        assert fq_row.dtype == torch.float8_e4m3fn and fq_col_t.dtype == torch.float8_e4m3fn
        assert fs_row.dtype == torch.float8_e8m0fnu and fs_col.dtype == torch.float8_e8m0fnu
        fdx, fdw = _rmsnorm_bwd_asym_kv_v1(fx, fw, frstd, fdhq, fdhk, fdhk, True, True, True, B, L_cat, R, T, H, W, 2)
        assert fdx.dtype == torch.bfloat16 and fdw.dtype == torch.float32


# =============================================================================
# 10. Gen 7: asym_kv_min_hw=24, cuDNN FP8 SDPA, and Stateless Hyena Wave 3
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asym_kv_min_hw_24_routing_and_dense_fallback() -> None:
    """Verify default `asym_kv_min_hw=24` falls back to exact dense FA3D below 24x24 and activates AsymKV at >=24x24."""
    from second_opt.vos.fp8_fused import can_use_fused_rmsnorm_asym_qkv, can_use_fused_rmsnorm_qkv
    from second_opt.vos.fp8_linear import replace_linear_with_fp8

    device = torch.device("cuda")
    torch.manual_seed(701)
    D, R = 512, 8

    # Default asym_kv_min_hw MUST be 24
    fa_asym = FlashAttention3D(
        D, head_dim=128, rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_stride=2, backend="triton"
    ).to(device)
    assert fa_asym.asym_kv_min_hw == 24
    fa_dense = copy.deepcopy(fa_asym)
    fa_dense.asym_kv_pool = False

    # 1. 16x16 (256^2) & asymmetric 15x27 -> min(H, W) < 24 -> exact 0.0 diff vs dense FA3D!
    for thw in ((4, 16, 16), (4, 15, 27)):
        T, H, W = thw
        L = R + T * H * W
        x = torch.randn(2, L, D, device=device, dtype=torch.bfloat16) * 0.4
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ya = fa_asym(x, grid_thw=thw, n_prefix_tokens=R)
            yd = fa_dense(x, grid_thw=thw, n_prefix_tokens=R)
        assert torch.equal(ya, yd), f"thw={thw}: expected exact dense fallback, max_diff={(ya - yd).abs().max().item()}"

    # 2. 24x24 (384^2) & 32x32 (512^2) -> min(H, W) >= 24 -> AsymKV active (differs from dense)
    for thw in ((2, 24, 24), (2, 32, 32)):
        T, H, W = thw
        L = R + T * H * W
        x = torch.randn(1, L, D, device=device, dtype=torch.bfloat16) * 0.4
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ya = fa_asym(x, grid_thw=thw, n_prefix_tokens=R)
            yd = fa_dense(x, grid_thw=thw, n_prefix_tokens=R)
        assert (ya.float() - yd.float()).abs().max().item() > 1e-4, f"thw={thw}: AsymKV did not activate!"

    # 3. Fused QKV routing guards on VOSHybridBlock with MXFP8 (min_m=128)
    blk = VOSHybridBlock(
        d_model=D, d_ff=1024, kind="A", l_cache=(4, 32, 32), mlp_type="relu2",
        head_dim=128, rope_mode="2d_spatial", use_value_resid=True, asym_kv_pool=True,
    ).to(device)
    assert blk.mixer.asym_kv_min_hw == 24
    replace_linear_with_fp8(blk, FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False))

    # 16x16: routes to dense fused QKV (`can_use_fused_rmsnorm_qkv(..., thw=(4,16,16)) == True`), NOT AsymKV!
    x16 = torch.randn(2, R + 4 * 16 * 16, D, device=device, dtype=torch.bfloat16) * 0.4
    assert can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x16, thw=(4, 16, 16))
    assert not can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x16, thw=(4, 16, 16), n_prefix_tokens=R)
    # Legacy 3-arg call with x.ndim==3 & thw=None remains conservatively False when asym_kv_pool=True
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x16)

    # 24x24: routes to AsymKV fused QKV, NOT dense fused QKV!
    x24 = torch.randn(2, R + 2 * 24 * 24, D, device=device, dtype=torch.bfloat16) * 0.4
    assert not can_use_fused_rmsnorm_qkv(blk.norm1, blk.mixer, x24, thw=(2, 24, 24))
    assert can_use_fused_rmsnorm_asym_qkv(blk.norm1, blk.mixer, x24, thw=(2, 24, 24), n_prefix_tokens=R)

    # Full forward+backward on 16x16 with ResFormer v0_resid shaped for dense L_q succeeds cleanly!
    v0_16 = torch.randn(2, R + 4 * 16 * 16, blk.mixer.n_kv_heads, blk.mixer.head_dim, device=device, dtype=torch.bfloat16) * 0.4
    x16_g = x16.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y16 = blk.forward_flat_registers(x16_g, grid_thw=(4, 16, 16), n_prefix_tokens=R, v0_resid=v0_16)
    y16.float().square().mean().backward()
    assert torch.isfinite(y16).all() and x16_g.grad is not None and torch.isfinite(x16_g.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudnn_fp8_sdpa_parity_asym_cooldown_eval_compile_and_faketensor() -> None:
    """Verify native Blackwell cuDNN FP8 SDPA fwd+bwd parity, L_q!=L_kv, 0 B cache, eval/cooldown disable, compile, FakeTensor."""
    from second_opt.vos.attention_3d import (
        _cudnn_fp8_sdpa_bwd_v1,
        _cudnn_fp8_sdpa_fwd_v1,
        clear_cudnn_fp8_sdpa_cache,
        cudnn_fp8_sdpa,
        enable_cudnn_fp8_sdpa,
        is_cudnn_fp8_sdpa_available,
        set_fp8_sdpa_enabled,
    )
    from second_opt.vos.fp8_linear import replace_linear_with_fp8

    device = torch.device("cuda")
    if not is_cudnn_fp8_sdpa_available(device):
        pytest.skip("cuDNN >= 9.25 FP8 SDPA not available on this GPU")

    torch.manual_seed(702)
    B, H, D = 2, 8, 128

    # 1. Direct cudnn_fp8_sdpa parity vs PyTorch BF16 SDPA on BOTH square & AsymKV L_q != L_kv shapes
    for L_q, L_kv in ((512, 512), (2048, 768)):
        q0 = torch.randn(B, H, L_q, D, device=device, dtype=torch.bfloat16) * 0.5
        k0 = torch.randn(B, H, L_kv, D, device=device, dtype=torch.bfloat16) * 0.5
        v0 = torch.randn(B, H, L_kv, D, device=device, dtype=torch.bfloat16) * 0.5
        go = torch.randn(B, H, L_q, D, device=device, dtype=torch.bfloat16) * 0.5

        qf, kf, vf = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        qr, kr, vr = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            of = cudnn_fp8_sdpa(qf, kf, vf)
            or_ = F.scaled_dot_product_attention(qr, kr, vr)

        assert of.shape == (B, H, L_q, D) and of.dtype == torch.bfloat16 and torch.isfinite(of).all()
        assert _cos_sim(of, or_) >= 0.995, f"({L_q},{L_kv}) fwd cos={_cos_sim(of, or_):.5f}"

        (of.float() * go.float()).sum().backward()
        (or_.float() * go.float()).sum().backward()
        for name, a, b in (("dQ", qf.grad, qr.grad), ("dK", kf.grad, kr.grad), ("dV", vf.grad, vr.grad)):
            assert a is not None and torch.isfinite(a).all()
            assert _cos_sim(a, b) >= 0.985, f"({L_q},{L_kv}) {name} cos={_cos_sim(a, b):.5f}"

    # 2. FlashAttention3D integration: static train shape hits FP8, eval() / odd aspect / set_fp8_enabled(False) fall back to BF16!
    clear_cudnn_fp8_sdpa_cache()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()

    fa = FlashAttention3D(
        H * D, n_heads=H, head_dim=D, rope_mode="2d_spatial", asym_kv_pool=False, use_fp8_sdpa=False, backend="triton"
    ).to(device)
    replace_linear_with_fp8(fa, FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False))
    n_enabled = enable_cudnn_fp8_sdpa(fa, True, static_train_ls={8 + 2 * 16 * 16})
    assert n_enabled == 1 and fa.use_fp8_sdpa is True

    # Fullgraph compile on static shape (2, 16, 16) + R=8 -> L=520
    torch._dynamo.reset()
    fn = torch.compile(lambda inp: fa(inp, grid_thw=(2, 16, 16), n_prefix_tokens=8), fullgraph=True)
    x_tr = (torch.randn(2, 520, H * D, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_tr = fn(x_tr)
    y_tr.float().square().mean().backward()
    assert torch.isfinite(y_tr).all() and x_tr.grad is not None and torch.isfinite(x_tr.grad).all()

    # BF16 cooldown via set_fp8_enabled(fa, False) auto-disables FP8 SDPA -> exact parity with BF16 clone!
    fa_bf16 = copy.deepcopy(fa)
    set_fp8_enabled(fa, False)
    set_fp8_enabled(fa_bf16, False)
    set_fp8_sdpa_enabled(fa_bf16, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_cd = fa(x_tr.detach(), grid_thw=(2, 16, 16), n_prefix_tokens=8)
        y_ref = fa_bf16(x_tr.detach(), grid_thw=(2, 16, 16), n_prefix_tokens=8)
    assert _cos_sim(y_cd, y_ref) >= 0.9999

    # eval() auto-disables FP8 SDPA even when use_fp8_sdpa=True & wo.fp8_enabled=True, AND odd aspect (12x18) works!
    set_fp8_enabled(fa, True)
    fa.eval()
    fa_bf16.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ev = fa(x_tr.detach(), grid_thw=(2, 16, 16), n_prefix_tokens=8)
        y_ev_ref = fa_bf16(x_tr.detach(), grid_thw=(2, 16, 16), n_prefix_tokens=8)
        x_odd = torch.randn(1, 8 + 2 * 12 * 18, H * D, device=device, dtype=torch.bfloat16) * 0.4
        y_odd = fa(x_odd, grid_thw=(2, 12, 18), n_prefix_tokens=8)
    assert _cos_sim(y_ev, y_ev_ref) >= 0.9999
    assert y_odd.shape == x_odd.shape and torch.isfinite(y_odd).all()

    # Verify zero persistent VRAM leaked by cuDNN graph cache after dropping tensors
    del fa, fa_bf16, fn, x_tr, y_tr, y_cd, y_ref, y_ev, y_ev_ref, x_odd, y_odd
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()
    assert mem_after - mem_before < 4 * 1024 * 1024, f"Unexpected persistent GPU allocation: {(mem_after - mem_before)/1e6:.2f} MB"

    # 3. FakeTensorMode + autocast(bf16) non-aliasing check
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fq = torch.empty((2, 8, 512, 128), device="cuda", dtype=torch.bfloat16)
        fk = torch.empty((2, 8, 256, 128), device="cuda", dtype=torch.bfloat16)
        fo, flse, fq8, fk8, fv8, fqkv_s = _cudnn_fp8_sdpa_fwd_v1(fq, fk, fk, 128.0 ** -0.5, True)
        assert fo.shape == (2, 8, 512, 128) and fo.dtype == torch.bfloat16
        assert flse.shape == (2, 8, 512, 1) and flse.dtype == torch.float32
        assert fq8.dtype == torch.float8_e4m3fn and fk8.dtype == torch.float8_e4m3fn and fv8.dtype == torch.float8_e4m3fn
        assert fqkv_s.shape == (4,) and fqkv_s.dtype == torch.float32
        fdq, fdk, fdv = _cudnn_fp8_sdpa_bwd_v1(fq8, fk8, fv8, fo, fo, flse, fqkv_s, 128.0 ** -0.5, 0.25)
        assert fdq.shape == (2, 8, 512, 128) and fdk.shape == (2, 8, 256, 128) and fdv.shape == (2, 8, 256, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hw", [(16, 16), (24, 24), (32, 32), (27, 45)])
def test_hyena_wave3_fftconv2d_and_dwconv2d_parity(hw: tuple[int, int]) -> None:
    """Verify stateless Hyena Wave 3 (`HyenaFFTConv2D v3` nyq64/small/cufft-fallback + `HyenaDWConv2D v3` 3-stream) parity."""
    from second_opt.vos.hyena_nd import (
        _HAS_TRITON,
        HyenaND3D,
        _hyena_dwconv2d_qkv_fwd_op,
        _hyena_fftconv2d_v1_fwd_op,
    )

    if not _HAS_TRITON:
        pytest.skip("Triton required")

    device = torch.device("cuda")
    torch.manual_seed(703)
    H, W = hw
    B, T, C, G = 2, 4, 64, 8
    N = B * T
    KH, KW = 2 * H - 1, 2 * W - 1

    # 1. Direct _hyena_fftconv2d_v1_fwd_op (Wave 3 nyq64 / small / cuFFT fallback) vs PyTorch 2D FFT conv reference
    x = (torch.randn(B, C, T, H, W, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k = (torch.randn(1, G, KH, KW, device=device, dtype=torch.float32) * 0.15).requires_grad_(True)
    shortcut = (torch.randn(C, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
    y_tri = _hyena_fftconv2d_v1_fwd_op(x, k, shortcut, H - 1, W - 1, True)

    xr = x.detach().float().requires_grad_(True)
    kr = k.detach().float().requires_grad_(True)
    sr = shortcut.detach().float().requires_grad_(True)
    FH, FW = 2 * H, 2 * W
    X_f = torch.fft.rfft2(xr.permute(0, 2, 1, 3, 4).reshape(N, C, H, W), s=(FH, FW), dim=(-2, -1))
    K_f = torch.fft.rfft2(kr.squeeze(0), s=(FH, FW), dim=(-2, -1))
    Y_f = (X_f.view(N, G, C // G, FH, FW // 2 + 1) * K_f.view(1, G, 1, FH, FW // 2 + 1)).reshape(N, C, FH, FW // 2 + 1)
    y_conv = torch.fft.irfft2(Y_f, s=(FH, FW), dim=(-2, -1))[..., H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
    y_ref = y_conv.view(B, T, C, H, W).permute(0, 2, 1, 3, 4) + xr * sr.view(1, C, 1, 1, 1)

    assert y_tri.shape == (B, C, T, H, W) and y_tri.dtype == torch.bfloat16 and torch.isfinite(y_tri).all()
    assert _cos_sim(y_tri, y_ref) >= 0.999, f"FFTConv2D {hw} fwd cos={_cos_sim(y_tri, y_ref):.5f}"

    g = torch.randn(B, C, T, H, W, device=device, dtype=torch.bfloat16) * 0.4
    (y_tri.float() * g.float()).sum().backward()
    (y_ref * g.float()).sum().backward()
    assert x.grad is not None and k.grad is not None and shortcut.grad is not None
    assert _cos_sim(x.grad, xr.grad) >= 0.998, f"FFTConv2D {hw} dx cos={_cos_sim(x.grad, xr.grad):.5f}"
    assert _cos_sim(k.grad, kr.grad) >= 0.999, f"FFTConv2D {hw} dk cos={_cos_sim(k.grad, kr.grad):.5f}"
    assert _cos_sim(shortcut.grad, sr.grad) >= 0.999, f"FFTConv2D {hw} ds cos={_cos_sim(shortcut.grad, sr.grad):.5f}"

    # 2. Full HyenaND3D Triton (Wave 3 FFTConv2D + Wave 3 3-stream DWConv2D + eval cache) vs PyTorch ref
    m_tri = HyenaND3D(
        d_model=C, l_cache=(T, max(H, 32), max(W, 45)),
        spatial_temporal_mode="2d_plus_1d_bidir", kernel_groups=G,
        short_conv_mode="separable", film_mode="none", backend="triton",
    ).to(device)
    m_ref = copy.deepcopy(m_tri)
    m_ref.backend = "pytorch"
    xm = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16) * 0.4
    xmt = xm.clone().requires_grad_(True)
    xmr = xm.float().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ymt = m_tri(xmt)
    ymr = m_ref(xmr)
    assert _cos_sim(ymt, ymr) >= 0.998, f"HyenaNDMixer {hw} train fwd cos={_cos_sim(ymt, ymr):.5f}"
    gm = torch.randn_like(ymt) * 0.4
    (ymt.float() * gm.float()).sum().backward()
    (ymr * gm.float()).sum().backward()
    assert _cos_sim(xmt.grad, xmr.grad) >= 0.995, f"HyenaNDMixer {hw} train dx cos={_cos_sim(xmt.grad, xmr.grad):.5f}"
    m_tri.eval()
    m_ref.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yev_t = m_tri(xm)
        yev_r = m_ref(xm.float())
    assert _cos_sim(yev_t, yev_r) >= 0.998, f"HyenaNDMixer {hw} eval-cache cos={_cos_sim(yev_t, yev_r):.5f}"

    # 3. Direct HyenaDWConv2D v3 (single-launch 3-stream fwd + 2-launch no-barrier bwd) vs exact F.conv2d
    q0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16) * 0.4
    k0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16) * 0.4
    v0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16) * 0.4
    w0 = torch.randn(3 * C, 1, 3, 3, device=device, dtype=torch.float32) * 0.3

    qt, kt, vt = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    wt = w0.clone().requires_grad_(True)
    oq, ok, ov = _hyena_dwconv2d_qkv_fwd_op(qt, kt, vt, wt)

    qr, kr2, vr = [t.float().detach().requires_grad_(True) for t in (q0, k0, v0)]
    wr = w0.clone().requires_grad_(True)
    def _ref_dw(inp, w_in):
        nchw = inp.reshape(N, H, W, C).permute(0, 3, 1, 2)
        return F.conv2d(nchw, w_in, None, padding=1, groups=C).permute(0, 2, 3, 1).reshape(B, T, H, W, C)
    oqr, okr, ovr = _ref_dw(qr, wr[:C]), _ref_dw(kr2, wr[C : 2 * C]), _ref_dw(vr, wr[2 * C :])

    for nm, a, b in (("oq", oq, oqr), ("ok", ok, okr), ("ov", ov, ovr)):
        assert _cos_sim(a, b) >= 0.999, f"DWConv2D {hw} {nm} cos={_cos_sim(a, b):.5f}"

    gq, gk, gv = [torch.randn_like(oq) * 0.4 for _ in range(3)]
    ((oq.float() * gq.float()).sum() + (ok.float() * gk.float()).sum() + (ov.float() * gv.float()).sum()).backward()
    ((oqr * gq.float()).sum() + (okr * gk.float()).sum() + (ovr * gv.float()).sum()).backward()
    for nm, a, b in (("dq", qt.grad, qr.grad), ("dk", kt.grad, kr2.grad), ("dv", vt.grad, vr.grad), ("dw", wt.grad, wr.grad)):
        assert _cos_sim(a, b) >= 0.998, f"DWConv2D {hw} {nm} cos={_cos_sim(a, b):.5f}"

