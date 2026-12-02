"""Comprehensive unit, parity, finite-diff gradient, autocast, FakeTensor, and integration tests
for Track 1 Milestone 1 (`fused_relu2_mxfp8.py` + `fused_rmsnorm_qkv_mxfp8.py`).

Run under GPU lock:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_fp8_trunk.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as grad_ckpt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from second_opt.model import RMSNorm, _relu2
from second_opt.vos.fp8_linear import (
    FP8Config,
    FP8Linear,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    convert_vos_trunk_to_fp8,
    set_fp8_enabled,
)
from second_opt.vos.models import VOSHybridBlock, VOSMLP, build_vos_model, partition_vos_model

from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import (
    FusedReLU2MXFP8MLP,
    _mxfp8_relu2_bwd_quant_v1,
    _mxfp8_relu2_fwd_quant_v1,
    fused_relu2_mxfp8_mlp,
    mxfp8_relu2_bwd_quant,
    mxfp8_relu2_fwd_quant,
    patch_vos_mlp_fused_relu2,
    unpatch_vos_mlp_fused_relu2,
)
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    _FusedAddRMSNormLinearMXFP8Fn,
    _FusedAddRMSNormReLU2MLPMXFP8Fn,
    _fused_rmsnorm_mxfp8_quant_v1,
    _rmsnorm_bwd_multi_v1,
    fused_add_rmsnorm_mxfp8_quant,
    fused_rmsnorm_mxfp8_quant,
    fused_rmsnorm_shared_qkv_mxfp8,
    patch_trunk_fused_rmsnorm_mxfp8,
    rmsnorm_bwd_multi,
    unpatch_trunk_fused_rmsnorm_mxfp8,
)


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
        (4616, 1024),   # 384^2 L=4616 (non-128-multiple R! 4616 % 32 == 8 -> tests R_pad!)
        (8200, 1024),   # 512^2 L=8200 (8200 % 32 == 8 -> tests R_pad!)
        (6152, 512),    # variable-aspect 384x512 (Hp=24, Wp=32, R=8 -> 6152 % 32 == 8)
        (160, 5184),    # non-128-multiple C=5184 (5184 % 128 == 64) + small R
        (135, 96),      # tiny unaligned R=135, non-128-multiple C=96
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
    # Stress zeros, negatives, and extreme positive ReLU^2 spikes
    h_pre[0].zero_()
    h_pre[min(1, R - 1)] = -5.0
    h_pre[:, 0] = 0.0
    h_pre[min(3, R - 1), 7] = 12.0

    # --- Forward ReLU^2 + MXFP8 quant ---
    q_row, s_row, q_col_t, s_col = mxfp8_relu2_fwd_quant(h_pre, dual_axis)
    a_ref = F.relu(h_pre.float()).square()
    a_pad = F.pad(a_ref, (0, 0, 0, R_pad - R)) if R_pad != R else a_ref
    ref_qr, ref_sr = _quantize_mxfp8_axis_pytorch(a_pad, out_is_e5m2=False)

    assert q_row.shape == (R_pad, C) and q_row.dtype == torch.float8_e4m3fn
    assert s_row.shape == ref_sr.shape and s_row.dtype == torch.float8_e8m0fnu
    assert torch.equal(s_row.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(q_row.view(torch.uint8), ref_qr.view(torch.uint8))

    if dual_axis:
        ref_qc, ref_sc = _quantize_mxfp8_axis_pytorch(a_pad.t().contiguous(), out_is_e5m2=False)
        assert q_col_t.shape == (C, R_pad) and q_col_t.dtype == torch.float8_e4m3fn
        assert s_col.shape == ref_sc.shape and s_col.dtype == torch.float8_e8m0fnu
        assert torch.equal(s_col.view(torch.uint8), ref_sc.view(torch.uint8))
        assert torch.equal(q_col_t.view(torch.uint8), ref_qc.view(torch.uint8))
    else:
        assert q_col_t.numel() == 0 and s_col.numel() == 0

    # --- Backward ReLU^2 + MXFP8 quant ---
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
# 2. Bit-Exact Kernel Parity: Fused (Add+)RMSNorm + Dual-Axis MXFP8 + Multi-Way Bwd
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape",
    [
        (4616, 2048),   # 384^2 single-batch L=4616 (R%32=8)
        (18464, 2048),  # 384^2 B=4 L=4616 (R%128=32 -> tests trailing zero-pad stripes!)
        (32800, 2048),  # 512^2 B=4 L=8200 (R%128=32 -> exact corrgdn2_v2_2048_l8 shape!)
        (6152, 512),    # variable-aspect 384x512 val shape
        (135, 160),     # unaligned R=135 + non-128-multiple D=160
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
    w = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32))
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
    # Check NO NaN E8M0 bytes (0xFF) anywhere in swizzled scale buffer (including padding stripes!)
    assert not (s_row.view(torch.uint8) == 255).any()
    # Trailing padded rows beyond R_pad must be exactly 0 in swizzled scales
    # Dequantized parity vs reference must be tight (tiny FP32 reduction order <= 1e-6 can only flip tie ULPs)
    assert _rel_l2(q_row.float(), ref_qr.float()) < 2e-3
    assert (s_row.view(torch.uint8) != ref_sr.view(torch.uint8)).float().mean().item() < 1e-4

    # Specifically verify trailing border padding bytes beyond R_pad are IDENTICAL (all zero!)
    num_r_tiles = (R_pad + 127) // 128
    if num_r_tiles * 128 > R_pad:
        # Reference padded rows >= R_pad have scale 0; kernel must match 0 bit-for-bit there!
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
        if num_r_tiles * 128 > R_pad:
            ref_sc_u8 = ref_sc.view(torch.uint8)
            s_col_u8 = s_col.view(torch.uint8)
            zero_mask_c = ref_sc_u8 == 0
            assert torch.equal(s_col_u8[zero_mask_c], ref_sc_u8[zero_mask_c])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_ways", [1, 2, 3, 4])
@pytest.mark.parametrize("has_dsum", [False, True])
@pytest.mark.parametrize("D", [512, 2048])
def test_rmsnorm_bwd_multi_exact_parity(n_ways: int, has_dsum: bool, D: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(113 + n_ways * 7 + int(has_dsum))
    N = 1037  # non-power-of-two row count
    eps = 1e-6

    x_base = torch.randn(N, D, device=device, dtype=torch.float32)
    w_base = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    dys = [torch.randn(N, D, device=device, dtype=torch.float32) for _ in range(n_ways)]
    dsum = torch.randn(N, D, device=device, dtype=torch.float32) if has_dsum else None

    # PyTorch autograd reference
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
# 3. Custom-Op Autocast Compliance & FakeTensorMode (Zero Aliasing) Guards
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

    # 1. Under CUDA BF16 autocast, `x_sum` & `dx` preserve FP32 residual precision (#1790-3a,3b), while `y_out` casts to BF16!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col = _fused_rmsnorm_mxfp8_quant_v1(
            x_fp32, res_fp32, w_fp32, 1e-6, True, True, True
        )
        assert x_sum.dtype == torch.float32
        assert y_out.dtype == torch.bfloat16
        assert rstd.dtype == torch.float32
        assert q_row.dtype == torch.float8_e4m3fn and q_col_t.dtype == torch.float8_e4m3fn
        assert s_row.dtype == torch.float8_e8m0fnu and s_col.dtype == torch.float8_e8m0fnu
        # No input-output storage aliasing
        for t in (x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col):
            assert t.data_ptr() != x_fp32.data_ptr()
            assert t.data_ptr() != res_fp32.data_ptr()

        dx, dw = _rmsnorm_bwd_multi_v1(
            x_fp32, w_fp32, da_fp32, da_fp32, da_fp32, da_fp32, res_fp32, rstd_fp32,
            True, True, False, True,
        )
        assert dx.dtype == torch.float32 and dw.dtype == torch.float32
        assert dx.data_ptr() != x_fp32.data_ptr() and dw.data_ptr() != w_fp32.data_ptr()

        qr_f, sr_f, qc_f, sc_f = _mxfp8_relu2_fwd_quant_v1(x_fp32, True)
        qr_b, sr_b, qc_b, sc_b = _mxfp8_relu2_bwd_quant_v1(x_fp32, da_fp32, True)
        assert qr_f.dtype == torch.float8_e4m3fn and qr_b.dtype == torch.float8_e4m3fn

    # 2. FakeTensorMode exact shape/dtype parity (both outside and inside autocast)
    for use_ac in (False, True):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            real_r2_f = _mxfp8_relu2_fwd_quant_v1(x_fp32, True)
            real_r2_b = _mxfp8_relu2_bwd_quant_v1(x_fp32, da_fp32, True)
            real_rn = _fused_rmsnorm_mxfp8_quant_v1(x_fp32, res_fp32, w_fp32, 1e-6, True, True, True)
            real_rnb = _rmsnorm_bwd_multi_v1(
                x_fp32, w_fp32, da_fp32, da_fp32, da_fp32, da_fp32, res_fp32, rstd_fp32,
                True, True, True, True,
            )
            with FakeTensorMode() as fm:
                fx = fm.from_tensor(x_fp32)
                fres = fm.from_tensor(res_fp32)
                fda = fm.from_tensor(da_fp32)
                fw = fm.from_tensor(w_fp32)
                frstd = fm.from_tensor(rstd_fp32)

                fake_r2_f = _mxfp8_relu2_fwd_quant_v1(fx, True)
                fake_r2_b = _mxfp8_relu2_bwd_quant_v1(fx, fda, True)
                fake_rn = _fused_rmsnorm_mxfp8_quant_v1(fx, fres, fw, 1e-6, True, True, True)
                fake_rnb = _rmsnorm_bwd_multi_v1(
                    fx, fw, fda, fda, fda, fda, fres, frstd, True, True, True, True
                )
                for r_tup, f_tup in (
                    (real_r2_f, fake_r2_f),
                    (real_r2_b, fake_r2_b),
                    (real_rn, fake_rn),
                    (real_rnb, fake_rnb),
                ):
                    for rt, ft in zip(r_tup, f_tup):
                        assert ft.shape == rt.shape and ft.dtype == rt.dtype and ft.device == rt.device


# =============================================================================
# 4. VOSMLP Fused ReLU^2 MXFP8 Parity (384^2, 512^2, Variable-Aspect, Cooldown)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape,d_model,d_ff",
    [
        ((2, 4616, 512), 512, 1024),   # 384^2 L=4616 (M=9232)
        ((2, 8200, 512), 512, 1024),   # 512^2 L=8200 (M=16400)
        ((1, 6152, 512), 512, 1024),   # variable-aspect 384x512 val (L=6152, M%32=8)
        ((4, 8200, 2048), 2048, 7680), # EXACT corrgdn2_v2_2048_l8 512^2 geometry!
    ],
)
def test_vos_mlp_fused_relu2_parity_and_cooldown(
    shape: tuple[int, int, int], d_model: int, d_ff: int
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(203)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, fp8_eval=False)

    mlp_ref = VOSMLP(d_model, d_ff, mlp_type="relu2").to(device)
    mlp_ref.w1 = FP8Linear.from_linear(mlp_ref.w1, cfg)
    mlp_ref.w2 = FP8Linear.from_linear(mlp_ref.w2, cfg)

    mlp_fused = copy.deepcopy(mlp_ref)
    w1_id_before = id(mlp_fused.w1)
    w2_id_before = id(mlp_fused.w2)
    w1_p_id = id(mlp_fused.w1.weight)
    w2_p_id = id(mlp_fused.w2.weight)
    stats = patch_vos_mlp_fused_relu2(mlp_fused)
    assert stats == {"patched": 1, "skipped": 0}
    assert isinstance(mlp_fused, VOSMLP) and isinstance(mlp_fused, FusedReLU2MXFP8MLP)
    assert isinstance(mlp_fused.w1, FP8Linear) and isinstance(mlp_fused.w2, FP8Linear)
    assert id(mlp_fused.w1) == w1_id_before and id(mlp_fused.w2) == w2_id_before
    assert id(mlp_fused.w1.weight) == w1_p_id and id(mlp_fused.w2.weight) == w2_p_id
    assert list(mlp_fused.state_dict().keys()) == list(mlp_ref.state_dict().keys())

    x_base = torch.randn(*shape, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(*shape, device=device, dtype=torch.bfloat16) * 0.5

    # --- A. fp8_active=True (MXFP8 fused vs MXFP8 unfused & exact BF16) ---
    mlp_ref.train()
    mlp_fused.train()
    x_ref = x_base.clone().requires_grad_(True)
    x_fus = x_base.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = mlp_ref(x_ref)
        y_fus = mlp_fused(x_fus)
        y_bf16 = F.linear(_relu2(F.linear(x_base, mlp_ref.w1.weight)), mlp_ref.w2.weight)
    assert y_fus.shape == shape and y_fus.dtype == torch.bfloat16
    assert _cos_sim(y_fus, y_ref) >= 0.9995, f"Y cos={_cos_sim(y_fus, y_ref)}"
    assert _rel_l2(y_fus, y_ref) <= 2.5e-2, f"Y rel_l2={_rel_l2(y_fus, y_ref)}"
    # Fused skips intermediate BF16 rounding before MXFP8 quant -> must be at least as accurate vs BF16!
    assert _rel_l2(y_fus, y_bf16) <= _rel_l2(y_ref, y_bf16) + 2e-3

    (y_ref * dy).sum().backward()
    (y_fus * dy).sum().backward()
    assert _cos_sim(x_fus.grad, x_ref.grad) >= 0.9995
    assert _cos_sim(mlp_fused.w1.weight.grad, mlp_ref.w1.weight.grad) >= 0.9995
    assert _cos_sim(mlp_fused.w2.weight.grad, mlp_ref.w2.weight.grad) >= 0.9995
    assert mlp_fused.w1.weight.grad.dtype == torch.float32
    assert mlp_fused.w2.weight.grad.dtype == torch.float32

    # --- B. BF16 cooldown via set_fp8_enabled(model, False) -> EXACT equality ---
    mlp_ref.zero_grad(set_to_none=True)
    mlp_fused.zero_grad(set_to_none=True)
    set_fp8_enabled(mlp_ref, False)
    set_fp8_enabled(mlp_fused, False)
    x_ref2 = x_base.clone().requires_grad_(True)
    x_fus2 = x_base.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref2 = mlp_ref(x_ref2)
        y_fus2 = mlp_fused(x_fus2)
    assert torch.equal(y_fus2, y_ref2)
    (y_ref2 * dy).sum().backward()
    (y_fus2 * dy).sum().backward()
    assert torch.equal(x_fus2.grad, x_ref2.grad)
    assert torch.equal(mlp_fused.w1.weight.grad, mlp_ref.w1.weight.grad)
    assert torch.equal(mlp_fused.w2.weight.grad, mlp_ref.w2.weight.grad)

    # --- C. BF16 cooldown via explicit fp8_active=False ---
    set_fp8_enabled(mlp_fused, True)
    mlp_fused.fp8_active = False
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_cd = mlp_fused(x_base)
    assert torch.equal(y_cd, y_ref2.detach())

    # --- D. Eval mode (fp8_eval=False) -> deterministic BF16 exact equality ---
    mlp_fused.fp8_active = True
    set_fp8_enabled(mlp_ref, True)
    mlp_ref.eval()
    mlp_fused.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(mlp_fused(x_base), mlp_ref(x_base))

    # --- E. Clean unpatch ---
    assert unpatch_vos_mlp_fused_relu2(mlp_fused) == 1
    assert type(mlp_fused) is VOSMLP


# =============================================================================
# 5. VOSHybridBlock ('H', 'G', 'A') Fused (Add+)RMSNorm + Shared QKV Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["H", "G", "A"])
@pytest.mark.parametrize(
    "grid_thw,use_registers,stack_relu2",
    [
        ((4, 16, 16), False, False),  # standalone P0-K3 without registers
        ((4, 16, 16), True, False),   # standalone P0-K3 with registers
        ((4, 16, 16), True, True),    # stacked P0-K2 + P0-K3 with registers
        ((4, 12, 16), True, True),    # variable-aspect (Hp=12, Wp=16 -> non-square!) stacked
    ],
)
def test_vos_hybrid_block_fused_rmsnorm_qkv_parity(
    kind: str, grid_thw: tuple[int, int, int], use_registers: bool, stack_relu2: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(307)
    B = 2
    T, H, W = grid_thw
    D = 512
    D_ff = 1024
    R = 8 if use_registers else 0

    blk_ref = VOSHybridBlock(
        d_model=D,
        d_ff=D_ff,
        kind=kind,  # type: ignore[arg-type]
        l_cache=(T, H, W),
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
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1024, min_dim=512, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(blk_ref.mixer, role, FP8Linear.from_linear(getattr(blk_ref.mixer, role), cfg))
    blk_ref.mlp.w1 = FP8Linear.from_linear(blk_ref.mlp.w1, cfg)
    blk_ref.mlp.w2 = FP8Linear.from_linear(blk_ref.mlp.w2, cfg)

    blk_fus = copy.deepcopy(blk_ref)
    if stack_relu2:
        patch_vos_mlp_fused_relu2(blk_fus)
    patch_trunk_fused_rmsnorm_mxfp8(blk_fus, fuse_norm2=True)

    # Separate wq/wk/wv/wo/w1/w2 preserved as FP8Linear(nn.Linear)
    for role in ("wq", "wk", "wv", "wo"):
        assert isinstance(getattr(blk_fus.mixer, role), FP8Linear)
    assert isinstance(blk_fus.mlp.w1, FP8Linear) and isinstance(blk_fus.mlp.w2, FP8Linear)
    assert list(blk_fus.state_dict().keys()) == list(blk_ref.state_dict().keys())

    x_base = torch.randn(B, T, H, W, D, device=device, dtype=torch.bfloat16) * 0.5
    regs_base = torch.randn(B, R, D, device=device, dtype=torch.bfloat16) * 0.5 if use_registers else None
    L_tot = R + T * H * W
    v0_base = (
        torch.randn(B, L_tot, D // 128, 128, device=device, dtype=torch.bfloat16) * 0.5
        if kind == "A"
        else None
    )

    # --- A. MXFP8 active (fwd + bwd parity) ---
    blk_ref.train()
    blk_fus.train()
    x_r = x_base.clone().requires_grad_(True)
    x_f = x_base.clone().requires_grad_(True)
    r_r = regs_base.clone().requires_grad_(True) if regs_base is not None else None
    r_f = regs_base.clone().requires_grad_(True) if regs_base is not None else None
    v0_r = v0_base.clone().requires_grad_(True) if v0_base is not None else None
    v0_f = v0_base.clone().requires_grad_(True) if v0_base is not None else None

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_r = blk_ref(x_r, registers=r_r, v0_resid=v0_r, return_kv=(kind == "A"))
        out_f = blk_fus(x_f, registers=r_f, v0_resid=v0_f, return_kv=(kind == "A"))

    if use_registers:
        if kind == "A":
            xr_o, rr_o, kvr = out_r
            xf_o, rf_o, kvf = out_f
            assert _cos_sim(kvf[0], kvr[0]) >= 0.9990
            assert _cos_sim(kvf[1], kvr[1]) >= 0.9990
        else:
            xr_o, rr_o = out_r
            xf_o, rf_o = out_f
        assert _cos_sim(rf_o, rr_o) >= 0.9990
    else:
        if kind == "A":
            xr_o, kvr = out_r
            xf_o, kvf = out_f
            assert _cos_sim(kvf[0], kvr[0]) >= 0.9990
            assert _cos_sim(kvf[1], kvr[1]) >= 0.9990
        else:
            xr_o = out_r
            xf_o = out_f
        rr_o = rf_o = None

    assert _cos_sim(xf_o, xr_o) >= 0.9990, f"kind={kind} out cos={_cos_sim(xf_o, xr_o)}"
    assert _rel_l2(xf_o, xr_o) <= 4.0e-2, f"kind={kind} out rel_l2={_rel_l2(xf_o, xr_o)}"

    dx_w = torch.randn_like(xr_o)
    loss_r = (xr_o * dx_w).sum()
    loss_f = (xf_o * dx_w).sum()
    if use_registers and rr_o is not None and rf_o is not None:
        dr_w = torch.randn_like(rr_o)
        loss_r = loss_r + (rr_o * dr_w).sum()
        loss_f = loss_f + (rf_o * dr_w).sum()
    loss_r.backward()
    loss_f.backward()

    assert _cos_sim(x_f.grad, x_r.grad) >= 0.9985, f"kind={kind} dx cos={_cos_sim(x_f.grad, x_r.grad)}"
    if r_r is not None and r_f is not None:
        assert _cos_sim(r_f.grad, r_r.grad) >= 0.9985
    if v0_r is not None and v0_f is not None:
        assert _cos_sim(v0_f.grad, v0_r.grad) >= 0.9985
    for (n_r, p_r), (n_f, p_f) in zip(blk_ref.named_parameters(), blk_fus.named_parameters()):
        assert n_r == n_f
        if p_r.grad is not None:
            assert p_f.grad is not None, f"Missing grad for {n_f}"
            assert _cos_sim(p_f.grad, p_r.grad) >= 0.9950, (
                f"kind={kind} param {n_f} grad cos={_cos_sim(p_f.grad, p_r.grad)}"
            )

    # --- B. BF16 cooldown via set_fp8_enabled(model, False) -> EXACT equality ---
    blk_ref.zero_grad(set_to_none=True)
    blk_fus.zero_grad(set_to_none=True)
    set_fp8_enabled(blk_ref, False)
    set_fp8_enabled(blk_fus, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_r_cd = blk_ref(x_base, registers=regs_base, v0_resid=v0_base)
        o_f_cd = blk_fus(x_base, registers=regs_base, v0_resid=v0_base)
    if use_registers:
        assert torch.equal(o_f_cd[0], o_r_cd[0]) and torch.equal(o_f_cd[1], o_r_cd[1])
    else:
        assert torch.equal(o_f_cd, o_r_cd)

    # --- C. Eval mode deterministic BF16 fallback ---
    set_fp8_enabled(blk_ref, True)
    set_fp8_enabled(blk_fus, True)
    blk_ref.eval()
    blk_fus.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_r_ev = blk_ref(x_base, registers=regs_base, v0_resid=v0_base)
        o_f_ev = blk_fus(x_base, registers=regs_base, v0_resid=v0_base)
    if use_registers:
        assert torch.equal(o_f_ev[0], o_r_ev[0]) and torch.equal(o_f_ev[1], o_r_ev[1])
    else:
        assert torch.equal(o_f_ev, o_r_ev)


# =============================================================================
# 6. Full corrgdn2_v2 Geometry (384^2 & 512^2) + Grad Checkpoint + Partial Frozen Grads
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("res_name,thw", [("384x384", (8, 24, 24)), ("512x512", (8, 32, 32))])
def test_corrgdn2_exact_2048_block_parity(res_name: str, thw: tuple[int, int, int]) -> None:
    """Test real `d_model=2048, d_ff=7680, n_prefix=8` block at 384^2 (L=4616) and 512^2 (L=8200)."""
    device = torch.device("cuda")
    torch.manual_seed(401)
    B = 2
    T, H, W = thw
    D, D_ff, R = 2048, 7680, 8

    blk_ref = VOSHybridBlock(
        d_model=D, d_ff=D_ff, kind="A", l_cache=thw,
        mlp_type="relu2", head_dim=128, qk_norm=True,
        use_3d_rope=True, temporal_rope=False, rope_mode="2d_spatial",
        fov_norm_rope=True, use_value_resid=True,
    ).to(device)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(blk_ref.mixer, role, FP8Linear.from_linear(getattr(blk_ref.mixer, role), cfg))
    blk_ref.mlp.w1 = FP8Linear.from_linear(blk_ref.mlp.w1, cfg)
    blk_ref.mlp.w2 = FP8Linear.from_linear(blk_ref.mlp.w2, cfg)

    blk_fus = copy.deepcopy(blk_ref)
    # Test reverse patch order (trunk first, then mlp) too!
    patch_trunk_fused_rmsnorm_mxfp8(blk_fus, fuse_norm2=True)
    patch_vos_mlp_fused_relu2(blk_fus)

    x_base = torch.randn(B, T, H, W, D, device=device, dtype=torch.bfloat16) * 0.3
    regs_base = torch.randn(B, R, D, device=device, dtype=torch.bfloat16) * 0.3

    x_r = x_base.clone().requires_grad_(True)
    x_f = x_base.clone().requires_grad_(True)
    r_r = regs_base.clone().requires_grad_(True)
    r_f = regs_base.clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xr_o, rr_o = grad_ckpt(lambda a, b: blk_ref(a, registers=b), x_r, r_r, use_reentrant=False)
        xf_o, rf_o = grad_ckpt(lambda a, b: blk_fus(a, registers=b), x_f, r_f, use_reentrant=False)

    assert _cos_sim(xf_o, xr_o) >= 0.9995, f"{res_name} out cos={_cos_sim(xf_o, xr_o)}"
    assert _cos_sim(rf_o, rr_o) >= 0.9995

    g = torch.randn_like(xr_o)
    (xr_o * g).sum().backward()
    (xf_o * g).sum().backward()
    assert _cos_sim(x_f.grad, x_r.grad) >= 0.9990
    assert _cos_sim(blk_fus.norm1.weight.grad, blk_ref.norm1.weight.grad) >= 0.9980
    assert _cos_sim(blk_fus.norm2.weight.grad, blk_ref.norm2.weight.grad) >= 0.9980
    assert _cos_sim(blk_fus.mlp.w1.weight.grad, blk_ref.mlp.w1.weight.grad) >= 0.9990
    assert _cos_sim(blk_fus.mlp.w2.weight.grad, blk_ref.mlp.w2.weight.grad) >= 0.9990


# =============================================================================
# 7. Finite-Difference Gradient Checks & Partial Frozen Parameter Subsets
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_finite_diff_gradient_checks_and_partial_requires_grad() -> None:
    """Verify directional finite-difference gradient agreement against BF16/FP32 exact reference
    for all fused MXFP8 autograd ops, plus partial `requires_grad` edge cases."""
    device = torch.device("cuda")
    torch.manual_seed(503)
    M, D, D_ff = 256, 256, 512

    # 1. Exact torch.autograd.gradcheck for rmsnorm_bwd_multi (via tiny wrapper in FP32)
    class _RMSNormMultiFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            rstd = torch.rsqrt(x.square().mean(dim=-1) + 1e-6)
            y = x * rstd.unsqueeze(-1) * w.unsqueeze(0)
            ctx.save_for_backward(x, w, rstd)
            return y, y.clone(), y.clone(), x.clone()

        @staticmethod
        def backward(ctx, dy1, dy2, dy3, dsum):
            x, w, rstd = ctx.saved_tensors
            dx, dw = rmsnorm_bwd_multi(x, w, rstd, [dy1, dy2, dy3], dsum=dsum)
            return dx, dw

    xg = torch.randn(32, 64, device=device, dtype=torch.float32, requires_grad=True)
    wg = (1.0 + 0.1 * torch.randn(64, device=device, dtype=torch.float32)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        _RMSNormMultiFn.apply, (xg, wg), eps=1e-3, atol=2e-2, rtol=2e-2, fast_mode=True
    )

    # 2. Directional finite-diff check (analytic MXFP8 grad vs smooth FP32 central diff)
    # MXFP8 quantizes inputs/weights to E4M3 (~3.5% rel noise), so cosine similarity with exact
    # FP32 directional derivative must be >= 0.995 (proving zero sign/factor-of-2/transpose bugs!).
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

    # 2a. _FusedAddRMSNormReLU2MLPMXFP8Fn (FP64 central finite-diff -> zero cancellation error!)
    u_s_f64 = u_s.double()
    u_y_f64 = u_y.double()

    def _ref_addnorm_mlp(xf, rf, nwf, w1f, w2f):
        xs = xf + rf
        rstd = torch.rsqrt(xs.square().mean(dim=-1, keepdim=True) + 1e-6)
        h2 = xs * rstd * nwf.unsqueeze(0)
        mlp = F.linear(F.relu(F.linear(h2, w1f)).square(), w2f)
        return (xs * u_s_f64 + mlp * u_y_f64).sum()

    xs_m, mlp_m = _FusedAddRMSNormReLU2MLPMXFP8Fn.apply(
        x, res, nw, w1, w2, 1e-6, True, True, True, True, True
    )
    (xs_m.float() * u_s + mlp_m.float() * u_y).sum().backward()

    params = [x, res, nw, w1, w2]
    base_f64 = [p.detach().double() for p in params]
    # Exact FP64 autograd gradient for full-tensor parity + FP64 central FD along gradient direction!
    ref_vars = [b.clone().requires_grad_(True) for b in base_f64]
    _ref_addnorm_mlp(*ref_vars).backward()
    for idx, name in enumerate(["x", "res", "nw", "w1", "w2"]):
        g_ana = params[idx].grad.detach().double()
        g_exact = ref_vars[idx].grad.detach()
        max_rel = 0.10 if name == "nw" else 0.08
        assert _cos_sim(g_ana, g_exact) >= 0.995, f"addnorm_mlp {name} full cos={_cos_sim(g_ana, g_exact)}"
        assert _rel_l2(g_ana, g_exact) <= max_rel, f"addnorm_mlp {name} full rel_l2={_rel_l2(g_ana, g_exact)}"
        # Probe directional derivative along normalized g_ana via central FP64 finite difference
        v_dir = g_ana / g_ana.norm().clamp_min(1e-12)
        p_plus, p_minus = list(base_f64), list(base_f64)
        p_plus[idx] = base_f64[idx] + eps_fd * v_dir
        p_minus[idx] = base_f64[idx] - eps_fd * v_dir
        fd_val = (_ref_addnorm_mlp(*p_plus) - _ref_addnorm_mlp(*p_minus)).item() / (2.0 * eps_fd)
        ana_val = (g_ana * v_dir).sum().item()
        assert abs(ana_val - fd_val) / max(abs(fd_val), 1e-6) <= max_rel, (
            f"addnorm_mlp {name} FD mismatch: ana={ana_val}, fd={fd_val}"
        )

    # 2b. fused_rmsnorm_shared_qkv_mxfp8 (with return_y=True -> 4-way backward, exact FP64 FD!)
    x2 = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw2 = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)).requires_grad_(True)
    wq2 = wq.detach().clone().requires_grad_(True)
    wk2 = wk.detach().clone().requires_grad_(True)
    wv2 = wv.detach().clone().requires_grad_(True)
    u_h, u_q, u_k, u_v = [torch.randn(M, D, device=device, dtype=torch.float32) for _ in range(4)]
    u_h64, u_q64, u_k64, u_v64 = [t.double() for t in (u_h, u_q, u_k, u_v)]

    def _ref_norm_qkv(xf, nwf, wqf, wkf, wvf):
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
        h = xf * rstd * nwf.unsqueeze(0)
        return (h * u_h64 + F.linear(h, wqf) * u_q64 + F.linear(h, wkf) * u_k64 + F.linear(h, wvf) * u_v64).sum()

    yh, qm, km, vm = fused_rmsnorm_shared_qkv_mxfp8(x2, nw2, wq2, wk2, wv2, eps=1e-6, return_y=True)
    assert yh is not None
    (yh.float() * u_h + qm.float() * u_q + km.float() * u_k + vm.float() * u_v).sum().backward()
    params2 = [x2, nw2, wq2, wk2, wv2]
    base2 = [p.detach().double() for p in params2]
    ref_vars2 = [b.clone().requires_grad_(True) for b in base2]
    _ref_norm_qkv(*ref_vars2).backward()
    for idx, name in enumerate(["x", "nw", "wq", "wk", "wv"]):
        g_ana = params2[idx].grad.detach().double()
        g_exact = ref_vars2[idx].grad.detach()
        assert _cos_sim(g_ana, g_exact) >= 0.996, f"norm_qkv {name} full cos={_cos_sim(g_ana, g_exact)}"
        assert _rel_l2(g_ana, g_exact) <= 0.06, f"norm_qkv {name} full rel_l2={_rel_l2(g_ana, g_exact)}"
        v_dir = g_ana / g_ana.norm().clamp_min(1e-12)
        pp, pm = list(base2), list(base2)
        pp[idx] = base2[idx] + eps_fd * v_dir
        pm[idx] = base2[idx] - eps_fd * v_dir
        fd_val = (_ref_norm_qkv(*pp) - _ref_norm_qkv(*pm)).item() / (2.0 * eps_fd)
        ana_val = (g_ana * v_dir).sum().item()
        assert abs(ana_val - fd_val) / max(abs(fd_val), 1e-6) <= 0.06, (
            f"norm_qkv {name} FD mismatch: ana={ana_val}, fd={fd_val}"
        )

    # 3. Partial requires_grad edge case: frozen input x (requires_grad=False), trainable norm_w & weights!
    x_frozen = torch.randn(M, D, device=device, dtype=torch.bfloat16, requires_grad=False)
    nw_tr = torch.ones(D, device=device, dtype=torch.float32, requires_grad=True)
    wq_tr = (torch.randn(D, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    wk_fr = (torch.randn(D, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(False)
    wv_tr = (torch.randn(D, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    _, q_p, k_p, v_p = fused_rmsnorm_shared_qkv_mxfp8(x_frozen, nw_tr, wq_tr, wk_fr, wv_tr)
    (q_p.float().sum() + k_p.float().sum() + v_p.float().sum()).backward()
    assert x_frozen.grad is None and wk_fr.grad is None
    assert nw_tr.grad is not None and torch.isfinite(nw_tr.grad).all()
    assert wq_tr.grad is not None and wv_tr.grad is not None


# =============================================================================
# 8. End-to-End Model + NorOKLS/NorMuon + PowerModelEMA + BF16 Cooldown Test
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_end_to_end_corrgdn2_patched_optimizer_and_cooldown() -> None:
    """Verify full VOS model patched with M1 preserves partitioner, NorOKLS/NorMuon, EMA, and cooldown."""
    from second_opt.train import create_optimizer
    from second_opt.vos.train_vos import PowerModelEMA

    device = torch.device("cuda")
    torch.manual_seed(809)

    model = build_vos_model(
        "debug_corrgdn2_v2",
        d_model=512,
        d_ff=1024,
        n_layers=4,
        layer_pattern=("H", "G", "A", "A"),
        head_dim=128,
        min_matrix_dim=512,
    ).to(device)
    part_before = partition_vos_model(model)
    keys_before = list(model.state_dict().keys())

    fp8_stats = convert_vos_trunk_to_fp8(
        model, FP8Config(enabled=True, recipe="mxfp8", min_m=1024, min_dim=512, fp8_eval=False)
    )
    assert fp8_stats["converted"] == 24  # 4 blocks * (4 mixer + 2 ReLU^2 MLP)

    mlp_stats = patch_vos_mlp_fused_relu2(model)
    blk_stats = patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    assert mlp_stats["patched"] == 4 and blk_stats["patched"] == 4

    part_after = partition_vos_model(model)
    assert list(model.state_dict().keys()) == keys_before
    assert [s.name for s in part_after.matrix_params] == [s.name for s in part_before.matrix_params]
    assert all(isinstance(s.module, FP8Linear) for s in part_after.matrix_params)

    opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        part_after,
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.01,
        embed_weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    ema = PowerModelEMA(model, sigmas=[0.025, 0.045])

    # Run 2 training steps in MXFP8 + 1 step after BF16 cooldown + 1 variable-aspect eval step!
    frames = torch.randn(2, 4, 3, 256, 256, device=device)
    prompt = (torch.rand(2, 1, 256, 256, device=device) > 0.7).float()

    model.train()
    for step in range(1, 4):
        if step == 3:
            set_fp8_enabled(model, False)  # BF16 cooldown!
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt, return_aux=False)
            loss = out["mask_logits"].float().square().mean()
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        loss.backward()
        opt.step()
        ema.update(step)

    # Variable-aspect validation (192x256 -> Hp=12, Wp=16, B=1)
    model.eval()
    set_fp8_enabled(model, True)
    frames_val = torch.randn(1, 4, 3, 192, 256, device=device)
    prompt_val = (torch.rand(1, 1, 192, 256, device=device) > 0.7).float()
    with torch.no_grad(), ema.swap_in(0.045), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_val = model(frames_val, prompt_val, return_aux=False)
        assert out_val["mask_logits"].shape == (1, 4, 1, 192, 256)
        assert torch.isfinite(out_val["mask_logits"]).all()

    # Verify in-place p.data weight mutation freshness (no stale weight cache!)
    blk0 = model.blocks[0]
    x_fresh = torch.randn(2, 4, 16, 16, 512, device=device, dtype=torch.bfloat16) * 0.5
    model.train()
    set_fp8_enabled(model, True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_m1 = blk0.mlp(x_fresh)
    v_before = blk0.mlp.w2.weight._version
    blk0.mlp.w2.weight.data.mul_(2.0)
    assert blk0.mlp.w2.weight._version == v_before
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_m2 = blk0.mlp(x_fresh)
    assert _rel_l2(y_m2, 2.0 * y_m1) < 1e-3, "Stale weight cache detected in FusedReLU2MXFP8MLP!"

    # Verify torch.compile compatibility on patched FusedReLU2MXFP8MLP (zero graph breaks!)
    import torch._dynamo as dynamo
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        expl = dynamo.explain(blk0.mlp)(x_fresh.detach().requires_grad_(True))
    assert expl.graph_count == 1 and len(expl.break_reasons) == 0, f"Graph breaks: {expl.break_reasons}"

    # Verify cross-worker stacking hooks: forward_flat_registers & _skip_fused_shared_qkv
    blk_a = model.blocks[2]
    assert isinstance(blk_a, FusedRMSNormMXFP8HybridBlock)
    x_cat = torch.randn(2, 8 + 4 * 16 * 16, 512, device=device, dtype=torch.bfloat16) * 0.5
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_flat, kv_flat = blk_a.forward_flat_registers(
            x_cat, grid_thw=(4, 16, 16), n_prefix_tokens=8, return_kv=True
        )
        assert out_flat.shape == x_cat.shape and kv_flat is not None
        blk_a.mixer._skip_fused_shared_qkv = True
        assert not blk_a._can_use_fused_qkv(x_cat, x_cat.shape[0] * x_cat.shape[1])
        blk_a.mixer._skip_fused_shared_qkv = False
        assert blk_a._can_use_fused_qkv(x_cat, x_cat.shape[0] * x_cat.shape[1])

    assert unpatch_trunk_fused_rmsnorm_mxfp8(model) == 4
    assert unpatch_vos_mlp_fused_relu2(model) == 4


# =============================================================================
# 7. Milestone 2a Tests: `fa3d_fused_prep.py` (Q/K Norm + RoPE + v0_resid + BHLD->BLC MXFP8)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("n_prefix", [0, 8])
@pytest.mark.parametrize("v0_mode", ["none", "fixed", "scalar", "per_head"])
def test_fa3d_qkv_prep_fwd_bwd_exact_parity(out_bhld: bool, n_prefix: int, v0_mode: str):
    """Verify `vos_fa3d_qkv_prep_v1` fwd+bwd exact parity vs reference across layouts & v0_resid modes."""
    from second_opt.vos.attention_3d import _apply_norm_and_3d_rope
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import vos_fa3d_qkv_prep_v1

    device = torch.device("cuda")
    torch.manual_seed(2026 + int(out_bhld) * 17 + n_prefix)
    B, L, H_Q, H_KV, D = 2, n_prefix + 64, 8, 4, 128  # includes GQA (H_Q != H_KV)!
    q0 = (torch.randn(B, L, H_Q, D, device=device, dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    k0 = (torch.randn(B, L, H_KV, D, device=device, dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    v0_in = (torch.randn(B, L, H_KV, D, device=device, dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    qw0 = (torch.ones(D, device=device, dtype=torch.float32) + 0.1 * torch.randn(D, device=device)).requires_grad_(True)
    kw0 = (torch.ones(D, device=device, dtype=torch.float32) + 0.1 * torch.randn(D, device=device)).requires_grad_(True)

    angles = torch.randn(L - n_prefix, D // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    if v0_mode == "none":
        v0_res0, lam0 = None, None
    elif v0_mode == "fixed":
        v0_res0 = (torch.randn(B, L, H_KV, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        lam0 = None
    elif v0_mode == "scalar":
        v0_res0 = (torch.randn(B, L, H_KV, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        lam0 = torch.tensor(0.35, device=device, dtype=torch.float32, requires_grad=True)
    else:
        v0_res0 = (torch.randn(B, L, H_KV, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        lam0 = (torch.randn(H_KV, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)

    # Reference path
    q_r, k_r, v_r = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0_in)]
    qw_r, kw_r = qw0.detach().clone().requires_grad_(True), kw0.detach().clone().requires_grad_(True)
    v0_r = v0_res0.detach().clone().requires_grad_(True) if v0_res0 is not None else None
    lam_r = lam0.detach().clone().requires_grad_(True) if lam0 is not None else None

    qo_r = _apply_norm_and_3d_rope(q_r, qw_r, cos, sin, 1e-6, False, n_prefix)
    ko_r = _apply_norm_and_3d_rope(k_r, kw_r, cos, sin, 1e-6, False, n_prefix)
    if v0_r is not None:
        if lam_r is None:
            vo_r = (0.5 * v_r.float() + 0.5 * v0_r.float()).to(v_r.dtype)
        else:
            l_s = torch.sigmoid(lam_r.float()).view(1, 1, -1 if lam_r.ndim == 1 else 1, 1)
            vo_r = ((1.0 - l_s) * v_r.float() + l_s * v0_r.float()).to(v_r.dtype)
    else:
        vo_r = v_r
    if out_bhld:
        qo_r, ko_r, vo_r = qo_r.transpose(1, 2).contiguous(), ko_r.transpose(1, 2).contiguous(), vo_r.transpose(1, 2).contiguous()

    # Fused Triton path
    qo_f, ko_f, vo_f = vos_fa3d_qkv_prep_v1(
        q0, k0, v0_in,
        q_norm_w=qw0, k_norm_w=kw0,
        cos=cos, sin=sin,
        v0_resid=v0_res0, v_resid_lambda=lam0,
        eps=1e-6, n_prefix_tokens=n_prefix, out_bhld=out_bhld,
    )
    assert qo_f.shape == qo_r.shape and ko_f.shape == ko_r.shape and vo_f.shape == vo_r.shape
    assert _rel_l2(qo_f, qo_r) < 6e-3 and _cos_sim(qo_f, qo_r) > 0.99995
    assert _rel_l2(ko_f, ko_r) < 6e-3 and _cos_sim(ko_f, ko_r) > 0.99995
    assert _rel_l2(vo_f, vo_r) < 6e-3 and _cos_sim(vo_f, vo_r) > 0.99995

    # Test with non-contiguous transposed upstream grads (exact cuDNN SDPA backward stride pattern!)
    dq = torch.randn_like(qo_r)
    dk = torch.randn_like(ko_r)
    dv = torch.randn_like(vo_r)
    if not out_bhld:
        # Simulate BHLD-contiguous grad transposed back to BLHD
        dq = dq.transpose(1, 2).contiguous().transpose(1, 2)
        dk = dk.transpose(1, 2).contiguous().transpose(1, 2)
        dv = dv.transpose(1, 2).contiguous().transpose(1, 2)

    (qo_r * dq).sum().add((ko_r * dk).sum()).add((vo_r * dv).sum()).backward()
    (qo_f * dq).sum().add((ko_f * dk).sum()).add((vo_f * dv).sum()).backward()

    assert _rel_l2(q0.grad, q_r.grad) < 6e-3 and _cos_sim(q0.grad, q_r.grad) > 0.99995
    assert _rel_l2(k0.grad, k_r.grad) < 6e-3 and _cos_sim(k0.grad, k_r.grad) > 0.99995
    assert _rel_l2(v0_in.grad, v_r.grad) < 6e-3 and _cos_sim(v0_in.grad, v_r.grad) > 0.99995
    assert _rel_l2(qw0.grad, qw_r.grad) < 6e-3 and _cos_sim(qw0.grad, qw_r.grad) > 0.99995
    assert _rel_l2(kw0.grad, kw_r.grad) < 6e-3 and _cos_sim(kw0.grad, kw_r.grad) > 0.99995
    if v0_res0 is not None:
        assert _rel_l2(v0_res0.grad, v0_r.grad) < 6e-3 and _cos_sim(v0_res0.grad, v0_r.grad) > 0.99995
    if lam0 is not None:
        assert _rel_l2(lam0.grad, lam_r.grad) < 6e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fa3d_qkv_prep_bug29_regressions_and_faketensor():
    """Regression tests for #29 audit fixes: None upstream grad, FP32 under autocast, FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import (
        _vos_fa3d_qkv_prep_v1_fwd,
        vos_fa3d_qkv_prep_v1,
    )

    device = torch.device("cuda")
    B, L, H, D = 2, 40, 4, 128
    q = torch.randn(B, L, H, D, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, L, H, D, device=device, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, L, H, D, device=device, dtype=torch.float32, requires_grad=True)
    qw = torch.ones(D, device=device, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(D, device=device, dtype=torch.float32, requires_grad=True)

    # 1. Under autocast(bf16) with process_v=False (v0_resid=None, out_bhld=False): v_out must match q_out dtype!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        qo, ko, vo = vos_fa3d_qkv_prep_v1(q, k, v, q_norm_w=qw, k_norm_w=kw, out_bhld=False)
        assert qo.dtype == torch.bfloat16
        assert ko.dtype == torch.bfloat16
        assert vo.dtype == torch.bfloat16, f"Expected vo bf16 under autocast, got {vo.dtype}"
        # 2. Upstream loss depending ONLY on qo (grad_k=None, grad_v=None) must NOT crash in backward!
        qo.float().square().mean().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert qw.grad is not None and torch.isfinite(qw.grad).all()

    # 3. FakeTensorMode + no aliasing under autocast
    empty = torch.empty((0,), device=device, dtype=torch.float32)
    with FakeTensorMode() as mode:
        fq = mode.from_tensor(torch.randn(B, L, H, D, device=device, dtype=torch.float32))
        fk = mode.from_tensor(torch.randn(B, L, H, D, device=device, dtype=torch.float32))
        fv = mode.from_tensor(torch.randn(B, L, H, D, device=device, dtype=torch.float32))
        fqw = mode.from_tensor(torch.ones(D, device=device, dtype=torch.float32))
        fkw = mode.from_tensor(torch.ones(D, device=device, dtype=torch.float32))
        fe = mode.from_tensor(empty)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = _vos_fa3d_qkv_prep_v1_fwd(
                fq, fk, fv, fe, fqw, fkw, fe, fe, fe,
                1e-6, 0, True, True, False, False, False, False, False,
            )
            assert outs[0].dtype == torch.bfloat16
            assert outs[1].dtype == torch.bfloat16
            assert outs[3].dtype == torch.float32  # rstd stays FP32!


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bhld_contig", [True, False])
def test_mxfp8_quant_bhld_to_blc_bit_exact_and_out_proj(bhld_contig: bool):
    """Verify `mxfp8_quant_bhld_to_blc_v1` is bit-exact vs `quantize_mxfp8_swizzled` & parity on `wo`."""
    from second_opt.vos.fp8_linear import quantize_mxfp8_swizzled
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import (
        fused_bhld_out_proj_mxfp8,
        mxfp8_quant_bhld_to_blc_v1,
    )

    device = torch.device("cuda")
    torch.manual_seed(77 + int(bhld_contig))
    B, H, L, D = 2, 8, 136, 128  # non-128-multiple B*L=272!
    if bhld_contig:
        attn = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16)
    else:
        # BLHD transposed to BHLD (exact cuDNN SDPA output layout!)
        attn = torch.randn(B, L, H, D, device=device, dtype=torch.bfloat16).transpose(1, 2)

    attn_2d = attn.transpose(1, 2).reshape(B * L, H * D).contiguous()
    qr_ref, sr_ref, qc_ref, sc_ref = quantize_mxfp8_swizzled(attn_2d, False, True)
    qr_fus, sr_fus, qc_fus, sc_fus = mxfp8_quant_bhld_to_blc_v1(attn, True)

    assert torch.equal(qr_fus.view(torch.uint8), qr_ref.view(torch.uint8))
    assert torch.equal(sr_fus.view(torch.uint8), sr_ref.view(torch.uint8))
    assert torch.equal(qc_fus.view(torch.uint8), qc_ref.view(torch.uint8))
    assert torch.equal(sc_fus.view(torch.uint8), sc_ref.view(torch.uint8))

    # Full fused_bhld_out_proj_mxfp8 fwd+bwd parity vs FP8Linear
    wo = FP8Linear(H * D, H * D, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=512)).to(device)
    a_r = attn.detach().clone().requires_grad_(True)
    a_f = attn.detach().clone().requires_grad_(True)
    w_r = wo.weight.detach().clone().requires_grad_(True)
    w_f = wo.weight.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, H * D, device=device, dtype=torch.bfloat16)

    wo.weight = nn.Parameter(w_r)
    y_r = wo(a_r.transpose(1, 2).reshape(B, L, H * D))
    y_r.backward(dy)

    y_f = fused_bhld_out_proj_mxfp8(a_f, w_f)
    y_f.backward(dy)
    assert _rel_l2(y_f, y_r) < 1e-4
    assert _rel_l2(a_f.grad, a_r.grad) < 1e-4
    assert _rel_l2(w_f.grad, wo.weight.grad) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("patch_order", ["m1_then_m2a", "m2a_then_m1"])
def test_fa3d_fused_prep_stacks_with_m1_and_cooldown(patch_order: str):
    """Verify `patch_fa3d_fused_prep` stacks cleanly with M1 in BOTH orders, supports bias fallback & cooldown."""
    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import (
        FusedPrepFlashAttention3D,
        patch_fa3d_fused_prep,
        unpatch_fa3d_fused_prep,
    )

    device = torch.device("cuda")
    torch.manual_seed(99)
    B, T, Hp, Wp, C = 2, 4, 8, 8, 512
    blk_ref = VOSHybridBlock(
        d_model=C, d_ff=1024, kind="A", l_cache=(T, Hp, Wp), mlp_type="relu2",
        head_dim=128, qk_norm=True, use_3d_rope=True, temporal_rope=False,
        rope_mode="2d_spatial", fov_norm_rope=True, film_mode="none", use_value_resid=True,
    ).to(device)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=512, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(blk_ref.mixer, role, FP8Linear.from_linear(getattr(blk_ref.mixer, role), cfg))
    blk_ref.mlp.w1 = FP8Linear.from_linear(blk_ref.mlp.w1, cfg)
    blk_ref.mlp.w2 = FP8Linear.from_linear(blk_ref.mlp.w2, cfg)
    blk_fus = copy.deepcopy(blk_ref)

    if patch_order == "m1_then_m2a":
        patch_trunk_fused_rmsnorm_mxfp8(blk_fus, fuse_norm2=True)
        stats = patch_fa3d_fused_prep(blk_fus)
    else:
        stats = patch_fa3d_fused_prep(blk_fus)
        patch_trunk_fused_rmsnorm_mxfp8(blk_fus, fuse_norm2=True)
    assert stats["patched"] == 1
    assert isinstance(blk_fus.mixer, FusedPrepFlashAttention3D)

    # Bias fallback check (#29)
    fa_bias = FlashAttention3D(512, n_heads=4, head_dim=128, qk_norm=True, use_3d_rope=True, backend="triton").to(device)
    fa_bias.wo = FP8Linear(512, 512, bias=True, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256)).to(device)
    patch_fa3d_fused_prep(fa_bias)
    assert not fa_bias._can_use_fused_wo_mxfp8(torch.randn(2, 4, 128, 128, device=device, dtype=torch.bfloat16), 256)

    # Full stacked fwd+bwd parity under autocast + BF16 cooldown
    x_r = (torch.randn(B, T, Hp, Wp, C, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    x_f = x_r.detach().clone().requires_grad_(True)
    reg_r = (torch.randn(B, 8, C, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    reg_f = reg_r.detach().clone().requires_grad_(True)
    v0_r = (torch.randn(B, 8 + T * Hp * Wp, 4, 128, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    v0_f = v0_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, Hp, Wp, C, device=device, dtype=torch.bfloat16)

    for fp8_on in (True, False):
        set_fp8_enabled(blk_ref, fp8_on)
        set_fp8_enabled(blk_fus, fp8_on)
        x_r.grad = x_f.grad = reg_r.grad = reg_f.grad = v0_r.grad = v0_f.grad = None
        for p in list(blk_ref.parameters()) + list(blk_fus.parameters()):
            p.grad = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr, rgr = blk_ref(x_r, registers=reg_r, v0_resid=v0_r)
            yf, rgf = blk_fus(x_f, registers=reg_f, v0_resid=v0_f)
        (yr * dy).sum().add(rgr.sum() * 0.1).backward()
        (yf * dy).sum().add(rgf.sum() * 0.1).backward()
        assert _cos_sim(yf, yr) > (0.998 if fp8_on else 0.9999)
        assert _cos_sim(x_f.grad, x_r.grad) > (0.997 if fp8_on else 0.9999)
        assert _cos_sim(v0_f.grad, v0_r.grad) > (0.997 if fp8_on else 0.9999)

    assert unpatch_fa3d_fused_prep(blk_fus) == 1
    assert unpatch_trunk_fused_rmsnorm_mxfp8(blk_fus) == 1


# =============================================================================
# 7b. Milestone 2b Tests: `triton_fp8_fa_sm103.py` (TMA + tl.dot_scaled MXFP8 FA)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("L", [520, 4616])
def test_triton_fp8_fa_sm103_fwd_bwd_parity(L: int):
    """Verify `triton_fp8_fa_sm103` fwd+bwd parity vs cuDNN SDPA (including non-128-multiple L!)."""
    from gb300_speedup_lab.fp8_trunk.triton_fp8_fa_sm103 import triton_fp8_fa_sm103

    device = torch.device("cuda")
    torch.manual_seed(606 + L)
    B, H, D = 1, 8, 128
    q0 = (torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    # Add non-zero K mean (+0.7) to exercise K-mean smoothing exact softmax identity in fwd & bwd!
    k0 = (torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16) * 0.6 + 0.7).requires_grad_(True)
    v0 = (torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    do = torch.randn(B, H, L, D, device=device, dtype=torch.bfloat16)

    qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0)]
    o_r = F.scaled_dot_product_attention(qr, kr, vr)
    (o_r * do).sum().backward()

    o_f = triton_fp8_fa_sm103(q0, k0, v0)
    (o_f * do).sum().backward()

    assert o_f.shape == o_r.shape and o_f.dtype == torch.bfloat16
    assert torch.isfinite(o_f).all()
    assert _cos_sim(o_f, o_r) > 0.998, f"L={L} o_cos={_cos_sim(o_f, o_r):.6f}"
    assert _cos_sim(q0.grad, qr.grad) > 0.996, f"L={L} dq_cos={_cos_sim(q0.grad, qr.grad):.6f}"
    assert _cos_sim(k0.grad, kr.grad) > 0.996, f"L={L} dk_cos={_cos_sim(k0.grad, kr.grad):.6f}"
    assert _cos_sim(v0.grad, vr.grad) > 0.997, f"L={L} dv_cos={_cos_sim(v0.grad, vr.grad):.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_fp8_fa_sm103_static_guard_cooldown_and_faketensor():
    """Verify strict STATIC_TRAIN_LS guard, variable-aspect val/eval/cooldown cuDNN fallback,
    AutocastCUDA + FakeTensorMode compliance, and clean patch/unpatch.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.fp8_linear import replace_linear_with_fp8
    from gb300_speedup_lab.fp8_trunk.triton_fp8_fa_sm103 import (
        STATIC_TRAIN_LS,
        _triton_fp8_fa_sm103_fwd_op,
        patch_fa3d_triton_fp8,
        unpatch_fa3d_triton_fp8,
    )
    fa_mod = sys.modules["gb300_speedup_lab.fp8_trunk.triton_fp8_fa_sm103"]

    device = torch.device("cuda")
    assert 4616 in STATIC_TRAIN_LS and 8200 in STATIC_TRAIN_LS and 16392 in STATIC_TRAIN_LS
    assert 6152 not in STATIC_TRAIN_LS  # variable-aspect 384x512 val MUST fall back to cuDNN!

    # 1. FakeTensorMode + AutocastCUDA
    with FakeTensorMode() as mode:
        fq = mode.from_tensor(torch.randn(1, 4, 256, 128, device=device, dtype=torch.float32))
        fk = mode.from_tensor(torch.randn(1, 4, 256, 128, device=device, dtype=torch.float32))
        fv = mode.from_tensor(torch.randn(1, 4, 256, 128, device=device, dtype=torch.float32))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = _triton_fp8_fa_sm103_fwd_op(fq, fk, fv, 128.0 ** -0.5, True)
            assert outs[0].dtype == torch.bfloat16 and outs[0].shape == (1, 4, 256, 128)
            assert outs[1].dtype == torch.float32  # lse2 stays FP32!

    # 2. Strict static training shape guard & eager cuDNN fallback verification
    fa = FlashAttention3D(512, n_heads=4, head_dim=128, qk_norm=True, use_3d_rope=True, backend="triton").to(device)
    replace_linear_with_fp8(fa, FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=256))
    stats = patch_fa3d_triton_fp8(fa, static_train_ls=(264,))
    assert stats["patched"] == 1

    called = {"count": 0}
    orig_fn = fa_mod.triton_fp8_fa_sm103

    def _spy(q, k, v, **kw):
        called["count"] += 1
        return orig_fn(q, k, v, **kw)

    fa_mod.triton_fp8_fa_sm103 = _spy
    try:
        # (a) Static train shape L=264 (8 + 4*8*8) -> MUST invoke Triton FP8 FA!
        fa.train()
        x_stat = torch.randn(1, 264, 512, device=device, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_stat = fa(x_stat, grid_thw=(4, 8, 8), n_prefix_tokens=8)
        assert called["count"] == 1 and torch.isfinite(y_stat).all()

        # (b) Variable-aspect shape L=200 (8 + 4*6*8) -> MUST fall back to cuDNN!
        x_var = torch.randn(1, 200, 512, device=device, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_var = fa(x_var, grid_thw=(4, 6, 8), n_prefix_tokens=8)
        assert called["count"] == 1 and torch.isfinite(y_var).all()

        # (c) Eval mode even on static shape L=264 -> MUST fall back to cuDNN!
        fa.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = fa(x_stat, grid_thw=(4, 8, 8), n_prefix_tokens=8)
        assert called["count"] == 1

        # (d) BF16 cooldown (set_fp8_enabled(False)) in train mode -> MUST fall back to cuDNN!
        fa.train()
        set_fp8_enabled(fa, False)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = fa(x_stat, grid_thw=(4, 8, 8), n_prefix_tokens=8)
        assert called["count"] == 1
    finally:
        fa_mod.triton_fp8_fa_sm103 = orig_fn

    assert unpatch_fa3d_triton_fp8(fa) == 1
    assert not hasattr(fa, "_sdpa_override")


# =============================================================================
# 8. Milestone 3 Tests: `nvfp4_mlp.py` (Native Blackwell NVFP4 + RHT + SR + Surgical Patcher)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_rht16_orthogonality_and_butterfly_exactness():
    """Verify `get_rht16_matrix` is exact orthogonal (`Q @ Q^T == I`) and matches Triton butterfly."""
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import (
        _nvfp4_quant_dual_v1,
        dequantize_nvfp4_reference,
        get_rht16_matrix,
    )

    device = torch.device("cuda")
    Q = get_rht16_matrix(device)
    assert Q.shape == (16, 16)
    eye_err = (Q @ Q.t() - torch.eye(16, device=device)).abs().max().item()
    assert eye_err < 1e-6, f"RHT16 not orthogonal: max|Q@Q^T - I|={eye_err}"

    torch.manual_seed(303)
    for R, C in [(256, 256), (160, 192), (300, 128)]:
        x = torch.randn(R, C, device=device, dtype=torch.bfloat16)
        empty = x.new_empty((0,))
        qr, sr, qc, sc, sg = _nvfp4_quant_dual_v1(x, empty, 0, True, False, 0, True, True)
        xr_rec = dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)[:R]
        xc_rec = dequantize_nvfp4_reference(qc, sc, sg, use_rht=True)[:, :R].t()
        assert _cos_sim(xr_rec, x) > 0.992, f"Row NVFP4+RHT cos too low on ({R},{C}): {_cos_sim(xr_rec, x)}"
        assert _cos_sim(xc_rec, x) > 0.992, f"Col NVFP4+RHT cos too low on ({R},{C}): {_cos_sim(xc_rec, x)}"

        qr_cpu, sr_cpu, qc_cpu, sc_cpu, sg_cpu = _nvfp4_quant_dual_v1(
            x.cpu(), empty.cpu(), 0, True, False, 0, True, True
        )
        assert abs(sg.item() - sg_cpu.item()) <= 1e-6 * max(1.0, abs(sg_cpu.item()))
        assert _rel_l2(
            dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)[:R],
            dequantize_nvfp4_reference(qr_cpu.cuda(), sr_cpu.cuda(), sg_cpu.cuda(), use_rht=True)[:R],
        ) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_backward_sr_unbiasedness_and_rht_snr_gain():
    """Verify backward Stochastic Rounding is unbiased (`E[Q_SR(g)] == g`) & RHT boosts outlier SNR."""
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import (
        _nvfp4_quant_dual_v1,
        dequantize_nvfp4_reference,
    )

    device = torch.device("cuda")
    torch.manual_seed(404)
    g = torch.randn(128, 128, device=device, dtype=torch.bfloat16) * 0.5
    empty = g.new_empty((0,))
    acc_sr = torch.zeros_like(g, dtype=torch.float32)
    n_trials = 64
    for trial in range(n_trials):
        qr, sr, _, _, sg = _nvfp4_quant_dual_v1(g, empty, 0, True, True, 1000 + trial * 97, True, False)
        acc_sr += dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)
    # Regression guard for Triton 3.9 int==1 / div-by-16 specialization on sr_seed:
    for edge_seed in (0, 1, 16, 32):
        q_e, s_e, _, _, g_e = _nvfp4_quant_dual_v1(g, empty, 0, True, True, edge_seed, True, True)
        assert torch.isfinite(g_e).all() and q_e.shape == (128, 64)
    mean_sr = acc_sr / n_trials
    qr_rtn, sr_rtn, _, _, sg_rtn = _nvfp4_quant_dual_v1(g, empty, 0, True, False, 0, True, False)
    rtn_err = _rel_l2(dequantize_nvfp4_reference(qr_rtn, sr_rtn, sg_rtn, use_rht=True), g)
    sr_mean_err = _rel_l2(mean_sr, g)
    assert sr_mean_err < rtn_err * 0.35, f"SR appears biased! sr_mean_err={sr_mean_err:.5f}, rtn_err={rtn_err:.5f}"

    # Misaligned activation/weight outlier GEMM SNR gain with 16x16 RHT (NVIDIA arXiv:2509.25149):
    # Activation A has a channel-0 outlier (=15), while weight B has a channel-1 outlier (=8) and small
    # signal (=0.25) on channel 0. Without RHT, B[:,0] rounds to 0 under B[:,1]'s scale, collapsing A@B^T;
    # with 16x16 RHT, (A Q)(B Q)^T spreads both outliers evenly across all 16 coordinates (+4 dB SNR gain!).
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import _nvfp4_scaled_mm
    A_out = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.2
    A_out[:, ::16] = 15.0
    B_out = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.2
    B_out[:, ::16] = 0.25
    B_out[:, 1::16] = 8.0
    ref_mm = A_out.float() @ B_out.float().t()
    qa0, sa0, _, _, ga0 = _nvfp4_quant_dual_v1(A_out, empty, 0, False, False, 0, True, False)
    qb0, sb0, _, _, gb0 = _nvfp4_quant_dual_v1(B_out, empty, 0, False, False, 0, True, False)
    mm_no = _nvfp4_scaled_mm(qa0, sa0, ga0, qb0.t(), sb0, gb0)
    qa1, sa1, _, _, ga1 = _nvfp4_quant_dual_v1(A_out, empty, 0, True, False, 0, True, False)
    qb1, sb1, _, _, gb1 = _nvfp4_quant_dual_v1(B_out, empty, 0, True, False, 0, True, False)
    mm_yes = _nvfp4_scaled_mm(qa1, sa1, ga1, qb1.t(), sb1, gb1)
    err_mm_no = _rel_l2(mm_no, ref_mm)
    err_mm_yes = _rel_l2(mm_yes, ref_mm)
    assert err_mm_yes < err_mm_no * 0.75, (
        f"Expected 16x16 RHT to cut misaligned-outlier GEMM error: "
        f"rht={err_mm_yes:.4f} vs no_rht={err_mm_no:.4f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_mlp_parity_faketensor_and_surgical_8layer_patching():
    """Verify NVFP4 MLP fwd+bwd parity, FakeTensorMode+autocast, surgical `blocks[0..6]` patching,
    M1 stacking (`block 7` keeps MXFP8 while `blocks[0..6]` run NVFP4!), and 10% BF16 cooldown!
    """
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import (
        NVFP4ReLU2MLP,
        _nvfp4_quant_dual_v1,
        nvfp4_relu2_mlp,
        patch_vos_mlp_nvfp4,
        set_nvfp4_enabled,
        unpatch_vos_mlp_nvfp4,
    )

    device = torch.device("cuda")
    torch.manual_seed(505)

    x = (torch.randn(512, 512, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w1 = (torch.randn(1024, 512, device=device, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    w2 = (torch.randn(512, 1024, device=device, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    dy = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
    xr, w1r, w2r = [t.detach().clone().requires_grad_(True) for t in (x, w1, w2)]

    yr = F.linear(F.relu(F.linear(xr, w1r)).square(), w2r)
    yr.backward(dy)
    yf = nvfp4_relu2_mlp(x, w1, w2, use_rht=True, use_bwd_sr=True)
    yf.backward(dy)
    assert _cos_sim(yf, yr) > 0.96
    assert _cos_sim(x.grad, xr.grad) > 0.94
    assert _cos_sim(w1.grad, w1r.grad) > 0.94
    assert _cos_sim(w2.grad, w2r.grad) > 0.95

    empty = torch.empty((0,), device=device, dtype=torch.float32)
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(torch.randn(256, 256, device=device, dtype=torch.float32))
        fe = mode.from_tensor(empty)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qr, sr, qc, sc, sg = _nvfp4_quant_dual_v1(fx, fe, 0, True, False, 0, True, True)
            assert qr.dtype == torch.float4_e2m1fn_x2 and qr.shape == (256, 128)
            assert sr.dtype == torch.float8_e4m3fn
            assert qc.dtype == torch.float4_e2m1fn_x2 and qc.shape == (256, 128)
            assert sg.dtype == torch.float32 and sg.shape == (1,)

    model = build_vos_model(
        "debug_corrgdn2_v2",
        d_model=512,
        d_ff=1024,
        n_layers=8,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        head_dim=128,
        min_matrix_dim=512,
    ).to(device)
    keys_before = list(model.state_dict().keys())
    part_before = partition_vos_model(model)
    convert_vos_trunk_to_fp8(model, FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=512, fp8_eval=False))
    patch_vos_mlp_fused_relu2(model)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    nv_stats = patch_vos_mlp_nvfp4(model, skip_last_n_blocks=1, min_m=256, min_dim=512)
    assert nv_stats["patched"] == 7 and nv_stats["skipped"] == 1

    for i in range(7):
        assert isinstance(model.blocks[i].mlp, NVFP4ReLU2MLP)
        assert isinstance(model.blocks[i].mlp.w1, FP8Linear)
        assert isinstance(model.blocks[i].mlp.w2, FP8Linear)
        assert not model.blocks[i]._can_use_fused_norm2_w1(torch.empty(256, 512, device=device, dtype=torch.bfloat16), 256)[0]
    assert isinstance(model.blocks[7].mlp, FusedReLU2MXFP8MLP)
    assert not isinstance(model.blocks[7].mlp, NVFP4ReLU2MLP)
    assert model.blocks[7]._can_use_fused_norm2_w1(torch.empty(256, 512, device=device, dtype=torch.bfloat16), 256) == (True, True)
    assert list(model.state_dict().keys()) == keys_before
    assert [s.name for s in partition_vos_model(model).matrix_params] == [s.name for s in part_before.matrix_params]

    mlp0 = model.blocks[0].mlp
    x_cd = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
    model.train()
    assert set_nvfp4_enabled(model, False) == 7
    with torch.no_grad():
        y_cd = mlp0(x_cd)
        y_bf16 = F.linear(F.relu(F.linear(x_cd, mlp0.w1.weight.to(x_cd.dtype))).square(), mlp0.w2.weight.to(x_cd.dtype))
    assert _rel_l2(y_cd, y_bf16) < 1e-4, "BF16 cooldown did not bypass NVFP4/FP8!"
    assert set_nvfp4_enabled(model, True) == 7

    with torch.no_grad():
        y_before = mlp0(x_cd)
    mlp0.w2.weight.data.mul_(2.0)
    with torch.no_grad():
        y_after = mlp0(x_cd)
    assert _rel_l2(y_after, 2.0 * y_before) < 2e-2, "Stale weight cache detected in NVFP4ReLU2MLP!"

    assert unpatch_vos_mlp_nvfp4(model) == 7
    for i in range(8):
        assert isinstance(model.blocks[i].mlp, FusedReLU2MXFP8MLP)
        assert not isinstance(model.blocks[i].mlp, NVFP4ReLU2MLP)
    assert unpatch_trunk_fused_rmsnorm_mxfp8(model) == 8
    assert unpatch_vos_mlp_fused_relu2(model) == 8
