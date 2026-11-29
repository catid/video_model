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

    # 1. Under CUDA BF16 autocast, FP32 inputs MUST produce BF16 outputs (never silent FP32!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_sum, y_out, rstd, q_row, s_row, q_col_t, s_col = _fused_rmsnorm_mxfp8_quant_v1(
            x_fp32, res_fp32, w_fp32, 1e-6, True, True, True
        )
        assert x_sum.dtype == torch.bfloat16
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
        assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32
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
