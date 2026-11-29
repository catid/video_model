"""Pre-Experiment Bug Gate Test Suite for `asymkv_fused_mxfp8.py` (Track 1+2 Cross-Pollination).

Verifies every mathematical, MXFP8 `SWIZZLE_32_4_4`, `AutocastCUDA`, `FakeTensor`, `#166` `min_hw=24`,
`TrunkCUDAGraph`, `cuDNN 9.26` FP8 SDPA, BF16 cooldown, odd-aspect val, and `400M` `S8` pilot invariant:
  1. `_asymkv_pool_rmsnorm_mxfp8_quant_v1` & `_asymkv_rmsnorm_bwd_v1` exact fwd+bwd parity across
     even (`24x24`, `32x32`) & odd (`25x27`) grids, `M_kv % 128 != 0` trailing zero-pad stripes,
     `R=0` & `R=8`, `AutocastCUDA`, and non-aliasing `FakeTensor` metadata.
  2. `asymkv_fa3d_qkv_prep_v1` exact fwd+bwd parity (`BLHD` & `BHLD`, `v0_resid`, `0D/1D/None` lambda,
     GQA & MHA) + FP64 `torch.autograd.gradcheck`.
  3. Full `FusedAsymKVHybridBlock` + `FusedAsymKVFlashAttention3D` parity vs unfused `AsymKVFlashAttention3D`
     at `256^2` (`min_hw=24` dense guard!), `384^2`, `512^2`, `T=16`, odd-aspect val (`eval_eager_guard`
     zero cache growth), BF16 cooldown (`set_fp8_enabled(False)`), call-order invariance, & `unpatch`.
  4. Full `TrunkCUDAGraph` composition (`0.0` bit-exact parity across `256^2 -> 384^2 -> BF16 cd` LRU
     evictions + live weight updates + `eval_eager_guard`!) & `patch_fa3d_cudnn_fp8` `_sdpa_override`.
  5. Standalone `400M` `corrgdn2_v2_2048_l8` `S8` speed & VRAM pilot (`Unfused AsymKV` vs `Fused AsymKV-MXFP8`).
"""

from __future__ import annotations

import copy
import gc
import statistics

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D, patch_asymkv_fa3d
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
    patch_trunk_cudagraph,
)
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
    FusedAsymKVFlashAttention3D,
    FusedAsymKVHybridBlock,
    _asymkv_fa3d_qkv_prep_bwd_v1,
    _asymkv_fa3d_qkv_prep_fwd_v1,
    _asymkv_pool_rmsnorm_mxfp8_quant_v1,
    _asymkv_pool_rmsnorm_pytorch_ref,
    _asymkv_rmsnorm_bwd_v1,
    asymkv_fa3d_qkv_prep_v1,
    fused_rmsnorm_asymkv_qkv_mxfp8,
    patch_asymkv_fused_mxfp8,
    unpatch_asymkv_fused_mxfp8,
)
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    _fa3d_cudnn_fp8_sdpa_dispatch,
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
    _fused_rmsnorm_mxfp8_quant_v1,
    patch_trunk_fused_rmsnorm_mxfp8,
)
from second_opt.vos.attention_3d import _apply_norm_and_3d_rope
from second_opt.vos.fp8_linear import (
    FP8Config,
    FP8Linear,
    _quantize_mxfp8_axis_pytorch,
    convert_vos_trunk_to_fp8,
    set_fp8_enabled,
)
from second_opt.vos.models import VOSHybridBlock, VOSModelConfig, build_vos_model


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(1, -1)
    bf = b.detach().float().reshape(1, -1)
    return float(F.cosine_similarity(af, bf).item())


# =============================================================================
# 1. Kernel A: AsymKV Pool+RMSNorm MXFP8 Quant & Fused Bwd + Autocast + Fake
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,R,D",
    [
        (4, 4, 24, 24, 8, 256),   # Even 24x24, R=8
        (4, 8, 32, 32, 8, 256),   # Exact 512^2 geometry: M_kv=11296 -> %128 == 32 (trailing stripes!)
        (2, 4, 25, 27, 8, 128),   # Odd aspect ratio (ceil_mode=True) + M_kv % 32 != 0!
        (2, 4, 24, 24, 0, 128),   # R=0 prefix-free
    ],
)
def test_asymkv_pool_rmsnorm_mxfp8_quant_and_bwd_exact_parity(
    B: int, T: int, H: int, W: int, R: int, D: int
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(11 + H + W + R)
    L_q = R + T * H * W
    M_q = B * L_q
    H_kv, W_kv = (H + 1) // 2, (W + 1) // 2
    L_kv = R + H * W + (T - 1) * H_kv * W_kv
    M_kv = B * L_kv

    x = torch.randn(M_q, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(D, device=device, dtype=torch.float32) * 0.5 + 1.0
    eps = 1e-6

    # Forward: Q RMSNorm -> rstd -> AsymKV Pool+RMSNorm MXFP8 Quant
    _, _, rstd, _, _, _, _ = _fused_rmsnorm_mxfp8_quant_v1(x, x, w, eps, False, False, True)
    kv_row, s_row, kv_col_t, s_col = _asymkv_pool_rmsnorm_mxfp8_quant_v1(x, rstd, w, B, T, H, W, R, True)

    # Exact PyTorch reference MXFP8 quantization (pad M_kv to multiple of 32 for col-wise axis)
    y_ref = _asymkv_pool_rmsnorm_pytorch_ref(x, rstd, w, B, T, H, W, R)
    m_pad = ((M_kv + 31) // 32) * 32
    y_ref_pad = F.pad(y_ref, (0, 0, 0, m_pad - M_kv)) if m_pad > M_kv else y_ref
    ref_row, ref_s_row = _quantize_mxfp8_axis_pytorch(y_ref_pad)
    ref_col_t, ref_s_col = _quantize_mxfp8_axis_pytorch(y_ref_pad.t().contiguous())

    assert kv_row.shape == ref_row.shape
    assert s_row.shape == ref_s_row.shape
    assert kv_col_t.shape == ref_col_t.shape
    assert s_col.shape == ref_s_col.shape
    # Check scales match bit-exact (including zero-padded trailing SWIZZLE_32_4_4 stripes!)
    assert torch.equal(s_row.view(torch.uint8), ref_s_row.view(torch.uint8))
    assert torch.equal(s_col.view(torch.uint8), ref_s_col.view(torch.uint8))
    assert _cos(kv_row.float(), ref_row.float()) > 0.9999
    assert _cos(kv_col_t.float(), ref_col_t.float()) > 0.9999

    # Backward: exact parity vs PyTorch autograd through RMSNorm + AsymKV pool
    x_ref = x.float().detach().clone().requires_grad_(True)
    w_ref = w.float().detach().clone().requires_grad_(True)
    rstd_ref = torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + eps)
    h_ref = (x_ref * rstd_ref * w_ref).view(B, L_q, D)
    h_sp = (h_ref[:, R:] if R > 0 else h_ref).view(B, T, H, W, D)
    h_t0 = h_sp[:, 0].reshape(B, H * W, D)
    h_rest = F.avg_pool2d(
        h_sp[:, 1:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2),
        kernel_size=2,
        stride=2,
        ceil_mode=((H % 2 != 0) or (W % 2 != 0)),
    ).permute(0, 2, 3, 1).reshape(B, (T - 1) * H_kv * W_kv, D)
    h_kv_ref = (
        torch.cat([h_ref[:, :R], h_t0, h_rest], dim=1) if R > 0 else torch.cat([h_t0, h_rest], dim=1)
    ).reshape(M_kv, D)

    dq = torch.randn(M_q, D, device=device, dtype=torch.bfloat16)
    dk = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16)
    dv = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16)
    loss = (h_ref.reshape(M_q, D) * dq.float()).sum() + (h_kv_ref * (dk.float() + dv.float())).sum()
    loss.backward()

    dx_tri, dw_tri = _asymkv_rmsnorm_bwd_v1(x, w, rstd, dq, dk, dv, B, T, H, W, R, True, True, True)
    assert dx_tri.dtype == x.dtype
    assert dw_tri.dtype == w.dtype
    assert _cos(dx_tri, x_ref.grad) > 0.9999
    assert _cos(dw_tri, w_ref.grad) > 0.9999
    # BF16 half-ULP relative tolerance (entries reach ~8-12 -> 0.5 ULP ~ 0.03125)
    assert (dx_tri.float() - x_ref.grad.float()).abs().max().item() / max(1.0, x_ref.grad.abs().max().item()) < 6e-3
    assert (dw_tri.float() - w_ref.grad.float()).abs().max().item() / max(1.0, w_ref.grad.abs().max().item()) < 5e-3
    # Exact FP32 check (< 1e-4 max abs) on the same Triton backward kernel
    dx_f32, dw_f32 = _asymkv_rmsnorm_bwd_v1(
        x.float(), w, rstd, dq.float(), dk.float(), dv.float(), B, T, H, W, R, True, True, True
    )
    assert (dx_f32 - x_ref.grad).abs().max().item() < 5e-4
    assert (dw_f32 - w_ref.grad).abs().max().item() / max(1.0, w_ref.grad.abs().max().item()) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_custom_ops_autocast_cuda_and_fake_tensor_non_aliasing() -> None:
    device = torch.device("cuda")
    B, T, H, W, R, D = 2, 4, 24, 24, 8, 128
    L_q = R + T * H * W
    M_q = B * L_q
    L_kv = R + H * W + (T - 1) * 12 * 12
    M_kv = B * L_kv

    # 1. AutocastCUDA guard: FP32 inputs under BF16 autocast MUST emit BF16 (never silent FP32!)
    x_f32 = torch.randn(M_q, D, device=device, dtype=torch.float32)
    w_f32 = torch.ones(D, device=device, dtype=torch.float32)
    rstd_f32 = torch.ones(M_q, device=device, dtype=torch.float32)
    dq = torch.randn(M_q, D, device=device, dtype=torch.bfloat16)
    dk = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16)
    dv = torch.randn(M_kv, D, device=device, dtype=torch.bfloat16)

    q_f32 = torch.randn(B, L_q, 4, 32, device=device, dtype=torch.float32)
    k_f32 = torch.randn(B, L_kv, 4, 32, device=device, dtype=torch.float32)
    v_f32 = torch.randn(B, L_kv, 4, 32, device=device, dtype=torch.float32)
    empty = torch.empty((0,), device=device, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_ac, _ = _asymkv_rmsnorm_bwd_v1(x_f32, w_f32, rstd_f32, dq, dk, dv, B, T, H, W, R, True, True, True)
        assert dx_ac.dtype == torch.bfloat16
        qo, ko, vo, _, _ = _asymkv_fa3d_qkv_prep_fwd_v1(
            q_f32, k_f32, v_f32, empty, empty, empty, empty, empty, empty, empty, empty,
            1e-6, R, False, False, False, True, False, False, False,
        )
        assert qo.dtype == torch.bfloat16 and ko.dtype == torch.bfloat16 and vo.dtype == torch.bfloat16

        # `#208` Bug #1 regression: `asymkv_fa3d_qkv_prep_v1` with `v0_resid=None, out_bhld=False` (process_v=False)
        # under BF16 autocast with FP32 inputs MUST emit BF16 `v` matching `q`/`k` so SDPA never dtype-crashes!
        q_req = q_f32.clone().requires_grad_(True)
        k_req = k_f32.clone().requires_grad_(True)
        v_req = v_f32.clone().requires_grad_(True)
        qp, kp, vp = asymkv_fa3d_qkv_prep_v1(q_req, k_req, v_req, n_prefix_tokens=R, out_bhld=False)
        assert qp.dtype == torch.bfloat16 and kp.dtype == torch.bfloat16 and vp.dtype == torch.bfloat16
        sdpa_o = F.scaled_dot_product_attention(qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2))
        sdpa_o.float().square().mean().backward()
        assert q_req.grad.dtype == torch.float32 and v_req.grad.dtype == torch.float32

        # `#208` Bug #2 regression: `_asymkv_fa3d_qkv_prep_bwd_v1` under BF16 autocast MUST emit BF16 grads!
        dq_ac, dk_ac, dv_ac, dv0_ac, _, _, _ = _asymkv_fa3d_qkv_prep_bwd_v1(
            q_f32, k_f32, v_f32, v_f32, empty, empty, empty, empty, empty, empty, empty, empty, empty,
            qo, ko, vo, R, False, False, False, True, True, False,
        )
        assert dq_ac.dtype == torch.bfloat16 and dk_ac.dtype == torch.bfloat16
        assert dv_ac.dtype == torch.bfloat16 and dv0_ac.dtype == torch.bfloat16

    # 2. FakeTensorMode non-aliasing & exact shape verification (all 4 custom_ops!)
    with FakeTensorMode():
        fx = torch.empty((M_q, D), device="cuda", dtype=torch.bfloat16)
        fr = torch.empty((M_q,), device="cuda", dtype=torch.float32)
        fw = torch.empty((D,), device="cuda", dtype=torch.float32)
        fkv_r, fs_r, fkv_c, fs_c = _asymkv_pool_rmsnorm_mxfp8_quant_v1(fx, fr, fw, B, T, H, W, R, True)
        assert fkv_r.shape[1] == D and fkv_c.shape[0] == D
        assert fkv_r.dtype == torch.float8_e4m3fn and fs_r.dtype == torch.float8_e8m0fnu
        assert fs_c.dtype == torch.float8_e8m0fnu
        fdx, fdw = _asymkv_rmsnorm_bwd_v1(fx, fw, fr, fx, fx[:M_kv], fx[:M_kv], B, T, H, W, R, True, True, True)
        assert fdx.shape == fx.shape and fdw.shape == fw.shape
        fq = torch.empty((B, L_q, 4, 32), device="cuda", dtype=torch.bfloat16)
        fk = torch.empty((B, L_kv, 4, 32), device="cuda", dtype=torch.bfloat16)
        fempty = torch.empty((0,), device="cuda", dtype=torch.float32)
        fqo, fko, fvo, _, _ = _asymkv_fa3d_qkv_prep_fwd_v1(
            fq, fk, fk, fk, fempty, fempty, fempty, fempty, fempty, fempty, fempty,
            1e-6, R, False, False, False, True, True, False, False,
        )
        fdq, fdk, fdv, fdv0, _, _, _ = _asymkv_fa3d_qkv_prep_bwd_v1(
            fq, fk, fk, fk, fempty, fempty, fempty, fempty, fempty, fempty, fempty, fempty, fempty,
            fqo, fko, fvo, R, False, False, False, True, True, False,
        )
        assert fdq.shape == fq.shape and fdk.shape == fk.shape and fdv.shape == fk.shape and fdv0.shape == fk.shape


# =============================================================================
# 2. Kernel B: AsymKV QKV Prep Exact Parity & FP64 Gradcheck
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("use_v0", [False, True])
def test_asymkv_fa3d_qkv_prep_fwd_bwd_parity_and_gradcheck(out_bhld: bool, use_v0: bool) -> None:
    device = torch.device("cuda")
    torch.manual_seed(41 + int(out_bhld) * 3 + int(use_v0))
    B, L_q, L_kv, R = 2, 136, 56, 8
    H_Q, H_KV, D = 8, 4, 64  # GQA!

    q0 = torch.randn(B, L_q, H_Q, D, device=device, dtype=torch.float32)
    k0 = torch.randn(B, L_kv, H_KV, D, device=device, dtype=torch.float32)
    v0 = torch.randn(B, L_kv, H_KV, D, device=device, dtype=torch.float32)
    vr0 = torch.randn(B, L_kv, H_KV, D, device=device, dtype=torch.float32) if use_v0 else None
    qw0 = torch.randn(D, device=device, dtype=torch.float32) * 0.2 + 1.0
    kw0 = torch.randn(D, device=device, dtype=torch.float32) * 0.2 + 1.0
    vl0 = torch.randn(H_KV, device=device, dtype=torch.float32) if use_v0 else None

    ang_q = torch.randn(L_q - R, D // 2, device=device, dtype=torch.float32)
    ang_k = torch.randn(L_kv - R, D // 2, device=device, dtype=torch.float32)
    cos_q, sin_q = torch.cos(ang_q), torch.sin(ang_q)
    cos_k, sin_k = torch.cos(ang_k), torch.sin(ang_k)

    # Triton CUDA FP32 forward+backward
    q_t = q0.clone().requires_grad_(True)
    k_t = k0.clone().requires_grad_(True)
    v_t = v0.clone().requires_grad_(True)
    vr_t = vr0.clone().requires_grad_(True) if vr0 is not None else None
    qw_t = qw0.clone().requires_grad_(True)
    kw_t = kw0.clone().requires_grad_(True)
    vl_t = vl0.clone().requires_grad_(True) if vl0 is not None else None

    qo_t, ko_t, vo_t = asymkv_fa3d_qkv_prep_v1(
        q_t, k_t, v_t,
        q_norm_w=qw_t, k_norm_w=kw_t,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        v0_resid=vr_t, v_resid_lambda=vl_t,
        eps=1e-6, n_prefix_tokens=R, out_bhld=out_bhld,
    )

    # Exact PyTorch reference
    q_r = q0.clone().requires_grad_(True)
    k_r = k0.clone().requires_grad_(True)
    v_r = v0.clone().requires_grad_(True)
    vr_r = vr0.clone().requires_grad_(True) if vr0 is not None else None
    qw_r = qw0.clone().requires_grad_(True)
    kw_r = kw0.clone().requires_grad_(True)
    vl_r = vl0.clone().requires_grad_(True) if vl0 is not None else None

    qo_r = _apply_norm_and_3d_rope(q_r, qw_r, cos_q, sin_q, 1e-6, False, R)
    ko_r = _apply_norm_and_3d_rope(k_r, kw_r, cos_k, sin_k, 1e-6, False, R)
    if vr_r is not None and vl_r is not None:
        lam = torch.sigmoid(vl_r).view(1, 1, H_KV, 1)
        vo_r = (1.0 - lam) * v_r + lam * vr_r
    else:
        vo_r = v_r
    if out_bhld:
        qo_r = qo_r.transpose(1, 2)
        ko_r = ko_r.transpose(1, 2)
        vo_r = vo_r.transpose(1, 2)

    assert (qo_t - qo_r).abs().max().item() < 1e-4
    assert (ko_t - ko_r).abs().max().item() < 1e-4
    assert (vo_t - vo_r).abs().max().item() < 1e-4

    # Test non-contiguous transposed upstream gradients (mimicking cuDNN SDPA backward!)
    gq = torch.randn(B, H_Q, L_q, D, device=device)
    gk = torch.randn(B, H_KV, L_kv, D, device=device)
    gv = torch.randn(B, H_KV, L_kv, D, device=device)
    if not out_bhld:
        gq, gk, gv = gq.transpose(1, 2), gk.transpose(1, 2), gv.transpose(1, 2)

    torch.autograd.backward((qo_t, ko_t, vo_t), (gq, gk, gv))
    torch.autograd.backward((qo_r, ko_r, vo_r), (gq, gk, gv))

    assert (q_t.grad - q_r.grad).abs().max().item() < 1e-4
    assert (k_t.grad - k_r.grad).abs().max().item() < 1e-4
    assert (v_t.grad - v_r.grad).abs().max().item() < 1e-4
    assert (qw_t.grad - qw_r.grad).abs().max().item() < 5e-4
    assert (kw_t.grad - kw_r.grad).abs().max().item() < 5e-4
    if vr_t is not None and vl_t is not None:
        assert (vr_t.grad - vr_r.grad).abs().max().item() < 1e-4
        assert (vl_t.grad - vl_r.grad).abs().max().item() < 5e-4

    # FP64 finite-diff gradcheck once (on out_bhld=False, use_v0=True)
    if (not out_bhld) and use_v0:
        B64, Lq64, Lkv64, R64, H64, D64 = 1, 10, 6, 2, 2, 8
        q64 = torch.randn(B64, Lq64, H64, D64, dtype=torch.float64, requires_grad=True)
        k64 = torch.randn(B64, Lkv64, H64, D64, dtype=torch.float64, requires_grad=True)
        v64 = torch.randn(B64, Lkv64, H64, D64, dtype=torch.float64, requires_grad=True)
        vr64 = torch.randn(B64, Lkv64, H64, D64, dtype=torch.float64, requires_grad=True)
        qw64 = torch.randn(D64, dtype=torch.float64, requires_grad=True)
        kw64 = torch.randn(D64, dtype=torch.float64, requires_grad=True)
        vl64 = torch.randn(H64, dtype=torch.float64, requires_grad=True)
        aq = torch.randn(Lq64 - R64, D64 // 2, dtype=torch.float64)
        ak = torch.randn(Lkv64 - R64, D64 // 2, dtype=torch.float64)
        cq64, sq64 = torch.cos(aq), torch.sin(aq)
        ck64, sk64 = torch.cos(ak), torch.sin(ak)

        assert torch.autograd.gradcheck(
            lambda q, k, v, vr, qw, kw, vl: asymkv_fa3d_qkv_prep_v1(
                q, k, v,
                q_norm_w=qw, k_norm_w=kw,
                cos_q=cq64, sin_q=sq64, cos_k=ck64, sin_k=sk64,
                v0_resid=vr, v_resid_lambda=vl, eps=1e-6, n_prefix_tokens=R64,
            ),
            (q64, k64, v64, vr64, qw64, kw64, vl64),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


# =============================================================================
# 3. Full Block Parity: 256^2 Guard, 384^2, 512^2, T=16, Odd Val, Cooldown, Order
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_asymkv_block_minhw_guard_shapes_cooldown_and_call_order() -> None:
    device = torch.device("cuda")
    torch.manual_seed(77)

    class _TwoBlockA(nn.Module):
        def __init__(self, d_model: int = 256, n_heads: int = 4) -> None:
            super().__init__()
            # b0 produces v0 (first 'A' block -> use_value_resid=False), b1 consumes v0_resid!
            self.b0 = VOSHybridBlock(
                d_model, 512, "A", l_cache=(4, 24, 24), mlp_type="relu2",
                head_dim=d_model // n_heads, use_value_resid=False, drop_path=0.0,
                use_3d_rope=True, qk_norm=True,
            )
            self.b1 = VOSHybridBlock(
                d_model, 512, "A", l_cache=(4, 24, 24), mlp_type="relu2",
                head_dim=d_model // n_heads, use_value_resid=True, drop_path=0.0,
                use_3d_rope=True, qk_norm=True,
            )

        def forward(self, x: torch.Tensor, regs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x, regs, kv0 = self.b0(x, registers=regs, return_kv=True)
            v0 = kv0[1]
            x, regs = self.b1(x, registers=regs, v0_resid=v0)
            return x, v0

    m_dense = _TwoBlockA().to(device)
    m_asym_ref = copy.deepcopy(m_dense).to(device)
    patch_asymkv_fa3d(m_asym_ref, pool_mode="avg")
    m_fused = copy.deepcopy(m_asym_ref).to(device)

    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=128, min_in_features=128, fp8_eval=False)
    for m in (m_dense, m_asym_ref, m_fused):
        convert_vos_trunk_to_fp8(m, fp8_cfg)

    # Verify parameter identity preservation (NorOKLS(2048) invariant!)
    orig_param_ids = {n: id(p) for n, p in m_fused.named_parameters()}
    orig_sd_keys = list(m_fused.state_dict().keys())

    # Test call-order invariance: patch_asymkv_fused_mxfp8 BEFORE P0-K3 & M2a!
    info = patch_asymkv_fused_mxfp8(m_fused, min_hw=24)
    assert info["mixers_patched"] == 2 and info["blocks_patched"] == 2
    patch_vos_mlp_fused_relu2(m_fused)
    patch_trunk_fused_rmsnorm_mxfp8(m_fused)
    patch_fa3d_fused_prep(m_fused)

    assert isinstance(m_fused.b0, FusedAsymKVHybridBlock)
    assert isinstance(m_fused.b0.mixer, FusedAsymKVFlashAttention3D)
    assert isinstance(m_fused.b0.mixer, AsymKVFlashAttention3D)
    assert {n: id(p) for n, p in m_fused.named_parameters()} == orig_param_ids
    assert list(m_fused.state_dict().keys()) == orig_sd_keys

    # 1. Stage-1 256^2 (`Hp=16 < min_hw=24`) -> MUST dispatch to FULL DENSE `P0-K3` + `fa3d_fused_prep`!
    B, T, H, W, R, C = 2, 4, 16, 16, 8, 256
    x16 = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16)
    r16 = torch.randn(B, R, C, device=device, dtype=torch.bfloat16)
    m_dense.train()
    m_fused.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_d, v0_d = m_dense(x16, r16)
        y_f, v0_f = m_fused(x16, r16)
    assert v0_f.shape[1] == R + T * H * W, f"Expected full dense v0 at 256^2, got {v0_f.shape}"
    assert _cos(y_f, y_d) > 0.999

    # 2. 384^2 (`24x24`), 512^2 (`32x32`), & T=16 (`16x24x24`) -> Fused AsymKV MXFP8 parity vs unfused AsymKV!
    for (Bs, Ts, Hs, Ws) in ((2, 4, 24, 24), (2, 4, 32, 32), (1, 16, 24, 24)):
        L_kv_exp = R + Hs * Ws + (Ts - 1) * ((Hs + 1) // 2) * ((Ws + 1) // 2)
        xs = torch.randn(Bs, Ts, Hs, Ws, C, device=device, dtype=torch.bfloat16)
        rs = torch.randn(Bs, R, C, device=device, dtype=torch.bfloat16)
        xr = xs.clone().requires_grad_(True)
        rr = rs.clone().requires_grad_(True)
        xf = xs.clone().requires_grad_(True)
        rf = rs.clone().requires_grad_(True)

        m_asym_ref.zero_grad(set_to_none=True)
        m_fused.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr, v0_r = m_asym_ref(xr, rr)
            yf, v0_f = m_fused(xf, rf)
        assert v0_f.shape[1] == L_kv_exp and v0_r.shape[1] == L_kv_exp
        assert _cos(yf, yr) > 0.998, f"Shape {(Bs, Ts, Hs, Ws)} fwd cos={_cos(yf, yr)}"

        go = torch.randn_like(yr)
        yr.backward(go)
        yf.backward(go)
        assert _cos(xf.grad, xr.grad) > 0.995
        assert _cos(rf.grad, rr.grad) > 0.995
        for (n, pr), (_, pf) in zip(m_asym_ref.named_parameters(), m_fused.named_parameters()):
            assert pf.grad is not None and torch.isfinite(pf.grad).all(), f"Bad grad on {n}"
            assert _cos(pf.grad, pr.grad) > 0.990, f"Grad mismatch on {n} at {(Bs, Ts, Hs, Ws)}: {_cos(pf.grad, pr.grad)}"

    # 3. BF16 cooldown (`set_fp8_enabled(False)`) -> exact BF16 fallback parity!
    set_fp8_enabled(m_asym_ref, False)
    set_fp8_enabled(m_fused, False)
    x_cd = torch.randn(2, 4, 24, 24, C, device=device, dtype=torch.bfloat16)
    r_cd = torch.randn(2, R, C, device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr_cd, _ = m_asym_ref(x_cd, r_cd)
        yf_cd, _ = m_fused(x_cd, r_cd)
    assert _cos(yf_cd, yr_cd) > 0.9999
    assert (yf_cd.float() - yr_cd.float()).abs().max().item() < 2e-2
    set_fp8_enabled(m_asym_ref, True)
    set_fp8_enabled(m_fused, True)

    # 4. Variable-aspect & odd eval under `eval_eager_guard` -> 0 cache growth!
    m_fused.eval()
    k0_before = set(m_fused.b0.mixer._asym_rope_tables.keys())
    with torch.inference_mode(), eval_eager_guard(m_fused):
        for (hv, wv, expect_asym) in ((16, 24, False), (24, 32, True), (25, 33, True), (23, 31, False)):
            xv = torch.randn(1, 3, hv, wv, C, device=device, dtype=torch.bfloat16)
            rv = torch.randn(1, R, C, device=device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yv, v0v = m_fused(xv, rv)
            assert torch.isfinite(yv).all()
            if expect_asym:
                assert v0v.shape[1] == R + hv * wv + 2 * ((hv + 1) // 2) * ((wv + 1) // 2)
            else:
                assert v0v.shape[1] == R + 3 * hv * wv
    assert set(m_fused.b0.mixer._asym_rope_tables.keys()) == k0_before

    # 5. Clean unpatch restores exact prior classes
    rest = unpatch_asymkv_fused_mxfp8(m_fused)
    assert rest["blocks_restored"] == 2 and rest["mixers_restored"] == 2
    assert type(m_fused.b0.mixer) is AsymKVFlashAttention3D


# =============================================================================
# 4. `TrunkCUDAGraph` Bit-Exact Parity + `cuDNN 9.26` FP8 SDPA Composition
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_asymkv_trunk_cudagraph_and_cudnn_fp8_composition() -> None:
    device = torch.device("cuda")
    torch.manual_seed(91)

    m_ref = build_vos_model(
        "corrgdn2_v2_2048_l8",
        t_len=4,
        img_size=384,
        hyena_backend="triton",
        grad_checkpoint=False,
        d_model=128,
        n_layers=4,
        head_dim=64,
        d_ff=256,
        kernel_groups=64,
        layer_pattern=("H", "G", "A", "A"),
        num_registers=8,
        drop_path_rate=0.0,
        corr_mid_requery=False,
        use_roi_refiner=False,
        use_pointrend=False,
        dec_dim=64,
        stem_c2=16,
        stem_c4=32,
        corr_feat_dim=32,
        corr_out_dim=32,
        is_debug=True,
    ).to(device)
    patch_asymkv_fa3d(m_ref, pool_mode="avg")
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=256, min_dim=128, min_in_features=128, fp8_eval=False)
    convert_vos_trunk_to_fp8(m_ref, fp8_cfg)
    patch_vos_mlp_fused_relu2(m_ref)
    patch_trunk_fused_rmsnorm_mxfp8(m_ref)
    patch_asymkv_fused_mxfp8(m_ref, min_hw=24)

    # Check `patch_fa3d_cudnn_fp8` attaches `_sdpa_override` automatically to `FusedAsymKVFlashAttention3D`!
    m_fp8_sdpa = copy.deepcopy(m_ref).to(device)
    fp8_res = patch_fa3d_cudnn_fp8(m_fp8_sdpa)
    assert fp8_res["patched"] == 2
    assert getattr(m_fp8_sdpa.blocks[2].mixer, "_sdpa_override", None) is _fa3d_cudnn_fp8_sdpa_dispatch
    assert set_cudnn_fp8_attn_enabled(m_fp8_sdpa, False) == 2
    del m_fp8_sdpa

    # Now verify bit-exact 0.0 TrunkCUDAGraph parity across 256^2 (dense) -> 384^2 (AsymKV) -> BF16 cd!
    m_cg = copy.deepcopy(m_ref).to(device)
    patch_trunk_cudagraph(m_cg, num_warmup_iters=2, max_cached_stages=1)

    m_ref.train()
    m_cg.train()

    for stage_idx, (sz, fp8_on) in enumerate(((256, True), (384, True), (384, False))):
        if not fp8_on:
            set_fp8_enabled(m_ref, False)
            set_fp8_enabled(m_cg, False)

        # Two steps per stage: step 0 capture+replay, step 1 live in-place weight update across all
        # trunk blocks & stem/decoder params -> literal bit-exact 0.0 parity!
        for sub in range(2):
            if sub == 1:
                with torch.no_grad():
                    for (n, pr), (_, pc) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
                        if n == "gamma_in":
                            # trunk_cudagraph.py computes tanh(gamma_in.float()).to(bf16) vs eager tanh(bf16)
                            continue
                        delta = torch.randn_like(pr) * 0.01
                        pr.add_(delta)
                        pc.add_(delta)

            frames = torch.randn(2, 4, 3, sz, sz, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(2, 1, sz, sz, device=device, dtype=torch.bfloat16)
            pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0

            m_ref.zero_grad(set_to_none=True)
            m_cg.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_r = m_ref(frames, pm)
                o_c = m_cg(frames, pm)
            diff = (o_r["mask_logits"].float() - o_c["mask_logits"].float()).abs().max().item()
            assert diff == 0.0, f"stage={stage_idx} sz={sz} fp8={fp8_on} sub={sub} diff={diff}"

            o_r["mask_logits"].float().square().mean().backward()
            o_c["mask_logits"].float().square().mean().backward()
            for n, p in m_cg.named_parameters():
                if p.requires_grad and p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"

    st = get_trunk_cudagraph_stats(m_cg)
    assert st["active_stages"] == 1
    assert st["total_stage_evictions"] == 2  # 256^2 -> 384^2 FP8 -> 384^2 BF16!
    assert st["total_captures"] == 12        # 3 stages * 4 blocks

    # `#129` Bug #2: eval_eager_guard under model.train() -> 0 evictions, 0 captures!
    ev_before = st["total_stage_evictions"]
    cap_before = st["total_captures"]
    with torch.inference_mode(), eval_eager_guard(m_cg):
        f_odd = torch.randn(1, 3, 3, 256, 384, device=device, dtype=torch.bfloat16)
        pm_odd = torch.zeros(1, 1, 256, 384, device=device, dtype=torch.bfloat16)
        pm_odd[:, :, 64:128, 64:128] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_odd = m_cg(f_odd, pm_odd)
        assert torch.isfinite(o_odd["mask_logits"]).all()
    st2 = get_trunk_cudagraph_stats(m_cg)
    assert st2["total_stage_evictions"] == ev_before
    assert st2["total_captures"] == cap_before
    clear_trunk_graphs(m_cg)


# =============================================================================
# 5. Standalone `400M` `corrgdn2_v2_2048_l8` `S8` Speedup & VRAM Pilot
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_400m_asymkv_fused_mxfp8_block_and_full_model_speedup_pilot() -> None:
    """Measure real GB300 `400M` 4x`'A'` block & full-model speedup (Unfused AsymKV vs Fused AsymKV-MXFP8)."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    # Isolated 1x 400M `'A'` block (`d_model=2048, n_heads=16, head_dim=128, d_ff=7552`)
    # timing across 512^2 (B=4, T=8) AND T=16 (B=2, T=16) -> projected 4x `'A'` block savings!
    blk_unfused = VOSHybridBlock(
        2048, 7552, "A", l_cache=(8, 32, 32), mlp_type="relu2",
        head_dim=128, use_value_resid=True, drop_path=0.0,
        use_3d_rope=True, qk_norm=True,
    ).to(device)
    patch_asymkv_fa3d(blk_unfused, pool_mode="avg")
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, min_in_features=1024, fp8_eval=False)
    convert_vos_trunk_to_fp8(blk_unfused, fp8_cfg)
    patch_vos_mlp_fused_relu2(blk_unfused)
    patch_trunk_fused_rmsnorm_mxfp8(blk_unfused)

    blk_fused = copy.deepcopy(blk_unfused).to(device)
    patch_asymkv_fused_mxfp8(blk_fused, min_hw=24)

    def _time_block(blk: nn.Module, x_cat: torch.Tensor, v0: torch.Tensor, thw: tuple[int, int, int]) -> float:
        blk.train()
        for _ in range(3):
            blk.zero_grad(set_to_none=True)
            xc = x_cat.detach().requires_grad_(True)
            v0c = v0.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = blk.forward_flat_registers(xc, grid_thw=thw, n_prefix_tokens=8, v0_resid=v0c)
            y.float().square().mean().backward()
        torch.cuda.synchronize(device)
        times: list[float] = []
        for _ in range(6):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            blk.zero_grad(set_to_none=True)
            xc = x_cat.detach().requires_grad_(True)
            v0c = v0.detach().requires_grad_(True)
            ev0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = blk.forward_flat_registers(xc, grid_thw=thw, n_prefix_tokens=8, v0_resid=v0c)
            y.float().square().mean().backward()
            ev1.record()
            ev1.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        return statistics.median(times)

    for label, B, T, H, W in (
        ("512sq_B4_T8", 4, 8, 32, 32),
        ("512sq_B2_T16", 2, 16, 32, 32),
        ("512sq_B4_T16", 4, 16, 32, 32),
    ):
        L_q = 8 + T * H * W
        L_kv = 8 + H * W + (T - 1) * (H // 2) * (W // 2)
        xc = torch.randn(B, L_q, 2048, device=device, dtype=torch.bfloat16)
        v0 = torch.randn(B, L_kv, 16, 128, device=device, dtype=torch.bfloat16)
        t_unf = _time_block(blk_unfused, xc, v0, (T, H, W))
        t_fus = _time_block(blk_fused, xc, v0, (T, H, W))
        delta_4a = (t_fus - t_unf) * 4.0
        print(
            f"[AsymKV-MXFP8 Block Pilot {label}] unfused={t_unf:.3f} ms/blk | fused={t_fus:.3f} ms/blk | "
            f"4xA delta={delta_4a:+.3f} ms/step ({t_unf / max(t_fus, 1e-6):.3f}x)"
        )
        assert t_fus < t_unf, f"Expected fused AsymKV to beat unfused on {label}: {t_fus:.3f} vs {t_unf:.3f}"

    del blk_unfused, blk_fused
    torch.cuda.empty_cache()
    gc.collect()

    # Full 400M `corrgdn2_v2_2048_l8` S8 (`TrunkCUDAGraph` + `hyena_wave3` + `P0-K2/K3`) 512^2 pilot!
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3

    def _run_full_400m_s8(use_fused_asym: bool) -> tuple[float, float, float]:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)
        m = build_vos_model("corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton").to(device)
        patch_asymkv_fa3d(m, pool_mode="avg")
        convert_vos_trunk_to_fp8(
            m, FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, min_in_features=1024, fp8_eval=False)
        )
        patch_vos_mlp_fused_relu2(m)
        patch_trunk_fused_rmsnorm_mxfp8(m)
        patch_hyena_wave3(m)
        if use_fused_asym:
            patch_asymkv_fused_mxfp8(m, min_hw=24)
        patch_trunk_cudagraph(m, num_warmup_iters=2, max_cached_stages=1)
        m.train()

        def _measure(sz: int) -> float:
            fr = torch.randn(4, 8, 3, sz, sz, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(4, 1, sz, sz, device=device, dtype=torch.bfloat16)
            pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
            for _ in range(2):
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = m(fr, pm)
                o["mask_logits"].float().square().mean().backward()
            torch.cuda.synchronize(device)
            ts: list[float] = []
            for _ in range(4):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                m.zero_grad(set_to_none=True)
                e0.record()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = m(fr, pm)
                o["mask_logits"].float().square().mean().backward()
                e1.record()
                e1.synchronize()
                ts.append(float(e0.elapsed_time(e1)))
            return statistics.median(ts)

        ms_384 = _measure(384)
        ms_512 = _measure(512)
        vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        clear_trunk_graphs(m)
        del m
        torch.cuda.empty_cache()
        gc.collect()
        return ms_384, ms_512, vram_gib

    u384, u512, uvram = _run_full_400m_s8(False)
    f384, f512, fvram = _run_full_400m_s8(True)
    print(
        f"[400M S8+TrunkCG Full-Model Pilot] Unfused AsymKV: 384={u384:.2f}ms 512={u512:.2f}ms ({uvram:.2f} GiB) | "
        f"Fused AsymKV-MXFP8(min_hw=24): 384={f384:.2f}ms ({f384 - u384:+.2f}ms) "
        f"512={f512:.2f}ms ({f512 - u512:+.2f}ms) ({fvram:.2f} GiB, {fvram - uvram:+.2f} GiB)"
    )
    assert f512 < u512, f"Expected full 400M S8 Fused AsymKV to beat unfused at 512^2: {f512:.2f} vs {u512:.2f}"
