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
        assert dx_ac.dtype == torch.float32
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

        # `#1801-4a` / `#1790-3b`: `_asymkv_fa3d_qkv_prep_bwd_v1` under BF16 autocast MUST preserve saved FP32 `q_in` dtype!
        dq_ac, dk_ac, dv_ac, dv0_ac, _, _, _ = _asymkv_fa3d_qkv_prep_bwd_v1(
            q_f32, k_f32, v_f32, v_f32, empty, empty, empty, empty, empty, empty, empty, empty, empty,
            qo, ko, vo, R, False, False, False, True, True, False,
        )
        assert dq_ac.dtype == torch.float32 and dk_ac.dtype == torch.float32
        assert dv_ac.dtype == torch.float32 and dv0_ac.dtype == torch.float32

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


# =============================================================================
# 6. `#1615` Bundle 2 Regressions + Offline `sm_103a` `ptxas-blackwell` Audit
# =============================================================================


def test_asymkv_static_hygiene_and_public_autocast_lib() -> None:
    from pathlib import Path
    import gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 as akv_mod

    src = Path(akv_mod.__file__).read_text(encoding="utf-8")
    for tok in ("_ExcludeDispatchKeyGuard", ".amax(", "QuACK", "RMSNorm2D", "/home/catid/second", "torch.save"):
        assert tok not in src, f"Forbidden token {tok!r} in {akv_mod.__file__}"
    assert 'torch.library.Library("gb300_lab", "IMPL")' in src
    assert '"AutocastCUDA"' in src


def test_asymkv_offline_sm103a_ptxas_zero_spills_all_kernels() -> None:
    """Offline `sm_103a` `ptxas-blackwell -v --regAllocOptLevel=2` sweep across all 4 AsymKV kernels (`i32` & `i64`)."""
    import os
    from pathlib import Path
    import re
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 as akv_mod

    ptxas_bin = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas_bin.exists(), f"Missing bundled ptxas-blackwell at {ptxas_bin}"
    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
    )

    def _audit(label: str, fn: object, sig: dict[str, str], cexprs: dict[str, object], nw: int = 4) -> None:
        attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(sig) if sig[k].startswith("*")}
        cc = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=cexprs, attrs=attrs),
            target=tgt,
            options={"num_warps": nw, "num_stages": 2},
        )
        shared = int(getattr(cc.metadata, "shared", 0))
        assert shared <= 99 * 1024, f"{label}: SMEM {shared} B > 99 KiB"
        with tempfile.TemporaryDirectory() as td:
            ptx_p = os.path.join(td, "k.ptx")
            cub_p = os.path.join(td, "k.cubin")
            Path(ptx_p).write_text(cc.asm["ptx"], encoding="utf-8")
            res = subprocess.run(
                [str(ptxas_bin), "-v", "-lineinfo", "--regAllocOptLevel=2", "--gpu-name=sm_103a", ptx_p, "-o", cub_p],
                capture_output=True,
                text=True,
                check=True,
            )
            m = spill_re.search(res.stderr)
            assert m is not None, f"{label}: missing spill report in {res.stderr}"
            sb, st, ld = int(m.group(1)), int(m.group(2)), int(m.group(3))
            assert (sb, st, ld) == (0, 0, 0), f"{label} spilled on sm_103a: {(sb, st, ld)}\n{res.stderr}"

    for it in ("i32", "i64"):
        for wdt in ("*fp32", "*bf16"):
            _audit(
                f"pool_{it}_{wdt}",
                akv_mod._asymkv_pool_rmsnorm_mxfp8_quant_kernel,
                {
                    "x_ptr": "*bf16", "rstd_ptr": "*fp32", "w_ptr": wdt,
                    "kv_row_ptr": "*fp8e4nv", "s_row_u8_ptr": "*u8",
                    "kv_col_t_ptr": "*fp8e4nv", "s_col_u8_ptr": "*u8",
                    "M_kv": it, "M_kv_pad": it, "D": it, "L_q": it, "L_kv": it,
                    "R_pre": it, "H": it, "W": it, "H_kv": it, "W_kv": it,
                    "num_r_tiles": it, "num_c_tiles": it,
                },
                {"FP8_MAX": 448.0, "DUAL_AXIS": True},
                nw=4,
            )
            for D_val, rpp in ((256, 16), (2048, 112), (4096, 112), (8192, 64)):
                bd = triton.next_power_of_2(D_val)
                nw_rb = 8 if bd >= 2048 else (4 if bd >= 512 else 2)
                _audit(
                    f"rbwd_{it}_{wdt}_D{D_val}",
                    akv_mod._asymkv_rmsnorm_bwd_kernel,
                    {
                        "x_ptr": "*bf16", "w_ptr": wdt, "rstd_ptr": "*fp32",
                        "dq_ptr": "*bf16", "dk_ptr": "*bf16", "dv_ptr": "*bf16",
                        "dx_ptr": "*bf16", "dw_part_ptr": "*fp32",
                        "M_q": it, "L_q": it, "L_kv": it, "R_pre": it,
                        "H": it, "W": it, "H_kv": it, "W_kv": it,
                    },
                    {"D": D_val, "ROWS_PER_PROG": rpp, "BLOCK_D": bd, "HAS_DQ": True, "HAS_DK": True, "HAS_DV": True},
                    nw=nw_rb,
                )
            for hd in (64, 128, 256, 512):
                bhd = max(16, triton.next_power_of_2(hd // 2))
                bl = 32 if bhd <= 64 else (16 if bhd <= 128 else 8)
                pw = 4 if bhd <= 64 else 8
                _audit(
                    f"pfwd_{it}_{wdt}_hd{hd}",
                    akv_mod._asymkv_fa3d_qkv_prep_fwd_kernel,
                    {
                        "q_in_ptr": "*bf16", "k_in_ptr": "*bf16", "v_in_ptr": "*bf16", "v0_ptr": "*bf16",
                        "qw_ptr": wdt, "kw_ptr": wdt, "v_logit_ptr": "*fp32",
                        "cos_q_ptr": "*fp32", "sin_q_ptr": "*fp32", "cos_k_ptr": "*fp32", "sin_k_ptr": "*fp32",
                        "q_out_ptr": "*bf16", "k_out_ptr": "*bf16", "v_out_ptr": "*bf16",
                        "rstd_q_ptr": "*fp32", "rstd_k_ptr": "*fp32",
                        "L_q": it, "L_kv": it, "n_prefix": it, "n_tiles_q": it,
                    },
                    {
                        "H_Q": 16, "H_KV": 16, "HALF_D": hd // 2, "eps": 1e-6,
                        "USE_Q_NORM": True, "USE_K_NORM": True, "USE_ROPE": True, "PROCESS_V": True,
                        "HAS_V0": True, "HAS_V_LAM": True, "OUT_BHLD": True,
                        "BLOCK_L": bl, "BLOCK_HD": bhd,
                    },
                    nw=pw,
                )
                _audit(
                    f"pbwd_{it}_{wdt}_hd{hd}",
                    akv_mod._asymkv_fa3d_qkv_prep_bwd_kernel,
                    {
                        "q_in_ptr": "*bf16", "k_in_ptr": "*bf16", "v_in_ptr": "*bf16", "v0_ptr": "*bf16",
                        "qw_ptr": wdt, "kw_ptr": wdt, "v_logit_ptr": "*fp32",
                        "rstd_q_ptr": "*fp32", "rstd_k_ptr": "*fp32",
                        "cos_q_ptr": "*fp32", "sin_q_ptr": "*fp32", "cos_k_ptr": "*fp32", "sin_k_ptr": "*fp32",
                        "dq_out_ptr": "*bf16", "dk_out_ptr": "*bf16", "dv_out_ptr": "*bf16",
                        "dq_in_ptr": "*bf16", "dk_in_ptr": "*bf16", "dv_in_ptr": "*bf16", "dv0_ptr": "*bf16",
                        "dqw_part_ptr": "*fp32", "dkw_part_ptr": "*fp32", "dvlam_part_ptr": "*fp32",
                        "sq_b": it, "sq_l": it, "sq_h": it,
                        "sk_b": it, "sk_l": it, "sk_h": it,
                        "sv_b": it, "sv_l": it, "sv_h": it,
                        "B": it, "L_q": it, "L_kv": it, "n_prefix": it,
                        "n_tiles_q": it, "n_tiles_kv": it, "n_tiles_q_tot": it, "total_tiles": it, "TILES_PER_PROG": it,
                    },
                    {
                        "H_Q": 16, "H_KV": 16, "HALF_D": hd // 2,
                        "USE_Q_NORM": True, "USE_K_NORM": True, "USE_ROPE": True, "PROCESS_V": True,
                        "HAS_V0": True, "HAS_V_LAM": True,
                        "BLOCK_L": bl, "BLOCK_HD": bhd,
                    },
                    nw=pw,
                )


class _UserContainer1615(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.module = nn.Linear(4, 4)  # `[P2-2]`: child submodule named `.module` must NOT cause root unwrap!
        self.blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, use_value_resid=True, drop_path=0.0)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None) -> torch.Tensor:
        return self.blk(x, v0_resid=v0)


class _ForeignAsymSub1615(FusedAsymKVFlashAttention3D):
    pass


def test_asymkv_1615_b2_4_5_7_s15_gc_salience_bounds_and_p2_cpu() -> None:
    """`#1615-B2-4,5,7` + `[P2-2,3]` CPU regression tests."""
    import pickle
    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15_mod
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa, unpatch_fa3d_fused_fp8_sdpa

    # 1. `#1615-B2-4a` + `[P2-2]`: S15 -> `patch_asymkv_fused_mxfp8(convert_plain_fa3d=True)` -> `gc.collect()` -> fwd+bwd!
    for unpatch_s15_first in (False, True):
        m = _UserContainer1615()
        assert patch_fa3d_fused_fp8_sdpa(m)["patched"] == 1
        s15_mod._mark_s15_ring_seeded(m.blk.mixer._s15_fp8_sdpa_amax_ring, 0xF)
        res_p = patch_asymkv_fused_mxfp8(m, convert_plain_fa3d=True, min_hw=24)
        assert res_p["converted_plain_fa3d"] == 1 and res_p["mixers_patched"] == 1 and res_p["blocks_patched"] == 1
        gc.collect()
        assert s15_mod._is_s15_ring_seeded(m.blk.mixer._s15_fp8_sdpa_amax_ring, 0xF)
        x = torch.randn(1, 2, 24, 24, 256, requires_grad=True)
        y = m(x)
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert torch.allclose(pickle.loads(pickle.dumps(m))(x.detach()), y.detach())
        assert torch.allclose(copy.deepcopy(m)(x.detach()), y.detach())

        if unpatch_s15_first:
            assert unpatch_fa3d_fused_fp8_sdpa(m)["restored"] == 1
            assert unpatch_asymkv_fused_mxfp8(m) == {"blocks_restored": 1, "mixers_restored": 1}
        else:
            assert unpatch_asymkv_fused_mxfp8(m) == {"blocks_restored": 1, "mixers_restored": 1}
            assert unpatch_fa3d_fused_fp8_sdpa(m)["restored"] == 1

    # Direct `FusedAsymKVFlashAttention3D.from_flash_attention_3d` on S15-patched `FlashAttention3D` + `gc.collect()`
    fa_direct = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(fa_direct)
    asym_direct = FusedAsymKVFlashAttention3D.from_flash_attention_3d(fa_direct)
    del fa_direct
    gc.collect()
    xd = torch.randn(1, 2, 24, 24, 256, requires_grad=True)
    asym_direct(xd).sum().backward()
    assert xd.grad is not None

    # 2. `#1615-B2-4b`: `salience_map` accepted on `FusedAsymKVFlashAttention3D` & `FusedAsymKVHybridBlock`!
    blk_nat = VOSHybridBlock(
        256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, asym_kv_topk_k=8, drop_path=0.0
    )
    sal = torch.randn(1, 2, 24, 24)
    xs = torch.randn(1, 2, 24, 24, 256)
    regs = torch.randn(1, 4, 256)
    y_nat, reg_nat = blk_nat(xs, registers=regs, salience_map=sal)
    blk_conv = copy.deepcopy(blk_nat)
    patch_asymkv_fused_mxfp8(blk_conv, convert_plain_fa3d=True, min_hw=24)
    y_conv, reg_conv = blk_conv(xs, registers=regs, salience_map=sal)
    assert torch.allclose(y_nat, y_conv, atol=1e-5) and torch.allclose(reg_nat, reg_conv, atol=1e-5)
    # Direct mixer forward with salience_map (both topk_k > 0 and topk_k == 0)
    assert blk_conv.mixer(xs, salience_map=sal).shape == xs.shape
    blk_conv.mixer.asym_kv_topk_k = 0
    assert blk_conv.mixer(xs, salience_map=sal).shape == xs.shape

    # 3. `#1615-B2-5a`: Foreign subclass of `FusedAsymKVFlashAttention3D` is NOT clobbered on unpatch + pickle/deepcopy roundtrip!
    fsub = _ForeignAsymSub1615(256, head_dim=128)
    fsub._asymkv_min_hw = 32  # type: ignore[attr-defined]
    patch_asymkv_fused_mxfp8(fsub, min_hw=16)
    assert fsub._asymkv_min_hw == 16
    unpatch_asymkv_fused_fp8_res = unpatch_asymkv_fused_mxfp8(fsub)
    assert unpatch_asymkv_fused_fp8_res["mixers_restored"] == 1
    assert type(fsub) is _ForeignAsymSub1615 and fsub._asymkv_min_hw == 32

    import pickle

    blk_pk_src = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    patch_asymkv_fused_mxfp8(blk_pk_src, convert_plain_fa3d=True, min_hw=24)
    for blk_clone in (copy.deepcopy(blk_pk_src), pickle.loads(pickle.dumps(blk_pk_src))):
        assert isinstance(blk_clone, FusedAsymKVHybridBlock) and isinstance(blk_clone.mixer, FusedAsymKVFlashAttention3D)
        assert blk_clone(xs).shape == xs.shape
        unpatch_asymkv_fused_mxfp8(blk_clone)
        assert type(blk_clone) is VOSHybridBlock and not hasattr(blk_clone.mixer, "_asymkv_min_hw")

    # 4. `[P2-3]` non-aliasing CPU custom ops + `#1615-B2-7b` broadcastable `v0_resid` & K/V shape/device checks!
    q = torch.randn(2, 12, 2, 64, requires_grad=True)
    k = torch.randn(2, 8, 2, 64, requires_grad=True)
    v = torch.randn(2, 8, 2, 64, requires_grad=True)
    qp, kp, vp = asymkv_fa3d_qkv_prep_v1(q, k, v, out_bhld=False)
    assert qp.untyped_storage().data_ptr() != q.untyped_storage().data_ptr()
    assert kp.untyped_storage().data_ptr() != k.untyped_storage().data_ptr()
    assert vp.untyped_storage().data_ptr() != v.untyped_storage().data_ptr()

    v0_b = torch.randn(2, 1, 2, 64, requires_grad=True)
    qp2, kp2, vp2 = asymkv_fa3d_qkv_prep_v1(q, k, v, v0_resid=v0_b, v_resid_lambda=0.25)
    (qp2.sum() + kp2.sum() + vp2.sum()).backward()
    assert v0_b.grad is not None and v0_b.grad.shape == (2, 1, 2, 64)

    for bad_k, bad_v in (
        (torch.randn(2, 8, 4, 64), v),      # mismatched H_KV between k and v
        (k, torch.randn(2, 9, 2, 64)),      # mismatched L_kv between k and v
        (torch.randn(3, 8, 2, 64), torch.randn(3, 8, 2, 64)),  # mismatched B vs q
    ):
        with pytest.raises(ValueError):
            asymkv_fa3d_qkv_prep_v1(q, bad_k, bad_v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_1615_gpu_s15_gc_salience_broadcast_v0_and_hd256() -> None:
    """GPU live verification of `#1615-B2-4a,4b,7b` + `hd=256` zero-spill prep parity."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15_mod
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa

    dev = torch.device("cuda")
    # 1. S15 -> AsymKV `convert_plain_fa3d=True` -> `gc.collect()` -> 2-step warm S15 FP8 SDPA on 512^2 T=8 (`8200 / 2824`)!
    blk = VOSHybridBlock(256, 512, "A", l_cache=(8, 32, 32), head_dim=128, drop_path=0.0).to(dev)
    patch_fa3d_fused_fp8_sdpa(blk)
    patch_asymkv_fused_mxfp8(blk, convert_plain_fa3d=True, min_hw=24)
    gc.collect()
    x_cat = torch.randn(1, 8 + 8 * 32 * 32, 256, device=dev, dtype=torch.bfloat16)
    for _ in range(2):
        blk.zero_grad(set_to_none=True)
        xi = x_cat.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yi = blk.forward_flat_registers(xi, grid_thw=(8, 32, 32), n_prefix_tokens=8)
        yi.float().mean().backward()
        assert torch.isfinite(yi).all() and torch.isfinite(xi.grad).all()
    if s15_mod.is_cudnn_fp8_sdpa_available(dev):
        assert blk.mixer._s15_fp8_sdpa_amax_ring[0, 5].item() > 0

    # 2. `salience_map` on GPU (`asym_kv_topk_k=8` and `0`)
    blk_sal = VOSHybridBlock(
        256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, asym_kv_topk_k=8, drop_path=0.0
    ).to(dev)
    patch_asymkv_fused_mxfp8(blk_sal, convert_plain_fa3d=True, min_hw=24)
    xs = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    sal = torch.randn(1, 2, 24, 24, device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys = blk_sal.mixer(xs, salience_map=sal)
    ys.float().mean().backward()
    assert torch.isfinite(ys).all() and xs.grad is not None and torch.isfinite(xs.grad).all()

    # 3. Broadcastable `v0_resid=[B, 1, H_KV, D]` + `D=256` (`hd=256`, `block_l=16, num_warps=8`) Triton parity!
    B, L_q, L_kv, H_KV, D = 2, 72, 40, 2, 256
    q = torch.randn(B, L_q, 4, D, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, L_kv, H_KV, D, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, L_kv, H_KV, D, device=dev, dtype=torch.float32, requires_grad=True)
    v0_b = torch.randn(B, 1, H_KV, D, device=dev, dtype=torch.float32, requires_grad=True)
    vl = torch.randn(H_KV, device=dev, dtype=torch.float32, requires_grad=True)
    qw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    qo, ko, vo = asymkv_fa3d_qkv_prep_v1(
        q, k, v, q_norm_w=qw, k_norm_w=kw, v0_resid=v0_b, v_resid_lambda=vl, out_bhld=True
    )
    (qo.sum() + ko.sum() + vo.sum()).backward()
    assert v0_b.grad is not None and v0_b.grad.shape == (B, 1, H_KV, D)

    qr, kr, vr, v0r, vlr = (t.detach().clone().requires_grad_(True) for t in (q, k, v, v0_b, vl))
    lam_r = torch.sigmoid(vlr).view(1, 1, H_KV, 1)
    vor = ((1.0 - lam_r) * vr + lam_r * v0r.expand_as(vr)).transpose(1, 2)
    vor.sum().backward()
    assert (v0_b.grad - v0r.grad).abs().max().item() < 1e-4
    assert (vl.grad - vlr.grad).abs().max().item() < 1e-4


class _StackedForeignAsymBlk1673(FusedAsymKVHybridBlock):
    pass


class _StackedForeignAsymMix1673(FusedAsymKVFlashAttention3D):
    pass


def test_asymkv_1673_t0_prefix_mixed_residual_hooks_cpu_autocast_and_ooo_unpatch_cpu() -> None:
    """`#1673-2b,2c` / `#1672-4c,5a,5c,6c,6d`: `T==0` prefix grads, CPU FP16 autocast (`65536.0`), mixed `(bf16, fp32)`
    residual/`grad_x_sum` precision, global hooks, and out-of-order unpatch preflight."""
    from torch.nn.modules.module import register_module_forward_hook, register_module_full_backward_hook

    # 1. `T == 0, n_prefix_tokens = 4` (`#1672-4c`) + CPU FP16 autocast with `65536.0` BF16 weights (`#1672-5c`)!
    B, T, H, W, R, D = 2, 0, 8, 8, 4, 64
    x_t0 = torch.randn(B, R, D, dtype=torch.float32, requires_grad=True)
    nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
    wq = torch.full((D, D), 65536.0, dtype=torch.bfloat16, requires_grad=True)
    wk = torch.randn(D, D, dtype=torch.bfloat16, requires_grad=True)
    wv = torch.randn(D, D, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        q_t0, k_t0, v_t0, hk, wk_sp = fused_rmsnorm_asymkv_qkv_mxfp8(
            x_t0, nw, wq, wk, wv, thw=(T, H, W), n_prefix_tokens=R
        )
    assert q_t0.shape == (B, R, D) and k_t0.shape == (B, R, D) and v_t0.shape == (B, R, D)
    (q_t0.float().mean() * 1e-4 + k_t0.float().sum() + v_t0.float().sum()).backward()
    assert x_t0.grad is not None and torch.isfinite(x_t0.grad).all() and float(x_t0.grad.abs().max()) > 0.0
    assert nw.grad is not None and torch.isfinite(nw.grad).all() and float(nw.grad.abs().max()) > 0.0

    # 2. Mixed `(bf16(1.0), fp32(2^-10))` residual & `grad_x_sum` precision in `FusedAsymKVHybridBlock._run_norm2_mlp`!
    blk = VOSHybridBlock(64, 128, "A", l_cache=(2, 8, 8), head_dim=32, drop_path=0.0).to(torch.bfloat16)
    patch_asymkv_fused_mxfp8(blk, convert_plain_fa3d=True, min_hw=8)
    with torch.no_grad():
        blk.mlp.w2.weight.zero_()  # isolate pure residual `x_sum = x_res + mix_out`!
    x_res = torch.ones(1, 2, 8, 8, 64, dtype=torch.bfloat16, requires_grad=True)
    mix_out = torch.full((1, 2, 8, 8, 64), 2.0**-10, dtype=torch.float32, requires_grad=True)
    out_m = blk._run_norm2_mlp(x_res, mix_out)
    assert out_m.dtype == torch.float32
    assert torch.allclose(out_m, torch.full_like(out_m, 1.0 + 2.0**-10))
    g_up = torch.full_like(out_m, 1.0 + 2.0**-10)
    (out_m * g_up).sum().backward()
    assert mix_out.grad is not None and torch.allclose(mix_out.grad, g_up)

    # 3. Global forward/backward hooks honored (`#1672-6c`) + int/bool dtype validation!
    gf_cnt, gb_cnt = [0], [0]
    hf = register_module_forward_hook(lambda *_a: gf_cnt.__setitem__(0, gf_cnt[0] + 1))
    hb = register_module_full_backward_hook(lambda *_a: gb_cnt.__setitem__(0, gb_cnt[0] + 1))
    try:
        xh = torch.randn(1, 2, 8, 8, 64, dtype=torch.bfloat16, requires_grad=True)
        blk(xh).float().sum().backward()
        assert gf_cnt[0] > 0 and gb_cnt[0] > 0
    finally:
        hf.remove()
        hb.remove()

    for bad_t in (torch.zeros(1, 4, 2, 64, dtype=torch.int64), torch.zeros(1, 4, 2, 64, dtype=torch.bool)):
        with pytest.raises(ValueError):
            asymkv_fa3d_qkv_prep_v1(bad_t, bad_t, bad_t)

    # 4. Out-of-order unpatch preflight (`#1672-6d`) when a foreign subclass sits on top of patched AsymKV!
    blk_o = VOSHybridBlock(64, 128, "A", l_cache=(2, 8, 8), head_dim=32, drop_path=0.0)
    patch_asymkv_fused_mxfp8(blk_o, convert_plain_fa3d=True, min_hw=8)
    assert type(blk_o) is FusedAsymKVHybridBlock and type(blk_o.mixer) is FusedAsymKVFlashAttention3D
    blk_o.__class__ = _StackedForeignAsymBlk1673
    blk_o.mixer.__class__ = _StackedForeignAsymMix1673
    # Out-of-order unpatch BEFORE foreign subclass unpatches -> preserves `_orig_asym_*` & managed attrs!
    res_ooo = unpatch_asymkv_fused_mxfp8(blk_o)
    assert res_ooo == {"blocks_restored": 0, "mixers_restored": 0}
    assert hasattr(blk_o, "_orig_asym_hybrid_blk_cls") and hasattr(blk_o.mixer, "_asymkv_min_hw")
    assert blk_o(torch.randn(1, 2, 8, 8, 64)).shape == (1, 2, 8, 8, 64)
    # Foreign unpatch -> second `unpatch_asymkv_fused_mxfp8` cleanly restores original classes!
    blk_o.__class__ = FusedAsymKVHybridBlock
    blk_o.mixer.__class__ = FusedAsymKVFlashAttention3D
    res_fin = unpatch_asymkv_fused_mxfp8(blk_o)
    assert res_fin == {"blocks_restored": 1, "mixers_restored": 1}
    assert type(blk_o) is VOSHybridBlock and not hasattr(blk_o.mixer, "_asymkv_min_hw")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_1673_gpu_t0_prefix_mixed_residual_hooks_and_cudagraph() -> None:
    """`#1673-2b,2c` GPU live verification: `T==0` Triton pool+bwd, mixed `(fp32, bf16)` residual under autocast,
    global/custom-forward hooks, and direct `torch.cuda.CUDAGraph()` capture/replay."""
    from torch.nn.modules.module import register_module_forward_hook

    dev = torch.device("cuda")
    # 1. `T == 0, n_prefix_tokens = 8` live on GB300 Triton kernels (`_asymkv_pool_rmsnorm_mxfp8_quant_kernel` + bwd)!
    B, T, H, W, R, D = 2, 0, 24, 24, 8, 256
    xg = torch.randn(B, R, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    wq = torch.randn(D, D, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.05
    wk = torch.randn(D, D, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.05
    wv = torch.randn(D, D, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.05
    qg, kg, vg, _, _ = fused_rmsnorm_asymkv_qkv_mxfp8(xg, nw, wq, wk, wv, thw=(T, H, W), n_prefix_tokens=R)
    assert qg.shape == (B, R, D) and kg.shape == (B, R, D) and vg.shape == (B, R, D)
    (qg.float().sum() + kg.float().sum() + vg.float().sum()).backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all() and float(xg.grad.abs().max()) > 0.0

    # 2. Mixed `(fp32(1.0 + 2^-10), bf16)` residual precision on CUDA even under `autocast("cuda", dtype=bfloat16)`!
    blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0).to(dev)
    patch_asymkv_fused_mxfp8(blk, convert_plain_fa3d=True, min_hw=24)
    with torch.no_grad():
        blk.mlp.w2.weight.zero_()
    xr = torch.full((1, 2, 24, 24, 256), 1.0 + 2.0**-10, device=dev, dtype=torch.float32, requires_grad=True)
    mr = torch.zeros((1, 2, 24, 24, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = blk._run_norm2_mlp(xr, mr)
    assert yr.dtype == torch.float32
    assert torch.allclose(yr, torch.full_like(yr, 1.0 + 2.0**-10))

    # 3. Global forward hook disables fused bypass so `norm1`, `wq`, `norm2`, `w1` hooks all fire on GPU!
    seen_mods: set[int] = set()
    h_glob = register_module_forward_hook(lambda m, _i, _o: seen_mods.add(id(m)))
    try:
        xh = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            blk(xh).float().mean().backward()
        for expected_sub in (blk.norm1, blk.mixer.wq, blk.norm2, blk.mlp.w1):
            assert id(expected_sub) in seen_mods
    finally:
        h_glob.remove()

    # 4. Direct `torch.cuda.CUDAGraph()` fwd+bwd capture & replay on `FusedAsymKVHybridBlock`!
    blk_cg = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0).to(dev, torch.bfloat16)
    patch_asymkv_fused_mxfp8(blk_cg, convert_plain_fa3d=True, min_hw=24)
    sx = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            blk_cg.zero_grad(set_to_none=True)
            sx.grad = None
            wy = blk_cg(sx)
            wy.float().mean().backward()
            del wy
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    blk_cg.zero_grad(set_to_none=True)
    sx.grad = None
    with torch.cuda.graph(cg, stream=cap_stream):
        sy = blk_cg(sx)
        sy.float().mean().backward()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(sy).all() and sx.grad is not None and torch.isfinite(sx.grad).all()

    # 5. `#1704-2` + `#1712-4,6`: FP32 fwd -> `autocast("cuda", dtype=torch.float16)` bwd preserves `80000.0` without FP16 Inf/NaN,
    #    `_contig_16b` resolves `t.t()._neg_view()` contiguity, and unhashable `nn.Module` (`__hash__ = None`) patches cleanly!
    from gb300_speedup_lab.fp8_trunk import asymkv_fused_mxfp8 as akv_mod

    neg_t = torch.arange(1, 17, device=dev, dtype=torch.float32).view(4, 4).t()._neg_view()
    c_neg = akv_mod._contig_16b(neg_t)
    assert c_neg.is_contiguous() and (not c_neg.is_neg()) and torch.equal(c_neg, -torch.arange(1, 17, device=dev, dtype=torch.float32).view(4, 4).t())

    q_big32 = torch.full((1, 8, 2, 64), 80000.0, device=dev, dtype=torch.float32, requires_grad=True)
    k_big32 = torch.full((1, 8, 2, 64), 80000.0, device=dev, dtype=torch.float32, requires_grad=True)
    v_big32 = torch.ones((1, 8, 2, 64), device=dev, dtype=torch.float32, requires_grad=True)
    qw32 = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    qp32, kp32, vp32 = asymkv_fa3d_qkv_prep_v1(q_big32, k_big32, v_big32, q_norm_w=qw32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        (qp32.sum() + kp32.sum() + vp32.sum()).backward()
    assert q_big32.grad is not None and torch.isfinite(q_big32.grad).all()

    class _UnhashableAsymWrap(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self) -> None:
            super().__init__()
            self.blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)

    uaw = _UnhashableAsymWrap()
    assert patch_asymkv_fused_mxfp8(uaw, convert_plain_fa3d=True, min_hw=24)["blocks_patched"] == 1
    assert unpatch_asymkv_fused_mxfp8(uaw)["blocks_restored"] == 1

    # 6. `#1733-5`: GPU `_neg_view()` `dq_out/dk_out/dv_out` into `_asymkv_fa3d_qkv_prep_bwd_v1` flips sign accurately!
    q_b = torch.randn(1, 16, 2, 64, device=dev, dtype=torch.bfloat16)
    k_b = torch.randn(1, 8, 2, 64, device=dev, dtype=torch.bfloat16)
    v_b = torch.randn(1, 8, 2, 64, device=dev, dtype=torch.bfloat16)
    qw_b = torch.ones(64, device=dev, dtype=torch.float32)
    kw_b = torch.ones(64, device=dev, dtype=torch.float32)
    _, _, _, rq_b, rk_b = akv_mod._asymkv_fa3d_qkv_prep_fwd_v1(
        q_b, k_b, v_b, q_b.new_empty(0), qw_b, kw_b, qw_b.new_empty(0),
        qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0),
        1e-6, 0, True, True, False, True, False, False, False,
    )
    dqo_p = torch.randn_like(q_b)
    dko_p = torch.randn_like(k_b)
    dvo_p = torch.randn_like(v_b)
    dq_pos, dk_pos, dv_pos, *_ = akv_mod._asymkv_fa3d_qkv_prep_bwd_v1(
        q_b, k_b, v_b, q_b.new_empty(0), qw_b, kw_b, qw_b.new_empty(0), rq_b, rk_b,
        qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0),
        dqo_p, dko_p, dvo_p, 0, True, True, False, True, False, False,
    )
    dq_neg, dk_neg, dv_neg, *_ = akv_mod._asymkv_fa3d_qkv_prep_bwd_v1(
        q_b, k_b, v_b, q_b.new_empty(0), qw_b, kw_b, qw_b.new_empty(0), rq_b, rk_b,
        qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0), qw_b.new_empty(0),
        dqo_p._neg_view(), dko_p._neg_view(), dvo_p._neg_view(), 0, True, True, False, True, False, False,
    )
    assert torch.allclose(dq_neg.float(), -dq_pos.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(dk_neg.float(), -dk_pos.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(dv_neg.float(), -dv_pos.float(), atol=1e-2, rtol=1e-2)


def test_asymkv_strided_and_neg_view_cpu_rmsnorm_bwd() -> None:
    """`#1733-3,5`: Transposed / `_neg_view()` `dq/dk/dv` on CPU `_asymkv_rmsnorm_bwd_v1` fallback."""
    from gb300_speedup_lab.fp8_trunk import asymkv_fused_mxfp8 as akv_mod

    B, T, H, W, R, D = 1, 2, 2, 2, 2, 32
    L_q = R + T * H * W
    L_kv = R + H * W + (T - 1) * 1 * 1
    x = torch.randn(B * L_q, D)
    w = torch.randn(D)
    rstd = torch.rsqrt(x.square().mean(dim=-1) + 1e-6)
    dq_c = torch.randn(B * L_q, D)
    dk_c = torch.randn(B * L_kv, D)
    dv_c = torch.randn(B * L_kv, D)
    dx_ref, dw_ref = akv_mod._asymkv_rmsnorm_bwd_v1(x, w, rstd, dq_c, dk_c, dv_c, B, T, H, W, R, True, True, True)
    dq_st = (-dq_c).t().contiguous().t()._neg_view()
    dk_st = (-dk_c).t().contiguous().t()._neg_view()
    dv_st = (-dv_c).t().contiguous().t()._neg_view()
    assert not dq_st.is_contiguous() and dq_st.is_neg()
    dx_st, dw_st = akv_mod._asymkv_rmsnorm_bwd_v1(x, w, rstd, dq_st, dk_st, dv_st, B, T, H, W, R, True, True, True)
    assert torch.allclose(dx_st, dx_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dw_st, dw_ref, atol=1e-6, rtol=1e-6)


class _CustomVOSBlkV5(VOSHybridBlock):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._custom_called = False

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:  # type: ignore[override]
        self._custom_called = True
        return super().forward(x, **kwargs)  # type: ignore[arg-type]


from second_opt.vos.attention_3d import FlashAttention3D


class _CustomFA3DV5(FlashAttention3D):
    pass


class _CustomAsymFA3DV5(AsymKVFlashAttention3D):
    pass


def test_asymkv_v5_subclass_guards_convert_restore_salience_and_bwd_autocast_cpu() -> None:
    """`#1798-3,4` + `#1801-3,4a,4b` + `#1790-2c`: Subclass/instance `forward` preservation, `convert_plain_fa3d=True`
    full restoration across all S15 orders, `salience_map` delivery with `registers`, & `FakeTensor` bwd autocast."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import checkpoint
    from gb300_speedup_lab.fp8_trunk import asymkv_fused_mxfp8 as akv_mod
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa, unpatch_fa3d_fused_fp8_sdpa

    # 1. `#1798-4`: Foreign `VOSHybridBlock` / `FlashAttention3D` / `AsymKVFlashAttention3D` subclasses & instance `forward`!
    cb = _CustomVOSBlkV5(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    res_cb = patch_asymkv_fused_mxfp8(cb, convert_plain_fa3d=True, min_hw=24)
    assert type(cb) is _CustomVOSBlkV5 and res_cb["blocks_patched"] == 0
    _ = cb(torch.randn(1, 2, 24, 24, 256))
    assert cb._custom_called is True

    blk_cf = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    blk_cf.mixer = _CustomFA3DV5(256, head_dim=128)
    assert patch_asymkv_fused_mxfp8(blk_cf, convert_plain_fa3d=True)["converted_plain_fa3d"] == 0
    assert type(blk_cf.mixer) is _CustomFA3DV5 and type(blk_cf) is VOSHybridBlock

    blk_ca = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    blk_ca.mixer = _CustomAsymFA3DV5.from_flash_attention_3d(blk_ca.mixer)
    assert patch_asymkv_fused_mxfp8(blk_ca)["mixers_patched"] == 0
    assert type(blk_ca.mixer) is _CustomAsymFA3DV5 and type(blk_ca) is VOSHybridBlock

    blk_if = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    blk_if.forward = lambda x, **kw: x * 2.0  # type: ignore[method-assign]
    assert patch_asymkv_fused_mxfp8(blk_if, convert_plain_fa3d=True)["blocks_patched"] == 0
    assert type(blk_if) is VOSHybridBlock

    # 2. `#1801-4b`: `convert_plain_fa3d=True` restores exact `FlashAttention3D` across ALL patch/unpatch orders!
    for s15_before in (False, True):
        for unpatch_s15_first in (False, True):
            blk_r = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
            orig_mixer = blk_r.mixer
            assert type(orig_mixer) is FlashAttention3D
            if s15_before:
                assert patch_fa3d_fused_fp8_sdpa(blk_r)["patched"] == 1
                patch_asymkv_fused_mxfp8(blk_r, convert_plain_fa3d=True, min_hw=24)
            else:
                patch_asymkv_fused_mxfp8(blk_r, convert_plain_fa3d=True, min_hw=24)
                assert patch_fa3d_fused_fp8_sdpa(blk_r)["patched"] == 1
            assert type(blk_r.mixer) is FusedAsymKVFlashAttention3D
            if unpatch_s15_first:
                assert unpatch_fa3d_fused_fp8_sdpa(blk_r)["restored"] == 1
                assert unpatch_asymkv_fused_mxfp8(blk_r) == {"blocks_restored": 1, "mixers_restored": 1}
            else:
                assert unpatch_asymkv_fused_mxfp8(blk_r) == {"blocks_restored": 1, "mixers_restored": 1}
                assert unpatch_fa3d_fused_fp8_sdpa(blk_r)["restored"] == 1
            assert blk_r.mixer is orig_mixer and type(blk_r.mixer) is FlashAttention3D
            assert not getattr(blk_r.mixer, "_s15_generic_patched", False)

    # Leaf unpatch (`unpatch_asymkv_fused_mxfp8(blk.mixer)`) also restores parent child via `_AsymWeakParentRef`!
    blk_leaf = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0)
    patch_asymkv_fused_mxfp8(blk_leaf, convert_plain_fa3d=True, min_hw=24)
    unpatch_asymkv_fused_mxfp8(blk_leaf.mixer)
    assert type(blk_leaf.mixer) is FlashAttention3D

    # 3. `#1801-3`: `FusedAsymKVHybridBlock` delivers `salience_map` when `registers` provided AND stays fused when `topk_k == 0`!
    blk_sal = VOSHybridBlock(
        256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, asym_kv_topk_k=4, drop_path=0.0
    )
    patch_asymkv_fused_mxfp8(blk_sal, convert_plain_fa3d=True, min_hw=24)
    topk_calls: list[int] = []
    orig_topk = blk_sal.mixer.build_asym_kv_topk

    def _spy_topk(*a: object, **kw: object) -> object:
        topk_calls.append(1)
        return orig_topk(*a, **kw)  # type: ignore[arg-type]

    blk_sal.mixer.build_asym_kv_topk = _spy_topk  # type: ignore[method-assign]
    xs = torch.randn(1, 2, 24, 24, 256)
    regs = torch.randn(1, 4, 256)
    smap = torch.randn(1, 2, 24, 24)
    _ = blk_sal(xs, registers=regs, salience_map=smap)
    assert len(topk_calls) == 1, f"Expected build_asym_kv_topk to run with registers+salience_map, got {len(topk_calls)}"
    # At `16x16 < min_hw=24`, `salience_map` with `topk_k=4` must NOT raise `TypeError` on `FusedPrepFlashAttention3D`!
    xs16 = torch.randn(1, 2, 16, 16, 256)
    smap16 = torch.randn(1, 2, 16, 16)
    y16, r16 = blk_sal(xs16, registers=regs, salience_map=smap16)
    assert y16.shape == xs16.shape and r16.shape == regs.shape

    # When `asym_kv_topk_k == 0`, `salience_map` must NOT bail out of `_run_asym_fa3d_mixer`!
    blk_sal.mixer.asym_kv_topk_k = 0
    asym_mixer_calls: list[int] = []
    orig_run_asym = blk_sal._run_asym_fa3d_mixer

    def _spy_run_asym(*a: object, **kw: object) -> object:
        asym_mixer_calls.append(1)
        return orig_run_asym(*a, **kw)  # type: ignore[arg-type]

    blk_sal._run_asym_fa3d_mixer = _spy_run_asym  # type: ignore[method-assign]
    _ = blk_sal(xs, registers=regs, salience_map=smap)
    assert len(asym_mixer_calls) == 1

    # 4. `#1798-3` CPU + `#1790-2c`: `_neg_view` weights/grads & reentrant checkpoint with non-contiguous Parameter!
    x_cpu = torch.randn(1, 10, 64, requires_grad=True)
    nw_cpu = torch.ones(64, requires_grad=True)
    wq_t = nn.Parameter(torch.randn(64, 64).t())
    wk_t = nn.Parameter(torch.randn(64, 64).t())
    wv_t = nn.Parameter(torch.randn(64, 64).t())
    assert not wq_t.is_contiguous()
    q_ck, k_ck, v_ck, _, _ = checkpoint(
        lambda x_: fused_rmsnorm_asymkv_qkv_mxfp8(x_, nw_cpu, wq_t._neg_view(), wk_t._neg_view(), wv_t._neg_view(), thw=(2, 2, 2), n_prefix_tokens=2),
        x_cpu,
        use_reentrant=True,
    )
    (q_ck.sum() + k_ck.sum() + v_ck.sum()).backward()
    assert wq_t.grad is not None and wk_t.grad is not None and wv_t.grad is not None

    # 5. `#1801-4a`: Backward `AutocastCUDA` FakeTensor check preserves FP32 `x` / `q_in` without downcasting!
    if torch.cuda.is_available():
        with FakeTensorMode():
            dev_fk = torch.device("cuda", 0)
            x_fk = torch.full((10, 64), 80000.0, device=dev_fk, dtype=torch.float32)
            w_fk = torch.ones((64,), device=dev_fk, dtype=torch.float32)
            r_fk = torch.ones((10,), device=dev_fk, dtype=torch.float32)
            dq_fk = torch.ones((10, 64), device=dev_fk, dtype=torch.bfloat16)
            dk_fk = torch.ones((7, 64), device=dev_fk, dtype=torch.bfloat16)
            q4_fk = torch.full((1, 10, 2, 64), 80000.0, device=dev_fk, dtype=torch.float32)
            k4_fk = torch.full((1, 7, 2, 64), 80000.0, device=dev_fk, dtype=torch.float32)
            ef_fk = torch.empty((0,), device=dev_fk, dtype=torch.float32)
            rq4_fk = torch.ones((10, 2), device=dev_fk, dtype=torch.float32)
            rk4_fk = torch.ones((7, 2), device=dev_fk, dtype=torch.float32)
            dq4_fk = torch.ones((1, 10, 2, 64), device=dev_fk, dtype=torch.bfloat16)
            dk4_fk = torch.ones((1, 7, 2, 64), device=dev_fk, dtype=torch.bfloat16)
            for ac_dt in (torch.float16, torch.bfloat16):
                with torch.amp.autocast("cuda", dtype=ac_dt):
                    dx_fk, _ = akv_mod._asymkv_rmsnorm_bwd_v1(
                        x_fk, w_fk, r_fk, dq_fk, dk_fk, dk_fk, 1, 2, 2, 2, 2, True, True, True
                    )
                    dqp_fk, *_ = akv_mod._asymkv_fa3d_qkv_prep_bwd_v1(
                        q4_fk, k4_fk, k4_fk, ef_fk, w_fk, w_fk, ef_fk, rq4_fk, rk4_fk,
                        ef_fk, ef_fk, ef_fk, ef_fk, dq4_fk, dk4_fk, dk4_fk, 2, True, True, False, True, False, False,
                    )
                assert dx_fk.dtype == torch.float32 and dqp_fk.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_v5_gpu_neg_view_mxfp8_salience_reentrant_and_bwd_autocast() -> None:
    """`#1798-3` + `#1801-3,4a` + `#1790-2c`: Live GB300 GPU verification of `_neg_view()` into `quantize_mxfp8_swizzled`,
    `FusedAsymKVHybridBlock` `registers + salience_map`, reentrant non-contiguous Parameter ckpt, & FP16 autocast bwd."""
    from torch.utils.checkpoint import checkpoint
    from gb300_speedup_lab.fp8_trunk import asymkv_fused_mxfp8 as akv_mod
    from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2

    dev = torch.device("cuda")
    torch.manual_seed(0)

    # 1. `#1798-3`: Contiguous `_neg_view()` weights & upstream grads into `fused_rmsnorm_asymkv_qkv_mxfp8` on CUDA!
    B, T, H, W, R, D = 1, 2, 8, 8, 8, 128
    L_q = R + T * H * W
    x0 = torch.randn(B, L_q, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.ones(D, device=dev, dtype=torch.float32)
    wq0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.1
    wk0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.1
    wv0 = torch.randn(D, D, device=dev, dtype=torch.bfloat16) * 0.1

    x_ref = (-x0).detach().clone().requires_grad_(True)
    wq_ref = (-wq0).detach().clone().requires_grad_(True)
    wk_ref = (-wk0).detach().clone().requires_grad_(True)
    wv_ref = (-wv0).detach().clone().requires_grad_(True)
    q_r, k_r, v_r, _, _ = fused_rmsnorm_asymkv_qkv_mxfp8(
        x_ref, nw0, wq_ref, wk_ref, wv_ref, thw=(T, H, W), n_prefix_tokens=R
    )
    gq = torch.randn_like(q_r)
    gk = torch.randn_like(k_r)
    gv = torch.randn_like(v_r)
    torch.autograd.backward((q_r, k_r, v_r), (-gq.contiguous(), -gk.contiguous(), -gv.contiguous()))

    x_nv = x0.detach().clone().requires_grad_(True)
    wq_nv = wq0.detach().clone().requires_grad_(True)
    wk_nv = wk0.detach().clone().requires_grad_(True)
    wv_nv = wv0.detach().clone().requires_grad_(True)
    q_n, k_n, v_n, _, _ = fused_rmsnorm_asymkv_qkv_mxfp8(
        x_nv._neg_view(), nw0, wq_nv._neg_view(), wk_nv._neg_view(), wv_nv._neg_view(), thw=(T, H, W), n_prefix_tokens=R
    )
    assert torch.equal(q_n, q_r) and torch.equal(k_n, k_r) and torch.equal(v_n, v_r)
    torch.autograd.backward((q_n, k_n, v_n), (gq._neg_view(), gk._neg_view(), gv._neg_view()))
    assert x_nv.grad is not None and x_ref.grad is not None and torch.allclose(x_nv.grad, -x_ref.grad, atol=1e-3, rtol=1e-3)
    assert wq_nv.grad is not None and wq_ref.grad is not None and torch.allclose(wq_nv.grad, -wq_ref.grad, atol=1e-3, rtol=1e-3)
    assert wk_nv.grad is not None and wk_ref.grad is not None and torch.allclose(wk_nv.grad, -wk_ref.grad, atol=1e-3, rtol=1e-3)
    assert wv_nv.grad is not None and wv_ref.grad is not None and torch.allclose(wv_nv.grad, -wv_ref.grad, atol=1e-3, rtol=1e-3)

    # Also test `_neg_view()` into `FusedAsymKVHybridBlock._run_norm2_mlp` (`can_full=True`)!
    blk_nv = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, drop_path=0.0).to(dev, torch.bfloat16)
    patch_vos_mlp_fused_relu2(blk_nv)
    patch_asymkv_fused_mxfp8(blk_nv, convert_plain_fa3d=True, min_hw=24)
    xr_b = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16)
    mr_b = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16)
    y_pos = blk_nv._run_norm2_mlp(-xr_b, -mr_b)
    y_neg = blk_nv._run_norm2_mlp(xr_b._neg_view(), mr_b._neg_view())
    assert torch.equal(y_neg, y_pos)

    # 2. `#1801-3` + `#1790-2c`: GPU `registers + salience_map` (`topk_k=4`, `topk_k=0`, `16x16`) & reentrant transposed Param!
    blk_gs = VOSHybridBlock(
        256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, asym_kv_topk_k=4, drop_path=0.0
    ).to(dev, torch.bfloat16)
    blk_gs_ref = copy.deepcopy(blk_gs)
    patch_asymkv_fused_mxfp8(blk_gs, convert_plain_fa3d=True, min_hw=24)
    xs_g = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16)
    rg_g = torch.randn(1, 4, 256, device=dev, dtype=torch.bfloat16)
    sm_g = torch.randn(1, 2, 24, 24, device=dev, dtype=torch.float32)
    y_gs, r_gs = blk_gs(xs_g, registers=rg_g, salience_map=sm_g)
    y_rf, r_rf = blk_gs_ref(xs_g, registers=rg_g, salience_map=sm_g)
    assert F.cosine_similarity(y_gs.flatten().float(), y_rf.flatten().float(), dim=0).item() > 0.998
    assert F.cosine_similarity(r_gs.flatten().float(), r_rf.flatten().float(), dim=0).item() > 0.998
    y16_g, _ = blk_gs(torch.randn(1, 2, 16, 16, 256, device=dev, dtype=torch.bfloat16), registers=rg_g, salience_map=torch.randn(1, 2, 16, 16, device=dev))
    assert torch.isfinite(y16_g).all()

    wq_tp = nn.Parameter(torch.randn(D, D, device=dev, dtype=torch.bfloat16).t())
    wk_tp = nn.Parameter(torch.randn(D, D, device=dev, dtype=torch.bfloat16).t())
    wv_tp = nn.Parameter(torch.randn(D, D, device=dev, dtype=torch.bfloat16).t())
    x_tp = torch.randn(B, L_q, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    q_tp, k_tp, v_tp, _, _ = checkpoint(
        lambda x_: fused_rmsnorm_asymkv_qkv_mxfp8(x_, nw0, wq_tp, wk_tp, wv_tp, thw=(T, H, W), n_prefix_tokens=R),
        x_tp,
        use_reentrant=True,
    )
    (q_tp.float().sum() + k_tp.float().sum() + v_tp.float().sum()).backward()
    assert wq_tp.grad is not None and torch.isfinite(wq_tp.grad).all()

    # 3. `#1801-4a`: Live GPU FP32 `80000.0` into `_asymkv_rmsnorm_bwd_v1` & `_asymkv_fa3d_qkv_prep_bwd_v1` under FP16 autocast!
    x_big = torch.full((10, 64), 80000.0, device=dev, dtype=torch.float32)
    w_big = torch.ones((64,), device=dev, dtype=torch.float32)
    r_big = torch.full((10,), 1.0 / 80000.0, device=dev, dtype=torch.float32)
    dq_big = torch.ones((10, 64), device=dev, dtype=torch.bfloat16)
    dk_big = torch.ones((7, 64), device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        dx_big, dw_big = akv_mod._asymkv_rmsnorm_bwd_v1(
            x_big, w_big, r_big, dq_big, dk_big, dk_big, 1, 2, 2, 2, 2, True, True, True
        )
    assert dx_big.dtype == torch.float32 and torch.isfinite(dx_big).all() and torch.isfinite(dw_big).all()


def test_asymkv_v6_inplace_convert_plain_lifecycle_and_pending_entrypoints_cpu() -> None:
    """`#1838-3a,b` + `#1839-2a,b,c` + `#1839-3`: CPU verification of in-place `convert_plain_fa3d=True` lifecycle
    (`eval() -> unpatch`, shared `m1 is m2`, `DataParallel` replica `10x` weight isolation, `convert_to_fp8_linear`,
    `load_state_dict(assign=True)`) AND `FusedAsymKVHybridBlock.forward_{flat_registers,5d}_pending`."""
    from second_opt.vos.fp8_linear import convert_to_fp8_linear

    # 1. `#1838-3a`: `patch(convert=True) -> blk.eval() -> unpatch(blk)` preserves `blk.mixer.training == False`!
    blk_ev = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    sd_keys_before = set(blk_ev.state_dict().keys())
    patch_asymkv_fused_mxfp8(blk_ev, convert_plain_fa3d=True, pool_mode="dwconv", min_hw=8)
    assert isinstance(blk_ev.mixer, FusedAsymKVFlashAttention3D)
    blk_ev.eval()
    unpatch_asymkv_fused_mxfp8(blk_ev)
    assert type(blk_ev.mixer) is FlashAttention3D
    assert blk_ev.training is False and blk_ev.mixer.training is False
    assert "dw_pool" not in blk_ev.mixer._modules
    assert set(blk_ev.state_dict().keys()) == sd_keys_before

    # 2. `#1838-3b`: Shared `FlashAttention3D` submodule `net.m1 is net.m2` stays shared before, during, & after unpatch!
    class _SharedMixNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            fa = FlashAttention3D(128, head_dim=128)
            self.m1 = fa
            self.m2 = fa

    snet = _SharedMixNet()
    p_sh = patch_asymkv_fused_mxfp8(snet, convert_plain_fa3d=True, min_hw=8)
    assert p_sh["converted_plain_fa3d"] == 1 and p_sh["mixers_patched"] == 1
    assert snet.m1 is snet.m2 and type(snet.m1) is FusedAsymKVFlashAttention3D
    u_sh = unpatch_asymkv_fused_mxfp8(snet)
    assert u_sh["mixers_restored"] == 1
    assert snet.m1 is snet.m2 and type(snet.m1) is FlashAttention3D

    # 3. `#1839-2a`: `DataParallel` `_replicate_for_data_parallel()` + `10x` replica weights -> `unpatch(rep_blk)`!
    blk_dp = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    with torch.no_grad():
        blk_dp.mixer.wq.weight.fill_(1.0)
    patch_asymkv_fused_mxfp8(blk_dp, convert_plain_fa3d=True, min_hw=8)
    rep_blk = copy.deepcopy(blk_dp)
    rep_shallow = blk_dp._replicate_for_data_parallel()
    rep_shallow.mixer = blk_dp.mixer._replicate_for_data_parallel()
    rep_shallow.mixer.wq = blk_dp.mixer.wq._replicate_for_data_parallel()
    rep_shallow.mixer.wq._parameters["weight"] = nn.Parameter(blk_dp.mixer.wq.weight.detach() * 10.0)
    unpatch_asymkv_fused_mxfp8(rep_shallow)
    assert type(rep_shallow.mixer) is FlashAttention3D
    assert rep_shallow.mixer.wq.weight is not blk_dp.mixer.wq.weight
    assert float(rep_shallow.mixer.wq.weight[0, 0].item()) == 10.0
    assert float(blk_dp.mixer.wq.weight[0, 0].item()) == 1.0
    _ = rep_blk

    # 4. `#1839-2b,c`: `convert_to_fp8_linear` & `load_state_dict(..., assign=True)` while patched survive `unpatch`!
    blk_mut = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    patch_asymkv_fused_mxfp8(blk_mut, convert_plain_fa3d=True, min_hw=8)
    convert_to_fp8_linear(blk_mut, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1)
    sd7 = {k: torch.full_like(v, 7.0) for k, v in blk_mut.state_dict().items()}
    blk_mut.load_state_dict(sd7, assign=True)
    unpatch_asymkv_fused_mxfp8(blk_mut)
    assert type(blk_mut.mixer) is FlashAttention3D
    assert isinstance(blk_mut.mixer.wq, FP8Linear)
    qnw_attr = getattr(blk_mut.mixer, "q_norm_w", None)
    if qnw_attr is not None:
        assert float(qnw_attr.reshape(-1)[0].item()) == 7.0
    elif hasattr(blk_mut.mixer, "q_norm") and blk_mut.mixer.q_norm is not None:
        assert float(blk_mut.mixer.q_norm.weight.reshape(-1)[0].item()) == 7.0

    # 5. `#1839-3`: `forward_flat_registers_pending` & `forward_5d_pending` invoke `_run_asym_fa3d_mixer` + `_run_norm2_mlp_pair`!
    blk_p = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    blk_p_ref = copy.deepcopy(blk_p)
    patch_asymkv_fused_mxfp8(blk_p, convert_plain_fa3d=True, min_hw=8)
    assert isinstance(blk_p, FusedAsymKVHybridBlock)

    hits = {"asym_mixer": 0, "norm2_mlp": 0}
    orig_mix_fn = FusedAsymKVHybridBlock._run_asym_fa3d_mixer
    orig_n2_fn = FusedAsymKVHybridBlock._run_norm2_mlp_pair

    def _spy_mix(self_b: Any, *a: Any, **kw: Any) -> Any:
        hits["asym_mixer"] += 1
        return orig_mix_fn(self_b, *a, **kw)

    def _spy_n2(self_b: Any, *a: Any, **kw: Any) -> Any:
        hits["norm2_mlp"] += 1
        return orig_n2_fn(self_b, *a, **kw)

    FusedAsymKVHybridBlock._run_asym_fa3d_mixer = _spy_mix  # type: ignore[method-assign]
    FusedAsymKVHybridBlock._run_norm2_mlp_pair = _spy_n2  # type: ignore[method-assign]
    try:
        x_cat = torch.randn(1, 4 + 2 * 8 * 8, 128)
        p_cat = torch.randn_like(x_cat)
        res_f = blk_p.forward_flat_registers_pending(
            x_cat, p_cat, grid_thw=(2, 8, 8), n_prefix_tokens=4, return_kv=True, defer_output_residual=True, return_x_in_sum=True
        )
        assert hits == {"asym_mixer": 1, "norm2_mlp": 1}
        (ob, od), (kr, vr), xin_s = res_f
        assert ob.shape == x_cat.shape and od.shape == x_cat.shape and kr.shape[0] == 1 and vr.shape[0] == 1
        assert torch.allclose(xin_s, x_cat + p_cat)

        hits["asym_mixer"] = hits["norm2_mlp"] = 0
        x5 = torch.randn(1, 2, 8, 8, 128)
        p5 = torch.randn_like(x5)
        regs = torch.randn(1, 4, 128)
        (xb5, xd5), reg_o, kv5, xin5 = blk_p.forward_5d_pending(
            x5, p5, registers=regs, return_kv=True, defer_output_residual=True, return_x_in_sum=True
        )
        assert hits == {"asym_mixer": 1, "norm2_mlp": 1}
        assert xb5.shape == x5.shape and xd5.shape == x5.shape and reg_o.shape == regs.shape and kv5 is not None
        assert torch.allclose(xin5, x5 + p5)

        hits["asym_mixer"] = hits["norm2_mlp"] = 0
        out_nr = blk_p.forward_5d_pending(x5, p5, registers=None, defer_output_residual=False, return_x_in_sum=False)
        assert hits == {"asym_mixer": 1, "norm2_mlp": 1} and out_nr.shape == x5.shape

        # Compare dense (< min_hw=24) `forward_5d_pending` exact numerical parity vs unpatched `VOSHybridBlock`!
        blk_d = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
        blk_d_ref = copy.deepcopy(blk_d)
        patch_asymkv_fused_mxfp8(blk_d, convert_plain_fa3d=True, min_hw=24)
        xo, ro = blk_d.forward_5d_pending(x5, p5, registers=regs)
        xr, rr = blk_d_ref.forward_5d_pending(x5, p5, registers=regs)
        assert torch.allclose(xo, xr, atol=1e-4, rtol=1e-4) and torch.allclose(ro, rr, atol=1e-4, rtol=1e-4)
        _ = blk_p_ref
    finally:
        FusedAsymKVHybridBlock._run_asym_fa3d_mixer = orig_mix_fn  # type: ignore[method-assign]
        FusedAsymKVHybridBlock._run_norm2_mlp_pair = orig_n2_fn  # type: ignore[method-assign]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_v6_pending_entrypoints_mxfp8_gpu() -> None:
    """`#1839-3`: Live GB300 GPU verification of `FusedAsymKVHybridBlock.forward_{flat_registers,5d}_pending` MXFP8 paths."""
    from second_opt.vos.fp8_linear import convert_to_fp8_linear

    dev = torch.device("cuda")
    blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, drop_path=0.0).to(
        dev, torch.bfloat16
    )
    convert_to_fp8_linear(blk, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1)
    blk_ref = copy.deepcopy(blk)
    patch_vos_mlp_fused_relu2(blk)
    patch_asymkv_fused_mxfp8(blk, convert_plain_fa3d=True, min_hw=24)

    x5 = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    p5 = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    regs = torch.randn(1, 4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)

    (xb_p, xd_p), reg_p, kv_p, xin_p = blk.forward_5d_pending(
        x5, p5, registers=regs, return_kv=True, defer_output_residual=True, return_x_in_sum=True
    )
    ((xb_p + xd_p).float().mean() + reg_p.float().mean() + kv_p[1].float().mean()).backward()

    x5_r = x5.detach().clone().requires_grad_(True)
    p5_r = p5.detach().clone().requires_grad_(True)
    regs_r = regs.detach().clone().requires_grad_(True)
    (xb_r, xd_r), reg_r, kv_r, xin_r = blk_ref.forward_5d_pending(
        x5_r, p5_r, registers=regs_r, return_kv=True, defer_output_residual=True, return_x_in_sum=True
    )
    ((xb_r + xd_r).float().mean() + reg_r.float().mean() + kv_r[1].float().mean()).backward()

    assert torch.equal(xin_p, xin_r)
    assert F.cosine_similarity((xb_p + xd_p).flatten().float(), (xb_r + xd_r).flatten().float(), dim=0).item() > 0.998
    assert F.cosine_similarity(reg_p.flatten().float(), reg_r.flatten().float(), dim=0).item() > 0.998
    assert F.cosine_similarity(x5.grad.flatten().float(), x5_r.grad.flatten().float(), dim=0).item() > 0.995


def test_asymkv_v7_v0_resid_and_out_of_order_unpatch_pool_repatch_cpu() -> None:
    """`#1852-1` + `#1850-2a,b`: CPU verification of `_validate_and_expand_asym_v0` across `forward` & `*_pending`
    entrypoints, out-of-order `unpatch_fa3d_fused_prep` / `unpatch_trunk_fused_rmsnorm_mxfp8` before `unpatch_asymkv`,
    and `pool_mode` re-patching (`dwconv <-> avg`)."""
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import unpatch_fa3d_fused_prep
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import unpatch_trunk_fused_rmsnorm_mxfp8
    from second_opt.vos.attention_3d import FlashAttention3D

    # 1. `#1852-1`: CPU (`not use_triton`) `v0_resid` on `forward`, `forward_5d_pending`, & `forward_flat_registers_pending`!
    blk_v0 = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0, use_value_resid=True)
    patch_asymkv_fused_mxfp8(blk_v0, convert_plain_fa3d=True, min_hw=8)
    blk_v0.mixer.asym_kv_pool = True  # exercise full-res `L_q` -> `L_kv` auto-pooling too!

    # T=2, H=8, W=8, R=0 -> L_q=128, L_kv = 8*8 + 4*4 = 80; with R=4 -> L_q=132, L_kv=84
    x5 = torch.randn(1, 2, 8, 8, 128, requires_grad=True)
    v0_lkv = torch.randn(1, 80, 1, 128, requires_grad=True)
    y_lkv = blk_v0(x5, v0_resid=v0_lkv)
    y_lkv.sum().backward()
    assert y_lkv.shape == x5.shape and x5.grad is not None and v0_lkv.grad is not None

    x5_lq = torch.randn(1, 2, 8, 8, 128, requires_grad=True)
    v0_lq = torch.randn(1, 128, 1, 128, requires_grad=True)
    y_lq = blk_v0(x5_lq, v0_resid=v0_lq)
    y_lq.sum().backward()
    assert y_lq.shape == x5_lq.shape and x5_lq.grad is not None and v0_lq.grad is not None

    x5_p = torch.randn(1, 2, 8, 8, 128, requires_grad=True)
    p5_p = torch.randn_like(x5_p, requires_grad=True)
    regs_p = torch.randn(1, 4, 128, requires_grad=True)
    v0_reg_lkv = torch.randn(1, 84, 1, 128, requires_grad=True)
    (xb_p, xd_p), ro_p = blk_v0.forward_5d_pending(
        x5_p, p5_p, registers=regs_p, v0_resid=v0_reg_lkv, defer_output_residual=True
    )
    ((xb_p + xd_p).sum() + ro_p.sum()).backward()
    assert x5_p.grad is not None and v0_reg_lkv.grad is not None

    x_cat = torch.randn(1, 132, 128, requires_grad=True)
    p_cat = torch.randn_like(x_cat, requires_grad=True)
    v0_cat_lq = torch.randn(1, 132, 1, 128, requires_grad=True)
    ob_c, od_c = blk_v0.forward_flat_registers_pending(
        x_cat, p_cat, grid_thw=(2, 8, 8), n_prefix_tokens=4, v0_resid=v0_cat_lq, defer_output_residual=True
    )
    (ob_c + od_c).sum().backward()
    assert x_cat.grad is not None and v0_cat_lq.grad is not None

    # Broadcast `(B, 1, 1, D)` `v0_resid` also works on `not use_triton` path:
    v0_bcast = torch.randn(1, 1, 1, 128, requires_grad=True)
    y_bc = blk_v0(torch.randn(1, 2, 8, 8, 128, requires_grad=True), v0_resid=v0_bcast)
    y_bc.sum().backward()
    assert v0_bcast.grad is not None and tuple(v0_bcast.grad.shape) == (1, 1, 1, 128)

    # 2a. `#1850-2a`: Out-of-order `unpatch_fa3d_fused_prep` & `unpatch_trunk_fused_rmsnorm_mxfp8` before `unpatch_asymkv`!
    blk_oo = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    sd_oo_before = set(blk_oo.state_dict().keys())
    patch_trunk_fused_rmsnorm_mxfp8(blk_oo)
    patch_fa3d_fused_prep(blk_oo)
    patch_asymkv_fused_mxfp8(blk_oo, convert_plain_fa3d=True, pool_mode="dwconv", min_hw=8)
    assert "mixer.dw_pool.weight" in blk_oo.state_dict()
    unpatch_fa3d_fused_prep(blk_oo)
    unpatch_trunk_fused_rmsnorm_mxfp8(blk_oo)
    res_oo = unpatch_asymkv_fused_mxfp8(blk_oo)
    assert res_oo["mixers_restored"] == 1 and res_oo["blocks_restored"] == 1
    assert type(blk_oo) is VOSHybridBlock and type(blk_oo.mixer) is FlashAttention3D
    assert set(blk_oo.state_dict().keys()) == sd_oo_before
    assert not hasattr(blk_oo.mixer, "_skip_fused_shared_qkv")
    assert not hasattr(blk_oo.mixer, "_prefer_bhld_prep")
    assert not hasattr(blk_oo, "_orig_asym_hybrid_blk_cls")
    assert not hasattr(blk_oo, "_orig_asym_blk_saved_attrs")

    blk_oo2 = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    sd_oo2_before = set(blk_oo2.state_dict().keys())
    patch_fa3d_fused_prep(blk_oo2)
    patch_asymkv_fused_mxfp8(blk_oo2, convert_plain_fa3d=True, pool_mode="dwconv", min_hw=8)
    unpatch_fa3d_fused_prep(blk_oo2)
    unpatch_asymkv_fused_mxfp8(blk_oo2)
    assert type(blk_oo2) is VOSHybridBlock and type(blk_oo2.mixer) is FlashAttention3D
    assert set(blk_oo2.state_dict().keys()) == sd_oo2_before
    assert not hasattr(blk_oo2.mixer, "_skip_fused_shared_qkv")
    assert not hasattr(blk_oo2, "_fp8_active")
    assert not hasattr(blk_oo2, "_fuse_norm2")

    # 2b. `#1850-2b`: Re-patching `pool_mode="dwconv" -> "avg" -> "dwconv"` updates `pool_mode` & `dw_pool` cleanly!
    blk_rp = VOSHybridBlock(128, 256, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0)
    sd_rp_before = set(blk_rp.state_dict().keys())
    patch_asymkv_fused_mxfp8(blk_rp, convert_plain_fa3d=True, pool_mode="dwconv", min_hw=8)
    assert blk_rp.mixer.pool_mode == "dwconv" and isinstance(blk_rp.mixer.dw_pool, nn.Conv2d)
    assert "mixer.dw_pool.weight" in blk_rp.state_dict()
    patch_asymkv_fused_mxfp8(blk_rp, convert_plain_fa3d=True, pool_mode="avg", min_hw=8)
    assert blk_rp.mixer.pool_mode == "avg" and blk_rp.mixer.dw_pool is None
    assert set(blk_rp.state_dict().keys()) == sd_rp_before
    blk_rp.eval()
    patch_asymkv_fused_mxfp8(blk_rp, convert_plain_fa3d=True, pool_mode="dwconv", min_hw=8)
    assert blk_rp.mixer.pool_mode == "dwconv" and isinstance(blk_rp.mixer.dw_pool, nn.Conv2d)
    assert blk_rp.mixer.dw_pool.training is False
    # Also verify direct `_apply_norm2_mlp_pair` & instance-level `_apply_norm2_mlp_pair` override (`#1860-5c`):
    n2_ov_hits = [0]
    sv_apply = blk_rp._apply_norm2_mlp_pair
    blk_rp._apply_norm2_mlp_pair = lambda xb, md, dp_v: (n2_ov_hits.__setitem__(0, n2_ov_hits[0] + 1) or sv_apply(xb, md, dp_v))  # type: ignore[method-assign]
    _ = blk_rp.forward_5d_pending(torch.randn(1, 2, 8, 8, 128), torch.randn(1, 2, 8, 8, 128), defer_output_residual=True)
    _ = blk_rp.forward_flat_registers_pending(
        torch.randn(1, 132, 128), torch.randn(1, 132, 128), grid_thw=(2, 8, 8), n_prefix_tokens=4, defer_output_residual=True
    )
    del blk_rp._apply_norm2_mlp_pair
    assert n2_ov_hits[0] == 2
    unpatch_asymkv_fused_mxfp8(blk_rp)
    assert type(blk_rp.mixer) is FlashAttention3D and set(blk_rp.state_dict().keys()) == sd_rp_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_v7_v0_resid_triton_vs_pytorch_backend_gpu() -> None:
    """`#1852-1`: Live GB300 GPU parity between `backend='auto'` (Triton) and `backend='pytorch'` (`_validate_and_expand_asym_v0`)."""
    from second_opt.vos.fp8_linear import convert_to_fp8_linear

    dev = torch.device("cuda")
    blk_t = VOSHybridBlock(256, 512, "A", l_cache=(2, 24, 24), head_dim=128, asym_kv_pool=True, use_value_resid=True, drop_path=0.0).to(
        dev, torch.bfloat16
    )
    convert_to_fp8_linear(blk_t, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1)
    patch_asymkv_fused_mxfp8(blk_t, min_hw=24)
    blk_py = copy.deepcopy(blk_t)
    blk_py.mixer.backend = "pytorch"

    x5 = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    p5 = torch.randn_like(x5, requires_grad=True)
    regs = torch.randn(1, 4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    # T=2, H=24, W=24, R=4 -> L_kv = 4 + 576 + 144 = 724
    v0 = torch.randn(1, 724, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)

    (xbt, xdt), rot = blk_t.forward_5d_pending(x5, p5, registers=regs, v0_resid=v0, defer_output_residual=True)
    ((xbt + xdt).float().mean() + rot.float().mean()).backward()

    x5_b = x5.detach().clone().requires_grad_(True)
    p5_b = p5.detach().clone().requires_grad_(True)
    regs_b = regs.detach().clone().requires_grad_(True)
    v0_b = v0.detach().clone().requires_grad_(True)
    (xbp, xdp), rop = blk_py.forward_5d_pending(x5_b, p5_b, registers=regs_b, v0_resid=v0_b, defer_output_residual=True)
    ((xbp + xdp).float().mean() + rop.float().mean()).backward()

    assert F.cosine_similarity((xbt + xdt).flatten().float(), (xbp + xdp).flatten().float(), dim=0).item() > 0.999
    assert F.cosine_similarity(v0.grad.flatten().float(), v0_b.grad.flatten().float(), dim=0).item() > 0.998


def test_asymkv_v11_fake_tensor_1929_cpu() -> None:
    """`#1929-4` / `#1891`: Standalone `FakeTensor(device='cuda:1', requires_grad=True)` bypasses `THPFunction_apply` & `data_ptr()`."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    import gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 as asym_mod

    for dev_str, run_bwd in (("cuda:1", False), ("cpu", True)):
        with warnings.catch_warnings(record=True) as w_rec, FakeTensorMode():
            warnings.simplefilter("always")
            df = torch.device(dev_str)
            fx = torch.randn(1, 34, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fnw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fwq = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fwk = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fwv = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            qf, kf, vf, h_kv, w_kv = fused_rmsnorm_asymkv_qkv_mxfp8(
                fx, fnw, fwq, fwk, fwv, thw=(2, 4, 4), n_prefix_tokens=2
            )
            assert (h_kv, w_kv) == (2, 2)
            assert qf.shape == (1, 34, 256) and kf.shape == (1, 22, 256) and vf.shape == (1, 22, 256)
            oob_live = dev_str == "cuda:1" and torch.cuda.is_initialized() and torch.cuda.device_count() <= 1
            for ot in (qf, kf, vf):
                if oob_live:
                    assert ot.grad_fn is None
                else:
                    assert ot.grad_fn is not None and "_FusedRMSNormAsymKVQKVFn" not in type(ot.grad_fn).__name__

            q4 = qf.view(1, 34, 2, 128)
            k4 = kf.view(1, 22, 2, 128)
            v4 = vf.view(1, 22, 2, 128)
            v0 = torch.randn(1, 22, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            qnw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            knw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            vl = torch.zeros(2, device=df, dtype=torch.float32, requires_grad=True)
            cq = torch.ones(32, 64, device=df, dtype=torch.float32)
            sq = torch.zeros(32, 64, device=df, dtype=torch.float32)
            ck = torch.ones(20, 64, device=df, dtype=torch.float32)
            sk = torch.zeros(20, 64, device=df, dtype=torch.float32)
            qp, kp, vp = asymkv_fa3d_qkv_prep_v1(
                q4, k4, v4,
                q_norm_w=qnw, k_norm_w=knw,
                cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                v0_resid=v0, v_resid_lambda=vl,
                eps=1e-6, n_prefix_tokens=2, out_bhld=True,
            )
            assert qp.shape == (1, 2, 34, 128) and kp.shape == (1, 2, 22, 128) and vp.shape == (1, 2, 22, 128)
            for ot in (qp, kp, vp):
                if oob_live:
                    assert ot.grad_fn is None
                else:
                    assert ot.grad_fn is not None and "_FusedAsymKVFA3DQKVPrepFn" not in type(ot.grad_fn).__name__
            if run_bwd:
                gs = torch.autograd.grad(
                    qp.float().sum() + kp.float().sum() + vp.float().sum(),
                    (fx, fnw, fwq, fwk, fwv, v0, qnw, knw, vl),
                    create_graph=True,
                )
                assert all(g is not None for g in gs)
            assert not any("data pointer of FakeTensor" in str(w.message) for w in w_rec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_v11_fake_tensor_cuda1_no_sigabrt_gpu() -> None:
    """`#1929-4` / `#1891`: With CUDA initialized on 1-GPU `CUDA_VISIBLE_DEVICES=1`, `FakeTensor(device='cuda:1')` never aborts."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    import gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 as asym_mod

    _ = torch.empty((1,), device="cuda")
    for dev_str, run_bwd in (("cuda:1", False), ("cuda:0", True)):
        with warnings.catch_warnings(record=True) as w_rec, FakeTensorMode():
            warnings.simplefilter("always")
            df = torch.device(dev_str)
            fx = torch.randn(1, 34, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fnw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fwq = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fwk = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fwv = torch.randn(256, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            qf, kf, vf, _, _ = fused_rmsnorm_asymkv_qkv_mxfp8(
                fx, fnw, fwq, fwk, fwv, thw=(2, 4, 4), n_prefix_tokens=2
            )
            qp, kp, vp = asym_mod._FusedAsymKVFA3DQKVPrepFn.apply(
                qf.view(1, 34, 2, 128),
                kf.view(1, 22, 2, 128),
                vf.view(1, 22, 2, 128),
                None, None, None, None, None, None, None, None, 1e-6, 2, False,
            )
            oob_live = dev_str == "cuda:1" and torch.cuda.device_count() <= 1
            for ot in (qf, kf, vf, qp, kp, vp):
                if oob_live:
                    assert ot.grad_fn is None
                else:
                    assert ot.grad_fn is not None and "_Fused" not in type(ot.grad_fn).__name__
            if run_bwd:
                gs = torch.autograd.grad(qp.float().sum() + kp.float().sum() + vp.float().sum(), (fx, fnw, fwq, fwk, fwv))
                assert all(g is not None for g in gs)
            assert not any("data pointer of FakeTensor" in str(w.message) for w in w_rec)


def test_asymkv_v12_dynamo_compile_proxy_1952_cpu() -> None:
    """`#1952`: `torch.compile` (`fullgraph=False` & `fullgraph=True`) fwd+bwd on `fused_rmsnorm_asymkv_qkv_mxfp8`,
    `FusedAsymKVHybridBlock`, `asymkv_fa3d_qkv_prep_v1`, and direct `_Fused*Fn.apply` (`0` Python 3.13 `LOAD_SUPER_ATTR` / `_contig_16b` breaks)."""
    import gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 as asym_mod
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15_mod

    assert not issubclass(asym_mod._FusedRMSNormAsymKVQKVFn, torch.autograd.Function)
    assert issubclass(asym_mod._FusedRMSNormAsymKVQKVFnImpl, torch.autograd.Function)
    assert not issubclass(asym_mod._FusedAsymKVFA3DQKVPrepFn, torch.autograd.Function)
    assert issubclass(asym_mod._FusedAsymKVFA3DQKVPrepFnImpl, torch.autograd.Function)

    for fg in (False, True):
        x = torch.randn(2, 34, 128, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        wq = torch.randn(256, 128, dtype=torch.bfloat16, requires_grad=True)
        wkv = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        fn_qkv = torch.compile(
            lambda xx, nww, wqq, wkvv: fused_rmsnorm_asymkv_qkv_mxfp8(
                xx, nww, wqq, wkvv, wkvv, thw=(2, 4, 4), n_prefix_tokens=2
            )[:3],
            backend="aot_eager",
            fullgraph=fg,
        )
        qo, ko, vo = fn_qkv(x, nw, wq, wkv)
        (qo.float().sum() + ko.float().sum() + vo.float().sum()).backward()
        assert x.grad is not None and nw.grad is not None and wq.grad is not None and wkv.grad is not None

        # Verify negative-bit view (`_neg_view`) parity through `_contig_16b` under `torch.compile`
        x_raw = torch.randn(2, 34, 128, dtype=torch.bfloat16)
        qr, kr, vr, _, _ = fused_rmsnorm_asymkv_qkv_mxfp8(-x_raw, nw.detach(), wq.detach(), wkv.detach(), wkv.detach(), thw=(2, 4, 4), n_prefix_tokens=2)
        qc, kc, vc = fn_qkv(x_raw._neg_view(), nw.detach(), wq.detach(), wkv.detach())
        assert torch.equal(qr, qc) and torch.equal(kr, kc) and torch.equal(vr, vc)

        q4 = torch.randn(1, 34, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        k4 = torch.randn(1, 22, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        v4 = torch.randn(1, 22, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        qnw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        knw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        fn_prep = torch.compile(
            lambda qq, kk, vv, qn, kn: asym_mod._FusedAsymKVFA3DQKVPrepFn.apply(
                qq, kk, vv, None, qn, kn, None, None, None, None, None, 1e-6, 2, True
            ),
            backend="aot_eager",
            fullgraph=fg,
        )
        qp, kp, vp = fn_prep(q4, k4, v4, qnw, knw)
        (qp.float().sum() + kp.float().sum() + vp.float().sum()).backward()
        assert q4.grad is not None and k4.grad is not None and v4.grad is not None and qnw.grad is not None and knw.grad is not None

        blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0).to(torch.bfloat16)
        patch_asymkv_fused_mxfp8(blk, min_hw=4)
        s15_mod.patch_fa3d_fused_fp8_sdpa(blk)
        x5 = torch.randn(1, 2, 8, 8, 256, dtype=torch.bfloat16, requires_grad=True)
        reg = torch.randn(1, 2, 256, dtype=torch.bfloat16, requires_grad=True)
        out5 = torch.compile(blk, backend="aot_eager", fullgraph=fg)(x5, registers=reg)
        (out5[0].float().sum() + out5[1].float().sum() if isinstance(out5, tuple) else out5.float().sum()).backward()
        assert x5.grad is not None and reg.grad is not None

    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(lambda x: asymkv_fa3d_qkv_prep_v1(x, x, x, out_bhld=True), tracing_mode="fake")(
        torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    )
    assert any("asymkv_fa3d_qkv_prep_fwd_v1" in str(n.target) for n in gm.graph.nodes if n.op == "call_function")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_asymkv_v12_dynamo_compile_proxy_1952_cuda() -> None:
    """`#1952`: Live CUDA `torch.compile(backend='inductor', fullgraph=False & True)` fwd+bwd on
    `FusedAsymKVHybridBlock + S15` (`regional_compile` contract) and `fused_rmsnorm_asymkv_qkv_mxfp8`."""
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15_mod

    for fg in (False, True):
        blk = VOSHybridBlock(256, 512, "A", l_cache=(2, 8, 8), head_dim=128, drop_path=0.0).to("cuda", torch.bfloat16)
        patch_asymkv_fused_mxfp8(blk, min_hw=4)
        s15_mod.patch_fa3d_fused_fp8_sdpa(blk)
        x5 = torch.randn(1, 2, 8, 8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        reg = torch.randn(1, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out5 = torch.compile(blk, backend="inductor", fullgraph=fg)(x5, registers=reg)
        loss = out5[0].float().sum() + out5[1].float().sum() if isinstance(out5, tuple) else out5.float().sum()
        loss.backward()
        assert x5.grad is not None and reg.grad is not None and torch.isfinite(x5.grad).all()



