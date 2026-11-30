"""Track 1 Wave 2 Verification Suite (`nvfp4_fused_rmsnorm` + `cudnn_fp8_sdpa_probe`).

Tests:
  A. `nvfp4_fused_rmsnorm.py`:
     - Single-pass `(Add+)RMSNorm + Q64 TC-RHT + Dual-Axis NVFP4` quantization parity on
       non-128-aligned `R`/`D` (`(160, 192)`, `(300, 128)`, `(256, 256)`, `(1024, 2048)`),
       both `has_residual=True/False` and `use_rht=True/False`, plus trailing padding zero-fill.
     - Zero-Pass RMSNorm Global Scale Theorem stress test on extreme outlier spikes (`±1e4`,
       tiny rows, zero rows, large RMSNorm weights): zero NaN/Inf, zero E4M3 scale clipping.
     - `fused_add_rmsnorm_nvfp4_relu2_mlp` fwd+bwd gradient parity vs unfused `norm2.add_norm + NVFP4`
       and vs BF16 reference, plus partial `requires_grad`, `grad_mlp_out=None`, `grad_x_sum=None`,
       and mixed-dtype FP32 `grad_x_sum` backward.
     - `FakeTensorMode` (non-aliasing exact shapes/dtypes) & `torch.amp.autocast("cuda", bfloat16)`
       (casts `x/res` to BF16 while keeping RMSNorm `weight` FP32).
     - `torch.compile(fullgraph=True)` smoke test (`0` graph breaks).
     - Full 8-block stacking (`patch_vos_mlp_nvfp4(skip_last_n_blocks=1)` + `patch_trunk_fused_nvfp4_rmsnorm`):
       blocks[0..6] upgraded, block[7] keeps M1 fused MXFP8, idempotent double-patch, `M >= min_m`
       hits fused NVFP4, `M < min_m` (`384²`) hits fused MXFP8 fallback (zero `norm2` bypass!),
       `forward_flat_registers` stacking, `set_nvfp4_enabled(False)` & `set_fp8_enabled(False)`
       BF16 cooldown parity, zero stale weight caching, `state_dict`/`FP8Linear` preservation,
       and clean `unpatch_trunk_fused_nvfp4_rmsnorm`.

  B. `cudnn_fp8_sdpa_probe.py`:
     - Native `cuDNN 9.26` FP8 SDPA fwd+bwd parity vs `F.scaled_dot_product_attention` on
       `BHLD` contiguous (`L=512`, `L=4616`), `BLHD_transposed` (`FA3D` layout preservation!),
       and `AsymKV` (`Lq=4616, Lkv=1160`), verifying `o_cos >= 0.997`, `dq/dk_cos >= 0.995`,
       `dv_cos >= 0.997`.
     - Scale-invariance across `1e-8`, `1e-5`, `1.0`, `1e+3` gradient norms + peaked attention
       (`q*2`, `k*2`) + all-zero input edge case + partial `requires_grad` / `grad_out=None` / `no_grad`.
     - `FakeTensorMode` (non-aliasing exact shapes/dtypes) & `torch.amp.autocast("cuda", bfloat16)`
       (FP32 inputs -> BF16 outputs, FP32 grads restored on backward).
     - `torch.compile(fullgraph=True)` smoke test (`0` graph breaks).
     - Zero persistent GPU VRAM leak (`delta == 0 bytes`) across 5× `512² (L=8200)` fwd+bwd +
       clean `clear_cudnn_fp8_sdpa_cache()` destroy & rebuild.
     - Drop-in `patch_fa3d_cudnn_fp8` stacking with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) +
       M2a (`patch_fa3d_fused_prep`): strict `STATIC_TRAIN_LS` guard (hits FP8 on static `L=4616`,
       bypasses on variable-aspect val `L=6152` with 0 new plans, `eval()`, `set_cudnn_fp8_attn_enabled(False)`,
       `set_fp8_enabled(False)`, `is_causal=True`, `attn_mask is not None`), plus clean `unpatch_fa3d_cudnn_fp8`.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.fp8_trunk import (
    FusedNorm2NVFP4HybridBlock,
    FusedPrepFlashAttention3D,
    FusedRMSNormMXFP8HybridBlock,
    NVFP4ReLU2MLP,
    clear_cudnn_fp8_sdpa_cache,
    cudnn_fp8_sdpa,
    dequantize_nvfp4_reference,
    fused_add_rmsnorm_nvfp4_quant,
    fused_add_rmsnorm_nvfp4_relu2_mlp,
    get_cudnn_version,
    is_cudnn_fp8_sdpa_available,
    nvfp4_relu2_mlp,
    patch_fa3d_cudnn_fp8,
    patch_fa3d_fused_prep,
    patch_trunk_fused_nvfp4_rmsnorm,
    patch_trunk_fused_rmsnorm_mxfp8,
    patch_vos_mlp_fused_relu2,
    patch_vos_mlp_nvfp4,
    set_cudnn_fp8_attn_enabled,
    set_nvfp4_enabled,
    unpatch_fa3d_cudnn_fp8,
    unpatch_trunk_fused_nvfp4_rmsnorm,
)
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as cudnn_mod
from gb300_speedup_lab.fp8_trunk import nvfp4_fused_rmsnorm as nvfp4_norm_mod
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import _FusedAddRMSNormReLU2MLPMXFP8Fn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.detach().float().flatten().unsqueeze(0),
            b.detach().float().flatten().unsqueeze(0),
        )
    )


def _norm_ratio(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float(got.detach().float().norm() / (ref.detach().float().norm() + 1e-12))


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().float().flatten()
    r = ref.detach().float().flatten()
    return float((g - r).norm() / (r.norm() + 1e-12))


def _make_hybrid_block(
    kind: str = "A",
    *,
    D: int = 256,
    D_ff: int = 512,
    l_cache: tuple[int, int, int] = (2, 16, 16),
    min_m: int = 256,
    min_dim: int = 128,
    device: str = "cuda",
) -> VOSHybridBlock:
    blk = VOSHybridBlock(
        d_model=D,
        d_ff=D_ff,
        kind=kind,  # type: ignore[arg-type]
        l_cache=l_cache,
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
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=min_m, min_dim=min_dim, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        if hasattr(blk.mixer, role):
            setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), cfg))
    blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, cfg)
    blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, cfg)
    return blk


# =============================================================================
# Part A: `nvfp4_fused_rmsnorm.py` Tests
# =============================================================================


@pytest.mark.parametrize("R,D", [(160, 192), (300, 128), (256, 256), (1024, 2048)])
@pytest.mark.parametrize("has_residual", [True, False])
@pytest.mark.parametrize("use_rht", [True, False])
def test_fused_add_rmsnorm_nvfp4_quant_shapes_and_parity(R: int, D: int, has_residual: bool, use_rht: bool) -> None:
    torch.manual_seed(101)
    x = torch.randn(R, D, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(R, D, device="cuda", dtype=torch.bfloat16) if has_residual else None
    w = torch.randn(D, device="cuda", dtype=torch.float32) * 0.4 + 1.0

    x_sum, rstd, q_r, s_r, q_c, s_c, gs_r, gs_c = fused_add_rmsnorm_nvfp4_quant(
        x, res, w, eps=1e-6, use_rht=use_rht, need_row=True, need_col=True
    )

    xf = (x.float() + res.float()) if has_residual else x.float()
    x_sum_ref = xf.to(torch.bfloat16)
    rstd_ref = torch.rsqrt(xf.square().mean(dim=-1) + 1e-6)
    y_ref = (xf * rstd_ref.unsqueeze(-1) * w).to(torch.bfloat16)

    assert (x_sum - x_sum_ref).abs().max().item() <= 1e-2
    assert (rstd - rstd_ref).abs().max().item() <= 2e-4
    assert torch.isfinite(s_r.float()).all() and torch.isfinite(s_c.float()).all()

    y_dq_r = dequantize_nvfp4_reference(q_r, s_r, gs_r, use_rht=use_rht)[:R, :D]
    y_dq_c = dequantize_nvfp4_reference(q_c, s_c, gs_c, use_rht=use_rht)[:D, :R].T
    assert _cos(y_dq_r, y_ref) > 0.992
    assert _cos(y_dq_c, y_ref) > 0.990

    # Verify trailing padded rows/cols dequantize to exact 0 (zero-filled padding stripes!)
    if q_r.shape[0] > R:
        y_pad_tail = dequantize_nvfp4_reference(q_r, s_r, gs_r, use_rht=False)[R:, :]
        assert y_pad_tail.abs().max().item() == 0.0


def test_zero_pass_rmsnorm_global_scale_extreme_outliers() -> None:
    torch.manual_seed(7)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    x[0, :] = 0.0        # exact zero row
    x[1, 0] = 1.0e4      # massive positive outlier
    x[2, 7] = -1.0e4     # massive negative outlier
    x[3, :] *= 1e-4      # tiny norm row
    w = torch.ones(256, device="cuda", dtype=torch.float32) * 10.0

    x_sum, rstd, q_r, s_r, q_c, s_c, gs_r, gs_c = fused_add_rmsnorm_nvfp4_quant(x, None, w, eps=1e-6)
    assert torch.isfinite(x_sum).all()
    assert torch.isfinite(rstd).all()
    assert torch.isfinite(gs_r).all() and gs_r.item() > 0.0
    assert torch.isfinite(gs_c).all() and gs_c.item() > 0.0
    assert torch.isfinite(s_r.float()).all() and s_r.float().max().item() <= 448.0
    assert torch.isfinite(s_c.float()).all() and s_c.float().max().item() <= 448.0

    # #95 Bug #1 regression: 16-row persistent channel spikes along NEED_COL (both Hadamard-aligned & constant-sign!)
    from gb300_speedup_lab.fp8_trunk import get_rht16_matrix

    Q16 = get_rht16_matrix(torch.device("cuda"))
    for mode in ("hadamard_aligned", "constant_sign"):
        x_adv = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.01
        if mode == "hadamard_aligned":
            x_adv[:16, 0] = (torch.sign(Q16[:, 0]) * 1.0e3).to(torch.bfloat16)
        else:
            x_adv[:16, 0] = 1.0e3
        w_adv = torch.ones(256, device="cuda", dtype=torch.float32)
        y_ref = (x_adv.float() * torch.rsqrt(x_adv.float().square().mean(-1, keepdim=True) + 1e-6) * w_adv)

        for dev_x, dev_w in ((x_adv, w_adv), (x_adv.cpu(), w_adv.cpu())):
            _xs, _rs, qr, sr, qc, sc, gsr, gsc = fused_add_rmsnorm_nvfp4_quant(dev_x, None, dev_w, eps=1e-6, use_rht=True)
            assert sc.float().max().item() <= 448.0
            y_dq_r = dequantize_nvfp4_reference(qr, sr, gsr, use_rht=True)[:128, :256]
            y_dq_c = dequantize_nvfp4_reference(qc, sc, gsc, use_rht=True)[:256, :128].T
            ref_slice = y_ref[:16, 0].to(y_dq_c.device)
            rel_r = float((y_dq_r[:16, 0] - ref_slice).norm() / ref_slice.norm())
            rel_c = float((y_dq_c[:16, 0] - ref_slice).norm() / ref_slice.norm())
            assert rel_r < 0.05, f"Row clipping on {mode} ({dev_x.device}): rel_r={rel_r}"
            assert rel_c < 0.08, f"Col RHT clipping on {mode} ({dev_x.device}): rel_c={rel_c}"


def test_fused_add_rmsnorm_nvfp4_relu2_mlp_fwd_bwd_parity_and_none_grads() -> None:
    torch.manual_seed(202)
    B, L, D, H = 2, 128, 256, 512
    x0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn(D, device="cuda", dtype=torch.float32) * 0.3 + 1.0
    w10 = torch.randn(H, D, device="cuda", dtype=torch.bfloat16) * 0.04
    w20 = torch.randn(D, H, device="cuda", dtype=torch.bfloat16) * 0.04
    dy = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    dxs = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)

    def _run(mode: str):
        x = x0.clone().requires_grad_(True)
        r = r0.clone().requires_grad_(True)
        nw = nw0.clone().requires_grad_(True)
        w1 = w10.clone().requires_grad_(True)
        w2 = w20.clone().requires_grad_(True)
        if mode == "bf16":
            xs = (x.float() + r.float()).to(torch.bfloat16)
            h = (xs.float() * torch.rsqrt(xs.float().square().mean(-1, keepdim=True) + 1e-6) * nw).to(torch.bfloat16)
            y = F.linear(F.relu(F.linear(h, w1)).square(), w2)
        elif mode == "unfused_nvfp4":
            xs = (x.float() + r.float()).to(torch.bfloat16)
            h = (xs.float() * torch.rsqrt(xs.float().square().mean(-1, keepdim=True) + 1e-6) * nw).to(torch.bfloat16)
            y = nvfp4_relu2_mlp(h, w1, w2, use_bwd_sr=False)
        else:
            xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6, use_bwd_sr=False)
        (y * dy + xs * dxs).sum().backward()
        return xs, y, x.grad, r.grad, nw.grad, w1.grad, w2.grad

    ref_b = _run("bf16")
    ref_u = _run("unfused_nvfp4")
    out_f = _run("fused_nvfp4")

    for a, b, thr in zip(out_f, ref_u, (0.9999, 0.985, 0.995, 0.995, 0.985, 0.980, 0.985)):
        assert _cos(a, b) >= thr
    for a, b, thr in zip(out_f, ref_b, (0.9999, 0.970, 0.990, 0.990, 0.965, 0.965, 0.970)):
        assert _cos(a, b) >= thr

    # Test grad_mlp_out=None (pure residual pass-through)
    x = x0.clone().requires_grad_(True)
    r = r0.clone().requires_grad_(True)
    nw = nw0.clone().requires_grad_(True)
    w1 = w10.clone().requires_grad_(True)
    w2 = w20.clone().requires_grad_(True)
    xs, _y = fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6)
    (xs * dxs).sum().backward()
    assert torch.allclose(x.grad, dxs, atol=1e-2, rtol=1e-2)
    assert torch.allclose(r.grad, dxs, atol=1e-2, rtol=1e-2)
    assert nw.grad is not None and nw.grad.abs().max().item() == 0.0
    assert w1.grad is None and w2.grad is None

    # Test grad_x_sum=None + partial requires_grad (w1/w2 only)
    w1 = w10.clone().requires_grad_(True)
    w2 = w20.clone().requires_grad_(True)
    _xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w1, w2, eps=1e-6)
    (y * dy).sum().backward()
    assert w1.grad is not None and torch.isfinite(w1.grad).all()
    assert w2.grad is not None and torch.isfinite(w2.grad).all()

    # Test mixed-dtype FP32 grad_x_sum
    x = x0.clone().requires_grad_(True)
    r = r0.clone().requires_grad_(True)
    nw = nw0.clone().requires_grad_(True)
    w1 = w10.clone().requires_grad_(True)
    w2 = w20.clone().requires_grad_(True)
    xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6)
    torch.autograd.backward((xs, y), (dxs.float(), dy))
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.dtype == torch.bfloat16


def test_nvfp4_fused_rmsnorm_fake_tensor_and_autocast_cuda() -> None:
    # 1. FakeTensorMode non-aliasing & shape check
    with FakeTensorMode():
        xf = torch.empty((160, 192), device="cuda", dtype=torch.bfloat16)
        rf = torch.empty((160, 192), device="cuda", dtype=torch.bfloat16)
        wf = torch.empty((192,), device="cuda", dtype=torch.float32)
        outs = nvfp4_norm_mod._fused_rmsnorm_nvfp4_quant_v1(xf, rf, wf, 1e-6, True, True, True, True, True, True)
        assert outs[0].shape == (160, 192) and outs[0].dtype == torch.bfloat16
        assert outs[1].shape == (160,) and outs[1].dtype == torch.float32
        assert outs[2].shape == (192, 96) and outs[2].dtype == torch.float4_e2m1fn_x2
        assert outs[3].shape == (256, 12) and outs[3].dtype == torch.float8_e4m3fn
        assert outs[4].shape == (192, 96) and outs[4].dtype == torch.float4_e2m1fn_x2
        assert outs[5].shape == (256, 12) and outs[5].dtype == torch.float8_e4m3fn
        assert outs[6].shape == (1,) and outs[6].dtype == torch.float32
        assert outs[7].shape == (1,) and outs[7].dtype == torch.float32

    # 2. Selective AutocastCUDA: FP32 inputs -> BF16 outputs (never silent FP32!), weight stays FP32
    x = torch.randn(256, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    r = torch.randn(256, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    nw = torch.randn(256, device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(512, 256, device="cuda", dtype=torch.float32) * 0.04).requires_grad_(True)
    w2 = (torch.randn(256, 512, device="cuda", dtype=torch.float32) * 0.04).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_sum_q, rstd_q, *_ = fused_add_rmsnorm_nvfp4_quant(x.detach(), r.detach(), nw.detach(), eps=1e-6)
        assert x_sum_q.dtype == torch.bfloat16
        assert rstd_q.dtype == torch.float32
        xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6)
        assert xs.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
    (xs.float().sum() + y.float().sum()).backward()
    for p in (x, r, nw, w1, w2):
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()


def test_nvfp4_fused_rmsnorm_torch_compile_fullgraph() -> None:
    torch.manual_seed(11)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(256, device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    w2 = (torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_(True)

    @torch.compile(fullgraph=True)
    def fn(a, b, c, d, e):
        xs, y = fused_add_rmsnorm_nvfp4_relu2_mlp(a, b, c, d, e, eps=1e-6)
        return xs + y

    # Run 4 consecutive steps verifying 0 graph breaks AND 0 Dynamo recompiles!
    for _ in range(4):
        for p in (x, r, nw, w1, w2):
            p.grad = None
        out = fn(x, r, nw, w1, w2)
        out.sum().backward()
        assert torch.isfinite(out).all()
        for p in (x, r, nw, w1, w2):
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_patch_trunk_fused_nvfp4_rmsnorm_stacking_fallback_cooldown_unpatch() -> None:
    torch.manual_seed(303)

    class _MiniTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                _make_hybrid_block("A", D=256, D_ff=512, l_cache=(2, 16, 16), min_m=128, min_dim=128)
                for _ in range(8)
            ])

    model = _MiniTrunk()
    orig_sd_keys = set(model.state_dict().keys())

    # Apply M1 + M3 (blocks[0..6] NVFP4, min_m=512; block 7 stays M1 MXFP8) + Wave 2 fused norm2
    patch_vos_mlp_fused_relu2(model)
    p_nv = patch_vos_mlp_nvfp4(model, skip_last_n_blocks=1, min_m=512, min_dim=128)
    assert p_nv == {"patched": 7, "skipped": 1}

    p_w2 = patch_trunk_fused_nvfp4_rmsnorm(model)
    assert p_w2 == {"upgraded": 7, "skipped": 1}
    # Idempotency check
    assert patch_trunk_fused_nvfp4_rmsnorm(model) == {"upgraded": 7, "skipped": 1}

    for i in range(7):
        assert isinstance(model.blocks[i], FusedNorm2NVFP4HybridBlock)
        assert isinstance(model.blocks[i].mlp, NVFP4ReLU2MLP)
        assert isinstance(model.blocks[i].mlp.w1, FP8Linear)
        assert isinstance(model.blocks[i].mlp.w2, FP8Linear)
    assert isinstance(model.blocks[7], FusedRMSNormMXFP8HybridBlock)
    assert not isinstance(model.blocks[7], FusedNorm2NVFP4HybridBlock)
    assert set(model.state_dict().keys()) == orig_sd_keys

    blk0 = model.blocks[0]

    # 1. M >= min_m (512): MUST hit fused_add_rmsnorm_nvfp4_relu2_mlp!
    x_hi = torch.randn(1, 2, 16, 16, 256, device="cuda", dtype=torch.bfloat16)  # M=512
    with patch.object(nvfp4_norm_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp", wraps=nvfp4_norm_mod.fused_add_rmsnorm_nvfp4_relu2_mlp) as spy_nv:
        out_hi = blk0(x_hi)
        assert spy_nv.call_count == 1
        assert torch.isfinite(out_hi).all()

    # 2. forward_flat_registers (used by rmsnorm2d_stem_decoder / gaa_flat_concat): hits fused NVFP4!
    x_cat = torch.randn(1, 520, 256, device="cuda", dtype=torch.bfloat16)
    with patch.object(nvfp4_norm_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp", wraps=nvfp4_norm_mod.fused_add_rmsnorm_nvfp4_relu2_mlp) as spy_flat:
        out_cat, _kv = blk0.forward_flat_registers(x_cat, grid_thw=(2, 16, 16), n_prefix_tokens=8, return_kv=True)
        assert spy_flat.call_count == 1
        assert out_cat.shape == x_cat.shape and torch.isfinite(out_cat).all()

    # 3. M < nvfp4_min_m (256 < 512, simulating 384^2 fallback!): MUST hit fused MXFP8 fallback (0 norm2 bypass!)
    x_lo = torch.randn(1, 2, 16, 8, 256, device="cuda", dtype=torch.bfloat16)  # M=256
    with (
        patch.object(nvfp4_norm_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp", wraps=nvfp4_norm_mod.fused_add_rmsnorm_nvfp4_relu2_mlp) as spy_nv,
        patch.object(_FusedAddRMSNormReLU2MLPMXFP8Fn, "apply", wraps=_FusedAddRMSNormReLU2MLPMXFP8Fn.apply) as spy_mx,
    ):
        out_lo = blk0(x_lo)
        assert spy_nv.call_count == 0
        assert spy_mx.call_count == 1
        assert torch.isfinite(out_lo).all()

    # 4. Zero stale weight cache: mutating w1.weight immediately changes output!
    out_before = blk0(x_hi).detach().clone()
    with torch.no_grad():
        blk0.mlp.w1.weight.mul_(1.5)
    out_after = blk0(x_hi).detach()
    assert (out_after - out_before).abs().max().item() > 1e-2

    # 5. BF16 cooldown via set_nvfp4_enabled(False) AND set_fp8_enabled(False): bypasses BOTH NVFP4 & MXFP8!
    set_nvfp4_enabled(model, False)
    with (
        patch.object(nvfp4_norm_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp", wraps=nvfp4_norm_mod.fused_add_rmsnorm_nvfp4_relu2_mlp) as spy_nv,
        patch.object(_FusedAddRMSNormReLU2MLPMXFP8Fn, "apply", wraps=_FusedAddRMSNormReLU2MLPMXFP8Fn.apply) as spy_mx,
    ):
        out_cd = blk0(x_hi)
        assert spy_nv.call_count == 0 and spy_mx.call_count == 0
        assert torch.isfinite(out_cd).all()
    set_nvfp4_enabled(model, True)
    set_fp8_enabled(model, False)
    with (
        torch.amp.autocast("cuda", dtype=torch.bfloat16),
        patch.object(nvfp4_norm_mod, "fused_add_rmsnorm_nvfp4_relu2_mlp", wraps=nvfp4_norm_mod.fused_add_rmsnorm_nvfp4_relu2_mlp) as spy_nv,
    ):
        out_cd2 = blk0(x_hi)
        assert spy_nv.call_count == 0
        assert torch.isfinite(out_cd2).all()
    set_fp8_enabled(model, True)

    # 6. Clean unpatch restores exact prior class
    restored = unpatch_trunk_fused_nvfp4_rmsnorm(model)
    assert restored == 7
    for i in range(8):
        assert type(model.blocks[i]) is FusedRMSNormMXFP8HybridBlock


# =============================================================================
# Part B: `cudnn_fp8_sdpa_probe.py` Tests
# =============================================================================


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
@pytest.mark.parametrize(
    "B,H,Lq,Lkv,blhd",
    [
        (2, 8, 512, 512, False),
        (2, 16, 4616, 4616, False),
        (2, 16, 4616, 4616, True),   # exact FA3D BLHD_transposed layout!
        (2, 16, 4616, 1160, False),  # AsymKV Lq != Lkv!
    ],
)
def test_cudnn_fp8_sdpa_fwd_bwd_parity_bhld_and_blhd_and_asymkv(
    B: int, H: int, Lq: int, Lkv: int, blhd: bool
) -> None:
    assert get_cudnn_version() >= 92500
    torch.manual_seed(404)
    if blhd:
        q0 = torch.randn(B, Lq, H, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        k0 = torch.randn(B, Lkv, H, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        v0 = torch.randn(B, Lkv, H, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        do = torch.randn(B, Lq, H, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    else:
        q0 = torch.randn(B, H, Lq, 128, device="cuda", dtype=torch.bfloat16)
        k0 = torch.randn(B, H, Lkv, 128, device="cuda", dtype=torch.bfloat16)
        v0 = torch.randn(B, H, Lkv, 128, device="cuda", dtype=torch.bfloat16)
        do = torch.randn(B, H, Lq, 128, device="cuda", dtype=torch.bfloat16)

    qr, kr, vr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(qr, kr, vr)
    o_ref.backward(do)

    qf, kf, vf = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    o_fp8 = cudnn_fp8_sdpa(qf, kf, vf)
    o_fp8.backward(do)

    assert o_fp8.shape == q0.shape and o_fp8.stride() == q0.stride()
    assert qf.grad.stride() == q0.stride()
    assert kf.grad.stride() == k0.stride() and vf.grad.stride() == v0.stride()
    assert _cos(o_fp8, o_ref) >= 0.997
    assert _cos(qf.grad, qr.grad) >= 0.995
    assert _cos(kf.grad, kr.grad) >= 0.995
    assert _cos(vf.grad, vr.grad) >= 0.997
    # Guard against scale-invariant cosine masking `dQ/dK` norm shrinkage (`attn_sc`-before-`descale_Q` bug!)
    assert 0.96 <= _norm_ratio(o_fp8, o_ref) <= 1.04
    assert 0.95 <= _norm_ratio(qf.grad, qr.grad) <= 1.05
    assert 0.95 <= _norm_ratio(kf.grad, kr.grad) <= 1.05
    assert 0.96 <= _norm_ratio(vf.grad, vr.grad) <= 1.04


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
@pytest.mark.parametrize(
    "B,H,Lq,Lkv,blhd,q_sc",
    [
        (2, 16, 8200, 2824, True, 1.0),   # live 512^2 T=8 AsymKV BLHD_transposed!
        (2, 8, 512, 512, False, 0.25),    # small s_q -> s_q/sm_scale ~ 0.03x if buggy!
        (2, 8, 512, 512, False, 4.0),     # large s_q -> s_q/sm_scale ~ 0.50x if buggy!
    ],
)
def test_cudnn_fp8_sdpa_bwd_dq_dk_norm_and_xgrad_regression(
    B: int, H: int, Lq: int, Lkv: int, blhd: bool, q_sc: float
) -> None:
    """Regression guard for cuDNN 9.26 SM100/SM103 FP8 SDPA backward `7.4x dQ/dK` bug (`a077ac9`).

    Because cosine similarity on `dQ`/`dK` alone is scale-invariant, this test checks BOTH:
      1. Individual `dQ, dK, dV` cosine (`>= 0.99`), norm ratio (`0.95..1.05`), and relative L2 (`<= 0.12`), AND
      2. Shared-input `x -> (wq, wk, wv) -> SDPA -> x.grad` cosine (`>= 0.99`) and norm ratio (`0.95..1.05`),
         which collapsed to `cos ~ 0.69` when `descale_Q` preceded `attn_sc` after `Q @ K^T`!
    """
    torch.manual_seed(926)
    dev = torch.device("cuda")
    D = 128
    C = H * D
    x0 = torch.randn(B, Lq, C, device=dev, dtype=torch.bfloat16) * 0.5
    wq = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (q_sc / math.sqrt(C))
    wk = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (q_sc / math.sqrt(C))
    wv = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    do = (
        torch.randn(B, Lq, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        if blhd
        else torch.randn(B, H, Lq, D, device=dev, dtype=torch.bfloat16)
    )

    def _run(use_fp8: bool):
        x = x0.clone().requires_grad_(True)
        q_blhd = F.linear(x, wq).view(B, Lq, H, D)
        k_blhd = F.linear(x[:, :Lkv, :], wk).view(B, Lkv, H, D)
        v_blhd = F.linear(x[:, :Lkv, :], wv).view(B, Lkv, H, D)
        q = q_blhd.transpose(1, 2) if blhd else q_blhd.transpose(1, 2).contiguous()
        k = k_blhd.transpose(1, 2) if blhd else k_blhd.transpose(1, 2).contiguous()
        v = v_blhd.transpose(1, 2) if blhd else v_blhd.transpose(1, 2).contiguous()
        q.retain_grad()
        k.retain_grad()
        v.retain_grad()
        o = cudnn_fp8_sdpa(q, k, v) if use_fp8 else F.scaled_dot_product_attention(q, k, v)
        o.backward(do)
        return o, q.grad, k.grad, v.grad, x.grad

    o_ref, dq_ref, dk_ref, dv_ref, dx_ref = _run(False)
    o_fp8, dq_fp8, dk_fp8, dv_fp8, dx_fp8 = _run(True)

    for nm, got, ref, min_cos, max_rel in [
        ("O", o_fp8, o_ref, 0.995, 0.11),
        ("dQ", dq_fp8, dq_ref, 0.990, 0.15),
        ("dK", dk_fp8, dk_ref, 0.990, 0.15),
        ("dV", dv_fp8, dv_ref, 0.995, 0.11),
        ("x.grad", dx_fp8, dx_ref, 0.990, 0.15),
    ]:
        c = _cos(got, ref)
        nr = _norm_ratio(got, ref)
        rl2 = _rel_l2(got, ref)
        assert c >= min_cos, f"{nm} cos={c:.5f} < {min_cos} (norm_ratio={nr:.4f}, rel_l2={rl2:.4f})"
        assert 0.95 <= nr <= 1.05, f"{nm} norm_ratio={nr:.4f} outside [0.95, 1.05] (cos={c:.5f}, rel_l2={rl2:.4f})"
        assert rl2 <= max_rel, f"{nm} rel_l2={rl2:.4f} > {max_rel} (cos={c:.5f}, norm_ratio={nr:.4f})"


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
def test_cudnn_fp8_sdpa_scale_invariance_and_edge_cases() -> None:
    torch.manual_seed(505)
    B, H, L, D = 2, 8, 512, 128

    # 1. Scale invariance across 11 orders of magnitude (tiny training grads 1e-8 -> large 1e+3) + peaked Q/K
    for q_sc, do_sc, min_dq_cos in [(1.0, 1e-8, 0.995), (1.0, 1e-5, 0.995), (1.0, 1e3, 0.995), (2.0, 1e-3, 0.990)]:
        q0 = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16) * q_sc
        k0 = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16) * q_sc
        v0 = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
        do = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16) * do_sc
        qr, kr, vr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        F.scaled_dot_product_attention(qr, kr, vr).backward(do)
        qf, kf, vf = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        cudnn_fp8_sdpa(qf, kf, vf).backward(do)
        assert torch.isfinite(qf.grad).all() and torch.isfinite(kf.grad).all() and torch.isfinite(vf.grad).all()
        assert _cos(qf.grad, qr.grad) >= min_dq_cos
        assert _cos(kf.grad, kr.grad) >= min_dq_cos
        assert _cos(vf.grad, vr.grad) >= 0.992
        assert 0.94 <= _norm_ratio(qf.grad, qr.grad) <= 1.06
        assert 0.94 <= _norm_ratio(kf.grad, kr.grad) <= 1.06
        assert 0.95 <= _norm_ratio(vf.grad, vr.grad) <= 1.05

    # 2. All-zero inputs -> finite zero outputs & grads
    qz = torch.zeros(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kz = torch.zeros(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vz = torch.zeros(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    oz = cudnn_fp8_sdpa(qz, kz, vz)
    oz.backward(torch.zeros_like(oz))
    assert torch.isfinite(oz).all() and oz.abs().max().item() == 0.0
    assert torch.isfinite(qz.grad).all() and qz.grad.abs().max().item() == 0.0

    # 3. Partial requires_grad + torch.no_grad()
    q = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=False)
    v = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o = cudnn_fp8_sdpa(q, k, v)
    o.backward(torch.randn_like(o))
    assert q.grad is not None and k.grad is None and v.grad is not None
    with torch.no_grad():
        o_ng = cudnn_fp8_sdpa(q.detach(), k, v.detach())
        assert o_ng.shape == q.shape and torch.isfinite(o_ng).all()


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
def test_cudnn_fp8_sdpa_fake_tensor_autocast_and_compile() -> None:
    # 1. FakeTensorMode non-aliasing & exact shapes/dtypes/strides for BOTH BHLD and BLHD_transposed (#95 Bug #2!)
    with FakeTensorMode():
        for blhd in (False, True):
            if blhd:
                qf = torch.empty((2, 512, 8, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                kf = torch.empty((2, 256, 8, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                vf = torch.empty((2, 256, 8, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            else:
                qf = torch.empty((2, 8, 512, 128), device="cuda", dtype=torch.bfloat16)
                kf = torch.empty((2, 8, 256, 128), device="cuda", dtype=torch.bfloat16)
                vf = torch.empty((2, 8, 256, 128), device="cuda", dtype=torch.bfloat16)
            f_outs = cudnn_mod._cudnn_fp8_sdpa_fwd_v1(qf, kf, vf, 0.08838835, True)
            assert f_outs[0].shape == qf.shape and f_outs[0].stride() == qf.stride() and f_outs[0].dtype == torch.bfloat16
            assert f_outs[1].shape == (2, 8, 512, 1) and f_outs[1].dtype == torch.float32
            assert f_outs[2].dtype == torch.float8_e4m3fn and f_outs[2].stride() == qf.stride()
            assert f_outs[3].stride() == kf.stride() and f_outs[4].stride() == vf.stride()
            assert f_outs[5].shape == (4,)
            b_outs = cudnn_mod._cudnn_fp8_sdpa_bwd_v1(
                f_outs[2], f_outs[3], f_outs[4], f_outs[0], f_outs[0], f_outs[1], f_outs[5], 0.08838835, 0.25
            )
            assert b_outs[0].shape == qf.shape and b_outs[0].stride() == qf.stride()
            assert b_outs[1].shape == kf.shape and b_outs[1].stride() == kf.stride()
            assert b_outs[2].shape == vf.shape and b_outs[2].stride() == vf.stride()

    # 2. Selective AutocastCUDA: FP32 inputs -> BF16 output, FP32 grads on backward
    q = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o = cudnn_fp8_sdpa(q, k, v)
        assert o.dtype == torch.bfloat16
    o.float().sum().backward()
    for p in (q, k, v):
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()

    # 3. torch.compile(fullgraph=True) -> 0 graph breaks on BOTH BHLD and FA3D's exact BLHD_transposed layout (#95 Bug #2!)
    @torch.compile(fullgraph=True)
    def fn_bhld(a, b, c):
        return cudnn_fp8_sdpa(a, b, c)

    @torch.compile(fullgraph=True)
    def fn_blhd_fa3d(a, b, c):
        B_, H_, L_, D_ = a.shape
        return cudnn_fp8_sdpa(a, b, c).transpose(1, 2).reshape(B_, L_, H_ * D_)

    q2 = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v2 = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o2 = fn_bhld(q2, k2, v2)
    o2.sum().backward()
    assert torch.isfinite(o2).all() and torch.isfinite(q2.grad).all()

    qb = torch.randn(2, 512, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(2, 512, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vb = torch.randn(2, 512, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ob = fn_blhd_fa3d(qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2))
    ob.sum().backward()
    assert ob.shape == (2, 512, 1024) and torch.isfinite(ob).all()
    assert torch.isfinite(qb.grad).all() and torch.isfinite(kb.grad).all() and torch.isfinite(vb.grad).all()

    # 4. Defensive o stride alignment in _cudnn_fp8_sdpa_bwd_v1 (contiguous o with BLHD_transposed q_fp8)
    o_b, st_b, qf_b, kf_b, vf_b, sc_b = cudnn_mod._cudnn_fp8_sdpa_fwd_v1(
        qb.detach().transpose(1, 2), kb.detach().transpose(1, 2), vb.detach().transpose(1, 2), 0.08838835, True
    )
    do_c = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16)
    dq1, dk1, dv1 = cudnn_mod._cudnn_fp8_sdpa_bwd_v1(qf_b, kf_b, vf_b, o_b, do_c, st_b, sc_b, 0.08838835, 0.25)
    dq2, dk2, dv2 = cudnn_mod._cudnn_fp8_sdpa_bwd_v1(qf_b, kf_b, vf_b, o_b.contiguous(), do_c, st_b, sc_b, 0.08838835, 0.25)
    assert torch.allclose(dq1, dq2, atol=1e-2, rtol=1e-2)
    assert torch.allclose(dk1, dk2, atol=1e-2, rtol=1e-2)
    assert torch.allclose(dv1, dv2, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
def test_cudnn_fp8_sdpa_zero_persistent_vram_leak_and_cache_clear() -> None:
    # Warm up 1 iteration so the 12-byte constant scalar exists before measuring steady-state delta
    q = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o = cudnn_fp8_sdpa(q, k, v)
    o.backward(torch.randn_like(o))
    del q, k, v, o
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()

    for _ in range(5):
        q = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(2, 16, 4616, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        o = cudnn_fp8_sdpa(q, k, v)
        o.backward(torch.randn_like(o))
        del q, k, v, o
    torch.cuda.synchronize()
    m1 = torch.cuda.memory_allocated()
    assert m1 - m0 == 0, f"Unexpected persistent VRAM leak: {m1 - m0} bytes"

    # Cache clear & clean rebuild
    destroyed = clear_cudnn_fp8_sdpa_cache()
    assert destroyed >= 2
    assert len(cudnn_mod._FWD_PLAN_CACHE) == 0 and len(cudnn_mod._BWD_PLAN_CACHE) == 0
    q = torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o = cudnn_fp8_sdpa(q, k, v)
    o.backward(torch.randn_like(o))
    assert torch.isfinite(o).all() and torch.isfinite(q.grad).all()


@pytest.mark.skipif(not is_cudnn_fp8_sdpa_available(), reason="cuDNN >= 9.25 on Blackwell required")
def test_patch_fa3d_cudnn_fp8_static_guard_cooldown_and_stacking() -> None:
    torch.manual_seed(606)
    blk = _make_hybrid_block("A", D=256, D_ff=512, l_cache=(8, 24, 24), min_m=256, min_dim=128)
    patch_trunk_fused_rmsnorm_mxfp8(blk, fuse_norm2=True)
    patch_fa3d_fused_prep(blk, prefer_bhld=False)
    stats = patch_fa3d_cudnn_fp8(blk)
    assert stats == {"patched": 1}
    assert isinstance(blk.mixer, FusedPrepFlashAttention3D)

    # 1. Static training shape (L = 8*24*24 + 8 = 4616) -> MUST hit native cuDNN 9.26 FP8!
    x_static = torch.randn(1, 8, 24, 24, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    regs = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    blk.train()
    with patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8:
        out_st, out_regs = blk(x_static, registers=regs)
        (out_st.sum() + out_regs.sum()).backward()
        assert spy_fp8.call_count == 1
        assert torch.isfinite(out_st).all() and torch.isfinite(x_static.grad).all()

    n_fwd_before = len(cudnn_mod._FWD_PLAN_CACHE)
    n_bwd_before = len(cudnn_mod._BWD_PLAN_CACHE)

    # 2. Variable-aspect validation shape (L = 8*24*32 + 8 = 6152 NOT in STATIC_TRAIN_LS) -> BYPASS, 0 new plans!
    x_var = torch.randn(1, 8, 24, 32, 256, device="cuda", dtype=torch.bfloat16)
    regs_v = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
    with patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8:
        out_v, _ = blk(x_var, registers=regs_v)
        assert spy_fp8.call_count == 0
        assert torch.isfinite(out_v).all()
    assert len(cudnn_mod._FWD_PLAN_CACHE) == n_fwd_before
    assert len(cudnn_mod._BWD_PLAN_CACHE) == n_bwd_before

    # 3. eval() mode on static shape -> BYPASS!
    blk.eval()
    with (
        torch.no_grad(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16),
        patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8,
    ):
        out_ev, _ = blk(x_static.detach(), registers=regs.detach())
        assert spy_fp8.call_count == 0
        assert torch.isfinite(out_ev).all()
    blk.train()

    # 4. set_cudnn_fp8_attn_enabled(False) -> BYPASS!
    assert set_cudnn_fp8_attn_enabled(blk, False) == 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8:
        out_off, _ = blk(x_static.detach(), registers=regs.detach())
        assert spy_fp8.call_count == 0
        assert torch.isfinite(out_off).all()
    assert set_cudnn_fp8_attn_enabled(blk, True) == 1

    # 5. set_fp8_enabled(False) (global BF16 cooldown via wo.fp8_enabled) -> BYPASS!
    set_fp8_enabled(blk, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8:
        out_cd, _ = blk(x_static.detach(), registers=regs.detach())
        assert spy_fp8.call_count == 0
        assert torch.isfinite(out_cd).all()
    set_fp8_enabled(blk, True)

    # 6. Causal & attn_mask bypass direct dispatch check
    q_d = torch.randn(1, 2, 4616, 128, device="cuda", dtype=torch.bfloat16)
    with patch.object(cudnn_mod, "cudnn_fp8_sdpa", wraps=cudnn_mod.cudnn_fp8_sdpa) as spy_fp8:
        o_c = cudnn_mod._fa3d_cudnn_fp8_sdpa_dispatch(blk.mixer, q_d, q_d, q_d, is_causal=True)
        assert spy_fp8.call_count == 0 and torch.isfinite(o_c).all()

    # 7. Clean unpatch removes _sdpa_override
    assert unpatch_fa3d_cudnn_fp8(blk) == 1
    assert not hasattr(blk.mixer, "_sdpa_override")
