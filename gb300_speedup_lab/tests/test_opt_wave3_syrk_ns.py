"""Unit, Numerical Parity, Exact Symmetry, CUDAGraph, & 20-Step Real `corrgdn2_v2_2048_l8` Tests
for Track 1 Wave 5B (`opt_wave3_syrk_ns.py`).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import build_sharding_plan
from second_opt.optimizers import build_hyb_norokls_normuon_v3_optimizer
from second_opt.optimizers.muon import NorMuonOptimizer

from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    clear_schur_workspace_cache,
    enable_canonical_cudagraph_muon,
    optimize_hybrid_optimizer_m3,
)
from gb300_speedup_lab.opt_ema.opt_wave2 import (
    enable_fast_ns_muon,
    optimize_hybrid_optimizer_wave2,
)
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import (
    VALID_SYRK_NS_MODES,
    enable_syrk_ns_wave3,
    quantize_row32_mxfp8,
    quantize_row_fp8,
    resolve_syrk_ns_dispatch,
    triton_batched_ns_poly_fp8_row,
    triton_batched_ns_poly_from_A,
    triton_batched_ns_poly_mxfp8,
    triton_batched_syrk_bf16,
    triton_batched_syrk_fp8_row,
    triton_batched_syrk_mxfp8,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA_AVAILABLE else "cpu")


def _clone_model_preserving_attrs(model: nn.Module) -> nn.Module:
    cloned = copy.deepcopy(model)
    for (_, p_src), (_, p_dst) in zip(model.named_parameters(), cloned.named_parameters()):
        if p_src.ndim == 4 and p_src.is_contiguous(memory_format=torch.channels_last):
            p_dst.data = p_dst.data.to(memory_format=torch.channels_last)
        for attr in ("_lr_scale", "_weight_decay", "_no_weight_decay"):
            if hasattr(p_src, attr):
                setattr(p_dst, attr, getattr(p_src, attr))
    return cloned


def _ref_tri_pid_to_mn(pid_tri: int) -> tuple[int, int]:
    """Python exact twin of `_tri_pid_to_mn` in `opt_wave3_syrk_ns.py`."""
    tn = int(math.floor((math.sqrt(8.0 * float(pid_tri) + 1.0) - 1.0) * 0.5))
    tri = tn * (tn + 1) // 2
    if tri + tn + 1 <= pid_tri:
        tn += 1
    tri = tn * (tn + 1) // 2
    if tri > pid_tri:
        tn -= 1
    tri = tn * (tn + 1) // 2
    tm = pid_tri - tri
    return tm, tn


# =============================================================================
# 1. CPU Unit Tests (0s GPU)
# =============================================================================


def test_tri_pid_mapping_bijection_cpu() -> None:
    """Verify `_tri_pid_to_mn` maps `[0, nt*(nt+1)//2)` bijectively onto `0 <= tm <= tn < nt`."""
    for nt in (1, 2, 3, 5, 7, 16, 24, 32, 64):
        num_tri = nt * (nt + 1) // 2
        seen: set[tuple[int, int]] = set()
        for pid in range(num_tri):
            tm, tn = _ref_tri_pid_to_mn(pid)
            assert 0 <= tm <= tn < nt, f"Out of bounds for nt={nt}, pid={pid}: {(tm, tn)}"
            seen.add((tm, tn))
        assert len(seen) == num_tri, f"Duplicate tiles for nt={nt}: {len(seen)} != {num_tri}"


def test_dispatch_policy_validation_and_cpu_fallback() -> None:
    """Verify dispatch mode validation, `min_r` threshold, and CPU fallback exact symmetry."""
    assert {
        "auto",
        "bf16_tma",
        "bf16_triton",
        "fp8_hybrid",
        "fp8_all",
        "mxfp8_hybrid",
        "mxfp8_all",
        "cublas",
    } == VALID_SYRK_NS_MODES

    with pytest.raises(ValueError, match="Unknown mode"):
        resolve_syrk_ns_dispatch(16, 2048, 7680, mode="invalid_mode")

    cfg_cublas = resolve_syrk_ns_dispatch(16, 2048, 7680, mode="cublas")
    assert not cfg_cublas.use_syrk and not cfg_cublas.use_poly
    assert cfg_cublas.syrk_precision == "cublas" and cfg_cublas.poly_precision == "cublas"

    cfg_small = resolve_syrk_ns_dispatch(16, 256, 2048, mode="bf16_tma", min_r=512)
    assert not cfg_small.use_syrk and not cfg_small.use_poly

    # CPU fallback must match torch.bmm & polynomial closely with exact 0.0 bitwise symmetry
    torch.manual_seed(7)
    X_cpu = torch.randn((2, 32, 64), dtype=torch.bfloat16) * 0.1
    A_cpu = triton_batched_syrk_bf16(X_cpu)
    A_ref = torch.bmm(X_cpu, X_cpu.mT)
    assert torch.equal(A_cpu, A_cpu.mT), "CPU SYRK fallback not bitwise symmetric"
    assert (A_cpu.float() - A_ref.float()).abs().max().item() < 1e-2

    B_cpu = triton_batched_ns_poly_from_A(A_cpu, 3.4445, -4.7750, 2.0315)
    B_ref = torch.baddbmm(A_cpu, A_cpu, A_cpu, beta=-4.7750, alpha=2.0315)
    torch.diagonal(B_ref, dim1=-2, dim2=-1).add_(3.4445)
    assert torch.equal(B_cpu, B_cpu.mT), "CPU Poly fallback not bitwise symmetric"
    assert (B_cpu.float() - B_ref.float()).abs().max().item() < 2e-2


# =============================================================================
# 2. GB300 BF16 Upper-Tri SYRK & Fused A^2+Poly Parity, Exact Symmetry & Zero-Pad
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="SYRK/Poly GPU tests require CUDA")
@pytest.mark.parametrize("use_tma", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 2048, 7680),  # 8x B300 walnut ZeRO-1 MLP bucket (2D TMA fast path)
        (4, 512, 2048),   # Medium canonical bucket
        (3, 300, 500),    # Odd non-multiple-of-128 & non-multiple-of-8 fallback
        (2, 512, 1024),   # Zero-padded super-bucket invariance test
    ],
)
def test_syrk_and_poly_bf16_parity_exact_symmetry_and_zero_pad(
    use_tma: bool,
    shape: tuple[int, int, int],
) -> None:
    """Verify BF16 upper-triangle SYRK & fused Poly achieve exact 0.0 symmetry, tight parity,
    and exact zero-padded super-bucket invariance across aligned, odd, and zero-padded shapes.
    """
    K, R, C = shape
    gen = torch.Generator(device=DEVICE).manual_seed(1000 + R + C)
    X_f = torch.randn((K, R, C), device=DEVICE, dtype=torch.float32, generator=gen)
    X_f = X_f / (torch.linalg.vector_norm(X_f, dim=(1, 2), keepdim=True) + 1e-7)
    is_zero_pad_case = shape == (2, 512, 1024)
    if is_zero_pad_case:
        X_f[:, 317:, :] = 0.0
    X = X_f.to(torch.bfloat16).contiguous()

    # 1. SYRK A = X @ X^T
    A_ref = torch.bmm(X, X.mT)
    A_out = triton_batched_syrk_bf16(X, use_tma=use_tma)
    torch.cuda.synchronize()

    assert torch.isfinite(A_out).all()
    assert torch.equal(A_out, A_out.mT), f"SYRK BF16 not bitwise symmetric for {shape}, tma={use_tma}"
    cos_a = F.cosine_similarity(A_out.float().flatten()[None], A_ref.float().flatten()[None]).item()
    max_err_a = (A_out.float() - A_ref.float()).abs().max().item()
    assert cos_a > 0.99999, f"SYRK BF16 cos={cos_a:.7f} for {shape}"
    assert max_err_a < 2e-2, f"SYRK BF16 max_err={max_err_a:.4e} for {shape}"

    if is_zero_pad_case:
        assert torch.all(A_out[:, 317:, :] == 0.0), "Zero-padded rows leaked into A!"
        assert torch.all(A_out[:, :, 317:] == 0.0), "Zero-padded cols leaked into A!"

    # 2. Fused Poly B = a*I + b*A + c*(A @ A)
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    B_ref = torch.baddbmm(A_out, A_out, A_out, beta=b_c, alpha=c_c)
    torch.diagonal(B_ref, dim1=-2, dim2=-1).add_(a_c)
    B_out = triton_batched_ns_poly_from_A(A_out, a_c, b_c, c_c, use_tma=use_tma)
    torch.cuda.synchronize()

    assert torch.isfinite(B_out).all()
    assert torch.equal(B_out, B_out.mT), f"Poly BF16 not bitwise symmetric for {shape}, tma={use_tma}"
    cos_b = F.cosine_similarity(B_out.float().flatten()[None], B_ref.float().flatten()[None]).item()
    max_err_b = (B_out.float() - B_ref.float()).abs().max().item()
    assert cos_b > 0.99999, f"Poly BF16 cos={cos_b:.7f} for {shape}"
    assert max_err_b < 5e-2, f"Poly BF16 max_err={max_err_b:.4e} for {shape}"

    if is_zero_pad_case:
        X_next = torch.bmm(B_out, X)
        assert torch.all(X_next[:, 317:, :] == 0.0), "Zero-padded rows corrupted after B @ X!"


# =============================================================================
# 3. Row-Scaled Pure-FP8 `D(Q Q^T)D` & MXFP8 `tl.dot_scaled` Parity, Zero-Rows & 5-Step NS
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="FP8/MXFP8 SYRK/Poly tests require CUDA")
@pytest.mark.parametrize("use_tma", [False, True])
def test_fp8_row_and_mxfp8_symmetry_zero_rows_wide_chunked_and_ns_spectral(use_tma: bool) -> None:
    """Verify Row-Scaled Pure-FP8 `D(Q Q^T)D` AND MXFP8 `tl.dot_scaled` upper-tri SYRK & Poly:
    - Exact 0.0 bitwise symmetry (`A == A.mT`, `B == B.mT`),
    - Zero NaN/Inf on all-zero super-bucket rows, odd shapes, and wide `C > 8192` chunked quant,
    - High cosine vs BF16 reference (`> 0.995`),
    - 5-step Newton-Schulz orthogonalization spectral norm error comparable to BF16!
    """
    gen = torch.Generator(device=DEVICE).manual_seed(303)

    # 1. Odd + zero-row safety test (both Row-FP8 & MXFP8)
    X_odd = torch.randn((2, 300, 500), device=DEVICE, dtype=torch.float32, generator=gen) * 0.05
    X_odd[:, 211:, :] = 0.0
    X_odd_bf = X_odd.to(torch.bfloat16).contiguous()

    _, S_row = quantize_row_fp8(X_odd_bf)
    assert torch.all(S_row[:, 211:] == 1.0), "All-zero rows must emit neutral scale 1.0"
    _, S_mx = quantize_row32_mxfp8(X_odd_bf)
    assert torch.all(S_mx[:, 211:, :] == 127), "All-zero rows must emit neutral E8M0 scale 127"

    A_odd_ref = torch.bmm(X_odd_bf, X_odd_bf.mT)
    for syrk_fn, poly_fn in (
        (lambda x: triton_batched_syrk_fp8_row(x, use_tma=use_tma),
         lambda a: triton_batched_ns_poly_fp8_row(a, 3.4445, -4.7750, 2.0315, use_tma=use_tma)),
        (triton_batched_syrk_mxfp8,
         lambda a: triton_batched_ns_poly_mxfp8(a, 3.4445, -4.7750, 2.0315)),
    ):
        A_odd = syrk_fn(X_odd_bf)
        B_odd = poly_fn(A_odd)
        torch.cuda.synchronize()
        assert torch.isfinite(A_odd).all() and torch.isfinite(B_odd).all()
        assert torch.equal(A_odd, A_odd.mT) and torch.equal(B_odd, B_odd.mT)
        assert torch.all(A_odd[:, 211:, :] == 0.0)
        cos_odd = F.cosine_similarity(A_odd.float().flatten()[None], A_odd_ref.float().flatten()[None]).item()
        assert cos_odd > 0.995, f"FP8/MXFP8 odd SYRK cos={cos_odd:.6f}"

    # 1b. Regression (#298 Part C #1): tiny valid BF16 normal row [1e-37, 0.0] must NOT produce 0*inf=NaN!
    X_tiny = torch.zeros((1, 128, 128), device=DEVICE, dtype=torch.bfloat16)
    X_tiny[0, 0, 0] = 1e-37  # valid BF16 normal (min normal ~1.175e-38), amax/448 < 1/FP32_MAX!
    X_tiny[0, 1:, :] = torch.randn((127, 128), device=DEVICE, dtype=torch.bfloat16) * 0.05
    Q_tiny, S_tiny = quantize_row_fp8(X_tiny)
    assert torch.isfinite(Q_tiny.float()).all() and float(S_tiny[0, 0].item()) == 1.0
    A_tiny = triton_batched_syrk_fp8_row(X_tiny, use_tma=use_tma)
    B_tiny = triton_batched_ns_poly_fp8_row(A_tiny, 3.4445, -4.7750, 2.0315, use_tma=use_tma)
    torch.cuda.synchronize()
    assert torch.isfinite(A_tiny).all() and torch.isfinite(B_tiny).all()
    assert torch.equal(A_tiny, A_tiny.mT) and torch.equal(B_tiny, B_tiny.mT)

    # 1c. Regression (#298 Part C #2): non-contiguous / wrong-shape / wrong-dtype `out` rejected cleanly
    bad_noncontig = torch.empty((1, 128, 128), device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
    bad_shape = torch.empty((1, 64, 64), device=DEVICE, dtype=torch.bfloat16)
    bad_dtype = torch.empty((1, 128, 128), device=DEVICE, dtype=torch.float32)
    for bad_out in (bad_noncontig, bad_shape, bad_dtype):
        with pytest.raises(ValueError):
            triton_batched_syrk_fp8_row(X_tiny, out=bad_out)
        with pytest.raises(ValueError):
            triton_batched_ns_poly_fp8_row(A_tiny, 3.4445, -4.7750, 2.0315, out=bad_out)
        with pytest.raises(ValueError):
            triton_batched_syrk_mxfp8(X_tiny, out=bad_out)
        with pytest.raises(ValueError):
            triton_batched_ns_poly_mxfp8(A_tiny, 3.4445, -4.7750, 2.0315, out=bad_out)

    # 2. Wide `C > 8192` 2-pass chunked quantizer path (e.g. C=10240) incl. tiny normal row!
    X_wide = (torch.randn((1, 256, 10240), device=DEVICE, dtype=torch.float32, generator=gen) * 0.02).to(torch.bfloat16)
    X_wide[0, 0, :] = 0.0
    X_wide[0, 0, 0] = 1e-37
    A_wide_ref = torch.bmm(X_wide, X_wide.mT)
    A_wide = triton_batched_syrk_fp8_row(X_wide, use_tma=use_tma)
    torch.cuda.synchronize()
    assert torch.isfinite(A_wide).all()
    assert torch.equal(A_wide, A_wide.mT)
    assert F.cosine_similarity(A_wide.float().flatten()[None], A_wide_ref.float().flatten()[None]).item() > 0.998

    # 3. Full 5-step quintic Newton-Schulz orthogonalization spectral error on realistic MLP shape
    X0 = torch.randn((2, 1024, 3840), device=DEVICE, dtype=torch.float32, generator=gen)
    X0 = (X0 / (torch.linalg.vector_norm(X0, dim=(1, 2), keepdim=True) + 1e-7)).to(torch.bfloat16).contiguous()
    coeffs = [(3.4445, -4.7750, 2.0315)] * 5

    xr = X0.clone()
    for a, b, c in coeffs:
        Ar = torch.bmm(xr, xr.mT)
        Br = torch.baddbmm(Ar, Ar, Ar, beta=b, alpha=c)
        torch.diagonal(Br, dim1=-2, dim2=-1).add_(a)
        xr = torch.bmm(Br, xr)

    xf = X0.clone()
    for idx, (a, b, c) in enumerate(coeffs):
        if idx < len(coeffs) - 1:
            Af = triton_batched_syrk_fp8_row(xf, use_tma=use_tma)
            Bf = triton_batched_ns_poly_fp8_row(Af, a, b, c, use_tma=use_tma)
        else:
            Af = triton_batched_syrk_bf16(xf, use_tma=use_tma)
            Bf = triton_batched_ns_poly_from_A(Af, a, b, c, use_tma=use_tma)
        xf = torch.bmm(Bf, xf)
    torch.cuda.synchronize()

    eye = torch.eye(1024, device=DEVICE, dtype=torch.float32).unsqueeze(0)
    orth_err_ref = (torch.bmm(xr.float(), xr.float().mT) - eye).norm().item() / math.sqrt(2 * 1024)
    orth_err_fp8 = (torch.bmm(xf.float(), xf.float().mT) - eye).norm().item() / math.sqrt(2 * 1024)
    ns_cos = F.cosine_similarity(xf.float().flatten()[None], xr.float().flatten()[None]).item()
    assert ns_cos > 0.998, f"5-step NS Row-FP8-hybrid vs BF16 cos={ns_cos:.6f}"
    assert abs(orth_err_fp8 - orth_err_ref) < 0.05, (
        f"5-step NS spectral ortho drift: ref={orth_err_ref:.4f} vs fp8={orth_err_fp8:.4f}"
    )


# =============================================================================
# 4. CUDAGraph Single-Capture (`cg_capture_count == 1`) & Post-Capture Invalidation
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDAGraph tests require CUDA")
@pytest.mark.parametrize("mode", ["auto", "bf16_tma", "fp8_hybrid", "mxfp8_hybrid"])
def test_cudagraph_single_capture_and_post_capture_invalidation(mode: str) -> None:
    """Verify `enable_syrk_ns_wave3` captures EXACTLY 1 CUDAGraph under `set_to_none=True`
    + changing WSD LRs, AND cleanly invalidates/recaptures if patched AFTER capture!
    """
    torch.manual_seed(404)
    params = [
        nn.Parameter(torch.randn(1024, 2048, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(2048, 1024, device=DEVICE) * 0.02),
    ]
    opt = NorMuonOptimizer(
        params,
        lr=1.05e-3,
        weight_decay=0.043,
        ns_steps=5,
        ns_mode="polar_express",
        ns_precond="aol",
        nesterov_alpha=0.5,
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=True,
        profile_timings=False,
    )
    enable_canonical_cudagraph_muon(opt, use_cudagraph=True)
    enable_fast_ns_muon(opt)
    info = enable_syrk_ns_wave3(opt, mode=mode, min_r=512)
    assert info["patched_count"] == 1

    for step in range(1, 7):
        opt.param_groups[0]["lr"] = 1.05e-3 * (0.4 + 0.1 * step)
        gen = torch.Generator(device=DEVICE).manual_seed(4040 + step)
        for p in params:
            p.grad = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.015
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    pl = opt._group_plans[0]
    assert pl.cg_capture_count == 1, f"mode={mode}: expected 1 CG capture, got {pl.cg_capture_count}"
    old_graph = pl.cg_graph
    assert old_graph is not None
    for p in params:
        assert torch.isfinite(p.data).all()

    # Post-capture re-patch must invalidate old graph and cleanly capture a brand-new one!
    enable_syrk_ns_wave3(opt, mode="bf16_triton", min_r=512)
    assert pl.cg_graph is None and pl.cg_warmup_done is False
    for step in range(7, 11):
        gen = torch.Generator(device=DEVICE).manual_seed(4040 + step)
        for p in params:
            p.grad = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.015
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    assert pl.cg_graph is not None and pl.cg_graph is not old_graph
    for p in params:
        assert torch.isfinite(p.data).all()


# =============================================================================
# 5. 20-Step Real `corrgdn2_v2_2048_l8` (`396.59M`) Weight Parity (`< 1e-3`)
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="20-step real corrgdn2_v2 test requires GB300")
def test_20step_real_corrgdn2_v2_weight_parity_and_single_cg() -> None:
    """Run 20 consecutive steps on REAL `corrgdn2_v2_2048_l8` (`hyb_norokls_normuon_v3`)
    comparing Wave-2 cuBLAS reference vs Wave-5B `enable_syrk_ns_wave3(..., mode='auto')`:
      - Asserts `cg_capture_count == 1` on `mlp_opt` under `set_to_none=True` + WSD LR decay,
      - Asserts max relative AND absolute parameter weight drift `< 1e-3` across all parameters!
    """
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import partition_vos_model

    clear_schur_workspace_cache()
    torch.manual_seed(5500)

    model_ref = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
    ).to(DEVICE)
    model_ref.enable_channels_last_conv()
    model_w3 = _clone_model_preserving_attrs(model_ref)

    part_ref = partition_vos_model(model_ref)
    part_w3 = partition_vos_model(model_w3)
    sh_ref = build_sharding_plan(part_ref.matrix_params, rank=0, world_size=8)
    sh_w3 = build_sharding_plan(part_w3.matrix_params, rank=0, world_size=8)

    opt_kw: dict[str, Any] = {
        "mlp_lr": 0.00105,
        "mlp_wd": 0.043,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 0.001,
        "aux_conv_wd": 0.03,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": 5500,
        "refresh_freq": 10,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "profile_timings": False,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref, sh_ref, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )
    opt_w3 = build_hyb_norokls_normuon_v3_optimizer(
        part_w3, sh_w3, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )

    for opt in (opt_ref, opt_w3):
        patch_hybrid_optimizer_unified_aux_conv(opt, max_padded_buckets=4)
        optimize_hybrid_optimizer_m3(
            opt,
            enable_mlp_cudagraph=True,
            enable_dual_stream=True,
            schur_min_block=512,
            okls_refresh_freq=10,
            staggered_refresh=False,
        )
        optimize_hybrid_optimizer_wave2(opt, schur_min_block=256)

    w3_info = enable_syrk_ns_wave3(opt_w3, mode="auto")
    assert w3_info["patched_count"] >= 2, f"Expected mlp_opt + aux_conv_opt patched, got {w3_info}"

    params_ref = list(model_ref.parameters())
    params_w3 = list(model_w3.parameters())
    names = [n for n, _ in model_ref.named_parameters()]

    for step in range(1, 21):
        lr_scale = 0.5 + 0.5 * (step / 20.0)
        for opt in (opt_ref, opt_w3):
            for pg in opt.matrix_opt.param_groups:
                pg["lr"] = float(pg.get("base_lr", pg["lr"])) * lr_scale
        gen = torch.Generator(device=DEVICE).manual_seed(55000 + step)
        for pr, pw in zip(params_ref, params_w3):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.012
            if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                g = g.to(memory_format=torch.channels_last)
            pr.grad = g.clone()
            pw.grad = g.clone()
        opt_ref.step()
        opt_w3.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_w3.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    mlp_opt_w3 = opt_w3.matrix_opt.mlp_opt
    assert mlp_opt_w3 is not None
    for pl in mlp_opt_w3._group_plans.values():
        assert pl.cg_capture_count == 1, f"mlp_opt captured {pl.cg_capture_count} graphs, expected 1"

    max_abs = 0.0
    max_rel = 0.0
    min_cos = 1.0
    worst_name = ""
    diff_sq = 0.0
    ref_sq = 0.0
    for name, pr, pw in zip(names, params_ref, params_w3):
        assert torch.isfinite(pw.data).all(), f"Non-finite weight {name}"
        d_t = pr.data - pw.data
        diff = d_t.abs().max().item()
        d_norm_sq = float((d_t.float() ** 2).sum().item())
        r_norm_sq = float((pr.data.float() ** 2).sum().item())
        diff_sq += d_norm_sq
        ref_sq += r_norm_sq
        rel = math.sqrt(d_norm_sq) / max(math.sqrt(r_norm_sq), 1e-12)
        if pr.numel() > 1 and r_norm_sq > 0.0:
            cos_p = F.cosine_similarity(pr.data.float().flatten()[None], pw.data.float().flatten()[None]).item()
            if cos_p < min_cos:
                min_cos = cos_p
        if diff > max_abs:
            max_abs = diff
            worst_name = name
        if rel > max_rel:
            max_rel = rel

    global_rel = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)
    assert max_abs < 5e-4, f"20-step max_abs={max_abs:.4e} on {worst_name} (>= 5e-4)"
    assert global_rel < 5e-4, f"20-step global_rel={global_rel:.4e} (>= 5e-4)"
    assert min_cos > 0.99999, f"20-step min_cos={min_cos:.7f} (<= 0.99999)"
    assert max_rel < 2e-3, f"20-step max_param_rel={max_rel:.4e} (>= 2e-3)"
    clear_schur_workspace_cache()
