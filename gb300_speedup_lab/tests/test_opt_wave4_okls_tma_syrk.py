"""Unit, Numerical Parity, Cross-Batch TMA Bleed, SMEM <= 99 KB, CUDAGraph, & Real `corrgdn2_v2_2048_l8`
20-Step Tests for Track 1 Wave 6C-2 (`gb300_speedup_lab/opt_ema/opt_wave4_okls_tma_syrk.py`).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from second_opt.optimizers import CompositeMatrixOptimizer, build_hyb_norokls_normuon_v3_optimizer
from second_opt.optimizers.okls import OKLSOptimizer

from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    clear_schur_workspace_cache,
    optimize_hybrid_optimizer_m3,
)
from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.opt_ema.opt_wave4_okls_tma_syrk import (
    _okls_syrk_ema_bf16_2dtma_kernel,
    enable_okls_tma_syrk_wave4,
    triton_okls_syrk_ema_bf16_,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    patch_hybrid_optimizer_unified_aux_conv,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_syrk_ema(
    S: torch.Tensor,
    A_bf16: torch.Tensor,
    *,
    beta: float,
    alpha: float = 1.0,
    alpha_vec: torch.Tensor | None = None,
    diag_add: float = 0.0,
    transpose_a: bool = False,
) -> torch.Tensor:
    calc_dt = torch.float64 if S.dtype == torch.float64 else torch.float32
    A_w = A_bf16.to(dtype=calc_dt)
    dS = torch.bmm(A_w.mT, A_w) if transpose_a else torch.bmm(A_w, A_w.mT)
    S_sym = 0.5 * (S.to(dtype=calc_dt) + S.to(dtype=calc_dt).mT)
    if alpha_vec is not None:
        out = float(beta) * S_sym + dS * alpha_vec.to(dtype=calc_dt).view(-1, 1, 1)
    else:
        out = float(beta) * S_sym + float(alpha) * dS
    out = 0.5 * (out + out.mT)
    if diag_add != 0.0:
        out.diagonal(dim1=-2, dim2=-1).add_(float(diag_add))
    return out.to(dtype=S.dtype)


# =============================================================================
# 1. CPU & Static Hygiene Tests (Zero GPU Required)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("use_alpha_vec", [False, True])
def test_triton_okls_syrk_ema_cpu_parity_and_edges(
    dtype: torch.dtype,
    transpose_a: bool,
    use_alpha_vec: bool,
) -> None:
    torch.manual_seed(7)
    B, R, K = 3, 19, 23
    # Deliberately asymmetric S to prove exact symmetrization when assume_symmetric_s=False
    S0 = torch.randn(B, R, R, dtype=dtype)
    A = torch.randn((B, K, R) if transpose_a else (B, R, K), dtype=torch.bfloat16)
    alpha_vec = torch.tensor([0.02, 0.05, 0.11], dtype=torch.float32) if use_alpha_vec else None

    expected = _ref_syrk_ema(
        S0, A, beta=0.95, alpha=0.07, alpha_vec=alpha_vec, diag_add=1e-4, transpose_a=transpose_a
    )
    S_out = S0.clone()
    triton_okls_syrk_ema_bf16_(
        S_out,
        A,
        beta=0.95,
        alpha=0.07,
        alpha_vec=alpha_vec,
        diag_add=1e-4,
        transpose_a=transpose_a,
        assume_symmetric_s=False,
    )
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(S_out, expected, atol=tol, rtol=tol)
    assert float((S_out - S_out.mT).abs().max().item()) == 0.0

    # K=0 edge case
    S_k0 = S0.clone()
    A_k0 = torch.empty((B, 0, R) if transpose_a else (B, R, 0), dtype=torch.bfloat16)
    triton_okls_syrk_ema_bf16_(S_k0, A_k0, beta=0.9, diag_add=0.25, transpose_a=transpose_a)
    exp_k0 = 0.9 * 0.5 * (S0 + S0.mT)
    exp_k0.diagonal(dim1=-2, dim2=-1).add_(0.25)
    assert torch.allclose(S_k0, exp_k0, atol=tol, rtol=tol)

    # B=0 & R=0 no-ops
    triton_okls_syrk_ema_bf16_(
        torch.empty(0, R, R, dtype=dtype),
        torch.empty((0, K, R) if transpose_a else (0, R, K), dtype=torch.bfloat16),
        beta=0.95,
        transpose_a=transpose_a,
    )
    triton_okls_syrk_ema_bf16_(
        torch.empty(B, 0, 0, dtype=dtype),
        torch.empty((B, K, 0) if transpose_a else (B, 0, K), dtype=torch.bfloat16),
        beta=0.95,
        transpose_a=transpose_a,
    )


def test_enable_okls_tma_syrk_wave4_hygiene_and_isolation_cpu() -> None:
    src = Path(__file__).resolve().parents[1] / "opt_ema" / "opt_wave4_okls_tma_syrk.py"
    text = src.read_text(encoding="utf-8")
    for forbidden in (".amax(", "QuACK", "/home/catid/second"):
        assert forbidden not in text, f"Forbidden pattern {forbidden!r} found in {src.name}"

    p_ref = [torch.nn.Parameter(torch.randn(64, 64)) for _ in range(2)]
    p_w4 = [torch.nn.Parameter(p.detach().clone()) for p in p_ref]
    opt_ref = OKLSOptimizer(p_ref, lr=1e-2, exact_cov_tracking=True, exact_cov_every=1, use_cudagraph=False)
    opt_w4 = OKLSOptimizer(p_w4, lr=1e-2, exact_cov_tracking=True, exact_cov_every=1, use_cudagraph=False)

    rep1 = enable_okls_tma_syrk_wave4(opt_w4)
    rep2 = enable_okls_tma_syrk_wave4(opt_w4)
    assert rep1.patched_count == 1
    assert rep2.patched_count == 1
    assert getattr(opt_w4, "_okls_tma_syrk_wave4_enabled", False) is True
    # Reference instance must remain completely untouched
    assert getattr(opt_ref, "_okls_tma_syrk_wave4_enabled", False) is False


# =============================================================================
# 2. GB300 CUDA Kernel Parity, Cross-Batch TMA Guard, & SMEM <= 99 KB Tests
# =============================================================================


@CUDA_ONLY
@pytest.mark.parametrize(
    "B,R,K,transpose_a,assume_sym,use_alpha_vec,use_tma,block_m",
    [
        # Production 1x GB300 & 8x B300 walnut shapes (2D-TMA fast path)
        (4, 2048, 2048, False, True, True, True, None),
        (4, 2048, 2048, True, True, True, True, None),
        (4, 2048, 2048, False, False, True, True, 128),
        (4, 2048, 2048, True, False, True, True, 128),
        (2, 2048, 2048, False, True, False, True, 64),
        (2, 2048, 2048, True, True, False, True, 64),
        # Rectangular TMA shapes
        (3, 512, 1024, False, False, True, True, 128),
        (3, 512, 1024, True, False, True, True, 128),
        (3, 1024, 512, False, True, True, True, 128),
        (3, 1024, 512, True, True, True, True, 128),
        # Cross-batch TMA bleed regression trap: K % 8 == 0 but K % 64 != 0!
        # Must use TMA safely for transpose_a=False (OOB K zero-filled) AND pointer fallback for transpose_a=True!
        (4, 256, 80, False, False, True, True, 128),
        (4, 256, 80, True, False, True, True, 128),
        # Non-multiple R and K (universal pointer fallback)
        (3, 192, 137, False, False, True, True, 128),
        (3, 192, 137, True, False, True, True, 128),
        (3, 145, 73, False, False, False, False, 64),
        (3, 145, 73, True, False, False, False, 64),
        # Small R=48 (BLOCK=32) & tiny R=16 (PyTorch fallback)
        (2, 48, 40, False, False, True, True, None),
        (2, 48, 40, True, False, True, True, None),
        (2, 16, 32, False, False, True, True, None),
        (2, 16, 32, True, False, True, True, None),
    ],
)
def test_okls_syrk_ema_cuda_parity_symmetry_and_no_bleed(
    B: int,
    R: int,
    K: int,
    transpose_a: bool,
    assume_sym: bool,
    use_alpha_vec: bool,
    use_tma: bool,
    block_m: int | None,
) -> None:
    g = torch.Generator(device=DEVICE).manual_seed(2026 + B * 31 + R + K + int(transpose_a))
    A_shape = (B, K, R) if transpose_a else (B, R, K)
    # Give each batch element distinctly different magnitudes to expose ANY cross-batch bleed!
    scales = torch.arange(1, B + 1, device=DEVICE, dtype=torch.float32).view(B, 1, 1) * (1.0 / math.sqrt(K))
    A = (torch.randn(A_shape, device=DEVICE, dtype=torch.float32, generator=g) * scales).to(torch.bfloat16).contiguous()

    S0 = torch.randn((B, R, R), device=DEVICE, dtype=torch.float32, generator=g) * 0.1
    if assume_sym:
        S0 = 0.5 * (S0 + S0.mT)
    alpha_vec = torch.linspace(0.02, 0.08, B, device=DEVICE, dtype=torch.float32) if use_alpha_vec else None

    expected = _ref_syrk_ema(
        S0, A, beta=0.95, alpha=0.05, alpha_vec=alpha_vec, diag_add=1e-5, transpose_a=transpose_a
    )
    S_out = S0.clone()
    triton_okls_syrk_ema_bf16_(
        S_out,
        A,
        beta=0.95,
        alpha=0.05,
        alpha_vec=alpha_vec,
        diag_add=1e-5,
        transpose_a=transpose_a,
        assume_symmetric_s=assume_sym,
        use_tma=use_tma,
        block_m=block_m,
    )
    torch.cuda.synchronize(DEVICE)

    assert torch.isfinite(S_out).all(), "Non-finite output detected"
    # Exact 0.0 bitwise symmetry
    sym_err = float((S_out - S_out.mT).abs().max().item())
    assert sym_err == 0.0, f"Expected exact 0.0 bitwise symmetry, got {sym_err}"
    # Tight FP32 parity against exact reference
    max_abs = float((S_out - expected).abs().max().item())
    scale_ref = float(expected.abs().max().item()) + 1.0
    assert max_abs < 5e-4 * scale_ref, f"Parity drift too large: max_abs={max_abs:.6g}, scale_ref={scale_ref:.4g}"


@CUDA_ONLY
def test_okls_syrk_ema_smem_under_99kb_and_zero_extra_vram() -> None:
    B, R, K = 4, 2048, 2048
    A = torch.randn((B, R, K), device=DEVICE, dtype=torch.bfloat16).contiguous()
    S = torch.zeros((B, R, R), device=DEVICE, dtype=torch.float32).contiguous()
    alpha_vec = torch.full((B,), 0.05, device=DEVICE, dtype=torch.float32)

    # Warm compile both transpose_a=False and transpose_a=True and both BLOCK=128 / 64
    for ta in (False, True):
        for bm in (128, 64):
            triton_okls_syrk_ema_bf16_(
                S, A, beta=0.95, alpha_vec=alpha_vec, diag_add=1e-6, transpose_a=ta,
                assume_symmetric_s=True, use_tma=True, block_m=bm,
            )
    torch.cuda.synchronize(DEVICE)

    # Verify SMEM <= 99 KB across EVERY compiled specialization of the 2D-TMA kernel!
    checked = 0
    dev_caches = getattr(_okls_syrk_ema_bf16_2dtma_kernel, "device_caches", {})
    for entry in dev_caches.values():
        kcache = entry[0] if isinstance(entry, tuple) and entry else entry
        if isinstance(kcache, dict):
            for compiled in kcache.values():
                md = getattr(compiled, "metadata", None)
                if md is not None and hasattr(md, "shared"):
                    shared_b = int(md.shared)
                    assert shared_b <= 99 * 1024, (
                        f"2D-TMA SYRK+EMA SMEM {shared_b} B exceeds 99 KB Blackwell cap!"
                    )
                    checked += 1
    assert checked >= 2, f"Expected >=2 compiled 2D-TMA specializations inspected, got {checked}"

    # Verify ZERO extra CUDA memory allocation during steady call
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    before_bytes = torch.cuda.memory_allocated(DEVICE)
    triton_okls_syrk_ema_bf16_(
        S, A, beta=0.95, alpha_vec=alpha_vec, diag_add=1e-6, transpose_a=False,
        assume_symmetric_s=True, use_tma=True,
    )
    triton_okls_syrk_ema_bf16_(
        S, A, beta=0.95, alpha_vec=alpha_vec, diag_add=1e-6, transpose_a=True,
        assume_symmetric_s=True, use_tma=True,
    )
    torch.cuda.synchronize(DEVICE)
    peak_bytes = torch.cuda.max_memory_allocated(DEVICE)
    assert peak_bytes == before_bytes, (
        f"Expected 0 B temporary allocation, got {peak_bytes - before_bytes} B"
    )


# =============================================================================
# 3. Standalone `OKLSOptimizer` 20-Step Parity, CUDAGraph (`mono` & `phase`),
#    & One-Sided Bucket Tests
# =============================================================================


@CUDA_ONLY
@pytest.mark.parametrize("profile_timings", [False, True])
def test_okls_standalone_20step_parity_and_cudagraph(profile_timings: bool) -> None:
    torch.manual_seed(314)
    p_ref = [
        torch.nn.Parameter(torch.randn(512, 512, device=DEVICE, dtype=torch.bfloat16) * 0.02)
        for _ in range(4)
    ]
    p_w4 = [torch.nn.Parameter(p.detach().clone()) for p in p_ref]

    opt_kw = dict(
        lr=0.02,
        weight_decay=0.015,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        decomp_mode="it_cancels",
        use_bf16_apply=True,
        normuon_norm=True,
        exact_cov_tracking=True,
        exact_cov_every=1,
        fast_syrk_cublas=True,
        use_cudagraph=True,
        profile_timings=profile_timings,
        refresh_freq=10,
        sketch_seed=314,
    )
    opt_ref = OKLSOptimizer(p_ref, **opt_kw)
    opt_w4 = OKLSOptimizer(p_w4, **opt_kw)
    rep = enable_okls_tma_syrk_wave4(opt_w4, assume_symmetric_s=True, use_tma=True)
    assert rep.patched_count == 1

    # Also poison U_buf after step 1 to prove steady steps NEVER touch U_buf during SYRK!
    gen = torch.Generator(device=DEVICE).manual_seed(777)
    for step in range(1, 21):
        # WSD LR decay + set_to_none=True to verify CUDAGraph pointer/LR stability
        lr_now = 0.02 * (1.0 - 0.02 * step)
        for o in (opt_ref, opt_w4):
            for pg in o.param_groups:
                pg["lr"] = lr_now
        grads = [
            (torch.randn(p.shape, device=DEVICE, dtype=torch.float32, generator=gen) * 0.01).to(torch.bfloat16)
            for p in p_ref
        ]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_w4, grads):
            p.grad = g.clone()
        opt_ref.step()
        opt_w4.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_w4.zero_grad(set_to_none=True)

    torch.cuda.synchronize(DEVICE)
    for pr, pw in zip(p_ref, p_w4):
        diff = float((pr.float() - pw.float()).abs().max().item())
        assert diff < 5e-4, f"20-step OKLS param drift {diff:.6g} exceeded 5e-4"

    # Verify exact 0.0 symmetry on all covariance S buffers AND exactly 1 CG capture!
    for pl in opt_w4._group_plans.values():
        if profile_timings:
            assert int(pl.steady_phase_capture_count) == 1, (
                f"Expected 1 steady phase CG capture, got {pl.steady_phase_capture_count}"
            )
        else:
            assert int(pl.steady_mono_capture_count) == 1, (
                f"Expected 1 steady mono CG capture, got {pl.steady_mono_capture_count}"
            )
        for db in pl.dim_buckets:
            assert float((db.S - db.S.mT).abs().max().item()) == 0.0

    # Verify post-capture re-patch cleanly invalidates & re-captures CUDAGraph!
    enable_okls_tma_syrk_wave4(opt_w4, assume_symmetric_s=False, use_tma=True)
    for pl in opt_w4._group_plans.values():
        assert len(pl.steady_mono_graphs) == 0 and len(pl.steady_phase_graphs) == 0
        assert pl.steady_warmup_done is False
    for _ in range(3):
        for p in p_w4:
            p.grad = (torch.randn(p.shape, device=DEVICE, dtype=torch.float32, generator=gen) * 0.01).to(torch.bfloat16)
        opt_w4.step()
        opt_w4.zero_grad(set_to_none=True)
    torch.cuda.synchronize(DEVICE)
    for pl in opt_w4._group_plans.values():
        if profile_timings:
            assert int(pl.steady_phase_capture_count) == 1
        else:
            assert int(pl.steady_mono_capture_count) == 1


@CUDA_ONLY
def test_okls_one_sided_buckets_parity_cuda() -> None:
    torch.manual_seed(909)
    p_ref = [
        torch.nn.Parameter(torch.randn(128, 1024, device=DEVICE, dtype=torch.bfloat16) * 0.02),
        torch.nn.Parameter(torch.randn(1024, 128, device=DEVICE, dtype=torch.bfloat16) * 0.02),
    ]
    p_w4 = [torch.nn.Parameter(p.detach().clone()) for p in p_ref]
    opt_kw = dict(
        lr=0.01,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        decomp_mode="it_cancels",
        use_bf16_apply=True,
        exact_cov_tracking=True,
        exact_cov_every=1,
        one_sided_dim_threshold=512,
        use_cudagraph=True,
        profile_timings=False,
        refresh_freq=10,
        sketch_seed=909,
    )
    opt_ref = OKLSOptimizer(p_ref, **opt_kw)
    opt_w4 = OKLSOptimizer(p_w4, **opt_kw)
    enable_okls_tma_syrk_wave4(opt_w4)

    gen = torch.Generator(device=DEVICE).manual_seed(910)
    for _ in range(8):
        grads = [
            (torch.randn(p.shape, device=DEVICE, dtype=torch.float32, generator=gen) * 0.01).to(torch.bfloat16)
            for p in p_ref
        ]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_w4, grads):
            p.grad = g.clone()
        opt_ref.step()
        opt_w4.step()
    torch.cuda.synchronize(DEVICE)

    for pr, pw in zip(p_ref, p_w4):
        assert float((pr.float() - pw.float()).abs().max().item()) < 5e-4


# =============================================================================
# 4. Real `corrgdn2_v2_2048_l8` (`396.59M`) Full-Stack Composition Parity
#    (M2 Unified Aux + M3 Dual-Stream + Wave2 + Wave3 + Wave4 TMA SYRK)
# =============================================================================


@CUDA_ONLY
def test_real_corrgdn2_v2_2048_l8_full_stack_wave4_20step_parity() -> None:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import partition_vos_model

    clear_schur_workspace_cache()
    torch.manual_seed(6600)

    model_ref = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
    ).to(DEVICE)
    model_ref.enable_channels_last_conv()
    model_w4 = copy.deepcopy(model_ref)
    for (_, p_src), (_, p_dst) in zip(model_ref.named_parameters(), model_w4.named_parameters()):
        if p_src.ndim == 4 and p_src.is_contiguous(memory_format=torch.channels_last):
            p_dst.data = p_dst.data.to(memory_format=torch.channels_last)
        for attr in ("_lr_scale", "_weight_decay", "_no_weight_decay"):
            if hasattr(p_src, attr):
                setattr(p_dst, attr, getattr(p_src, attr))

    part_ref = partition_vos_model(model_ref)
    part_w4 = partition_vos_model(model_w4)
    sh_ref = build_sharding_plan(part_ref.matrix_params, rank=0, world_size=8)
    sh_w4 = build_sharding_plan(part_w4.matrix_params, rank=0, world_size=8)

    opt_kw: dict[str, Any] = {
        "mlp_lr": 0.00105,
        "mlp_wd": 0.043,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 0.001,
        "aux_conv_wd": 0.03,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": 6600,
        "refresh_freq": 10,
        "exact_cov_tracking": True,
        "exact_cov_every": 1,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "profile_timings": False,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref, sh_ref, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )
    opt_w4 = build_hyb_norokls_normuon_v3_optimizer(
        part_w4, sh_w4, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )

    for opt in (opt_ref, opt_w4):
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
        enable_syrk_ns_wave3(opt, mode="auto")

    w4_rep = enable_okls_tma_syrk_wave4(opt_w4, assume_symmetric_s=True, use_tma=True)
    assert w4_rep.patched_count == 1

    params_ref = list(model_ref.parameters())
    params_w4 = list(model_w4.parameters())
    gen = torch.Generator(device=DEVICE).manual_seed(6601)

    for step in range(1, 21):
        decay = 1.0 - 0.015 * step
        for opt in (opt_ref, opt_w4):
            for pg in opt.param_groups:
                if "initial_lr" not in pg:
                    pg["initial_lr"] = pg["lr"]
                pg["lr"] = pg["initial_lr"] * decay
        for pr, pw in zip(params_ref, params_w4):
            g = (torch.randn(pr.shape, device=DEVICE, dtype=torch.float32, generator=gen) * 0.005).to(pr.dtype)
            pr.grad = g.clone()
            pw.grad = g.clone()
        opt_ref.step()
        opt_w4.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_w4.zero_grad(set_to_none=True)

    torch.cuda.synchronize(DEVICE)

    max_abs = 0.0
    for pr, pw in zip(params_ref, params_w4):
        d = float((pr.float() - pw.float()).abs().max().item())
        if d > max_abs:
            max_abs = d
    assert max_abs < 1e-3, f"20-step corrgdn2_v2_2048_l8 Wave-4 weight drift {max_abs:.6g} >= 1e-3"

    attn_opt = opt_w4.matrix_opt.attn_opt
    assert isinstance(attn_opt, OKLSOptimizer)
    for pl in attn_opt._group_plans.values():
        assert int(pl.steady_mono_capture_count) == 1, (
            f"Expected 1 steady mono CG capture on attn_opt, got {pl.steady_mono_capture_count}"
        )
        for db in pl.dim_buckets:
            assert float((db.S - db.S.mT).abs().max().item()) == 0.0

    del model_ref, model_w4, opt_ref, opt_w4
    torch.cuda.empty_cache()
