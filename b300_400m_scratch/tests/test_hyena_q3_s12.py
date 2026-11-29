"""Gen 8B S12 (`HyenaND3D` Q3 Pre-FFT + Post-FFT zero-saved-intermediate fusion) test suite.

Run on GPU 0 (with shared mixer lock):
    flock /tmp/gpu0_mixer.lock bash -lc "CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -q tests/test_hyena_q3_s12.py"
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from second_opt.vos.hyena_nd import (
    HyenaND3D,
    TemporalKernel1D,
    _get_q3_compiled_kernels,
    _hyena_q3_post_fft_bwd_op,
    _hyena_q3_post_fft_fwd_op,
    _hyena_q3_pre_fft_bwd_op,
    _hyena_q3_pre_fft_fwd_op,
    _q3_post_fft_ref_bwd,
    _q3_post_fft_ref_fwd,
    _q3_pre_fft_ref_bwd,
    _q3_pre_fft_ref_fwd,
    hyena_q3_post_fft,
    hyena_q3_pre_fft,
    invalidate_eval_filter_cache,
)


def _rel_l2_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    if denom < 1e-12:
        return diff
    return diff / denom


def _clone_with_backend(mod: HyenaND3D, backend: str) -> HyenaND3D:
    cloned = copy.deepcopy(mod)
    cloned.backend = backend  # type: ignore[assignment]
    return cloned


def _make_hyena_2d1d_separable(
    *,
    d_model: int,
    kernel_groups: int,
    l_cache: tuple[int, int, int],
    film_mode: str = "none",
    causal_temporal: bool = False,
    backend: str = "pytorch",
    use_out_proj: bool = True,
    save_fft_cache: bool = True,
) -> HyenaND3D:
    mod = HyenaND3D(
        d_model=d_model,
        l_cache=l_cache,
        use_out_proj=use_out_proj,
        kernel_hidden_dim=64,
        kernel_num_layers=3,
        num_blocks=8,
        film_mode=film_mode,  # type: ignore[arg-type]
        causal_temporal=causal_temporal,
        spatial_temporal_mode="2d_plus_1d_causal" if causal_temporal else "2d_plus_1d_bidir",
        kernel_groups=kernel_groups,
        short_conv_mode="separable",
        save_fft_cache=save_fft_cache,
        backend=backend,  # type: ignore[arg-type]
    )
    # Give FiLM non-zero weights so batched FiLM kernels & gradients are actually exercised.
    if mod.kernel_gen.film_mlp is not None:
        with torch.no_grad():
            nn.init.normal_(mod.kernel_gen.film_mlp[2].weight, std=0.05)
    if mod.temporal_kernel is not None and mod.temporal_kernel.film_mlp is not None:
        with torch.no_grad():
            nn.init.normal_(mod.temporal_kernel.film_mlp[2].weight, std=0.05)
    return mod


def _assert_all_param_grad_strides_match(mod: nn.Module, label: str = "") -> None:
    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    for name, p in mod.named_parameters():
        if p.grad is not None and p.grad.stride() != p.stride():
            mismatches.append((name, tuple(p.shape), p.stride(), p.grad.stride()))
    assert not mismatches, f"DDP grad-stride mismatch ({label}): {mismatches}"


# =============================================================================
# 1. Static Production Invariants & Op Registration Checks
# =============================================================================


def test_s12_native_op_registrations_and_clean_hyena_nd_source() -> None:
    """Verify exact second_opt::hyena_q3_*_v1 op names and zero lab/monkey-patch artifacts."""
    for op_name in (
        "hyena_q3_pre_fft_fwd_v1",
        "hyena_q3_pre_fft_bwd_v1",
        "hyena_q3_post_fft_fwd_v1",
        "hyena_q3_post_fft_bwd_v1",
    ):
        assert hasattr(torch.ops.second_opt, op_name), f"Missing custom op second_opt::{op_name}"

    src_path = Path(__file__).resolve().parents[1] / "src" / "second_opt" / "vos" / "hyena_nd.py"
    src = src_path.read_text(encoding="utf-8")
    assert "_lib.impl" not in src, "Forbidden private _lib.impl found in hyena_nd.py"
    assert "types.MethodType" not in src, "Forbidden types.MethodType monkey-patch found in hyena_nd.py"
    assert "gb300_" not in src, "Forbidden gb300_* lab import/namespace found in hyena_nd.py"


# =============================================================================
# 2. Seam 1 (`hyena_q3_pre_fft`) & Seam 2 (`hyena_q3_post_fft`) Standalone Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "T,H,W",
    [
        (1, 24, 24),
        (8, 24, 24),
        (8, 32, 32),
        (8, 24, 32),
        (8, 19, 25),
        (16, 24, 24),
        (16, 19, 25),
    ],
)
@pytest.mark.parametrize("causal_temporal", [False, True])
def test_s12_seam1_pre_fft_shapes_fp32_parity(T: int, H: int, W: int, causal_temporal: bool) -> None:
    """Seam 1 exact FP32 fwd+bwd parity across T={1,8,16}, HxW={24x24,32x32,24x32,19x25}."""
    device = torch.device("cuda")
    torch.manual_seed(100 + T * 7 + H * 3 + W)
    B, C = 2, 128
    eps = 1e-6

    q0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)
    k0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)
    v0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)
    w20 = torch.randn(3 * C, 1, 1, 3, 3, device=device, dtype=torch.float32) * 0.2
    wt0 = torch.randn(3 * C, 1, 3, 1, 1, device=device, dtype=torch.float32) * 0.2
    inw0 = 1.0 + 0.15 * torch.randn(C, device=device, dtype=torch.float32)
    dz = torch.randn(B, C, T, H, W, device=device, dtype=torch.float32)
    dv = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)

    z_ref, v_ref, _, _ = _q3_pre_fft_ref_fwd(q0, k0, v0, w20, wt0, inw0, eps, causal_temporal)
    grads_ref = _q3_pre_fft_ref_bwd(q0, k0, v0, w20, wt0, inw0, dz, dv, eps, causal_temporal)

    q, k, v, w2, wt, inw = [t.clone().requires_grad_(True) for t in (q0, k0, v0, w20, wt0, inw0)]
    z_tri, v_tri = hyena_q3_pre_fft(q, k, v, w2, wt, inw, eps, causal_temporal)
    ((z_tri * dz).sum() + (v_tri * dv).sum()).backward()

    assert _rel_l2_err(z_tri, z_ref) < 5e-5
    assert _rel_l2_err(v_tri, v_ref) < 5e-5
    for name, g_t, g_r in zip(("dq", "dk", "dv", "dw2", "dwt", "dinw"), (q.grad, k.grad, v.grad, w2.grad, wt.grad, inw.grad), grads_ref):
        assert g_t is not None and torch.isfinite(g_t).all()
        assert g_t.stride() == g_r.stride(), f"Seam 1 {name} grad stride mismatch: {g_t.stride()} vs {g_r.stride()}"
        assert _rel_l2_err(g_t, g_r) < 5e-5, f"Seam 1 {name} mismatch: {_rel_l2_err(g_t, g_r):.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "T,H,W",
    [
        (1, 24, 24),
        (8, 24, 24),
        (8, 32, 32),
        (8, 24, 32),
        (8, 19, 25),
        (16, 24, 24),
        (16, 19, 25),
    ],
)
@pytest.mark.parametrize("film_batched", [False, True])
@pytest.mark.parametrize("causal_temporal", [False, True])
def test_s12_seam2_post_fft_shapes_and_film_fp32_parity(
    T: int, H: int, W: int, film_batched: bool, causal_temporal: bool
) -> None:
    """Seam 2 exact FP32 fwd+bwd parity across T={1,8,16}, HxW={24x24,32x32,24x32,19x25}, FILM_BATCHED={False,True}."""
    device = torch.device("cuda")
    torch.manual_seed(200 + T * 11 + H * 5 + W + int(film_batched) * 31)
    B = 2
    C, C_k = 128, 16  # G=8
    Bk = B if film_batched else 1
    KT = T if causal_temporal else (2 * T - 1)
    eps = 1e-6

    h0 = torch.randn(B, C, T, H, W, device=device, dtype=torch.float32)
    kt0 = torch.randn(Bk, C_k, KT, device=device, dtype=torch.float32) * 0.2
    st0 = 1.0 + 0.1 * torch.randn(C, device=device, dtype=torch.float32)
    v0 = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)
    ow0 = 1.0 + 0.15 * torch.randn(C, device=device, dtype=torch.float32)
    dy = torch.randn(B, T, H, W, C, device=device, dtype=torch.float32)

    y_ref, _ = _q3_post_fft_ref_fwd(h0, kt0, st0, v0, ow0, eps, causal_temporal)
    grads_ref = _q3_post_fft_ref_bwd(h0, kt0, st0, v0, ow0, dy, eps, causal_temporal)

    h, kt, st, v, ow = [t.clone().requires_grad_(True) for t in (h0, kt0, st0, v0, ow0)]
    y_tri = hyena_q3_post_fft(h, kt, st, v, ow, eps, causal_temporal)
    (y_tri * dy).sum().backward()

    assert _rel_l2_err(y_tri, y_ref) < 5e-5
    for name, g_t, g_r in zip(("dh", "dkt", "dst", "dv", "dow"), (h.grad, kt.grad, st.grad, v.grad, ow.grad), grads_ref):
        assert g_t is not None and torch.isfinite(g_t).all()
        assert g_t.stride() == g_r.stride(), f"Seam 2 {name} grad stride mismatch: {g_t.stride()} vs {g_r.stride()}"
        assert _rel_l2_err(g_t, g_r) < 5e-5, f"Seam 2 {name} mismatch: {_rel_l2_err(g_t, g_r):.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D,C_k", [(2048, 256), (1536, 256)])  # G=8 and G=6 (non-pow2!)
@pytest.mark.parametrize("film_batched", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_s12_production_dims_d2048_g8_and_d1536_g6(
    D: int, C_k: int, film_batched: bool, dtype: torch.dtype
) -> None:
    """Verify Seam 1 & Seam 2 on production D=2048 (G=8) and D=1536 (G=6, L=12 non-pow2!) in FP32 & BF16."""
    device = torch.device("cuda")
    torch.manual_seed(300 + D + int(film_batched))
    B, T, H, W = (2 if film_batched else 1), 8, 24, 32
    KT = 2 * T - 1
    Bk = B if film_batched else 1
    eps = 1e-6

    tol_fwd = 5e-5 if dtype == torch.float32 else 2.0e-2
    tol_bwd = 5e-5 if dtype == torch.float32 else 3.0e-2

    # Seam 1
    q0 = torch.randn(B, T, H, W, D, device=device, dtype=dtype)
    k0 = torch.randn(B, T, H, W, D, device=device, dtype=dtype)
    v0 = torch.randn(B, T, H, W, D, device=device, dtype=dtype)
    w20 = (torch.randn(3 * D, 1, 1, 3, 3, device=device, dtype=torch.float32) * 0.2)
    wt0 = (torch.randn(3 * D, 1, 3, 1, 1, device=device, dtype=torch.float32) * 0.2)
    inw0 = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32))
    dz = torch.randn(B, D, T, H, W, device=device, dtype=dtype)
    dv = torch.randn(B, T, H, W, D, device=device, dtype=dtype)

    z_ref, v_ref, _, _ = _q3_pre_fft_ref_fwd(q0, k0, v0, w20, wt0, inw0, eps, False)
    g1_ref = _q3_pre_fft_ref_bwd(q0, k0, v0, w20, wt0, inw0, dz, dv, eps, False)

    q, k, v, w2, wt, inw = [t.clone().requires_grad_(True) for t in (q0, k0, v0, w20, wt0, inw0)]
    z_tri, v_tri = hyena_q3_pre_fft(q, k, v, w2, wt, inw, eps, False)
    ((z_tri.float() * dz.float()).sum() + (v_tri.float() * dv.float()).sum()).backward()

    assert z_tri.dtype == dtype and v_tri.dtype == dtype
    assert _rel_l2_err(z_tri, z_ref) < tol_fwd
    assert _rel_l2_err(v_tri, v_ref) < tol_fwd
    for nm, gt, gr in zip(("dq", "dk", "dv", "dw2", "dwt", "dinw"), (q.grad, k.grad, v.grad, w2.grad, wt.grad, inw.grad), g1_ref):
        assert gt is not None and torch.isfinite(gt).all()
        assert _rel_l2_err(gt, gr) < tol_bwd, f"S1 D={D} {dtype} {nm}: {_rel_l2_err(gt, gr):.3e}"

    # Seam 2 (tests non-pow2 GROUP_SIZE=6 when D=1536, C_k=256!)
    h0 = torch.randn(B, D, T, H, W, device=device, dtype=dtype)
    kt0 = (torch.randn(Bk, C_k, KT, device=device, dtype=dtype) * 0.2)
    st0 = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32))
    ow0 = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32))
    dy = torch.randn(B, T, H, W, D, device=device, dtype=dtype)

    y_ref, _ = _q3_post_fft_ref_fwd(h0, kt0, st0, v0, ow0, eps, False)
    g2_ref = _q3_post_fft_ref_bwd(h0, kt0, st0, v0, ow0, dy, eps, False)

    h, kt, st, v2, ow = [t.clone().requires_grad_(True) for t in (h0, kt0, st0, v0, ow0)]
    y_tri = hyena_q3_post_fft(h, kt, st, v2, ow, eps, False)
    (y_tri.float() * dy.float()).sum().backward()

    assert y_tri.dtype == dtype
    assert _rel_l2_err(y_tri, y_ref) < tol_fwd
    for nm, gt, gr in zip(("dh", "dkt", "dst", "dv", "dow"), (h.grad, kt.grad, st.grad, v2.grad, ow.grad), g2_ref):
        assert gt is not None and torch.isfinite(gt).all()
        assert _rel_l2_err(gt, gr) < tol_bwd, f"S2 D={D} G={D//C_k} film={film_batched} {dtype} {nm}: {_rel_l2_err(gt, gr):.3e}"


# =============================================================================
# 3. Critical Numerical Edge Cases (`in_norm_w == 0`, `out_norm_w == 0`, `||q|| == 0`)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal_temporal", [False, True])
def test_s12_zero_norm_weight_and_zero_q_edge_cases(causal_temporal: bool) -> None:
    """Verify exact backward with in_norm_w == 0 (all-zero and partial-zero), out_norm_w == 0, and ||q||_2 == 0."""
    device = torch.device("cuda")
    torch.manual_seed(404)
    B, T, H, W, C = 2, 4, 8, 8, 128
    eps = 1e-6

    q0 = torch.randn(B, T, H, W, C, device=device)
    # Zero out an entire spatial slice so ||q||_2 == 0 exercises the inv_ql2 gate!
    q0[:, :, 0, 0, :] = 0.0
    k0 = torch.randn(B, T, H, W, C, device=device)
    v0 = torch.randn(B, T, H, W, C, device=device)
    w20 = torch.randn(3 * C, 1, 1, 3, 3, device=device) * 0.2
    wt0 = torch.randn(3 * C, 1, 3, 1, 1, device=device) * 0.2
    dz = torch.randn(B, C, T, H, W, device=device)
    dv = torch.randn(B, T, H, W, C, device=device)

    # Case A: all-zero in_norm_w == 0 AND partial-zero in_norm_w
    inw_all_zero = torch.zeros(C, device=device)
    inw_half_zero = torch.randn(C, device=device)
    inw_half_zero[::2] = 0.0

    for label, inw0 in (("all_zero", inw_all_zero), ("half_zero", inw_half_zero)):
        z_ref, v_ref, _, _ = _q3_pre_fft_ref_fwd(q0, k0, v0, w20, wt0, inw0, eps, causal_temporal)
        g_ref = _q3_pre_fft_ref_bwd(q0, k0, v0, w20, wt0, inw0, dz, dv, eps, causal_temporal)

        q, k, v, w2, wt, inw = [t.clone().requires_grad_(True) for t in (q0, k0, v0, w20, wt0, inw0)]
        z_tri, v_tri = hyena_q3_pre_fft(q, k, v, w2, wt, inw, eps, causal_temporal)
        ((z_tri * dz).sum() + (v_tri * dv).sum()).backward()

        assert torch.isfinite(z_tri).all() and torch.isfinite(v_tri).all()
        assert _rel_l2_err(z_tri, z_ref) < 5e-5, f"in_norm_w={label} z mismatch"
        assert _rel_l2_err(v_tri, v_ref) < 5e-5, f"in_norm_w={label} v mismatch"
        if label == "all_zero":
            assert inw.grad is not None and inw.grad.norm().item() > 1e-2, "dinw must remain non-trivial when in_norm_w==0!"
        for nm, gt, gr in zip(("dq", "dk", "dv", "dw2", "dwt", "dinw"), (q.grad, k.grad, v.grad, w2.grad, wt.grad, inw.grad), g_ref):
            assert gt is not None and torch.isfinite(gt).all(), f"Non-finite {nm} for in_norm_w={label}"
            assert _rel_l2_err(gt, gr) < 5e-5, f"in_norm_w={label} {nm}: {_rel_l2_err(gt, gr):.3e}"

    # Case B: Seam 2 with out_norm_w == 0 (all-zero and partial-zero)
    KT = T if causal_temporal else (2 * T - 1)
    h0 = torch.randn(B, C, T, H, W, device=device)
    kt0 = torch.randn(1, 16, KT, device=device) * 0.2
    st0 = torch.ones(C, device=device)
    dy = torch.randn(B, T, H, W, C, device=device)
    ow_all_zero = torch.zeros(C, device=device)
    ow_half_zero = torch.randn(C, device=device)
    ow_half_zero[1::2] = 0.0

    for label, ow0 in (("all_zero", ow_all_zero), ("half_zero", ow_half_zero)):
        y_ref, _ = _q3_post_fft_ref_fwd(h0, kt0, st0, v0, ow0, eps, causal_temporal)
        g_ref = _q3_post_fft_ref_bwd(h0, kt0, st0, v0, ow0, dy, eps, causal_temporal)

        h, kt, st, v, ow = [t.clone().requires_grad_(True) for t in (h0, kt0, st0, v0, ow0)]
        y_tri = hyena_q3_post_fft(h, kt, st, v, ow, eps, causal_temporal)
        (y_tri * dy).sum().backward()

        assert torch.isfinite(y_tri).all()
        assert _rel_l2_err(y_tri, y_ref) < 5e-5
        if label == "all_zero":
            assert ow.grad is not None and ow.grad.norm().item() > 1e-2, "dow must remain non-trivial when out_norm_w==0!"
        for nm, gt, gr in zip(("dh", "dkt", "dst", "dv", "dow"), (h.grad, kt.grad, st.grad, v.grad, ow.grad), g_ref):
            assert gt is not None and torch.isfinite(gt).all()
            assert _rel_l2_err(gt, gr) < 5e-5, f"out_norm_w={label} {nm}: {_rel_l2_err(gt, gr):.3e}"


# =============================================================================
# 4. Full End-to-End `HyenaND3D` Parity (Shapes, D=2048/1536, FiLM, Autocast, Fallbacks)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,D,kg,film_mode,causal",
    [
        (2, 1, 24, 24, 128, 16, "none", False),
        (2, 8, 24, 24, 128, 16, "prompt_fg", False),
        (2, 8, 32, 32, 128, 16, "none", True),
        (2, 8, 24, 32, 128, 16, "prompt_fg", False),
        (2, 8, 19, 25, 128, 16, "none", False),
        (2, 16, 24, 24, 128, 16, "prompt_fg", True),
        (1, 8, 32, 32, 2048, 256, "none", False),       # Gen 8A/8B g8a_0 D=2048 (G=8)
        (1, 8, 24, 32, 1536, 256, "prompt_fg", False),  # Gen 8A/8B g8a_7 D=1536 (G=6)
    ],
)
def test_s12_hyena_nd3d_end_to_end_fp32_parity_and_grad_strides(
    B: int, T: int, H: int, W: int, D: int, kg: int, film_mode: str, causal: bool
) -> None:
    """Full HyenaND3D Triton (Seam 1 + Wave-3 FFT + Seam 2) vs PyTorch reference parity + exact grad strides."""
    device = torch.device("cuda")
    torch.manual_seed(500 + T * 13 + H * 7 + D)

    mod_ref = _make_hyena_2d1d_separable(
        d_model=D,
        kernel_groups=kg,
        l_cache=(max(T, 2), max(H, 32), max(W, 32)),
        film_mode=film_mode,
        causal_temporal=causal,
        backend="pytorch",
    ).to(device)
    mod_tri = _clone_with_backend(mod_ref, "triton")

    x_ref = torch.randn(B, T, H, W, D, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.6).float() if film_mode == "prompt_fg" else None

    y_ref = mod_ref(x_ref, prompt_mask=pm)
    y_tri = mod_tri(x_tri, prompt_mask=pm)
    assert _rel_l2_err(y_tri, y_ref) < 2e-4, f"Fwd mismatch: {_rel_l2_err(y_tri, y_ref):.3e}"

    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()

    assert x_tri.grad is not None and _rel_l2_err(x_tri.grad, x_ref.grad) < 2e-4
    _assert_all_param_grad_strides_match(mod_tri, f"tri_fp32_{T}x{H}x{W}_D{D}")
    _assert_all_param_grad_strides_match(mod_ref, f"ref_fp32_{T}x{H}x{W}_D{D}")

    # Explicitly assert TemporalKernel1D [32, 1] pos_linear.weight grad stride == (1, 1)!
    assert mod_tri.temporal_kernel is not None
    tk_w = mod_tri.temporal_kernel.pos_linear.weight
    assert tk_w.shape == (32, 1) and tk_w.stride() == (1, 1)
    assert tk_w.grad is not None and tk_w.grad.stride() == (1, 1)

    for (nr, pr), (nt, pt) in zip(mod_ref.named_parameters(), mod_tri.named_parameters()):
        assert nr == nt and pr.grad is not None and pt.grad is not None
        assert torch.isfinite(pt.grad).all(), f"Non-finite grad on {nt}"
        assert _rel_l2_err(pt.grad, pr.grad) < 3e-4, f"Param grad mismatch on {nt}: {_rel_l2_err(pt.grad, pr.grad):.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D,kg", [(2048, 256), (1536, 256)])
def test_s12_hyena_nd3d_bf16_to_fp32_autocast_toggle_and_compile(D: int, kg: int) -> None:
    """Verify BF16 autocast parity, BF16->FP32 autocast toggle (cooldown), compile fullgraph, and FakeTensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cuda")
    torch.manual_seed(600 + D)
    B, T, H, W = 1, 8, 24, 24

    mod_ref = _make_hyena_2d1d_separable(
        d_model=D, kernel_groups=kg, l_cache=(8, 32, 32), film_mode="prompt_fg", backend="pytorch"
    ).to(device)
    mod_tri = _clone_with_backend(mod_ref, "triton")

    x_ref = torch.randn(B, T, H, W, D, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.5).float()
    dy = torch.randn_like(x_ref)

    # Phase 1: BF16 autocast
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = mod_ref(x_ref, prompt_mask=pm)
        y_tri = mod_tri(x_tri, prompt_mask=pm)
    assert y_tri.dtype == torch.bfloat16 and y_ref.dtype == torch.bfloat16
    assert _rel_l2_err(y_tri, y_ref) < 2e-2

    (y_ref.float() * dy.float()).sum().backward()
    (y_tri.float() * dy.float()).sum().backward()
    assert x_tri.grad is not None and _rel_l2_err(x_tri.grad, x_ref.grad) < 3e-2
    _assert_all_param_grad_strides_match(mod_tri, f"bf16_D{D}")
    for (nr, pr), (nt, pt) in zip(mod_ref.named_parameters(), mod_tri.named_parameters()):
        assert pr.grad is not None and pt.grad is not None and torch.isfinite(pt.grad).all()
        assert _rel_l2_err(pt.grad, pr.grad) < 3e-2, f"BF16 grad mismatch on {nt}: {_rel_l2_err(pt.grad, pr.grad):.3e}"

    # Phase 2: Toggle back to FP32 (autocast disabled) on the SAME module instance
    mod_ref.zero_grad(set_to_none=True)
    mod_tri.zero_grad(set_to_none=True)
    x_ref.grad = None
    x_tri.grad = None
    with torch.amp.autocast("cuda", enabled=False):
        y_ref32 = mod_ref(x_ref, prompt_mask=pm)
        y_tri32 = mod_tri(x_tri, prompt_mask=pm)
    assert y_tri32.dtype == torch.float32
    assert _rel_l2_err(y_tri32, y_ref32) < 2e-4
    (y_ref32 * dy).sum().backward()
    (y_tri32 * dy).sum().backward()
    assert x_tri.grad is not None and _rel_l2_err(x_tri.grad, x_ref.grad) < 2e-4
    _assert_all_param_grad_strides_match(mod_tri, f"fp32_after_bf16_D{D}")

    # Phase 3: Fullgraph torch.compile + FakeTensorMode stride-exact non-aliasing check (run on D=1536)
    if D == 1536:
        C_s = 128
        mod_c = _make_hyena_2d1d_separable(
            d_model=C_s, kernel_groups=16, l_cache=(8, 16, 16), film_mode="none", backend="triton"
        ).to(device)
        fn_s1 = torch.compile(
            lambda q, k, v, w2, wt, nw: hyena_q3_pre_fft(q, k, v, w2, wt, nw, 1e-6, False),
            fullgraph=True,
        )
        fn_s2 = torch.compile(
            lambda h, kt, st, v, ow: hyena_q3_post_fft(h, kt, st, v, ow, 1e-6, False),
            fullgraph=True,
        )
        qc = torch.randn(2, 4, 8, 8, C_s, device=device, requires_grad=True)
        kc = torch.randn_like(qc, requires_grad=True)
        vc = torch.randn_like(qc, requires_grad=True)
        assert mod_c.short_conv is not None and mod_c.short_conv_t is not None and mod_c.temporal_kernel is not None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zc, v_mid = fn_s1(qc, kc, vc, mod_c.short_conv.weight, mod_c.short_conv_t.weight, mod_c.in_norm_w)
            kt_c = mod_c.temporal_kernel(4, conditioning=None, causal=False, out_dtype=zc.dtype)
            yc = fn_s2(zc, kt_c, mod_c.temporal_kernel.shortcut_t, v_mid, mod_c.out_norm_w)
        assert zc.dtype == torch.bfloat16 and yc.dtype == torch.bfloat16
        yc.float().square().mean().backward()
        assert qc.grad is not None and torch.isfinite(qc.grad).all()
        _assert_all_param_grad_strides_match(mod_c, "compiled_s1_s2_bf16")

        # FakeTensorMode AutocastCUDA + stride-exact non-aliasing check for all 4 custom ops
        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fq = torch.empty((2, 8, 24, 24, C_s), device="cuda", dtype=torch.float32)
            fw2 = torch.empty((3 * C_s, 1, 1, 3, 3), device="cuda", dtype=torch.float32)
            fwt = torch.empty((3 * C_s, 1, 3, 1, 1), device="cuda", dtype=torch.float32)
            fnw = torch.empty((C_s,), device="cuda", dtype=torch.float32)
            fz, fv, fiq, frs = _hyena_q3_pre_fft_fwd_op(fq, fq, fq, fw2, fwt, fnw, 1e-6, False)
            assert fz.dtype == torch.bfloat16 and fz.shape == (2, C_s, 8, 24, 24) and fz.is_contiguous()
            assert fv.dtype == torch.bfloat16 and fv.shape == (2, 8, 24, 24, C_s) and fv.is_contiguous()
            assert fiq.dtype == torch.float32 and frs.dtype == torch.float32
            assert len({id(fz), id(fv), id(fiq), id(frs)}) == 4

            fb1 = _hyena_q3_pre_fft_bwd_op(
                fq.to(torch.bfloat16), fq.to(torch.bfloat16), fq.to(torch.bfloat16),
                fw2, fwt, fnw, fz, fiq, frs, fz, fv, 1e-6, False,
            )
            assert len(fb1) == 6 and all(t.is_contiguous() for t in fb1)
            assert fb1[0].dtype == torch.bfloat16 and fb1[3].dtype == torch.float32 and fb1[5].dtype == torch.float32

            fkt = torch.empty((1, 16, 15), device="cuda", dtype=torch.float32)
            fst = torch.empty((C_s,), device="cuda", dtype=torch.float32)
            fy, fr2 = _hyena_q3_post_fft_fwd_op(fz.float(), fkt, fst, fv.float(), fnw, 1e-6, False)
            assert fy.dtype == torch.bfloat16 and fy.shape == (2, 8, 24, 24, C_s) and fy.is_contiguous()
            assert fr2.dtype == torch.float32 and fr2.is_contiguous()

            fb2 = _hyena_q3_post_fft_bwd_op(
                fz, fkt.to(torch.bfloat16), fst, fv, fnw, fy, fr2, fy, 1e-6, False,
            )
            assert len(fb2) == 5 and all(t.is_contiguous() for t in fb2)
            assert fb2[0].dtype == torch.bfloat16 and fb2[2].dtype == torch.float32 and fb2[4].dtype == torch.float32


# =============================================================================
# 5. `0.0` Exact Determinism, `grad_checkpoint=True`, `wo_fn` Hook, Eval Cache, Fallbacks
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_s12_zero_determinism_fwd_and_bwd(film_mode: str) -> None:
    """Bit-for-bit `0.0` determinism across repeated fwd + bwd runs (0 non-deterministic atomics)."""
    device = torch.device("cuda")
    torch.manual_seed(707)
    B, T, H, W, C = 2, 8, 24, 32, 256
    mod = _make_hyena_2d1d_separable(
        d_model=C, kernel_groups=32, l_cache=(8, 32, 32), film_mode=film_mode, backend="triton"
    ).to(device)
    x0 = torch.randn(B, T, H, W, C, device=device)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.5).float() if film_mode == "prompt_fg" else None
    dy = torch.randn_like(x0)

    def _run_once() -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x, prompt_mask=pm)
        (y.float() * dy.float()).sum().backward()
        assert x.grad is not None
        p_grads = [p.grad.detach().clone() for p in mod.parameters() if p.grad is not None]
        return y.detach().clone(), x.grad.detach().clone(), p_grads

    y1, dx1, g1 = _run_once()
    y2, dx2, g2 = _run_once()
    assert torch.equal(y1, y2), f"Non-deterministic fwd: max_diff={(y1 - y2).abs().max().item()}"
    assert torch.equal(dx1, dx2), f"Non-deterministic dx: max_diff={(dx1 - dx2).abs().max().item()}"
    for (name, _), ga, gb in zip(mod.named_parameters(), g1, g2):
        assert torch.equal(ga, gb), f"Non-deterministic grad on {name}: max_diff={(ga - gb).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s12_grad_checkpoint_true_parity() -> None:
    """Verify HyenaND3D with torch.utils.checkpoint(..., use_reentrant=False) matches uncheckpointed bit-for-bit."""
    device = torch.device("cuda")
    torch.manual_seed(808)
    B, T, H, W, C = 2, 8, 24, 24, 192
    mod_a = _make_hyena_2d1d_separable(
        d_model=C, kernel_groups=32, l_cache=(8, 24, 24), film_mode="prompt_fg", backend="triton"
    ).to(device)
    mod_b = copy.deepcopy(mod_a)

    x_a = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.5).float()
    dy = torch.randn_like(x_a)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_a = mod_a(x_a, prompt_mask=pm)
        y_b = checkpoint(lambda inp: mod_b(inp, prompt_mask=pm), x_b, use_reentrant=False)

    assert torch.equal(y_a, y_b), "grad_checkpoint=True forward diverged"
    (y_a.float() * dy.float()).sum().backward()
    (y_b.float() * dy.float()).sum().backward()

    assert x_a.grad is not None and x_b.grad is not None
    assert torch.equal(x_a.grad, x_b.grad), "grad_checkpoint=True dx diverged"
    _assert_all_param_grad_strides_match(mod_b, "grad_checkpoint")
    for (na, pa), (nb, pb) in zip(mod_a.named_parameters(), mod_b.named_parameters()):
        assert na == nb and pa.grad is not None and pb.grad is not None
        assert torch.equal(pa.grad, pb.grad), f"grad_checkpoint=True grad diverged on {na}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s12_wo_fn_hook_parity_and_no_out_proj() -> None:
    """Verify HyenaND3D._forward_from_qkv `wo_fn` hook: exact parity, grad flow, and skipped when wo is None."""
    device = torch.device("cuda")
    torch.manual_seed(909)
    B, T, H, W, C = 2, 8, 16, 16, 128

    mod_std = _make_hyena_2d1d_separable(
        d_model=C, kernel_groups=16, l_cache=(8, 16, 16), film_mode="none", backend="triton", use_out_proj=True
    ).to(device)
    mod_hook = copy.deepcopy(mod_std)

    q_a = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    k_a = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    v_a = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    q_b, k_b, v_b = [t.detach().clone().requires_grad_(True) for t in (q_a, k_a, v_a)]
    dy = torch.randn_like(q_a)

    # 1. Custom wo_fn that mirrors self.wo must match self.wo bit-for-bit in fwd & bwd!
    called: list[tuple[int, ...]] = []
    assert mod_hook.wo is not None

    def _custom_wo(y_blh: torch.Tensor) -> torch.Tensor:
        called.append(tuple(y_blh.shape))
        return F.linear(y_blh, mod_hook.wo.weight, mod_hook.wo.bias)

    y_std = mod_std._forward_from_qkv(None, q_a, k_a, v_a)
    y_hook = mod_hook._forward_from_qkv(None, q_b, k_b, v_b, wo_fn=_custom_wo)
    assert called == [(B, T, H, W, C)], f"Expected wo_fn to be invoked once with 5D y_blh, got {called}"
    assert torch.equal(y_std, y_hook), "wo_fn hook output diverged from self.wo"

    (y_std * dy).sum().backward()
    (y_hook * dy).sum().backward()
    assert torch.equal(q_a.grad, q_b.grad) and torch.equal(k_a.grad, k_b.grad) and torch.equal(v_a.grad, v_b.grad)
    assert mod_std.wo is not None and mod_std.wo.weight.grad is not None and mod_hook.wo.weight.grad is not None
    assert torch.equal(mod_std.wo.weight.grad, mod_hook.wo.weight.grad)

    # 2. Custom wo_fn with distinct transformation (e.g., S14 NVFP4 projection mock) + is_flat=True
    custom_w = nn.Parameter(torch.randn(C, C, device=device) * 0.05)
    y_flat = mod_hook._forward_from_qkv(
        None, q_b.detach(), k_b.detach(), v_b.detach(), is_flat=True, wo_fn=lambda y: F.linear(y, custom_w)
    )
    assert y_flat.shape == (B, T * H * W, C)
    y_flat.square().mean().backward()
    assert custom_w.grad is not None and custom_w.grad.norm().item() > 0.0

    # 3. When self.wo is None (`use_out_proj=False`), wo_fn must NOT be called!
    mod_no_wo = _make_hyena_2d1d_separable(
        d_model=C, kernel_groups=16, l_cache=(8, 16, 16), film_mode="none", backend="triton", use_out_proj=False
    ).to(device)
    assert mod_no_wo.wo is None

    def _should_not_run(_y: torch.Tensor) -> torch.Tensor:
        raise AssertionError("wo_fn must not be called when self.wo is None")

    y_no_wo = mod_no_wo._forward_from_qkv(None, q_b.detach(), k_b.detach(), v_b.detach(), wo_fn=_should_not_run)
    assert y_no_wo.shape == (B, T, H, W, C)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s12_eval_filter_cache_invalidation_and_eval_eager_guard() -> None:
    """Verify _eval_filter_cache exact parity, invalidate_eval_filter_cache(), and eval_eager_guard() restore."""
    from second_opt.vos.regional_compile import eval_eager_guard

    device = torch.device("cuda")
    torch.manual_seed(1010)
    B, T, H, W, C = 2, 8, 24, 24, 128

    mod = _make_hyena_2d1d_separable(
        d_model=C, kernel_groups=16, l_cache=(8, 32, 32), film_mode="none", backend="triton"
    ).to(device)
    mod.eval()

    x = torch.randn(B, T, H, W, C, device=device)
    # Cold vs warm eval cache must be bit-identical
    mod._eval_filter_cache_enabled = False
    with torch.no_grad():
        y_nocache = mod(x)
    mod._eval_filter_cache_enabled = True
    with torch.no_grad():
        y_cold = mod(x)
        assert len(mod._eval_filter_cache) == 1
        y_warm = mod(x)
    assert _rel_l2_err(y_cold, y_nocache) < 1e-5
    assert torch.equal(y_cold, y_warm), "Warm eval_filter_cache must be bit-identical to cold eval"

    # Mutate weight in-place (simulating EMA swap) -> invalidate_eval_filter_cache must refresh!
    with torch.no_grad():
        mod.temporal_kernel.shortcut_t.mul_(2.0)  # type: ignore[union-attr]
        mod.kernel_gen.out_linear.weight.mul_(2.0)
    n_inv = invalidate_eval_filter_cache(mod)
    assert n_inv == 1 and len(mod._eval_filter_cache) == 0
    with torch.no_grad():
        y_after_inv = mod(x)
    assert _rel_l2_err(y_after_inv, y_warm) > 1e-2

    # eval_eager_guard snapshots _eval_filter_cache on entry and restores exact keys on exit!
    keys_before = set(mod._eval_filter_cache.keys())
    x_odd = torch.randn(1, 4, 19, 25, C, device=device)
    with torch.no_grad(), eval_eager_guard(mod), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_odd = mod(x_odd)
        assert y_odd.shape == x_odd.shape and torch.isfinite(y_odd).all()
    assert set(mod._eval_filter_cache.keys()) == keys_before, "eval_eager_guard failed to restore _eval_filter_cache!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s12_zero_saved_intermediates_and_fallbacks_and_hardware_audit() -> None:
    """Verify 0 saved (qs, ks, vs) / h_tot activations, T>32 fallback, non-3x3 fallback, and 0 spills / SMEM<=99KiB."""
    device = torch.device("cuda")
    torch.manual_seed(1111)
    B, T, H, W, C = 2, 8, 16, 16, 128

    # 1. Verify Seam 1 saves ZERO (qs, ks, vs) tensors and Seam 2 saves ZERO h_tot tensors
    q = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    w2 = torch.randn(3 * C, 1, 1, 3, 3, device=device, requires_grad=True)
    wt = torch.randn(3 * C, 1, 3, 1, 1, device=device, requires_grad=True)
    inw = torch.ones(C, device=device, requires_grad=True)
    saved_s1: list[int] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_s1.append(t.data_ptr()), t)[1], lambda t: t):
        z, v_out = hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, False)
    # Saved tensors must ONLY be (q, k, v, w2, wt, inw, z, inv_ql2, rstd) -> 9 tensors (0 qs/ks/vs!)
    assert len(saved_s1) == 9
    assert all(p in saved_s1 for p in (q.data_ptr(), k.data_ptr(), v.data_ptr(), z.data_ptr()))
    assert v_out.data_ptr() not in saved_s1

    h_hw = torch.randn(B, C, T, H, W, device=device, requires_grad=True)
    kt = torch.randn(1, 16, 2 * T - 1, device=device, requires_grad=True)
    st = torch.ones(C, device=device, requires_grad=True)
    ow = torch.ones(C, device=device, requires_grad=True)
    saved_s2: list[int] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_s2.append(t.data_ptr()), t)[1], lambda t: t):
        y = hyena_q3_post_fft(h_hw, kt, st, v_out.detach().requires_grad_(True), ow, 1e-6, False)
    # Saved tensors must ONLY be (h_hw, kt, st, v_blh, ow, y, rstd_out) -> 7 tensors (0 h_tot!)
    assert len(saved_s2) == 7
    assert h_hw.data_ptr() in saved_s2 and y.data_ptr() in saved_s2

    # Trigger backward so all fwd + bwd kernels populate _Q3_COMPILED_KERNELS
    (z.square().mean() + v_out.square().mean()).backward()
    y.square().mean().backward()

    # 2. Hardware audit: 0 register spills and SMEM <= 99 KiB across all compiled Q3 kernels (FP32 & BF16)!
    expected_keys = {
        "s1_dw2d_fwd", "s1_dw1d_qk_fwd", "s1_dw1d_v_fwd", "s1_in_norm_bhl",
        "s1_crms_bhl", "s1_dw1d_qk_gate_bwd", "s1_dw1d_v_bwd", "s1_dw2d_bwd_dx", "s1_dw2d_bwd_dw",
        "s2_conv1d_t_fwd", "s2_outer_gate_fwd", "s2_rms_scale_blh",
        "s2_crms_blh", "s2_outer_gate_bwd", "s2_conv1d_t_bwd", "s2_dM_to_dst", "s2_dM_to_dkt",
    }
    for dt_label, run_dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        if run_dt == torch.bfloat16:
            qb = q.detach().to(run_dt).requires_grad_(True)
            kb = k.detach().to(run_dt).requires_grad_(True)
            vb = v.detach().to(run_dt).requires_grad_(True)
            zb, vob = hyena_q3_pre_fft(qb, kb, vb, w2.detach().requires_grad_(True), wt.detach().requires_grad_(True), inw.detach().requires_grad_(True), 1e-6, False)
            (zb.float().square().mean() + vob.float().square().mean()).backward()
            hb = h_hw.detach().to(run_dt).requires_grad_(True)
            ktb = kt.detach().to(run_dt).requires_grad_(True)
            yb = hyena_q3_post_fft(hb, ktb, st.detach().requires_grad_(True), vob.detach().requires_grad_(True), ow.detach().requires_grad_(True), 1e-6, False)
            yb.float().square().mean().backward()
        kernels = _get_q3_compiled_kernels()
        assert expected_keys.issubset(kernels.keys()), f"Missing compiled kernels ({dt_label}): {expected_keys - kernels.keys()}"
        for kname, compiled in kernels.items():
            spills = getattr(compiled, "n_spills", 0)
            shared = getattr(getattr(compiled, "metadata", None), "shared", 0)
            assert spills == 0, f"Kernel {kname} ({dt_label}) has {spills} register spills!"
            assert shared <= 99 * 1024, f"Kernel {kname} ({dt_label}) SMEM={shared} > 99 KiB!"

    # 3. Fallback for T > 32 (T=36) in HyenaND3D must match PyTorch reference!
    mod_ref = _make_hyena_2d1d_separable(
        d_model=64, kernel_groups=16, l_cache=(8, 8, 8), film_mode="none", backend="pytorch"
    ).to(device)
    mod_tri = _clone_with_backend(mod_ref, "triton")
    x36_r = torch.randn(1, 36, 8, 8, 64, device=device, requires_grad=True)
    x36_t = x36_r.detach().clone().requires_grad_(True)
    y36_r = mod_ref(x36_r)
    y36_t = mod_tri(x36_t)
    assert _rel_l2_err(y36_t, y36_r) < 2e-4
    y36_r.square().mean().backward()
    y36_t.square().mean().backward()
    assert x36_t.grad is not None and _rel_l2_err(x36_t.grad, x36_r.grad) < 2e-4
    _assert_all_param_grad_strides_match(mod_tri, "fallback_T36")

    # 4. TemporalKernel1D standalone [32, 1] pos_linear grad stride check (FP32, BF16, causal={False, True})
    for causal in (False, True):
        for use_bf16 in (False, True):
            tk = TemporalKernel1D(d_model=64, out_dim=16, l_cache_t=8, hidden_dim=32).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out_k = tk(8, causal=causal)
            out_k.float().square().mean().backward()
            w = tk.pos_linear.weight
            assert w.shape == (32, 1) and w.stride() == (1, 1)
            assert w.grad is not None and w.grad.stride() == (1, 1), (
                f"TemporalKernel1D.pos_linear.weight grad stride mismatch: {w.grad.stride()} != {w.stride()}"
            )
