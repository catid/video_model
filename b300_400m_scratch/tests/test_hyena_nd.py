"""Comprehensive unit, parity, torch.compile, and partitioning tests for HyenaND3D & FlashAttention3D.

Run on B300 GPU 2:
    CUDA_VISIBLE_DEVICES=2 /home/catid/second/.venv/bin/pytest -v tests/test_hyena_nd.py
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import (
    FlashAttention3D,
    MemoryCrossAttention3D,
    build_3d_rope_cos_sin,
    resolve_3d_rope_dims,
    set_fov_norm_rope,
)
from second_opt.vos.hyena_nd import (
    BlockAlignedGaussianMask3D,
    BlockDiagonalLearnableOmegaSIREN3D,
    HyenaND3D,
)


def _rel_l2_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    if denom < 1e-12:
        return diff
    return diff / denom


def _clone_module_with_backend(mod: nn.Module, backend: str) -> nn.Module:
    cloned = copy.deepcopy(mod)
    cloned.backend = backend  # type: ignore[attr-defined]
    return cloned


def _assert_hyena_fwd_bwd_parity(
    shape: tuple[int, int, int, int, int],
    *,
    l_cache: tuple[int, int, int] | None = None,
    film_mode: str = "prompt_fg",
    causal_temporal: bool = False,
    spatial_temporal_mode: str = "3d",
    kernel_groups: int = 0,
    short_conv_mode: str = "3d",
    save_fft_cache: bool = True,
    out_linear_lr_scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
    use_autocast_bf16: bool = False,
    rel_tol_out: float = 1e-4,
    rel_tol_grad: float = 1e-4,
    with_prompt_mask: bool = False,
    with_external_cond: bool = False,
) -> tuple[float, float, float]:
    """Compare HyenaND3D(backend='triton') vs HyenaND3D(backend='pytorch') in forward + backward."""
    device = torch.device("cuda")
    B, T, H, W, C = shape
    cache = l_cache if l_cache is not None else (T, H, W)
    torch.manual_seed(42)

    mod_ref = HyenaND3D(
        d_model=C,
        l_cache=cache,
        kernel_hidden_dim=64,
        kernel_num_layers=3,
        num_blocks=8,
        film_mode=film_mode,  # type: ignore[arg-type]
        causal_temporal=causal_temporal,
        spatial_temporal_mode=spatial_temporal_mode,  # type: ignore[arg-type]
        kernel_groups=kernel_groups,
        short_conv_mode=short_conv_mode,  # type: ignore[arg-type]
        save_fft_cache=save_fft_cache,
        out_linear_lr_scale=out_linear_lr_scale,
        backend="pytorch",
    ).to(device=device, dtype=dtype)
    # Give FiLM non-zero weights so FiLM gradients and per-sample kernels are exercised!
    if mod_ref.kernel_gen.film_mlp is not None:
        with torch.no_grad():
            nn.init.normal_(mod_ref.kernel_gen.film_mlp[2].weight, std=0.05)
    if mod_ref.temporal_kernel is not None and mod_ref.temporal_kernel.film_mlp is not None:
        with torch.no_grad():
            nn.init.normal_(mod_ref.temporal_kernel.film_mlp[2].weight, std=0.05)

    mod_tri = _clone_module_with_backend(mod_ref, "triton")

    x_ref = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(shape, device=device, dtype=dtype)

    prompt_mask = None
    if with_prompt_mask:
        prompt_mask = (torch.rand(B, 1, H * 2, W * 2, device=device) > 0.65).float()

    cond_ref = None
    cond_tri = None
    if with_external_cond:
        cond_ref = torch.randn(B, C, device=device, dtype=dtype, requires_grad=True)
        cond_tri = cond_ref.detach().clone().requires_grad_(True)

    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_autocast_bf16 else torch.autocast("cuda", enabled=False)
    with ctx:
        y_ref = mod_ref(x_ref, prompt_mask=prompt_mask, conditioning=cond_ref)
        y_tri = mod_tri(x_tri, prompt_mask=prompt_mask, conditioning=cond_tri)

    if use_autocast_bf16:
        assert y_tri.dtype == torch.bfloat16, f"Expected BF16 output under autocast, got {y_tri.dtype}"
        assert y_ref.dtype == torch.bfloat16, f"Expected BF16 ref output under autocast, got {y_ref.dtype}"

    assert torch.isfinite(y_tri).all(), "Non-finite values in Triton forward output"
    out_err = _rel_l2_err(y_tri, y_ref)
    assert out_err < rel_tol_out, f"Forward parity failed: rel_l2={out_err:.3e} >= {rel_tol_out:.3e}"

    loss_ref = (y_ref.float() * dy.float()).sum()
    loss_tri = (y_tri.float() * dy.float()).sum()
    loss_ref.backward()
    loss_tri.backward()

    assert x_tri.grad is not None and torch.isfinite(x_tri.grad).all()
    dx_err = _rel_l2_err(x_tri.grad, x_ref.grad)
    assert dx_err < rel_tol_grad, f"dx parity failed: rel_l2={dx_err:.3e} >= {rel_tol_grad:.3e}"

    if with_external_cond:
        assert cond_tri is not None and cond_tri.grad is not None and cond_ref is not None and cond_ref.grad is not None
        dc_err = _rel_l2_err(cond_tri.grad, cond_ref.grad)
        assert dc_err < rel_tol_grad, f"d_cond parity failed: rel_l2={dc_err:.3e} >= {rel_tol_grad:.3e}"

    max_param_err = 0.0
    worst_name = ""
    for (n_r, p_r), (n_t, p_t) in zip(mod_ref.named_parameters(), mod_tri.named_parameters()):
        assert n_r == n_t
        assert p_r.grad is not None and p_t.grad is not None, f"Missing grad for {n_r}"
        assert torch.isfinite(p_t.grad).all(), f"Non-finite grad for {n_t}"
        err = _rel_l2_err(p_t.grad, p_r.grad)
        if err > max_param_err:
            max_param_err = err
            worst_name = n_r
        assert err < rel_tol_grad, f"Param grad parity failed on {n_r}: rel_l2={err:.3e} >= {rel_tol_grad:.3e}"

    return out_err, dx_err, max_param_err


# =============================================================================
# 1. HyenaND3D Triton vs PyTorch Forward + Backward Parity Tests
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg", "external"])
def test_hyena_triton_vs_pytorch_fp32_16x16(film_mode: str) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) on (B=2, T=8, H=16, W=16, C=64) [Triton 2D path]."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 16, 16, 64),
        film_mode=film_mode,
        with_prompt_mask=(film_mode == "prompt_fg"),
        with_external_cond=(film_mode == "external"),
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal_temporal", [False, True])
def test_hyena_triton_vs_pytorch_fp32_32x32(causal_temporal: bool) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) on (B=2, T=8, H=32, W=32, C=128) [Triton 2D path]."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 128),
        film_mode="prompt_fg",
        causal_temporal=causal_temporal,
        with_prompt_mask=True,
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_triton_vs_pytorch_fp32_64x64(film_mode: str) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) on (B=1, T=8, H=64, W=64, C=64) [cuFFT 2D + Triton Stage 2]."""
    _assert_hyena_fwd_bwd_parity(
        (1, 8, 64, 64, 64),
        film_mode=film_mode,
        with_prompt_mask=(film_mode == "prompt_fg"),
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_triton_vs_pytorch_fp32_2d_spatial_t1() -> None:
    """Batched 2D spatial mode (T=1, e.g., StreamHyena-Mem) fwd+bwd parity (<1e-4)."""
    _assert_hyena_fwd_bwd_parity(
        (4, 1, 32, 32, 64),
        l_cache=(1, 32, 32),
        film_mode="patch_mean",
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_bf16_autocast_stability_and_parity() -> None:
    """BF16 autocast preserves BF16 dtype (no F.normalize FP32 leak) with finite grads and tight parity."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 256),
        film_mode="prompt_fg",
        with_prompt_mask=True,
        use_autocast_bf16=True,
        rel_tol_out=1e-2,
        rel_tol_grad=2e-2,
    )


# =============================================================================
# 2. Mathematical Invariants: Exact Conv3D Parity, Causal Non-Leakage, FiLM Identity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_fftconv3d_matches_direct_conv3d() -> None:
    """Verify Triton 3-Stage 3D FFT-Conv matches exact spatial-domain F.conv3d with flipped kernel."""
    from second_opt.vos.hyena_nd import _hyena_fftconv3d_fwd_op

    device = torch.device("cuda")
    torch.manual_seed(7)
    B, C, T, H, W = 2, 16, 4, 8, 8
    KT, KH, KW = 2 * T - 1, 2 * H - 1, 2 * W - 1
    x = torch.randn(B, C, T, H, W, device=device, dtype=torch.float32)
    k = torch.randn(1, C, KT, KH, KW, device=device, dtype=torch.float32)

    y_fft = _hyena_fftconv3d_fwd_op(x, k, T - 1, H - 1, W - 1, 0)
    # Direct linear convolution = cross-correlation with flipped kernel at padding=(T-1, H-1, W-1)
    k_flip = k[0].flip(dims=(1, 2, 3)).unsqueeze(1)  # [C, 1, KT, KH, KW]
    y_direct = F.conv3d(x, k_flip, padding=(T - 1, H - 1, W - 1), groups=C)

    err = _rel_l2_err(y_fft, y_direct)
    assert err < 1e-5, f"FFT-Conv vs direct F.conv3d mismatch: rel_l2={err:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_hyena_causal_temporal_zero_future_leakage(backend: str) -> None:
    """Perturbing frame t=5 must produce zero change on frames t < 5 when causal_temporal=True."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    mod = HyenaND3D(
        d_model=64,
        l_cache=(8, 16, 16),
        film_mode="prompt_fg",
        causal_temporal=True,
        backend=backend,  # type: ignore[arg-type]
    ).to(device)
    with torch.no_grad():
        assert mod.kernel_gen.film_mlp is not None
        nn.init.normal_(mod.kernel_gen.film_mlp[2].weight, std=0.1)

    x1 = torch.randn(2, 8, 16, 16, 64, device=device)
    x2 = x1.clone()
    x2[:, 5:] = torch.randn_like(x2[:, 5:]) * 10.0
    pm = (torch.rand(2, 1, 16, 16, device=device) > 0.5).float()

    with torch.no_grad():
        y1 = mod(x1, prompt_mask=pm)
        y2 = mod(x2, prompt_mask=pm)

    past_diff = (y1[:, :5] - y2[:, :5]).abs().max().item()
    future_diff = (y1[:, 5:] - y2[:, 5:]).abs().max().item()
    assert past_diff < 1e-5, f"Causal leakage detected on t<5 ({backend}): max_diff={past_diff:.3e}"
    assert future_diff > 1e-2, f"Expected non-trivial response on t>=5 ({backend}): {future_diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_film_identity_start_and_shape_history_invariance() -> None:
    """At init, FiLM is exact identity (different cond -> identical kernel); shape-history invariant."""
    device = torch.device("cuda")
    torch.manual_seed(3)
    siren = BlockDiagonalLearnableOmegaSIREN3D(
        out_dim=64, l_cache=(8, 16, 16), film_cond_dim=64
    ).to(device)

    c1 = torch.randn(2, 64, device=device)
    c2 = torch.randn(2, 64, device=device) * 5.0
    k1, _ = siren((4, 8, 8), conditioning=c1, use_triton=True)
    k2, _ = siren((4, 8, 8), conditioning=c2, use_triton=True)
    assert (k1 - k2).abs().max().item() < 1e-6, "FiLM must be exact identity at initialization"

    # Shape-history invariance: run a larger shape, then verify original shape is bit-identical
    _ = siren((8, 16, 16), conditioning=c1, use_triton=True)
    k1_after, _ = siren((4, 8, 8), conditioning=c1, use_triton=True)
    assert torch.equal(k1, k1_after), "Kernel generator failed shape-history invariance"


# =============================================================================
# 3. FlashAttention3D & MemoryCrossAttention3D Parity & RoPE Tests
# =============================================================================


def test_3d_rope_dim_splits() -> None:
    assert resolve_3d_rope_dims(128) == (32, 48, 48)
    assert resolve_3d_rope_dims(64) == (16, 24, 24)
    assert resolve_3d_rope_dims(96) == (32, 32, 32)
    cos, sin = build_3d_rope_cos_sin((4, 8, 8), 128)
    assert cos.shape == (4 * 8 * 8, 64)
    assert sin.shape == (4 * 8 * 8, 64)
    assert torch.allclose(cos.square() + sin.square(), torch.ones_like(cos), atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_kv_heads", [None, 2])
@pytest.mark.parametrize("qk_norm", [True, False])
def test_flash_attention_3d_triton_vs_pytorch_fp32(n_kv_heads: int | None, qk_norm: bool) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) for FlashAttention3D (MHA & GQA, QK-Norm on/off, 3D-RoPE)."""
    device = torch.device("cuda")
    torch.manual_seed(17)
    B, T, H, W, C = 2, 4, 8, 8, 512

    fa_ref = FlashAttention3D(
        d_model=C,
        head_dim=128,
        n_kv_heads=n_kv_heads,
        qk_norm=qk_norm,
        default_grid_thw=(T, H, W),
        backend="pytorch",
    ).to(device)
    fa_tri = _clone_module_with_backend(fa_ref, "triton")

    x_ref = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, H, W, C, device=device)

    y_ref = fa_ref(x_ref)
    y_tri = fa_tri(x_tri)
    assert _rel_l2_err(y_tri, y_ref) < 1e-4

    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()
    assert _rel_l2_err(x_tri.grad, x_ref.grad) < 1e-4
    for (nr, pr), (nt, pt) in zip(fa_ref.named_parameters(), fa_tri.named_parameters()):
        assert nr == nt
        assert pr.grad is not None and pt.grad is not None
        assert _rel_l2_err(pt.grad, pr.grad) < 1e-4, f"FA3D grad mismatch on {nr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_memory_cross_attention_3d_triton_vs_pytorch() -> None:
    """Verify MemoryCrossAttention3D with temporal frame offsets (SAM2/Cutie memory bank)."""
    device = torch.device("cuda")
    torch.manual_seed(23)
    B, C = 2, 256
    mca_ref = MemoryCrossAttention3D(
        d_model=C, d_mem=C, head_dim=64, n_kv_heads=2, qk_norm=True, use_3d_rope=True, backend="pytorch"
    ).to(device)
    mca_tri = _clone_module_with_backend(mca_ref, "triton")

    xq_ref = torch.randn(B, 1, 16, 16, C, device=device, requires_grad=True)
    xm_ref = torch.randn(B, 4, 16, 16, C, device=device, requires_grad=True)
    xq_tri = xq_ref.detach().clone().requires_grad_(True)
    xm_tri = xm_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(xq_ref)

    yq_ref = mca_ref(xq_ref, xm_ref, q_t_offset=5, mem_t_offset=1)
    yq_tri = mca_tri(xq_tri, xm_tri, q_t_offset=5, mem_t_offset=1)
    assert _rel_l2_err(yq_tri, yq_ref) < 1e-4

    (yq_ref * dy).sum().backward()
    (yq_tri * dy).sum().backward()
    assert _rel_l2_err(xq_tri.grad, xq_ref.grad) < 1e-4
    assert _rel_l2_err(xm_tri.grad, xm_ref.grad) < 1e-4


# =============================================================================
# 4. torch.compile End-to-End Hybrid Stack Test (BF16 Autocast on B300)
# =============================================================================


class _HybridVOSMiniStack(nn.Module):
    def __init__(self, d_model: int, grid_thw: tuple[int, int, int]) -> None:
        super().__init__()
        self.hyena = HyenaND3D(d_model=d_model, l_cache=grid_thw, film_mode="prompt_fg", backend="triton")
        self.attn = FlashAttention3D(d_model=d_model, head_dim=128, default_grid_thw=grid_thw, backend="triton")

    def forward(self, x: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.hyena(x, prompt_mask=prompt_mask)
        x = x + self.attn(x)
        return x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_torch_compile_hybrid_hyena_plus_fa3d_bf16() -> None:
    """Verify fullgraph/zero-complex64-error torch.compile forward + backward in BF16 autocast."""
    device = torch.device("cuda")
    torch.manual_seed(99)
    B, T, H, W, C = 2, 8, 16, 16, 256
    stack = _HybridVOSMiniStack(C, (T, H, W)).to(device)
    compiled = torch.compile(stack)

    x = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.6).float()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = compiled(x, pm)
        loss = y.float().square().mean()
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in stack.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad under torch.compile for {name}"


# =============================================================================
# 5. Parameter Partitioning Coverage Tests (100% Exact, Zero Duplicates)
# =============================================================================


@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_param_group_tags_complete_partition(film_mode: str) -> None:
    mod = HyenaND3D(d_model=256, l_cache=(8, 16, 16), film_mode=film_mode)  # type: ignore[arg-type]
    tags = mod.hyena_param_group_tags(prefix="blocks.0.mixer")

    mat_entries = tags["matrix_params"]
    assert len(mat_entries) == 4
    mat_names = [n for n, _, _ in mat_entries]
    assert mat_names == [
        "blocks.0.mixer.wq.weight",
        "blocks.0.mixer.wk.weight",
        "blocks.0.mixer.wv.weight",
        "blocks.0.mixer.wo.weight",
    ]
    for _n, p, m in mat_entries:
        assert isinstance(m, nn.Linear)
        assert p.ndim == 2 and p.shape == (256, 256)

    # Verify siren pos lr_scale & film_wd metadata
    expected_lr_scale = 1.0 / (2.0 * math.pi * mod.kernel_gen.omega_0_max)
    assert math.isclose(tags["siren_pos_lr_scale"], expected_lr_scale, rel_tol=1e-7)
    assert math.isclose(tags["film_weight_decay"], 5e-3, rel_tol=1e-7)
    assert len(tags["aux_siren_pos"]) == 2
    assert len(tags["aux_decay"]) == 1
    assert tags["aux_decay"][0][0].endswith("kernel_gen.out_linear.weight")
    if film_mode == "none":
        assert len(tags["aux_film_wd"]) == 0
    else:
        assert len(tags["aux_film_wd"]) == 2

    # 100% coverage & zero duplicates across all 5 buckets
    all_tagged = (
        [p for _, p, _ in mat_entries]
        + [p for _, p in tags["aux_siren_pos"]]
        + [p for _, p in tags["aux_no_wd"]]
        + [p for _, p in tags["aux_film_wd"]]
        + [p for _, p in tags["aux_decay"]]
    )
    tagged_ids = [id(p) for p in all_tagged]
    assert len(tagged_ids) == len(set(tagged_ids)), "Duplicate parameter across buckets!"
    assert set(tagged_ids) == {id(p) for p in mod.parameters()}, "Missing or extra parameters!"


def test_attention_param_group_tags_complete_partition() -> None:
    for cls in (FlashAttention3D, MemoryCrossAttention3D):
        mod = cls(d_model=256, head_dim=64, n_kv_heads=2, qk_norm=True)
        tags = mod.attention_param_group_tags(prefix="blocks.3.attn")
        assert len(tags["matrix_params"]) == 4
        assert len(tags["aux_no_wd"]) == 2
        all_tagged = [p for _, p, _ in tags["matrix_params"]] + [p for _, p in tags["aux_no_wd"]]
        ids = [id(p) for p in all_tagged]
        assert len(ids) == len(set(ids))
        assert set(ids) == {id(p) for p in mod.parameters()}


# =============================================================================
# 6. Triton v3: Factorized 2D-HW + Exact 1D-T, kernel_groups, short_conv_mode,
#    save_fft_cache, out_linear_lr_scale, and FlashAttention3D NoPE / 2D-RoPE / Registers
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("spatial_temporal_mode", ["2d_plus_1d_bidir", "2d_plus_1d_causal"])
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_2d_plus_1d_fp32_32x32(spatial_temporal_mode: str, film_mode: str) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) for Single-CTA 2D-HW + 1D-T at 32x32 (64x64 Nyquist)."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 128),
        film_mode=film_mode,
        spatial_temporal_mode=spatial_temporal_mode,
        with_prompt_mask=(film_mode == "prompt_fg"),
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(2, 8, 16, 16, 64), (1, 8, 64, 64, 64)])
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_2d_plus_1d_fp32_16x16_and_64x64(
    shape: tuple[int, int, int, int, int], film_mode: str
) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) for 2D-HW + 1D-T at 16x16 (small CTA) & 64x64 (cuFFT)."""
    _assert_hyena_fwd_bwd_parity(
        shape,
        film_mode=film_mode,
        spatial_temporal_mode="2d_plus_1d_bidir",
        with_prompt_mask=(film_mode == "prompt_fg"),
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["triton", "pytorch"])
@pytest.mark.parametrize("short_conv_mode", ["3d", "separable", "none"])
def test_hyena_2d_plus_1d_causal_zero_future_leakage(backend: str, short_conv_mode: str) -> None:
    """2d_plus_1d_causal must have zero future leakage (<1e-5) on t < 5 when perturbing t >= 5."""
    device = torch.device("cuda")
    torch.manual_seed(31)
    mod = HyenaND3D(
        d_model=64,
        l_cache=(8, 16, 16),
        film_mode="prompt_fg",
        spatial_temporal_mode="2d_plus_1d_causal",
        short_conv_mode=short_conv_mode,  # type: ignore[arg-type]
        backend=backend,  # type: ignore[arg-type]
    ).to(device)
    with torch.no_grad():
        assert mod.kernel_gen.film_mlp is not None
        nn.init.normal_(mod.kernel_gen.film_mlp[2].weight, std=0.1)
        assert mod.temporal_kernel is not None and mod.temporal_kernel.film_mlp is not None
        nn.init.normal_(mod.temporal_kernel.film_mlp[2].weight, std=0.1)

    x1 = torch.randn(2, 8, 16, 16, 64, device=device)
    x2 = x1.clone()
    x2[:, 5:] = torch.randn_like(x2[:, 5:]) * 10.0
    pm = (torch.rand(2, 1, 16, 16, device=device) > 0.5).float()

    with torch.no_grad():
        y1 = mod(x1, prompt_mask=pm)
        y2 = mod(x2, prompt_mask=pm)

    past_diff = (y1[:, :5] - y2[:, :5]).abs().max().item()
    future_diff = (y1[:, 5:] - y2[:, 5:]).abs().max().item()
    assert past_diff < 1e-5, f"Causal leakage ({backend}, {short_conv_mode}): max_diff={past_diff:.3e}"
    assert future_diff > 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("spatial_temporal_mode", ["2d_plus_1d_bidir", "2d_plus_1d_causal"])
def test_hyena_2d_plus_1d_temporal_length_generalization_t8_to_t16(spatial_temporal_mode: str) -> None:
    """Model built with l_cache=(8, 16, 16) generalizes cleanly to T=16 with exact parity (<1e-4)."""
    _assert_hyena_fwd_bwd_parity(
        (2, 16, 16, 16, 64),
        l_cache=(8, 16, 16),
        film_mode="none",
        spatial_temporal_mode=spatial_temporal_mode,
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_2d_plus_1d_bf16_autocast_parity() -> None:
    """BF16 autocast parity and dtype preservation for 2D-HW + 1D-T at 32x32."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 256),
        film_mode="prompt_fg",
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        with_prompt_mask=True,
        use_autocast_bf16=True,
        rel_tol_out=1e-2,
        rel_tol_grad=2e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("spatial_temporal_mode", ["3d", "2d_plus_1d_bidir"])
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_kernel_groups_fp32_parity(spatial_temporal_mode: str, film_mode: str) -> None:
    """Grouped long kernels (kernel_groups=16 on C=64, 4x sharing) exact FP32 fwd+bwd parity (<1e-4)."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 64),
        film_mode=film_mode,
        spatial_temporal_mode=spatial_temporal_mode,
        kernel_groups=16,
        with_prompt_mask=(film_mode == "prompt_fg"),
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("short_conv_mode", ["3d", "separable", "spatial_2d", "none"])
def test_hyena_short_conv_modes_fp32_parity(short_conv_mode: str) -> None:
    """All 4 short_conv_mode variants match PyTorch FP32 reference in fwd+bwd (<1e-4)."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 16, 16, 64),
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode=short_conv_mode,
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyena_save_fft_cache_toggle_parity() -> None:
    """3D mode save_fft_cache=True vs False matches PyTorch reference (<1e-4 FP32, <1e-2 BF16)."""
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 64),
        film_mode="none",
        spatial_temporal_mode="3d",
        save_fft_cache=True,
        rel_tol_out=1e-4,
        rel_tol_grad=1e-4,
    )
    _assert_hyena_fwd_bwd_parity(
        (2, 8, 32, 32, 64),
        film_mode="none",
        spatial_temporal_mode="3d",
        save_fft_cache=False,
        use_autocast_bf16=True,
        rel_tol_out=1e-2,
        rel_tol_grad=2e-2,
    )


@pytest.mark.parametrize("spatial_temporal_mode", ["3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"])
@pytest.mark.parametrize("short_conv_mode", ["3d", "separable", "spatial_2d", "none"])
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_param_group_tags_all_v3_modes(
    spatial_temporal_mode: str, short_conv_mode: str, film_mode: str
) -> None:
    """100% disjoint param partitioning + out_linear_lr_scale tagging across all v3 modes."""
    mod = HyenaND3D(
        d_model=128,
        l_cache=(8, 16, 16),
        film_mode=film_mode,  # type: ignore[arg-type]
        spatial_temporal_mode=spatial_temporal_mode,  # type: ignore[arg-type]
        short_conv_mode=short_conv_mode,  # type: ignore[arg-type]
        kernel_groups=32,
        out_linear_lr_scale=0.5,
    )
    tags = mod.hyena_param_group_tags(prefix="trunk.0.mixer")
    assert math.isclose(tags["out_linear_lr_scale"], 0.5, rel_tol=1e-7)
    assert math.isclose(getattr(mod.kernel_gen.out_linear.weight, "_lr_scale"), 0.5, rel_tol=1e-7)
    if spatial_temporal_mode != "3d":
        assert mod.temporal_kernel is not None
        assert math.isclose(getattr(mod.temporal_kernel.out_linear.weight, "_lr_scale"), 0.5, rel_tol=1e-7)
        assert len(tags["aux_siren_pos"]) == 4
        assert len(tags["aux_decay"]) == 2
    else:
        assert len(tags["aux_siren_pos"]) == 2
        assert len(tags["aux_decay"]) == 1

    all_tagged = (
        [p for _, p, _ in tags["matrix_params"]]
        + [p for _, p in tags["aux_siren_pos"]]
        + [p for _, p in tags["aux_no_wd"]]
        + [p for _, p in tags["aux_film_wd"]]
        + [p for _, p in tags["aux_decay"]]
    )
    ids = [id(p) for p in all_tagged]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in mod.parameters()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rope_mode", ["none", "2d_spatial", "3d"])
@pytest.mark.parametrize("qk_norm", [True, False])
def test_flash_attention_3d_rope_modes_and_registers_fp32(rope_mode: str, qk_norm: bool) -> None:
    """Exact FP32 fwd+bwd parity (<1e-4) for FlashAttention3D NoPE, 2D-Spatial-RoPE (0,64,64), and 4 registers."""
    device = torch.device("cuda")
    torch.manual_seed(53)
    B, T, H, W, C = 2, 4, 8, 8, 256
    n_reg = 4

    fa_ref = FlashAttention3D(
        d_model=C,
        head_dim=128,
        qk_norm=qk_norm,
        rope_mode=rope_mode,
        default_grid_thw=(T, H, W),
        backend="pytorch",
    ).to(device)
    if rope_mode == "2d_spatial":
        assert fa_ref.rope_dims == (0, 64, 64)
        assert fa_ref.use_3d_rope and not fa_ref.temporal_rope
    elif rope_mode == "none":
        assert not fa_ref.use_3d_rope and fa_ref.rope_dims == (0, 0, 0)
    else:
        assert fa_ref.rope_dims == (32, 48, 48)

    fa_tri = _clone_module_with_backend(fa_ref, "triton")
    L = n_reg + T * H * W
    x_ref = torch.randn(B, L, C, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, C, device=device)

    grid_arg = None if rope_mode == "none" else (T, H, W)
    y_ref = fa_ref(x_ref, grid_thw=grid_arg, n_prefix_tokens=n_reg)
    y_tri = fa_tri(x_tri, grid_thw=grid_arg, n_prefix_tokens=n_reg)
    assert _rel_l2_err(y_tri, y_ref) < 1e-4

    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()
    assert _rel_l2_err(x_tri.grad, x_ref.grad) < 1e-4
    for (nr, pr), (nt, pt) in zip(fa_ref.named_parameters(), fa_tri.named_parameters()):
        assert nr == nt and pr.grad is not None and pt.grad is not None
        assert _rel_l2_err(pt.grad, pr.grad) < 1e-4, f"FA3D ({rope_mode}) grad mismatch on {nr}"

    # Verify exact temporal permutation invariance for 2d_spatial and none!
    if rope_mode in ("2d_spatial", "none"):
        with torch.no_grad():
            x5 = torch.randn(B, T, H, W, C, device=device)
            perm = torch.tensor([2, 0, 3, 1], device=device)
            y_orig = fa_tri(x5)
            y_perm = fa_tri(x5[:, perm])
            assert _rel_l2_err(y_perm, y_orig[:, perm]) < 1e-5, (
                f"Expected exact temporal shift invariance for rope_mode={rope_mode}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rope_mode", ["none", "2d_spatial"])
def test_memory_cross_attention_3d_nope_and_2d_spatial(rope_mode: str) -> None:
    """Verify MemoryCrossAttention3D fused Triton path for rope_mode='none' & '2d_spatial'."""
    device = torch.device("cuda")
    torch.manual_seed(61)
    B, C = 2, 256
    mca_ref = MemoryCrossAttention3D(
        d_model=C, d_mem=C, head_dim=64, n_kv_heads=2, qk_norm=True, rope_mode=rope_mode, backend="pytorch"
    ).to(device)
    mca_tri = _clone_module_with_backend(mca_ref, "triton")
    xq_ref = torch.randn(B, 1, 8, 8, C, device=device, requires_grad=True)
    xm_ref = torch.randn(B, 4, 8, 8, C, device=device, requires_grad=True)
    xq_tri = xq_ref.detach().clone().requires_grad_(True)
    xm_tri = xm_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(xq_ref)

    yq_ref = mca_ref(xq_ref, xm_ref, q_t_offset=5, mem_t_offset=1)
    yq_tri = mca_tri(xq_tri, xm_tri, q_t_offset=5, mem_t_offset=1)
    assert _rel_l2_err(yq_tri, yq_ref) < 1e-4
    (yq_ref * dy).sum().backward()
    (yq_tri * dy).sum().backward()
    assert _rel_l2_err(xq_tri.grad, xq_ref.grad) < 1e-4
    assert _rel_l2_err(xm_tri.grad, xm_ref.grad) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_torch_compile_v3_2d_plus_1d_and_nope_2ds_rope_bf16() -> None:
    """Verify torch.compile BF16 fwd+bwd for 2D+1D Hyena (grouped + separable) + 2D-Spatial-RoPE + NoPE + 4 Regs."""

    class _Gen3HybridMiniStack(nn.Module):
        def __init__(self, d_model: int, grid_thw: tuple[int, int, int]) -> None:
            super().__init__()
            self.hyena = HyenaND3D(
                d_model=d_model,
                l_cache=grid_thw,
                film_mode="prompt_fg",
                spatial_temporal_mode="2d_plus_1d_bidir",
                short_conv_mode="separable",
                kernel_groups=64,
                out_linear_lr_scale=0.5,
                backend="triton",
            )
            self.attn_2ds = FlashAttention3D(
                d_model=d_model, head_dim=128, rope_mode="2d_spatial", default_grid_thw=grid_thw, backend="triton"
            )
            self.attn_nope = FlashAttention3D(
                d_model=d_model, head_dim=128, rope_mode="none", default_grid_thw=grid_thw, backend="triton"
            )
            self.regs = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)

        def forward(self, x: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
            B, T, H, W, C = x.shape
            x = x + self.hyena(x, prompt_mask=prompt_mask)
            regs = self.regs.to(x.dtype).expand(B, -1, -1)
            seq = torch.cat((regs, x.reshape(B, T * H * W, C)), dim=1)
            seq = seq + self.attn_2ds(seq, grid_thw=(T, H, W), n_prefix_tokens=4)
            seq = seq + self.attn_nope(seq)
            return seq[:, 4:].view(B, T, H, W, C)

    device = torch.device("cuda")
    torch.manual_seed(101)
    B, T, H, W, C = 2, 8, 32, 32, 256
    stack = _Gen3HybridMiniStack(C, (T, H, W)).to(device)
    compiled = torch.compile(stack)

    x = torch.randn(B, T, H, W, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.6).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = compiled(x, pm)
        loss = y.float().square().mean()
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in stack.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad under compile for {name}"


# =============================================================================
# Gen 4 Hooks: HymbaVOS-Parallel (d_in, use_out_proj=False, CLA-2, ValueResid) & FOV-Norm RoPE
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("film_mode", ["none", "prompt_fg"])
def test_hyena_nd3d_gen4_hymba_hooks_d_in_and_no_out_proj(film_mode: str) -> None:
    """Verify HyenaND3D(d_in != d_model, use_out_proj=False) Triton vs PyTorch parity & param tagging."""
    device = torch.device("cuda")
    torch.manual_seed(201)
    B, T, H, W = 2, 4, 8, 8
    d_in, d_h = 96, 64

    hy_ref = HyenaND3D(
        d_model=d_h,
        d_in=d_in,
        use_out_proj=False,
        l_cache=(T, H, W),
        film_mode=film_mode,
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=8,
        short_conv_mode="separable",
        backend="pytorch",
    ).to(device)
    assert hy_ref.wo is None
    tags = hy_ref.hyena_param_group_tags("h")
    assert [n for n, _, _ in tags["matrix_params"]] == ["h.wq.weight", "h.wk.weight", "h.wv.weight"]
    assert all(p.shape == (d_h, d_in) for _, p, _ in tags["matrix_params"])

    hy_tri = _clone_module_with_backend(hy_ref, "triton")
    x_ref = torch.randn(B, T, H, W, d_in, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    pm = (torch.rand(B, 1, H, W, device=device) > 0.5).float() if film_mode == "prompt_fg" else None
    dy = torch.randn(B, T, H, W, d_h, device=device)

    y_ref = hy_ref(x_ref, prompt_mask=pm)
    y_tri = hy_tri(x_tri, prompt_mask=pm)
    assert y_tri.shape == (B, T, H, W, d_h)
    assert _rel_l2_err(y_tri, y_ref) < 1e-4

    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()
    assert _rel_l2_err(x_tri.grad, x_ref.grad) < 1e-4
    for (nr, pr), (nt, pt) in zip(hy_ref.named_parameters(), hy_tri.named_parameters()):
        assert nr == nt and pr.grad is not None and pt.grad is not None
        assert _rel_l2_err(pt.grad, pr.grad) < 1e-4, f"Hyena Hymba hook grad mismatch on {nr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rope_mode", ["2d_spatial", "none"])
def test_flash_attention_3d_gen4_hymba_cla2_and_value_resid(rope_mode: str) -> None:
    """Verify FlashAttention3D CLA-2 producer/consumer + ResFormer v0_resid + d_in + use_out_proj=False."""
    device = torch.device("cuda")
    torch.manual_seed(207)
    B, T, H, W = 2, 4, 8, 8
    d_in, d_a, head_dim = 192, 128, 64
    n_prefix = 8
    L = n_prefix + T * H * W

    # Layer 0: KV producer (no v0_resid)
    l0_ref = FlashAttention3D(
        d_model=d_a,
        d_in=d_in,
        use_out_proj=False,
        has_kv_proj=True,
        head_dim=head_dim,
        qk_norm=True,
        rope_mode=rope_mode,
        default_grid_thw=(T, H, W),
        backend="pytorch",
    ).to(device)
    # Layer 1: CLA-2 KV consumer (has_kv_proj=False -> wk=wv=k_norm_w=None!)
    l1_ref = FlashAttention3D(
        d_model=d_a,
        d_in=d_in,
        use_out_proj=False,
        has_kv_proj=False,
        head_dim=head_dim,
        qk_norm=True,
        rope_mode=rope_mode,
        default_grid_thw=(T, H, W),
        backend="pytorch",
    ).to(device)
    # Layer 2: KV producer WITH ResFormer value residual from Layer 0
    l2_ref = FlashAttention3D(
        d_model=d_a,
        d_in=d_in,
        use_out_proj=False,
        has_kv_proj=True,
        head_dim=head_dim,
        qk_norm=True,
        rope_mode=rope_mode,
        default_grid_thw=(T, H, W),
        backend="pytorch",
    ).to(device)
    v_logit_ref = nn.Parameter(torch.full((d_a // head_dim,), -1.5, device=device))

    # Verify zero unused parameters & clean tagging on odd CLA-2 consumer
    assert l1_ref.wk is None and l1_ref.wv is None and l1_ref.wo is None and l1_ref.k_norm_w is None
    t0 = l0_ref.attention_param_group_tags("l0")
    t1 = l1_ref.attention_param_group_tags("l1")
    assert [n for n, _, _ in t0["matrix_params"]] == ["l0.wq.weight", "l0.wk.weight", "l0.wv.weight"]
    assert [n for n, _, _ in t1["matrix_params"]] == ["l1.wq.weight"]
    assert [n for n, _ in t1["aux_no_wd"]] == ["l1.q_norm_w"]

    # Clone Triton counterparts
    l0_tri = _clone_module_with_backend(l0_ref, "triton")
    l1_tri = _clone_module_with_backend(l1_ref, "triton")
    l2_tri = _clone_module_with_backend(l2_ref, "triton")
    v_logit_tri = nn.Parameter(v_logit_ref.detach().clone())

    x0_ref = torch.randn(B, L, d_in, device=device, requires_grad=True)
    x1_ref = torch.randn(B, L, d_in, device=device, requires_grad=True)
    x2_ref = torch.randn(B, L, d_in, device=device, requires_grad=True)
    x0_tri = x0_ref.detach().clone().requires_grad_(True)
    x1_tri = x1_ref.detach().clone().requires_grad_(True)
    x2_tri = x2_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, d_a, device=device)

    grid = None if rope_mode == "none" else (T, H, W)

    o0_ref, kv0_ref = l0_ref(x0_ref, grid_thw=grid, n_prefix_tokens=n_prefix, return_kv=True)
    o1_ref = l1_ref(x1_ref, grid_thw=grid, n_prefix_tokens=n_prefix, external_kv=kv0_ref)
    o2_ref, kv2_ref = l2_ref(
        x2_ref,
        grid_thw=grid,
        n_prefix_tokens=n_prefix,
        return_kv=True,
        v0_resid=kv0_ref[1],
        v_resid_lambda=v_logit_ref,
    )

    o0_tri, kv0_tri = l0_tri(x0_tri, grid_thw=grid, n_prefix_tokens=n_prefix, return_kv=True)
    o1_tri = l1_tri(x1_tri, grid_thw=grid, n_prefix_tokens=n_prefix, external_kv=kv0_tri)
    o2_tri, kv2_tri = l2_tri(
        x2_tri,
        grid_thw=grid,
        n_prefix_tokens=n_prefix,
        return_kv=True,
        v0_resid=kv0_tri[1],
        v_resid_lambda=v_logit_tri,
    )

    assert o0_tri.shape == (B, L, d_a) and o1_tri.shape == (B, L, d_a) and o2_tri.shape == (B, L, d_a)
    assert _rel_l2_err(o0_tri, o0_ref) < 1e-4
    assert _rel_l2_err(o1_tri, o1_ref) < 1e-4
    assert _rel_l2_err(o2_tri, o2_ref) < 1e-4
    assert _rel_l2_err(kv2_tri[1], kv2_ref[1]) < 1e-4

    ((o0_ref + o1_ref + o2_ref) * dy).sum().backward()
    ((o0_tri + o1_tri + o2_tri) * dy).sum().backward()

    assert _rel_l2_err(x0_tri.grad, x0_ref.grad) < 1e-4
    assert _rel_l2_err(x1_tri.grad, x1_ref.grad) < 1e-4
    assert _rel_l2_err(x2_tri.grad, x2_ref.grad) < 1e-4
    assert v_logit_tri.grad is not None and _rel_l2_err(v_logit_tri.grad, v_logit_ref.grad) < 1e-4
    for mod_ref, mod_tri in ((l0_ref, l0_tri), (l1_ref, l1_tri), (l2_ref, l2_tri)):
        for (nr, pr), (nt, pt) in zip(mod_ref.named_parameters(), mod_tri.named_parameters()):
            assert nr == nt and pr.grad is not None and pt.grad is not None
            assert _rel_l2_err(pt.grad, pr.grad) < 1e-4, f"CLA-2 grad mismatch on {nr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fov_norm_rope_384_to_512_alignment_and_toggle() -> None:
    """Verify FOV-normalized spatial RoPE aligns 24x24 (384^2) -> 32x32 (512^2) and stays bit-identical at 32x32."""
    device = torch.device("cuda")
    # 1. Exact bit-identity at reference grid (8, 32, 32)
    c_raw, s_raw = build_3d_rope_cos_sin((8, 32, 32), 128, rope_mode="3d", ref_hw=None, device=device)
    c_fov, s_fov = build_3d_rope_cos_sin((8, 32, 32), 128, rope_mode="3d", ref_hw=(32, 32), device=device)
    assert torch.equal(c_raw, c_fov) and torch.equal(s_raw, s_fov)

    # 2. Exact FOV corner alignment between 24x24 (384^2) and 32x32 (512^2) when ref_hw=(32, 32)
    c24, s24 = build_3d_rope_cos_sin((4, 24, 24), 128, rope_mode="3d", ref_hw=(32, 32), device=device)
    c32, s32 = build_3d_rope_cos_sin((4, 32, 32), 128, rope_mode="3d", ref_hw=(32, 32), device=device)
    c24_g = c24.view(4, 24, 24, 64)
    c32_g = c32.view(4, 32, 32, 64)
    # All 4 FOV corners (0,0), (0,-1), (-1,0), (-1,-1) must match identically across resolutions!
    for y_i, x_i in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert torch.allclose(c24_g[:, y_i, x_i], c32_g[:, y_i, x_i], atol=1e-6)

    # 3. Module-level set_fov_norm_rope toggle across FlashAttention3D + MemoryCrossAttention3D
    torch.manual_seed(211)
    container = nn.ModuleDict(
        {
            "self_attn": FlashAttention3D(
                d_model=128, head_dim=64, rope_mode="3d", default_grid_thw=(4, 32, 32), backend="triton"
            ),
            "cross_attn": MemoryCrossAttention3D(
                d_model=128, head_dim=64, rope_mode="2d_spatial", backend="triton"
            ),
        }
    ).to(device)
    x24 = torch.randn(1, 4, 24, 24, 128, device=device)
    x32 = torch.randn(1, 4, 32, 32, 128, device=device)

    with torch.no_grad():
        y24_off = container["self_attn"](x24)
        y32_off = container["self_attn"](x32)
        ym_off = container["cross_attn"](x24[:, :1], x24)

    assert set_fov_norm_rope(container, True, ref_hw=(32, 32)) == 2
    with torch.no_grad():
        y24_on = container["self_attn"](x24)
        y32_on = container["self_attn"](x32)
        ym_on = container["cross_attn"](x24[:, :1], x24)

    # At 32x32 (reference grid), output is bit-identical; at 24x24, FOV-norm changes spatial coordinates!
    assert torch.equal(y32_on, y32_off)
    assert not torch.equal(y24_on, y24_off)
    assert not torch.equal(ym_on, ym_off)

    # Toggling back off restores exact original 24x24 outputs
    assert set_fov_norm_rope(container, False) == 2
    with torch.no_grad():
        assert torch.equal(container["self_attn"](x24), y24_off)
        assert torch.equal(container["cross_attn"](x24[:, :1], x24), ym_off)


# =============================================================================
# Gen 5: 384^2 (H=W=24, FH=48) & 320^2 (H=W=20, FH=40) Nyquist-64 Routing Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hw", [(24, 24), (20, 20), (28, 28)])
@pytest.mark.parametrize("st_mode", ["2d_plus_1d_bidir", "2d_plus_1d_causal", "3d"])
def test_hyena_nd3d_stage1_nonpow2_nyquist64_parity(hw: tuple[int, int], st_mode: str) -> None:
    """Verify 32 < FH <= 64 (384^2 H=24, 320^2 H=20, 448^2 H=28) alias-free Nyquist-64 fwd+bwd parity."""
    device = torch.device("cuda")
    torch.manual_seed(613)
    B, T, C = 2, 4, 128
    H, W = hw

    hy_ref = HyenaND3D(
        d_model=C,
        l_cache=(8, 32, 32),
        film_mode="none",
        spatial_temporal_mode=st_mode,
        kernel_groups=16,
        short_conv_mode="separable",
        backend="pytorch",
    ).to(device)
    hy_tri = _clone_module_with_backend(hy_ref, "triton")

    x_ref = torch.randn(B, T, H, W, C, device=device, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)

    y_ref = hy_ref(x_ref)
    y_tri = hy_tri(x_tri)
    assert _rel_l2_err(y_tri, y_ref) < 2e-4, f"Hyena ({st_mode}, {hw}) fwd mismatch: {_rel_l2_err(y_tri, y_ref)}"

    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()
    assert _rel_l2_err(x_tri.grad, x_ref.grad) < 2e-4
    for (nr, pr), (nt, pt) in zip(hy_ref.named_parameters(), hy_tri.named_parameters()):
        assert nr == nt and pr.grad is not None and pt.grad is not None
        assert _rel_l2_err(pt.grad, pr.grad) < 3e-4, f"Hyena ({st_mode}, {hw}) grad mismatch on {nr}"


# =============================================================================
# Gen 6E S7: Fused 3-Tap `dwconv1d_t(Q, K) + inner_gate` Parity, Compile & FakeTensor
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(2, 8, 24, 24, 128), (2, 16, 16, 16, 128)])
@pytest.mark.parametrize("causal_temporal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_s7_hyena_fused_dw1d_t_inner_gate_parity_and_compile(
    shape: tuple[int, int, int, int, int],
    causal_temporal: bool,
    dtype: torch.dtype,
) -> None:
    """Verify S7 hyena_fused_dw1d_t_inner_gate exact fwd+bwd parity, fullgraph compile & FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.hyena_nd import (
        _hyena_dwconv1d_t_qkv_fwd_op,
        _hyena_fused_dw1d_gate_fwd_op,
        _hyena_inner_gate_fwd_op,
        hyena_fused_dw1d_t_inner_gate,
    )

    device = torch.device("cuda")
    torch.manual_seed(919)
    B, T, H, W, C = shape

    qs0 = torch.randn(shape, device=device, dtype=dtype)
    ks0 = torch.randn(shape, device=device, dtype=dtype)
    vs0 = torch.randn(shape, device=device, dtype=dtype)
    wt0 = torch.randn(3 * C, 1, 3, 1, 1, device=device, dtype=dtype) * 0.25
    nw0 = (1.0 + 0.1 * torch.randn(C, device=device, dtype=dtype))

    qs_r, ks_r, vs_r, wt_r, nw_r = [t.clone().requires_grad_(True) for t in (qs0, ks0, vs0, wt0, nw0)]
    qs_f, ks_f, vs_f, wt_f, nw_f = [t.clone().requires_grad_(True) for t in (qs0, ks0, vs0, wt0, nw0)]

    q_u, k_u, v_u = _hyena_dwconv1d_t_qkv_fwd_op(qs_r, ks_r, vs_r, wt_r, causal_temporal)
    z_u, _, _ = _hyena_inner_gate_fwd_op(q_u, k_u, nw_r, 1e-6)
    z_f, v_f = hyena_fused_dw1d_t_inner_gate(qs_f, ks_f, vs_f, wt_f, nw_f, 1e-6, causal_temporal)

    tol = 2e-5 if dtype == torch.float32 else 2.5e-2
    assert z_f.shape == z_u.shape and v_f.shape == v_u.shape and z_f.dtype == dtype
    assert _rel_l2_err(z_f, z_u) < tol and _rel_l2_err(v_f, v_u) < tol

    gz, gv = torch.randn_like(z_u), torch.randn_like(v_u)
    ((z_u.float() * gz.float()).sum() + (v_u.float() * gv.float()).sum()).backward()
    ((z_f.float() * gz.float()).sum() + (v_f.float() * gv.float()).sum()).backward()
    for nm, a, b in (("dqs", qs_f.grad, qs_r.grad), ("dks", ks_f.grad, ks_r.grad), ("dvs", vs_f.grad, vs_r.grad), ("dwt", wt_f.grad, wt_r.grad), ("dnw", nw_f.grad, nw_r.grad)):
        assert a is not None and torch.isfinite(a).all()
        assert _rel_l2_err(a, b) < tol, f"S7 {nm} mismatch ({shape}, {causal_temporal}, {dtype}): {_rel_l2_err(a, b)}"

    # Fullgraph compile + autocast(bf16) + FakeTensorMode on the first shape
    if shape == (2, 8, 24, 24, 128) and dtype == torch.bfloat16:
        fn = torch.compile(
            lambda q, k, v, w, n: hyena_fused_dw1d_t_inner_gate(q, k, v, w, n, 1e-6, causal_temporal),
            fullgraph=True,
        )
        qc, kc, vc, wc, nc = [t.clone().requires_grad_(True) for t in (qs0, ks0, vs0, wt0, nw0)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zc, v_out = fn(qc, kc, vc, wc, nc)
        assert zc.dtype == torch.bfloat16 and torch.isfinite(zc).all() and torch.isfinite(v_out).all()
        (zc.float().square().mean() + v_out.float().square().mean()).backward()
        assert qc.grad is not None and wc.grad is not None and nc.grad is not None

        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fq = torch.empty(shape, device="cuda", dtype=torch.float32)
            fw = torch.empty((3 * C, 1, 3, 1, 1), device="cuda", dtype=torch.float32)
            fnw = torch.empty((C,), device="cuda", dtype=torch.float32)
            fo = _hyena_fused_dw1d_gate_fwd_op(fq, fq, fq, fw, fnw, 1e-6, causal_temporal)
            assert fo[0].dtype == torch.bfloat16 and fo[1].dtype == torch.bfloat16 and fo[2].dtype == torch.float32
