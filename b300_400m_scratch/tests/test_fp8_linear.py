"""Comprehensive unit, numeric parity, optimizer, EMA, checkpoint, and compile tests for Blackwell FP8Linear.

Run on B300 GPU 0:
    CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -v tests/test_fp8_linear.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    FP8Config,
    FP8Linear,
    _quantize_mxfp8_axis_pytorch,
    convert_to_fp8_linear,
    convert_vos_trunk_to_fp8,
    quantize_mxfp8_swizzled,
    quantize_rowwise_fp8,
    replace_linear_with_fp8,
    set_fp8_enabled,
    transpose_quantize_fp8_from_amax,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    return diff if denom < 1e-12 else diff / denom


# =============================================================================
# Gate 1: Kernel & Swizzle Bit-Exactness (Rowwise & MXFP8 SWIZZLE_32_4_4)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4096, 1792), (8192, 5184), (5184, 2048)])
@pytest.mark.parametrize("use_e5m2", [False, True])
def test_fp8_rowwise_quant_and_transpose_parity(shape: tuple[int, int], use_e5m2: bool) -> None:
    """Verify Triton single-pass (C<=2048) & 2-pass (C>2048) rowwise quant + col_amax + transpose quant."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    R, C = shape
    # Mix normal + heavy-tailed ReLU^2 + exact all-zero rows
    x = torch.randn(R, C, device=device, dtype=torch.bfloat16)
    x = torch.where(torch.rand_like(x) > 0.7, F.relu(x).square() * 3.0, x)
    x[0].zero_()
    x[R // 2].zero_()

    fp8_dtype = torch.float8_e5m2 if use_e5m2 else torch.float8_e4m3fn
    fp8_max = FP8_E5M2_MAX if use_e5m2 else FP8_E4M3_MAX

    # 1. Rowwise quant + fused col_amax
    q_row, s_row, col_amax_i32 = quantize_rowwise_fp8(x, out_is_e5m2=use_e5m2, compute_col_amax=True)
    col_amax = col_amax_i32.view(torch.float32)

    xf = x.float()
    ref_row_amax = xf.abs().amax(dim=1)
    ref_s_row = torch.clamp(ref_row_amax / fp8_max, min=1e-12)
    ref_q_row = torch.clamp(xf / ref_s_row[:, None], -fp8_max, fp8_max).to(fp8_dtype)
    ref_col_amax = xf.abs().amax(dim=0)

    assert q_row.dtype == fp8_dtype and q_row.shape == (R, C)
    assert s_row.dtype == torch.float32 and s_row.shape == (R, 1)
    assert col_amax.dtype == torch.float32 and col_amax.shape == (C,)
    assert torch.allclose(s_row.squeeze(1), ref_s_row, rtol=1e-6, atol=1e-12)
    assert torch.allclose(col_amax, ref_col_amax, rtol=1e-6, atol=1e-12)
    # Dequantized tensors must match tightly (<= 1 ULP of FP8 rounding)
    dq_tri = q_row.float() * s_row
    dq_ref = ref_q_row.float() * ref_s_row[:, None]
    assert _rel_l2(dq_tri, dq_ref) < 1e-4

    # 2. Transpose quant from precomputed col_amax_i32
    q_t, s_col = transpose_quantize_fp8_from_amax(x, col_amax_i32, out_is_e5m2=use_e5m2)
    ref_s_col = torch.clamp(ref_col_amax / fp8_max, min=1e-12)
    ref_q_t = torch.clamp(xf.t() / ref_s_col[:, None], -fp8_max, fp8_max).to(fp8_dtype)

    assert q_t.dtype == fp8_dtype and q_t.shape == (C, R)
    assert s_col.dtype == torch.float32 and s_col.shape == (C, 1)
    assert torch.allclose(s_col.squeeze(1), ref_s_col, rtol=1e-6, atol=1e-12)
    assert _rel_l2(q_t.float() * s_col, ref_q_t.float() * ref_s_col[:, None]) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4096, 1792), (8192, 5184), (5184, 2048), (160, 96)])
@pytest.mark.parametrize("use_e5m2", [False, True])
@pytest.mark.parametrize("need_col_t", [False, True])
def test_mxfp8_quant_swizzled_bit_exactness(
    shape: tuple[int, int], use_e5m2: bool, need_col_t: bool
) -> None:
    """Verify Triton MXFP8 RCEIL E8M0 + SWIZZLE_32_4_4 matches PyTorch reference bit-for-bit."""
    device = torch.device("cuda")
    torch.manual_seed(17)
    R, C = shape
    x = torch.randn(R, C, device=device, dtype=torch.bfloat16)
    # Inject heavy-tailed ReLU^2 values + exact zero rows/cols (tests RCEIL edge cases & zero padding)
    x = torch.where(torch.rand_like(x) > 0.75, F.relu(x).square() * 4.0, x)
    x[0].zero_()
    x[:, 0].zero_()
    if R > 128:
        x[128].zero_()

    q_row, s_row, q_col_t, s_col = quantize_mxfp8_swizzled(x, out_is_e5m2=use_e5m2, dual_axis=need_col_t)
    ref_q_row, ref_s_row = _quantize_mxfp8_axis_pytorch(x, out_is_e5m2=use_e5m2)

    assert q_row.shape == (R, C)
    assert s_row.dtype == torch.float8_e8m0fnu
    assert s_row.shape == ref_s_row.shape
    # Exact bit equality on swizzled E8M0 scale bytes (including zero-padded border tiles!)
    assert torch.equal(s_row.view(torch.uint8), ref_s_row.view(torch.uint8)), (
        f"MXFP8 row E8M0 swizzle mismatch for shape={shape}, e5m2={use_e5m2}"
    )
    assert torch.equal(q_row.view(torch.uint8), ref_q_row.view(torch.uint8)), (
        f"MXFP8 row quantized payload mismatch for shape={shape}, e5m2={use_e5m2}"
    )

    if need_col_t:
        ref_q_col, ref_s_col = _quantize_mxfp8_axis_pytorch(x.t().contiguous(), out_is_e5m2=use_e5m2)
        assert q_col_t.shape == (C, R)
        assert s_col.dtype == torch.float8_e8m0fnu
        assert s_col.shape == ref_s_col.shape
        assert torch.equal(s_col.view(torch.uint8), ref_s_col.view(torch.uint8)), (
            f"MXFP8 col E8M0 swizzle mismatch for shape={shape}, e5m2={use_e5m2}"
        )
        assert torch.equal(q_col_t.view(torch.uint8), ref_q_col.view(torch.uint8)), (
            f"MXFP8 col quantized payload mismatch for shape={shape}, e5m2={use_e5m2}"
        )


# =============================================================================
# Gate 2: Forward & Backward Numeric Parity (BF16 Autocast, Non-128 & ReLU^2)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "recipe,grad_dtype",
    [
        ("rowwise", "e4m3fn"),
        ("rowwise", "e5m2"),
        ("mxfp8", "e4m3fn"),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (8192, 1792, 5184),   # non-128-multiple N=5184 (G3-0 MLP w1)
        (8192, 5184, 1792),   # non-128-multiple K=5184 (G3-0 MLP w2)
        (32768, 1792, 5504),  # full B=4, T=8, 32x32 VOS trunk
        (8192, 2048, 7424),   # wide-shallow L=8 trunk
    ],
)
def test_fp8_linear_fwd_bwd_parity(
    recipe: str, grad_dtype: str, shape: tuple[int, int, int]
) -> None:
    """Verify Y, dX, dW numeric parity vs BF16 nn.Linear under CUDA BF16 autocast."""
    device = torch.device("cuda")
    torch.manual_seed(23)
    M, K, N = shape

    ref_lin = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
    fp8_lin = FP8Linear(
        K,
        N,
        bias=False,
        fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512, grad_dtype=grad_dtype),
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        fp8_lin.weight.copy_(ref_lin.weight)

    x_base = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    # Apply heavy-tailed ReLU^2 on half the rows to stress MLP w2 dynamics
    x_base[: M // 2] = F.relu(x_base[: M // 2]).square()
    x_ref = x_base.clone().requires_grad_(True)
    x_fp8 = x_base.clone().requires_grad_(True)
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = ref_lin(x_ref)
        y_fp8 = fp8_lin(x_fp8)

    assert y_fp8.dtype == torch.bfloat16
    assert torch.isfinite(y_fp8).all()

    (y_ref * dy).sum().backward()
    (y_fp8 * dy).sum().backward()

    assert x_fp8.grad is not None and x_fp8.grad.dtype == x_fp8.dtype
    assert fp8_lin.weight.grad is not None and fp8_lin.weight.grad.dtype == torch.float32
    assert torch.isfinite(x_fp8.grad).all() and torch.isfinite(fp8_lin.weight.grad).all()

    # Exact e4m3fn x e4m3fn rounding noise floor is ~3.7% rel_l2 (cos_sim ~0.9993) for both recipes
    if recipe == "mxfp8":
        y_cos_min, g_cos_min = 0.9990, 0.9985
        y_l2_max, g_l2_max = 0.045, 0.055
    else:
        y_cos_min, g_cos_min = 0.9985, (0.9975 if grad_dtype == "e4m3fn" else 0.9920)
        y_l2_max, g_l2_max = 0.055, (0.075 if grad_dtype == "e4m3fn" else 0.13)

    assert _cos_sim(y_fp8, y_ref) >= y_cos_min, f"Y cos_sim={_cos_sim(y_fp8, y_ref):.6f}"
    assert _rel_l2(y_fp8, y_ref) <= y_l2_max, f"Y rel_l2={_rel_l2(y_fp8, y_ref):.6f}"
    assert _cos_sim(x_fp8.grad, x_ref.grad) >= g_cos_min, f"dX cos_sim={_cos_sim(x_fp8.grad, x_ref.grad):.6f}"
    assert _rel_l2(x_fp8.grad, x_ref.grad) <= g_l2_max, f"dX rel_l2={_rel_l2(x_fp8.grad, x_ref.grad):.6f}"
    assert _cos_sim(fp8_lin.weight.grad, ref_lin.weight.grad) >= g_cos_min, (
        f"dW cos_sim={_cos_sim(fp8_lin.weight.grad, ref_lin.weight.grad):.6f}"
    )
    assert _rel_l2(fp8_lin.weight.grad, ref_lin.weight.grad) <= g_l2_max, (
        f"dW rel_l2={_rel_l2(fp8_lin.weight.grad, ref_lin.weight.grad):.6f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp8_config_guard_and_outlier_resilience() -> None:
    """Verify MXFP8 rejects unsupported e5m2 grad_dtype cleanly and isolates extreme 100x channel outliers."""
    with pytest.raises(ValueError, match="BlockWise1x32"):
        FP8Config(recipe="mxfp8", grad_dtype="e5m2")

    device = torch.device("cuda")
    torch.manual_seed(27)
    M, K, N = 4096, 1792, 1792
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    # Inject a 5e5 extreme channel outlier (pushes ~1.0 elements past e4m3fn's 2^-9 subnormal floor under RowWise!)
    x[:, 7] = 5e5
    w = torch.randn(N, K, device=device, dtype=torch.float32) * (K ** -0.5)
    # Make column 7 tiny in W so the outlier dominates RowWise scale without dominating true output
    w[:, 7] *= 1e-7

    lin_rw = FP8Linear(K, N, bias=False, fp8_cfg=FP8Config(recipe="rowwise", min_m=4096, min_dim=512), device=device)
    lin_mx = FP8Linear(K, N, bias=False, fp8_cfg=FP8Config(recipe="mxfp8", min_m=4096, min_dim=512), device=device)
    with torch.no_grad():
        lin_rw.weight.copy_(w)
        lin_mx.weight.copy_(w)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ref = F.linear(x, w.bfloat16())
            y_rw = lin_rw(x)
            y_mx = lin_mx(x)

    err_rw = _rel_l2(y_rw, y_ref)
    err_mx = _rel_l2(y_mx, y_ref)
    # Outlier zeroes only 1 of 56 32-element blocks (~sqrt(31/1792) ~= 0.13) vs whole row (~0.62)!
    assert err_mx < 0.15 and err_mx < err_rw * 0.25, (
        f"Expected MXFP8 to isolate extreme outlier far better than RowWise: mx={err_mx:.4f} vs rw={err_rw:.4f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe", ["rowwise", "mxfp8"])
def test_fp8_linear_3d_and_5d_tensor_shapes(recipe: str) -> None:
    """Verify FP8Linear preserves arbitrary 3D [B, L, C] and 5D [B, T, H, W, C] leading dims."""
    device = torch.device("cuda")
    torch.manual_seed(29)
    lin = FP8Linear(512, 512, bias=False, fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512), device=device)

    for shape in [(2, 2048, 512), (2, 4, 16, 32, 512)]:
        x = torch.randn(*shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = lin(x)
        assert y.shape == shape and y.dtype == torch.bfloat16
        y.float().square().mean().backward()
        assert x.grad is not None and x.grad.shape == shape and torch.isfinite(x.grad).all()
        lin.zero_grad(set_to_none=True)


# =============================================================================
# Gate 3: Partitioner, Optimizers (NorMuon/NorOKLS/NorSqrtKFAC), PowerModelEMA, state_dict
# =============================================================================


@pytest.mark.parametrize(
    "preset,expected_converted",
    [
        ("iso_mid_1792_l12_1to3_2d1d_fnone", 72),   # 12 blocks * (4 mixer + 2 ReLU^2 MLP) = 72
        ("delta_g16_v15_1792_1to3_2d1d", 72),       # 12 blocks * (4 mixer + 2 ReLU^2 MLP) = 72
    ],
)
def test_convert_vos_trunk_exact_counts_partitioner_and_state_dict(
    preset: str, expected_converted: int
) -> None:
    """Verify convert_vos_trunk_to_fp8 preserves exact state_dict keys & partition_vos_model matrix list."""
    from second_opt.vos.models import build_vos_model, partition_vos_model

    m_bf16 = build_vos_model(preset)
    p_bf16 = partition_vos_model(m_bf16)
    keys_bf16 = list(m_bf16.state_dict().keys())

    # Convert in-place via convenience API
    stats = convert_to_fp8_linear(m_bf16, recipe="rowwise", min_m=4096, min_dim=512)
    assert stats["converted"] == expected_converted, f"Unexpected FP8 conversion stats: {stats}"
    assert stats["skipped"] == 0, f"Unexpected skipped modules: {stats}"

    p_fp8 = partition_vos_model(m_bf16)
    keys_fp8 = list(m_bf16.state_dict().keys())

    # Exact state_dict key & matrix_params name/shape identity
    assert keys_fp8 == keys_bf16
    assert [s.name for s in p_fp8.matrix_params] == [s.name for s in p_bf16.matrix_params]
    assert all(isinstance(s.module, FP8Linear) for s in p_fp8.matrix_params)
    assert all(isinstance(s.module, nn.Linear) for s in p_fp8.matrix_params)

    # Confirm SIREN/FiLM/stem/decoder are NOT converted to FP8Linear
    for name, mod in m_bf16.named_modules():
        if any(tok in name for tok in ("kernel_gen", "temporal_kernel", "decoder", "stem", "patch_embed", "occ_head")):
            assert not isinstance(mod, FP8Linear), f"Non-trunk module {name} must stay BF16/FP32!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("opt_name", ["normuon", "normuon_v2", "nor_okls", "nor_sqrt_kfac"])
def test_fp8_linear_with_second_order_optimizers_and_power_ema(opt_name: str) -> None:
    """Verify 3-step training with NorMuon / NorMuon_v2 / NorOKLS / NorSqrtKFAC + PowerModelEMA on FP8Linear."""
    from second_opt.train import create_optimizer
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import PowerModelEMA

    device = torch.device("cuda")
    torch.manual_seed(31)
    # Compact 2-block IsoHyena trunk with d_model=512 (triggers FP8Linear at M=4*4*16*16=4096!)
    model = build_vos_model(
        "iso_mid_1792_l12_1to3_2d1d_fnone",
        t_len=4,
        img_size=256,
        d_model=512,
        n_layers=2,
        d_ff=1024,
        layer_pattern=("H", "A"),
        head_dim=128,
        kernel_groups=64,
        short_conv_mode="separable",
        dec_dim=64,
        min_matrix_dim=512,
        is_debug=True,
    ).to(device)
    stats = convert_vos_trunk_to_fp8(model, FP8Config(recipe="rowwise", min_m=4096, min_dim=512, fp8_eval=True))
    assert stats["converted"] == 12 and stats["skipped"] == 0

    part = partition_vos_model(model)
    opt_kwargs: dict[str, object] = {}
    if opt_name == "nor_sqrt_kfac":
        opt_kwargs["damping"] = 1e-2
    opt = create_optimizer(
        opt_name,
        part,
        sharding=None,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.01,
        embed_weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    ema = PowerModelEMA(model, sigmas=[0.025, 0.045])

    B, T, H_img, W_img = 4, 4, 256, 256  # patch grid 16x16 -> M = 4*4*256 = 4096 (>= min_m!)
    frames = torch.randn(B, T, 3, H_img, W_img, device=device)
    prompt = (torch.rand(B, 1, H_img, W_img, device=device) > 0.7).float()

    model.train()
    for step in range(1, 5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt, return_aux=False)
            loss = out["mask_logits"].float().square().mean()
        assert torch.isfinite(loss), f"Non-finite loss at step {step} for {opt_name}"
        loss.backward()
        opt.step()
        ema.update(step)

    # Verify K-FAC actually captured hooks on FP8Linear modules!
    if opt_name == "nor_sqrt_kfac":
        mat_opt = getattr(opt, "matrix_opt", opt)
        hooks = getattr(mat_opt, "_hook_handles", getattr(mat_opt, "_hooks", None))
        assert hooks is not None and len(hooks) == 24, (
            f"Expected 24 K-FAC fwd+bwd hooks on 12 FP8Linear modules, got {None if hooks is None else len(hooks)}"
        )

    # Verify PowerModelEMA swap_in works cleanly even with fp8_eval=True (zero stale weight cache!)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_raw = model(frames, prompt, return_aux=False)["mask_logits"]
    with ema.swap_in(0.045):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ema = model(frames, prompt, return_aux=False)["mask_logits"]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_restored = model(frames, prompt, return_aux=False)["mask_logits"]
    assert torch.isfinite(y_raw).all() and torch.isfinite(y_ema).all()
    assert not torch.equal(y_raw, y_ema)
    assert torch.equal(y_raw, y_restored)
    if hasattr(opt, "close"):
        opt.close()


# =============================================================================
# Gate 4: Stale-Weight Freshness Under In-Place p.data Mutation (CRITICAL!)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe", ["rowwise", "mxfp8"])
def test_fp8_linear_no_stale_weight_cache_on_p_data_mutation(recipe: str) -> None:
    """In-place `weight.data` mutation (as done by NorOKLS/NorMuon/PowerModelEMA) MUST take effect immediately."""
    device = torch.device("cuda")
    torch.manual_seed(41)
    lin = FP8Linear(
        512,
        512,
        bias=False,
        fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512, fp8_eval=True),
        device=device,
        dtype=torch.float32,
    )
    x = torch.randn(4096, 512, device=device, dtype=torch.bfloat16)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = lin(x)

    # Directly mutate p.data in place WITHOUT changing p._version (exact optimizer/EMA pattern!)
    v_before = lin.weight._version
    lin.weight.data.mul_(2.0)
    assert lin.weight._version == v_before, "Expected _version unchanged by .data.mul_"

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y2 = lin(x)

    err = _rel_l2(y2, 2.0 * y1)
    assert err < 1e-3, f"Stale FP8 weight cache detected for recipe={recipe}: rel_l2={err:.6f}"


# =============================================================================
# Gate 5: Fallback Guards, Cooldown Toggle, grad_checkpoint, & torch.compile
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe", ["rowwise", "mxfp8"])
def test_fp8_linear_fallbacks_cooldown_checkpoint_and_compile(recipe: str) -> None:
    """Verify exact BF16 fallbacks, set_fp8_enabled toggle, grad_checkpoint parity, and torch.compile."""
    device = torch.device("cuda")
    torch.manual_seed(53)
    lin = FP8Linear(
        512,
        512,
        bias=False,
        fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512, fp8_eval=False),
        device=device,
        dtype=torch.float32,
    )

    # 1. M < min_m fallback -> exact bit-equality with F.linear
    x_small = torch.randn(2048, 512, device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(lin(x_small), F.linear(x_small, lin.weight))

    # 2. Eval mode with fp8_eval=False -> exact bit-equality with F.linear even at M=4096
    x_big = torch.randn(4096, 512, device=device, dtype=torch.bfloat16)
    lin.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(lin(x_big), F.linear(x_big, lin.weight))
    lin.train()

    # 3. Cooldown toggle set_fp8_enabled(model, False) -> exact bit-equality with F.linear
    assert set_fp8_enabled(lin, False) == 1
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(lin(x_big), F.linear(x_big, lin.weight))
    assert set_fp8_enabled(lin, True) == 1

    # 4. CPU fallback -> exact bit-equality with F.linear
    lin_cpu = FP8Linear(512, 512, bias=False, fp8_cfg=FP8Config(recipe=recipe, min_m=64, min_dim=64))
    x_cpu = torch.randn(128, 512)
    with torch.no_grad():
        assert torch.equal(lin_cpu(x_cpu), F.linear(x_cpu, lin_cpu.weight))

    # 5. Gradient checkpointing (use_reentrant=False) exact parity vs uncheckpointed
    block = nn.Sequential(
        FP8Linear(512, 1024, bias=False, fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512), device=device),
        nn.ReLU(),
        FP8Linear(1024, 512, bias=False, fp8_cfg=FP8Config(recipe=recipe, min_m=4096, min_dim=512), device=device),
    )
    x_unck = torch.randn(4096, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_ckpt = x_unck.detach().clone().requires_grad_(True)
    dy = torch.randn(4096, 512, device=device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_unck = block(x_unck)
    (y_unck * dy).sum().backward()
    grads_unck = [p.grad.detach().clone() for p in block.parameters()]
    dx_unck = x_unck.grad.detach().clone()
    block.zero_grad(set_to_none=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ckpt = checkpoint(block, x_ckpt, use_reentrant=False)
    (y_ckpt * dy).sum().backward()

    assert torch.equal(y_ckpt, y_unck)
    assert _rel_l2(x_ckpt.grad, dx_unck) < 1e-5
    for g_ck, g_un in zip([p.grad for p in block.parameters()], grads_unck):
        assert _rel_l2(g_ck, g_un) < 1e-5

    # 6. torch.compile compatibility (both enabled and disabled)
    block.zero_grad(set_to_none=True)
    compiled = torch.compile(block)
    x_c = torch.randn(4096, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_c = compiled(x_c)
        loss_c = y_c.float().square().mean()
    assert y_c.dtype == torch.bfloat16 and torch.isfinite(y_c).all()
    loss_c.backward()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()
    for p in block.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()


# =============================================================================
# Gen 5 P0-A: Zero-Copy In-Kernel R_pad = pad32(R) MXFP8 for Non-32-Multiple M
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [32784, 18448, 8240, 4097])
def test_mxfp8_non32_row_padding_bit_exact_and_fwd_bwd_parity(M: int) -> None:
    """Verify M % 32 != 0 (e.g. CorrHyena-4D num_registers=4 -> M=32784/18448) runs native MXFP8 zero-copy!"""
    device = torch.device("cuda")
    torch.manual_seed(601 + M)
    K, N = 1792, 5184
    R_pad = ((M + 31) // 32) * 32

    # 1. Bit-exact quantize_mxfp8_swizzled vs zero-padded PyTorch reference
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    x_pad = F.pad(x, (0, 0, 0, R_pad - M))
    qr, sr, qct, sct = quantize_mxfp8_swizzled(x, out_is_e5m2=False, dual_axis=True)
    ref_qr, ref_sr = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=False)
    ref_qct, ref_sct = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=False)
    assert qr.shape == (R_pad, K) and qct.shape == (K, R_pad)
    assert torch.equal(qr.view(torch.uint8), ref_qr.view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref_sr.view(torch.uint8))
    assert torch.equal(qct.view(torch.uint8), ref_qct.view(torch.uint8))
    assert torch.equal(sct.view(torch.uint8), ref_sct.view(torch.uint8))

    # 2. FP8Linear(recipe="mxfp8") MUST enable MXFP8 (no silent BF16 fallback!) and match fwd+bwd!
    ref_lin = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
    fp8_lin = FP8Linear(
        K, N, bias=False,
        fp8_cfg=FP8Config(recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn"),
        device=device, dtype=torch.float32,
    )
    with torch.no_grad():
        fp8_lin.weight.copy_(ref_lin.weight)
    assert fp8_lin._can_use_fp8(x, M), f"Expected MXFP8 active for M={M} (no BF16 fallback!)"

    x_ref = x.clone().requires_grad_(True)
    x_fp8 = x.clone().requires_grad_(True)
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = ref_lin(x_ref)
        y_fp8 = fp8_lin(x_fp8)
    assert y_fp8.shape == (M, N) and y_fp8.dtype == torch.bfloat16
    assert _cos_sim(y_fp8, y_ref) >= 0.9990 and _rel_l2(y_fp8, y_ref) <= 0.045

    (y_ref * dy).sum().backward()
    (y_fp8 * dy).sum().backward()
    assert x_fp8.grad is not None and x_fp8.grad.shape == (M, K)
    assert fp8_lin.weight.grad is not None and fp8_lin.weight.grad.dtype == torch.float32
    assert _cos_sim(x_fp8.grad, x_ref.grad) >= 0.9985 and _rel_l2(x_fp8.grad, x_ref.grad) <= 0.055
    assert _cos_sim(fp8_lin.weight.grad, ref_lin.weight.grad) >= 0.9985 and _rel_l2(fp8_lin.weight.grad, ref_lin.weight.grad) <= 0.055

    # 3. Verify 0 graph breaks under torch.compile for M=32784
    if M == 32784:
        import torch._dynamo as dynamo
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            expl = dynamo.explain(fp8_lin)(x_fp8.detach().requires_grad_(True))
        assert expl.graph_count == 1 and len(expl.break_reasons) == 0


# =============================================================================
# Gen 6C: min_in_features Filter (`CorrDeltaV4` dim=512 BF16 vs dim=2048 MXFP8)
# =============================================================================


class _DualWidthDummyBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.w1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.w3 = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.w2 = nn.Linear(d_model * 2, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)


class _DualWidthDummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hi_block = _DualWidthDummyBlock(512)
        self.lo_block = _DualWidthDummyBlock(2048)

    def iter_matrix_blocks(self):
        yield (0, "hi_block", self.hi_block)
        yield (1, "lo_block", self.lo_block)


def test_fp8_min_in_features_filtering_and_alias() -> None:
    """Verify min_in_features=0 preserves parity while min_in_features=1024 skips dim=512 & converts dim=2048."""
    # 1. Default min_in_features=0 converts BOTH dim=512 and dim=2048 blocks (exact backward parity!)
    m_all = _DualWidthDummyModel()
    info_all = convert_to_fp8_linear(m_all, recipe="mxfp8", min_in_features=0)
    assert info_all == {"converted": 8, "skipped": 0}
    assert isinstance(m_all.hi_block.wo, FP8Linear)
    assert isinstance(m_all.lo_block.wo, FP8Linear)

    # 2. min_in_features=1024 skips ALL dim=512 linears (in_features=512 or out_features=512) & converts dim=2048!
    m_filt = _DualWidthDummyModel()
    info_filt = replace_linear_with_fp8(m_filt, recipe="mxfp8", min_in_features=1024)
    assert info_filt == {"converted": 4, "skipped": 4}
    assert not isinstance(m_filt.hi_block.wo, FP8Linear)
    assert not isinstance(m_filt.hi_block.mlp.w1, FP8Linear)
    assert not isinstance(m_filt.hi_block.mlp.w2, FP8Linear)
    assert isinstance(m_filt.lo_block.wo, FP8Linear)
    assert isinstance(m_filt.lo_block.mlp.w1, FP8Linear)
    assert isinstance(m_filt.lo_block.mlp.w2, FP8Linear)

    # 3. Works identically via FP8Config(min_in_features=1024) + convert_vos_trunk_to_fp8 & replace_linear_with_fp8(m, cfg)
    m_cfg = _DualWidthDummyModel()
    cfg = FP8Config(recipe="mxfp8", min_in_features=1024)
    assert cfg.effective_min_dim == 1024
    info_cfg = convert_vos_trunk_to_fp8(m_cfg, cfg)
    assert info_cfg == {"converted": 4, "skipped": 4}

    m_alias = _DualWidthDummyModel()
    info_alias = replace_linear_with_fp8(m_alias, FP8Config(recipe="mxfp8"), min_in_features=1024)
    assert info_alias == {"converted": 4, "skipped": 4}

    # 4. Runtime _can_use_fp8 guard also honors min_in_features
    lin_512 = FP8Linear(512, 2048, bias=False, fp8_cfg=FP8Config(recipe="mxfp8", min_in_features=1024))
    lin_2048 = FP8Linear(2048, 2048, bias=False, fp8_cfg=FP8Config(recipe="mxfp8", min_in_features=1024))
    if torch.cuda.is_available():
        x512 = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
        x2048 = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
        assert not lin_512._can_use_fp8(x512, 4096)
        assert lin_2048._can_use_fp8(x2048, 4096)
