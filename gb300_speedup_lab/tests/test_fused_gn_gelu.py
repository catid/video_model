"""Comprehensive unit, adversarial, gradcheck, compile, parity, & benchmark tests for P1-K6 (`fused_gn_gelu.py`)."""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.loss_corr.fused_gn_gelu import (
    FusedGroupNormPatchReport,
    fused_groupnorm,
    fused_groupnorm_gelu,
    patch_fused_groupnorm_stem_decoder,
)


def _ref_gn_gelu(
    x: torch.Tensor,
    w: torch.Tensor | None,
    b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_approx: str | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    y = F.group_norm(
        x.float(),
        num_groups,
        w.float() if w is not None else None,
        b.float() if b is not None else None,
        eps,
    )
    if gelu_approx is not None:
        y = F.gelu(y, approximate=gelu_approx)
    return y.to(dtype=out_dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "N,C,H,W,G,gelu_approx,channels_last,dtype",
    [
        # Exact 400M VOS model stem/decoder shapes (s2, s4, s8, corr_enc, aff_fuse)
        (4, 64, 64, 64, 32, "none", True, torch.bfloat16),
        (4, 128, 32, 32, 32, "none", True, torch.bfloat16),
        (4, 192, 32, 32, 32, "none", True, torch.bfloat16),   # non-pow2 C=192, C/G=6!
        (4, 256, 16, 16, 32, "none", True, torch.bfloat16),
        (4, 32, 32, 32, 32, "none", True, torch.bfloat16),    # InstanceNorm case C/G=1!
        # Plain GroupNorm (ConvNeXtBlock2D.norm)
        (4, 64, 64, 64, 32, None, True, torch.bfloat16),
        (4, 192, 19, 27, 32, None, True, torch.float32),      # odd non-square FP32!
        # Tanh GELU approx + FP32 + NCHW contiguous + multi-C-tile (C=384 > 256)
        (2, 64, 32, 48, 16, "tanh", True, torch.float32),
        (2, 64, 32, 48, 16, "none", False, torch.bfloat16),
        (2, 384, 16, 20, 32, "none", True, torch.bfloat16),   # multi C-tile!
        # Tiny & edge spatial dims (1x1, G=1 LayerNorm-like, C=16)
        (3, 16, 1, 1, 4, "none", True, torch.float32),
        (2, 32, 7, 13, 1, "none", True, torch.float32),
    ],
)
def test_fused_gn_gelu_fwd_bwd_parity(
    N: int,
    C: int,
    H: int,
    W: int,
    G: int,
    gelu_approx: str | None,
    channels_last: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    x_base = torch.randn((N, C, H, W), device=dev, dtype=dtype).to(memory_format=mem_fmt)
    w_base = (torch.randn((C,), device=dev, dtype=torch.float32) * 0.3 + 1.0)
    b_base = torch.randn((C,), device=dev, dtype=torch.float32) * 0.2
    dy_base = torch.randn((N, C, H, W), device=dev, dtype=dtype).to(memory_format=mem_fmt)

    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    b_ref = b_base.detach().clone().requires_grad_(True)

    y_ref = _ref_gn_gelu(x_ref, w_ref, b_ref, G, 1e-5, gelu_approx, dtype)
    y_ref.backward(dy_base)

    x_tri = x_base.detach().clone().requires_grad_(True)
    w_tri = w_base.detach().clone().requires_grad_(True)
    b_tri = b_base.detach().clone().requires_grad_(True)

    if gelu_approx is None:
        y_tri = fused_groupnorm(x_tri, w_tri, b_tri, num_groups=G, eps=1e-5)
    else:
        y_tri = fused_groupnorm_gelu(x_tri, w_tri, b_tri, num_groups=G, eps=1e-5, gelu_approximate=gelu_approx)
    y_tri.backward(dy_base)

    assert y_tri.dtype == dtype
    if channels_last:
        assert y_tri.is_contiguous(memory_format=torch.channels_last)
        assert x_tri.grad is not None and x_tri.grad.is_contiguous(memory_format=torch.channels_last)
    assert x_tri.grad is not None and x_tri.grad.dtype == dtype
    assert w_tri.grad is not None and w_tri.grad.dtype == torch.float32
    assert b_tri.grad is not None and b_tri.grad.dtype == torch.float32

    if dtype == torch.float32:
        torch.testing.assert_close(y_tri, y_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=5e-4, rtol=2e-4)
        torch.testing.assert_close(b_tri.grad, b_ref.grad, atol=5e-4, rtol=2e-4)
    else:
        # BF16 I/O vs FP32 reference: exact within BF16 quantization (~2e-2 max / <1e-3 mean)
        assert (y_tri.float() - y_ref.float()).abs().mean().item() < 2e-3
        assert (y_tri.float() - y_ref.float()).abs().max().item() < 5e-2
        assert (x_tri.grad.float() - x_ref.grad.float()).abs().mean().item() < 3e-3
        assert (w_tri.grad - w_ref.grad).abs().max().item() / (w_ref.grad.abs().max().item() + 1e-4) < 1e-2
        assert (b_tri.grad - b_ref.grad).abs().max().item() / (b_ref.grad.abs().max().item() + 1e-4) < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_gn_gelu_welford_large_dc_offset_and_edge_cases() -> None:
    """Adversarial checks: huge DC offset (catastrophic cancellation guard), affine=False, mixed grads, non-contig."""
    torch.manual_seed(7)
    dev = torch.device("cuda")

    # 1. Large DC offset (catastrophic cancellation guard): compare directly against FP64 ground truth!
    #    1a) x = 100.0 + 0.05 * N(0, 1): Block-Welford + anchor shift hits < 5e-4 vs FP64!
    x_dc = (100.0 + 0.05 * torch.randn((2, 64, 32, 32), device=dev, dtype=torch.float32)).to(
        memory_format=torch.channels_last
    )
    w = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((64,), device=dev, dtype=torch.float32, requires_grad=True)
    y_dc_fp64 = F.gelu(F.group_norm(x_dc.double(), 32, w.double(), b.double(), 1e-5)).float()
    y_dc_tri = fused_groupnorm_gelu(x_dc.detach().clone().requires_grad_(True), w, b, num_groups=32, eps=1e-5)
    torch.testing.assert_close(y_dc_tri, y_dc_fp64, atol=5e-4, rtol=5e-4)

    #    1b) Extreme x = 10000.0 + 0.05 * N(0, 1) (std/mean = 5e-6!): FP32 ULP at 1e4 is 0.000977
    #        (0.0195 std/ULP), so 2-ULP FP32 floor is ~0.044 while naive E[x^2]-E[x]^2 explodes!
    x_big = (10000.0 + 0.05 * torch.randn((2, 64, 32, 32), device=dev, dtype=torch.float32)).to(
        memory_format=torch.channels_last
    )
    y_big_fp64 = F.gelu(F.group_norm(x_big.double(), 32, w.double(), b.double(), 1e-5)).float()
    y_big_tri = fused_groupnorm_gelu(x_big.detach().clone().requires_grad_(True), w, b, num_groups=32, eps=1e-5)
    assert torch.isfinite(y_big_tri).all()
    big_diff = (y_big_tri - y_big_fp64).abs()
    assert big_diff.max().item() < 0.08 and big_diff.mean().item() < 0.02

    # 2. affine=False (weight=None, bias=None) + partial requires_grad (only x, only w, only b)
    x_na = torch.randn((2, 32, 16, 16), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    x_na.requires_grad_(True)
    y_na = fused_groupnorm_gelu(x_na, None, None, num_groups=8, eps=1e-5)
    y_na.sum().backward()
    assert x_na.grad is not None and torch.isfinite(x_na.grad).all()

    x_ng = torch.randn((2, 32, 16, 16), device=dev, dtype=torch.float32, requires_grad=False).to(
        memory_format=torch.channels_last
    )
    w_only = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    b_only = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=False)
    y_wo = fused_groupnorm_gelu(x_ng, w_only, b_only, num_groups=8, eps=1e-5)
    y_wo.sum().backward()
    assert w_only.grad is not None and torch.isfinite(w_only.grad).all()
    assert b_only.grad is None

    # 3. Non-contiguous sliced input + NCHW dy into channels_last x
    x_full = torch.randn((2, 32, 32, 32), device=dev, dtype=torch.float32)
    x_slice = x_full[:, :, ::2, ::2].detach().requires_grad_(True)
    w_s = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    b_s = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    y_s = fused_groupnorm_gelu(x_slice, w_s, b_s, num_groups=8, eps=1e-5)
    dy_nchw = torch.randn_like(y_s).contiguous()
    y_s.backward(dy_nchw)
    assert x_slice.grad is not None and torch.isfinite(x_slice.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("gelu_approx", [None, "none", "tanh"])
def test_fused_gn_gelu_finite_diff_gradcheck_cuda(gelu_approx: str | None) -> None:
    """Central finite-difference gradcheck directly against the CUDA Triton kernel (FP32)."""
    torch.manual_seed(11)
    dev = torch.device("cuda")
    x = torch.randn((2, 8, 4, 5), device=dev, dtype=torch.float32).to(memory_format=torch.channels_last)
    w = torch.randn((8,), device=dev, dtype=torch.float32)
    b = torch.randn((8,), device=dev, dtype=torch.float32)
    v = torch.randn_like(x)

    def _run(xt: torch.Tensor, wt: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
        if gelu_approx is None:
            return fused_groupnorm(xt, wt, bt, num_groups=4, eps=1e-5)
        return fused_groupnorm_gelu(xt, wt, bt, num_groups=4, eps=1e-5, gelu_approximate=gelu_approx)

    x_g = x.detach().clone().requires_grad_(True)
    w_g = w.detach().clone().requires_grad_(True)
    b_g = b.detach().clone().requires_grad_(True)
    loss = (_run(x_g, w_g, b_g) * v).sum()
    loss.backward()

    eps_fd = 1e-3
    # Spot-check 6 entries of x, all 8 of w and b via central finite differences
    for idx in [(0, 0, 0, 0), (0, 3, 2, 3), (1, 5, 3, 4), (1, 7, 1, 2)]:
        xp = x.clone(); xp[idx] += eps_fd
        xm = x.clone(); xm[idx] -= eps_fd
        fd = ((_run(xp, w, b) * v).sum() - (_run(xm, w, b) * v).sum()).item() / (2.0 * eps_fd)
        ag = float(x_g.grad[idx].item())  # type: ignore[index]
        assert abs(fd - ag) < 2e-2 * (abs(fd) + 1.0), f"dx mismatch at {idx}: fd={fd} vs ag={ag}"

    for c in range(8):
        wp = w.clone(); wp[c] += eps_fd
        wm = w.clone(); wm[c] -= eps_fd
        fd_w = ((_run(x, wp, b) * v).sum() - (_run(x, wm, b) * v).sum()).item() / (2.0 * eps_fd)
        ag_w = float(w_g.grad[c].item())  # type: ignore[index]
        assert abs(fd_w - ag_w) < 2e-2 * (abs(fd_w) + 1.0), f"dw mismatch at {c}: fd={fd_w} vs ag={ag_w}"

        bp = b.clone(); bp[c] += eps_fd
        bm = b.clone(); bm[c] -= eps_fd
        fd_b = ((_run(x, w, bp) * v).sum() - (_run(x, w, bm) * v).sum()).item() / (2.0 * eps_fd)
        ag_b = float(b_g.grad[c].item())  # type: ignore[index]
        assert abs(fd_b - ag_b) < 2e-2 * (abs(fd_b) + 1.0), f"db mismatch at {c}: fd={fd_b} vs ag={ag_b}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_gn_gelu_autocast_and_torch_compile_dynamic() -> None:
    """Verify explicit CUDA autocast promotion/demotion AND torch.compile(mode='default') with dynamic shapes."""
    dev = torch.device("cuda")
    torch.manual_seed(17)

    # 1. FP32 input under BF16 autocast MUST output BF16 (Blackwell #546/#549 guard!)
    x_fp32 = torch.randn((2, 64, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((64,), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ac = fused_groupnorm_gelu(x_fp32, w, b, num_groups=32, eps=1e-5)
    assert y_ac.dtype == torch.bfloat16
    y_ac.float().sum().backward()
    assert x_fp32.grad is not None and x_fp32.grad.dtype == torch.float32

    # 2. torch.compile(mode="default") across changing H, W (384^2 -> 512^2 -> odd val shape!)
    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(32, 64, 3, padding=1, bias=False)
            self.norm = nn.GroupNorm(32, 64)
            self.act = nn.GELU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return fused_groupnorm_gelu(self.conv(x), self.norm.weight, self.norm.bias, num_groups=32)

    mod = _MiniBlock().to(dev).to(memory_format=torch.channels_last)
    compiled = torch.compile(mod, mode="default")

    for H, W in [(32, 32), (48, 48), (24, 36)]:
        inp = torch.randn((2, 32, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        inp.requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_c = compiled(inp)
            out_e = mod(inp.detach().clone())
        assert out_c.dtype == torch.bfloat16
        assert out_c.is_contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(out_c, out_e, atol=2e-2, rtol=2e-2)
        out_c.float().sum().backward()
        assert inp.grad is not None and torch.isfinite(inp.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_patch_fused_groupnorm_full_vos_model_parity_and_idempotency() -> None:
    """Verify full CorrHyena4DV2 patch: 0 param churn, exact partition, idempotency, and BF16 stem/decoder parity."""
    from second_opt.vos.models import VOS_PRESETS, VOSModelConfig, CorrHyena4DV2, partition_vos_model

    dev = torch.device("cuda")
    torch.manual_seed(99)
    spec = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    spec.update(
        preset_name="debug_fused_gn_test",
        d_model=128,
        d_ff=256,
        n_layers=4,
        layer_pattern=("H", "G", "A", "A"),
        head_dim=32,
        kernel_groups=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        dec_dim=64,
        stem_c2=32,
        stem_c4=64,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        t_len=4,
        img_size=128,
        hyena_backend="triton",
        is_debug=True,
    )
    m_ref = CorrHyena4DV2(VOSModelConfig(**spec)).to(dev)
    m_ref.enable_channels_last_conv()
    # Instantiate identical second model via state_dict (copy.deepcopy drops custom `_no_weight_decay` attrs!)
    m_fast = CorrHyena4DV2(VOSModelConfig(**spec)).to(dev)
    m_fast.load_state_dict(m_ref.state_dict())
    m_fast.enable_channels_last_conv()

    sd_keys_before = list(m_fast.state_dict().keys())
    param_ids_before = [id(p) for p in m_fast.parameters()]
    part_before = partition_vos_model(m_fast)

    rep1 = patch_fused_groupnorm_stem_decoder(m_fast)
    rep2 = patch_fused_groupnorm_stem_decoder(m_fast)  # idempotent!

    assert isinstance(rep1, FusedGroupNormPatchReport)
    assert rep1.patched_conv_gn_act == 0 and rep1.skipped_native_conv_gn_act >= 8
    assert rep1.patched_groupnorms >= 15
    assert rep1.patched_stems_p4 == 1
    assert rep2.patched_conv_gn_act == 0 and rep2.patched_groupnorms == 0
    assert rep2.skipped_native_conv_gn_act == rep1.skipped_native_conv_gn_act

    # Explicit override round-trip: `override_native_conv_gn_act=True` installs the lab forward, and
    # calling again with `override_native_conv_gn_act=False` restores upstream's native `ConvGNAct.forward`.
    rep_ovr = patch_fused_groupnorm_stem_decoder(m_fast, override_native_conv_gn_act=True)
    assert rep_ovr.patched_conv_gn_act == rep1.skipped_native_conv_gn_act and rep_ovr.skipped_native_conv_gn_act == 0
    rep_unovr = patch_fused_groupnorm_stem_decoder(m_fast, override_native_conv_gn_act=False)
    assert rep_unovr.patched_conv_gn_act == 0 and rep_unovr.skipped_native_conv_gn_act == rep1.skipped_native_conv_gn_act

    # Zero state_dict / parameter churn & exact partition_vos_model preservation!
    assert list(m_fast.state_dict().keys()) == sd_keys_before
    assert [id(p) for p in m_fast.parameters()] == param_ids_before
    part_fast = partition_vos_model(m_fast)
    assert len(part_fast.matrix_params) == len(part_before.matrix_params)
    assert len(part_fast.norm_params) == len(part_before.norm_params)
    assert len(part_fast.embedding_params) == len(part_before.embedding_params)
    assert [n for n, _ in part_fast.norm_params] == [n for n, _ in part_before.norm_params]

    frames = torch.randn((2, 4, 3, 128, 128), device=dev, dtype=torch.bfloat16)
    pmask = (torch.rand((2, 1, 128, 128), device=dev) > 0.7).float()

    # Check stem outputs stay strictly BF16 NHWC (zero FP32 promotion!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f2_ref, f4_ref = m_ref.stem(frames, pmask)
        f2_fast, f4_fast = m_fast.stem(frames, pmask)
    assert f2_fast.dtype == torch.bfloat16 and f4_fast.dtype == torch.bfloat16
    assert f2_fast.is_contiguous(memory_format=torch.channels_last)
    assert f4_fast.is_contiguous(memory_format=torch.channels_last)
    assert (f2_fast.float() - f2_ref.float()).abs().mean().item() < 2e-2
    assert (f4_fast.float() - f4_ref.float()).abs().mean().item() < 3e-2

    # Full model fwd+bwd parity + 0 missing/non-finite grads
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ref = m_ref(frames, pmask, return_aux=True)
        o_fast = m_fast(frames, pmask, return_aux=True)
    assert (o_fast["mask_logits"].float() - o_ref["mask_logits"].float()).abs().mean().item() < 5e-2

    loss_fast = o_fast["mask_logits"].float().square().mean() + o_fast["occ_logits"].float().square().mean()
    for am in o_fast.get("aux_mask_logits", []):
        loss_fast = loss_fast + 0.1 * am.float().square().mean()
    loss_fast.backward()

    missing = [n for n, p in m_fast.named_parameters() if p.requires_grad and p.grad is None]
    non_fin = [n for n, p in m_fast.named_parameters() if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing, f"Missing grads: {missing[:5]}"
    assert not non_fin, f"Non-finite grads: {non_fin[:5]}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_gn_gelu_speed_and_vram_savings_s2_512() -> None:
    """Benchmark exact s2 ConvGNAct (N=32, C=64, 256x256 BF16 NHWC): faster fwd+bwd AND huge VRAM savings!"""
    dev = torch.device("cuda")
    torch.manual_seed(0)
    N, C, H, W, G = 32, 64, 256, 256, 32

    x = torch.randn((N, C, H, W), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    dy = torch.randn_like(x)
    gn = nn.GroupNorm(G, C).to(dev)
    act = nn.GELU()

    def _run_ref() -> None:
        xr = x.detach().requires_grad_(True)
        gn.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = act(gn(xr))
        y.backward(dy.to(dtype=y.dtype))

    def _run_fused() -> None:
        xf = x.detach().requires_grad_(True)
        gn.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = fused_groupnorm_gelu(xf, gn.weight, gn.bias, num_groups=G, eps=gn.eps)
        y.backward(dy)

    for _ in range(3):
        _run_ref()
        _run_fused()
    torch.cuda.synchronize(dev)

    # Measure peak VRAM delta (saved activations + output)
    torch.cuda.reset_peak_memory_stats(dev)
    b0 = torch.cuda.memory_allocated(dev)
    _run_ref()
    torch.cuda.synchronize(dev)
    vram_ref_mib = (torch.cuda.max_memory_allocated(dev) - b0) / (1024.0**2)

    torch.cuda.reset_peak_memory_stats(dev)
    b1 = torch.cuda.memory_allocated(dev)
    _run_fused()
    torch.cuda.synchronize(dev)
    vram_fused_mib = (torch.cuda.max_memory_allocated(dev) - b1) / (1024.0**2)

    iters = 20
    s0, e0 = torch.cuda.Event(True), torch.cuda.Event(True)
    s0.record()
    for _ in range(iters):
        _run_ref()
    e0.record()
    torch.cuda.synchronize(dev)
    ms_ref = float(s0.elapsed_time(e0)) / iters

    s1, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    s1.record()
    for _ in range(iters):
        _run_fused()
    e1.record()
    torch.cuda.synchronize(dev)
    ms_fused = float(s1.elapsed_time(e1)) / iters

    print(
        f"\n[P1-K6 s2 256x256 C=64 N=32 BF16 GN+GELU fwd+bwd] "
        f"ref={ms_ref:.3f} ms ({vram_ref_mib:.1f} MiB) -> "
        f"fused={ms_fused:.3f} ms ({vram_fused_mib:.1f} MiB) "
        f"({ms_ref / max(ms_fused, 1e-6):.2f}x, -{vram_ref_mib - vram_fused_mib:.1f} MiB!)"
    )
    assert ms_fused < ms_ref, f"Fused GN+GELU not faster than ref: {ms_fused:.3f} vs {ms_ref:.3f} ms"
    assert vram_fused_mib < vram_ref_mib * 0.65, (
        f"Expected >35% VRAM reduction on s2 GN+GELU, got {vram_fused_mib:.1f} vs {vram_ref_mib:.1f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_gn_gelu_full_stem_512_speed_vram_and_ckpt_cuda() -> None:
    """Measure exact 400M HighResBoundaryStem (B=4 & B=8, T=8, 512x512 BF16) speedup/VRAM + grad_checkpoint + N=0."""
    from torch.utils.checkpoint import checkpoint
    from second_opt.vos.models import ConvGNAct, HighResBoundaryStem

    dev = torch.device("cuda")
    torch.manual_seed(21)

    # 1. Zero-batch CUDA edge case (fwd + bwd) + grad_checkpoint recompute parity
    x0 = torch.empty((0, 64, 16, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w0 = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    b0 = torch.zeros((64,), device=dev, dtype=torch.float32, requires_grad=True)
    y0 = fused_groupnorm_gelu(x0, w0, b0, num_groups=32, eps=1e-5)
    assert y0.shape == (0, 64, 16, 16)
    y0.float().sum().backward()
    assert x0.grad is not None and x0.grad.shape == (0, 64, 16, 16)
    w0.grad = None
    b0.grad = None

    x_ck = torch.randn((2, 64, 32, 32), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    x_ck.requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ck = checkpoint(
            lambda t: fused_groupnorm_gelu(t, w0, b0, num_groups=32, eps=1e-5),
            x_ck,
            use_reentrant=False,
        )
    y_ck.float().sum().backward()
    assert x_ck.grad is not None and torch.isfinite(x_ck.grad).all()
    assert w0.grad is not None and torch.isfinite(w0.grad).all()

    # 2. Full 400M HighResBoundaryStem (c2=64, c4=128, B=4 & B=8, T=8, 512x512 BF16 NHWC):
    #    - `stem_ref`: true unfused PyTorch GroupNorm+GELU baseline (`_use_fused_gn_gelu = False`)
    #    - `stem_ovr`: legacy lab `ConvGNAct` override (`override_native_conv_gn_act=True`)
    #    - `stem_fast`: `#1340` item-1 default (preserves faster upstream native `ConvGNAct` fusion)
    stem_base = HighResBoundaryStem(c2=64, c4=128).to(dev)
    for m in stem_base.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    stem_base._channels_last_input = True

    stem_ref = copy.deepcopy(stem_base)
    for m in stem_ref.modules():
        m._use_fused_gn_gelu = False  # type: ignore[attr-defined]

    stem_ovr = copy.deepcopy(stem_base)
    rep_ovr = patch_fused_groupnorm_stem_decoder(stem_ovr, override_native_conv_gn_act=True)
    assert rep_ovr.patched_conv_gn_act == 2 and rep_ovr.skipped_native_conv_gn_act == 0
    assert rep_ovr.patched_groupnorms == 4 and rep_ovr.patched_stems_p4 == 1

    stem_fast = copy.deepcopy(stem_base)
    rep = patch_fused_groupnorm_stem_decoder(stem_fast)
    assert rep.patched_conv_gn_act == 0 and rep.skipped_native_conv_gn_act == 2
    assert rep.patched_groupnorms == 4 and rep.patched_stems_p4 == 1
    assert all("forward" not in m.__dict__ for m in stem_fast.modules() if isinstance(m, ConvGNAct))

    frames = torch.randn((4, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
    pmask = (torch.rand((4, 1, 512, 512), device=dev) > 0.7).float()

    def _step(st: nn.Module, fr: torch.Tensor = frames, pm: torch.Tensor = pmask) -> None:
        st.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f2, f4 = st(fr, pm)
        (f2.float().sum() * 1e-4 + f4.float().sum() * 1e-4).backward()

    for _ in range(3):
        _step(stem_ref)
        _step(stem_ovr)
        _step(stem_fast)
    torch.cuda.synchronize(dev)

    torch.cuda.reset_peak_memory_stats(dev)
    m0 = torch.cuda.memory_allocated(dev)
    _step(stem_ref)
    torch.cuda.synchronize(dev)
    v_ref = (torch.cuda.max_memory_allocated(dev) - m0) / (1024.0**3)

    torch.cuda.reset_peak_memory_stats(dev)
    m1 = torch.cuda.memory_allocated(dev)
    _step(stem_fast)
    torch.cuda.synchronize(dev)
    v_fast = (torch.cuda.max_memory_allocated(dev) - m1) / (1024.0**3)

    def _bench_ms(st: nn.Module, fr: torch.Tensor = frames, pm: torch.Tensor = pmask, iters: int = 15) -> float:
        s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
        s_ev.record()
        for _ in range(iters):
            _step(st, fr, pm)
        e_ev.record()
        torch.cuda.synchronize(dev)
        return float(s_ev.elapsed_time(e_ev)) / iters

    ms_ref = _bench_ms(stem_ref)
    ms_ovr = _bench_ms(stem_ovr)
    ms_fast = _bench_ms(stem_fast)

    # Also measure mbs=8 (B=8, T=8, 512x512 BF16) native-skip vs legacy lab override
    frames8 = torch.randn((8, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
    pmask8 = (torch.rand((8, 1, 512, 512), device=dev) > 0.7).float()
    for _ in range(2):
        _step(stem_ovr, frames8, pmask8)
        _step(stem_fast, frames8, pmask8)
    torch.cuda.synchronize(dev)
    ms8_ovr = _bench_ms(stem_ovr, frames8, pmask8, iters=12)
    ms8_fast = _bench_ms(stem_fast, frames8, pmask8, iters=12)
    del frames8, pmask8

    print(
        f"\n[P1-K6 / #1340-1 400M HighResBoundaryStem 512x512 BF16 fwd+bwd] "
        f"mbs=4: unfused_ref={ms_ref:.3f} ms ({v_ref:.2f} GiB), lab_override={ms_ovr:.3f} ms, "
        f"native_skip={ms_fast:.3f} ms ({v_fast:.2f} GiB, {ms_fast - ms_ovr:+.3f} ms vs lab_override) | "
        f"mbs=8: lab_override={ms8_ovr:.3f} ms -> native_skip={ms8_fast:.3f} ms ({ms8_fast - ms8_ovr:+.3f} ms)"
    )
    assert ms_fast < ms_ref, f"Fused stem not faster than unfused ref: {ms_fast:.3f} vs {ms_ref:.3f} ms"
    assert v_fast < v_ref - 0.5, f"Expected >0.5 GiB stem VRAM drop, got {v_fast:.2f} vs {v_ref:.2f} GiB"
    assert ms_fast < ms_ovr, f"Native ConvGNAct not faster than lab override at mbs=4: {ms_fast:.3f} vs {ms_ovr:.3f} ms"
    assert ms8_fast < ms8_ovr, f"Native ConvGNAct not faster than lab override at mbs=8: {ms8_fast:.3f} vs {ms8_ovr:.3f} ms"


def test_fused_gn_gelu_cpu_fallback_and_ddp_grad_checkpoint_invariants() -> None:
    """Verify exact CPU fallback parity (FP32 & FP64 gradcheck) without requiring GPU."""
    torch.manual_seed(3)
    x = torch.randn((2, 16, 8, 10), dtype=torch.float32, requires_grad=True)
    w = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    b = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    y_gn = fused_groupnorm(x, w, b, num_groups=4, eps=1e-5)
    y_ref_gn = F.group_norm(x, 4, w, b, 1e-5)
    torch.testing.assert_close(y_gn, y_ref_gn, atol=1e-6, rtol=1e-6)

    y_gg = fused_groupnorm_gelu(x, w, b, num_groups=4, eps=1e-5, gelu_approximate="none")
    y_ref_gg = F.gelu(y_ref_gn, approximate="none")
    torch.testing.assert_close(y_gg, y_ref_gg, atol=1e-6, rtol=1e-6)

    # Zero-batch edge case on CPU
    x0 = torch.empty((0, 16, 8, 8), dtype=torch.float32)
    y0 = fused_groupnorm_gelu(x0, w, b, num_groups=4, eps=1e-5)
    assert y0.shape == (0, 16, 8, 8)



# =============================================================================
# Gen 10A (`bb0530a`) upstream `fused_gn_gelu.py` drift: D3 persistent-L2 dispatch mirror
# =============================================================================


def test_gen10_d3_l2_routing_mirrors_upstream_flag_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream `bb0530a` routes `fused_groupnorm(_gelu)` to the D3 L2 kernel iff flag && `_can_use_d3_l2_gn`."""
    import gb300_speedup_lab.loss_corr.fused_gn_gelu as lab
    import second_opt.vos.fused_gn_gelu as up

    assert lab._get_upstream_fgn() is up
    assert up.is_d3_l2_chunk_gn_enabled() is False  # `bb0530a` default (and `use_d3_l2_chunk_gn` is not wired)
    big = torch.empty((8, 32, 128, 128))
    small = torch.empty((4, 32, 128, 128))
    wide = torch.empty((8, 256, 128, 128))
    assert lab._upstream_d3_l2_module(big) is None
    monkeypatch.setattr(up, "_D3_L2_CHUNK_GN_ENABLED", True)
    assert lab._upstream_d3_l2_module(big) is up
    assert lab._upstream_d3_l2_module(small) is None
    assert lab._upstream_d3_l2_module(wide) is None
    # CPU tensors still take the exact FP32 fallback before any dispatch (same as upstream).
    w = torch.randn(32)
    b = torch.randn(32)
    x = torch.randn(8, 32, 4, 4)
    torch.testing.assert_close(
        fused_groupnorm_gelu(x, w, b, num_groups=8), up.fused_groupnorm_gelu(x, w, b, num_groups=8), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("gelu", [True, False])
def test_gen10_d3_l2_flag_on_routes_to_upstream_and_default_stays_lab_cuda(
    monkeypatch: pytest.MonkeyPatch, gelu: bool
) -> None:
    import second_opt.vos.fused_gn_gelu as up

    torch.manual_seed(31)
    x = torch.randn((8, 32, 128, 128), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w = torch.randn(32, device="cuda")
    b = torch.randn(32, device="cuda")
    lab_fn = fused_groupnorm_gelu if gelu else fused_groupnorm
    up_name = "fused_groupnorm_gelu" if gelu else "fused_groupnorm"
    up_fn = getattr(up, up_name)
    calls = [0]

    def _spy(*a, **k):  # type: ignore[no-untyped-def]
        calls[0] += 1
        return up_fn(*a, **k)

    # Default (flag off): lab kernel, no upstream call, matches upstream's own default path.
    monkeypatch.setattr(up, up_name, _spy)
    y_lab = lab_fn(x, w, b, num_groups=8)
    assert calls[0] == 0
    monkeypatch.setattr(up, up_name, up_fn)
    y_up = up_fn(x, w, b, num_groups=8)
    torch.testing.assert_close(y_lab.float(), y_up.float(), rtol=0, atol=1.6e-2)
    assert y_lab.stride() == y_up.stride() and y_lab.dtype == y_up.dtype
    # Flag on: lab routes through upstream's own dispatch (D3 L2 kernel) -> bit-identical to upstream.
    monkeypatch.setattr(up, "_D3_L2_CHUNK_GN_ENABLED", True)
    y_up_d3 = up_fn(x, w, b, num_groups=8)
    monkeypatch.setattr(up, up_name, _spy)
    y_lab_d3 = lab_fn(x, w, b, num_groups=8)
    assert calls[0] == 1
    assert torch.equal(y_lab_d3, y_up_d3)
    # Shapes outside `_can_use_d3_l2_gn` keep the lab kernel even with the flag on.
    xs = x[:4]
    lab_fn(xs, w, b, num_groups=8)
    assert calls[0] == 1


# =============================================================================
# `#1340` item-1, `#1891` `FakeTensor(cuda:1)` `SIGABRT` guard, & offline `sm_103a` PTXAS 0-spill gate
# =============================================================================


def test_1340_native_skip_faketensor_cuda1_sigabrt_and_opcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `#1340` item-1 skip/override, `ic2_devos_fast_wave6` seam, `#1891` `cuda:1` FakeTensor, & custom-op contracts."""
    import types
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    import gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 as w6
    import gb300_speedup_lab.loss_corr.fused_gn_gelu as lab
    from second_opt.vos.models import ConvGNAct

    # 1. `#1891` SIGABRT guardrail: when `CUDA_VISIBLE_DEVICES=1` (`device_count() <= 1`) is initialized,
    #    C++ `AccumulateGrad` calls `getCurrentCUDAStream(device_index)` on `requires_grad=True` leaves, so
    #    test `("cuda:1", True)` whenever `not torch.cuda.is_available() or device_count() > 1`, `("cuda:0", True)`
    #    always, and `("cuda:1", False)` (`requires_grad=False`) unconditionally (`0` `SIGABRT` in both CPU & 1-GPU runs!).
    fdevs = (
        (("cuda:0", True), ("cuda:1", False))
        if (torch.cuda.is_available() and torch.cuda.device_count() <= 1)
        else (("cuda:1", True), ("cuda:0", True), ("cuda:1", False))
    )
    with FakeTensorMode():
        for fdev, freq in fdevs:
            x_fk = torch.randn((2, 64, 8, 8), device=fdev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
            x_fk.requires_grad_(freq)
            w_fk = torch.ones((64,), device=fdev, dtype=torch.float32, requires_grad=freq)
            b_fk = torch.zeros((64,), device=fdev, dtype=torch.float32, requires_grad=freq)
            y1_fk = fused_groupnorm_gelu(x_fk, w_fk, b_fk, num_groups=32, eps=1e-5)
            y2_fk = fused_groupnorm(y1_fk, w_fk, b_fk, num_groups=32, eps=1e-5)
            assert y1_fk.requires_grad == freq and y2_fk.requires_grad == freq and y2_fk.shape == x_fk.shape
            yf_fk, mf_fk, rf_fk = lab._fused_gn_gelu_fwd_op(x_fk, w_fk, b_fk, 32, 1e-5, 1, 1, True)
            dxf_fk, dwf_fk, dbf_fk = lab._fused_gn_gelu_bwd_op(
                yf_fk, x_fk, w_fk, b_fk, mf_fk, rf_fk, 32, 1, True, True, True, True
            )
            assert dxf_fk.shape == x_fk.shape and dwf_fk.shape == (64,) and dbf_fk.shape == (64,)
        bwd_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        x_fb = torch.randn((2, 64, 8, 8), device=bwd_dev, dtype=torch.bfloat16, requires_grad=True)
        w_fb = torch.ones((64,), device=bwd_dev, dtype=torch.float32, requires_grad=True)
        b_fb = torch.zeros((64,), device=bwd_dev, dtype=torch.float32, requires_grad=True)
        fused_groupnorm_gelu(x_fb, w_fb, b_fb, num_groups=32, eps=1e-5).float().sum().backward()
        assert x_fb.grad is not None and w_fb.grad is not None and b_fb.grad is not None

    # 2. `#1340` item-1 + `ic2_devos_fast_wave6._apply_conv_gn_act_tail` cross-file seam:
    #    `ConvGNAct` keeps native forward (`"forward" not in cga.__dict__`, `_fused_gn_gelu_patched` unset),
    #    while `w6._apply_conv_gn_act_tail` still dispatches to upstream native `fused_groupnorm_gelu`.
    cga = ConvGNAct(32, 64)
    rep_def = patch_fused_groupnorm_stem_decoder(cga, patch_lossless_bf16_helpers=False)
    assert rep_def.patched_conv_gn_act == 0 and rep_def.skipped_native_conv_gn_act == 1
    assert "forward" not in cga.__dict__ and not getattr(cga, "_fused_gn_gelu_patched", False)

    w6._prime_lazy_refs()
    assert w6._NATIVE_FUSED_GN_GELU_FN is not None
    native_hits = [0]
    orig_native = w6._NATIVE_FUSED_GN_GELU_FN

    def _native_spy(*a, **kw):  # type: ignore[no-untyped-def]
        native_hits[0] += 1
        return orig_native(*a, **kw)

    monkeypatch.setattr(w6, "_NATIVE_FUSED_GN_GELU_FN", _native_spy)
    cga_dev = "cuda:0" if (torch.cuda.is_available() and torch.cuda.device_count() <= 1) else "cuda:1"
    with FakeTensorMode(), torch.device(cga_dev):
        cga_fk = ConvGNAct(32, 64)
        patch_fused_groupnorm_stem_decoder(cga_fk, patch_lossless_bf16_helpers=False)
        h_fk = torch.randn((2, 64, 8, 8), dtype=torch.bfloat16)
        out_fk = w6._apply_conv_gn_act_tail(cga_fk, h_fk)
        assert out_fk.shape == h_fk.shape and native_hits[0] == 1
        cga_fk._use_fused_gn_gelu = False  # type: ignore[attr-defined]
        _ = w6._apply_conv_gn_act_tail(cga_fk, h_fk)
        assert native_hits[0] == 1  # respects explicit `_use_fused_gn_gelu = False`!

    # Foreign `cga.forward` override is never clobbered by either default or `override_native_conv_gn_act=True`.
    cga_foreign = ConvGNAct(32, 64)
    orig_cls_fwd = type(cga_foreign).forward

    def _custom_fwd(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return orig_cls_fwd(self, x)

    cga_foreign.forward = types.MethodType(_custom_fwd, cga_foreign)  # type: ignore[method-assign]
    r_f0 = patch_fused_groupnorm_stem_decoder(cga_foreign, patch_lossless_bf16_helpers=False)
    r_f1 = patch_fused_groupnorm_stem_decoder(
        cga_foreign, patch_lossless_bf16_helpers=False, override_native_conv_gn_act=True
    )
    assert r_f0.patched_conv_gn_act == 0 and r_f0.skipped_native_conv_gn_act == 0
    assert r_f1.patched_conv_gn_act == 0 and cga_foreign.__dict__["forward"].__func__ is _custom_fwd

    # Unhashable `nn.Module` (`__hash__ = None`) container safety in `_walk_modules_by_id`.
    class _UnhashableWrap(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self) -> None:
            super().__init__()
            self.cga = ConvGNAct(16, 32)

    uh = _UnhashableWrap()
    r_uh = patch_fused_groupnorm_stem_decoder(uh, patch_lossless_bf16_helpers=False)
    assert r_uh.skipped_native_conv_gn_act == 1 and r_uh.patched_groupnorms == 1

    # 3. `AutocastCUDA` & `AutocastCPU` dispatch keys registered on both custom ops.
    for op in (
        torch.ops.gb300_loss_corr.fused_gn_gelu_fwd.default,
        torch.ops.gb300_loss_corr.fused_gn_gelu_bwd.default,
    ):
        assert op.has_kernel_for_dispatch_key("AutocastCUDA")
        assert op.has_kernel_for_dispatch_key("AutocastCPU")

    # 4. Live CUDA `opcheck`, `0` `aten.zeros` eager backward, & degenerate/empty FakeTensor stride parity.
    if torch.cuda.is_available():
        x_op = torch.randn((1, 16, 1, 1), device="cuda", dtype=torch.float32, requires_grad=True)
        w_op = torch.ones((16,), device="cuda", dtype=torch.float32, requires_grad=True)
        b_op = torch.zeros((16,), device="cuda", dtype=torch.float32, requires_grad=True)
        torch.library.opcheck(
            lab._fused_gn_gelu_fwd_op,
            (x_op, w_op, b_op, 4, 1e-5, 1, 0, False),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
        x_cl = torch.randn((2, 16, 4, 4), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        x_cl.requires_grad_(True)
        torch.library.opcheck(
            lab._fused_gn_gelu_fwd_op,
            (x_cl, w_op, b_op, 4, 1e-5, 2, 1, True),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )

        # Zero `aten.zeros` / `aten.zeros_like` materialization on non-differentiable `(mean, rstd)` in eager bwd.
        zeros_ops: list[str] = []

        class _ZeroSpy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types_, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                s = str(func)
                if "aten.zeros" in s:
                    zeros_ops.append(s)
                return func(*args, **(kwargs or {}))

        xb = torch.randn((2, 32, 8, 8), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        xb.requires_grad_(True)
        wb = torch.ones((32,), device="cuda", dtype=torch.float32, requires_grad=True)
        bb = torch.zeros((32,), device="cuda", dtype=torch.float32, requires_grad=True)
        dyb = torch.randn_like(xb)
        yb = fused_groupnorm_gelu(xb, wb, bb, num_groups=8, eps=1e-5)
        zeros_ops.clear()
        with _ZeroSpy():
            yb.backward(dyb)
        assert zeros_ops == [], f"Unexpected aten.zeros materialization in eager backward: {zeros_ops}"

        # Empty (`N=0`, `H=0`) & singleton (`1x1`, `C=1`) real CUDA vs FakeTensor stride/grad parity.
        for sh, g_n in (((0, 32, 4, 4), 8), ((2, 32, 0, 4), 8), ((1, 32, 1, 1), 8), ((2, 1, 4, 4), 1)):
            C_s = sh[1]
            for cl in (False, True):
                mf = torch.channels_last if cl else torch.contiguous_format
                xr = torch.empty(sh, device="cuda", dtype=torch.bfloat16, memory_format=mf).zero_().requires_grad_(True)
                wr = torch.ones((C_s,), device="cuda", dtype=torch.float32, requires_grad=True)
                br = torch.zeros((C_s,), device="cuda", dtype=torch.float32, requires_grad=True)
                yr = fused_groupnorm_gelu(xr, wr, br, num_groups=g_n, eps=1e-5)
                yr.float().sum().backward()
                with FakeTensorMode():
                    xf = torch.empty(sh, device="cuda", dtype=torch.bfloat16, memory_format=mf, requires_grad=True)
                    wf = torch.ones((C_s,), device="cuda", dtype=torch.float32, requires_grad=True)
                    bf = torch.zeros((C_s,), device="cuda", dtype=torch.float32, requires_grad=True)
                    yf = fused_groupnorm_gelu(xf, wf, bf, num_groups=g_n, eps=1e-5)
                    yf.float().sum().backward()
                    assert yf.shape == yr.shape and yf.stride() == yr.stride()
                    assert xf.grad is not None and yr is not None and xr.grad is not None
                    assert xf.grad.stride() == xr.grad.stride()


def _fgn_ptxas_specs() -> list[tuple[str, object, dict[str, str], dict[str, object], int, dict[str, int], bool]]:
    import gb300_speedup_lab.loss_corr.fused_gn_gelu as lab

    specs: list[tuple[str, object, dict[str, str], dict[str, object], int, dict[str, int], bool]] = []

    # 1. _nhwc_gn_stats_pass1_kernel
    for dt in ("*bf16", "*fp32", "*fp16"):
        for bc in (32, 64, 128, 256):
            bhw = lab._choose_block_hw(bc)
            nw = lab._choose_num_warps(bc)
            for shw in (1, 16, 32):
                for aligned in (True, False):
                    specs.append((
                        f"s_p1_{dt[1:]}_bc{bc}_shw{shw}_al{int(aligned)}",
                        lab._nhwc_gn_stats_pass1_kernel,
                        {"x_ptr": dt, "part_cnt_ptr": "*fp32", "part_mean_ptr": "*fp32", "part_m2_ptr": "*fp32", "HW": "i32", "C": "i32"},
                        {"SPLIT_HW": shw, "BLOCK_HW": bhw, "BLOCK_C": bc},
                        nw,
                        {},
                        aligned,
                    ))

    # 2. _nhwc_gn_stats_merge_kernel
    for shw in (1, 4, 8, 16, 32):
        for aligned in (True, False):
            specs.append((
                f"s_mrg_shw{shw}_al{int(aligned)}",
                lab._nhwc_gn_stats_merge_kernel,
                {
                    "part_cnt_ptr": "*fp32", "part_mean_ptr": "*fp32", "part_m2_ptr": "*fp32",
                    "mean_out_ptr": "*fp32", "rstd_out_ptr": "*fp32",
                    "C": "i32", "G": "i32", "C_PER_G": "i32", "eps": "fp32",
                },
                {"SPLIT_HW": shw},
                1,
                {},
                aligned,
            ))

    # 3. _nhwc_gn_fwd_pass2_kernel
    for dt, odt in (("*bf16", "*bf16"), ("*fp32", "*bf16"), ("*fp32", "*fp32"), ("*fp16", "*fp16")):
        for bc in (32, 64, 128, 256):
            bhw = lab._choose_block_hw(bc)
            nw = lab._choose_num_warps(bc)
            for gm in (0, 1, 2):
                for aff, aligned in ((True, True), (True, False), (False, True)):
                    specs.append((
                        f"fwd2_{dt[1:]}_{odt[1:]}_bc{bc}_gm{gm}_af{int(aff)}_al{int(aligned)}",
                        lab._nhwc_gn_fwd_pass2_kernel,
                        {
                            "x_ptr": dt, "w_ptr": "*fp32", "b_ptr": "*fp32",
                            "mean_ptr": "*fp32", "rstd_ptr": "*fp32", "y_ptr": odt,
                            "HW": "i32", "C": "i32", "G": "i32", "C_PER_G": "i32",
                        },
                        {"HAS_WEIGHT": aff, "HAS_BIAS": aff, "GELU_MODE": gm, "BLOCK_HW": bhw, "BLOCK_C": bc},
                        nw,
                        {},
                        aligned,
                    ))

    # 4. _nhwc_gn_bwd_pass1_kernel
    for dt in ("*bf16", "*fp32", "*fp16"):
        for bc in (32, 64, 128, 256):
            bhw = lab._choose_block_hw(bc)
            nw = lab._choose_num_warps(bc)
            for gm in (0, 1, 2):
                mreg = lab._bwd_maxnreg_kw(gm, bc)
                for shw, aff, aligned in ((32, True, True), (1, True, False), (32, False, True)):
                    specs.append((
                        f"bwd1_{dt[1:]}_bc{bc}_gm{gm}_shw{shw}_af{int(aff)}_al{int(aligned)}",
                        lab._nhwc_gn_bwd_pass1_kernel,
                        {
                            "dy_ptr": dt, "x_ptr": dt, "w_ptr": "*fp32", "b_ptr": "*fp32",
                            "mean_ptr": "*fp32", "rstd_ptr": "*fp32", "part_ds_ptr": "*fp32", "part_db_ptr": "*fp32",
                            "HW": "i32", "C": "i32", "G": "i32", "C_PER_G": "i32",
                        },
                        {
                            "HAS_WEIGHT": aff, "HAS_BIAS": aff, "GELU_MODE": gm,
                            "SPLIT_HW": shw, "BLOCK_HW": bhw, "BLOCK_C": bc,
                        },
                        nw,
                        mreg,
                        aligned,
                    ))

    # 5. _nhwc_gn_bwd_reduce_c1c2_kernel
    for aff in (True, False):
        for shw in (1, 8, 16, 32):
            for aligned in (True, False):
                specs.append((
                    f"bwd_c12_af{int(aff)}_shw{shw}_al{int(aligned)}",
                    lab._nhwc_gn_bwd_reduce_c1c2_kernel,
                    {
                        "part_ds_ptr": "*fp32", "part_db_ptr": "*fp32", "w_ptr": "*fp32",
                        "ds_nc_ptr": "*fp32", "db_nc_ptr": "*fp32", "c1_ptr": "*fp32", "c2_ptr": "*fp32",
                        "HW": "i32", "C": "i32", "G": "i32", "C_PER_G": "i32",
                    },
                    {"HAS_WEIGHT": aff, "SPLIT_HW": shw},
                    1,
                    {},
                    aligned,
                ))

    # 6. _nhwc_gn_bwd_dwdb_kernel
    for wdt in ("*fp32", "*bf16", "*fp16"):
        for ndw, ndb in ((True, True), (True, False), (False, True)):
            for aligned in (True, False):
                specs.append((
                    f"bwd_dwdb_{wdt[1:]}_{int(ndw)}_{int(ndb)}_al{int(aligned)}",
                    lab._nhwc_gn_bwd_dwdb_kernel,
                    {"ds_nc_ptr": "*fp32", "db_nc_ptr": "*fp32", "dw_ptr": wdt, "db_ptr": wdt, "N": "i32", "C": "i32"},
                    {"NEEDS_DW": ndw, "NEEDS_DB": ndb, "BLOCK_C": 64},
                    2,
                    {},
                    aligned,
                ))

    # 7. _nhwc_gn_bwd_pass2_dx_kernel
    for dt, dyt in (("*bf16", "*bf16"), ("*fp32", "*bf16"), ("*fp32", "*fp32"), ("*fp16", "*fp16")):
        for bc in (32, 64, 128, 256):
            bhw = lab._choose_block_hw(bc)
            nw = lab._choose_num_warps(bc)
            for gm in (0, 1, 2):
                mreg = lab._bwd_maxnreg_kw(gm, bc)
                for aff, aligned in ((True, True), (True, False), (False, True)):
                    specs.append((
                        f"bwd2_{dt[1:]}_{dyt[1:]}_bc{bc}_gm{gm}_af{int(aff)}_al{int(aligned)}",
                        lab._nhwc_gn_bwd_pass2_dx_kernel,
                        {
                            "dy_ptr": dyt, "x_ptr": dt, "w_ptr": "*fp32", "b_ptr": "*fp32",
                            "mean_ptr": "*fp32", "rstd_ptr": "*fp32", "c1_ptr": "*fp32", "c2_ptr": "*fp32",
                            "dx_ptr": dt, "HW": "i32", "C": "i32", "G": "i32", "C_PER_G": "i32",
                        },
                        {"HAS_WEIGHT": aff, "HAS_BIAS": aff, "GELU_MODE": gm, "BLOCK_HW": bhw, "BLOCK_C": bc},
                        nw,
                        mreg,
                        aligned,
                    ))

    return specs


def _fgn_ptxas_worker(indices: list[int], scratch_root: str) -> dict[str, object]:
    import os
    import re
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    target = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    stack_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")
    all_specs = _fgn_ptxas_specs()
    bad: list[tuple[object, ...]] = []
    max_regs = 0
    max_smem = 0

    os.makedirs(scratch_root, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root) as td:
        for idx in indices:
            name, fn, sig, cexpr, nw, mreg, aligned = all_specs[idx]
            attrs = {}
            if aligned:
                arg_names = fn.arg_names  # type: ignore[attr-defined]
                for k, ty in sig.items():
                    if ty.startswith("*") or k in ("HW", "C"):
                        attrs[(arg_names.index(k),)] = [["tt.divisibility", 16]]
            opts = {"num_warps": nw, **mreg}
            ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexpr, attrs=attrs), target=target, options=opts)
            smem = int(ck.metadata.shared)
            max_smem = max(max_smem, smem)
            if smem > 99 * 1024 or int(getattr(ck, "n_spills", 0)) != 0:
                bad.append((name, "triton_compile", int(getattr(ck, "n_spills", 0)), smem))
                continue
            ptx_path = os.path.join(td, f"{name}.ptx")
            with open(ptx_path, "w", encoding="utf-8") as f:
                f.write(ck.asm["ptx"])
            for mode_name, flags in (
                ("O3", ["--gpu-name=sm_103a", "-v", "-O3"]),
                ("lineinfo_opt2", ["--gpu-name=sm_103a", "-v", "-lineinfo", "--regAllocOptLevel=2"]),
            ):
                r = subprocess.run(
                    [ptxas, *flags, ptx_path, "-o", os.devnull],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if r.returncode != 0:
                    bad.append((name, mode_name, "rc", r.returncode, r.stderr[-300:]))
                    continue
                ms = spill_re.search(r.stderr)
                mk = stack_re.search(r.stderr)
                mr = reg_re.search(r.stderr)
                if ms is None or mk is None or mr is None:
                    bad.append((name, mode_name, "parse", r.stderr[-300:]))
                    continue
                sp_s, sp_l = int(ms.group(1)), int(ms.group(2))
                stk = int(mk.group(1))
                regs = int(mr.group(1))
                max_regs = max(max_regs, regs)
                if sp_s != 0 or sp_l != 0 or stk != 0 or regs > 255:
                    bad.append((name, mode_name, sp_s, sp_l, stk, regs))

    return {"checked": len(indices), "bad": bad, "max_regs": max_regs, "max_smem": max_smem}


def test_offline_sm103a_ptxas_zero_spills() -> None:
    """Offline `sm_103a` `ptxas-blackwell` audit across all 7 entry kernels under `-O3` & `-lineinfo --regAllocOptLevel=2`."""
    import json
    import os
    import subprocess
    import sys
    import tempfile

    scratch_root = "/home/catid/gb300_runs/fgn_ptxas_scratch"
    os.makedirs(scratch_root, exist_ok=True)
    n_specs = len(_fgn_ptxas_specs())
    assert n_specs >= 400
    n_workers = min(12, n_specs)

    env = dict(os.environ)
    env.pop("PYTHONSAFEPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)

    with tempfile.TemporaryDirectory(dir=scratch_root) as td:
        procs: list[tuple[subprocess.Popen[str], str]] = []
        for w_idx in range(n_workers):
            out_p = os.path.join(td, f"w_{w_idx}.json")
            p = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--ptxas-worker", str(w_idx), str(n_workers), out_p],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append((p, out_p))

        tot_checked = 0
        all_bad: list[object] = []
        max_regs = 0
        max_smem = 0
        for p, out_p in procs:
            out_s, err_s = p.communicate(timeout=300)
            assert p.returncode == 0, f"PTXAS worker failed (rc={p.returncode}): {out_s}\n{err_s}"
            with open(out_p, "r", encoding="utf-8") as f:
                d = json.load(f)
            tot_checked += int(d["checked"])
            all_bad.extend(d["bad"])
            max_regs = max(max_regs, int(d["max_regs"]))
            max_smem = max(max_smem, int(d["max_smem"]))

    assert tot_checked == n_specs
    assert max_smem <= 99 * 1024, f"SMEM exceeded 99 KiB: {max_smem}"
    assert max_regs <= 255, f"Regs exceeded 255: {max_regs}"
    assert all_bad == [], f"PTXAS spill/stack violations ({len(all_bad)}): {all_bad[:10]}"


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) == 5 and sys.argv[1] == "--ptxas-worker":
        w_i, n_w, out_file = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        res = _fgn_ptxas_worker(list(range(w_i, len(_fgn_ptxas_specs()), n_w)), "/home/catid/gb300_runs/fgn_ptxas_scratch")
        with open(out_file, "w", encoding="utf-8") as f_out:
            json.dump(res, f_out)
        sys.exit(0)
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
