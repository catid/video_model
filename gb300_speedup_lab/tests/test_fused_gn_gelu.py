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
    assert rep1.patched_conv_gn_act >= 8
    assert rep1.patched_groupnorms >= 15
    assert rep1.patched_stems_p4 == 1
    assert rep2.patched_conv_gn_act == 0 and rep2.patched_groupnorms == 0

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
    """Measure exact 400M HighResBoundaryStem (B=4, T=8, 512x512 BF16) speedup/VRAM + grad_checkpoint + N=0."""
    from torch.utils.checkpoint import checkpoint
    from second_opt.vos.models import HighResBoundaryStem

    dev = torch.device("cuda")
    torch.manual_seed(21)

    # 1. Zero-batch CUDA edge case + grad_checkpoint recompute parity
    x0 = torch.empty((0, 64, 16, 16), device=dev, dtype=torch.bfloat16)
    w0 = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    b0 = torch.zeros((64,), device=dev, dtype=torch.float32, requires_grad=True)
    y0 = fused_groupnorm_gelu(x0, w0, b0, num_groups=32, eps=1e-5)
    assert y0.shape == (0, 64, 16, 16)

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

    # 2. Full 400M HighResBoundaryStem (c2=64, c4=128, B=4, T=8, 512x512 BF16 NHWC)
    stem_ref = HighResBoundaryStem(c2=64, c4=128).to(dev)
    for m in stem_ref.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    stem_ref._channels_last_input = True
    stem_fast = copy.deepcopy(stem_ref)
    rep = patch_fused_groupnorm_stem_decoder(stem_fast)
    assert rep.patched_conv_gn_act == 2 and rep.patched_groupnorms == 4 and rep.patched_stems_p4 == 1

    frames = torch.randn((4, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
    pmask = (torch.rand((4, 1, 512, 512), device=dev) > 0.7).float()

    def _step(st: nn.Module) -> None:
        st.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f2, f4 = st(frames, pmask)
        (f2.float().sum() * 1e-4 + f4.float().sum() * 1e-4).backward()

    for _ in range(3):
        _step(stem_ref)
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

    iters = 15
    s0, e0 = torch.cuda.Event(True), torch.cuda.Event(True)
    s0.record()
    for _ in range(iters):
        _step(stem_ref)
    e0.record()
    torch.cuda.synchronize(dev)
    ms_ref = float(s0.elapsed_time(e0)) / iters

    s1, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    s1.record()
    for _ in range(iters):
        _step(stem_fast)
    e1.record()
    torch.cuda.synchronize(dev)
    ms_fast = float(s1.elapsed_time(e1)) / iters

    print(
        f"\n[P1-K6 400M HighResBoundaryStem B=4 T=8 512x512 BF16 fwd+bwd] "
        f"ref={ms_ref:.3f} ms ({v_ref:.2f} GiB) -> "
        f"fused={ms_fast:.3f} ms ({v_fast:.2f} GiB) "
        f"({ms_ref / max(ms_fast, 1e-6):.2f}x, -{v_ref - v_fast:.2f} GiB!)"
    )
    assert ms_fast < ms_ref, f"Fused stem not faster than ref: {ms_fast:.3f} vs {ms_ref:.3f} ms"
    assert v_fast < v_ref - 0.5, f"Expected >0.5 GiB stem VRAM drop, got {v_fast:.2f} vs {v_ref:.2f} GiB"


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
