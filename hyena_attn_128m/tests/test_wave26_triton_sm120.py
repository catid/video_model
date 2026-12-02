"""Wave-26 CPU verification suite for `wave26_triton_sm120.patch`.

Verifies:
1. Fused NHWC `GroupNorm (+ GELU)` (`distill_vos::fused_gn_gelu_fwd/bwd`) exact fwd+bwd parity,
   arbitrary `C_PER_G` (incl. `C_PER_G=3` `GN(16,48)` & `C_PER_G=6` `GN(8,48)`), prime/boundary shapes,
   extreme mean-shift (`|mean|=1e5, std=1e-2`) cancellation immunity, strict `[A06]` `channels_last`
   detection & stride preservation, FP32 `dw/db` under `autocast(bf16)`, and `0` Dynamo graph breaks
   under `torch.compile(backend="aot_eager", fullgraph=True)`.
2. `S18-P1` `dw2d_dw` (`distill_vos::dwconv2d_s18_fwd/bwd` & `TritonDWConv2d(nn.Conv2d)`) exact
   fwd+bwd parity for `K in (3, 5, 7)`, prime & tiny (`1x1`, `2x2`) shapes, BOTH NCHW and
   `--channels-last` exact `dw.stride() == weight.stride()` & `dx.stride() == x.stride()` preservation
   (0 DDP `reducer.cpp:335` stride warnings), FP32 `dw/db` under `autocast(bf16)`, and `0` Dynamo
   graph breaks under `torch.compile(backend="aot_eager", fullgraph=True)`.
3. Native model wiring (`ResBlock2D`, `ConvNeXtBlock2D`, `FusedGNGELUSequential`, `CausalSTHyena2D1DBlock`,
   `vid_vit5_s8_sprint_compic2_128m`): 100% `state_dict()` key preservation, `isinstance(m, nn.Conv2d)`
   & `isinstance(m, nn.Sequential)` & `isinstance(m, nn.GroupNorm)` intact, `0` `RMSNorm2D`, `0` `use_quack`,
   `0` Dynamo graph breaks, and clean `DISTILL_VOS_TRITON_SM120=0/1` toggle.
"""

from __future__ import annotations

import inspect
from typing import Optional, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import triton_sm120_ops as t_ops
from src.models.compic2 import PS4xCompIC2MaskDecoder
from src.models.components import (
    ConvNeXtBlock2D,
    HybridStemFPNNeck,
    ResBlock2D,
    SharedMaskValueEncoder,
)
from src.models.distill_vos_models import build_distill_vos_model
from src.models.st_blocks import CausalSTConvBlock, CausalSTHyena2D1DBlock
from src.models.triton_sm120_ops import (
    FusedGNGELUSequential,
    TritonDWConv2d,
    _is_strict_channels_last,
    dwconv2d_s18,
    fused_groupnorm,
    fused_groupnorm_gelu,
    is_triton_sm120_enabled,
    refresh_triton_sm120_env,
    set_triton_sm120_enabled,
)


def test_strict_channels_last_a06_disambiguation() -> None:
    """Verify `[A06]` stride-level `channels_last` check distinguishes `1x1` & `C=1` cleanly."""
    for shape in [(2, 48, 19, 23), (2, 48, 1, 1), (2, 1, 8, 8), (2, 64, 1, 5), (1, 48, 1, 1)]:
        x_nchw = torch.empty(shape)
        x_nhwc = torch.empty(shape, memory_format=torch.channels_last)
        assert not _is_strict_channels_last(x_nchw), f"False positive on NCHW {shape} stride={x_nchw.stride()}"
        assert _is_strict_channels_last(x_nhwc), f"False negative on NHWC {shape} stride={x_nhwc.stride()}"


@pytest.mark.parametrize("shape_g", [
    ((3, 48, 19, 23), 16),   # C_PER_G = 3 (non-pow2!) + prime H, W
    ((2, 48, 17, 29), 8),    # CompIC2 GN(8, 48), C_PER_G = 6
    ((2, 64, 33, 51), 16),   # odd H, W
    ((2, 32, 1, 1), 8),      # 1x1 boundary
    ((2, 16, 7, 1), 16),     # C_PER_G = 1 (InstanceNorm)
    ((2, 17, 11, 13), 1),    # prime C, G = 1
    ((0, 32, 8, 8), 8),      # N = 0 empty batch
])
@pytest.mark.parametrize("gelu_approx", [None, "none", "tanh"])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("affine", [True, False])
def test_fused_gn_gelu_custom_op_fwd_bwd_parity(
    shape_g: Tuple[Tuple[int, int, int, int], int],
    gelu_approx: Optional[str],
    channels_last: bool,
    affine: bool,
) -> None:
    shape, num_groups = shape_g
    n, c, h, w = shape
    g = torch.Generator().manual_seed(123)
    x_base = torch.randn(shape, generator=g, dtype=torch.float32)
    if channels_last:
        x_cl = torch.empty(shape, dtype=torch.float32, memory_format=torch.channels_last)
        x_cl.copy_(x_base)
        x_base = x_cl
    dy = torch.randn(shape, generator=g, dtype=torch.float32)
    if channels_last:
        dy_cl = torch.empty(shape, dtype=torch.float32, memory_format=torch.channels_last)
        dy_cl.copy_(dy)
        dy = dy_cl

    w_base = torch.randn((c,), generator=g, dtype=torch.float32) if affine else None
    b_base = torch.randn((c,), generator=g, dtype=torch.float32) if affine else None

    x_ref = x_base.clone().detach().requires_grad_(True)
    w_ref = w_base.clone().detach().requires_grad_(True) if w_base is not None else None
    b_ref = b_base.clone().detach().requires_grad_(True) if b_base is not None else None

    y_ref = F.group_norm(x_ref, num_groups, w_ref, b_ref, eps=1e-5)
    if gelu_approx is not None:
        y_ref = F.gelu(y_ref, approximate=gelu_approx)
    if n > 0:
        y_ref.backward(dy)

    x_op = x_base.clone().detach().requires_grad_(True)
    w_op = w_base.clone().detach().requires_grad_(True) if w_base is not None else None
    b_op = b_base.clone().detach().requires_grad_(True) if b_base is not None else None

    if gelu_approx is None:
        y_op = fused_groupnorm(x_op, w_op, b_op, num_groups=num_groups, eps=1e-5, force_custom_op=True)
    else:
        y_op = fused_groupnorm_gelu(
            x_op, w_op, b_op, num_groups=num_groups, eps=1e-5, gelu_approximate=gelu_approx, force_custom_op=True
        )
    if n > 0:
        y_op.backward(dy)

    assert y_op.shape == y_ref.shape
    assert _is_strict_channels_last(y_op) == channels_last
    if n > 0:
        assert (y_op - y_ref).abs().max().item() < 1e-5
        assert x_op.grad is not None and x_ref.grad is not None
        assert _is_strict_channels_last(x_op.grad) == channels_last
        assert (x_op.grad - x_ref.grad).abs().max().item() < 1e-5
        if affine:
            assert w_op is not None and w_ref is not None and w_op.grad is not None and w_ref.grad is not None
            assert b_op is not None and b_ref is not None and b_op.grad is not None and b_ref.grad is not None
            torch.testing.assert_close(w_op.grad, w_ref.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(b_op.grad, b_ref.grad, rtol=1e-4, atol=1e-4)


def test_fused_gn_gelu_extreme_mean_shift_and_bf16_autocast() -> None:
    """Verify exact mean-centering under `|mean|=1e5, std=1e-2` vs FP64 ground truth (ZERO RMSNorm2D!) & BF16 autocast."""
    g = torch.Generator().manual_seed(404)
    x_base = (torch.randn((2, 48, 17, 23), generator=g) * 1e-2 + 1e5).contiguous(memory_format=torch.channels_last)
    w_base = torch.randn((48,), generator=g)
    b_base = torch.randn((48,), generator=g)
    dy = torch.randn((2, 48, 17, 23), generator=g).contiguous(memory_format=torch.channels_last)

    # Compare against exact contiguous FP64 ground truth (PyTorch CPU channels_last F.group_norm cancels even in FP64!)
    x_64 = x_base.double().contiguous().detach().requires_grad_(True)
    y_64 = F.gelu(F.group_norm(x_64, 16, w_base.double(), b_base.double(), eps=1e-5), approximate="none")
    y_64.backward(dy.double().contiguous())

    x_o = x_base.clone().requires_grad_(True)
    y_o = fused_groupnorm_gelu(x_o, w_base, b_base, num_groups=16, eps=1e-5, gelu_approximate="none", force_custom_op=True)
    y_o.backward(dy)
    assert torch.isfinite(y_o).all() and torch.isfinite(x_o.grad).all()
    assert (y_o.double() - y_64).abs().max().item() < 1e-4

    # At |mean|=1e4, std=1e-1 (where naive E[X^2]-E[X]^2 still cancels completely!), BOTH fwd & bwd match FP64!
    x_base2 = (torch.randn((2, 48, 17, 23), generator=g) * 1e-1 + 1e4).contiguous(memory_format=torch.channels_last)
    x_64_2 = x_base2.double().contiguous().detach().requires_grad_(True)
    y_64_2 = F.gelu(F.group_norm(x_64_2, 16, w_base.double(), b_base.double(), eps=1e-5), approximate="none")
    y_64_2.backward(dy.double().contiguous())
    x_o2 = x_base2.clone().requires_grad_(True)
    y_o2 = fused_groupnorm_gelu(x_o2, w_base, b_base, num_groups=16, eps=1e-5, gelu_approximate="none", force_custom_op=True)
    y_o2.backward(dy)
    assert (y_o2.double() - y_64_2).abs().max().item() < 1e-4
    rel_l2_dx = (x_o2.grad.double() - x_64_2.grad).norm() / x_64_2.grad.norm().clamp_min(1e-12)
    assert float(rel_l2_dx) < 5e-3, f"Expected rel_l2 < 5e-3 at |mean|=1e4, std=1e-1, got {float(rel_l2_dx)}"

    # BF16 autocast with FP32 weight/bias: output is BF16, dw/db stay strictly FP32!
    x_bf = torch.randn((2, 48, 19, 23), generator=g, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    x_bf.requires_grad_(True)
    w_fp32 = torch.randn((48,), generator=g, dtype=torch.float32, requires_grad=True)
    b_fp32 = torch.randn((48,), generator=g, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf = fused_groupnorm_gelu(
            x_bf, w_fp32, b_fp32, num_groups=16, eps=1e-5, gelu_approximate="none", force_custom_op=True
        )
    assert y_bf.dtype == torch.bfloat16
    assert _is_strict_channels_last(y_bf)
    y_bf.float().sum().backward()
    assert x_bf.grad is not None and x_bf.grad.dtype == torch.bfloat16
    assert _is_strict_channels_last(x_bf.grad)
    assert w_fp32.grad is not None and w_fp32.grad.dtype == torch.float32
    assert b_fp32.grad is not None and b_fp32.grad.dtype == torch.float32


@pytest.mark.parametrize("k_size", [3, 5, 7])
@pytest.mark.parametrize("shape", [(3, 48, 19, 23), (2, 17, 2, 2), (2, 32, 1, 1), (0, 32, 8, 8)])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("has_bias", [True, False])
def test_dwconv2d_s18_custom_op_fwd_bwd_and_stride_parity(
    k_size: int,
    shape: Tuple[int, int, int, int],
    channels_last: bool,
    has_bias: bool,
) -> None:
    n, c, h, w = shape
    pad = k_size // 2
    g = torch.Generator().manual_seed(700 + k_size)
    x_base = torch.randn(shape, generator=g, dtype=torch.float32)
    w_base = torch.randn((c, 1, k_size, k_size), generator=g, dtype=torch.float32)
    b_base = torch.randn((c,), generator=g, dtype=torch.float32) if has_bias else None
    dy = torch.randn(shape, generator=g, dtype=torch.float32)

    if channels_last:
        x_base = x_base.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        w_base = w_base.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        dy = dy.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)

    x_ref = x_base.clone().detach().requires_grad_(True)
    w_ref = w_base.clone().detach().requires_grad_(True)
    b_ref = b_base.clone().detach().requires_grad_(True) if b_base is not None else None
    y_ref = F.conv2d(x_ref, w_ref, b_ref, stride=1, padding=pad, groups=c)
    if n > 0:
        y_ref.backward(dy)

    x_op = x_base.clone().detach().requires_grad_(True)
    w_op = w_base.clone().detach().requires_grad_(True)
    b_op = b_base.clone().detach().requires_grad_(True) if b_base is not None else None
    y_op = dwconv2d_s18(x_op, w_op, b_op, padding=pad, force_custom_op=True)
    if n > 0:
        y_op.backward(dy)

    assert y_op.shape == y_ref.shape
    if n > 0:
        assert (y_op - y_ref).abs().max().item() < 1e-5
        assert x_op.grad is not None and x_ref.grad is not None
        assert w_op.grad is not None and w_ref.grad is not None
        assert (x_op.grad - x_ref.grad).abs().max().item() < 1e-5
        torch.testing.assert_close(w_op.grad, w_ref.grad, rtol=1e-4, atol=1e-4)
        # Exact DDP stride invariant (ZERO `reducer.cpp:335` stride-mismatch warnings!)
        assert w_op.grad.stride() == w_op.stride(), f"dw stride mismatch: {w_op.grad.stride()} vs {w_op.stride()}"
        assert x_op.grad.stride() == x_op.stride(), f"dx stride mismatch: {x_op.grad.stride()} vs {x_op.stride()}"
        if has_bias:
            assert b_op is not None and b_ref is not None and b_op.grad is not None and b_ref.grad is not None
            torch.testing.assert_close(b_op.grad, b_ref.grad, rtol=1e-4, atol=1e-4)


def test_dwconv2d_s18_bf16_autocast_and_subclass_contract() -> None:
    conv = TritonDWConv2d(48, 48, kernel_size=5, padding=2, groups=48, bias=True)
    assert isinstance(conv, nn.Conv2d)
    assert conv._dw2d_s18_eligible
    ref = nn.Conv2d(48, 48, kernel_size=5, padding=2, groups=48, bias=True)
    assert list(conv.state_dict().keys()) == list(ref.state_dict().keys())

    # Stride != 1 falls back cleanly
    conv_s2 = TritonDWConv2d(48, 48, kernel_size=3, stride=2, padding=1, groups=48)
    assert not conv_s2._dw2d_s18_eligible

    # BF16 autocast with FP32 weights preserves FP32 dw/db and exact channels_last strides
    conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)
    x = torch.randn((2, 48, 19, 23), dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    x.requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = dwconv2d_s18(x, conv.weight, conv.bias, padding=2, force_custom_op=True)
    assert y.dtype == torch.bfloat16
    y.float().sum().backward()
    assert conv.weight.grad is not None and conv.weight.grad.dtype == torch.float32
    assert conv.weight.grad.stride() == conv.weight.stride()
    assert conv.bias is not None and conv.bias.grad is not None and conv.bias.grad.dtype == torch.float32


def test_compile_fullgraph_zero_breaks_custom_ops_and_blocks() -> None:
    """Verify `0` graph breaks under `torch.compile(backend='aot_eager', fullgraph=True)`."""
    torch._dynamo.reset()

    class _CustomOpProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn = nn.GroupNorm(16, 48)
            self.dw = TritonDWConv2d(48, 48, kernel_size=3, padding=1, groups=48, bias=False)
            self.seq = FusedGNGELUSequential(
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(16, 48),
                nn.GELU(),
                ResBlock2D(48),
                ConvNeXtBlock2D(48, kernel_size=5, mlp_ratio=2.0),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = fused_groupnorm_gelu(
                x, self.gn.weight, self.gn.bias, num_groups=16, eps=1e-5, gelu_approximate="none", force_custom_op=True
            )
            h = dwconv2d_s18(h, self.dw.weight, self.dw.bias, padding=1, force_custom_op=True)
            return self.seq(h)

    probe = _CustomOpProbe()
    compiled = torch.compile(probe, backend="aot_eager", fullgraph=True)
    x = torch.randn((2, 48, 17, 23), requires_grad=True)
    y = compiled(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and x.grad is not None and torch.isfinite(x.grad).all()

    # Also compile real building blocks with fullgraph=True
    for mod, inp in [
        (HybridStemFPNNeck((32, 64, 128), mem_dim=64, p8_dim=64, p4_dim=32), None),
        (CausalSTConvBlock(dim=48, spatial_kernel_size=7, temporal_kernel_size=3), None),
    ]:
        if isinstance(mod, HybridStemFPNNeck):
            c_mod = torch.compile(mod, backend="aot_eager", fullgraph=True)
            f4 = torch.randn((2, 32, 16, 20), requires_grad=True)
            f8 = torch.randn((2, 64, 8, 10), requires_grad=True)
            f16 = torch.randn((2, 128, 4, 5), requires_grad=True)
            o16, o8, o4 = c_mod((f4, f8, f16))
            (o16.sum() + o8.sum() + o4.sum()).backward()
            assert f4.grad is not None and torch.isfinite(f4.grad).all()
        else:
            c_fn = torch.compile(mod.forward_clip, backend="aot_eager", fullgraph=True)
            x5 = torch.randn((1, 3, 8, 10, 48), requires_grad=True)
            out5, _ = c_fn(x5)
            out5.sum().backward()
            assert x5.grad is not None and torch.isfinite(x5.grad).all()


def test_flagship_compic2_wiring_state_dict_hygiene_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify flagship `CompIC2` wires `TritonDWConv2d` & `FusedGNGELUSequential` with 0 key changes."""
    model = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96))
    n_triton_dw = sum(1 for m in model.modules() if isinstance(m, TritonDWConv2d))
    n_fused_seq = sum(1 for m in model.modules() if isinstance(m, FusedGNGELUSequential))
    n_gn = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    assert n_triton_dw >= 14, f"Expected >=14 TritonDWConv2d (12 Hyena short_conv + FPN/MaskEnc), got {n_triton_dw}"
    assert n_fused_seq >= 15, f"Expected >=15 FusedGNGELUSequential sites, got {n_fused_seq}"
    assert n_gn >= 25, f"Expected original nn.GroupNorm modules intact, got {n_gn}"

    # Zero RMSNorm2D, zero use_quack=True anywhere in model
    for name, mod in model.named_modules():
        assert "RMSNorm2D" not in type(mod).__name__, f"Forbidden RMSNorm2D at {name}"
        if hasattr(mod, "use_quack"):
            assert not bool(getattr(mod, "use_quack")), f"Forbidden use_quack=True at {name}"

    # Every TritonDWConv2d is an nn.Conv2d, every FusedGNGELUSequential is an nn.Sequential
    for mod in model.modules():
        if isinstance(mod, TritonDWConv2d):
            assert isinstance(mod, nn.Conv2d)
        if isinstance(mod, FusedGNGELUSequential):
            assert isinstance(mod, nn.Sequential)

    # Env & runtime toggle behavior
    set_triton_sm120_enabled(False)
    assert not is_triton_sm120_enabled()
    set_triton_sm120_enabled(True)
    assert is_triton_sm120_enabled()
    set_triton_sm120_enabled(None)
    monkeypatch.setenv("DISTILL_VOS_TRITON_SM120", "0")
    refresh_triton_sm120_env()
    assert not is_triton_sm120_enabled()
    monkeypatch.setenv("DISTILL_VOS_TRITON_SM120", "auto")
    refresh_triton_sm120_env()
    assert is_triton_sm120_enabled()


def test_triton_kernel_source_invariants() -> None:
    """Static source-level verification of Triton kernel safety invariants (CPU-runnable)."""
    src = inspect.getsource(t_ops)
    assert "RMSNorm2D" not in src or "ZERO `RMSNorm2D`" in src
    assert "use_quack=True" not in src
    assert "spin" not in src.lower()  # Strictly deadlock-free 3-pass (0 spin-wait barriers!)
    for kname in (
        "_nhwc_gn_stats_pass1_kernel",
        "_nhwc_gn_stats_merge_kernel",
        "_nhwc_gn_fwd_pass2_kernel",
        "_nhwc_gn_bwd_pass1_kernel",
        "_nhwc_gn_bwd_reduce_c1c2_kernel",
        "_nhwc_gn_bwd_dwdb_kernel",
        "_nhwc_gn_bwd_pass2_dx_kernel",
        "_dw2d_nchw_bwd_w_k3_kernel",
        "_dw2d_nchw_bwd_w_gen_kernel",
        "_dw2d_nhwc_bwd_w_k3_kernel",
        "_dw2d_nhwc_bwd_w_gen_kernel",
    ):
        assert hasattr(t_ops, kname), f"Missing Triton kernel {kname}"


def test_dwconv2d_s18_nchw_x_channels_last_weight_inductor_and_opcheck() -> None:
    """Regression test for W26-TRITON-1 (P0): mixed `x_nchw + w_cl` (Hyena.short_conv under --channels-last).

    Verifies exact FakeTensor stride parity via `torch.library.opcheck` AND `torch.compile(backend='inductor')`!
    """
    torch.manual_seed(9141)
    for dt_code, x_dt in ((0, torch.float32), (1, torch.bfloat16)):
        x_nchw = torch.randn(2, 24, 8, 8, dtype=x_dt, requires_grad=True)
        w_cl = torch.empty((24, 1, 3, 3), dtype=torch.float32, memory_format=torch.channels_last)
        w_cl.copy_(torch.randn(24, 1, 3, 3))
        w_cl.requires_grad_(True)
        b = torch.randn(24, dtype=torch.float32, requires_grad=True)

        torch.library.opcheck(
            t_ops._dwconv2d_s18_fwd_op,
            (x_nchw, w_cl, None, 1, dt_code),
        )
        torch.library.opcheck(
            t_ops._dwconv2d_s18_fwd_op,
            (x_nchw, w_cl, b, 1, dt_code),
        )

    # Full CPU Inductor compile check (exact Hyena.short_conv pattern: NCHW cat([q,k,v]) + CL weight)
    def hyena_like(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = torch.ops.distill_vos.dwconv2d_s18_fwd(x, w, None, 1, 0)
        q, k, v = y.chunk(3, dim=1)
        return q * k + v

    torch._dynamo.reset()
    compiled = torch.compile(hyena_like, backend="inductor", fullgraph=True)
    x_e = torch.randn(2, 24, 8, 8, requires_grad=True)
    w_e = torch.empty((24, 1, 3, 3), memory_format=torch.channels_last)
    w_e.copy_(torch.randn(24, 1, 3, 3))
    w_e.requires_grad_(True)
    x_c = x_e.detach().clone().requires_grad_(True)
    w_c = torch.empty((24, 1, 3, 3), memory_format=torch.channels_last)
    w_c.copy_(w_e.detach())
    w_c.requires_grad_(True)

    y_e = hyena_like(x_e, w_e)
    y_e.sum().backward()
    y_c = compiled(x_c, w_c)
    y_c.sum().backward()
    assert y_c.stride() == y_e.stride()
    torch.testing.assert_close(y_c, y_e, rtol=1e-5, atol=1e-5)
    assert x_c.grad is not None and x_e.grad is not None
    assert w_c.grad is not None and w_e.grad is not None
    torch.testing.assert_close(x_c.grad, x_e.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_c.grad, w_e.grad, rtol=1e-4, atol=1e-4)
    assert w_c.grad.stride() == w_c.stride()


def test_dwconv2d_s18_noncontiguous_sliced_transposed_expanded_inputs_and_weights() -> None:
    """Regression test for W26-TRITON-2 (P1): zero unsafe `.as_strided()`, exact grads on non-contiguous tensors."""
    torch.manual_seed(9142)

    # 1. Sliced input (previously crashed with storage OOB RuntimeError)
    big = torch.randn(2, 8, 16, 16)
    x_sl_ref = big[:, :, :8, :8].detach().requires_grad_(True)
    x_sl_op = big[:, :, :8, :8].detach().requires_grad_(True)
    w0 = torch.randn(8, 1, 3, 3)
    w_ref = w0.clone().requires_grad_(True)
    w_op = w0.clone().requires_grad_(True)
    dy = torch.randn(2, 8, 8, 8)
    (F.conv2d(x_sl_ref, w_ref, None, padding=1, groups=8) * dy).sum().backward()
    (dwconv2d_s18(x_sl_op, w_op, None, padding=1, force_custom_op=True) * dy).sum().backward()
    assert x_sl_op.grad is not None and x_sl_ref.grad is not None
    assert w_op.grad is not None and w_ref.grad is not None
    assert (x_sl_op.grad - x_sl_ref.grad).abs().max().item() < 1e-5
    assert (w_op.grad - w_ref.grad).abs().max().item() < 1e-4

    # 2. Transposed input (previously silently corrupted dx)
    base = torch.randn(2, 8, 7, 9)
    x_t_ref = base.clone().transpose(2, 3).requires_grad_(True)
    x_t_op = base.clone().transpose(2, 3).requires_grad_(True)
    w_a = w0.clone().requires_grad_(True)
    w_b = w0.clone().requires_grad_(True)
    dy_t = torch.randn(2, 8, 9, 7)
    (F.conv2d(x_t_ref, w_a, None, padding=1, groups=8) * dy_t).sum().backward()
    (dwconv2d_s18(x_t_op, w_b, None, padding=1, force_custom_op=True) * dy_t).sum().backward()
    assert x_t_op.grad is not None and x_t_ref.grad is not None
    assert w_b.grad is not None and w_a.grad is not None
    assert (x_t_op.grad - x_t_ref.grad).abs().max().item() < 1e-5
    assert (w_b.grad - w_a.grad).abs().max().item() < 1e-4

    # 3. Broadcast/expanded input (previously silently corrupted dx)
    x0_ref = torch.randn(1, 8, 7, 7, requires_grad=True)
    x0_op = x0_ref.detach().clone().requires_grad_(True)
    dy3 = torch.randn(3, 8, 7, 7)
    (F.conv2d(x0_ref.expand(3, 8, 7, 7), w0, None, padding=1, groups=8) * dy3).sum().backward()
    (dwconv2d_s18(x0_op.expand(3, 8, 7, 7), w0, None, padding=1, force_custom_op=True) * dy3).sum().backward()
    assert x0_op.grad is not None and x0_ref.grad is not None
    assert (x0_op.grad - x0_ref.grad).abs().max().item() < 1e-5

    # 4. Transposed weight (previously silently corrupted dw)
    wt_ref = w0.clone().transpose(2, 3).requires_grad_(True)
    wt_op = w0.clone().transpose(2, 3).requires_grad_(True)
    x_c = torch.randn(2, 8, 7, 7)
    dy2 = torch.randn(2, 8, 7, 7)
    (F.conv2d(x_c, wt_ref, None, padding=1, groups=8) * dy2).sum().backward()
    (dwconv2d_s18(x_c, wt_op, None, padding=1, force_custom_op=True) * dy2).sum().backward()
    assert wt_op.grad is not None and wt_ref.grad is not None
    assert (wt_op.grad - wt_ref.grad).abs().max().item() < 1e-4


def test_empty_batch_and_spatial_backward_and_opcheck() -> None:
    """Regression test for W26-TRITON-3 (P2) + exhaustive `torch.library.opcheck` on both custom ops."""
    torch.manual_seed(9143)
    check_utils = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_static")

    # 1. N == 0 and H == 0 backward for fused_gn_gelu_fwd/bwd (NCHW + CL)
    for shape in ((0, 16, 4, 4), (2, 16, 0, 4)):
        for cl in (False, True):
            fmt = torch.channels_last if cl else torch.contiguous_format
            x0 = torch.empty(shape, dtype=torch.float32, memory_format=fmt).zero_().requires_grad_(True)
            w0 = torch.randn(16, requires_grad=True)
            b0 = torch.randn(16, requires_grad=True)
            y0, _, _ = t_ops._fused_gn_gelu_fwd_op(x0, w0, b0, 4, 1e-5, 1, 0, cl)
            y0.sum().backward()
            assert x0.grad is not None and x0.grad.shape == shape and x0.grad.stride() == x0.stride()
            assert w0.grad is not None and w0.grad.shape == (16,) and (w0.grad == 0).all()
            assert b0.grad is not None and b0.grad.shape == (16,) and (b0.grad == 0).all()
            torch.library.opcheck(
                t_ops._fused_gn_gelu_fwd_op,
                (x0.detach().clone().requires_grad_(True), w0.detach().clone().requires_grad_(True), b0.detach().clone().requires_grad_(True), 4, 1e-5, 1, 0, cl),
                test_utils=check_utils,
            )

    # 2. N == 0 backward for dwconv2d_s18_fwd/bwd (NCHW + CL + bias/no-bias)
    for cl in (False, True):
        fmt = torch.channels_last if cl else torch.contiguous_format
        x1 = torch.empty((0, 8, 6, 6), dtype=torch.float32, memory_format=fmt).zero_().requires_grad_(True)
        w1 = torch.empty((8, 1, 3, 3), dtype=torch.float32, memory_format=fmt).copy_(torch.randn(8, 1, 3, 3)).requires_grad_(True)
        b1 = torch.randn(8, requires_grad=True)
        y1 = t_ops._dwconv2d_s18_fwd_op(x1, w1, b1, 1, 0)
        y1.sum().backward()
        assert x1.grad is not None and x1.grad.shape == (0, 8, 6, 6) and x1.grad.stride() == x1.stride()
        assert w1.grad is not None and w1.grad.shape == (8, 1, 3, 3) and w1.grad.stride() == w1.stride() and (w1.grad == 0).all()
        assert b1.grad is not None and b1.grad.shape == (8,) and (b1.grad == 0).all()
        torch.library.opcheck(
            t_ops._dwconv2d_s18_fwd_op,
            (x1.detach().clone().requires_grad_(True), w1.detach().clone().requires_grad_(True), b1.detach().clone().requires_grad_(True), 1, 0),
            test_utils=check_utils,
        )

    # 3. Direct H == 0 call on _dwconv2d_s18_bwd_op
    dy_h0 = torch.empty((2, 8, 0, 6))
    x_h0 = torch.empty((2, 8, 0, 6))
    w_h0 = torch.randn(8, 1, 3, 3)
    dx_z, dw_z, db_z = t_ops._dwconv2d_s18_bwd_op(dy_h0, x_h0, w_h0, None, 1, True, True, False, True, True)
    assert dx_z.shape == (2, 8, 0, 6) and (dw_z == 0).all() and db_z.numel() == 0

    # 4. opcheck on fused_gn_gelu_fwd across boundary shapes (C=1, 1x1, non-pow2 C_PER_G, affine=False)
    for shape, g_cnt, cl, affine in (
        ((2, 48, 7, 9), 16, True, True),
        ((2, 16, 1, 1), 4, True, True),
        ((2, 16, 1, 1), 4, False, False),
        ((2, 1, 5, 5), 1, True, True),
        ((2, 1, 5, 5), 1, False, True),
    ):
        fmt = torch.channels_last if cl else torch.contiguous_format
        x_t = torch.empty(shape, dtype=torch.float32, memory_format=fmt).copy_(torch.randn(shape)).requires_grad_(True)
        w_t = torch.randn(shape[1], requires_grad=True) if affine else None
        b_t = torch.randn(shape[1], requires_grad=True) if affine else None
        torch.library.opcheck(
            t_ops._fused_gn_gelu_fwd_op,
            (x_t, w_t, b_t, g_cnt, 1e-5, 1, 0, cl),
        )


def test_fused_gn_gelu_preserves_fp32_under_bf16_autocast() -> None:
    """Regression test for W26-TRITON-4 (P2): GroupNorm(+GELU) must NOT downcast FP32 inputs under autocast(bf16)."""
    torch.manual_seed(9144)
    gn = nn.GroupNorm(4, 16)
    act = nn.GELU()
    for cl in (False, True):
        fmt = torch.channels_last if cl else torch.contiguous_format
        x_fp32 = torch.empty((2, 16, 8, 8), dtype=torch.float32, memory_format=fmt).copy_(torch.randn(2, 16, 8, 8))
        x_bf16 = x_fp32.to(dtype=torch.bfloat16)

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ref_gn = gn(x_fp32)
            ref_gn_gelu = act(ref_gn)
            for force_op in (False, True):
                w26_gn = fused_groupnorm(
                    x_fp32, gn.weight, gn.bias, num_groups=4, eps=gn.eps, force_custom_op=force_op
                )
                w26_gn_gelu = fused_groupnorm_gelu(
                    x_fp32, gn.weight, gn.bias, num_groups=4, eps=gn.eps, force_custom_op=force_op
                )
                assert ref_gn.dtype == torch.float32 and ref_gn_gelu.dtype == torch.float32
                assert w26_gn.dtype == torch.float32, f"Silent FP32->BF16 downcast in fused_groupnorm (force={force_op})"
                assert w26_gn_gelu.dtype == torch.float32, f"Silent FP32->BF16 downcast in fused_groupnorm_gelu (force={force_op})"
                torch.testing.assert_close(w26_gn, ref_gn, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(w26_gn_gelu, ref_gn_gelu, rtol=1e-4, atol=1e-4)

                # BF16 input still outputs BF16 cleanly
                w26_bf = fused_groupnorm_gelu(
                    x_bf16, gn.weight, gn.bias, num_groups=4, eps=gn.eps, force_custom_op=force_op
                )
                assert w26_bf.dtype == torch.bfloat16
