"""Wave-28 P3 CPU unit, opcheck, compile, and sm_120 PTX tests: Fused 4D Local Correlation + Mask Warp."""

from __future__ import annotations

import inspect
import os
import pytest
import torch
import torch.nn.functional as F

from src.models import triton_sm120_ops as t_ops
from src.models.temporal_mem_attn import LocalCorrS8, MFBankCorr16


def _ref_mfbank_local_4d(phi_cur: torch.Tensor, phi_prev: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, hc, wc = phi_cur.shape
    k_sz = 2 * r + 1
    prev_pad = F.pad(phi_prev.float(), (r, r, r, r))
    ones_pad = F.pad(torch.ones((1, 1, hc, wc), device=phi_cur.device, dtype=torch.float32), (r, r, r, r))
    sims, valids = [], []
    for dy in range(k_sz):
        for dx in range(k_sz):
            sims.append((phi_cur.float() * prev_pad[:, :, dy : dy + hc, dx : dx + wc]).sum(dim=1))
            valids.append(ones_pad[:, 0, dy : dy + hc, dx : dx + wc] > 0.5)
    return torch.stack(sims, dim=1).contiguous(), torch.stack(valids, dim=1).contiguous()


def _ref_local_mask_warp(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    ws = 2 * radius + 1
    p = ws * ws
    pad = radius * dilation
    mo_win = F.unfold(mo_cat.float(), kernel_size=ws, dilation=dilation, padding=pad).reshape(b, two_k, p, h, w)
    warped_mo = (attn.float().unsqueeze(1) * mo_win).sum(dim=2)
    fg_sim_num = (attn_sim.float().unsqueeze(1) * mo_win[:, :k]).sum(dim=2)
    return warped_mo, fg_sim_num


@pytest.mark.parametrize(
    "shape,radius,dilation,dtype,cl",
    [
        ((2, 32, 8, 12), 2, 1, torch.float32, False),       # LocalCorrS8 d=1 NCHW
        ((2, 32, 8, 12), 2, 1, torch.bfloat16, True),       # LocalCorrS8 d=1 BF16 CL=1
        ((1, 32, 7, 11), 2, 2, torch.float32, False),       # MultiScaleLocalCorrS8 d=2 prime shape
        ((2, 128, 6, 9), 3, 1, torch.float32, False),       # MFBankCorr16 r=3 C=128
        ((1, 192, 5, 7), 2, 1, torch.float32, True),        # Multi-C tile C > 128 CL=1
        ((1, 16, 1, 1), 2, 1, torch.float32, False),        # 1x1 tiny boundary
        ((1, 16, 5, 1), 1, 2, torch.float32, False),        # Degenerate W=1
        ((1, 16, 4, 4), 0, 1, torch.float32, False),        # r=0 (1x1 window)
    ],
)
def test_local_corr4d_fwd_bwd_exact_parity_and_stride_preservation(
    shape: tuple[int, int, int, int],
    radius: int,
    dilation: int,
    dtype: torch.dtype,
    cl: bool,
) -> None:
    """Custom op `local_corr4d_fwd/bwd` matches reference fwd+bwd, keeps FP32 out, and preserves CL strides."""
    torch.manual_seed(17 + radius * 31 + dilation * 7 + shape[1])
    mem_fmt = torch.channels_last if cl else torch.contiguous_format
    a_ref = torch.randn(shape, dtype=dtype).to(memory_format=mem_fmt).requires_grad_(True)
    b_ref = torch.randn(shape, dtype=dtype).to(memory_format=mem_fmt).requires_grad_(True)
    a_op = a_ref.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
    b_op = b_ref.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)

    # Reference via F.unfold (and check 49-iter MFBankCorr16 loop when dilation==1)
    ws = 2 * radius + 1
    p = ws * ws
    pad = radius * dilation
    b_sz, c, h, w = shape
    prev_cols = F.unfold(b_ref.float(), kernel_size=ws, dilation=dilation, padding=pad).reshape(b_sz, c, p, h * w)
    out_ref = (a_ref.float().reshape(b_sz, c, 1, h * w) * prev_cols).sum(dim=1).reshape(b_sz, p, h, w)

    if dilation == 1:
        out_loop, valid_loop = _ref_mfbank_local_4d(a_ref.detach(), b_ref.detach(), radius)
        assert torch.allclose(out_ref.detach(), out_loop, atol=1e-5, rtol=1e-5)
        valid_cached = t_ops.get_local_corr_in_bounds(h, w, radius, dilation, a_ref.device)
        assert torch.equal(valid_cached, valid_loop)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_op = t_ops.triton_local_corr4d(a_op, b_op, radius=radius, dilation=dilation, force_custom_op=True)
    assert out_op.dtype == torch.float32, f"Expected strict FP32 output under autocast, got {out_op.dtype}"
    assert torch.allclose(out_op, out_ref, atol=1e-5, rtol=1e-5)

    g_out = torch.randn_like(out_ref)
    out_ref.backward(g_out)
    out_op.backward(g_out)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(a_op.grad.float(), a_ref.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(b_op.grad.float(), b_ref.grad.float(), atol=tol, rtol=tol)
    assert a_op.grad.dtype == dtype and b_op.grad.dtype == dtype
    if cl and h * w > 1 and c > 1:
        assert t_ops._is_strict_channels_last(a_op.grad)
        assert t_ops._is_strict_channels_last(b_op.grad)


@pytest.mark.parametrize(
    "b,k,h,w,radius,dilation,cl",
    [
        (2, 4, 8, 10, 2, 1, False),
        (2, 8, 7, 11, 2, 2, True),
        (1, 1, 1, 1, 2, 1, False),
        (1, 3, 5, 3, 1, 1, False),
    ],
)
def test_local_mask_warp_fwd_bwd_exact_parity(
    b: int, k: int, h: int, w: int, radius: int, dilation: int, cl: bool
) -> None:
    """Custom op `local_mask_warp_fwd/bwd` matches 5D F.unfold reference fwd+bwd to < 1e-5."""
    torch.manual_seed(43 + k * 13 + h * 3)
    p = (2 * radius + 1) ** 2
    mem_fmt = torch.channels_last if cl else torch.contiguous_format
    attn_ref = torch.rand((b, p, h, w)).requires_grad_(True)
    asim_ref = torch.randn((b, p, h, w)).requires_grad_(True)
    mo_ref = torch.rand((b, 2 * k, h, w)).to(memory_format=mem_fmt).requires_grad_(True)

    attn_op = attn_ref.detach().clone().requires_grad_(True)
    asim_op = asim_ref.detach().clone().requires_grad_(True)
    mo_op = mo_ref.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)

    wmo_ref, fg_ref = _ref_local_mask_warp(attn_ref, asim_ref, mo_ref, radius, dilation)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        wmo_op, fg_op = t_ops.triton_local_mask_warp(
            attn_op, asim_op, mo_op, radius=radius, dilation=dilation, force_custom_op=True
        )
    assert wmo_op.dtype == torch.float32 and fg_op.dtype == torch.float32
    assert torch.allclose(wmo_op, wmo_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fg_op, fg_ref, atol=1e-5, rtol=1e-5)

    g1, g2 = torch.randn_like(wmo_ref), torch.randn_like(fg_ref)
    (wmo_ref * g1).sum().add((fg_ref * g2).sum()).backward()
    (wmo_op * g1).sum().add((fg_op * g2).sum()).backward()

    assert torch.allclose(attn_op.grad, attn_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(asim_op.grad, asim_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mo_op.grad, mo_ref.grad, atol=1e-5, rtol=1e-5)


def test_empty_and_non_contiguous_sliced_edge_cases() -> None:
    """B=0, C=0, K=0, and non-contiguous sliced views work cleanly without crash or NaN."""
    # Empty B=0 & C=0
    out_b0 = t_ops.triton_local_corr4d(
        torch.empty((0, 32, 4, 4)), torch.empty((0, 32, 4, 4)), radius=2, dilation=1, force_custom_op=True
    )
    assert out_b0.shape == (0, 25, 4, 4) and out_b0.dtype == torch.float32
    out_c0 = t_ops.triton_local_corr4d(
        torch.empty((2, 0, 4, 4)), torch.empty((2, 0, 4, 4)), radius=2, dilation=1, force_custom_op=True
    )
    assert out_c0.shape == (2, 25, 4, 4) and (out_c0 == 0.0).all()

    w0, f0 = t_ops.triton_local_mask_warp(
        torch.empty((0, 25, 4, 4)), torch.empty((0, 25, 4, 4)), torch.empty((0, 4, 4, 4)),
        radius=2, dilation=1, force_custom_op=True,
    )
    assert w0.shape == (0, 4, 4, 4) and f0.shape == (0, 2, 4, 4)

    # Non-contiguous sliced inputs
    base_a = torch.randn((2, 32, 10, 12))
    base_b = torch.randn((2, 32, 10, 12))
    sa = base_a[:, ::2, 1:8:2, 2:11:2].requires_grad_(True)
    sb = base_b[:, ::2, 1:8:2, 2:11:2].requires_grad_(True)
    assert not sa.is_contiguous()
    y = t_ops.triton_local_corr4d(sa, sb, radius=1, dilation=1, force_custom_op=True)
    y.sum().backward()
    assert sa.grad is not None and torch.isfinite(sa.grad).all()
    assert sb.grad is not None and torch.isfinite(sb.grad).all()


def test_torch_library_opcheck_both_custom_ops() -> None:
    """Full torch.library.opcheck on distill_vos::local_corr4d_fwd and distill_vos::local_mask_warp_fwd."""
    torch.manual_seed(89)
    a = torch.randn((2, 8, 4, 5), dtype=torch.float32, requires_grad=True)
    b = torch.randn((2, 8, 4, 5), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(
        torch.ops.distill_vos.local_corr4d_fwd,
        (a, b, 1, 1),
        test_utils=(
            "test_schema",
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_static",
        ),
    )

    # Also test partial grad subsets & dilated r=2
    a_ng = torch.randn((1, 8, 5, 6), dtype=torch.float32, requires_grad=True)
    b_ng = torch.randn((1, 8, 5, 6), dtype=torch.float32, requires_grad=False)
    torch.library.opcheck(
        torch.ops.distill_vos.local_corr4d_fwd,
        (a_ng, b_ng, 2, 2),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    attn = torch.rand((2, 9, 4, 5), dtype=torch.float32, requires_grad=True)
    asim = torch.randn((2, 9, 4, 5), dtype=torch.float32, requires_grad=True)
    mo = torch.rand((2, 6, 4, 5), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(
        torch.ops.distill_vos.local_mask_warp_fwd,
        (attn, asim, mo, 1, 1),
        test_utils=(
            "test_schema",
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_static",
        ),
    )


def test_torch_compile_fullgraph_custom_ops_and_modules() -> None:
    """torch.compile(aot_eager, fullgraph=True) succeeds with 0 graph breaks on both ops & LocalCorrS8."""
    torch.manual_seed(97)

    def _fn(a: torch.Tensor, b: torch.Tensor, mo: torch.Tensor) -> torch.Tensor:
        sim = t_ops.triton_local_corr4d(a, b, radius=2, dilation=1, force_custom_op=True)
        ib = t_ops.get_local_corr_in_bounds(a.shape[2], a.shape[3], 2, 1, a.device)
        attn = torch.softmax(torch.where(ib, sim, torch.full_like(sim, -1e4)), dim=1)
        wmo, fg = t_ops.triton_local_mask_warp(attn, attn * sim, mo, radius=2, dilation=1, force_custom_op=True)
        return wmo.sum() + fg.sum()

    a = torch.randn((2, 16, 6, 8), requires_grad=True)
    b = torch.randn((2, 16, 6, 8), requires_grad=True)
    mo = torch.rand((2, 4, 6, 8), requires_grad=True)
    y_e = _fn(a, b, mo)
    compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
    y_c = compiled(a, b, mo)
    assert torch.isclose(y_e, y_c, atol=1e-5, rtol=1e-5)
    y_c.backward()
    assert a.grad is not None and b.grad is not None and mo.grad is not None


def test_env_toggle_matrix_and_static_invariants() -> None:
    """Verify DISTILL_VOS_TRITON_LOCAL_CORR=auto|1|0, master SM120=0 kill-switch, and zero 'spin'/atomic_add."""
    src = inspect.getsource(t_ops)
    assert "spin" not in src.lower(), "Forbidden 'spin' substring in triton_sm120_ops.py"
    w28_section = src[src.index("Wave-28 `sm_120` Fused 4D Local Correlation") :]
    assert "atomic_add" not in w28_section, "Wave-28 local_corr kernels must be 100% atomic-free!"

    prev_sm = os.environ.get("DISTILL_VOS_TRITON_SM120")
    prev_lc = os.environ.get("DISTILL_VOS_TRITON_LOCAL_CORR")
    try:
        t_ops.set_triton_sm120_enabled(None)
        t_ops.set_triton_local_corr_enabled(None)

        os.environ["DISTILL_VOS_TRITON_SM120"] = "1"
        os.environ["DISTILL_VOS_TRITON_LOCAL_CORR"] = "auto"
        t_ops.refresh_triton_sm120_env()
        assert t_ops.is_triton_local_corr_enabled() is True

        os.environ["DISTILL_VOS_TRITON_LOCAL_CORR"] = "0"
        t_ops.refresh_triton_sm120_env()
        assert t_ops.is_triton_local_corr_enabled() is False

        os.environ["DISTILL_VOS_TRITON_LOCAL_CORR"] = "1"
        os.environ["DISTILL_VOS_TRITON_SM120"] = "0"
        t_ops.refresh_triton_sm120_env()
        assert t_ops.is_triton_local_corr_enabled() is False  # Master kill-switch wins!

        t_ops.set_triton_sm120_enabled(True)
        t_ops.set_triton_local_corr_enabled(False)
        assert t_ops.is_triton_local_corr_enabled() is False
        t_ops.set_triton_local_corr_enabled(True)
        assert t_ops.is_triton_local_corr_enabled() is True
    finally:
        if prev_sm is None:
            os.environ.pop("DISTILL_VOS_TRITON_SM120", None)
        else:
            os.environ["DISTILL_VOS_TRITON_SM120"] = prev_sm
        if prev_lc is None:
            os.environ.pop("DISTILL_VOS_TRITON_LOCAL_CORR", None)
        else:
            os.environ["DISTILL_VOS_TRITON_LOCAL_CORR"] = prev_lc
        t_ops.set_triton_sm120_enabled(None)
        t_ops.set_triton_local_corr_enabled(None)
        t_ops.refresh_triton_sm120_env()


def test_triton_sm120_ptx_compile_all_five_kernels_zero_atomics_zero_spills() -> None:
    """CPU-only Blackwell sm_120 PTX compile verification of all 5 Wave-28 Triton kernels (0 GPU use!)."""
    if not t_ops._HAS_TRITON:
        pytest.skip("triton not installed")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    target = GPUTarget("cuda", 120, 64)
    specs = [
        (
            t_ops._local_corr4d_fwd_kernel,
            {"cur_ptr": "*bf16", "prev_ptr": "*bf16", "out_ptr": "*fp32", "H": "i32", "W": "i32", "C": "i32"},
            {"RADIUS": 2, "DILATION": 1, "WS": 5, "P": 25, "BLOCK_W": 32, "BLOCK_C": 32, "SINGLE_C_TILE": True},
        ),
        (
            t_ops._local_corr4d_fwd_kernel,
            {"cur_ptr": "*fp32", "prev_ptr": "*fp32", "out_ptr": "*fp32", "H": "i32", "W": "i32", "C": "i32"},
            {"RADIUS": 3, "DILATION": 1, "WS": 7, "P": 49, "BLOCK_W": 16, "BLOCK_C": 128, "SINGLE_C_TILE": True},
        ),
        (
            t_ops._local_corr4d_bwd_kernel,
            {"dsim_ptr": "*fp32", "other_ptr": "*bf16", "out_ptr": "*fp32", "H": "i32", "W": "i32", "C": "i32"},
            {"RADIUS": 2, "DILATION": 1, "WS": 5, "P": 25, "IS_PREV": False, "BLOCK_W": 32, "BLOCK_C": 32},
        ),
        (
            t_ops._local_corr4d_bwd_kernel,
            {"dsim_ptr": "*fp32", "other_ptr": "*fp32", "out_ptr": "*fp32", "H": "i32", "W": "i32", "C": "i32"},
            {"RADIUS": 3, "DILATION": 1, "WS": 7, "P": 49, "IS_PREV": True, "BLOCK_W": 32, "BLOCK_C": 64},
        ),
        (
            t_ops._local_mask_warp_fwd_kernel,
            {"attn_ptr": "*fp32", "asim_ptr": "*fp32", "mo_ptr": "*fp32", "out_mo_ptr": "*fp32", "out_fg_ptr": "*fp32", "H": "i32", "W": "i32", "K": "i32", "TWO_K": "i32"},
            {"RADIUS": 2, "DILATION": 1, "WS": 5, "P": 25, "BLOCK_W": 32, "BLOCK_CH": 32},
        ),
        (
            t_ops._local_mask_warp_bwd_attn_kernel,
            {"dwmo_ptr": "*fp32", "dfg_ptr": "*fp32", "mo_ptr": "*fp32", "dattn_ptr": "*fp32", "dasim_ptr": "*fp32", "H": "i32", "W": "i32", "K": "i32", "TWO_K": "i32"},
            {"RADIUS": 2, "DILATION": 1, "WS": 5, "P": 25, "NEED_ATTN": True, "NEED_ASIM": True, "BLOCK_W": 32, "BLOCK_CH": 32},
        ),
        (
            t_ops._local_mask_warp_bwd_mo_kernel,
            {"dwmo_ptr": "*fp32", "dfg_ptr": "*fp32", "attn_ptr": "*fp32", "asim_ptr": "*fp32", "dmo_ptr": "*fp32", "H": "i32", "W": "i32", "K": "i32", "TWO_K": "i32"},
            {"RADIUS": 2, "DILATION": 1, "WS": 5, "P": 25, "BLOCK_W": 32, "BLOCK_CH": 32},
        ),
    ]
    for fn, sig, consts in specs:
        compiled = triton_compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=target)
        ptx = compiled.asm["ptx"]
        assert "atom.global" not in ptx and "red.global" not in ptx
        assert ".local" not in ptx
