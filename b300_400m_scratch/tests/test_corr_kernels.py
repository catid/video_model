"""Comprehensive unit, numerical parity, edge-case, and torch.compile tests for Gen 5 Triton kernels.

Run on B300 GPU 0:
    CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -v tests/test_corr_kernels.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from second_opt.vos.corr_kernels import (
    anchor_bwd_warp_pytorch,
    anchor_cost_volume_v2_pytorch,
    convex_upsample_2x_pytorch,
    drm_s4_competition_pytorch,
    local_4d_corr_pytorch,
    mf_bank_flash_pytorch,
    sobel_edges_s2_pytorch,
    triton_anchor_bwd_warp,
    triton_anchor_cost_volume_v2,
    triton_convex_upsample_2x,
    triton_drm_s4_competition_v1,
    triton_local_4d_corr,
    triton_mf_bank_flash_v1,
    triton_sobel_edges_s2,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    return diff if denom < 1e-12 else diff / denom


# =============================================================================
# 1. P0-B: triton_local_4d_corr (Pair, Temporal-Self, Broadcast, return_c2d)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape,radius", [((2, 4, 24, 24, 192), 3), ((2, 4, 32, 32, 192), 3), ((2, 4, 64, 64, 64), 2), ((2, 4, 64, 64, 64), 1)])
@pytest.mark.parametrize("mode", ["same_temporal", "pair", "broadcast_anchor"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_local_4d_corr_fwd_bwd_parity(
    shape: tuple[int, int, int, int, int],
    radius: int,
    mode: str,
    dtype: torch.dtype,
) -> None:
    """Verify exact fwd & zero-atomic bwd parity for triton_local_4d_corr across 384^2, 512^2, s8."""
    device = torch.device("cuda")
    torch.manual_seed(301)
    B, T, H, W, C = shape
    a_base = F.normalize(torch.randn(B, T, H, W, C, device=device), p=2.0, dim=-1).to(dtype)
    a_ref = a_base.clone().requires_grad_(True)
    a_tri = a_base.clone().requires_grad_(True)

    if mode == "same_temporal":
        b_ref = None
        b_tri = None
    elif mode == "broadcast_anchor":
        b_base = F.normalize(torch.randn(B, 1, H, W, C, device=device), p=2.0, dim=-1).to(dtype)
        b_ref = b_base.clone().requires_grad_(True)
        b_tri = b_base.clone().requires_grad_(True)
    else:
        b_base = F.normalize(torch.randn(B, T, H, W, C, device=device), p=2.0, dim=-1).to(dtype)
        b_ref = b_base.clone().requires_grad_(True)
        b_tri = b_base.clone().requires_grad_(True)

    c4d_ref, c2d_ref = local_4d_corr_pytorch(a_ref, b_ref, radius=radius, return_c2d=True)
    c4d_tri, c2d_tri = triton_local_4d_corr(a_tri, b_tri, radius=radius, return_c2d=True)

    tol = 2e-5 if dtype == torch.float32 else 1.5e-2
    assert c4d_tri.shape == c4d_ref.shape and c2d_tri.shape == c2d_ref.shape
    assert _rel_l2(c4d_tri, c4d_ref) < tol, f"c4d mismatch: {_rel_l2(c4d_tri, c4d_ref)}"
    assert _rel_l2(c2d_tri, c2d_ref) < tol, f"c2d mismatch: {_rel_l2(c2d_tri, c2d_ref)}"

    # Backward through BOTH c4d AND c2d simultaneously (tests AdjacentFrameCostVolume!)
    g4 = torch.randn_like(c4d_ref)
    g2 = torch.randn_like(c2d_ref)
    ((c4d_ref * g4).sum() + (c2d_ref * g2).sum()).backward()
    ((c4d_tri * g4).sum() + (c2d_tri * g2).sum()).backward()

    assert a_tri.grad is not None and torch.isfinite(a_tri.grad).all()
    assert _rel_l2(a_tri.grad, a_ref.grad) < tol, f"d_phi_a mismatch: {_rel_l2(a_tri.grad, a_ref.grad)}"
    if b_ref is not None:
        assert b_tri is not None and b_tri.grad is not None and torch.isfinite(b_tri.grad).all()
        assert _rel_l2(b_tri.grad, b_ref.grad) < tol, f"d_phi_b mismatch: {_rel_l2(b_tri.grad, b_ref.grad)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_local_4d_corr_compile_bf16() -> None:
    """Verify triton_local_4d_corr runs cleanly under torch.compile with BF16 fwd+bwd."""
    device = torch.device("cuda")
    torch.manual_seed(309)
    fn = torch.compile(lambda x: triton_local_4d_corr(x, radius=3))
    x = F.normalize(torch.randn(2, 4, 24, 24, 192, device=device), p=2.0, dim=-1).bfloat16().requires_grad_(True)
    y = fn(x)
    assert y.shape == (2, 4, 24, 24, 441) and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# =============================================================================
# 2. P1-A: triton_anchor_cost_volume_v2 & triton_anchor_bwd_warp
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_hw,C", [((24, 24), 192), ((32, 32), 192), ((64, 64), 64)])
@pytest.mark.parametrize("compute_f_warp,use_cycle,use_dustbin", [(True, True, True), (False, True, True), (True, False, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_anchor_cost_volume_v2_fwd_bwd_parity_and_edge_cases(
    grid_hw: tuple[int, int],
    C: int,
    compute_f_warp: bool,
    use_cycle: bool,
    use_dustbin: bool,
    dtype: torch.dtype,
) -> None:
    """Verify exact Flash online fwd+bwd parity including 1-px, empty, and full-frame prompts!"""
    if grid_hw == (64, 64) and dtype == torch.float32 and not compute_f_warp:
        # Still fast, keep all combinations covered except redundant slow combinations
        pass
    device = torch.device("cuda")
    torch.manual_seed(401)
    B, T = 4, 3
    Hp, Wp = grid_hw
    N = Hp * Wp

    q_base = F.normalize(torch.randn(B, T, N, C, device=device), p=2.0, dim=-1).to(dtype)
    k_base = F.normalize(torch.randn(B, N, C, device=device), p=2.0, dim=-1).to(dtype)

    # Pathological 4-sample batch:
    #   b=0: normal multi-patch FG (~20%)
    #   b=1: 1-pixel tiny FG (single patch!)
    #   b=2: all-zero empty prompt (has_fg=False!)
    #   b=3: all-ones full-frame prompt (has_bg=False!)
    m0 = torch.zeros(B, N, 2, device=device, dtype=torch.float32)
    m0[0, : N // 5, 0] = 0.7
    m0[0, : N // 5, 1] = 1.0
    m0[1, N // 2, 0] = 0.25
    m0[1, N // 2, 1] = 1.0
    # b=2 remains all zeros
    m0[3, :, 0] = 0.9
    m0[3, :, 1] = 1.0

    y_ds = (torch.rand(B, T, N, device=device) > 0.75).float()

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    sc_ref = torch.tensor(12.0, device=device, dtype=torch.float32, requires_grad=True)
    zd_ref = torch.tensor(4.2, device=device, dtype=torch.float32, requires_grad=True) if use_dustbin else None

    q_tri = q_base.clone().requires_grad_(True)
    k_tri = k_base.clone().requires_grad_(True)
    sc_tri = torch.tensor(12.0, device=device, dtype=torch.float32, requires_grad=True)
    zd_tri = torch.tensor(4.2, device=device, dtype=torch.float32, requires_grad=True) if use_dustbin else None

    out_ref = anchor_cost_volume_v2_pytorch(
        q_ref, k_ref, m0, zd_ref, sc_ref,
        grid_hw=grid_hw,
        compute_f_warp=compute_f_warp,
        use_dual_softmax_cycle=use_cycle,
        return_aux_maps=True,
        target_masks_ds=y_ds,
    )
    out_tri = triton_anchor_cost_volume_v2(
        q_tri, k_tri, m0, zd_tri, sc_tri,
        grid_hw=grid_hw,
        compute_f_warp=compute_f_warp,
        use_dual_softmax_cycle=use_cycle,
        return_aux_maps=True,
        target_masks_ds=y_ds,
    )

    fwd_tol = 2e-4 if dtype == torch.float32 else 2.5e-2
    bwd_tol = 5e-4 if dtype == torch.float32 else 4.0e-2

    keys = ["p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "s_fg_max", "s_bg_max", "p_dust", "p_cycle", "occ_stats"]
    if compute_f_warp:
        keys.append("f_warp")
    else:
        assert out_tri["f_warp"] is None

    for key in keys:
        rt, tt = out_ref[key], out_tri[key]
        assert tt.shape == rt.shape and torch.isfinite(tt).all(), f"Non-finite or shape mismatch on {key}"
        err = _rel_l2(tt, rt)
        assert err < fwd_tol, f"Forward mismatch on {key} ({grid_hw}, {dtype}): rel_l2={err:.6f}"

    # Verify R5-4 aux_maps (p_fwd & p_bwd) exact parity
    assert _rel_l2(out_tri["aux_maps"]["p_fwd"], out_ref["aux_maps"]["p_fwd"]) < fwd_tol
    assert _rel_l2(out_tri["aux_maps"]["p_bwd"], out_ref["aux_maps"]["p_bwd"]) < fwd_tol

    # Combined weighted backward across ALL outputs (including occ_stats AND R5-4 p_bwd!)
    weights = {k: torch.randn_like(out_ref[k], dtype=torch.float32) for k in keys}
    w_pbwd = torch.randn_like(out_ref["aux_maps"]["p_bwd"], dtype=torch.float32)

    loss_ref = sum((out_ref[k].float() * weights[k]).sum() for k in keys) + (out_ref["aux_maps"]["p_bwd"].float() * w_pbwd).sum()
    loss_tri = sum((out_tri[k].float() * weights[k]).sum() for k in keys) + (out_tri["aux_maps"]["p_bwd"].float() * w_pbwd).sum()
    loss_ref.backward()
    loss_tri.backward()

    assert q_tri.grad is not None and torch.isfinite(q_tri.grad).all()
    assert k_tri.grad is not None and torch.isfinite(k_tri.grad).all()
    assert sc_tri.grad is not None and torch.isfinite(sc_tri.grad).all()
    assert _rel_l2(q_tri.grad, q_ref.grad) < bwd_tol, f"dq mismatch: {_rel_l2(q_tri.grad, q_ref.grad):.6f}"
    assert _rel_l2(k_tri.grad, k_ref.grad) < bwd_tol, f"dk mismatch: {_rel_l2(k_tri.grad, k_ref.grad):.6f}"
    # Scalar dscale sums B*T*N*C random-sign terms (can cancel near 0 in BF16); enforce strict rel_l2 in FP32
    # and combined (rtol=bwd_tol, atol=2e-2) in BF16.
    sc_abs = (sc_tri.grad - sc_ref.grad).abs().item()
    sc_rel = _rel_l2(sc_tri.grad, sc_ref.grad)
    if dtype == torch.float32:
        assert sc_rel < bwd_tol, f"dscale mismatch: rel={sc_rel:.6f}, abs={sc_abs:.6f}"
    else:
        assert sc_rel < bwd_tol or sc_abs < 2e-2, f"dscale mismatch: rel={sc_rel:.6f}, abs={sc_abs:.6f}"
    if use_dustbin:
        assert zd_tri is not None and zd_tri.grad is not None and torch.isfinite(zd_tri.grad).all()
        assert zd_ref is not None and zd_ref.grad is not None
        assert _rel_l2(zd_tri.grad, zd_ref.grad) < bwd_tol, f"dz_dust mismatch: {_rel_l2(zd_tri.grad, zd_ref.grad):.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_anchor_bwd_warp_standalone_and_compile() -> None:
    """Verify standalone triton_anchor_bwd_warp (with lse_col=None) and torch.compile."""
    device = torch.device("cuda")
    torch.manual_seed(419)
    B, T, N, C = 2, 4, 576, 192
    q_ref = F.normalize(torch.randn(B, T, N, C, device=device), p=2.0, dim=-1).requires_grad_(True)
    k_ref = F.normalize(torch.randn(B, N, C, device=device), p=2.0, dim=-1).requires_grad_(True)
    sc_ref = torch.tensor(14.0, device=device, requires_grad=True)
    y = (torch.rand(B, T, N, device=device) > 0.7).float()

    q_tri = q_ref.detach().clone().requires_grad_(True)
    k_tri = k_ref.detach().clone().requires_grad_(True)
    sc_tri = sc_ref.detach().clone().requires_grad_(True)

    p_ref = anchor_bwd_warp_pytorch(q_ref, k_ref, y, sc_ref)
    p_tri = triton_anchor_bwd_warp(q_tri, k_tri, y, sc_tri)
    assert _rel_l2(p_tri, p_ref) < 2e-4

    g = torch.randn_like(p_ref)
    (p_ref * g).sum().backward()
    (p_tri * g).sum().backward()
    assert _rel_l2(q_tri.grad, q_ref.grad) < 5e-4
    assert _rel_l2(k_tri.grad, k_ref.grad) < 5e-4
    assert _rel_l2(sc_tri.grad, sc_ref.grad) < 5e-4

    # torch.compile smoke in BF16
    compiled = torch.compile(
        lambda q, k, fg, zd, sc: triton_anchor_cost_volume_v2(
            q, k, fg, zd, sc, grid_hw=(24, 24), compute_f_warp=True, use_dual_softmax_cycle=True
        )["p_warp"]
    )
    qc = F.normalize(torch.randn(2, 4, 576, 192, device=device), p=2.0, dim=-1).bfloat16().requires_grad_(True)
    kc = F.normalize(torch.randn(2, 576, 192, device=device), p=2.0, dim=-1).bfloat16().requires_grad_(True)
    fg = torch.zeros(2, 576, 2, device=device)
    fg[:, :100, :] = 1.0
    zd = torch.tensor(4.0, device=device, requires_grad=True)
    sc = torch.tensor(12.0, device=device, requires_grad=True)
    out = compiled(qc, kc, fg, zd, sc)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    out.float().square().mean().backward()
    assert qc.grad is not None and kc.grad is not None and zd.grad is not None and sc.grad is not None


# =============================================================================
# 3. P2: triton_convex_upsample_2x (NCHW & channels_last NHWC, 384^2 & 512^2)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4, 1, 192, 192), (4, 1, 256, 256), (2, 2, 128, 128)])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_convex_upsample_2x_fwd_bwd_parity(
    shape: tuple[int, int, int, int],
    channels_last: bool,
    dtype: torch.dtype,
) -> None:
    """Verify exact NCHW & channels_last NHWC fwd+bwd parity vs HybridS2ConvexUpsample2x."""
    device = torch.device("cuda")
    torch.manual_seed(503)
    N, C, H2, W2 = shape

    x_base = torch.randn(N, C, H2, W2, device=device, dtype=dtype)
    m_base = torch.randn(N, 36, H2, W2, device=device, dtype=dtype)
    if channels_last:
        m_base = m_base.to(memory_format=torch.channels_last)
        if C > 1:
            x_base = x_base.to(memory_format=torch.channels_last)

    x_ref = x_base.clone().requires_grad_(True)
    m_ref = m_base.clone().requires_grad_(True)
    x_tri = x_base.clone().requires_grad_(True)
    m_tri = m_base.clone().requires_grad_(True)

    y_ref = convex_upsample_2x_pytorch(x_ref, m_ref)
    y_tri = triton_convex_upsample_2x(x_tri, m_tri)

    tol = 2e-5 if dtype == torch.float32 else 1.5e-2
    assert y_tri.shape == (N, C, 2 * H2, 2 * W2) and y_tri.dtype == dtype
    assert _rel_l2(y_tri, y_ref) < tol, f"convex_up2x fwd mismatch: {_rel_l2(y_tri, y_ref)}"

    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()

    assert x_tri.grad is not None and m_tri.grad is not None
    assert torch.isfinite(x_tri.grad).all() and torch.isfinite(m_tri.grad).all()
    if channels_last:
        assert m_tri.grad.is_contiguous(memory_format=torch.channels_last)
    assert _rel_l2(x_tri.grad, x_ref.grad) < tol, f"dx mismatch: {_rel_l2(x_tri.grad, x_ref.grad)}"
    assert _rel_l2(m_tri.grad, m_ref.grad) < tol, f"dm mismatch: {_rel_l2(m_tri.grad, m_ref.grad)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_convex_upsample_2x_compile() -> None:
    """Verify triton_convex_upsample_2x compiles cleanly with channels_last BF16 inputs."""
    device = torch.device("cuda")
    torch.manual_seed(511)
    fn = torch.compile(triton_convex_upsample_2x)
    x = torch.randn(4, 1, 256, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn(4, 36, 256, 256, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
    y = fn(x, m)
    assert y.shape == (4, 1, 512, 512) and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert x.grad is not None and m.grad is not None and torch.isfinite(x.grad).all() and torch.isfinite(m.grad).all()


# =============================================================================
# 4. Gen 6: Fused BF16 no_grad Triton triton_sobel_edges_s2 (384^2 & 512^2)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4, 3, 384, 384), (4, 3, 512, 512), (2, 3, 3, 256, 256)])
@pytest.mark.parametrize("in_channels_last", [False, True])
@pytest.mark.parametrize("out_channels_last", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_sobel_edges_s2_parity(
    shape: tuple[int, ...],
    in_channels_last: bool,
    out_channels_last: bool,
    dtype: torch.dtype,
) -> None:
    """Verify exact no_grad parity for triton_sobel_edges_s2 + optional sobel_mag across 384^2/512^2/NHWC."""
    device = torch.device("cuda")
    torch.manual_seed(601)
    rgb = torch.randn(*shape, device=device, dtype=dtype)
    if in_channels_last and rgb.ndim == 4:
        rgb = rgb.to(memory_format=torch.channels_last)

    ref_e, ref_m = sobel_edges_s2_pytorch(rgb, channels_last=out_channels_last, return_mag=True)
    tri_e, tri_m = triton_sobel_edges_s2(rgb, channels_last=out_channels_last, return_mag=True)
    tri_only = triton_sobel_edges_s2(rgb, channels_last=out_channels_last, return_mag=False)

    assert tri_e.shape == ref_e.shape and tri_e.dtype == dtype
    assert tri_m.shape == ref_m.shape and tri_m.dtype == dtype
    assert not tri_e.requires_grad and not tri_m.requires_grad
    if out_channels_last:
        assert tri_e.is_contiguous(memory_format=torch.channels_last)
    else:
        assert tri_e.is_contiguous()

    max_tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert (tri_e.float() - ref_e.float()).abs().max().item() < max_tol
    assert (tri_m.float() - ref_m.float()).abs().max().item() < max_tol
    assert torch.equal(tri_e, tri_only)
    # Verify channels 8..11 pixel_shuffle equals sobel_mag bit-for-bit!
    assert torch.equal(F.pixel_shuffle(tri_e[:, 8:12].contiguous(), 2), tri_m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_sobel_edges_s2_compile_and_out_dtype() -> None:
    """Verify triton_sobel_edges_s2 compiles cleanly and honors explicit out_dtype."""
    device = torch.device("cuda")
    torch.manual_seed(607)
    fn = torch.compile(lambda x: triton_sobel_edges_s2(x, out_dtype=torch.bfloat16, channels_last=True, return_mag=True))
    rgb = torch.randn(2, 4, 3, 512, 512, device=device, dtype=torch.bfloat16)
    edges, mag = fn(rgb)
    ref_e, ref_m = sobel_edges_s2_pytorch(rgb, out_dtype=torch.bfloat16, channels_last=True, return_mag=True)
    assert edges.shape == (8, 16, 256, 256) and edges.dtype == torch.bfloat16
    assert mag.shape == (8, 1, 512, 512) and mag.dtype == torch.bfloat16
    assert edges.is_contiguous(memory_format=torch.channels_last)
    assert (edges.float() - ref_e.float()).abs().max().item() < 1e-2
    assert (mag.float() - ref_m.float()).abs().max().item() < 1e-2


# =============================================================================
# 6. Gen 6C P0-3: triton_mf_bank_flash_v1
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 130, 128),   # non-multiple of 64
        (1, 1, 64, 64),     # T=1 self-reference edge case
        (2, 4, 576, 128),   # 384^2 grid (24x24)
        (1, 4, 1024, 128),  # 512^2 grid (32x32)
    ],
)
def test_triton_mf_bank_flash_v1_fwd_bwd_parity(dtype: torch.dtype, shape: tuple[int, int, int, int]) -> None:
    """Verify exact forward & backward parity (incl. mid_occ_head dw_prev/dw_best, dscale, dz_dust)."""
    device = torch.device("cuda")
    B, T, N, C = shape
    torch.manual_seed(701 + N + T)

    prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cd_tf32 = torch.backends.cudnn.allow_tf32
    if dtype == torch.float32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        phi_base = F.normalize(torch.randn(B, T, N, C, device=device, dtype=dtype), dim=-1)
        m_mem = torch.rand(B, T, N, 2, device=device, dtype=torch.float32)
        m_mem[..., 1] = torch.maximum(m_mem[..., 0], m_mem[..., 1])
        # Mix sparse FG & BG (so both has_fg and has_bg are active)
        m_mem = m_mem * (torch.rand(B, T, N, 1, device=device) > 0.7).float()
        t_idx = torch.arange(T, device=device)
        t_prev = (t_idx - 1).clamp_min(0).view(1, T).expand(B, T).contiguous()
        t_best = torch.randint(0, T, (B, T), device=device)
        wp_base = torch.rand(B, T, 1, 1, device=device, dtype=torch.float32).clamp_min(0.2)
        wb_base = torch.rand(B, T, 1, 1, device=device, dtype=torch.float32).clamp_min(0.2)
        sc_base = torch.tensor(14.5, device=device, dtype=torch.float32)
        zd_base = torch.tensor(2.1, device=device, dtype=torch.float32)

        phi_ref = phi_base.clone().requires_grad_(True)
        wp_ref = wp_base.clone().requires_grad_(True)
        wb_ref = wb_base.clone().requires_grad_(True)
        sc_ref = sc_base.clone().requires_grad_(True)
        zd_ref = zd_base.clone().requires_grad_(True)

        phi_tri = phi_base.clone().requires_grad_(True)
        wp_tri = wp_base.clone().requires_grad_(True)
        wb_tri = wb_base.clone().requires_grad_(True)
        sc_tri = sc_base.clone().requires_grad_(True)
        zd_tri = zd_base.clone().requires_grad_(True)

        out_ref = mf_bank_flash_pytorch(phi_ref, m_mem, t_prev, t_best, wp_ref, wb_ref, sc_ref, zd_ref)
        out_tri = triton_mf_bank_flash_v1(phi_tri, m_mem, t_prev, t_best, wp_tri, wb_tri, sc_tri, zd_tri)

        fwd_tol = 2e-4 if dtype == torch.float32 else 2.5e-2
        for key in ("p_warp_mf", "f_warp_mf", "fg_bg_margin", "s_fg", "s_bg", "p_dust_mf"):
            assert out_tri[key].shape == out_ref[key].shape
            assert out_tri[key].dtype == dtype
            assert torch.isfinite(out_tri[key]).all()
            err = (out_tri[key].float() - out_ref[key].float()).abs().max().item()
            assert err < fwd_tol, f"P0-3 fwd {key} err={err} ({dtype}, {shape})"

        # Non-uniform upstream grads covering every output head (with non-zero mean on p_warp/p_dust so scalar dscale is well-conditioned!)
        torch.manual_seed(709)
        weights = {k: torch.randn_like(out_ref[k], dtype=torch.float32) + (0.25 if k in ("p_warp_mf", "p_dust_mf") else 0.0) for k in out_ref}
        loss_ref = sum((out_ref[k].float() * weights[k]).sum() for k in out_ref)
        loss_tri = sum((out_tri[k].float() * weights[k]).sum() for k in out_tri)
        loss_ref.backward()
        loss_tri.backward()

        # Verify non-zero mid_occ_head confidence gradients (dw_prev & dw_best)
        assert wp_tri.grad is not None and wp_tri.grad.abs().max().item() > 0.0
        assert wb_tri.grad is not None and wb_tri.grad.abs().max().item() > 0.0

        for name, g_ref, g_tri in [
            ("phi", phi_ref.grad, phi_tri.grad),
            ("w_prev", wp_ref.grad, wp_tri.grad),
            ("w_best", wb_ref.grad, wb_tri.grad),
            ("scale", sc_ref.grad, sc_tri.grad),
            ("z_dust", zd_ref.grad, zd_tri.grad),
        ]:
            assert g_tri is not None and torch.isfinite(g_tri).all(), f"Bad grad for {name}"
            abs_err = (g_tri.float() - g_ref.float()).abs().max().item()
            rel = abs_err / (g_ref.float().abs().max().item() + 1e-5)
            if dtype == torch.float32:
                assert (abs_err < 1e-4) or (rel < 1e-3), f"P0-3 FP32 bwd {name} abs={abs_err} rel={rel} ({shape})"
            else:
                if name == "scale":
                    # Scalar d_scale sums tiny BF16 f_warp rounding across all tokens; verify close abs or rel!
                    assert (abs_err < 0.08) or (rel < 0.06), f"P0-3 BF16 bwd scale abs={abs_err} rel={rel} ({shape})"
                else:
                    assert rel < 3.5e-2, f"P0-3 BF16 bwd {name} rel={rel} ({shape})"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
        torch.backends.cudnn.allow_tf32 = prev_cd_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["empty", "full", "one_pixel", "zero_conf"])
def test_triton_mf_bank_flash_v1_prompt_edge_cases(mode: str) -> None:
    """Verify empty, full, 1-pixel, and zero-confidence occluded frames produce exact finite outputs & grads."""
    device = torch.device("cuda")
    torch.manual_seed(721)
    B, T, N, C = 2, 4, 96, 128
    phi = F.normalize(torch.randn(B, T, N, C, device=device, dtype=torch.bfloat16), dim=-1)
    m_mem = torch.zeros(B, T, N, 2, device=device, dtype=torch.float32)
    wp = torch.full((B, T), 0.8, device=device, dtype=torch.float32)
    wb = torch.full((B, T), 0.7, device=device, dtype=torch.float32)
    if mode == "empty":
        pass  # all 0 -> has_fg=False, has_bg=True -> s_fg=0, margin=0
    elif mode == "full":
        m_mem.fill_(1.0)  # all 1 -> has_fg=True, has_bg=False -> s_bg=0, margin=0
    elif mode == "one_pixel":
        m_mem[:, :, 7, :] = 1.0  # single FG pixel
    elif mode == "zero_conf":
        m_mem.fill_(1.0)
        wp.zero_()
        wb.zero_()  # occluded ref frames -> m_eff_1 == 0 <= 0.05 -> has_fg=False!

    tp = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]], device=device)
    tb = torch.tensor([[1, 2, 0, 1], [3, 0, 1, 2]], device=device)

    phi1 = phi.clone().requires_grad_(True)
    phi2 = phi.clone().requires_grad_(True)
    wp1 = wp.clone().requires_grad_(True)
    wp2 = wp.clone().requires_grad_(True)
    wb1 = wb.clone().requires_grad_(True)
    wb2 = wb.clone().requires_grad_(True)

    r_ref = mf_bank_flash_pytorch(phi1, m_mem, tp, tb, wp1, wb1, 10.0, 0.5)
    r_tri = triton_mf_bank_flash_v1(phi2, m_mem, tp, tb, wp2, wb2, 10.0, 0.5)

    for k in r_ref:
        assert torch.isfinite(r_tri[k]).all()
        assert (r_tri[k].float() - r_ref[k].float()).abs().max().item() < 2e-2
    if mode in ("empty", "zero_conf"):
        assert torch.equal(r_tri["s_fg"], torch.zeros_like(r_tri["s_fg"]))
        assert torch.equal(r_tri["fg_bg_margin"], torch.zeros_like(r_tri["fg_bg_margin"]))
    elif mode == "full":
        assert torch.equal(r_tri["s_bg"], torch.zeros_like(r_tri["s_bg"]))
        assert torch.equal(r_tri["fg_bg_margin"], torch.zeros_like(r_tri["fg_bg_margin"]))

    sum(r_ref[k].float().square().mean() for k in r_ref).backward()
    sum(r_tri[k].float().square().mean() for k in r_tri).backward()
    assert torch.isfinite(phi2.grad).all() and torch.isfinite(wp2.grad).all() and torch.isfinite(wb2.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_mf_bank_flash_v1_compile_and_cpu_fallback() -> None:
    """Verify torch.compile compatibility on GPU and exact CPU fallback."""
    device = torch.device("cuda")
    torch.manual_seed(733)
    B, T, N, C = 2, 4, 128, 128
    phi = F.normalize(torch.randn(B, T, N, C, device=device, dtype=torch.bfloat16), dim=-1).detach().requires_grad_(True)
    m_mem = torch.rand(B, T, N, 2, device=device, dtype=torch.float32)
    tp = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]], device=device)
    tb = torch.tensor([[1, 0, 0, 1], [2, 2, 0, 0]], device=device)
    wp = torch.rand(B, T, device=device, dtype=torch.float32, requires_grad=True)
    wb = torch.rand(B, T, device=device, dtype=torch.float32, requires_grad=True)
    sc = torch.tensor(12.0, device=device, dtype=torch.float32, requires_grad=True)
    zd = torch.tensor(1.0, device=device, dtype=torch.float32, requires_grad=True)

    fn = torch.compile(lambda p, m, tp_, tb_, wp_, wb_, s_, z_: triton_mf_bank_flash_v1(p, m, tp_, tb_, wp_, wb_, s_, z_))
    out = fn(phi, m_mem, tp, tb, wp, wb, sc, zd)
    loss = sum(v.float().mean() for v in out.values())
    loss.backward()
    for g in (phi.grad, wp.grad, wb.grad, sc.grad, zd.grad):
        assert g is not None and torch.isfinite(g).all()

    # CPU fallback sanity
    out_cpu = triton_mf_bank_flash_v1(
        phi.detach().cpu(), m_mem.cpu(), tp.cpu(), tb.cpu(), wp.detach().cpu(), wb.detach().cpu(), 12.0, 1.0
    )
    assert out_cpu["p_warp_mf"].device.type == "cpu" and torch.isfinite(out_cpu["p_warp_mf"]).all()


# =============================================================================
# 7. Gen 6C P0-4: triton_drm_s4_competition_v1
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels_last", [True, False])
@pytest.mark.parametrize("hw", [(17, 19), (96, 96)])
def test_triton_drm_s4_competition_v1_fwd_bwd_parity(
    dtype: torch.dtype, channels_last: bool, hw: tuple[int, int]
) -> None:
    """Verify exact forward & backward parity for CutieDRMSlotModule s=4 competition."""
    device = torch.device("cuda")
    H4, W4 = hw
    BT, DF, DQ, K, N_RAM = 4, 128, 256, 16, 8
    torch.manual_seed(801 + H4)

    prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cd_tf32 = torch.backends.cudnn.allow_tf32
    if dtype == torch.float32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        f4_base = torch.randn(BT, DF, H4, W4, device=device, dtype=dtype)
        if channels_last:
            f4_base = f4_base.to(memory_format=torch.channels_last)
        w_base = torch.randn(DQ, DF, 1, 1, device=device, dtype=dtype) * 0.1
        # Test 4D [B, T, K, d_q] slots input shape (as produced by CutieDRMSlotModule)
        slots_base = torch.randn(2, BT // 2, K, DQ, device=device, dtype=dtype)
        gamma_base = torch.tensor([0.35], device=device, dtype=torch.float32)

        f4_ref = f4_base.clone().requires_grad_(True)
        w_ref = w_base.clone().requires_grad_(True)
        slots_ref = slots_base.clone().requires_grad_(True)
        gamma_ref = gamma_base.clone().requires_grad_(True)

        f4_tri = f4_base.clone().requires_grad_(True)
        w_tri = w_base.clone().requires_grad_(True)
        slots_tri = slots_base.clone().requires_grad_(True)
        gamma_tri = gamma_base.clone().requires_grad_(True)

        y_ref = drm_s4_competition_pytorch(f4_ref, w_ref, slots_ref, gamma_ref, n_ram=N_RAM)
        y_tri = triton_drm_s4_competition_v1(f4_tri, w_tri, slots_tri, gamma_tri, n_ram=N_RAM)

        assert y_tri.shape == (BT, 1, H4, W4) and y_tri.dtype == dtype
        assert torch.isfinite(y_tri).all()
        fwd_tol = 2e-5 if dtype == torch.float32 else 3e-2
        assert (y_tri.float() - y_ref.float()).abs().max().item() < fwd_tol

        g_out = torch.randn_like(y_ref)
        (y_ref * g_out).sum().backward()
        (y_tri * g_out).sum().backward()

        for name, g_ref, g_tri in [
            ("f4", f4_ref.grad, f4_tri.grad),
            ("W", w_ref.grad, w_tri.grad),
            ("slots", slots_ref.grad, slots_tri.grad),
            ("gamma", gamma_ref.grad, gamma_tri.grad),
        ]:
            assert g_tri is not None and torch.isfinite(g_tri).all(), f"Bad grad {name}"
            abs_err = (g_tri.float() - g_ref.float()).abs().max().item()
            rel = abs_err / (g_ref.float().abs().max().item() + 1e-5)
            if dtype == torch.float32:
                assert rel < 5e-4, f"P0-4 FP32 bwd {name} rel={rel} (cl={channels_last}, hw={hw})"
            elif name == "gamma":
                assert (abs_err < 0.08) or (rel < 0.05), f"P0-4 BF16 bwd gamma abs={abs_err} rel={rel}"
            else:
                # In BF16, ~0.04% of pixels sit on a hard-argmax tie between BF16-rounded e_raw and FP32 e_raw;
                # verify ultra-high cosine similarity (>0.995) and tight relative L2 error (<0.10)!
                cos = F.cosine_similarity(g_ref.float().reshape(1, -1), g_tri.float().reshape(1, -1)).item()
                rel_l2 = (g_tri.float() - g_ref.float()).norm().item() / (g_ref.float().norm().item() + 1e-5)
                assert cos > 0.995 and rel_l2 < 0.10, (
                    f"P0-4 BF16 bwd {name} cos={cos:.5f} rel_l2={rel_l2:.5f} (cl={channels_last}, hw={hw})"
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
        torch.backends.cudnn.allow_tf32 = prev_cd_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_drm_s4_competition_v1_edge_compile_and_cpu() -> None:
    """Verify zero-input eps clamp, 2D weight, small dims, torch.compile, and CPU fallback."""
    device = torch.device("cuda")
    torch.manual_seed(823)
    # 1. Zero f4 eps-clamp safety (no NaN in fwd or bwd!)
    f4_z = torch.zeros(2, 64, 16, 16, device=device, dtype=torch.float32, requires_grad=True)
    w_2d = (torch.randn(64, 64, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    slots_z = torch.randn(2, 8, 64, device=device, dtype=torch.float32, requires_grad=True)
    gamma_z = torch.tensor([0.2], device=device, dtype=torch.float32, requires_grad=True)
    y_z = triton_drm_s4_competition_v1(f4_z, w_2d, slots_z, gamma_z, n_ram=4)
    assert torch.isfinite(y_z).all()
    y_z.sum().backward()
    for g in (f4_z.grad, w_2d.grad, slots_z.grad, gamma_z.grad):
        assert g is not None and torch.isfinite(g).all()

    # 2. torch.compile on flagship dims
    f4 = torch.randn(4, 128, 32, 32, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).detach().requires_grad_(True)
    w = (torch.randn(256, 128, 1, 1, device=device, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    slots = torch.randn(4, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    gamma = torch.tensor([0.25], device=device, dtype=torch.float32, requires_grad=True)
    fn = torch.compile(lambda a, b, c, d: triton_drm_s4_competition_v1(a, b, c, d, n_ram=8))
    out = fn(f4, w, slots, gamma)
    out.float().square().mean().backward()
    for g in (f4.grad, w.grad, slots.grad, gamma.grad):
        assert g is not None and torch.isfinite(g).all()

    # 3. CPU fallback
    out_cpu = triton_drm_s4_competition_v1(f4.detach().cpu(), w.detach().cpu(), slots.detach().cpu(), gamma.detach().cpu(), n_ram=8)
    assert out_cpu.device.type == "cpu" and torch.isfinite(out_cpu).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_drm_s4_and_mf_bank_autocast_and_channels_last_weight_strides() -> None:
    """Verify FP32 inputs under CUDA BF16 autocast promote cleanly to BF16 Tensor Cores and preserve CL weight strides."""
    device = torch.device("cuda")
    torch.manual_seed(839)
    # 1. P0-4: FP32 channels_last f4 + channels_last 1x1 conv weight under BF16 autocast
    f4 = torch.randn(4, 128, 32, 32, device=device, dtype=torch.float32).to(memory_format=torch.channels_last).detach().requires_grad_(True)
    conv = torch.nn.Conv2d(128, 256, kernel_size=1, bias=False, device=device, dtype=torch.float32).to(memory_format=torch.channels_last)
    slots = torch.randn(4, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    gamma = torch.tensor([0.25], device=device, dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = triton_drm_s4_competition_v1(f4, conv.weight, slots, gamma, n_ram=8)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert conv.weight.grad is not None and conv.weight.grad.dtype == torch.float32
    assert conv.weight.grad.stride() == conv.weight.stride(), (
        f"DDP stride mismatch: grad={conv.weight.grad.stride()} vs weight={conv.weight.stride()}"
    )

    # 2. P0-3: FP32 phi_mf under BF16 autocast promotes cleanly to BF16
    phi = F.normalize(torch.randn(2, 4, 64, 128, device=device, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
    m_mem = torch.rand(2, 4, 64, 2, device=device, dtype=torch.float32)
    tp = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]], device=device)
    tb = torch.tensor([[1, 2, 0, 1], [2, 3, 0, 1]], device=device)
    wp = torch.full((2, 4), 0.8, device=device, requires_grad=True)
    wb = torch.full((2, 4), 0.7, device=device, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = triton_mf_bank_flash_v1(phi, m_mem, tp, tb, wp, wb, 10.0, 1.0)
    assert res["f_warp_mf"].dtype == torch.bfloat16 and res["p_warp_mf"].dtype == torch.bfloat16
    sum(v.float().mean() for v in res.values()).backward()
    assert phi.grad is not None and torch.isfinite(phi.grad).all()


# =============================================================================
# 5. Gen 6E S7: Variable-Aspect & Fullgraph Compile for Local4DCorr / AnchorCV2 / BwdWarp
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_hw,T", [((20, 30), 8), ((30, 54), 4), ((16, 16), 16)])
def test_s7_corr_kernels_variable_aspect_and_fullgraph_compile(
    grid_hw: tuple[int, int], T: int
) -> None:
    """Verify S7 TC Local4DCorr, T-split SFU-exp2 AnchorCV2 & AnchorBwdWarp on non-square/T=16 + fullgraph compile."""
    device = torch.device("cuda")
    torch.manual_seed(941 + T)
    B, C = 2, 192
    Hp, Wp = grid_hw
    N = Hp * Wp

    # 1. Local4DCorr variable-aspect FP32 parity + fullgraph BF16 compile
    a = F.normalize(torch.randn(B, T, Hp, Wp, C, device=device), dim=-1)
    a_r, a_t = a.clone().requires_grad_(True), a.clone().requires_grad_(True)
    c4_r, c2_r = local_4d_corr_pytorch(a_r, None, radius=3, return_c2d=True)
    c4_t, c2_t = triton_local_4d_corr(a_t, None, radius=3, return_c2d=True)
    assert _rel_l2(c4_t, c4_r) < 5e-5 and _rel_l2(c2_t, c2_r) < 5e-5
    g4, g2 = torch.randn_like(c4_r), torch.randn_like(c2_r)
    ((c4_r * g4).sum() + (c2_r * g2).sum()).backward()
    ((c4_t * g4).sum() + (c2_t * g2).sum()).backward()
    assert _rel_l2(a_t.grad, a_r.grad) < 5e-5

    # 2. AnchorCV2 & AnchorBwdWarp variable-aspect + T=16 parity
    q = F.normalize(torch.randn(B, T, N, C, device=device), dim=-1)
    k = F.normalize(torch.randn(B, N, C, device=device), dim=-1)
    m0 = torch.zeros(B, N, 2, device=device)
    m0[:, : N // 4, :] = 1.0
    y_ds = (torch.rand(B, T, N, device=device) > 0.7).float()

    q_r, k_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    q_t, k_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    sc_r = torch.tensor(12.0, device=device, requires_grad=True)
    sc_t = torch.tensor(12.0, device=device, requires_grad=True)
    zd_r = torch.tensor(4.0, device=device, requires_grad=True)
    zd_t = torch.tensor(4.0, device=device, requires_grad=True)

    o_r = anchor_cost_volume_v2_pytorch(q_r, k_r, m0, zd_r, sc_r, grid_hw=grid_hw, compute_f_warp=True, use_dual_softmax_cycle=True, return_aux_maps=True, target_masks_ds=y_ds)
    o_t = triton_anchor_cost_volume_v2(q_t, k_t, m0, zd_t, sc_t, grid_hw=grid_hw, compute_f_warp=True, use_dual_softmax_cycle=True, return_aux_maps=True, target_masks_ds=y_ds)
    for key in ("p_warp", "f_warp", "u_flow", "p_cycle", "occ_stats"):
        assert _rel_l2(o_t[key], o_r[key]) < 2e-4
    assert _rel_l2(o_t["aux_maps"]["p_bwd"], o_r["aux_maps"]["p_bwd"]) < 2e-4

    loss_r = o_r["p_warp"].square().mean() + o_r["f_warp"].square().mean() + o_r["aux_maps"]["p_bwd"].square().mean()
    loss_t = o_t["p_warp"].square().mean() + o_t["f_warp"].square().mean() + o_t["aux_maps"]["p_bwd"].square().mean()
    loss_r.backward()
    loss_t.backward()
    assert _rel_l2(q_t.grad, q_r.grad) < 5e-4 and _rel_l2(k_t.grad, k_r.grad) < 5e-4
    assert _rel_l2(sc_t.grad, sc_r.grad) < 5e-4 and _rel_l2(zd_t.grad, zd_r.grad) < 5e-4

    # 3. Fullgraph torch.compile(BF16) on (20, 30)
    if grid_hw == (20, 30):
        fn_l4 = torch.compile(lambda x: triton_local_4d_corr(x, radius=3), fullgraph=True)
        ab = a.bfloat16().clone().requires_grad_(True)
        y_l4 = fn_l4(ab)
        y_l4.float().square().mean().backward()
        assert ab.grad is not None and torch.isfinite(ab.grad).all()

        fn_acv = torch.compile(
            lambda qq, kk, mm, zz, ss, yy: triton_anchor_cost_volume_v2(
                qq, kk, mm, zz, ss, grid_hw=grid_hw, compute_f_warp=True, use_dual_softmax_cycle=True, target_masks_ds=yy
            )["p_warp"],
            fullgraph=True,
        )
        qb, kb = q.bfloat16().clone().requires_grad_(True), k.bfloat16().clone().requires_grad_(True)
        zb = torch.tensor(4.0, device=device, requires_grad=True)
        sb = torch.tensor(12.0, device=device, requires_grad=True)
        out_acv = fn_acv(qb, kb, m0, zb, sb, y_ds)
        out_acv.float().square().mean().backward()
        assert qb.grad is not None and kb.grad is not None and torch.isfinite(qb.grad).all()
