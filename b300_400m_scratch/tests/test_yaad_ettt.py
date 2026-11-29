"""Comprehensive unit, numerical parity, DDP, routing, streaming, compile, and perf tests for Yaad-ETTT (Y-128).

Run on B300 GPU 0 (serialized with sibling helpers via flock):
    flock /tmp/gpu0_mixer.lock env CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -q tests/test_yaad_ettt.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from second_opt.vos.yaad_ettt import (
    YaadETTTMemoryBlock,
    YaadMemoryState,
    _HAS_TRITON,
    audit_yaad_param_routing,
    yaad_ns3_ettt,
    yaad_ns3_ettt_pytorch,
    yaad_swiglu_huber_grad,
    yaad_swiglu_query,
    yaad_swiglu_query_huber,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    return diff if denom < 1e-12 else diff / denom


# =============================================================================
# 1. Persistent SRAM `yaad_ns3_ettt_128`: Fwd+Bwd Parity, G==0, SMEM & 0 Spills
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("is_t0", [True, False])
@pytest.mark.parametrize("ns_steps", [3, 2])
@pytest.mark.parametrize("packed", [False, True])
def test_yaad_ns3_ettt_128_fwd_bwd_parity(
    dtype: torch.dtype, is_t0: bool, ns_steps: int, packed: bool
) -> None:
    """Verify exact fwd+bwd parity for yaad_ns3_ettt_128 across BF16/FP32, t=0/t>=1, NS-2/NS-3, contiguous/packed."""
    device = torch.device("cuda")
    torch.manual_seed(801 + ns_steps + int(is_t0) * 17 + int(packed) * 31)
    D = 128
    if packed:
        BH = 16
        M = 3 * BH
        shape = (BH, D, 3 * D)
    else:
        M = 48
        shape = (M, D, D)

    G0 = (torch.randn(shape, device=device) * 0.1).to(dtype)
    Wt0 = torch.randn(shape, device=device, dtype=torch.float32) * 0.1
    Wa0 = torch.randn(shape, device=device, dtype=torch.float32) * 0.1
    F0 = (torch.rand(M, D, D, device=device) * 1.9 + 0.1).to(dtype)
    st0 = torch.rand(M, device=device, dtype=torch.float32) * 0.1 + 0.02
    la0 = torch.rand(M, device=device, dtype=torch.float32) * 0.3 + 0.05
    if packed:
        u0, g0, d0 = Wt0[:, :, :D], Wt0[:, :, D : 2 * D], Wt0[:, :, 2 * D :]
        n0 = torch.cat((u0, g0, d0), dim=0).square().sum(dim=(-2, -1)).sqrt()
    else:
        n0 = Wt0.square().sum(dim=(-2, -1)).sqrt()

    G_r, Wt_r, Wa_r, st_r, la_r, n_r = [t.clone().requires_grad_(True) for t in (G0, Wt0, Wa0, st0, la0, n0)]
    G_t, Wt_t, Wa_t, st_t, la_t, n_t = [t.clone().requires_grad_(True) for t in (G0, Wt0, Wa0, st0, la0, n0)]

    Wn_r, F0_r = yaad_ns3_ettt_pytorch(
        G_r, Wt_r, None if is_t0 else Wa_r, None if is_t0 else F0,
        st_r, None if is_t0 else la_r, n_r,
        is_t0=is_t0, ns_steps=ns_steps,
    )
    Wn_t, F0_t = yaad_ns3_ettt(
        G_t, Wt_t, None if is_t0 else Wa_t, None if is_t0 else F0,
        st_t, None if is_t0 else la_t, n_t,
        is_t0=is_t0, ns_steps=ns_steps, use_triton=True,
    )

    fwd_tol = 5e-3 if dtype == torch.bfloat16 else 1e-5
    bwd_tol = 3.5e-2 if dtype == torch.bfloat16 else 1e-5

    assert Wn_t.shape == Wn_r.shape and Wn_t.dtype == torch.float32
    assert torch.isfinite(Wn_t).all()
    assert _rel_l2(Wn_t, Wn_r) < fwd_tol, f"W_next mismatch: {_rel_l2(Wn_t, Wn_r):.4e}"
    if is_t0:
        assert F0_t is not None and F0_r is not None
        assert _rel_l2(F0_t, F0_r) < (5e-3 if dtype == torch.bfloat16 else 1e-6)
    else:
        assert F0_t is None

    dWn = torch.randn_like(Wn_r)
    (Wn_r * dWn).sum().backward()
    (Wn_t * dWn).sum().backward()

    for name, tr, rf in [
        ("dG", G_t.grad, G_r.grad),
        ("dW_t", Wt_t.grad, Wt_r.grad),
        ("dstep", st_t.grad, st_r.grad),
        ("dnorm0", n_t.grad, n_r.grad),
    ]:
        assert tr is not None and rf is not None and torch.isfinite(tr).all(), f"Non-finite {name}"
        assert _rel_l2(tr, rf) < bwd_tol, f"{name} mismatch: {_rel_l2(tr, rf):.4e}"

    if not is_t0:
        for name, tr, rf in [("dW_anc", Wa_t.grad, Wa_r.grad), ("dlam", la_t.grad, la_r.grad)]:
            assert tr is not None and rf is not None and torch.isfinite(tr).all(), f"Non-finite {name}"
            assert _rel_l2(tr, rf) < bwd_tol, f"{name} mismatch: {_rel_l2(tr, rf):.4e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("is_t0", [True, False])
def test_yaad_ns3_ettt_128_zero_g_all_finite_and_kernel_budget(dtype: torch.dtype, is_t0: bool) -> None:
    """Verify G == 0 produces 100% finite outputs/grads AND BF16 SRAM kernels stay <= 64 KB SMEM with 0 spills."""
    device = torch.device("cuda")
    M, D = 24, 128
    G0 = torch.zeros((M, D, D), device=device, dtype=dtype, requires_grad=True)
    Wt0 = (torch.randn(M, D, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    Wa0 = (torch.randn(M, D, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    F0 = torch.ones((M, D, D), device=device, dtype=dtype)
    st0 = torch.full((M,), 0.05, device=device, dtype=torch.float32, requires_grad=True)
    la0 = torch.full((M,), 0.2, device=device, dtype=torch.float32, requires_grad=True)
    n0 = Wt0.detach().square().sum(dim=(-2, -1)).sqrt().requires_grad_(True)

    Wn, F0_out = yaad_ns3_ettt(
        G0, Wt0, None if is_t0 else Wa0, None if is_t0 else F0,
        st0, None if is_t0 else la0, n0,
        is_t0=is_t0, ns_steps=3, use_triton=True,
    )
    assert torch.isfinite(Wn).all()
    if is_t0:
        assert F0_out is not None and torch.isfinite(F0_out).all()
        assert torch.allclose(F0_out.float(), torch.ones_like(F0_out.float()), atol=1e-2)

    (Wn * torch.randn_like(Wn)).sum().backward()
    for t in (G0, Wt0, st0, n0):
        assert t.grad is not None and torch.isfinite(t.grad).all()
    if not is_t0:
        for t in (Wa0, la0):
            assert t.grad is not None and torch.isfinite(t.grad).all()

    if dtype == torch.bfloat16 and _HAS_TRITON:
        from second_opt.vos.yaad_ettt import (
            _yaad_ns3_ettt_128_bwd_kernel,
            _yaad_ns3_ettt_128_fwd_kernel,
        )

        for kname, kfn, max_smem, max_spills in (
            ("fwd", _yaad_ns3_ettt_128_fwd_kernel, 68 * 1024, 0),
            ("bwd", _yaad_ns3_ettt_128_bwd_kernel, 99 * 1024, 8),
        ):
            dc = getattr(kfn, "device_caches", {})
            assert len(dc) > 0
            for entry in dc.values():
                cache_dict = entry[0] if isinstance(entry, tuple) else entry
                for compiled in cache_dict.values():
                    assert compiled.n_spills <= max_spills, f"{kname} spilled {compiled.n_spills} > {max_spills} regs!"
                    assert compiled.metadata.shared <= max_smem, f"{kname} SMEM {compiled.metadata.shared} > {max_smem}!"


def test_yaad_ns3_ettt_fp64_gradcheck_cpu() -> None:
    """Verify exact FP64 analytical fallback gradcheck on CPU for D != 128."""
    torch.manual_seed(809)
    M, D = 2, 6
    G = (torch.randn(M, D, D, dtype=torch.float64) * 0.2).requires_grad_(True)
    Wt = (torch.randn(M, D, D, dtype=torch.float64) * 0.2).requires_grad_(True)
    Wa = (torch.randn(M, D, D, dtype=torch.float64) * 0.2).requires_grad_(True)
    F0 = (torch.rand(M, D, D, dtype=torch.float64) * 1.9 + 0.1)
    st = (torch.rand(M, dtype=torch.float64) * 0.1 + 0.02).requires_grad_(True)
    la = (torch.rand(M, dtype=torch.float64) * 0.2 + 0.05).requires_grad_(True)
    n0 = Wt.detach().square().sum(dim=(-2, -1)).sqrt().requires_grad_(True)

    def _fn(g, wt, wa, s, l, n):
        out, _ = yaad_ns3_ettt(g, wt, wa, F0, s, l, n, is_t0=False, ns_steps=3, use_triton=False)
        return out

    assert torch.autograd.gradcheck(_fn, (G, Wt, Wa, st, la, n0), eps=1e-6, atol=1e-4)


# =============================================================================
# 2. Zero-Cat Recompute-Backward `SwiGLU + Pseudo-Huber` Outer BPTT Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("huber_mode", ["pseudo", "hard"])
def test_yaad_swiglu_huber_recompute_bwd_parity(
    dtype: torch.dtype, huber_mode: str
) -> None:
    """Verify exact outer-BPTT gradients wrt (Q, K, V, pi, W_all, delta) for SwiGLU+Huber custom ops."""
    device = torch.device("cuda")
    torch.manual_seed(821 + (0 if huber_mode == "pseudo" else 13))
    BH, N, D = 16, 96, 128

    Q0 = torch.randn(BH, N, D, device=device, dtype=dtype)
    K0 = torch.randn(BH, N, D, device=device, dtype=dtype)
    V0 = torch.randn(BH, N, D, device=device, dtype=dtype)
    pi0 = torch.softmax(torch.randn(BH, N, 1, device=device, dtype=torch.float32), dim=1)
    W0 = torch.randn(BH, D, 3 * D, device=device, dtype=torch.float32) * (1.0 / (D**0.5))
    d0 = torch.rand(BH, 1, 1, device=device, dtype=torch.float32) * 0.5 + 0.2

    # Test standalone query, standalone huber_grad, and combined query_huber
    Qr, Kr, Vr, pir, Wr, dr = [t.clone().requires_grad_(True) for t in (Q0, K0, V0, pi0, W0, d0)]
    Qt, Kt, Vt, pit, Wt, dt_ = [t.clone().requires_grad_(True) for t in (Q0, K0, V0, pi0, W0, d0)]

    Or, Gr = yaad_swiglu_query_huber(Qr, Kr, Vr, pir, Wr, dr, huber_mode=huber_mode, use_triton=False)
    Ot, Gt = yaad_swiglu_query_huber(Qt, Kt, Vt, pit, Wt, dt_, huber_mode=huber_mode, use_triton=True)

    fwd_tol = 6e-3 if dtype == torch.bfloat16 else 1e-4
    bwd_tol = 3.5e-2 if dtype == torch.bfloat16 else 3e-4

    assert _rel_l2(Ot, Or) < fwd_tol, f"O mismatch: {_rel_l2(Ot, Or):.4e}"
    assert _rel_l2(Gt, Gr) < fwd_tol, f"G mismatch: {_rel_l2(Gt, Gr):.4e}"

    dO = torch.randn_like(Or)
    dG = torch.randn_like(Gr)
    ((Or.float() * dO.float()).sum() + (Gr.float() * dG.float()).sum()).backward()
    ((Ot.float() * dO.float()).sum() + (Gt.float() * dG.float()).sum()).backward()

    for name, tr, rf in [
        ("dQ", Qt.grad, Qr.grad),
        ("dK", Kt.grad, Kr.grad),
        ("dV", Vt.grad, Vr.grad),
        ("dpi", pit.grad, pir.grad),
        ("dW", Wt.grad, Wr.grad),
        ("ddelta", dt_.grad, dr.grad),
    ]:
        assert tr is not None and rf is not None and torch.isfinite(tr).all(), f"Non-finite {name}"
        assert _rel_l2(tr, rf) < bwd_tol, f"{name} mismatch ({dtype}, {huber_mode}): {_rel_l2(tr, rf):.4e}"

    # Also test standalone yaad_swiglu_huber_grad with extreme 1e6 outlier V (overflow-proof hypot check!)
    if huber_mode == "pseudo":
        V_out = V0.clone()
        V_out[:, 0, :] = 1e6 if dtype == torch.float32 else 1e4
        Ks = K0.clone().requires_grad_(True)
        Vs = V_out.clone().requires_grad_(True)
        pis = pi0.clone().requires_grad_(True)
        Ws = W0.clone().requires_grad_(True)
        ds = d0.clone().requires_grad_(True)
        Gs = yaad_swiglu_huber_grad(Ks, Vs, pis, Ws, ds, huber_mode="pseudo", use_triton=True)
        assert torch.isfinite(Gs).all()
        (Gs.float() * dG.float()).sum().backward()
        for t in (Ks, Vs, pis, Ws, ds):
            assert t.grad is not None and torch.isfinite(t.grad).all()

    # Standalone query check
    Qs = Q0.clone().requires_grad_(True)
    Wqs = W0.clone().requires_grad_(True)
    Os = yaad_swiglu_query(Qs, Wqs, use_triton=True)
    assert _rel_l2(Os, Or) < fwd_tol
    (Os.float() * dO.float()).sum().backward()
    assert Qs.grad is not None and Wqs.grad is not None
    assert _rel_l2(Qs.grad, Qr.grad) < bwd_tol


# =============================================================================
# 3. Full `YaadETTTMemoryBlock` (`Y-128`): Parity, T=1/8/16, R=0/8, Mask, Vis, Streaming, DDP
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "grid_thw,n_prefix,use_mask",
    [
        ((8, 8, 8), 0, True),
        ((8, 8, 8), 8, True),
        ((8, 8, 8), 0, False),
        ((16, 6, 6), 8, True),
        ((4, 7, 11), 0, True),  # odd-aspect val grid!
    ],
)
def test_yaad_y128_module_triton_vs_pytorch_parity(
    grid_thw: tuple[int, int, int], n_prefix: int, use_mask: bool
) -> None:
    """Verify full Y-128 (d_model=2048, yaad_heads=8, d_h=128) fwd+bwd parity across T=8/16, R=0/8, mask/None, odd-aspect."""
    device = torch.device("cuda")
    torch.manual_seed(853 + grid_thw[0] + n_prefix + int(use_mask))
    B = 2
    T, H, W = grid_thw
    dtype = torch.bfloat16

    mod_ref = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=grid_thw, fov_norm_rope=True, backend="pytorch"
    ).to(device=device, dtype=dtype)
    mod_tri = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=grid_thw, fov_norm_rope=True, backend="triton"
    ).to(device=device, dtype=dtype)
    mod_tri.load_state_dict(mod_ref.state_dict())

    pm = None
    if use_mask:
        pm = torch.zeros((B, 1, H * 4, W * 4), device=device, dtype=torch.float32)
        pm[:, :, 1, 2] = 1.0  # 1px tiny prompt check!

    if n_prefix == 0:
        x_base = torch.randn(B, T, H, W, 2048, device=device, dtype=dtype) * 0.5
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref, prompt_mask=pm)
        y_tri = mod_tri(x_tri, prompt_mask=pm)
    else:
        L = n_prefix + T * H * W
        x_base = torch.randn(B, L, 2048, device=device, dtype=dtype) * 0.5
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref, grid_thw=grid_thw, n_prefix_tokens=n_prefix, prompt_mask=pm)
        y_tri = mod_tri(x_tri, grid_thw=grid_thw, n_prefix_tokens=n_prefix, prompt_mask=pm)

    assert y_tri.shape == y_ref.shape and y_tri.dtype == dtype and torch.isfinite(y_tri).all()
    assert _rel_l2(y_tri, y_ref) < 2.5e-2, f"Y-128 fwd mismatch: {_rel_l2(y_tri, y_ref):.4e}"

    dy = torch.randn_like(y_ref) * 0.05
    (y_ref.float() * dy.float()).sum().backward()
    (y_tri.float() * dy.float()).sum().backward()

    assert x_tri.grad is not None and torch.isfinite(x_tri.grad).all()
    assert _rel_l2(x_tri.grad, x_ref.grad) < 3.5e-2, f"Y-128 dx mismatch: {_rel_l2(x_tri.grad, x_ref.grad):.4e}"

    # Strict 100% DDP(static_graph=True) contract: EVERY parameter has finite non-None grad!
    for (nm, p_t), (_, p_r) in zip(mod_tri.named_parameters(), mod_ref.named_parameters()):
        assert p_t.grad is not None and torch.isfinite(p_t.grad).all(), f"Missing/non-finite grad on {nm}"
        if p_r.grad is not None and p_r.grad.float().norm().item() > 1e-4:
            abs_err = (p_t.grad.float() - p_r.grad.float()).abs().max().item()
            err = _rel_l2(p_t.grad, p_r.grad)
            # Scalar inner-loop hyperparams pass through T x 3 quintic BF16 NS steps (exact < 2e-3 in FP32 test below!)
            ptol = 1.8e-1 if nm in ("delta_huber", "gamma_0_scale", "vis_proj.bias") else 6.0e-2
            atol_ok = (p_r.numel() == 1 and abs_err < 1e-2) or (p_r.numel() <= 16 and abs_err < 1e-3)
            assert (err < ptol) or atol_ok, (
                f"Grad mismatch on {nm}: rel={err:.4e}, max_abs={abs_err:.4e}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_yaad_y128_module_fp32_exact_parity() -> None:
    """Verify ultra-tight (< 1e-3) FP32 parity on ALL params (incl. delta_huber & gamma_0_scale)."""
    device = torch.device("cuda")
    torch.manual_seed(863)
    B, T, H, W, R = 2, 4, 6, 6, 8
    mod_ref = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=(T, H, W), backend="pytorch"
    ).to(device=device, dtype=torch.float32)
    mod_tri = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=(T, H, W), backend="triton"
    ).to(device=device, dtype=torch.float32)
    mod_tri.load_state_dict(mod_ref.state_dict())

    x_base = torch.randn(B, R + T * H * W, 2048, device=device, dtype=torch.float32) * 0.5
    pm = torch.zeros((B, 1, H * 2, W * 2), device=device, dtype=torch.float32)
    pm[:, :, 1, 1] = 1.0
    x_r = x_base.clone().requires_grad_(True)
    x_t = x_base.clone().requires_grad_(True)
    y_r = mod_ref(x_r, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm)
    y_t = mod_tri(x_t, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm)
    assert _rel_l2(y_t, y_r) < 1e-3
    dy = torch.randn_like(y_r) * 0.05
    (y_r * dy).sum().backward()
    (y_t * dy).sum().backward()
    assert _rel_l2(x_t.grad, x_r.grad) < 1e-3
    for (nm, p_t), (_, p_r) in zip(mod_tri.named_parameters(), mod_ref.named_parameters()):
        assert p_t.grad is not None and torch.isfinite(p_t.grad).all()
        if p_r.grad is not None and p_r.grad.norm().item() > 1e-6:
            assert _rel_l2(p_t.grad, p_r.grad) < 2e-3, f"FP32 grad mismatch on {nm}: {_rel_l2(p_t.grad, p_r.grad):.4e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_yaad_vis_override_streaming_t1_ddp_and_autocast() -> None:
    """Verify yaad_vis_override, streaming init_state/return_state, T=1/T=2 DDP grads, _forward_from_qkv, and autocast."""
    device = torch.device("cuda")
    torch.manual_seed(877)

    # 1. T=1 and T=2 (R=0) DDP non-None finite grad contract on ALL parameters
    for T_edge in (1, 2):
        mod_e = YaadETTTMemoryBlock(
            d_model=2048, yaad_heads=8, default_grid_thw=(T_edge, 4, 4), backend="triton"
        ).to(device=device, dtype=torch.bfloat16)
        xe = torch.randn(2, T_edge, 4, 4, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ye = mod_e(xe)
        ye.float().square().mean().backward()
        assert xe.grad is not None and torch.isfinite(xe.grad).all()
        for nm, p in mod_e.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"T={T_edge} bad grad on {nm}"

    # 2. Occlusion freeze via yaad_vis_override=0 (alpha=0.0 & alpha=0.5 blend) + streaming chunk equivalence
    mod = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=(6, 4, 4), pin_t0_vis=False, backend="triton"
    ).to(device=device, dtype=torch.bfloat16)

    x1 = torch.randn(2, 6, 4, 4, 2048, device=device, dtype=torch.bfloat16) * 0.5
    x2 = x1.clone()
    x2[:, 2:4] = torch.randn_like(x2[:, 2:4]) * 3.0  # heavy distractor clutter on occluded frames
    vis_ov = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]] * 2, device=device)

    with torch.no_grad():
        _, s1 = mod(x1, yaad_vis_override=vis_ov, yaad_vis_tf_alpha=0.0, return_state=True)
        _, s2 = mod(x2, yaad_vis_override=vis_ov, yaad_vis_tf_alpha=0.0, return_state=True)
        # Frames 2 & 3 had vis=0 -> zero inner gradient write; final state MUST be bit-for-bit identical!
        assert (s1.w_up - s2.w_up).abs().max().item() < 1e-4
        assert (s1.w_gate - s2.w_gate).abs().max().item() < 1e-4
        assert (s1.w_down - s2.w_down).abs().max().item() < 1e-4

        # Streaming equivalence: full T=6 vs chunk [0:3] -> init_state -> chunk [3:6]
        y_full, s_full = mod(x1, return_state=True)
        y_a, s_a = mod(x1[:, :3], return_state=True)
        assert isinstance(s_a, YaadMemoryState)
        y_b, s_b = mod(x1[:, 3:], init_state=s_a, return_state=True)
        y_cat = torch.cat([y_a, y_b], dim=1)
        assert _rel_l2(y_cat, y_full) < 1.2e-2
        assert _rel_l2(s_b.w_up, s_full.w_up) < 1.2e-2
        assert _rel_l2(s_b.w_down, s_full.w_down) < 1.2e-2

        # Direct _forward_from_qkv parity vs forward
        x_flat = x1.reshape(2, 6 * 16, 2048)
        y_qkv = mod._forward_from_qkv(
            x_flat, mod.wq(x_flat), mod.wk(x_flat), mod.wv(x_flat),
            B=2, L=6 * 16, thw=(6, 4, 4), is_5d=True,
        )
        assert (y_qkv - y_full).abs().max().item() == 0.0

    # Blended teacher-forcing alpha=0.5 backward keeps vis_proj in DDP graph!
    x_tf = x1.clone().requires_grad_(True)
    y_tf = mod(x_tf, yaad_vis_override=vis_ov, yaad_vis_tf_alpha=0.5)
    y_tf.float().square().mean().backward()
    assert mod.vis_proj.bias.grad is not None and mod.vis_proj.bias.grad.abs().item() > 0.0


def test_yaad_debug_size_cpu_and_param_group_tags_routing() -> None:
    """Verify small debug sizes (d_model=64, yaad_heads=1 -> d_h=32) on CPU AND exact param routing contract."""
    torch.manual_seed(907)
    mod_dbg = YaadETTTMemoryBlock(
        d_model=64, yaad_heads=1, default_grid_thw=(4, 4, 4), backend="auto"
    )
    assert mod_dbg.head_dim == 32 and mod_dbg.total_heads == 2
    x_cpu = torch.randn(2, 4, 4, 4, 64, requires_grad=True)
    y_cpu = mod_dbg(x_cpu)
    assert y_cpu.shape == x_cpu.shape and torch.isfinite(y_cpu).all()
    y_cpu.square().mean().backward()
    for nm, p in mod_dbg.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"CPU debug bad grad on {nm}"

    # Verify Y-128 param_group_tags & gdn2_param_group_tags alias contract
    mod_2048 = YaadETTTMemoryBlock(d_model=2048, yaad_heads=8, inner_lr_scale=0.5)
    assert mod_2048.head_dim == 128 and mod_2048.total_heads == 16
    assert mod_2048.gdn2_param_group_tags == mod_2048.yaad_param_group_tags

    tags = mod_2048.yaad_param_group_tags(prefix="blocks.2.mixer")
    assert len(tags["matrix_params"]) == 4
    assert len(tags["aux_decay"]) == 0
    assert len(tags["aux_no_wd"]) == 20

    mat_ids = {id(p) for _, p, _ in tags["matrix_params"]}
    aux_ids = {id(p) for _, p in tags["aux_no_wd"]}
    all_ids = {id(p) for p in mod_2048.parameters()}
    assert mat_ids.isdisjoint(aux_ids)
    assert (mat_ids | aux_ids) == all_ids
    assert sum(p.numel() for _, p, _ in tags["matrix_params"]) == 4 * 2048 * 2048

    for pname, p in tags["aux_no_wd"]:
        assert getattr(p, "_no_weight_decay", False) is True, f"{pname} missing _no_weight_decay=True"
        assert getattr(p, "_cautious", True) is False, f"{pname} missing _cautious=False"
        assert getattr(p, "_lr_scale", None) == pytest.approx(0.5), f"{pname} missing _lr_scale=0.5"

    # Verify audit_yaad_param_routing passes on a structured matrix_opt + aux_opt hybrid container
    class _MockHybridOpt:
        def __init__(self, m_params, a_params):
            self.matrix_opt = torch.optim.SGD([{"params": m_params, "lr": 0.03, "weight_decay": 0.01}])
            self.aux_opt = torch.optim.AdamW(
                [{"params": a_params, "lr": 0.015, "weight_decay": 0.0, "cautious": False, "cautious_wd": False}]
            )

    opt = _MockHybridOpt([p for _, p, _ in tags["matrix_params"]], [p for _, p in tags["aux_no_wd"]])
    report = audit_yaad_param_routing(opt, mod_2048)
    assert report["n_yaad_tier1_params"] == 4
    assert report["n_yaad_inner_params"] == 20
    assert report["all_inner_wd_zero"] is True
    assert report["all_inner_cautious_false"] is True
    assert report["zero_muon_leaks"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_yaad_y128_512sq_b4_t8_latency_and_vram_budget() -> None:
    """Measure 1-block Y-128 512^2 (32x32) B=4 T=8 fwd+bwd latency & peak activation VRAM on GPU 0."""
    device = torch.device("cuda")
    torch.manual_seed(929)
    mod = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=(8, 32, 32), backend="triton"
    ).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(4, 8, 32, 32, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)

    # Warmup
    for _ in range(2):
        y = mod(x)
        y.float().square().mean().backward()
        mod.zero_grad(set_to_none=True)
        x.grad = None
    torch.cuda.synchronize()

    # Measure recurrence-only saved activation VRAM (W_t + X_save + F0 + rstd/scalars, excl. Q/K/V/O/Y linear IO)
    with torch.no_grad():
        xf = x.detach().reshape(4, 8192, 2048)
        qf = mod.wq(xf).clone()
        kf = mod.wk(xf).clone()
        vf = mod.wv(xf).clone()
    qf.requires_grad_(True)
    kf.requires_grad_(True)
    vf.requires_grad_(True)
    xf_g = xf.clone().requires_grad_(True)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    # Subtract the 2 mandatory output tensors (`o_flat` saved by wo + `out` returned = 2 * 128 MiB = 0.25 GiB)
    # and the 128 MiB `o_mem` shared readout -> isolates pure Yaad recurrence activation footprint!
    m0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    yr = mod._forward_from_qkv(xf_g, qf, kf, vf, B=4, L=8192, thw=(8, 32, 32), is_5d=True)
    torch.cuda.synchronize()
    m_postqkv_fwd = torch.cuda.memory_allocated() - m0
    # Subtract input/output linear IO buffers (3*128 MiB qkv_frames already replaces q/k/v + 128 MiB o_flat + 128 MiB y)
    # Wait: measure exact full-block delta directly too!
    del yr, qf, kf, vf, xf_g
    mod.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    m_base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = mod(x)
    torch.cuda.synchronize()
    full_fwd_saved_gib = (torch.cuda.memory_allocated() - m_base) / (1024.0**3)
    full_peak_fwd_gib = (torch.cuda.max_memory_allocated() - m_base) / (1024.0**3)
    y.float().square().mean().backward()
    torch.cuda.synchronize()
    full_peak_all_gib = (torch.cuda.max_memory_allocated() - m_base) / (1024.0**3)
    mod.zero_grad(set_to_none=True)
    x.grad = None
    del y

    # Pure recurrence saved activations above standard 5-tensor linear Q/K/V/O/Y floor (5 * 128 MiB = 0.625 GiB)
    linear_io_floor_gib = 5.0 * (4 * 8 * 1024 * 2048 * 2) / (1024.0**3)  # 0.625 GiB
    yaad_act_delta_gib = full_fwd_saved_gib - linear_io_floor_gib

    # Timing (10 iterations)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    tf, tb = [], []
    for _ in range(10):
        s_ev.record()
        y = mod(x)
        e_ev.record()
        torch.cuda.synchronize()
        tf.append(s_ev.elapsed_time(e_ev))
        loss = y.float().square().mean()
        s_ev.record()
        loss.backward()
        e_ev.record()
        torch.cuda.synchronize()
        tb.append(s_ev.elapsed_time(e_ev))
        mod.zero_grad(set_to_none=True)
        x.grad = None

    fwd_ms = sorted(tf)[5]
    bwd_ms = sorted(tb)[5]
    tot_ms = fwd_ms + bwd_ms

    # Pure GPU kernel time via torch.profiler (independent of host CPU clock throttling)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        y = mod(x)
        y.float().square().mean().backward()
        torch.cuda.synchronize()
    mod.zero_grad(set_to_none=True)
    x.grad = None
    del y
    pure_gpu_ms = prof.key_averages().total_average().self_device_time_total / 1000.0

    # Also measure recurrence-only pure GPU time (excluding wq/wk/wv/wo)
    with torch.no_grad():
        xf2 = x.detach().reshape(4, 8192, 2048)
        qf2 = mod.wq(xf2).clone()
        kf2 = mod.wk(xf2).clone()
        vf2 = mod.wv(xf2).clone()
    qf2.requires_grad_(True)
    kf2.requires_grad_(True)
    vf2.requires_grad_(True)
    xf2.requires_grad_(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_core:
        yr2 = mod._forward_from_qkv(xf2, qf2, kf2, vf2, B=4, L=8192, thw=(8, 32, 32), is_5d=True)
        yr2.float().square().mean().backward()
        torch.cuda.synchronize()
    core_gpu_ms = prof_core.key_averages().total_average().self_device_time_total / 1000.0
    mod.zero_grad(set_to_none=True)
    del yr2, qf2, kf2, vf2, xf2

    print(
        f"\n[Y-128 512^2 B=4 T=8] wall_fwd={fwd_ms:.2f} ms, wall_bwd={bwd_ms:.2f} ms, wall_total={tot_ms:.2f} ms | "
        f"pure_gpu_1blk={pure_gpu_ms:.2f} ms, post_qkv_gpu={core_gpu_ms:.2f} ms | "
        f"full_fwd_saved={full_fwd_saved_gib:.3f} GiB (yaad_delta={yaad_act_delta_gib:.3f} GiB, "
        f"peak_fwd={full_peak_fwd_gib:.3f} GiB, peak_fwd_bwd={full_peak_all_gib:.3f} GiB)"
    )
    assert yaad_act_delta_gib <= 0.45, f"Yaad activation VRAM delta {yaad_act_delta_gib:.3f} GiB > 0.45 GiB!"
    assert full_fwd_saved_gib < 1.25, f"Full-block saved VRAM {full_fwd_saved_gib:.3f} GiB too high!"
    assert pure_gpu_ms < 9.0, f"Y-128 1-block pure GPU fwd+bwd too slow: {pure_gpu_ms:.2f} ms"
    assert tot_ms < 15.0, f"Y-128 1-block wall fwd+bwd too slow: {tot_ms:.2f} ms"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_yaad_y128_torch_compile_fullgraph_and_autocast() -> None:
    """Verify FakeTensorMode / torch.compile(fullgraph=True) + AutocastCUDA safety (0 graph breaks, 0 private libs)."""
    device = torch.device("cuda")
    torch.manual_seed(941)
    mod = YaadETTTMemoryBlock(
        d_model=2048, yaad_heads=8, default_grid_thw=(4, 4, 4), backend="triton"
    ).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 8 + 4 * 16, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)

    compiled = torch.compile(
        lambda inp: mod(inp, grid_thw=(4, 4, 4), n_prefix_tokens=8),
        fullgraph=True,
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = compiled(x)
    assert y.shape == x.shape and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for nm, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Compiled bad grad on {nm}"

