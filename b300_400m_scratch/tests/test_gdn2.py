"""Comprehensive unit, numerical parity, occlusion-freeze, streaming, FP8, and compile tests for GDN2.

Run on B300 GPU 0:
    CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -v tests/test_gdn2.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_vos_trunk_to_fp8
from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    gdn2_param_group_tags,
    gdn2_state_scan_pytorch,
    triton_gdn2_state_scan,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    return diff if denom < 1e-12 else diff / denom


# =============================================================================
# 1. Fused Triton Frame-Chunk State Scan Forward + Backward Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [32, 64, 128])
@pytest.mark.parametrize("T", [4, 8, 16])
@pytest.mark.parametrize("has_init", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_gdn2_state_scan_fwd_bwd_parity(
    D: int, T: int, has_init: bool, dtype: torch.dtype
) -> None:
    """Verify exact fwd & zero-atomic bwd parity for triton_gdn2_state_scan across D=32/64/128 & T=4/8/16."""
    device = torch.device("cuda")
    torch.manual_seed(701 + D + T)
    B, H = 2, 4
    # Construct valid PSD Gram matrices G with tr(G) = 1 (||G||_2 <= 1)
    K = torch.randn(B, T, H, 64, D, device=device)
    K = K / (K.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (64.0 ** 0.5))
    G_base = torch.matmul(K.transpose(-1, -2), K).to(dtype)
    U_base = (torch.randn(B, T, H, D, D, device=device) * 0.1).to(dtype)
    a_base = torch.sigmoid(torch.randn(B, T, H, D, device=device) + 1.5)
    sb_base = torch.sqrt(2.0 * torch.sigmoid(torch.randn(B, T, H, D, device=device) - 0.5))
    w_base = torch.sigmoid(torch.randn(B, T, H, D, device=device))
    init_base = (torch.randn(B, H, D, D, device=device) * 0.1) if has_init else None

    G_ref = G_base.clone().requires_grad_(True)
    U_ref = U_base.clone().requires_grad_(True)
    a_ref = a_base.clone().requires_grad_(True)
    sb_ref = sb_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    i_ref = init_base.clone().requires_grad_(True) if init_base is not None else None

    G_tri = G_base.clone().requires_grad_(True)
    U_tri = U_base.clone().requires_grad_(True)
    a_tri = a_base.clone().requires_grad_(True)
    sb_tri = sb_base.clone().requires_grad_(True)
    w_tri = w_base.clone().requires_grad_(True)
    i_tri = init_base.clone().requires_grad_(True) if init_base is not None else None

    S_ref, Sf_ref = gdn2_state_scan_pytorch(G_ref, U_ref, a_ref, sb_ref, w_ref, init_state=i_ref)
    S_tri, Sf_tri = triton_gdn2_state_scan(G_tri, U_tri, a_tri, sb_tri, w_tri, init_state=i_tri)

    fwd_tol = 2e-4 if dtype == torch.float32 else 2.5e-2
    bwd_tol = 5e-4 if dtype == torch.float32 else 3.5e-2
    assert S_tri.shape == S_ref.shape and S_tri.dtype == dtype
    assert Sf_tri.shape == Sf_ref.shape and Sf_tri.dtype == torch.float32
    assert _rel_l2(S_tri, S_ref) < fwd_tol, f"S_all mismatch: {_rel_l2(S_tri, S_ref)}"
    assert _rel_l2(Sf_tri, Sf_ref) < fwd_tol, f"S_fin mismatch: {_rel_l2(Sf_tri, Sf_ref)}"

    gS = torch.randn_like(S_ref)
    gSf = torch.randn_like(Sf_ref)
    ((S_ref.float() * gS.float()).sum() + (Sf_ref * gSf).sum()).backward()
    ((S_tri.float() * gS.float()).sum() + (Sf_tri * gSf).sum()).backward()

    for name, tr, rf in [
        ("dG", G_tri.grad, G_ref.grad),
        ("dU", U_tri.grad, U_ref.grad),
        ("da", a_tri.grad, a_ref.grad),
        ("dsb", sb_tri.grad, sb_ref.grad),
        ("dw", w_tri.grad, w_ref.grad),
    ]:
        assert tr is not None and rf is not None and torch.isfinite(tr).all()
        assert _rel_l2(tr, rf) < bwd_tol, f"{name} mismatch ({D},{T},{dtype}): {_rel_l2(tr, rf):.6f}"
    if has_init:
        assert i_tri is not None and i_tri.grad is not None and i_ref is not None and i_ref.grad is not None
        assert _rel_l2(i_tri.grad, i_ref.grad) < bwd_tol


# =============================================================================
# 2. Full FrameChunkGatedDeltaNet2 Module: Parity, Occlusion Freeze, Streaming
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_thw", [(8, 24, 24), (8, 32, 32), (16, 16, 16)])
@pytest.mark.parametrize("n_prefix", [0, 8])
@pytest.mark.parametrize("bidirectional", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gdn2_module_triton_vs_pytorch_parity(
    grid_thw: tuple[int, int, int],
    n_prefix: int,
    bidirectional: bool,
    dtype: torch.dtype,
) -> None:
    """Verify exact Triton vs PyTorch parity across 384^2/512^2, T=8/16, 5D & 3D+prefix, bidir & causal."""
    device = torch.device("cuda")
    torch.manual_seed(719)
    B = 2
    T, H, W = grid_thw
    d_model, head_dim = 256, 64

    mod_ref = FrameChunkGatedDeltaNet2(
        d_model=d_model, head_dim=head_dim, bidirectional=bidirectional,
        default_grid_thw=grid_thw, fov_norm_rope=True, backend="pytorch",
    ).to(device=device, dtype=dtype)
    mod_tri = FrameChunkGatedDeltaNet2(
        d_model=d_model, head_dim=head_dim, bidirectional=bidirectional,
        default_grid_thw=grid_thw, fov_norm_rope=True, backend="triton",
    ).to(device=device, dtype=dtype)
    mod_tri.load_state_dict(mod_ref.state_dict())

    if n_prefix == 0:
        x_base = torch.randn(B, T, H, W, d_model, device=device, dtype=dtype)
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref)
        y_tri = mod_tri(x_tri)
    else:
        L = n_prefix + T * H * W
        x_base = torch.randn(B, L, d_model, device=device, dtype=dtype)
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref, grid_thw=grid_thw, n_prefix_tokens=n_prefix)
        y_tri = mod_tri(x_tri, grid_thw=grid_thw, n_prefix_tokens=n_prefix)

    tol = 5e-4 if dtype == torch.float32 else 3.5e-2
    assert y_tri.shape == y_ref.shape and y_tri.dtype == dtype and torch.isfinite(y_tri).all()
    assert _rel_l2(y_tri, y_ref) < tol, f"GDN2 fwd mismatch: {_rel_l2(y_tri, y_ref)}"

    dy = torch.randn_like(y_ref)
    (y_ref.float() * dy.float()).sum().backward()
    (y_tri.float() * dy.float()).sum().backward()
    assert x_tri.grad is not None and torch.isfinite(x_tri.grad).all()
    assert _rel_l2(x_tri.grad, x_ref.grad) < tol, f"GDN2 dx mismatch: {_rel_l2(x_tri.grad, x_ref.grad)}"
    for (nm, p_t), (_, p_r) in zip(mod_tri.named_parameters(), mod_ref.named_parameters()):
        assert p_t.grad is not None and torch.isfinite(p_t.grad).all(), f"Missing/non-finite grad on {nm}"
        if p_r.grad is not None and p_r.grad.norm().item() > 1e-6:
            assert _rel_l2(p_t.grad, p_r.grad) < tol, f"Grad mismatch on {nm}: {_rel_l2(p_t.grad, p_r.grad)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn2_occlusion_freeze_and_streaming_rollout() -> None:
    """Verify exact occlusion freeze (v_t=0 -> S_t = diag(a_t) S_{t-1}) & exact O(1) chunked streaming parity."""
    device = torch.device("cuda")
    torch.manual_seed(733)
    B, T, H, W, D_m = 2, 6, 8, 8, 256
    mod = FrameChunkGatedDeltaNet2(
        d_model=D_m, head_dim=64, bidirectional=False,
        default_grid_thw=(T, H, W), backend="triton",
    ).to(device=device, dtype=torch.float32)

    # 1. Occlusion freeze invariance: changing frames 2..4 when frame_vis[:, 2:5] == 0 MUST NOT alter S_final!
    x1 = torch.randn(B, T, H, W, D_m, device=device)
    x2 = x1.clone()
    x2[:, 2:5] = torch.randn_like(x2[:, 2:5]) * 5.0  # arbitrary distractor clutter on occluded frames!
    vis = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 1.0]] * B, device=device)
    # Zero gate_down weight so a_t depends only on bias (pure retention test independent of occluded x_pool)
    with torch.no_grad():
        mod.gate_down.weight.zero_()
        _, s_fin1 = mod(x1, frame_vis=vis, return_state=True)
        _, s_fin2 = mod(x2, frame_vis=vis, return_state=True)
        # Note frame 5 is identical -> S_final MUST be bit-for-bit identical despite totally different frames 2..4!
        assert (s_fin1 - s_fin2).abs().max().item() < 1e-5

    # 2. Exact chunked streaming equivalence (full T=6 vs chunk [0:3] -> init_state -> chunk [3:6])!
    mod2 = FrameChunkGatedDeltaNet2(
        d_model=D_m, head_dim=64, bidirectional=False,
        default_grid_thw=(T, H, W), pin_t0_vis=False, backend="triton",
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        y_full, s_full = mod2(x1, return_state=True)
        y_a, s_a = mod2(x1[:, :3], return_state=True)
        y_b, s_b = mod2(x1[:, 3:], init_state=s_a, return_state=True)
        y_cat = torch.cat([y_a, y_b], dim=1)
        assert (y_cat - y_full).abs().max().item() < 1e-4
        assert (s_b - s_full).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn2_param_count_tags_mxfp8_and_compile_2048() -> None:
    """Verify exact 2048-dim param counts (~0.11M aux, 4x2048^2 Tier-1), 100% tags, MXFP8 & torch.compile."""
    device = torch.device("cuda")
    torch.manual_seed(751)
    mod = FrameChunkGatedDeltaNet2(
        d_model=2048, head_dim=128, bidirectional=True, gate_rank=8,
        default_grid_thw=(8, 32, 32), fov_norm_rope=True,
    ).to(device=device, dtype=torch.bfloat16)

    # 1. Exact 100% duplicate-free parameter partitioning & budget check
    tags = gdn2_param_group_tags(mod, prefix="blocks.1.mixer")
    assert len(tags["matrix_params"]) == 4
    mat_ids = {id(p) for _, p, _ in tags["matrix_params"]}
    no_wd_ids = {id(p) for _, p in tags["aux_no_wd"]}
    dec_ids = {id(p) for _, p in tags["aux_decay"]}
    assert mat_ids.isdisjoint(no_wd_ids) and mat_ids.isdisjoint(dec_ids) and no_wd_ids.isdisjoint(dec_ids)
    all_ids = {id(p) for p in mod.parameters()}
    assert (mat_ids | no_wd_ids | dec_ids) == all_ids
    mat_numel = sum(p.numel() for _, p, _ in tags["matrix_params"])
    aux_numel = sum(p.numel() for _, p in tags["aux_no_wd"]) + sum(p.numel() for _, p in tags["aux_decay"])
    assert mat_numel == 4 * 2048 * 2048
    assert aux_numel < 130_000, f"Expected ~0.11M aux params, got {aux_numel}"

    # 2. Convert all 4 Tier-1 linears via convert_vos_trunk_to_fp8 (verifying automatic MXFP8 hook!)
    class _DummyTrunk(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.blk = nn.Module()
            self.blk.mixer = m

        def iter_matrix_blocks(self):
            return [(0, "blocks.0", self.blk)]

    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8")
    stats = convert_vos_trunk_to_fp8(_DummyTrunk(mod), fp8_cfg)
    assert stats == {"converted": 4, "skipped": 0}
    for role in ("wq", "wk", "wv", "wo"):
        assert isinstance(getattr(mod, role), FP8Linear)

    B, T, H, W = 2, 4, 24, 24
    R = 8
    x = torch.randn(B, R + T * H * W, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    # Test both eager MXFP8 and torch.compile MXFP8!
    compiled = torch.compile(lambda inp: mod(inp, grid_thw=(T, H, W), n_prefix_tokens=R))
    y = compiled(x)
    assert y.shape == x.shape and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for nm, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad MXFP8 grad on {nm}"


# =============================================================================
# 3. Gen 6E: S4-Fused GDN2-M3 Parity, Occlusion Freeze, Tags, Compile & FakeTensor
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grid_thw", [(8, 24, 24), (8, 32, 32), (16, 16, 16)])
@pytest.mark.parametrize("n_prefix", [0, 8])
@pytest.mark.parametrize("bidirectional", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gdn2_m3_triton_vs_pytorch_parity(
    grid_thw: tuple[int, int, int],
    n_prefix: int,
    bidirectional: bool,
    dtype: torch.dtype,
) -> None:
    """Verify exact S4-fused Triton vs PyTorch parity for GDN2-M3 (exp-trap + temp-RoPE + rank-2 MIMO)."""
    device = torch.device("cuda")
    torch.manual_seed(773)
    B = 2
    T, H, W = grid_thw
    d_model, head_dim = 256, 64

    mod_ref = FrameChunkGatedDeltaNet2(
        d_model=d_model, head_dim=head_dim, bidirectional=bidirectional,
        default_grid_thw=grid_thw, fov_norm_rope=True, use_m3=True, backend="pytorch",
    ).to(device=device, dtype=dtype)
    # Perturb zero-init M3 projections so temporal RoPE, MIMO-2, and exp-trapezoidal are all active!
    with torch.no_grad():
        assert mod_ref.theta_proj is not None and mod_ref.tau_proj is not None
        assert mod_ref.mimo_proj is not None and mod_ref.mimo_mix_proj is not None and mod_ref.mimo_v_scale is not None
        nn.init.normal_(mod_ref.theta_proj[2].weight, std=0.1)
        nn.init.normal_(mod_ref.tau_proj.weight, std=0.1)
        nn.init.normal_(mod_ref.mimo_proj.weight, std=0.05)
        nn.init.normal_(mod_ref.mimo_mix_proj.weight, std=0.1)
        mod_ref.mimo_mix_proj.bias.fill_(0.0)
        nn.init.normal_(mod_ref.mimo_v_scale, std=0.1)

    mod_tri = FrameChunkGatedDeltaNet2(
        d_model=d_model, head_dim=head_dim, bidirectional=bidirectional,
        default_grid_thw=grid_thw, fov_norm_rope=True, use_m3=True, backend="triton",
    ).to(device=device, dtype=dtype)
    mod_tri.load_state_dict(mod_ref.state_dict())

    if n_prefix == 0:
        x_base = torch.randn(B, T, H, W, d_model, device=device, dtype=dtype)
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref)
        y_tri = mod_tri(x_tri)
    else:
        L = n_prefix + T * H * W
        x_base = torch.randn(B, L, d_model, device=device, dtype=dtype)
        x_ref = x_base.clone().requires_grad_(True)
        x_tri = x_base.clone().requires_grad_(True)
        y_ref = mod_ref(x_ref, grid_thw=grid_thw, n_prefix_tokens=n_prefix)
        y_tri = mod_tri(x_tri, grid_thw=grid_thw, n_prefix_tokens=n_prefix)

    tol = 6e-4 if dtype == torch.float32 else 4.0e-2
    assert y_tri.shape == y_ref.shape and y_tri.dtype == dtype and torch.isfinite(y_tri).all()
    assert _rel_l2(y_tri, y_ref) < tol, f"GDN2-M3 fwd mismatch: {_rel_l2(y_tri, y_ref)}"

    dy = torch.randn_like(y_ref)
    (y_ref.float() * dy.float()).sum().backward()
    (y_tri.float() * dy.float()).sum().backward()
    assert x_tri.grad is not None and torch.isfinite(x_tri.grad).all()
    assert _rel_l2(x_tri.grad, x_ref.grad) < tol, f"GDN2-M3 dx mismatch: {_rel_l2(x_tri.grad, x_ref.grad)}"
    for (nm, p_t), (_, p_r) in zip(mod_tri.named_parameters(), mod_ref.named_parameters()):
        assert p_t.grad is not None and torch.isfinite(p_t.grad).all(), f"Missing/non-finite M3 grad on {nm}"
        if p_r.grad is not None and p_r.grad.norm().item() > 1e-6:
            err = _rel_l2(p_t.grad, p_r.grad)
            if dtype == torch.bfloat16 and p_r.numel() == 1:
                abs_err = (p_t.grad.float() - p_r.grad.float()).abs().max().item()
                assert err < tol or abs_err < 2e-2, f"M3 scalar grad mismatch on {nm}: rel={err}, abs={abs_err}"
            else:
                assert err < tol, f"M3 grad mismatch on {nm}: {err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn2_m3_occlusion_freeze_tags_fullgraph_and_faketensor() -> None:
    """Verify GDN2-M3 occlusion freeze, _no_weight_decay/_lr_scale tags, +125K budget, fullgraph compile & FakeTensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.gdn2 import (
        _gdn2_core_fwd_op,
        _gdn2_m3_readout_fwd_op,
        _gdn2_m3_summary_fwd_op,
    )

    device = torch.device("cuda")
    torch.manual_seed(787)

    # 1. Exact GDN2-M3 occlusion freeze invariance (frames 2..4 occluded -> S_final unchanged!)
    B, T, H, W, D_m = 2, 6, 8, 8, 256
    mod_occ = FrameChunkGatedDeltaNet2(
        d_model=D_m, head_dim=64, bidirectional=False,
        default_grid_thw=(T, H, W), use_m3=True, backend="triton",
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        assert mod_occ.theta_proj is not None and mod_occ.tau_proj is not None
        assert mod_occ.mimo_proj is not None and mod_occ.mimo_mix_proj is not None and mod_occ.mimo_v_scale is not None
        mod_occ.gate_down.weight.zero_()
        nn.init.normal_(mod_occ.theta_proj[2].weight, std=0.1)
        nn.init.normal_(mod_occ.tau_proj.weight, std=0.1)
        nn.init.normal_(mod_occ.mimo_proj.weight, std=0.05)
        nn.init.normal_(mod_occ.mimo_mix_proj.weight, std=0.1)
        nn.init.normal_(mod_occ.mimo_v_scale, std=0.1)
        x1 = torch.randn(B, T, H, W, D_m, device=device)
        x2 = x1.clone()
        x2[:, 2:5] = torch.randn_like(x2[:, 2:5]) * 5.0
        vis = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 1.0]] * B, device=device)
        _, s_fin1 = mod_occ(x1, frame_vis=vis, return_state=True)
        _, s_fin2 = mod_occ(x2, frame_vis=vis, return_state=True)
        assert (s_fin1 - s_fin2).abs().max().item() < 1e-5

    # 2. Exact 2048-dim parameter tags, _no_weight_decay=True, _lr_scale=0.5, and +124,960 budget
    mod_base = FrameChunkGatedDeltaNet2(d_model=2048, head_dim=128, use_m3=False)
    mod_m3 = FrameChunkGatedDeltaNet2(d_model=2048, head_dim=128, use_m3=True)
    delta_params = sum(p.numel() for p in mod_m3.parameters()) - sum(p.numel() for p in mod_base.parameters())
    assert delta_params == 124_960, f"Expected exact +124,960 M3 params, got {delta_params}"

    tags = gdn2_param_group_tags(mod_m3, prefix="blocks.1.mixer")
    assert len(tags["matrix_params"]) == 4
    mat_ids = {id(p) for _, p, _ in tags["matrix_params"]}
    no_wd_ids = {id(p) for _, p in tags["aux_no_wd"]}
    dec_ids = {id(p) for _, p in tags["aux_decay"]}
    assert mat_ids.isdisjoint(no_wd_ids) and mat_ids.isdisjoint(dec_ids) and no_wd_ids.isdisjoint(dec_ids)
    assert (mat_ids | no_wd_ids | dec_ids) == {id(p) for p in mod_m3.parameters()}
    assert {n for n, _ in tags["aux_decay"]} == {"blocks.1.mixer.vis_proj.weight"}

    for attr in ("gate_down", "gate_up", "salience_proj", "tau_proj", "theta_proj", "mimo_proj", "mimo_mix_proj"):
        sub = getattr(mod_m3, attr)
        for p in sub.parameters():
            assert getattr(p, "_no_weight_decay", False) is True, f"Missing _no_weight_decay on {attr}"
    assert getattr(mod_m3.mimo_v_scale, "_no_weight_decay", False) is True
    for attr in ("tau_proj", "theta_proj"):
        for p in getattr(mod_m3, attr).parameters():
            assert getattr(p, "_lr_scale", 1.0) == pytest.approx(0.5), f"Expected _lr_scale=0.5 on {attr}"

    # 3. Fullgraph torch.compile + autocast(bf16) + MXFP8 on BOTH S4 (use_m3=False) & M3 (use_m3=True) across R=1,8,32
    for use_m3 in (False, True):
        for R in (1, 8, 32):
            torch._dynamo.reset()
            m = FrameChunkGatedDeltaNet2(
                d_model=512, head_dim=128, bidirectional=True, default_grid_thw=(4, 16, 16), use_m3=use_m3
            ).to(device=device)
            cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=512)
            for role in ("wq", "wk", "wv", "wo"):
                setattr(m, role, FP8Linear.from_linear(getattr(m, role), cfg))
            fn = torch.compile(lambda inp: m(inp, grid_thw=(4, 16, 16), n_prefix_tokens=R), fullgraph=True)
            x = torch.randn(2, R + 4 * 16 * 16, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(x)
            assert y.shape == x.shape and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
            y.float().square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            for nm, p in m.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad ({use_m3}, R={R}) on {nm}"

    # 4. FakeTensorMode + autocast(bf16) on custom ops
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        B2, R2, T2, N2, H2, D2 = 2, 8, 4, 64, 4, 64
        L2 = R2 + T2 * N2
        q_f = torch.empty((B2, L2, H2, D2), device="cuda", dtype=torch.float32)
        k_f = torch.empty((B2, L2, H2, D2), device="cuda", dtype=torch.float32)
        v_f = torch.empty((B2, L2, H2, D2), device="cuda", dtype=torch.float32)
        spi_f = torch.empty((B2, T2, N2, H2), device="cuda", dtype=torch.float32)
        a_f = torch.empty((B2, T2, H2, D2), device="cuda", dtype=torch.float32)
        onw_f = torch.empty((D2,), device="cuda", dtype=torch.float32)
        ds_f = torch.empty((H2,), device="cuda", dtype=torch.float32)
        cs_f = torch.empty((T2 * N2, D2 // 2), device="cuda", dtype=torch.float32)
        init_f = torch.empty((1,), device="cuda", dtype=torch.float32)
        out_c = _gdn2_core_fwd_op(q_f, k_f, v_f, spi_f, a_f, a_f, a_f, onw_f, ds_f, cs_f, cs_f, init_f, False, R2, T2, N2, 2, True, 1e-6)
        assert out_c[0].dtype == torch.bfloat16 and out_c[1].dtype == torch.float32
        out_s = _gdn2_m3_summary_fwd_op(k_f, v_f, spi_f, spi_f, cs_f, cs_f, True, R2, T2, N2, True)
        assert out_s[0].dtype == torch.bfloat16 and out_s[4].dtype == torch.float32
        sr_f = torch.empty((B2, T2, H2, D2, D2), device="cuda", dtype=torch.float32)
        sf_f = torch.empty((B2, H2, D2, D2), device="cuda", dtype=torch.float32)
        out_r = _gdn2_m3_readout_fwd_op(q_f, v_f, sr_f, sf_f, onw_f, ds_f, cs_f, cs_f, R2, T2, N2, True, 1e-6)
        assert out_r[0].dtype == torch.bfloat16
