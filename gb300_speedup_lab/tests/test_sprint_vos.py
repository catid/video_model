"""Comprehensive pytest suite for Track 1 Wave 2: Prompt-Protected `SPRINT-VOS` (`arXiv:2510.21986`).

Verifies on GB300 (`sm_103`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
  1. Pure-Triton 3.9 batched `(QK-Norm +) 3D/2D-Spatial RoPE` forward + backward exact parity vs
     pure-PyTorch across `FA3D` (`use_norm=True, n_prefix=8`), `GDN2` (`use_norm=False, n_prefix=0`),
     and `NoPE` (`use_rope=False`) in FP32 and BF16.
  2. Prompt-protected token selector: exact `L_sub=4,616` @ `512^2` (`M=18,464 % 32 == 0`),
     `L_sub=2,600` @ `384^2` (`M=10,400 % 32 == 0`), `L_sub=8,712` @ `512^2 T=16`, sorted unique
     indices, and 100% retention of a 1-pixel tiny prompt target + moved FG patches on every frame.
  3. Exact mathematical identity of `_gdn2_sparse_post_qkv` & `_fa3d_sparse_post_qkv` when keeping
     100% of tokens (`keep_idx_tail = arange(N)`) vs unmodified dense `FrameChunkGatedDeltaNet2`
     and `FlashAttention3D` (including `ResFormer v0_resid`, `2D-Spatial-RoPE`, `n_prefix=8`) in
     both forward outputs AND backward gradients!
  4. Exact `~396.6M / ~396.8M` parameter counts, `48` Tier-1 matrix params, `1.0000x` 8-GPU ZeRO-1
     sharding parity, and `hyb_norokls_normuon_v3` `aux_no_wd` routing for `SprintDenseResidualFusion`.
  5. Full gradient flow across `blocks[0..7]`, `sprint_fusion` (`mask_token`, `gamma_dense`,
     `dense_highway_norm`), `mid_corr_block`, and `decoder` on BOTH SPRINT-ordered (`H-G-A-A-G-A-A-H`)
     and un-reordered (`H-G-A-A-H-G-A-A`) layouts with `grad_checkpoint=True`; DDP
     `find_unused_parameters=False` safety on `set_sprint_active(False)` dense cooldown (`mask_token.grad`
     non-None zero); automatic dense fallback in `eval()` & odd-aspect validation (`(96, 112)`, `(112, 80)`).
  6. Live cross-worker stacking: `SPRINT-VOS` + `rmsnorm2d_stem_decoder` (both call orders!) +
     `MXFP8` + `P0-K2` (`FusedReLU2MXFP8MLP`) + `P0-K3` (`FusedRMSNormMXFP8HybridBlock`) +
     `channels_last_1x1` + `regional_compile` + `hyb_norokls_normuon_v3` across sparse training ->
     dense cooldown -> BF16 cooldown -> variable-aspect `eval_eager_guard` with **0 Dynamo recompiles**
     and **0 persistent VRAM leak**.
  7. Real `396.60M` `512^2` (`B=4, T=8`, `L_sub=4,616`) sanity & wall-clock speedup check verifying
     `sprint_active=True` is measurably faster AND lower VRAM than dense `sprint_active=False`.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import VOS_PRESETS, CorrHyena4DV2, VOSModelConfig, build_vos_model, partition_vos_model
from second_opt.vos.train_vos import create_vos_optimizer

from gb300_speedup_lab.compile_stem.arch_speedups import check_zero1_sharding_parity, patch_asymkv_fa3d
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import patch_rmsnorm2d_stem_decoder
from gb300_speedup_lab.compile_stem.sprint_vos import (
    PATTERN_SPRINT_2H2G4A,
    PATTERN_SPRINT_2H4G2A,
    SprintDenseResidualFusion,
    _fa3d_sparse_post_qkv,
    _gdn2_sparse_post_qkv,
    _sprint_gdn2_batched_qkv_prep_fwd_op,
    apply_batched_norm_and_rope,
    apply_batched_norm_and_rope_pytorch,
    build_corrgdn2_sprint_2048_l8,
    build_corrgdn2_sprint_2h4g2a_2048_l8,
    build_sprint_rev_idx,
    compute_sprint_keep_counts,
    gather_sprint_rope,
    gather_sprint_tokens,
    is_sprint_active,
    patch_sprint_vos,
    register_sprint_presets,
    select_sprint_tokens,
    set_sprint_active,
)
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
    FusedRMSNormMXFP8HybridBlock,
    patch_trunk_fused_rmsnorm_mxfp8,
)
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _dynamo_compile_count() -> int:
    stats = torch._dynamo.utils.counters.get("stats", {})
    aot = torch._dynamo.utils.counters.get("aot_autograd", {})
    return int(stats.get("unique_graphs", 0)) + int(aot.get("total", 0))


def _make_synthetic_vos_batch(
    B: int, T: int, H: int, W: int, device: torch.device, *, seed: int = 0
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), device=device, generator=g, dtype=torch.float32) * 0.5
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    prompt_mask = ((yy.square() + xx.square()) < 0.25).float().view(1, 1, H, W).expand(B, 1, H, W).clone()
    target_masks = prompt_mask.unsqueeze(1).expand(B, T, 1, H, W).clone()
    valid_frame_mask = torch.ones((B, T), device=device, dtype=torch.float32)
    sample_weights = torch.ones((B,), device=device, dtype=torch.float32)
    return {
        "frames": frames,
        "prompt_mask": prompt_mask,
        "target_masks": target_masks,
        "valid_frame_mask": valid_frame_mask,
        "sample_weights": sample_weights,
    }


def _build_debug_sprint_model(
    device: torch.device,
    *,
    pattern: tuple[str, ...] = PATTERN_SPRINT_2H2G4A,
    t_len: int = 4,
    img_size: int = 128,
    grad_checkpoint: bool = True,
) -> CorrHyena4DV2:
    model = build_vos_model(
        "debug_corrgdn2_v2",
        n_layers=len(pattern),
        layer_pattern=pattern,
        t_len=int(t_len),
        img_size=int(img_size),
        grad_checkpoint=bool(grad_checkpoint),
    ).to(device)
    assert isinstance(model, CorrHyena4DV2)
    return model


# =============================================================================
# 1. Pure-Triton Batched (QK-Norm +) 3D/2D RoPE Parity & Backward Check
# =============================================================================


@requires_cuda
def test_sprint_batched_norm_rope_triton_parity_and_gradcheck() -> None:
    device = torch.device("cuda")
    torch.manual_seed(11)

    cases = [
        # (B, L, R, H, D, use_norm, use_rope, dtype, rtol, atol)
        (2, 144, 8, 8, 64, True, True, torch.float32, 1e-4, 1e-4),
        (2, 144, 8, 16, 128, True, True, torch.bfloat16, 2e-2, 2e-2),
        (2, 112, 0, 16, 128, False, True, torch.float32, 1e-5, 1e-5),
        (2, 112, 0, 16, 128, False, True, torch.bfloat16, 2e-2, 2e-2),
        (2, 64, 8, 8, 64, True, False, torch.float32, 1e-4, 1e-4),
        (4, 4616, 8, 16, 128, True, True, torch.bfloat16, 2e-2, 2e-2),
    ]
    for B, L, R, H, D, use_norm, use_rope, dtype, rtol, atol in cases:
        x0 = torch.randn((B, L, H, D), device=device, dtype=dtype)
        w0 = torch.randn((D,), device=device, dtype=torch.float32) * 0.2 + 1.0 if use_norm else None
        if use_rope:
            ang = torch.randn((B, L - R, D // 2), device=device, dtype=torch.float32) * 3.0
            cos = ang.cos().contiguous()
            sin = ang.sin().contiguous()
        else:
            cos = sin = None

        x_ref = x0.detach().clone().requires_grad_(True)
        x_tri = x0.detach().clone().requires_grad_(True)
        w_ref = w0.detach().clone().requires_grad_(True) if w0 is not None else None
        w_tri = w0.detach().clone().requires_grad_(True) if w0 is not None else None

        y_ref = apply_batched_norm_and_rope_pytorch(x_ref, w_ref, cos, sin, eps=1e-6, n_prefix_tokens=R)
        y_tri = apply_batched_norm_and_rope(
            x_tri, w_tri, cos, sin, eps=1e-6, use_triton=True, n_prefix_tokens=R
        )
        assert y_tri.dtype == dtype
        torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=rtol, atol=atol)

        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_tri.backward(dy)
        torch.testing.assert_close(x_tri.grad.float(), x_ref.grad.float(), rtol=rtol, atol=atol)
        if w_ref is not None and w_tri is not None:
            if dtype == torch.float32:
                torch.testing.assert_close(w_tri.grad.float(), w_ref.grad.float(), rtol=rtol, atol=atol)
            else:
                rel_dw = (w_tri.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp_min(1e-6)
                assert rel_dw.item() < 5e-3, f"BF16 dw rel err {rel_dw.item():.4e}"


# =============================================================================
# 2. Token Selector: MXFP8 Alignment + 100% Tiny-Object & Prompt Protection
# =============================================================================


@requires_cuda
def test_sprint_token_selector_prompt_tiny_object_protection_and_mxfp8_align() -> None:
    device = torch.device("cuda")
    torch.manual_seed(23)

    # Exact MXFP8 % 32 == 0 alignment at Stage-1 (384^2), Stage-2 (512^2), and T=16!
    for T, Hp, Wp, R, exp_kt, exp_lsub in [
        (8, 32, 32, 8, 512, 4616),
        (8, 24, 24, 8, 288, 2600),
        (16, 32, 32, 8, 512, 8712),
    ]:
        N = Hp * Wp
        k_t, k_sal, k_rnd = compute_sprint_keep_counts(N, keep_ratio=0.5, salient_frac=0.875)
        assert k_t == exp_kt and k_sal + k_rnd == k_t
        l_sub = R + N + (T - 1) * k_t
        assert l_sub == exp_lsub
        assert (4 * l_sub) % 32 == 0  # Exact MXFP8 M % 32 == 0 at mbs=4!

    # Adversarial 1-pixel tiny prompt target at 512^2 (0.0004% area!) + moved FG patch on t>0
    B, T, Hp, Wp = 4, 8, 32, 32
    H, W = 512, 512
    prompt_mask = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    prompt_mask[:, :, 16 * 5 + 3, 16 * 7 + 4] = 1.0  # Single pixel inside patch (5, 7) -> flat idx 5*32+7=167!
    tiny_patch_idx = 5 * Wp + 7

    p_warp = torch.zeros((B, T, Hp, Wp, 2), device=device, dtype=torch.float32)
    s_fg_max = torch.zeros((B, T, Hp, Wp, 1), device=device, dtype=torch.float32)
    adj_aux = torch.zeros((B, T, Hp, Wp, 4), device=device, dtype=torch.float32)
    moved_patch_idx = 20 * Wp + 25
    p_warp[:, 1:, 20, 25, 1] = 0.95
    s_fg_max[:, 1:, 20, 25, 0] = 0.85
    adj_aux[:, 1:, 20, 25, 0] = 0.4

    keep_idx, k_t = select_sprint_tokens(
        {"p_warp": p_warp, "s_fg_max": s_fg_max},
        adj_aux,
        prompt_mask,
        keep_ratio=0.5,
        salient_frac=0.875,
    )
    assert k_t == 512
    assert keep_idx.shape == (B, T - 1, 512)
    # Strictly sorted, strictly unique, valid range [0, 1023]
    assert (keep_idx >= 0).all() and (keep_idx < Hp * Wp).all()
    assert (keep_idx[:, :, 1:] > keep_idx[:, :, :-1]).all()
    # 100% protection of BOTH the 1-pixel prompt patch AND the moved FG target on every clip & frame!
    for b in range(B):
        for t in range(T - 1):
            kept_set = set(keep_idx[b, t].tolist())
            assert tiny_patch_idx in kept_set, f"Lost 1-pixel tiny prompt patch at b={b}, t={t+1}!"
            assert moved_patch_idx in kept_set, f"Lost moved FG patch at b={b}, t={t+1}!"


# =============================================================================
# 3. Exact Identity of Sparse GDN2 & Sparse FA3D When Keeping 100% of Tokens
# =============================================================================


@requires_cuda
def test_sprint_sparse_gdn2_and_fa3d_exact_identity_when_keeping_all_tokens() -> None:
    """When keep_idx_tail = arange(N), sparse GDN2 & FA3D must match dense forward+backward identically!"""
    device = torch.device("cuda")
    torch.manual_seed(37)
    B, T, Hp, Wp, C = 2, 4, 8, 8, 128
    N = Hp * Wp
    R = 8
    L = R + T * N
    keep_all = torch.arange(N, device=device, dtype=torch.long).view(1, 1, N).expand(B, T - 1, N).contiguous()

    # 3a. GDN2 identity (2D-Spatial-RoPE + bidirectional WY recurrence + n_prefix=8!)
    gdn_ref = FrameChunkGatedDeltaNet2(
        d_model=C, n_heads=4, head_dim=32, bidirectional=True, use_2d_rope=True, default_grid_thw=(T, Hp, Wp)
    ).to(device)
    gdn_tst = copy.deepcopy(gdn_ref)

    x_base = torch.randn((B, L, C), device=device, dtype=torch.float32)
    x_r = x_base.detach().clone().requires_grad_(True)
    x_t = x_base.detach().clone().requires_grad_(True)

    y_ref = gdn_ref(x_r, grid_thw=(T, Hp, Wp), n_prefix_tokens=R)
    cos_sub, sin_sub = gather_sprint_rope(gdn_tst, (T, Hp, Wp), keep_all, device, {})
    q_f = gdn_tst.wq(x_t)
    k_f = gdn_tst.wk(x_t)
    v_f = gdn_tst.wv(x_t)
    y_tst = _gdn2_sparse_post_qkv(
        gdn_tst, x_t, q_f, k_f, v_f, B=B, T=T, N=N, K_t=N, R=R, cos_sub=cos_sub, sin_sub=sin_sub
    )
    torch.testing.assert_close(y_tst, y_ref, rtol=1e-4, atol=1e-4)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tst.backward(dy)
    torch.testing.assert_close(x_t.grad, x_r.grad, rtol=2e-4, atol=2e-4)
    for (nm, pr), (_, pt) in zip(gdn_ref.named_parameters(), gdn_tst.named_parameters()):
        torch.testing.assert_close(pt.grad, pr.grad, rtol=3e-4, atol=3e-4, msg=f"GDN2 grad mismatch on {nm}")

    # 3a-ii. Sparse GDN2 M_0 == 2 (50% drop: N=64, K_t=32) Triton (T+1)xK_t block-sum fast path vs PyTorch exact parity!
    K_half = N // 2
    keep_half = torch.stack(
        [
            torch.stack([torch.randperm(N, device=device)[:K_half].sort().values for _ in range(T - 1)])
            for _ in range(B)
        ]
    )
    L_half = R + N + (T - 1) * K_half
    gdn_tri_h = copy.deepcopy(gdn_ref)
    gdn_tri_h.backend = "auto"
    gdn_py_h = copy.deepcopy(gdn_ref)
    gdn_py_h.backend = "pytorch"
    gdn_tri_h.zero_grad(set_to_none=True)
    gdn_py_h.zero_grad(set_to_none=True)
    xh0 = torch.randn((B, L_half, C), device=device, dtype=torch.float32)
    xh_tri = xh0.detach().clone().requires_grad_(True)
    xh_py = xh0.detach().clone().requires_grad_(True)
    cos_h, sin_h = gather_sprint_rope(gdn_tri_h, (T, Hp, Wp), keep_half, device, {})
    yh_tri = _gdn2_sparse_post_qkv(
        gdn_tri_h, xh_tri, gdn_tri_h.wq(xh_tri), gdn_tri_h.wk(xh_tri), gdn_tri_h.wv(xh_tri),
        B=B, T=T, N=N, K_t=K_half, R=R, cos_sub=cos_h, sin_sub=sin_h,
    )
    yh_py = _gdn2_sparse_post_qkv(
        gdn_py_h, xh_py, gdn_py_h.wq(xh_py), gdn_py_h.wk(xh_py), gdn_py_h.wv(xh_py),
        B=B, T=T, N=N, K_t=K_half, R=R, cos_sub=cos_h, sin_sub=sin_h,
    )
    torch.testing.assert_close(yh_tri, yh_py, rtol=1e-4, atol=1e-4)
    dyh = torch.randn_like(yh_py)
    yh_tri.backward(dyh)
    yh_py.backward(dyh)
    torch.testing.assert_close(xh_tri.grad, xh_py.grad, rtol=2e-4, atol=2e-4)
    for (nm, pp), (_, pt) in zip(gdn_py_h.named_parameters(), gdn_tri_h.named_parameters()):
        torch.testing.assert_close(pt.grad, pp.grad, rtol=3e-4, atol=3e-4, msg=f"GDN2 M_0=2 grad mismatch on {nm}")

    # 3b. FA3D identity (2D-Spatial-RoPE + QK-Norm + ResFormer v0_resid + n_prefix=8!)
    fa_ref = FlashAttention3D(
        d_model=C, n_heads=4, head_dim=32, qk_norm=True, rope_mode="2d_spatial", default_grid_thw=(T, Hp, Wp)
    ).to(device)
    fa_tst = copy.deepcopy(fa_ref)
    v0_base = torch.randn((B, L, 4, 32), device=device, dtype=torch.float32)
    v_lam = torch.randn((4,), device=device, dtype=torch.float32)

    x_r2 = x_base.detach().clone().requires_grad_(True)
    x_t2 = x_base.detach().clone().requires_grad_(True)
    v0_r = v0_base.detach().clone().requires_grad_(True)
    v0_t = v0_base.detach().clone().requires_grad_(True)

    y_ref2, kv_ref = fa_ref(
        x_r2, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, v0_resid=v0_r, v_resid_lambda=v_lam, return_kv=True
    )
    cos_sub2, sin_sub2 = gather_sprint_rope(fa_tst, (T, Hp, Wp), keep_all, device, {})
    y_tst2, kv_tst = _fa3d_sparse_post_qkv(
        fa_tst,
        fa_tst.wq(x_t2),
        fa_tst.wk(x_t2),
        fa_tst.wv(x_t2),
        B=B,
        L_sub=L,
        R=R,
        cos_sub=cos_sub2,
        sin_sub=sin_sub2,
        v0_resid=v0_t,
        v_resid_lambda=v_lam,
        return_kv=True,
    )
    assert kv_tst is not None
    torch.testing.assert_close(y_tst2, y_ref2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(kv_tst[1], kv_ref[1], rtol=1e-4, atol=1e-4)

    (y_ref2 * dy).sum().backward()
    (y_tst2 * dy).sum().backward()
    torch.testing.assert_close(x_t2.grad, x_r2.grad, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(v0_t.grad, v0_r.grad, rtol=2e-4, atol=2e-4)
    for (nm, pr), (_, pt) in zip(fa_ref.named_parameters(), fa_tst.named_parameters()):
        torch.testing.assert_close(pt.grad, pr.grad, rtol=3e-4, atol=3e-4, msg=f"FA3D grad mismatch on {nm}")


# =============================================================================
# 4. 400M Param Counts, 48 Mats, 1.0000x ZeRO-1 Parity, & Optimizer Partition
# =============================================================================


def test_sprint_400m_param_counts_and_zero1_sharding_parity() -> None:
    with torch.device("meta"):
        m_2h2g4a = build_corrgdn2_sprint_2048_l8()
        s_a = check_zero1_sharding_parity(m_2h2g4a, world_size=8)
        assert abs(s_a["total_params_m"] - 396.60) < 0.25
        assert s_a["n_matrix_params"] == 48
        assert s_a["imbalance_ratio"] == 1.0 and s_a["is_uniform"]
        assert tuple(m_2h2g4a.config.layer_pattern) == PATTERN_SPRINT_2H2G4A

        m_31 = build_corrgdn2_sprint_2h4g2a_2048_l8()
        s_b = check_zero1_sharding_parity(m_31, world_size=8)
        assert abs(s_b["total_params_m"] - 396.82) < 0.25
        assert s_b["n_matrix_params"] == 48
        assert s_b["imbalance_ratio"] == 1.0 and s_b["is_uniform"]
        assert tuple(m_31.config.layer_pattern) == PATTERN_SPRINT_2H4G2A

        names = register_sprint_presets()
        assert "corrgdn2_sprint_2048_l8" in names and "corrgdn2_sprint_2h4g2a_2048_l8" in names
        m_reg = build_vos_model("corrgdn2_sprint_2048_l8")
        assert tuple(m_reg.config.layer_pattern) == PATTERN_SPRINT_2H2G4A

        # Verify sprint_fusion params route 100% cleanly to aux_no_wd (0 matrix params, 0 weight decay!)
        part = partition_vos_model(m_2h2g4a)
        no_wd_ids = {id(p) for _, p in part.vos_aux_groups["aux_no_wd"]}
        fusion_params = list(m_2h2g4a.sprint_fusion.parameters())
        assert len(fusion_params) == 3
        for p in fusion_params:
            assert id(p) in no_wd_ids


# =============================================================================
# 5. Gradient Flow, Cooldown DDP Safety, Interior-'H' Detour, & Odd-Aspect Val
# =============================================================================


@requires_cuda
def test_sprint_gradient_flow_dense_highway_cooldown_ddp_safety_and_odd_val() -> None:
    device = torch.device("cuda")
    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=51)

    for label, pattern, exp_all_sparse in [
        ("sprint_ordered", PATTERN_SPRINT_2H2G4A, True),
        ("baseline_interior_h", ("H", "G", "A", "A", "H", "G", "A", "A"), False),
    ]:
        model = _build_debug_sprint_model(device, pattern=pattern, t_len=4, img_size=128, grad_checkpoint=True)
        info = patch_sprint_vos(model, keep_ratio=0.5, salient_frac=0.875)
        assert info["all_middle_sparse"] is exp_all_sparse
        assert isinstance(model.sprint_fusion, SprintDenseResidualFusion)
        assert is_sprint_active(model) is True

        # (a) Sparse training: L_sub = 8 + 64 + 3*32 = 168 vs L_full = 8 + 4*64 = 264!
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        assert model._last_sprint_info["sparse_active"] is True
        assert model._last_sprint_info["L_sub"] == 8 + 64 + 3 * 32
        assert model._last_sprint_info["L_full"] == 8 + 4 * 64
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()

        # Check ALL sprint_fusion params + blocks[0..7] + EVERY requires_grad param (DDP find_unused_parameters=False!)
        for n, p in model.sprint_fusion.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{label}: missing/nonfinite grad on {n}"
            assert p.grad.abs().max().item() > 0.0, f"{label}: zero grad on {n}"
        for bi in (0, 1, 2, 5, 7):
            g_w = model.blocks[bi].mlp.w1.weight.grad
            assert g_w is not None and torch.isfinite(g_w).all() and g_w.abs().max().item() > 0.0
        missing_sparse = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing_sparse, f"{label} sparse DDP unused params: {missing_sparse}"
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"{label} sparse nonfinite grad on {n}"

        # (b) Dense cooldown (`set_sprint_active(False)`): DDP find_unused_parameters=False safe!
        prev = set_sprint_active(model, False)
        assert prev is True and is_sprint_active(model) is False
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_cd = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        assert model._last_sprint_info["sparse_active"] is False
        assert model._last_sprint_info["L_sub"] == model._last_sprint_info["L_full"]
        loss_cd = (
            out_cd["mask_logits"].float().square().mean()
            + out_cd["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out_cd["aux_mask_logits"])
        )
        loss_cd.backward()
        # CRITICAL DDP check: mask_token MUST have a non-None finite zero grad during dense cooldown,
        # and ZERO requires_grad parameters may be unused (DDP find_unused_parameters=False)!
        mt_grad = model.sprint_fusion.mask_token.grad
        assert mt_grad is not None and torch.isfinite(mt_grad).all()
        assert mt_grad.abs().max().item() == 0.0
        assert model.sprint_fusion.gamma_dense.grad is not None
        assert model.sprint_fusion.dense_highway_norm.weight.grad is not None
        missing_cd = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing_cd, f"{label} dense cooldown DDP unused params: {missing_cd}"
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"{label} dense cooldown nonfinite grad on {n}"

        # (c) Eval mode + Odd-aspect variable-resolution validation fallback (never drops tokens in eval!)
        set_sprint_active(model, True)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for vh, vw in ((128, 128), (96, 112), (112, 80)):
                vb = _make_synthetic_vos_batch(1, 3, vh, vw, device, seed=vh + vw)
                vout = model(vb["frames"], vb["prompt_mask"], return_aux=False)
                assert model._last_sprint_info["sparse_active"] is False
                assert vout["mask_logits"].shape == (1, 3, 1, vh, vw)
                assert torch.isfinite(vout["mask_logits"]).all()

        # (d) Odd-grid training safety: require_even_grid falls back cleanly to dense on odd N = 7*7!
        model.train()
        odd_b = _make_synthetic_vos_batch(1, 3, 112, 112, device, seed=99)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_out = model(odd_b["frames"], odd_b["prompt_mask"], return_aux=False)
        assert model._last_sprint_info["sparse_active"] is False
        assert torch.isfinite(o_out["mask_logits"]).all()


# =============================================================================
# 6. Full Cross-Worker Stack: SPRINT + RMSNorm2D + P0-K2 + P0-K3 + Compile
# =============================================================================


@requires_cuda
def test_sprint_full_stack_p0k2_p0k3_rmsnorm2d_regional_compile_zero_recompiles() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")

    # Verify order-independence: patch_sprint_vos BEFORE patch_rmsnorm2d_stem_decoder(..., fuse_register_concat=True)!
    model = _build_debug_sprint_model(device, pattern=PATTERN_SPRINT_2H2G4A, t_len=4, img_size=128, grad_checkpoint=True)
    patch_sprint_vos(model, keep_ratio=0.5, salient_frac=0.875)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=True)
    assert getattr(model, "_sprint_vos_patched", False) is True

    # Apply MXFP8 + P0-K2 + P0-K3 + channels_last_1x1 + hyb_norokls_normuon_v3 + regional_compile!
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32)
    fp8_info = convert_vos_trunk_to_fp8(model, fp8_cfg)
    assert fp8_info["converted"] > 0
    patch_vos_mlp_fused_relu2(model)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    assert isinstance(model.blocks[2], FusedRMSNormMXFP8HybridBlock)
    n_gdn2 = patch_gdn2_fast(model)
    assert n_gdn2 == 2
    assert getattr(model.blocks[1].mixer, "_gdn2_fast_patched", False) is True
    patch_channels_last_1x1(model)

    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_lr": 0.001,
            "mlp_wd": 0.04,
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.03,
            "aux_conv_normuon": True,
        },
    )
    model, crit = apply_regional_compile(
        model,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=61)
    c_steady = -1
    alloc_after_step1 = 0

    for step in range(8):
        if step == 4:
            # Final 15% dense WSD cooldown toggle -> MUST trigger 0 Dynamo recompiles!
            set_sprint_active(model, False)
        elif step == 5:
            # BF16 FP8 cooldown toggle -> MUST trigger 0 Dynamo recompiles!
            set_fp8_enabled(model, False)
        elif step == 6:
            # Intervening variable-aspect validation -> MUST trigger 0 Dynamo recompiles!
            model.eval()
            with eval_eager_guard(model), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for vh, vw in ((96, 112), (112, 80)):
                    vb = _make_synthetic_vos_batch(1, 3, vh, vw, device, seed=vh)
                    vout = model(vb["frames"], vb["prompt_mask"], return_aux=False)
                    assert torch.isfinite(vout["mask_logits"]).all()
            model.train()

        opt.zero_grad(set_to_none=True)
        crit.set_aux_weight(max(0.05, 0.35 - 0.03 * step))
        crit.set_ohem_top_frac(max(0.15, 0.35 - 0.02 * step))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        if step < 4:
            assert model._last_sprint_info["sparse_active"] is True
        else:
            assert model._last_sprint_info["sparse_active"] is False

        loss, _ = crit(
            out["mask_logits"],
            batch["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            return_metrics=False,
        )
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)

        if step == 0:
            c_steady = _dynamo_compile_count()
        else:
            assert _dynamo_compile_count() == c_steady, (
                f"Unexpected Dynamo recompile at step {step}: {_dynamo_compile_count()} != {c_steady}"
            )
        if step == 1:
            torch.cuda.synchronize()
            alloc_after_step1 = torch.cuda.memory_allocated(device)

    torch.cuda.synchronize()
    alloc_end = torch.cuda.memory_allocated(device)
    # Zero persistent VRAM leak across sparse -> dense cooldown -> BF16 cooldown -> val!
    assert (alloc_end - alloc_after_step1) < 16 * 1024 * 1024


# =============================================================================
# 7. Real 396.60M 512^2 Speedup & Peak VRAM Sanity Check
# =============================================================================


@requires_cuda
def test_sprint_real_400m_512_speedup_and_vram_sanity() -> None:
    """Measure real 396.60M 512^2 (B=4, T=8) fwd+bwd latency & VRAM: SPRINT (L_sub=4,616) vs Dense (L=8,200)."""
    device = torch.device("cuda")
    model = build_corrgdn2_sprint_2048_l8(t_len=8, img_size=512, grad_checkpoint=True).to(device)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=False)
    convert_vos_trunk_to_fp8(model, FP8Config(enabled=True, recipe="mxfp8"))
    patch_vos_mlp_fused_relu2(model)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    patch_channels_last_1x1(model)
    model.train()

    batch = _make_synthetic_vos_batch(4, 8, 512, 512, device, seed=77)

    def _bench(active: bool) -> tuple[float, float, int]:
        set_sprint_active(model, active)
        # 2 warmup + 3 timed iterations (keeps total GPU lock hold well under 25s!)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch["frames"], batch["prompt_mask"], return_aux=False)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            loss.backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        times: list[float] = []
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            ev_start.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch["frames"], batch["prompt_mask"], return_aux=False)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            loss.backward()
            ev_end.record()
            torch.cuda.synchronize()
            times.append(float(ev_start.elapsed_time(ev_end)))
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        return sorted(times)[1], peak_gib, int(model._last_sprint_info["L_sub"])

    dense_ms, dense_gib, l_dense = _bench(False)
    sprint_ms, sprint_gib, l_sprint = _bench(True)
    print(
        f"\n[SPRINT-VOS 396.6M 512^2 B=4 T=8 MXFP8+P0K2+P0K3] "
        f"Dense (L={l_dense}): {dense_ms:.2f} ms / {dense_gib:.2f} GiB | "
        f"SPRINT (L={l_sprint}): {sprint_ms:.2f} ms / {sprint_gib:.2f} GiB | "
        f"Delta: {sprint_ms - dense_ms:+.2f} ms ({dense_ms / sprint_ms:.3f}x), {sprint_gib - dense_gib:+.2f} GiB"
    )
    assert l_dense == 8200
    assert l_sprint == 4616
    assert sprint_ms < dense_ms - 15.0, (
        f"Expected SPRINT to save >15 ms @ 512^2 (CUDA events), got sprint={sprint_ms:.2f} vs dense={dense_ms:.2f} ms"
    )
    assert sprint_gib <= dense_gib + 0.5


@requires_cuda
def test_sprint_triton_gather_and_scatter_rows_exact_fwd_bwd_parity() -> None:
    """Verify Triton 128-bit row gather & scatter kernels match PyTorch bit-for-bit in fwd & bwd."""
    device = torch.device("cuda")
    torch.manual_seed(91)

    for dtype in (torch.float32, torch.bfloat16):
        B, T, Hp, Wp, D, R = 2, 4, 8, 8, 256, 8
        N = Hp * Wp
        K_t = N // 2
        # Build strictly unique sorted per-batch keep_idx_tail
        keep_idx = torch.stack(
            [
                torch.stack([torch.randperm(N, device=device)[:K_t].sort().values for _ in range(T - 1)])
                for _ in range(B)
            ]
        )
        rev_idx = build_sprint_rev_idx(keep_idx, N)

        # 1. Gather parity (R=8 and R=0)
        for r_cur in (R, 0):
            x0 = torch.randn((B, T, Hp, Wp, D), device=device, dtype=dtype)
            reg0 = torch.randn((B, r_cur, D), device=device, dtype=dtype) if r_cur > 0 else None

            x_tri = x0.detach().clone().requires_grad_(True)
            reg_tri = reg0.detach().clone().requires_grad_(True) if reg0 is not None else None
            y_tri = gather_sprint_tokens(x_tri, reg_tri, keep_idx)

            x_ref = x0.detach().clone().requires_grad_(True)
            reg_ref = reg0.detach().clone().requires_grad_(True) if reg0 is not None else None
            x_t0 = x_ref[:, 0].reshape(B, N, D)
            idx_e = keep_idx.unsqueeze(-1).expand(B, T - 1, K_t, D)
            x_tl = x_ref[:, 1:].reshape(B, T - 1, N, D).gather(2, idx_e).reshape(B, (T - 1) * K_t, D)
            y_ref = torch.cat([reg_ref, x_t0, x_tl], dim=1) if reg_ref is not None else torch.cat([x_t0, x_tl], dim=1)

            torch.testing.assert_close(y_tri, y_ref, rtol=0.0, atol=0.0)
            dy = torch.randn_like(y_ref)
            y_tri.backward(dy)
            y_ref.backward(dy)
            torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=0.0, atol=0.0)
            if reg_tri is not None and reg_ref is not None:
                torch.testing.assert_close(reg_tri.grad, reg_ref.grad, rtol=0.0, atol=0.0)

        # 2. Scatter parity (use_mask_token=True & False, including strided x_sub[:, R:] input!)
        for use_mask in (True, False):
            fusion = SprintDenseResidualFusion(D).to(device)
            with torch.no_grad():
                fusion.mask_token.normal_(std=0.2)
            fusion_ref = copy.deepcopy(fusion)

            x_cat0 = torch.randn((B, R + N + (T - 1) * K_t, D), device=device, dtype=dtype)
            x_base0 = torch.randn((B, T, Hp, Wp, D), device=device, dtype=dtype)

            xc_tri = x_cat0.detach().clone().requires_grad_(True)
            xb_tri = x_base0.detach().clone().requires_grad_(True)
            out_tri = fusion.scatter_sparse_to_dense(
                xc_tri[:, R:], xb_tri, keep_idx, rev_idx_tail=rev_idx, use_mask_token=use_mask
            )

            xc_ref = x_cat0.detach().clone().requires_grad_(True)
            xb_ref = x_base0.detach().clone().requires_grad_(True)
            sp_ref = xc_ref[:, R:]
            base_tail = xb_ref[:, 1:].reshape(B, T - 1, N, D)
            if use_mask:
                base_tail = (base_tail.float() + fusion_ref.mask_token.float()).to(dtype=dtype)
            idx_e = keep_idx.unsqueeze(-1).expand(B, T - 1, K_t, D)
            dt_ref = base_tail.scatter(2, idx_e, sp_ref[:, N:].view(B, T - 1, K_t, D)).view(B, T - 1, Hp, Wp, D)
            out_ref = torch.cat([sp_ref[:, :N].view(B, 1, Hp, Wp, D), dt_ref], dim=1)

            torch.testing.assert_close(out_tri, out_ref, rtol=0.0, atol=0.0)
            dout = torch.randn_like(out_ref)
            out_tri.backward(dout)
            out_ref.backward(dout)
            torch.testing.assert_close(xc_tri.grad, xc_ref.grad, rtol=0.0, atol=0.0)
            torch.testing.assert_close(xb_tri.grad, xb_ref.grad, rtol=0.0, atol=0.0)
            if use_mask:
                rt = 1e-4 if dtype == torch.float32 else 2e-2
                torch.testing.assert_close(
                    fusion.mask_token.grad.float(), fusion_ref.mask_token.grad.float(), rtol=rt, atol=rt
                )


# =============================================================================
# 8. Audit Regression Tests (`#68` Bug #1, #3, #4a, #4b)
# =============================================================================


@requires_cuda
def test_sprint_pointrend_and_asymkv_dwconv_ddp_regressions() -> None:
    """Regression tests for `#68` #1 (`PointRendHead` `frames_rgb` arg) and `#68` #4a (`AsymKV(dwconv)` DDP)."""
    device = torch.device("cuda")
    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=101)

    # 8a. PointRendHead (`use_pointrend=True`) fwd+bwd in both sparse & dense cooldown modes (`#68` #1)
    m_pr = build_vos_model(
        "debug_corrgdn2_v2",
        n_layers=8,
        layer_pattern=PATTERN_SPRINT_2H2G4A,
        t_len=4,
        img_size=128,
        grad_checkpoint=True,
        use_pointrend=True,
    ).to(device)
    patch_sprint_vos(m_pr, keep_ratio=0.5, salient_frac=0.875)
    assert getattr(m_pr, "pointrend_head", None) is not None

    for active in (True, False):
        set_sprint_active(m_pr, active)
        m_pr.train()
        m_pr.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m_pr(batch["frames"], batch["prompt_mask"], return_aux=True)
        assert out["mask_logits"].shape == (2, 4, 1, 128, 128)
        assert "point_logits" in out and "point_coords" in out
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + out["point_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()
        missing = [n for n, p in m_pr.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"PointRend active={active} DDP unused params: {missing}"
        for n, p in m_pr.pointrend_head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"PointRend bad grad on {n}"

    # 8b. AsymKV(pool_mode="dwconv") + SPRINT DDP zero-unused-param regression (`#68` #4a)
    m_asym = _build_debug_sprint_model(device, pattern=PATTERN_SPRINT_2H2G4A, t_len=4, img_size=128)
    n_asym = patch_asymkv_fa3d(m_asym, pool_mode="dwconv")
    assert n_asym == 4
    patch_sprint_vos(m_asym, keep_ratio=0.5, salient_frac=0.875)
    m_asym.train()
    m_asym.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_a = m_asym(batch["frames"], batch["prompt_mask"], return_aux=True)
    assert m_asym._last_sprint_info["sparse_active"] is True
    loss_a = (
        out_a["mask_logits"].float().square().mean()
        + out_a["occ_logits"].float().square().mean()
        + sum(a.float().square().mean() for a in out_a["aux_mask_logits"])
    )
    loss_a.backward()
    missing_a = [n for n, p in m_asym.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_a, f"AsymKV(dwconv)+SPRINT DDP unused params: {missing_a}"


@requires_cuda
def test_sprint_mixed_dtype_gather_scatter_and_gdn2_partial_none_bwd_regressions() -> None:
    """Regression tests for `#68` #3 (mixed-dtype Triton gather/scatter bwd) & `#68` #4b (partial-None GDN2 bwd)."""
    device = torch.device("cuda")
    torch.manual_seed(109)

    B, T, Hp, Wp, D, R = 2, 4, 8, 8, 128, 8
    N = Hp * Wp
    K_t = N // 2
    keep_idx = torch.stack(
        [
            torch.stack([torch.randperm(N, device=device)[:K_t].sort().values for _ in range(T - 1)])
            for _ in range(B)
        ]
    )
    rev_idx = build_sprint_rev_idx(keep_idx, N)

    # 8c. Mixed-dtype gather backward: (x_fp32, regs_bf16) and (x_bf16, regs_fp32) (`#68` #3)
    for x_dt, reg_dt in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float16, torch.float32)):
        x0 = torch.randn((B, T, Hp, Wp, D), device=device, dtype=x_dt)
        reg0 = torch.randn((B, R, D), device=device, dtype=reg_dt)
        x_tri = x0.detach().clone().requires_grad_(True)
        r_tri = reg0.detach().clone().requires_grad_(True)
        y_tri = gather_sprint_tokens(x_tri, r_tri, keep_idx)
        assert y_tri.dtype == x_dt

        x_ref = x0.detach().clone().requires_grad_(True)
        r_ref = reg0.detach().clone().requires_grad_(True)
        idx_e = keep_idx.unsqueeze(-1).expand(B, T - 1, K_t, D)
        y_ref = torch.cat(
            [
                r_ref.to(dtype=x_dt),
                x_ref[:, 0].reshape(B, N, D),
                x_ref[:, 1:].reshape(B, T - 1, N, D).gather(2, idx_e).reshape(B, (T - 1) * K_t, D),
            ],
            dim=1,
        )
        torch.testing.assert_close(y_tri, y_ref, rtol=0.0, atol=0.0)
        dy = torch.randn_like(y_ref)
        y_tri.backward(dy)
        y_ref.backward(dy)
        assert x_tri.grad.dtype == x_dt and r_tri.grad.dtype == reg_dt
        torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(r_tri.grad, r_ref.grad, rtol=0.0, atol=0.0)

    # 8d. Mixed-dtype scatter backward: (x_sub_bf16, x_base_fp32, mask_fp32) & (x_sub_fp32, x_base_bf16) (`#68` #3)
    for sub_dt, base_dt in ((torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16), (torch.float16, torch.float32)):
        fusion = SprintDenseResidualFusion(D).to(device)
        with torch.no_grad():
            fusion.mask_token.normal_(std=0.2)
        fusion_ref = copy.deepcopy(fusion)

        xc0 = torch.randn((B, R + N + (T - 1) * K_t, D), device=device, dtype=sub_dt)
        xb0 = torch.randn((B, T, Hp, Wp, D), device=device, dtype=base_dt)
        xc_tri = xc0.detach().clone().requires_grad_(True)
        xb_tri = xb0.detach().clone().requires_grad_(True)
        out_tri = fusion.scatter_sparse_to_dense(
            xc_tri[:, R:], xb_tri, keep_idx, rev_idx_tail=rev_idx, use_mask_token=True
        )
        assert out_tri.dtype == sub_dt

        xc_ref = xc0.detach().clone().requires_grad_(True)
        xb_ref = xb0.detach().clone().requires_grad_(True)
        sp_ref = xc_ref[:, R:]
        base_tail = (xb_ref[:, 1:].reshape(B, T - 1, N, D).to(dtype=sub_dt).float() + fusion_ref.mask_token.float()).to(
            dtype=sub_dt
        )
        idx_e = keep_idx.unsqueeze(-1).expand(B, T - 1, K_t, D)
        dt_ref = base_tail.scatter(2, idx_e, sp_ref[:, N:].view(B, T - 1, K_t, D)).view(B, T - 1, Hp, Wp, D)
        out_ref = torch.cat([sp_ref[:, :N].view(B, 1, Hp, Wp, D), dt_ref], dim=1)
        torch.testing.assert_close(out_tri, out_ref, rtol=0.0, atol=0.0)

        dout = torch.randn_like(out_ref)
        out_tri.backward(dout)
        out_ref.backward(dout)
        assert xc_tri.grad.dtype == sub_dt
        assert xb_tri.grad.dtype == base_dt
        assert fusion.mask_token.grad.dtype == fusion.mask_token.dtype
        torch.testing.assert_close(xc_tri.grad, xc_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(xb_tri.grad, xb_ref.grad, rtol=0.0, atol=0.0)
        rt = 1e-4 if sub_dt == torch.float32 else 2e-2
        torch.testing.assert_close(
            fusion.mask_token.grad.float(), fusion_ref.mask_token.grad.float(), rtol=rt, atol=rt
        )

    # 8e. `_sprint_gdn2_batched_qkv_prep_fwd_op` partial-None upstream grad regression (`#68` #4b)
    H_g, D_g, T_g, N_g = 4, 32, 3, 16
    q_in = torch.randn((B, T_g * N_g, H_g, D_g), device=device, dtype=torch.bfloat16)
    k_in = torch.randn((B, T_g * N_g, H_g, D_g), device=device, dtype=torch.bfloat16)
    v_in = torch.randn((B, T_g * N_g, H_g, D_g), device=device, dtype=torch.bfloat16)
    spi_in = torch.rand((B, T_g, N_g, H_g), device=device, dtype=torch.float32) * 0.5 + 0.5
    ang = torch.randn((B, T_g * N_g, D_g // 2), device=device, dtype=torch.float32)
    cos_g, sin_g = ang.cos().contiguous(), ang.sin().contiguous()

    for out_idx in (0, 1, 2):
        q_t = q_in.detach().clone().requires_grad_(True)
        k_t = k_in.detach().clone().requires_grad_(True)
        v_t = v_in.detach().clone().requires_grad_(True)
        s_t = spi_in.detach().clone().requires_grad_(True)
        outs = _sprint_gdn2_batched_qkv_prep_fwd_op(q_t, k_t, v_t, s_t, cos_g, sin_g, T_g, N_g, True)
        outs[out_idx].float().sum().backward()
        assert q_t.grad is not None and torch.isfinite(q_t.grad).all()
        assert k_t.grad is not None and torch.isfinite(k_t.grad).all()
        assert v_t.grad is not None and torch.isfinite(v_t.grad).all()
        assert s_t.grad is not None and torch.isfinite(s_t.grad).all()
        if out_idx == 0:
            assert q_t.grad.abs().max().item() > 0.0
            assert k_t.grad.abs().max().item() == 0.0 and v_t.grad.abs().max().item() == 0.0
        elif out_idx == 1:
            assert k_t.grad.abs().max().item() > 0.0 and s_t.grad.abs().max().item() > 0.0
            assert q_t.grad.abs().max().item() == 0.0 and v_t.grad.abs().max().item() == 0.0
        else:
            assert v_t.grad.abs().max().item() > 0.0 and s_t.grad.abs().max().item() > 0.0
            assert q_t.grad.abs().max().item() == 0.0 and k_t.grad.abs().max().item() == 0.0


