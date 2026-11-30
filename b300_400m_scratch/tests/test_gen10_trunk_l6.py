"""Gen 10 Lane 4 (`#901`) Verification Suite:
  1. `A4.3` SIREN-3 + Gaussian Mask Fwd/Bwd `466 -> 0` register spills, `SMEM <= 48 KiB`,
     exact FP32/BF16 parity, `0.0` bitwise determinism, and `torch.compile(fullgraph=True)`.
  2. `AsymKV-v2` `build_asym_kv_topk(..., return_topk_idx=True)` + `build_v0_asym_topk`
     (`parent_gather` / `exact_gather` / `off`) restoring ResFormer `v0_resid` across
     deep `AsymKV-TopK` blocks (`S15b` cuDNN FP8 SDPA + BF16 + `grad_checkpoint` + `eval`).
  3. Extended `S15b` cuDNN FP8 SDPA whitelists for `512^2`/`640^2` × `T=8/16` × `TopK64/96`.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from second_opt.vos.attention_3d import (
    STATIC_FP8_SDPA_ASYM_KV_LS,
    STATIC_FP8_SDPA_TRAIN_LS,
    FlashAttention3D,
    _v0_asym_topk_inv_map_kernel,
    _v0_asym_topk_parent_bwd_kernel,
    _v0_asym_topk_parent_fwd_kernel,
    enable_cudnn_fp8_sdpa,
    is_cudnn_fp8_sdpa_available,
    reset_s15_amax_rings,
    set_fp8_sdpa_enabled,
)
from second_opt.vos.fp8_linear import convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _fused_siren3_gauss_mask_bhl_bwd_kernel,
    _fused_siren3_gauss_mask_bhl_fwd_kernel,
    _fused_siren3_reduce_10_grads_kernel,
    _hyena_siren3_gauss_mask_bhl_fwd_op,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(1, -1)
    bf = b.detach().float().reshape(1, -1)
    return float(F.cosine_similarity(af, bf).item())


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


def _require_fp8_sdpa() -> torch.device:
    dev = _require_cuda()
    if not is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("Blackwell cuDNN >= 9.25 FP8 SDPA required")
    return dev


def _inspect_triton_cache(jit_fn) -> list[tuple[int, int, int]]:
    """Return list of `(n_spills, n_regs, shared_bytes)` across all compiled entries in `device_caches`."""
    out: list[tuple[int, int, int]] = []
    caches = getattr(jit_fn, "device_caches", {})
    for _dev_id, entry in caches.items():
        cd = entry[0] if isinstance(entry, tuple) else entry
        for _key, ck in cd.items():
            sp = int(getattr(ck, "n_spills", 0) or 0)
            nr = int(getattr(ck, "n_regs", 0) or 0)
            sh = int(getattr(getattr(ck, "metadata", None), "shared", 0) or 0)
            out.append((sp, nr, sh))
    return out


# =============================================================================
# 1. A4.3 SIREN-3 Zero-Spill & Low-SMEM Backward Verification
# =============================================================================


@pytest.mark.parametrize("hw,c_k", [(32, 128), (40, 128), (48, 128), (64, 128), (32, 48)])
def test_hyena_a43_siren3_zero_spills_smem_parity_and_determinism(hw: int, c_k: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(1043 + hw + c_k)
    d_model = 2048 if (2048 % c_k == 0) else c_k * 8
    hy = HyenaND3D(
        d_model=d_model,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=c_k,
        film_mode="none",
        backend="triton",
    ).to(dev)
    kg = hy.kernel_gen
    ct, ch, cw = kg.slice_coords((1, hw, hw))

    # Run fused A4.3 fwd + bwd
    out_fused = hy._run_fused_siren3_mask_bhl((1, hw, hw), out_is_bf16=False)
    dout = torch.randn_like(out_fused)
    out_fused.backward(dout)
    fused_grads = {n: p.grad.detach().clone() for n, p in hy.named_parameters() if p.grad is not None}
    assert len(fused_grads) >= 10
    for n, p in hy.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"DDP stride mismatch on {n}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"

    # Compare vs exact unfused PyTorch FP32 reference
    hy.zero_grad(set_to_none=True)
    kern_blh, coords = kg((1, hw, hw), conditioning=None, use_triton=False)
    out_ref = hy.mask.apply_and_to_bhl(kern_blh, coords, use_triton=False)
    out_ref.backward(dout)
    ref_grads = {n: p.grad.detach().clone() for n, p in hy.named_parameters() if p.grad is not None}

    assert (out_fused - out_ref).abs().max().item() < 1e-4
    assert set(fused_grads.keys()) == set(ref_grads.keys())
    for n in fused_grads:
        cs = _cos_sim(fused_grads[n], ref_grads[n])
        assert cs > 0.99999, f"hw={hw} c_k={c_k} grad cos_sim mismatch on {n}: {cs:.7f}"

    # Bitwise determinism (`0.0` diff across independent launches)
    hy.zero_grad(set_to_none=True)
    out_det = hy._run_fused_siren3_mask_bhl((1, hw, hw), out_is_bf16=False)
    out_det.backward(dout)
    assert torch.equal(out_fused, out_det)
    for n, g in fused_grads.items():
        assert torch.equal(g, dict(hy.named_parameters())[n].grad), f"Non-deterministic grad on {n}"

    # Strict hardware spill & SMEM audit via Triton `device_caches`
    for kname, kfn in (
        ("siren3_fwd", _fused_siren3_gauss_mask_bhl_fwd_kernel),
        ("siren3_bwd", _fused_siren3_gauss_mask_bhl_bwd_kernel),
        ("siren3_red", _fused_siren3_reduce_10_grads_kernel),
    ):
        entries = _inspect_triton_cache(kfn)
        assert entries, f"Expected compiled Triton cache entries for {kname}"
        for sp, _nr, sh in entries:
            assert sp == 0, f"{kname} spilled {sp} registers (must be 0)!"
            assert sh <= 49152, f"{kname} shared memory {sh}B > 48 KiB (49152B)!"

    # Also verify BF16 output + fullgraph torch.compile
    if hw == 40 and c_k == 128:
        @torch.compile(fullgraph=True)
        def _compiled_fwd():
            return _hyena_siren3_gauss_mask_bhl_fwd_op(
                ct, ch, cw,
                kg.pos_linear.weight, kg.pos_linear.bias, kg._clamped_omega_scale(),
                kg.hidden_linears[0].weight, kg.hidden_linears[0].bias,
                kg.hidden_linears[1].weight, kg.hidden_linears[1].bias,
                kg.out_linear.weight, kg.out_linear.bias,
                hy.mask._clamped_std(),
                float(kg.omega_const_val),
                True,
            )

        hy.zero_grad(set_to_none=True)
        oc = _compiled_fwd()
        assert oc.dtype == torch.bfloat16
        oc.backward(dout.to(torch.bfloat16))
        assert torch.isfinite(oc).all()
        assert all(torch.isfinite(p.grad).all() for p in hy.parameters() if p.grad is not None)


def test_hyena_a43_siren3_directional_fd_check() -> None:
    """Verify exact analytical directional derivative across all 10 SIREN3+Mask parameters."""
    dev = _require_cuda()
    torch.manual_seed(777)
    hy = HyenaND3D(
        d_model=512,
        l_cache=(1, 8, 8),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=32,
        film_mode="none",
        backend="triton",
    ).to(dev)
    hy.zero_grad(set_to_none=True)
    out = hy._run_fused_siren3_mask_bhl((1, 8, 8), out_is_bf16=False)
    dout = torch.randn_like(out)
    out.backward(dout)

    params = [p for p in hy.parameters() if p.grad is not None]
    assert len(params) >= 10
    dirs = [torch.randn_like(p) for p in params]
    # Normalize step direction so O(omega^3 * eps^2) SIREN-3 FD truncation stays tiny
    d_norm = sum(d.float().square().sum().item() for d in dirs) ** 0.5
    dirs = [d / max(d_norm, 1e-12) for d in dirs]
    analytic = sum((p.grad.float() * d.float()).sum().item() for p, d in zip(params, dirs))

    # Central FD with unit-normalized direction (`~5e-5` per-param step: negligible O(omega^3 eps^2)
    # and negligible FP32 subtraction cancellation; tolerance matches exact TF32 `tl.dot` ~2e-3 floor)
    eps = 5e-3
    with torch.no_grad():
        for p, d in zip(params, dirs):
            p.add_(d, alpha=eps)
        lp = (hy._run_fused_siren3_mask_bhl((1, 8, 8), out_is_bf16=False).double() * dout.double()).sum().item()
        for p, d in zip(params, dirs):
            p.add_(d, alpha=-2.0 * eps)
        lm = (hy._run_fused_siren3_mask_bhl((1, 8, 8), out_is_bf16=False).double() * dout.double()).sum().item()
        for p, d in zip(params, dirs):
            p.add_(d, alpha=eps)
    fd = (lp - lm) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-6)
    assert rel_err < 5e-3, f"Directional FD mismatch: analytic={analytic:.6f} fd={fd:.6f} rel_err={rel_err:.3e}"


# =============================================================================
# 2. AsymKV-v2 `parent_gather` `v0_resid` & `S15b` FP8 SDPA Whitelist Suite
# =============================================================================


def test_asym_kv_v2_whitelists_all_512_640_t8_t16_shapes() -> None:
    expected_q = {8200, 12808, 16392, 25608}
    expected_kv = {3272, 4408, 4856, 4872, 5080, 5832, 7608, 8568, 9048}
    assert expected_q.issubset(STATIC_FP8_SDPA_TRAIN_LS)
    assert expected_kv.issubset(STATIC_FP8_SDPA_ASYM_KV_LS)

    dev = _require_fp8_sdpa()
    fa = FlashAttention3D(
        1024,
        n_heads=8,
        head_dim=128,
        rope_mode="2d_spatial",
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_topk_k=64,
        asym_kv_v0_resid_mode="parent_gather",
        default_grid_thw=(8, 32, 32),
    ).to(dev)
    convert_to_fp8_linear(fa, recipe="mxfp8")
    assert enable_cudnn_fp8_sdpa(fa, True) == 1

    # Verify `_can_use_s15` passes WITH aligned `v0_resid` on all Gen 10 shapes!
    for lq, lkv in [
        (8200, 3272),    # 512^2 T=8 TopK64
        (12808, 4856),   # 640^2 T=8 TopK64
        (12808, 5080),   # 640^2 T=8 TopK96
        (16392, 5832),   # 512^2 T=16 TopK64
        (25608, 8568),   # 640^2 T=16 TopK64
        (25608, 9048),   # 640^2 T=16 TopK96
    ]:
        q = torch.empty((1, lq, 8, 128), device=dev, dtype=torch.bfloat16)
        k = torch.empty((1, lkv, 8, 128), device=dev, dtype=torch.bfloat16)
        v = torch.empty((1, lkv, 8, 128), device=dev, dtype=torch.bfloat16)
        v0 = torch.empty((1, lkv, 8, 128), device=dev, dtype=torch.bfloat16)
        assert fa._can_use_s15(q, k, v, v0_resid=v0, attn_mask=None, is_causal=False), (
            f"_can_use_s15 failed for (L_q={lq}, L_kv={lkv}) with v0_resid!"
        )


@pytest.mark.parametrize("T,H,W,R,k_req", [(8, 32, 32, 8, 64), (8, 40, 40, 8, 96), (4, 25, 33, 4, 32)])
def test_build_asym_kv_topk_and_v0_parent_gather_exact(T: int, H: int, W: int, R: int, k_req: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(2026 + H + W)
    B, NH, D = 2, 4, 64
    C = NH * D
    s = 2
    HW = H * W
    hp_s, wp_s = (H + s - 1) // s, (W + s - 1) // s
    L_full = R + T * HW
    L_pool = R + HW + (T - 1) * hp_s * wp_s
    L_topk = L_pool + (T - 1) * k_req

    fa = FlashAttention3D(
        C, n_heads=NH, head_dim=D, rope_mode="2d_spatial",
        asym_kv_pool=True, asym_kv_stride=s, asym_kv_topk_k=k_req,
        default_grid_thw=(T, H, W),
    ).to(dev)
    x = torch.randn((B, L_full, C), device=dev, dtype=torch.bfloat16)
    sal = torch.randn((B, T, H, W), device=dev, dtype=torch.float32)

    # Backward-compatible 2-tuple default
    x_kv2, kv_cs2 = fa.build_asym_kv_topk(x, sal, B, (T, H, W), R)
    # New 3-tuple with topk_idx
    x_kv3, kv_cs3, topk_idx = fa.build_asym_kv_topk(x, sal, B, (T, H, W), R, return_topk_idx=True)
    assert torch.equal(x_kv2, x_kv3)
    assert kv_cs2 is not None and kv_cs3 is not None
    assert torch.equal(kv_cs2[0], kv_cs3[0]) and torch.equal(kv_cs2[1], kv_cs3[1])
    assert topk_idx is not None and topk_idx.shape == (B, T - 1, k_req)
    assert int(topk_idx.min().item()) >= 0 and int(topk_idx.max().item()) < HW

    # Case 1: Block-2 pooled v0_pool [B, L_pool, NH, D] -> parent_gather
    v0_pool = torch.randn((B, L_pool, NH, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0_aligned = fa.build_v0_asym_topk(v0_pool, topk_idx, B, (T, H, W), R, stride=s, mode="parent_gather")
    assert v0_aligned is not None and v0_aligned.shape == (B, L_topk, NH, D)
    assert torch.equal(v0_aligned[:, :L_pool], v0_pool)

    # Element-by-element reference check for parent mapping
    for b in range(B):
        for tp in range(T - 1):
            for j in (0, k_req // 2, k_req - 1):
                idx = int(topk_idx[b, tp, j].item())
                hy, hx = idx // W, idx % W
                p_idx = R + HW + tp * hp_s * wp_s + (hy // s) * wp_s + (hx // s)
                out_pos = L_pool + tp * k_req + j
                assert torch.equal(v0_aligned[b, out_pos], v0_pool[b, p_idx])

    # Verify exact gradient flow back to v0_pool vs FP32 scatter_add reference + 0.0 determinism + 0 spills
    g_out = torch.randn_like(v0_aligned)
    v0_aligned.backward(g_out)
    assert v0_pool.grad is not None and torch.isfinite(v0_pool.grad).all()
    assert v0_pool.grad.stride() == v0_pool.stride()
    # Exact FP32 reference scatter_add check
    ref_grad = g_out[:, :L_pool].float().clone()
    h_tok = topk_idx // W
    w_tok = topk_idx % W
    t_base = (torch.arange(T - 1, device=dev, dtype=torch.long) * (hp_s * wp_s)).view(1, T - 1, 1)
    p_idx_all = (R + HW + t_base + (h_tok // s) * wp_s + (w_tok // s)).reshape(B, (T - 1) * k_req)
    ref_grad.scatter_add_(1, p_idx_all[:, :, None, None].expand(-1, -1, NH, D), g_out[:, L_pool:].float())
    assert torch.equal(v0_pool.grad, ref_grad.to(dtype=v0_pool.dtype))
    # Bitwise determinism
    g_saved = v0_pool.grad.detach().clone()
    v0_pool.grad = None
    v0_aligned2 = fa.build_v0_asym_topk(v0_pool, topk_idx, B, (T, H, W), R, stride=s, mode="parent_gather")
    assert torch.equal(v0_aligned, v0_aligned2)
    v0_aligned2.backward(g_out)
    assert torch.equal(g_saved, v0_pool.grad)
    # Zero spills & <= 48 KiB SMEM on all 3 new Triton kernels
    for kname, kfn in (
        ("v0_parent_fwd", _v0_asym_topk_parent_fwd_kernel),
        ("v0_inv_map", _v0_asym_topk_inv_map_kernel),
        ("v0_parent_bwd", _v0_asym_topk_parent_bwd_kernel),
    ):
        entries = _inspect_triton_cache(kfn)
        assert entries, f"Expected compiled cache for {kname}"
        for sp, _nr, sh in entries:
            assert sp == 0, f"{kname} spilled {sp} regs!"
            assert sh <= 49152, f"{kname} shared {sh}B > 48 KiB!"
    # Prefix + t=0 tokens get unperturbed gradient, pooled tokens get grad + scatter_add from topk children
    assert torch.equal(v0_pool.grad[:, : R + HW], g_out[:, : R + HW])
    assert not torch.equal(v0_pool.grad[:, R + HW :], g_out[:, R + HW : L_pool])

    # Case 2: Full-res v0_full -> exact_gather vs parent_gather
    v0_full = torch.randn((B, L_full, NH, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0_ex = fa.build_v0_asym_topk(v0_full, topk_idx, B, (T, H, W), R, stride=s, mode="exact_gather")
    assert v0_ex is not None and v0_ex.shape == (B, L_topk, NH, D)
    for b in range(B):
        idx0 = int(topk_idx[b, 0, 0].item())
        assert torch.equal(v0_ex[b, L_pool], v0_full[b, R + HW + idx0])
    v0_ex.sum().backward()
    assert v0_full.grad is not None and torch.isfinite(v0_full.grad).all()

    # Case 3: Already-aligned L_topk passthrough + mode="off" -> None
    assert fa.build_v0_asym_topk(v0_aligned.detach(), topk_idx, B, (T, H, W), R, stride=s) is not None
    assert fa.build_v0_asym_topk(v0_pool.detach(), topk_idx, B, (T, H, W), R, stride=s, mode="off") is None


@pytest.mark.parametrize(
    "T,hw,topk_k,exp_lkv",
    [
        (8, 32, 64, 3272),    # 512^2 T=8 TopK64
        (8, 40, 64, 4856),    # 640^2 T=8 TopK64
        (8, 40, 96, 5080),    # 640^2 T=8 TopK96
        (16, 32, 64, 5832),   # 512^2 T=16 TopK64
    ],
)
def test_asym_kv_v2_two_block_v0_resid_s15_fp8_sdpa_e2e(T: int, hw: int, topk_k: int, exp_lkv: int) -> None:
    """End-to-end Block-2 (pooled v0) -> Block-6 (AsymKV-TopK + parent_gather v0_resid + S15 FP8 SDPA)."""
    dev = _require_fp8_sdpa()
    torch.manual_seed(404 + T + hw + topk_k)
    B, R, NH, D = 1, 8, 8, 128
    C = NH * D
    Lq = R + T * hw * hw
    Lpool = R + hw * hw + (T - 1) * (hw // 2) * (hw // 2)

    # Block 2: produces pooled v0 [B, L_pool, NH, D]
    fa_blk2 = FlashAttention3D(
        C, n_heads=NH, head_dim=D, rope_mode="2d_spatial",
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_topk_k=0,
        default_grid_thw=(T, hw, hw),
    ).to(dev)
    # Block 6: consumes Block-2 pooled v0 with AsymKV-TopK + parent_gather v0_resid
    fa_blk6 = FlashAttention3D(
        C, n_heads=NH, head_dim=D, rope_mode="2d_spatial",
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_topk_k=topk_k,
        asym_kv_v0_resid_mode="parent_gather",
        default_grid_thw=(T, hw, hw),
    ).to(dev)
    convert_to_fp8_linear(fa_blk2, recipe="mxfp8")
    convert_to_fp8_linear(fa_blk6, recipe="mxfp8")
    assert enable_cudnn_fp8_sdpa(fa_blk2, True, allow_asym_t8=True) == 1
    assert enable_cudnn_fp8_sdpa(fa_blk6, True, allow_asym_t8=True) == 1

    x = torch.randn((B, Lq, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_lam = torch.full((NH,), -1.2, device=dev, dtype=torch.float32, requires_grad=True)
    sal = torch.randn((B, T, hw, hw), device=dev, dtype=torch.float32)
    dy = torch.randn((B, Lq, C), device=dev, dtype=torch.bfloat16)

    # Step 0 (seed) + Step 1 (steady-state 1-pass delayed amax S15 FP8 SDPA)
    for _ in range(2):
        x.grad = v_lam.grad = None
        fa_blk2.zero_grad(set_to_none=True)
        fa_blk6.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h2, (_k0, v0_pool) = fa_blk2(x, grid_thw=(T, hw, hw), n_prefix_tokens=R, return_kv=True)
            assert v0_pool.shape == (B, Lpool, NH, D)
            y_s15, (k6, v6) = fa_blk6(
                h2, grid_thw=(T, hw, hw), n_prefix_tokens=R,
                v0_resid=v0_pool, v_resid_lambda=v_lam, salience_map=sal, return_kv=True,
            )
            assert k6.shape == (B, exp_lkv, NH, D) and v6.shape == (B, exp_lkv, NH, D)
        y_s15.backward(dy)
        assert torch.isfinite(y_s15).all()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert v_lam.grad is not None and torch.isfinite(v_lam.grad).all()
        assert v_lam.grad.abs().sum().item() > 0.0, "v_resid_lambda must receive non-zero gradient!"
        assert hasattr(fa_blk6, "_s15_fp8_sdpa_amax_ring"), "S15 FP8 SDPA must activate on AsymKV-TopK + v0_resid!"

    s15_y = y_s15.detach().clone()
    s15_dx = x.grad.detach().clone()
    s15_dvl = v_lam.grad.detach().clone()

    # Verify grad_checkpoint(use_reentrant=False) safety on Block 6 with v0_resid
    if T == 8 and hw == 32:
        reset_s15_amax_rings(fa_blk6)
        xc = x.detach().clone().requires_grad_(True)
        vlc = v_lam.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h2c, (_, v0c) = fa_blk2(xc, grid_thw=(T, hw, hw), n_prefix_tokens=R, return_kv=True)
            yc = checkpoint(
                lambda a, b, c: fa_blk6(
                    a, grid_thw=(T, hw, hw), n_prefix_tokens=R,
                    v0_resid=b, v_resid_lambda=c, salience_map=sal,
                ),
                h2c, v0c, vlc,
                use_reentrant=False,
            )
        yc.backward(dy)
        assert torch.isfinite(yc).all() and torch.isfinite(xc.grad).all() and torch.isfinite(vlc.grad).all()

    # Compare S15 FP8 SDPA vs BF16 fallback (simulating BF16 cooldown & eval)
    set_fp8_sdpa_enabled(fa_blk2, False)
    set_fp8_sdpa_enabled(fa_blk6, False)
    set_fp8_enabled(fa_blk2, False)
    set_fp8_enabled(fa_blk6, False)
    xb = x.detach().clone().requires_grad_(True)
    vlb = v_lam.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h2b, (_, v0b) = fa_blk2(xb, grid_thw=(T, hw, hw), n_prefix_tokens=R, return_kv=True)
        y_bf = fa_blk6(
            h2b, grid_thw=(T, hw, hw), n_prefix_tokens=R,
            v0_resid=v0b, v_resid_lambda=vlb, salience_map=sal,
        )
    y_bf.backward(dy)

    assert _cos_sim(s15_y, y_bf) > 0.994
    assert _cos_sim(s15_dx, xb.grad) > 0.98
    assert _cos_sim(s15_dvl, vlb.grad) > 0.98

    # Eval mode must also succeed cleanly with pooled v0_resid
    fa_blk2.eval()
    fa_blk6.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h2e, (_, v0e) = fa_blk2(x.detach(), grid_thw=(T, hw, hw), n_prefix_tokens=R, return_kv=True)
        y_ev = fa_blk6(
            h2e, grid_thw=(T, hw, hw), n_prefix_tokens=R,
            v0_resid=v0e, v_resid_lambda=v_lam.detach(), salience_map=sal,
        )
    assert torch.isfinite(y_ev).all() and _cos_sim(y_ev, y_bf) > 0.9999
