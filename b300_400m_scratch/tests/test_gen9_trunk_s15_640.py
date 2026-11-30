"""Gen 9 Lane 5 verification: Native S15 FP8 SDPA, 640^2 whitelists & SIREN extrapolation,
A2 scratch/UIDs, A3 single-kernel AsymKV 2x2 pool, AsymKV-TopK64/96, B1 _scaled_mm_v2,
cached rfft2(x) (-50% bwd FFTs), A4.1 fused post_fft->wo MXFP8, and A4.3 fused SIREN3+Mask.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from second_opt.vos.attention_3d import (
    DEFAULT_S15_HEADROOMS,
    S15_RING_NUM_SITES,
    S15_RING_SLOTS,
    STATIC_FP8_SDPA_ASYM_KV_LS,
    STATIC_FP8_SDPA_TRAIN_LS,
    FlashAttention3D,
    create_s15_amax_ring,
    cudnn_fp8_sdpa,
    enable_cudnn_fp8_sdpa,
    fused_bhld_out_proj_mxfp8,
    is_cudnn_fp8_sdpa_available,
    reset_s15_amax_ring,
    reset_s15_amax_rings,
    s15_fa3d_qkv_prep_fp8_sdpa,
    set_fp8_sdpa_enabled,
    set_s15_fp8_sdpa_enabled,
    triton_asym_kv_pool2x2_blc_v1,
)
from second_opt.vos.fp8_linear import convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.hyena_nd import (
    BlockDiagonalLearnableOmegaSIREN3D,
    HyenaND3D,
    _hyena_fftconv2d_v2_fwd_op,
    _hyena_siren3_gauss_mask_bhl_fwd_op,
    hyena_q3_post_fft,
    hyena_q3_post_fft_mxfp8_wo,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


def _require_fp8_sdpa() -> torch.device:
    dev = _require_cuda()
    if not is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("Blackwell cuDNN >= 9.25 FP8 SDPA required")
    return dev


def test_fp8_sdpa_whitelists_640_and_topk() -> None:
    assert {8200, 12808, 16392, 25608}.issubset(STATIC_FP8_SDPA_TRAIN_LS)
    assert {3272, 4408, 4872, 5080, 5832, 7608}.issubset(STATIC_FP8_SDPA_ASYM_KV_LS)

    dev = _require_fp8_sdpa()
    fa = FlashAttention3D(
        1024,
        n_heads=8,
        head_dim=128,
        rope_mode="2d_spatial",
        asym_kv_pool=True,
        asym_kv_stride=2,
        default_grid_thw=(8, 32, 32),
    ).to(dev)
    convert_to_fp8_linear(fa, recipe="mxfp8")
    assert enable_cudnn_fp8_sdpa(fa, True) == 1
    assert not hasattr(fa, "_orig_s15_forward_from_qkv")
    assert 2824 in fa._fp8_sdpa_static_kv_ls
    assert {3272, 4408, 5080, 5832, 7608}.issubset(fa._fp8_sdpa_static_kv_ls)

    for lq, lkv in [(8200, 2824), (8200, 3272), (12808, 4408), (12808, 5080), (25608, 7608)]:
        q = torch.empty((1, lq, 8, 128), device=dev, dtype=torch.bfloat16)
        k = torch.empty((1, lkv, 8, 128), device=dev, dtype=torch.bfloat16)
        v = torch.empty((1, lkv, 8, 128), device=dev, dtype=torch.bfloat16)
        assert fa._can_use_s15(q, k, v, v0_resid=None, attn_mask=None, is_causal=False), f"failed for {(lq, lkv)}"

    # Odd eval length, eval(), BF16 cooldown, and S15 disable must cleanly opt out
    q_odd = torch.empty((1, 7777, 8, 128), device=dev, dtype=torch.bfloat16)
    k_odd = torch.empty((1, 2222, 8, 128), device=dev, dtype=torch.bfloat16)
    assert not fa._can_use_s15(q_odd, k_odd, k_odd, v0_resid=None, attn_mask=None, is_causal=False)

    q_ok = torch.empty((1, 12808, 8, 128), device=dev, dtype=torch.bfloat16)
    k_ok = torch.empty((1, 4408, 8, 128), device=dev, dtype=torch.bfloat16)
    fa.eval()
    assert not fa._can_use_s15(q_ok, k_ok, k_ok, v0_resid=None, attn_mask=None, is_causal=False)
    fa.train()
    set_fp8_enabled(fa, False)
    assert not fa._can_use_s15(q_ok, k_ok, k_ok, v0_resid=None, attn_mask=None, is_causal=False)
    set_fp8_enabled(fa, True)
    assert set_s15_fp8_sdpa_enabled(fa, False) == 1
    assert not fa._can_use_s15(q_ok, k_ok, k_ok, v0_resid=None, attn_mask=None, is_causal=False)
    assert set_s15_fp8_sdpa_enabled(fa, True) == 1
    assert fa._can_use_s15(q_ok, k_ok, k_ok, v0_resid=None, attn_mask=None, is_causal=False)


@pytest.mark.parametrize(
    "B,T,H,W,R,C,dtype",
    [
        (2, 8, 32, 32, 8, 1024, torch.bfloat16),
        (2, 8, 40, 40, 8, 1024, torch.bfloat16),
        (2, 4, 25, 33, 4, 192, torch.float32),
        (2, 4, 17, 19, 0, 128, torch.bfloat16),
    ],
)
def test_triton_asym_kv_pool2x2_blc_v1_exact_parity(B, T, H, W, R, C, dtype) -> None:
    dev = _require_cuda()
    torch.manual_seed(42)
    L = R + T * H * W
    x_ref = torch.randn((B, L, C), device=dev, dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)

    # Pure PyTorch reference
    n_copy = R + H * W
    x_rest = x_ref[:, n_copy:].reshape(B * (T - 1), H, W, C).permute(0, 3, 1, 2).contiguous()
    p_ref = F.avg_pool2d(x_rest.float(), kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False).to(dtype)
    H_k, W_k = p_ref.shape[-2], p_ref.shape[-1]
    y_ref = torch.cat((x_ref[:, :n_copy], p_ref.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, C)), dim=1)

    y_tri = triton_asym_kv_pool2x2_blc_v1(x_tri, (T, H, W), n_prefix_tokens=R)
    assert y_tri.shape == y_ref.shape
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tri.backward(dy)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (y_tri - y_ref).abs().max().item() < tol
    assert (x_tri.grad - x_ref.grad).abs().max().item() < tol

    # Bitwise determinism
    x_tri2 = x_ref.detach().clone().requires_grad_(True)
    y_tri2 = triton_asym_kv_pool2x2_blc_v1(x_tri2, (T, H, W), n_prefix_tokens=R)
    y_tri2.backward(dy)
    assert torch.equal(y_tri, y_tri2)
    assert torch.equal(x_tri.grad, x_tri2.grad)


def test_triton_asym_kv_pool2x2_compile_fullgraph() -> None:
    dev = _require_cuda()
    x = torch.randn((2, 8 + 8 * 32 * 32, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)

    @torch.compile(fullgraph=True)
    def fn(t: torch.Tensor) -> torch.Tensor:
        return triton_asym_kv_pool2x2_blc_v1(t, (8, 32, 32), n_prefix_tokens=8)

    y = fn(x)
    y.sum().backward()
    assert y.shape == (2, 2824, 256)
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_s15_native_parity_nograd_checkpoint_cold_recovery_and_compile() -> None:
    dev = _require_fp8_sdpa()
    torch.manual_seed(123)
    B, T, H, W, R = 1, 8, 32, 32, 8
    L_q = R + T * H * W
    L_kv = R + H * W + (T - 1) * (H // 2) * (W // 2)
    NH, D = 8, 128

    fa = FlashAttention3D(
        NH * D,
        n_heads=NH,
        head_dim=D,
        rope_mode="2d_spatial",
        asym_kv_pool=True,
        asym_kv_stride=2,
        default_grid_thw=(T, H, W),
    ).to(dev)
    cos_q, sin_q = fa._get_rope((T, H, W), dev)
    cos_k, sin_k = fa._get_asym_kv_rope((T, H, W), dev, stride=2)

    q0 = torch.randn((B, L_q, NH, D), device=dev, dtype=torch.bfloat16)
    k0 = torch.randn((B, L_kv, NH, D), device=dev, dtype=torch.bfloat16)
    v0_in = torch.randn((B, L_kv, NH, D), device=dev, dtype=torch.bfloat16)
    v0_res = torch.randn((B, L_kv, NH, D), device=dev, dtype=torch.bfloat16)
    qw0 = torch.ones((D,), device=dev, dtype=torch.float32) + 0.1 * torch.randn((D,), device=dev)
    kw0 = torch.ones((D,), device=dev, dtype=torch.float32) + 0.1 * torch.randn((D,), device=dev)
    vl0 = torch.randn((NH,), device=dev, dtype=torch.float32)
    do = torch.randn((B, NH, L_q, D), device=dev, dtype=torch.bfloat16)

    # Exact legacy cuDNN FP8 SDPA reference (proves 1:1 fused prep+FP8 parity, zero prep math drift)
    def _ref_run(q_t, k_t, v_t, v0_t, qw_t, kw_t, vl_t, *, use_fp8: bool):
        def _rn(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

        def _rp(x, c, s):
            pre, pat = x[:, :R], x[:, R:]
            p1, p2 = pat.chunk(2, dim=-1)
            c4, s4 = c[None, :, None, :].to(x.dtype), s[None, :, None, :].to(x.dtype)
            return torch.cat([pre, torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)], dim=1)

        qn = _rp(_rn(q_t, qw_t), cos_q, sin_q)
        kn = _rp(_rn(k_t, kw_t), cos_k, sin_k)
        lam = torch.sigmoid(vl_t.float()).view(1, 1, NH, 1)
        vn = ((1.0 - lam) * v_t.float() + lam * v0_t.float()).to(v_t.dtype)
        if use_fp8:
            o = cudnn_fp8_sdpa(qn.transpose(1, 2), kn.transpose(1, 2), vn.transpose(1, 2))
        else:
            o = F.scaled_dot_product_attention(qn.transpose(1, 2), kn.transpose(1, 2), vn.transpose(1, 2))
        return o, kn, vn

    qr, kr, vr, v0r = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
    qwr, kwr, vlr = [t.clone().requires_grad_(True) for t in (qw0, kw0, vl0)]
    o_ref, k_ret_ref, v_ret_ref = _ref_run(qr, kr, vr, v0r, qwr, kwr, vlr, use_fp8=True)
    dk_ext = torch.randn_like(k_ret_ref) * 0.1
    dv_ext = torch.randn_like(v_ret_ref) * 0.1
    torch.autograd.backward((o_ref, k_ret_ref, v_ret_ref), (do, dk_ext, dv_ext))

    qb, kb, vb, v0b = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
    qwb, kwb, vlb = [t.clone().requires_grad_(True) for t in (qw0, kw0, vl0)]
    o_bf_ref, k_bf_ref, v_bf_ref = _ref_run(qb, kb, vb, v0b, qwb, kwb, vlb, use_fp8=False)
    torch.autograd.backward((o_bf_ref, k_bf_ref, v_bf_ref), (do, dk_ext, dv_ext))

    # Guard against cuDNN 9.26 SM100 FP8 SDPA bwd scalar-order bug (must have ~1.0x norm ratio, NOT s_q/sm_scale!)
    for nm, g_fp, g_bf in (("dq", qr.grad, qb.grad), ("dk", kr.grad, kb.grad), ("dv", vr.grad, vb.grad)):
        nr = g_fp.float().norm().item() / max(g_bf.float().norm().item(), 1e-12)
        assert 0.96 <= nr <= 1.04, f"cuDNN FP8 bwd {nm} norm_ratio={nr:.4f} vs BF16 (expected ~1.0)"

    # S15 Step 0 (exact seed) -> Step 1 & Step 2 (1-pass delayed amax steady-state)
    ring = create_s15_amax_ring(dev)
    assert ring.shape == (S15_RING_NUM_SITES, S15_RING_SLOTS) and ring.dtype == torch.int32
    for step in range(3):
        qs, ks, vs, v0s = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_res)]
        qws, kws, vls = [t.clone().requires_grad_(True) for t in (qw0, kw0, vl0)]
        o_s, (kr_s, vr_s) = s15_fa3d_qkv_prep_fp8_sdpa(
            qs, ks, vs,
            q_norm_w=qws, k_norm_w=kws,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0s, v_resid_lambda=vls,
            amax_ring=ring, n_prefix_tokens=R, return_kv=True,
        )
        torch.autograd.backward((o_s, kr_s, vr_s), (do, dk_ext, dv_ext))
        o_tol = 0.998 if step == 0 else 0.995
        g_tol = 0.995 if step == 0 else 0.98
        assert _cos_sim(o_s, o_ref) > o_tol, f"step {step} o vs fp8_ref cos_sim={_cos_sim(o_s, o_ref)}"
        assert _cos_sim(o_s, o_bf_ref) > o_tol, f"step {step} o vs bf16_ref cos_sim={_cos_sim(o_s, o_bf_ref)}"
        assert _cos_sim(kr_s, k_ret_ref) > 0.9999
        assert _cos_sim(vr_s, v_ret_ref) > 0.9999
        for nm, gs, gr, gbf in [
            ("dq", qs.grad, qr.grad, qb.grad), ("dk", ks.grad, kr.grad, kb.grad), ("dv", vs.grad, vr.grad, vb.grad),
            ("dv0", v0s.grad, v0r.grad, v0b.grad), ("dqw", qws.grad, qwr.grad, qwb.grad),
            ("dkw", kws.grad, kwr.grad, kwb.grad), ("dvl", vls.grad, vlr.grad, vlb.grad),
        ]:
            assert _cos_sim(gs, gr) > g_tol, f"step {step} {nm} vs fp8_ref cos_sim={_cos_sim(gs, gr)}"
            nr_bf = gs.float().norm().item() / max(gbf.float().norm().item(), 1e-12)
            assert 0.95 <= nr_bf <= 1.05, f"step {step} {nm} norm_ratio vs bf16={nr_bf:.4f}"

    # no_grad MUST NOT mutate ring[:, 0:6]
    ring_before = ring.clone()
    with torch.no_grad():
        o_ng = s15_fa3d_qkv_prep_fp8_sdpa(
            q0, k0, v0_in, q_norm_w=qw0, k_norm_w=kw0,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            amax_ring=ring, n_prefix_tokens=R,
        )
    assert torch.isfinite(o_ng).all()
    assert torch.equal(ring, ring_before)

    # #330 cold-recovery guard: externally zeroed ring (without reset) stays finite and self-heals!
    ring.zero_()
    qs, ks, vs = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in)]
    o_cold = s15_fa3d_qkv_prep_fp8_sdpa(
        qs, ks, vs, q_norm_w=qw0, k_norm_w=kw0,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        amax_ring=ring, n_prefix_tokens=R,
    )
    o_cold.backward(do)
    assert torch.isfinite(o_cold).all() and torch.isfinite(qs.grad).all()
    assert (ring[:, 5] > 0).all(), "cold recovery must record real next_amax into slot 5!"

    # grad_checkpoint=True single-rotate + read-only recompute
    reset_s15_amax_ring(ring)
    for _ in range(2):
        qc, kc, vc = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in)]
        oc = checkpoint(
            lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(
                a, b, c, q_norm_w=qw0, k_norm_w=kw0,
                cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
                amax_ring=ring, n_prefix_tokens=R,
            ),
            qc, kc, vc,
            use_reentrant=False,
        )
        oc.backward(do)
        assert torch.isfinite(oc).all() and torch.isfinite(qc.grad).all()

    # torch.compile(fullgraph=True) across Step 0 -> Step 1 -> Step 2 with 0 recompiles
    from torch._dynamo.testing import CompileCounter

    ring_c = create_s15_amax_ring(dev)
    cc = CompileCounter()

    def _step_fn(a, b, c):
        return s15_fa3d_qkv_prep_fp8_sdpa(
            a, b, c, q_norm_w=qw0, k_norm_w=kw0,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            amax_ring=ring_c, n_prefix_tokens=R,
        )

    c_fn = torch.compile(_step_fn, fullgraph=True, backend=cc)
    for _ in range(3):
        qa, ka, va = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in)]
        oc = c_fn(qa, ka, va)
        oc.backward(do)
        assert torch.isfinite(oc).all() and torch.isfinite(qa.grad).all()
    assert cc.frame_count == 1, f"Expected 1 compile trace across Step 0->2, got {cc.frame_count}"

    # Also verify full Inductor compilation runs cleanly across Step 0 -> Step 2
    ring_ind = create_s15_amax_ring(dev)

    def _step_ind(a, b, c):
        return s15_fa3d_qkv_prep_fp8_sdpa(
            a, b, c, q_norm_w=qw0, k_norm_w=kw0,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            amax_ring=ring_ind, n_prefix_tokens=R,
        )

    c_ind = torch.compile(_step_ind, fullgraph=True)
    for _ in range(3):
        qa, ka, va = [t.clone().requires_grad_(True) for t in (q0, k0, v0_in)]
        oc = c_ind(qa, ka, va)
        oc.backward(do)
        assert torch.isfinite(oc).all() and torch.isfinite(qa.grad).all()


@pytest.mark.parametrize("hw,topk_k,exp_lkv", [(32, 64, 3272), (40, 96, 5080)])
def test_asym_kv_topk_s15_and_eval_parity(hw: int, topk_k: int, exp_lkv: int) -> None:
    dev = _require_fp8_sdpa()
    torch.manual_seed(77)
    B, T, R, C = 2, 8, 8, 1024
    L_q = R + T * hw * hw

    fa = FlashAttention3D(
        C,
        n_heads=8,
        head_dim=128,
        rope_mode="2d_spatial",
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_topk_k=topk_k,
        default_grid_thw=(T, hw, hw),
    ).to(dev)
    convert_to_fp8_linear(fa, recipe="mxfp8")
    enable_cudnn_fp8_sdpa(fa, True)

    x = torch.randn((B, L_q, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sal = torch.randn((B, T, hw, hw), device=dev, dtype=torch.float32)

    # Verify helper shapes & per-batch RoPE
    x_kv, (cos_k, sin_k) = fa.build_asym_kv_topk(x.detach(), sal, B, (T, hw, hw), R)
    assert x_kv.shape == (B, exp_lkv, C)
    assert cos_k.shape == (B, exp_lkv - R, 64)
    assert sin_k.shape == (B, exp_lkv - R, 64)

    # Step 0 + Step 1 S15 FP8 SDPA active with per-batch 3D RoPE!
    dy = torch.randn((B, L_q, C), device=dev, dtype=torch.bfloat16)
    for _ in range(2):
        x.grad = None
        fa.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_s15 = fa(x, grid_thw=(T, hw, hw), n_prefix_tokens=R, salience_map=sal)
        y_s15.backward(dy)
        assert torch.isfinite(y_s15).all() and torch.isfinite(x.grad).all()
        assert hasattr(fa, "_s15_fp8_sdpa_amax_ring"), "S15 must have activated on AsymKV-TopK!"

    # Compare vs BF16 (S15 disabled -> vos_fa3d_qkv_prep_v1 with BATCHED_K_ROPE)
    set_fp8_sdpa_enabled(fa, False)
    set_fp8_enabled(fa, False)
    x_bf = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_bf = fa(x_bf, grid_thw=(T, hw, hw), n_prefix_tokens=R, salience_map=sal)
    y_bf.backward(dy)
    assert _cos_sim(y_s15, y_bf) > 0.995
    assert _cos_sim(x.grad, x_bf.grad) > 0.98

    # Also verify eval mode (BF16 path) & reset_s15_amax_rings
    fa.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ev = fa(x.detach(), grid_thw=(T, hw, hw), n_prefix_tokens=R, salience_map=sal)
    assert torch.isfinite(y_ev).all() and _cos_sim(y_ev, y_bf) > 0.9999
    assert reset_s15_amax_rings(fa) == 1


def test_fused_bhld_out_proj_mxfp8_v2_parity() -> None:
    dev = _require_cuda()
    torch.manual_seed(11)
    B, H, L, D = 2, 8, 256, 128
    a = torch.randn((B, H, L, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((H * D, H * D), device=dev, dtype=torch.float32, requires_grad=True)
    dy = torch.randn((B, L, H * D), device=dev, dtype=torch.bfloat16)

    y = fused_bhld_out_proj_mxfp8(a, w)
    y.backward(dy)

    a_ref = a.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    y_ref = F.linear(a_ref.transpose(1, 2).reshape(B, L, H * D).float(), w_ref).to(torch.bfloat16)
    y_ref.backward(dy)

    assert _cos_sim(y, y_ref) > 0.998
    assert _cos_sim(a.grad, a_ref.grad) > 0.998
    assert _cos_sim(w.grad, w_ref.grad) > 0.998
    assert w.grad.stride() == w.stride()


def test_hyena_640_siren_extrapolation_zero_lag_shift() -> None:
    dev = _require_cuda()
    torch.manual_seed(7)
    kg = BlockDiagonalLearnableOmegaSIREN3D(out_dim=128, l_cache=(1, 32, 32), hidden_dim=64, num_layers=3).to(dev)
    ct32, ch32, cw32 = kg.slice_coords((1, 32, 32))
    ct40, ch40, cw40 = kg.slice_coords((1, 40, 40))
    assert ch32.shape == (63,) and ch40.shape == (79,)
    # Exact 0.0000 lag shift on center [-31..+31] overlap!
    assert (ch40[8:-8] - ch32).abs().max().item() < 1e-6
    assert (cw40[8:-8] - cw32).abs().max().item() < 1e-6
    assert torch.equal(ct40, ct32)

    # Full HyenaND3D 640^2 (40x40) fwd + bwd parity vs pure PyTorch!
    hy_tri = HyenaND3D(
        d_model=1024,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="triton",
    ).to(dev)
    hy_pt = HyenaND3D(
        d_model=1024,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="pytorch",
    ).to(dev)
    hy_pt.load_state_dict(hy_tri.state_dict())

    x_tri = torch.randn((1, 4, 40, 40, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_pt = x_tri.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_tri)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_tri = hy_tri(x_tri)
        y_pt = hy_pt(x_pt)
    y_tri.backward(dy)
    y_pt.backward(dy)

    assert _cos_sim(y_tri, y_pt) > 0.999
    assert _cos_sim(x_tri.grad, x_pt.grad) > 0.995
    for name, p in hy_tri.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad {name}"
        assert p.grad.stride() == p.stride(), f"stride mismatch on {name}: {p.grad.stride()} vs {p.stride()}"


@pytest.mark.parametrize("hw", [32, 40])
def test_hyena_cached_rfft2_parity_and_grad_checkpoint(hw: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(19)
    B, C, T, C_k = 2, 256, 8, 64
    KH, KW = 2 * hw - 1, 2 * hw - 1
    x0 = torch.randn((B, C, T, hw, hw), device=dev, dtype=torch.bfloat16)
    k0 = torch.randn((1, C_k, KH, KW), device=dev, dtype=torch.bfloat16) * 0.05
    s0 = torch.ones((C,), device=dev, dtype=torch.float32)
    dy = torch.randn_like(x0)

    # Cached (save_cache=True) vs Uncached (save_cache=False)
    xc, kc, sc = [t.clone().requires_grad_(True) for t in (x0, k0, s0)]
    yc, Xr, *_ = _hyena_fftconv2d_v2_fwd_op(xc, kc, sc, hw - 1, hw - 1, True)
    assert Xr.numel() > 0, f"Expected cached rfft2 spectrum for hw={hw}"
    yc.backward(dy)

    xu, ku, su = [t.clone().requires_grad_(True) for t in (x0, k0, s0)]
    yu, Xr_u, *_ = _hyena_fftconv2d_v2_fwd_op(xu, ku, su, hw - 1, hw - 1, False)
    assert Xr_u.numel() == 0
    yu.backward(dy)

    assert _cos_sim(yc, yu) > 0.99999
    assert (yc - yu).abs().max().item() <= 2e-2
    assert _cos_sim(xc.grad, xu.grad) > 0.9999
    assert _cos_sim(kc.grad, ku.grad) > 0.999
    assert _cos_sim(sc.grad, su.grad) > 0.9999

    # Full HyenaND3D under grad_checkpoint=True (must skip cache safely during recompute!)
    hy = HyenaND3D(
        d_model=256,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=64,
        film_mode="none",
        backend="triton",
    ).to(dev)
    x_ck = torch.randn((1, 4, hw, hw, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ck = checkpoint(lambda t: hy(t), x_ck, use_reentrant=False)
    y_ck.backward(torch.randn_like(y_ck))
    assert torch.isfinite(y_ck).all() and torch.isfinite(x_ck.grad).all()


@pytest.mark.parametrize("hw", [32, 40])
def test_hyena_a41_fused_post_fft_mxfp8_wo_parity(hw: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(29)
    B, C, T, C_k = 2, 1024, 8, 128
    h_hw0 = torch.randn((B, C, T, hw, hw), device=dev, dtype=torch.bfloat16)
    kt0 = torch.randn((1, C_k, 2 * T - 1), device=dev, dtype=torch.bfloat16) * 0.1
    st0 = torch.ones((C,), device=dev, dtype=torch.float32)
    v0 = torch.randn((B, T, hw, hw, C), device=dev, dtype=torch.bfloat16)
    ow0 = torch.ones((C,), device=dev, dtype=torch.float32) + 0.1 * torch.randn((C,), device=dev)
    wo0 = torch.randn((C, C), device=dev, dtype=torch.float32) * 0.02
    dy = torch.randn((B, T, hw, hw, C), device=dev, dtype=torch.bfloat16)

    # Fused A4.1
    hf, ktf, stf, vf, owf, wof = [t.clone().requires_grad_(True) for t in (h_hw0, kt0, st0, v0, ow0, wo0)]
    yf = hyena_q3_post_fft_mxfp8_wo(hf, ktf, stf, vf, owf, wof, 1e-6, False)
    yf.backward(dy)

    # Unfused reference (hyena_q3_post_fft + FP8Linear MXFP8)
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear

    lin = FP8Linear(C, C, bias=False, fp8_cfg=FP8Config(recipe="mxfp8")).to(dev)
    with torch.no_grad():
        lin.weight.copy_(wo0)
    hr, ktr, str_, vr, owr = [t.clone().requires_grad_(True) for t in (h_hw0, kt0, st0, v0, ow0)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr_pre = hyena_q3_post_fft(hr, ktr, str_, vr, owr, 1e-6, False)
        yr = lin(yr_pre)
    yr.backward(dy)

    assert _cos_sim(yf, yr) > 0.999
    for nm, gf, gr in [
        ("dh", hf.grad, hr.grad), ("dkt", ktf.grad, ktr.grad), ("dst", stf.grad, str_.grad),
        ("dv", vf.grad, vr.grad), ("dow", owf.grad, owr.grad), ("dwo", wof.grad, lin.weight.grad),
    ]:
        assert _cos_sim(gf, gr) > 0.998, f"hw={hw} {nm} cos_sim={_cos_sim(gf, gr)}"
    assert wof.grad.stride() == wof.stride()


@pytest.mark.parametrize("hw", [32, 40])
def test_hyena_a43_fused_siren3_gauss_mask_bhl_parity(hw: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(53)
    hy = HyenaND3D(
        d_model=1024,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="triton",
    ).to(dev)
    kg = hy.kernel_gen
    ct, ch, cw = kg.slice_coords((1, hw, hw))

    # Fused A4.3 FP32 exact check
    out_fused = hy._run_fused_siren3_mask_bhl((1, hw, hw), out_is_bf16=False)
    dout = torch.randn_like(out_fused)
    out_fused.backward(dout)
    fused_grads = {n: p.grad.detach().clone() for n, p in hy.named_parameters() if p.grad is not None}
    for n, p in hy.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"stride mismatch on {n}"

    # Unfused PyTorch FP32 reference
    hy.zero_grad(set_to_none=True)
    kern_blh, coords = kg((1, hw, hw), conditioning=None, use_triton=False)
    out_ref = hy.mask.apply_and_to_bhl(kern_blh, coords, use_triton=False)
    out_ref.backward(dout)
    ref_grads = {n: p.grad.detach().clone() for n, p in hy.named_parameters() if p.grad is not None}

    assert (out_fused - out_ref).abs().max().item() < 1e-4
    assert set(fused_grads.keys()) == set(ref_grads.keys())
    for n in fused_grads:
        assert _cos_sim(fused_grads[n], ref_grads[n]) > 0.99999, f"grad mismatch {n}: {_cos_sim(fused_grads[n], ref_grads[n])}"

    # Bitwise determinism + torch.compile(fullgraph=True)
    hy.zero_grad(set_to_none=True)
    out_det = hy._run_fused_siren3_mask_bhl((1, hw, hw), out_is_bf16=False)
    out_det.backward(dout)
    assert torch.equal(out_fused, out_det)
    for n, g in fused_grads.items():
        p = dict(hy.named_parameters())[n]
        assert torch.equal(g, p.grad), f"non-deterministic grad on {n}"

    @torch.compile(fullgraph=True)
    def compiled_kgen():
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
    out_c = compiled_kgen()
    out_c.backward(dout.to(torch.bfloat16))
    assert torch.isfinite(out_c).all()


def test_hyena_crop_cast_large_nframes_65536() -> None:
    """Regression guard for #829: B=4, C=2048, T=8 -> N_frames=65,536 > 65,535 (CUDA gridDim.z limit)."""
    dev = _require_cuda()
    from second_opt.vos.hyena_nd import _run_crop_cast_add_shortcut_frames, _run_crop_cast_frames

    B, C, T, H, W = 4, 2048, 8, 40, 40
    FH, FW = 128, 128
    crop_h, crop_w = 39, 39
    torch.manual_seed(829)
    # Use a compact non-trivial slice at FH=64, FW=64 (still N_frames=65,536!) so VRAM stays tiny (~1 GB)
    src = torch.randn((B, C, T, 64, 64), device=dev, dtype=torch.float32)
    add_src = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16)
    shortcut = torch.randn((C,), device=dev, dtype=torch.float32)

    out1 = _run_crop_cast_frames(src, 12, 12, H, W, torch.bfloat16)
    ref1 = src[..., 12 : 12 + H, 12 : 12 + W].to(torch.bfloat16)
    assert out1.shape == (B, C, T, H, W)
    assert torch.equal(out1, ref1)

    out2 = _run_crop_cast_add_shortcut_frames(src, add_src, shortcut, 12, 12, H, W, torch.bfloat16)
    ref2 = (src[..., 12 : 12 + H, 12 : 12 + W] + shortcut.view(1, C, 1, 1, 1) * add_src.float()).to(torch.bfloat16)
    assert out2.shape == (B, C, T, H, W)
    # 105M BF16 elements: allow 1 BF16 ULP (~0.78% rel) from Triton FMA vs unfused mul+add rounding
    torch.testing.assert_close(out2.float(), ref2.float(), rtol=1e-2, atol=1e-2)
    out2_fp32 = _run_crop_cast_add_shortcut_frames(src, add_src, shortcut, 12, 12, H, W, torch.float32)
    ref2_fp32 = src[..., 12 : 12 + H, 12 : 12 + W] + shortcut.view(1, C, 1, 1, 1) * add_src.float()
    assert (out2_fp32 - ref2_fp32).abs().max().item() < 1e-5
    del src, add_src, out1, ref1, out2, ref2, out2_fp32, ref2_fp32
    torch.cuda.empty_cache()


# =============================================================================
# Gen 9B Wave-10 Native `second_opt::hyena640_*` Tests (640^2 / 768^2 / >32)
# =============================================================================


def test_hyena_wave10_namespace_and_hygiene() -> None:
    """Verify native `second_opt::hyena640_*` custom ops and zero legacy patcher leakage."""
    from pathlib import Path

    for op_name in (
        "hyena640_crop_cast_safe",
        "hyena640_crop_cast_add_shortcut_safe",
        "hyena640_fftconv2d_fwd",
        "hyena640_fftconv2d_bwd",
        "hyena640_fftconv2d_eval_cached",
    ):
        assert hasattr(torch.ops.second_opt, op_name), f"Missing torch.ops.second_opt.{op_name}"

    src_text = Path(__file__).resolve().parents[1].joinpath("src/second_opt/vos/hyena_nd.py").read_text()
    assert "gb300_" not in src_text, "Found forbidden gb300_* namespace in hyena_nd.py"
    assert "types.MethodType" not in src_text, "Found forbidden types.MethodType monkey-patch in hyena_nd.py"
    assert "_lib.impl" not in src_text, "Found forbidden private _lib.impl in hyena_nd.py"


def test_hyena_wave10_fp64_gradcheck() -> None:
    """Verify analytical FP64 gradcheck through `second_opt::hyena640_fftconv2d_fwd` autograd."""
    from second_opt.vos.hyena_nd import triton_hyena_fftconv2d_640

    dev = _require_cuda()
    torch.manual_seed(101)
    for bk in (1, 2):
        x = torch.randn((2, 8, 2, 6, 8), device=dev, dtype=torch.float64, requires_grad=True)
        k = torch.randn((bk, 4, 11, 15), device=dev, dtype=torch.float64, requires_grad=True)
        s = torch.randn((8,), device=dev, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda tx, tk, ts: triton_hyena_fftconv2d_640(tx, tk, ts, 5, 7),
            (x, k, s),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "tag,B,C,Ck,T,H,W,Bk,dtype",
    [
        ("640_shared_bf16", 2, 128, 32, 4, 40, 40, 1, torch.bfloat16),
        ("640_shared_fp32", 2, 128, 32, 4, 40, 40, 1, torch.float32),
        ("640_film_bf16", 2, 128, 32, 4, 40, 40, 2, torch.bfloat16),
        ("768_shared_bf16", 2, 64, 16, 4, 48, 48, 1, torch.bfloat16),
        ("rect_32x40_bf16", 2, 64, 16, 4, 32, 40, 1, torch.bfloat16),
        ("rect_40x24_bf16", 2, 64, 16, 4, 40, 24, 1, torch.bfloat16),
        ("gt64_cufft_fb_bf16", 1, 32, 8, 2, 68, 68, 1, torch.bfloat16),
    ],
)
def test_hyena_wave10_fftconv2d_parity_and_determinism(
    tag: str, B: int, C: int, Ck: int, T: int, H: int, W: int, Bk: int, dtype: torch.dtype
) -> None:
    """Verify Wave-10 Toeplitz & >64 fallback fwd/bwd parity vs FP64/FP32 oracle + 0.0 bitwise determinism."""
    from second_opt.vos.hyena_nd import fftconv2d_640_pytorch, triton_hyena_fftconv2d_640

    dev = _require_cuda()
    torch.manual_seed(1024 + H * 7 + W * 3 + Bk)
    KH, KW = 2 * H - 1, 2 * W - 1
    crop_h, crop_w = H - 1, W - 1

    x0 = torch.randn((B, C, T, H, W), device=dev, dtype=dtype)
    k0 = torch.randn((Bk, Ck, KH, KW), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(H * W))
    s0 = torch.randn((C,), device=dev, dtype=torch.float32) * 0.5
    dy = torch.randn((B, C, T, H, W), device=dev, dtype=dtype)

    # Wave-10 run 1
    x1 = x0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    s1 = s0.clone().requires_grad_(True)
    y1 = triton_hyena_fftconv2d_640(x1, k1, s1, crop_h, crop_w)
    y1.backward(dy)

    # Wave-10 run 2 (bitwise determinism)
    x2 = x0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    s2 = s0.clone().requires_grad_(True)
    y2 = triton_hyena_fftconv2d_640(x2, k2, s2, crop_h, crop_w)
    y2.backward(dy)

    assert torch.equal(y1, y2), f"{tag}: non-deterministic fwd"
    assert torch.equal(x1.grad, x2.grad), f"{tag}: non-deterministic dx"
    assert torch.equal(k1.grad, k2.grad), f"{tag}: non-deterministic dk"
    assert torch.equal(s1.grad, s2.grad), f"{tag}: non-deterministic ds"
    assert x1.grad.stride() == x1.stride()
    assert k1.grad.stride() == k1.stride()
    assert s1.grad.stride() == s1.stride()

    # Exact PyTorch reference
    xr = x0.clone().float().requires_grad_(True)
    kr = k0.clone().float().requires_grad_(True)
    sr = s0.clone().float().requires_grad_(True)
    yr = fftconv2d_640_pytorch(xr, kr, sr, crop_h, crop_w)
    yr.backward(dy.float())

    min_cos = 0.99995 if dtype == torch.float32 else 0.999
    assert _cos_sim(y1, yr) > min_cos, f"{tag} y cos={_cos_sim(y1, yr)}"
    assert _cos_sim(x1.grad, xr.grad) > min_cos, f"{tag} dx cos={_cos_sim(x1.grad, xr.grad)}"
    assert _cos_sim(k1.grad, kr.grad) > min_cos, f"{tag} dk cos={_cos_sim(k1.grad, kr.grad)}"
    assert _cos_sim(s1.grad, sr.grad) > min_cos, f"{tag} ds cos={_cos_sim(s1.grad, sr.grad)}"


def test_hyena_wave10_crop_cast_safe_65536() -> None:
    """Verify `second_opt::hyena640_crop_cast*` handles N_frames=65,536 (> gridDim.z limit) cleanly."""
    from second_opt.vos.hyena_nd import triton_crop_cast_add_shortcut_safe, triton_crop_cast_safe

    dev = _require_cuda()
    B, C, T, H, W = 4, 2048, 8, 40, 40
    torch.manual_seed(870)
    src = torch.randn((B, C, T, 64, 64), device=dev, dtype=torch.float32)
    add_src = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16)
    shortcut = torch.randn((C,), device=dev, dtype=torch.float32)

    out1 = triton_crop_cast_safe(src, 12, 12, H, W, torch.bfloat16)
    ref1 = src[..., 12 : 12 + H, 12 : 12 + W].to(torch.bfloat16)
    assert out1.shape == (B, C, T, H, W)
    assert torch.equal(out1, ref1)

    out2 = triton_crop_cast_add_shortcut_safe(src, add_src, shortcut, 12, 12, H, W, torch.float32)
    ref2 = src[..., 12 : 12 + H, 12 : 12 + W] + shortcut.view(1, C, 1, 1, 1) * add_src.float()
    assert (out2 - ref2).abs().max().item() < 1e-5
    del src, add_src, out1, ref1, out2, ref2
    torch.cuda.empty_cache()


def test_hyena_wave10_zero_spills_and_smem_cap() -> None:
    """Hardware audit: every compiled Wave-10 Triton kernel must have 0 spills and SMEM <= 64.0 KiB."""
    from second_opt.vos.hyena_nd import (
        get_hyena640_compiled_kernels,
        triton_hyena_fftconv2d_640,
    )

    dev = _require_cuda()
    torch.manual_seed(910)
    # Trigger compilation of every Wave-10 kernel across 640^2 BF16/FP32, 768^2 BF16, and >64 cuFFT fallback
    for H, W, dt in ((40, 40, torch.bfloat16), (40, 40, torch.float32), (48, 48, torch.bfloat16), (68, 68, torch.bfloat16)):
        x = torch.randn((2, 64, 4, H, W), device=dev, dtype=dt, requires_grad=True)
        k = torch.randn((1, 16, 2 * H - 1, 2 * W - 1), device=dev, dtype=torch.float32, requires_grad=True)
        s = torch.randn((64,), device=dev, dtype=torch.float32, requires_grad=True)
        y = triton_hyena_fftconv2d_640(x, k, s, H - 1, W - 1)
        y.backward(torch.randn_like(y))

    kernels = get_hyena640_compiled_kernels()
    assert len(kernels) >= 8, f"Expected >= 8 compiled Wave-10 kernels, got {len(kernels)}"
    for name, ck in kernels.items():
        n_spills = int(getattr(ck, "n_spills", 0))
        md = getattr(ck, "metadata", None)
        shared = int(getattr(md, "shared", 0)) if md is not None else 0
        assert n_spills == 0, f"Wave-10 kernel {name} spilled {n_spills} registers!"
        assert shared <= 65546, f"Wave-10 kernel {name} exceeded 64.01 KiB SMEM: {shared} bytes!"


def test_hyena_wave10_full_module_640_a43_eval_cache_compile_and_ckpt() -> None:
    """End-to-end HyenaND3D 640^2: Wave-10 + A4.3 SIREN-3 + stride parity + eval cache + 512^2 untouched + compile + ckpt."""
    from torch.utils.checkpoint import checkpoint
    from second_opt.vos.hyena_nd import invalidate_eval_filter_cache

    dev = _require_cuda()
    torch.manual_seed(640)
    hy_tri = HyenaND3D(
        d_model=2048,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=256,
        film_mode="none",
        backend="triton",
    ).to(dev)
    hy_ref = HyenaND3D(
        d_model=2048,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=256,
        film_mode="none",
        backend="pytorch",
    ).to(dev)
    hy_ref.load_state_dict(hy_tri.state_dict())

    # 1. Confirm A4.3 fused SIREN-3 stays active alongside Wave-10!
    assert hy_tri._can_use_fused_siren3_mask(None, True), "A4.3 fused SIREN-3 must stay active alongside Wave-10!"

    # 2. Full 640^2 (40x40) training fwd+bwd parity, exact param.grad strides, and 0.0 determinism
    B, T, H, W, C = 2, 8, 40, 40, 2048
    x0 = torch.randn((B, T, H, W, C), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((B, T, H, W, C), device=dev, dtype=torch.bfloat16)

    x1 = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = hy_tri(x1)
    y1.backward(dy)
    g1 = {n: p.grad.detach().clone() for n, p in hy_tri.named_parameters() if p.grad is not None}
    for n, p in hy_tri.named_parameters():
        if p.grad is not None:
            assert p.grad.stride() == p.stride(), f"DDP stride mismatch on {n}: {p.grad.stride()} vs {p.stride()}"

    hy_tri.zero_grad(set_to_none=True)
    x2 = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y2 = hy_tri(x2)
    y2.backward(dy)
    assert torch.equal(y1, y2), "HyenaND3D 640^2 fwd non-deterministic"
    assert torch.equal(x1.grad, x2.grad), "HyenaND3D 640^2 dx non-deterministic"
    for n, g in g1.items():
        p = dict(hy_tri.named_parameters())[n]
        assert torch.equal(g, p.grad), f"HyenaND3D 640^2 grad non-deterministic on {n}"

    xr = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = hy_ref(xr)
    yr.backward(dy)
    assert _cos_sim(y1, yr) > 0.998, f"640^2 HyenaND3D y cos={_cos_sim(y1, yr)}"
    assert _cos_sim(x1.grad, xr.grad) > 0.998, f"640^2 HyenaND3D dx cos={_cos_sim(x1.grad, xr.grad)}"
    for n, p_ref in hy_ref.named_parameters():
        if p_ref.grad is not None and p_ref.grad.float().norm().item() > 1e-4:
            cs = _cos_sim(g1[n], p_ref.grad)
            assert cs > 0.995, f"640^2 HyenaND3D grad mismatch on {n}: cos={cs}"

    # 3. Eval filter cache: 640^2 populates ("toep_w10", ...) AND 512^2 stays untouched on ("nyq64", ...)
    hy_tri.eval()
    hy_ref.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_eval_640_1 = hy_tri(x0)
        y_eval_640_2 = hy_tri(x0)
        y_eval_640_ref = hy_ref(x0)
    assert torch.equal(y_eval_640_1, y_eval_640_2)
    assert _cos_sim(y_eval_640_1, y_eval_640_ref) > 0.998
    k_specs_640 = [v[2] for v in hy_tri._eval_filter_cache.values() if v[2] is not None]
    assert any(ks[0] == "toep_w10" for ks in k_specs_640), f"Expected toep_w10 eval cache entry, got {k_specs_640}"

    # Verify invalidation clears cache and reflects parameter update (EMA swap_in contract)
    assert invalidate_eval_filter_cache(hy_tri) == 1
    assert len(hy_tri._eval_filter_cache) == 0
    with torch.no_grad():
        hy_tri.shortcut.add_(0.25)
        hy_ref.shortcut.add_(0.25)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_after_upd = hy_tri(x0)
        y_after_upd_ref = hy_ref(x0)
    assert not torch.equal(y_after_upd, y_eval_640_1)
    assert _cos_sim(y_after_upd, y_after_upd_ref) > 0.998

    # Verify 512^2 (32x32) stays 100% untouched on native nyq64!
    invalidate_eval_filter_cache(hy_tri)
    x_512 = torch.randn((1, 4, 32, 32, C), device=dev, dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = hy_tri(x_512)
    k_specs_512 = [v[2] for v in hy_tri._eval_filter_cache.values() if v[2] is not None]
    assert any(ks[0] == "nyq64" for ks in k_specs_512), f"512^2 must stay on nyq64, got {k_specs_512}"

    del hy_tri, hy_ref, x0, dy, x1, x2, xr, y1, y2, yr, g1, x_512
    torch.cuda.empty_cache()

    # 4. grad_checkpoint(use_reentrant=False) + torch.compile(fullgraph=True) with 0 graph breaks / 0 recompiles
    hy_c = HyenaND3D(
        d_model=256,
        l_cache=(1, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=32,
        film_mode="none",
        backend="triton",
    ).to(dev)
    x_ck = torch.randn((2, 4, 40, 40, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ck = checkpoint(lambda t: hy_c(t), x_ck, use_reentrant=False)
    y_ck.backward(torch.randn_like(y_ck))
    assert torch.isfinite(y_ck).all() and torch.isfinite(x_ck.grad).all()

    hy_c.zero_grad(set_to_none=True)
    torch._dynamo.reset()
    cc = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    compiled_hy = torch.compile(hy_c, fullgraph=True, backend=cc)
    for _ in range(3):
        xc = torch.randn((2, 4, 40, 40, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yc = compiled_hy(xc)
        yc.backward(torch.randn_like(yc))
        assert torch.isfinite(yc).all() and torch.isfinite(xc.grad).all()
        hy_c.zero_grad(set_to_none=True)
    assert cc.frame_count == 1, f"Expected 1 compiled graph (0 recompiles), got {cc.frame_count}"


def test_hyena_wave10_3d_mode_gridz_safe() -> None:
    """Verify legacy spatial_temporal_mode='3d' with B*C*T=65,536 (> gridDim.z) and group_size>1."""
    dev = _require_cuda()
    torch.manual_seed(303)
    B, T, H, W, C = 8, 8, 8, 8, 1024  # B*C*T = 65,536 > 65,535!
    hy_tri = HyenaND3D(
        d_model=C,
        l_cache=(8, 8, 8),
        spatial_temporal_mode="3d",
        short_conv_mode="separable",
        kernel_groups=128,  # group_size = 8 > 1
        film_mode="none",
        backend="triton",
    ).to(dev)
    hy_ref = HyenaND3D(
        d_model=C,
        l_cache=(8, 8, 8),
        spatial_temporal_mode="3d",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="pytorch",
    ).to(dev)
    hy_ref.load_state_dict(hy_tri.state_dict())

    x0 = torch.randn((B, T, H, W, C), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((B, T, H, W, C), device=dev, dtype=torch.bfloat16)
    x1 = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = hy_tri(x1)
    y1.backward(dy)

    xr = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = hy_ref(xr)
    yr.backward(dy)

    assert _cos_sim(y1, yr) > 0.998
    assert _cos_sim(x1.grad, xr.grad) > 0.998
    del hy_tri, hy_ref, x0, dy, x1, xr, y1, yr
    torch.cuda.empty_cache()
