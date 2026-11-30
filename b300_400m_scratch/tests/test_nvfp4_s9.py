"""Unit tests for Gen 7B native `fused_gn_gelu`, `devos_deform_sample`, `DualPathS4` BF16, and `NVFP4[0..6]` MLPs."""

from __future__ import annotations

import copy
import gc
import inspect
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.vos import nvfp4_mlp as nvfp4_mod
from second_opt.vos.attention_3d import enable_cudnn_fp8_sdpa, is_cudnn_fp8_sdpa_available
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
from second_opt.vos.fused_gn_gelu import (
    _devos_deform_sample_bwd_op,
    _devos_deform_sample_fwd_op,
    _fused_gn_gelu_bwd_op,
    _fused_gn_gelu_fwd_op,
    devos_deform_sample,
    fused_groupnorm,
    fused_groupnorm_gelu,
    set_fused_gn_gelu_enabled,
)
from second_opt.vos.models import (
    DualPathS4PromptSkip,
    RMSNorm2D,
    VOSHybridBlock,
    VOSMLP,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.nvfp4_mlp import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_RING_NUM_SITES,
    NVFP4_RING_SLOTS,
    SITE_A,
    SITE_DH,
    SITE_DY,
    SITE_W1,
    SITE_W2,
    SITE_X,
    _fused_rmsnorm_nvfp4_quant_v1,
    _fused_rmsnorm_nvfp4_w6_v1,
    _nvfp4_quant_dual_auto_sr_v1,
    _nvfp4_quant_dual_v1,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_single_load_delayed_v1,
    can_use_fused_add_rmsnorm_nvfp4_mlp,
    can_use_nvfp4_relu2_mlp,
    create_nvfp4_amax_ring,
    dequantize_nvfp4_reference,
    enable_nvfp4_mlp,
    fused_add_rmsnorm_nvfp4_quant,
    fused_add_rmsnorm_nvfp4_relu2_mlp,
    get_rht16_matrix,
    get_rht64_block_diag_bf16,
    is_nvfp4_available,
    mark_nvfp4_amax_ring_seeded,
    nvfp4_relu2_mlp,
    nvfp4_single_load_quant_delayed,
    reset_nvfp4_amax_ring,
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
    set_nvfp4_enabled,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).norm().item()
    denom = b.float().norm().item()
    return diff / max(denom, 1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("C,G", [(32, 8), (64, 8), (128, 16), (256, 32)])
@pytest.mark.parametrize("gelu_mode", [None, "none", "tanh"])
@pytest.mark.parametrize("channels_last", [True, False])
def test_fused_gn_gelu_exact_welford_parity_channels_last_and_large_dc(
    C: int, G: int, gelu_mode: str | None, channels_last: bool
) -> None:
    """Verify bit-accurate FP32 Welford GroupNorm (+ exact/tanh GELU) fwd+bwd, channels_last preservation, & large-DC stability."""
    device = torch.device("cuda")
    torch.manual_seed(730 + C)
    N, H, W = 4, 24, 36  # Non-power-of-two spatial dims!

    x0 = torch.randn(N, C, H, W, device=device, dtype=torch.bfloat16) * 0.6
    if channels_last:
        x0 = x0.to(memory_format=torch.channels_last)
    w0 = 1.0 + 0.2 * torch.randn(C, device=device, dtype=torch.float32)
    b0 = 0.1 * torch.randn(C, device=device, dtype=torch.float32)
    g = torch.randn(N, C, H, W, device=device, dtype=torch.bfloat16) * 0.5
    if channels_last:
        g = g.to(memory_format=torch.channels_last)

    xt, wt, bt = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    xr, wr, br = x0.detach().float().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if gelu_mode is None:
            yt = fused_groupnorm(xt, wt, bt, num_groups=G, eps=1e-5)
        else:
            yt = fused_groupnorm_gelu(xt, wt, bt, num_groups=G, eps=1e-5, gelu_approximate=gelu_mode)
    yr = F.group_norm(xr, G, wr, br, eps=1e-5)
    if gelu_mode is not None:
        yr = F.gelu(yr, approximate=gelu_mode)

    assert yt.dtype == torch.bfloat16
    assert yt.is_contiguous(memory_format=torch.channels_last) == channels_last
    assert _cos_sim(yt, yr) >= 0.9998

    (yt.float() * g.float()).sum().backward()
    (yr * g.float()).sum().backward()
    assert xt.grad is not None and xt.grad.is_contiguous(memory_format=torch.channels_last) == channels_last
    assert _cos_sim(xt.grad, xr.grad) >= 0.999
    assert _cos_sim(wt.grad, wr.grad) >= 0.9995
    assert _cos_sim(bt.grad, br.grad) >= 0.9995

    # Extreme DC offset Welford stability check (`|mean| = 1e5, std = 1e-2` in FP32)
    if C == 64 and gelu_mode == "none" and channels_last:
        x_dc = (1e5 + 1e-2 * torch.randn(2, C, 16, 16, device=device, dtype=torch.float32)).to(
            memory_format=torch.channels_last
        )
        y_dc_tri = fused_groupnorm(x_dc, w0, b0, num_groups=G, eps=1e-5)
        y_dc_ref = F.group_norm(x_dc.double(), G, w0.double(), b0.double(), eps=1e-5).float()
        assert torch.isfinite(y_dc_tri).all()
        assert _cos_sim(y_dc_tri, y_dc_ref) >= 0.9995

        # FakeTensorMode + autocast(bf16) + fullgraph compile
        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fx = torch.empty((N, C, H, W), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
            fw = torch.empty((C,), device="cuda", dtype=torch.float32)
            fy, fm, fr = _fused_gn_gelu_fwd_op(fx, fw, fw, G, 1e-5, 1, 1, True)
            assert fy.dtype == torch.bfloat16 and fy.is_contiguous(memory_format=torch.channels_last)
            fdx, fdw, fdb = _fused_gn_gelu_bwd_op(fy, fx, fw, fw, fm, fr, G, 1, True, True, True, True)
            assert fdx.dtype == torch.bfloat16 and fdw.dtype == torch.float32 and fdb.dtype == torch.float32

        torch._dynamo.reset()
        fn = torch.compile(
            lambda a, w, b: fused_groupnorm_gelu(a, w, b, num_groups=G, eps=1e-5), fullgraph=True
        )
        xc = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yc = fn(xc, w0, b0)
        yc.float().square().mean().backward()
        assert torch.isfinite(yc).all() and xc.grad is not None and torch.isfinite(xc.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dual_path_s4_bf16_rms_norm_exact_parity() -> None:
    """Verify native `DualPathS4PromptSkip` BF16 `F.rms_norm` L2-norm matches FP32 reference & compiles fullgraph."""
    device = torch.device("cuda")
    torch.manual_seed(731)
    B, T, C4, H4, W4 = 2, 4, 64, 32, 32
    dp = DualPathS4PromptSkip(c4=C4, sim_dim=32, norm_type="gn").to(device)
    with torch.no_grad():
        dp.aff_fuse[1].weight.normal_(0.0, 0.05)
    dp_ref = copy.deepcopy(dp)
    set_fused_gn_gelu_enabled(dp_ref, False)

    f_s4 = torch.randn(B * T, C4, H4, W4, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    prompt = (torch.rand(B, 1, H4 * 4, W4 * 4, device=device) > 0.8).float()

    x1 = f_s4.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = dp(x1, prompt, B, T)
    assert y1.dtype == torch.bfloat16 and torch.isfinite(y1).all()

    # Exact FP32 reference
    x2 = f_s4.detach().float().requires_grad_(True)
    y2 = dp_ref(x2, prompt, B, T)
    assert _cos_sim(y1, y2) >= 0.999

    g = torch.randn_like(y1) * 0.5
    (y1.float() * g.float()).sum().backward()
    (y2 * g.float()).sum().backward()
    assert _cos_sim(x1.grad, x2.grad) >= 0.998

    torch._dynamo.reset()
    fn = torch.compile(lambda a, p: dp(a, p, B, T), fullgraph=True)
    xc = f_s4.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yc = fn(xc, prompt)
    yc.float().square().mean().backward()
    assert torch.isfinite(yc).all() and xc.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels_last", [True, False])
def test_devos_deform_sample_triton_exact_parity_compile_and_faketensor(
    dtype: torch.dtype, channels_last: bool
) -> None:
    """Verify fused Triton `devos_deform_sample` matches exact `F.grid_sample(border, align_corners=False)` fwd+bwd."""
    device = torch.device("cuda")
    torch.manual_seed(732)
    N, C, H, W, K = 4, 128, 24, 32, 4

    v0 = torch.randn(N, C, H, W, device=device, dtype=dtype) * 0.6
    if channels_last:
        v0 = v0.to(memory_format=torch.channels_last)
    # Include both interior and out-of-bounds offsets (testing exact border clamp derivatives!)
    dy0 = torch.randn(N, K, H, W, device=device, dtype=torch.float32) * 4.0
    dx0 = torch.randn(N, K, H, W, device=device, dtype=torch.float32) * 4.0
    aw0 = torch.softmax(torch.randn(N, K, H, W, device=device, dtype=torch.float32), dim=1)

    vt, dyt, dxt, awt = [t.clone().requires_grad_(True) for t in (v0, dy0, dx0, aw0)]
    vr, dyr, dxr, awr = [t.float().detach().requires_grad_(True) for t in (v0, dy0, dx0, aw0)]

    with torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        ot = devos_deform_sample(vt, dyt, dxt, awt)

    # Exact PyTorch F.grid_sample reference
    xs = (2.0 * (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / float(W)) - 1.0
    ys = (2.0 * (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / float(H)) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    or_ = torch.zeros_like(vr)
    for k in range(K):
        gk = torch.stack([xx.unsqueeze(0) + dxr[:, k] * (2.0 / W), yy.unsqueeze(0) + dyr[:, k] * (2.0 / H)], dim=-1)
        vk = F.grid_sample(vr, gk, mode="bilinear", padding_mode="border", align_corners=False)
        or_ = or_ + awr[:, k : k + 1] * vk

    assert ot.dtype == dtype
    assert ot.is_contiguous(memory_format=torch.channels_last) == channels_last
    if dtype == torch.float32:
        assert _rel_l2(ot, or_) < 2e-5
    else:
        assert _cos_sim(ot, or_) >= 0.9995

    g = torch.randn(N, C, H, W, device=device, dtype=dtype) * 0.5
    if channels_last:
        g = g.to(memory_format=torch.channels_last)
    (ot.float() * g.float()).sum().backward()
    (or_ * g.float()).sum().backward()

    assert vt.grad is not None and vt.grad.is_contiguous(memory_format=torch.channels_last) == channels_last
    tol_cos = 0.99999 if dtype == torch.float32 else 0.999
    for nm, a, b in (("dv", vt.grad, vr.grad), ("ddy", dyt.grad, dyr.grad), ("ddx", dxt.grad, dxr.grad), ("daw", awt.grad, awr.grad)):
        assert a is not None and torch.isfinite(a).all()
        assert _cos_sim(a, b) >= tol_cos, f"{dtype} cl={channels_last} {nm} cos={_cos_sim(a, b):.6f}"

    if dtype == torch.bfloat16 and channels_last:
        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fv = torch.empty((N, C, H, W), device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
            fm = torch.empty((N, K, H, W), device="cuda", dtype=torch.float32)
            fo = _devos_deform_sample_fwd_op(fv, fm, fm, fm, 1, True)
            assert fo.dtype == torch.bfloat16 and fo.is_contiguous(memory_format=torch.channels_last)
            fdv, fddy, fddx, fdaw = _devos_deform_sample_bwd_op(fo, fv, fm, fm, fm, True, True, True)
            assert fdv.dtype == torch.bfloat16 and fddy.dtype == torch.float32

        torch._dynamo.reset()
        fn = torch.compile(devos_deform_sample, fullgraph=True)
        vc = v0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oc = fn(vc, dy0, dx0, aw0)
        oc.float().square().mean().backward()
        assert torch.isfinite(oc).all() and vc.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_rht_sr_expectation_zero_pass_fused_rmsnorm_and_fp32_dw() -> None:
    """Verify RHT orthogonality, per-rank SR seeding & unbiasedness, zero-pass fused RMSNorm+NVFP4, & FP32 dw."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(733)

    # 1. Exact orthogonality of Q16 and Q64
    q16 = get_rht16_matrix(device)
    q64 = get_rht64_block_diag_bf16(device).float()
    assert (q16 @ q16.t() - torch.eye(16, device=device)).abs().max().item() < 1e-6
    assert (q64 @ q64.t() - torch.eye(64, device=device)).abs().max().item() < 1e-6

    # 2. Per-rank SR seed distinctness across 8 ranks
    seeds = [seed_nvfp4_sr_rank(r, base_seed=42) for r in range(8)]
    assert len(set(seeds)) == 8 and all(s > 0 for s in seeds)

    # 3. Unbiased backward SR expectation check over 64 independent trials
    x_sr = torch.randn(128, 128, device=device, dtype=torch.bfloat16) * 0.7
    empty = x_sr.new_empty((0,))
    acc = torch.zeros(128, 128, device=device, dtype=torch.float32)
    n_trials = 64
    for t in range(n_trials):
        qr, sr, _, _, sg = _nvfp4_quant_dual_v1(x_sr, empty, 0, True, True, 1000 + t * 7919, True, False)
        acc = acc + dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)
    mean_sr = acc / float(n_trials)
    # Single-trial RTN error vs 64-trial SR average error (SR mean must have much smaller bias!)
    qr_rtn, sr_rtn, _, _, sg_rtn = _nvfp4_quant_dual_v1(x_sr, empty, 0, True, False, 0, True, False)
    deq_rtn = dequantize_nvfp4_reference(qr_rtn, sr_rtn, sg_rtn, use_rht=True)
    assert _rel_l2(mean_sr, x_sr.float()) < _rel_l2(deq_rtn, x_sr.float()) * 0.5

    # 4. Zero-pass fused Add+RMSNorm+NVFP4 quantization parity (including non-128-multiple R=320!)
    R, D = 320, 512
    x0 = torch.randn(R, D, device=device, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(R, D, device=device, dtype=torch.bfloat16) * 0.5
    nw = 1.0 + 0.15 * torch.randn(D, device=device, dtype=torch.float32)
    x_sum, rstd, q_row, s_row, q_col_t, s_col, sg_row, sg_col = fused_add_rmsnorm_nvfp4_quant(
        x0, r0, nw, eps=1e-6, use_rht=True, need_row=True, need_col=True
    )
    x_sum_ref = x0.float() + r0.float()
    rstd_ref = torch.rsqrt(x_sum_ref.square().mean(dim=-1) + 1e-6)
    y_ref = x_sum_ref * rstd_ref.unsqueeze(-1) * nw
    deq_row = dequantize_nvfp4_reference(q_row, s_row, sg_row, use_rht=True)[:R]
    deq_col = dequantize_nvfp4_reference(q_col_t, s_col, sg_col, use_rht=True)[:, :R].t()
    assert _cos_sim(x_sum, x_sum_ref) >= 0.9999
    assert _cos_sim(rstd, rstd_ref) >= 0.9999
    assert _cos_sim(deq_row, y_ref) >= 0.985
    assert _cos_sim(deq_col, y_ref) >= 0.985

    # 5. Full fused_add_rmsnorm_nvfp4_relu2_mlp & nvfp4_relu2_mlp fwd+bwd parity + `#697` FP32 dw check!
    M, K, H = 512, 512, 1024
    xa = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    ra = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    nw_p = (1.0 + 0.1 * torch.randn(K, device=device, dtype=torch.float32))
    w1_p = torch.randn(H, K, device=device, dtype=torch.float32) * (1.0 / K ** 0.5)
    w2_p = torch.randn(K, H, device=device, dtype=torch.float32) * (1.0 / H ** 0.5)
    g_out = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    g_sum = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5

    x_f, r_f, nw_f, w1_f, w2_f = [t.clone().requires_grad_(True) for t in (xa, ra, nw_p, w1_p, w2_p)]
    x_r, r_r, nw_r, w1_r, w2_r = [t.float().detach().requires_grad_(True) for t in (xa, ra, nw_p, w1_p, w2_p)]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_f, y_f = fused_add_rmsnorm_nvfp4_relu2_mlp(x_f, r_f, nw_f, w1_f, w2_f, eps=1e-6, use_rht=True, use_bwd_sr=True)
    xs_r = x_r + r_r
    h2_r = xs_r * torch.rsqrt(xs_r.square().mean(dim=-1, keepdim=True) + 1e-6) * nw_r
    y_r = F.linear(F.relu(F.linear(h2_r, w1_r)).square(), w2_r)

    assert _cos_sim(xs_f, xs_r) >= 0.9999
    assert _cos_sim(y_f, y_r) >= 0.970, f"NVFP4 fused fwd cos={_cos_sim(y_f, y_r):.5f}"
    ((y_f.float() * g_out.float()).sum() + (xs_f.float() * g_sum.float()).sum()).backward()
    ((y_r * g_out.float()).sum() + (xs_r * g_sum.float()).sum()).backward()

    # Verify `#697` FP32 dw retention + cosine parity on every single gradient!
    assert w1_f.grad is not None and w1_f.grad.dtype == torch.float32
    assert w2_f.grad is not None and w2_f.grad.dtype == torch.float32
    # #990/#1000 CroissAttn Gap #1: forward-saved col operands use SR (default `SECOND_OPT_NVFP4_FWD_COL_SR=1`), which
    # cuts the 64-draw E[grad] bias 1.42x (MLP) / 3.85x (linear) at ~2x per-draw variance -> single-draw dw1 cos 0.947.
    # Bias never cancels across 8 GPUs x 5k steps while unbiased variance averages down, so the bar is 0.94 with
    # col-SR on; the pre-CroissAttn RTN-col path (kill switch `=0`) is still held to 0.950 below.
    cos_thr = 0.940 if nvfp4_mod._NVFP4_FWD_COL_SR else 0.950
    for nm, a, b in (
        ("dx", x_f.grad, x_r.grad),
        ("dres", r_f.grad, r_r.grad),
        ("dnw", nw_f.grad, nw_r.grad),
        ("dw1", w1_f.grad, w1_r.grad),
        ("dw2", w2_f.grad, w2_r.grad),
    ):
        assert a is not None and torch.isfinite(a).all()
        assert _cos_sim(a, b) >= cos_thr, f"NVFP4 fused {nm} cos={_cos_sim(a, b):.5f}"

    # RTN-col regression coverage (`SECOND_OPT_NVFP4_FWD_COL_SR=0` path) at the original 0.950 bar.
    prev_col_sr = nvfp4_mod.set_nvfp4_fwd_col_sr(False)
    try:
        x_g, r_g, nw_g, w1_g, w2_g = [t.clone().requires_grad_(True) for t in (xa, ra, nw_p, w1_p, w2_p)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_g, y_g = fused_add_rmsnorm_nvfp4_relu2_mlp(x_g, r_g, nw_g, w1_g, w2_g, eps=1e-6, use_rht=True, use_bwd_sr=True)
        ((y_g.float() * g_out.float()).sum() + (xs_g.float() * g_sum.float()).sum()).backward()
    finally:
        nvfp4_mod.set_nvfp4_fwd_col_sr(prev_col_sr)
    for nm, a, b in (
        ("dx", x_g.grad, x_r.grad),
        ("dres", r_g.grad, r_r.grad),
        ("dnw", nw_g.grad, nw_r.grad),
        ("dw1", w1_g.grad, w1_r.grad),
        ("dw2", w2_g.grad, w2_r.grad),
    ):
        assert a is not None and torch.isfinite(a).all()
        assert _cos_sim(a, b) >= 0.950, f"NVFP4 fused RTN-col {nm} cos={_cos_sim(a, b):.5f}"

    # Standalone nvfp4_relu2_mlp check
    x_s, w1_s, w2_s = [t.clone().requires_grad_(True) for t in (xa, w1_p, w2_p)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys = nvfp4_relu2_mlp(x_s, w1_s, w2_s, use_rht=True, use_bwd_sr=True)
    (ys.float() * g_out.float()).sum().backward()
    assert w1_s.grad is not None and w1_s.grad.dtype == torch.float32
    assert w2_s.grad is not None and w2_s.grad.dtype == torch.float32

    # 6. FakeTensorMode + autocast(bf16) on all 3 custom ops
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fx = torch.empty((M, K), device="cuda", dtype=torch.float32)
        fe = torch.empty((0,), device="cuda", dtype=torch.float32)
        fnw = torch.empty((K,), device="cuda", dtype=torch.float32)
        q1, s1, q2, s2, sg1 = _nvfp4_quant_dual_v1(fx, fe, 0, True, False, 0, True, True)
        assert q1.dtype == torch.float4_e2m1fn_x2 and s1.dtype == torch.float8_e4m3fn and sg1.dtype == torch.float32
        qa1, sa1, qa2, sa2, sga = _nvfp4_quant_dual_auto_sr_v1(fx, fe, 0, True, True, True, True)
        assert qa1.dtype == torch.float4_e2m1fn_x2 and sa1.dtype == torch.float8_e4m3fn
        fxs, frs, fq_r, fs_r, fq_c, fs_c, fsg_r, fsg_c = _fused_rmsnorm_nvfp4_quant_v1(
            fx, fx, fnw, 1e-6, True, True, True, True, True, True
        )
        assert fxs.dtype == torch.bfloat16 and frs.dtype == torch.float32 and fq_r.dtype == torch.float4_e2m1fn_x2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_zero_subclass_routing_min_m_10k_cooldown_eval_and_fp8_sdpa_asym_t8() -> None:
    """Verify zero-subclass NVFP4[0..6] routing (M<10k MXFP8, M>=10k NVFP4, blk7 MXFP8), BF16 CD, eval, & allow_asym_t8."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(734)
    # Build lightweight 8-block dummy container mirroring CorrHyena4DV3.blocks[0..7]
    blocks = nn.ModuleList([
        VOSHybridBlock(
            d_model=512, d_ff=1024, kind=("A" if i in (3, 7) else "G"),
            l_cache=(4, 16, 16), mlp_type="relu2", head_dim=128,
            rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=24,
        )
        for i in range(8)
    ]).to(device)
    model = nn.Module()
    model.blocks = blocks  # type: ignore[assignment]
    pre_ids = {n: id(p) for n, p in model.named_parameters()}

    fp8_cfg = FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False)
    for blk in blocks:
        replace_linear_with_fp8(blk, fp8_cfg)
    stats = enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=10000, min_dim=512, use_rht=True, use_bwd_sr=True)
    assert stats["enabled"] == 7
    assert stats["enabled_blocks"] == [0, 1, 2, 3, 4, 5, 6]
    assert stats["skipped_blocks"] == [7]

    # Zero class mutation!
    for i, blk in enumerate(blocks):
        assert type(blk) is VOSHybridBlock
        assert type(blk.mlp) is VOSMLP
        assert getattr(blk.mlp, "_nvfp4_enabled", False) is (i < 7)

    # Exact min_m=10000 routing: 256^2 (8,224 < 10k) stays MXFP8; 384^2 (18,464 >= 10k) uses NVFP4 on blocks[0..6] ONLY!
    x_256 = torch.randn(1, 8224, 512, device=device, dtype=torch.bfloat16)
    x_384 = torch.randn(1, 18464, 512, device=device, dtype=torch.bfloat16)
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_256)
    assert not can_use_nvfp4_relu2_mlp(blocks[0].mlp, x_256)
    assert can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)
    assert can_use_nvfp4_relu2_mlp(blocks[0].mlp, x_384)
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[7].norm2, blocks[7].mlp, x_384)

    # set_fp8_enabled(model, False) automatically disables NVFP4 on all blocks!
    set_fp8_enabled(model, False)
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)
    set_fp8_enabled(model, True)
    assert can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)

    # set_nvfp4_enabled(model, False) explicitly disables NVFP4 without touching MXFP8!
    assert set_nvfp4_enabled(model, False) == 7
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)
    assert set_nvfp4_enabled(model, True) == 7
    assert can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)

    # model.eval() automatically disables NVFP4!
    model.eval()
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_384)
    model.train()

    # enable_cudnn_fp8_sdpa(..., allow_asym_t8=True) unlocks (8200, 2824)
    if is_cudnn_fp8_sdpa_available(device):
        cnt = enable_cudnn_fp8_sdpa(model, True, allow_asym_t8=True)
        assert cnt == 2
        assert 2824 in blocks[3].mixer._fp8_sdpa_static_kv_ls
        assert 4872 in blocks[3].mixer._fp8_sdpa_static_kv_ls
        assert 8200 in blocks[3].mixer._fp8_sdpa_static_ls

    # Verify parameter count and state_dict round-trip exact 0.0 diff (non-persistent _nvfp4_amax_ring!)
    for i, blk in enumerate(blocks):
        if i < 7:
            ring = blk.mlp._buffers.get("_nvfp4_amax_ring")
            assert isinstance(ring, torch.Tensor)
            assert ring.shape == (NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS) and ring.dtype == torch.int32
            assert ring.device == blk.mlp.w1.weight.device
        else:
            assert "_nvfp4_amax_ring" not in blk.mlp._buffers

    sd_orig = {k: v.clone() for k, v in model.state_dict().items()}
    assert len(sd_orig) == len(pre_ids)
    assert not any("_nvfp4_amax_ring" in k for k in sd_orig)
    model.load_state_dict(sd_orig)
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd_orig[k])


def _unswizzle_e4m3_scales(s_swiz: torch.Tensor, R: int, C_blk: int) -> torch.Tensor:
    num_r_tiles = (R + 127) // 128
    num_c_tiles = (C_blk + 3) // 4
    su8 = s_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    return unswiz[:R, :C_blk].view(torch.float8_e4m3fn).float()


def _f32_to_i32(v: float) -> int:
    return int(torch.tensor(v, dtype=torch.float32).view(torch.int32).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_wave6a_single_load_delayed_parity_fp32_dw_cold_ring_and_gc() -> None:
    """Verify Wave-6A single-load 128x128 delayed-amax fwd/bwd + FP32 dw parity, cold-ring 1/6 guard, & GC cleanup."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(801)
    # 1. Verify _fused_rmsnorm_nvfp4_w6_v1 matches legacy _fused_rmsnorm_nvfp4_quant_v1 (non-128-multiple R=320!)
    R, D = 320, 512
    x0 = torch.randn(R, D, device=device, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(R, D, device=device, dtype=torch.bfloat16) * 0.5
    nw = 1.0 + 0.15 * torch.randn(D, device=device, dtype=torch.float32)
    o_w6 = _fused_rmsnorm_nvfp4_w6_v1(x0, r0, nw, 1e-6, True, True, True, True, True, True)
    o_v1 = _fused_rmsnorm_nvfp4_quant_v1(x0, r0, nw, 1e-6, True, True, True, True, True, True)
    assert _cos_sim(o_w6[0], o_v1[0]) >= 0.99999
    assert _cos_sim(o_w6[1], o_v1[1]) >= 0.99999
    assert torch.allclose(o_w6[6], o_v1[6], rtol=0, atol=0)
    assert torch.allclose(o_w6[7], o_v1[7], rtol=0, atol=0)
    deq_w6_r = dequantize_nvfp4_reference(o_w6[2], o_w6[3], o_w6[6], use_rht=True)[:R]
    deq_v1_r = dequantize_nvfp4_reference(o_v1[2], o_v1[3], o_v1[6], use_rht=True)[:R]
    deq_w6_c = dequantize_nvfp4_reference(o_w6[4], o_w6[5], o_w6[7], use_rht=True)[:, :R].t()
    deq_v1_c = dequantize_nvfp4_reference(o_v1[4], o_v1[5], o_v1[7], use_rht=True)[:, :R].t()
    assert _cos_sim(deq_w6_r, deq_v1_r) >= 0.9999
    assert _cos_sim(deq_w6_c, deq_v1_c) >= 0.9999

    # 2. Multi-step (Step 0 cold seed -> Steps 1..3 warm 1-pass delayed-amax) fused + standalone parity & FP32 dw
    for M in (320, 512):
        K, H = 512, 1024
        ring_fused = create_nvfp4_amax_ring(device)
        ring_mlp = create_nvfp4_amax_ring(device)
        nw_p = 1.0 + 0.1 * torch.randn(K, device=device, dtype=torch.float32)
        w1_p = torch.randn(H, K, device=device, dtype=torch.float32) * (K ** -0.5)
        w2_p = torch.randn(K, H, device=device, dtype=torch.float32) * (H ** -0.5)

        for step in range(4):
            scale = 0.5 + 0.08 * step
            xa = torch.randn(M, K, device=device, dtype=torch.bfloat16) * scale
            ra = torch.randn(M, K, device=device, dtype=torch.bfloat16) * scale
            g_out = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
            g_sum = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5

            # Fused Add+RMSNorm+NVFP4 MLP with amax_ring
            x_f, r_f, nw_f, w1_f, w2_f = [t.clone().requires_grad_(True) for t in (xa, ra, nw_p, w1_p, w2_p)]
            x_r, r_r, nw_r, w1_r, w2_r = [t.float().detach().requires_grad_(True) for t in (xa, ra, nw_p, w1_p, w2_p)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs_f, y_f = fused_add_rmsnorm_nvfp4_relu2_mlp(
                    x_f, r_f, nw_f, w1_f, w2_f,
                    eps=1e-6, use_rht=True, use_bwd_sr=True, amax_ring=ring_fused,
                )
            xs_r = x_r + r_r
            h2_r = xs_r * torch.rsqrt(xs_r.square().mean(dim=-1, keepdim=True) + 1e-6) * nw_r
            y_r = F.linear(F.relu(F.linear(h2_r, w1_r)).square(), w2_r)
            assert _cos_sim(xs_f, xs_r) >= 0.9999
            assert _cos_sim(y_f, y_r) >= 0.970, f"M={M} step={step} fused fwd cos={_cos_sim(y_f, y_r):.5f}"

            ((y_f.float() * g_out.float()).sum() + (xs_f.float() * g_sum.float()).sum()).backward()
            ((y_r * g_out.float()).sum() + (xs_r * g_sum.float()).sum()).backward()
            assert w1_f.grad is not None and w1_f.grad.dtype == torch.float32
            assert w2_f.grad is not None and w2_f.grad.dtype == torch.float32
            # #990/#1000/#1001: col-SR cuts E[grad] bias 1.42x on MLP at ~2x per-draw relvar -> single-draw cos ~0.947.
            cos_thr = 0.940 if nvfp4_mod._NVFP4_FWD_COL_SR else 0.950
            for nm, a, b in (
                ("dx", x_f.grad, x_r.grad),
                ("dres", r_f.grad, r_r.grad),
                ("dnw", nw_f.grad, nw_r.grad),
                ("dw1", w1_f.grad, w1_r.grad),
                ("dw2", w2_f.grad, w2_r.grad),
            ):
                assert a is not None and torch.isfinite(a).all()
                assert _cos_sim(a, b) >= cos_thr, f"M={M} step={step} fused {nm} cos={_cos_sim(a, b):.5f}"

            # Standalone NVFP4 MLP with amax_ring
            x_s, w1_s, w2_s = [t.clone().requires_grad_(True) for t in (xa, w1_p, w2_p)]
            x_sr, w1_sr, w2_sr = [t.float().detach().requires_grad_(True) for t in (xa, w1_p, w2_p)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_s = nvfp4_relu2_mlp(x_s, w1_s, w2_s, use_rht=True, use_bwd_sr=True, amax_ring=ring_mlp)
            y_sr = F.linear(F.relu(F.linear(x_sr, w1_sr)).square(), w2_sr)
            assert _cos_sim(y_s, y_sr) >= 0.970, f"M={M} step={step} standalone fwd cos={_cos_sim(y_s, y_sr):.5f}"
            (y_s.float() * g_out.float()).sum().backward()
            (y_sr * g_out.float()).sum().backward()
            assert w1_s.grad is not None and w1_s.grad.dtype == torch.float32
            assert w2_s.grad is not None and w2_s.grad.dtype == torch.float32
            for nm, a, b in (("dx", x_s.grad, x_sr.grad), ("dw1", w1_s.grad, w1_sr.grad), ("dw2", w2_s.grad, w2_sr.grad)):
                assert a is not None and torch.isfinite(a).all()
                assert _cos_sim(a, b) >= cos_thr, f"M={M} step={step} standalone {nm} cos={_cos_sim(a, b):.5f}"

    # 3. IS_DELAYED cold-ring 1/6 fallback (seeded ring whose active slot 4 is 0 must NOT NaN and must record slot 5!)
    cold_ring = create_nvfp4_amax_ring(device)
    mark_nvfp4_amax_ring_seeded(cold_ring, 0xFF)
    xc = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.6
    qr, sr, qc, sc, sg = nvfp4_single_load_quant_delayed(
        xc, cold_ring, SITE_A, headroom=1.5, fuse_mode=0, use_rht=True, need_row=True, need_col=True,
    )
    assert abs(float(sg.item()) - (1.0 / 6.0)) < 1e-6
    assert torch.isfinite(dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)).all()
    assert _cos_sim(dequantize_nvfp4_reference(qr, sr, sg, use_rht=True), xc) >= 0.980
    assert float(cold_ring[SITE_A, 5].view(torch.float32).item()) > 0.0

    # 4. GC-safe weakref.finalize cleanup of _RING_SEEDED_MASK
    tmp_ring = create_nvfp4_amax_ring(device)
    tmp_key = nvfp4_mod._ring_key(tmp_ring)
    mark_nvfp4_amax_ring_seeded(tmp_ring, 0xFF)
    assert tmp_key in nvfp4_mod._RING_SEEDED_MASK
    assert tmp_key in nvfp4_mod._RING_FINALIZERS
    del tmp_ring
    gc.collect()
    assert tmp_key not in nvfp4_mod._RING_SEEDED_MASK
    assert tmp_key not in nvfp4_mod._RING_FINALIZERS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_nvfp4_wave6a_grad_checkpoint_single_rotation_and_no_grad_immutability(use_reentrant: bool) -> None:
    """P0-4: grad_checkpoint=True MUST advance amax_ring by 1 slot (NOT 2!), & no_grad MUST NOT mutate amax_ring."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(802)
    M, K, H = 256, 256, 512

    # Helper to pre-seed a ring with distinct history [h0=1, h1=2, h2=3, h3=4, cur=4, nxt=5]
    def _make_marker_ring() -> torch.Tensor:
        ring = create_nvfp4_amax_ring(device)
        vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 5.0], device=device, dtype=torch.float32).view(torch.int32)
        ring.copy_(vals.unsqueeze(0).expand(NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS))
        mark_nvfp4_amax_ring_seeded(ring, 0xFF)
        return ring

    # 1. Fused Add+RMSNorm+NVFP4 under grad_checkpoint
    ring_f = _make_marker_ring()
    x = (torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    r = (torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw = (1.0 + 0.1 * torch.randn(K, device=device, dtype=torch.float32)).requires_grad_(True)
    w1 = (torch.randn(H, K, device=device, dtype=torch.float32) * (K ** -0.5)).requires_grad_(True)
    w2 = (torch.randn(K, H, device=device, dtype=torch.float32) * (H ** -0.5)).requires_grad_(True)

    def _run_fused(xi, ri, nwi, w1i, w2i):
        xs, yo = fused_add_rmsnorm_nvfp4_relu2_mlp(
            xi, ri, nwi, w1i, w2i, eps=1e-6, use_rht=True, use_bwd_sr=True, amax_ring=ring_f
        )
        return xs + yo

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_f = grad_ckpt(_run_fused, x, r, nw, w1, w2, use_reentrant=use_reentrant)
    out_f.float().square().mean().backward()

    # Exact 1-slot shift: [5.0, 1.0, 2.0, 3.0], cur=5.0, nxt > 0 (if double-rotated, h1 would be 5.0 and h3 would be 2.0!)
    hist_f = ring_f.view(torch.float32).cpu()
    for site in (SITE_W1, SITE_W2, SITE_A, SITE_DY, SITE_DH):
        assert hist_f[site, 0].item() == pytest.approx(5.0), f"reentrant={use_reentrant} site={site} h={hist_f[site].tolist()}"
        assert hist_f[site, 1].item() == pytest.approx(1.0)
        assert hist_f[site, 2].item() == pytest.approx(2.0)
        assert hist_f[site, 3].item() == pytest.approx(3.0)
        assert hist_f[site, 4].item() == pytest.approx(5.0)
        assert hist_f[site, 5].item() > 0.0

    # 2. Standalone NVFP4 MLP under grad_checkpoint
    ring_s = _make_marker_ring()
    xs2 = (torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w1_s = (torch.randn(H, K, device=device, dtype=torch.float32) * (K ** -0.5)).requires_grad_(True)
    w2_s = (torch.randn(K, H, device=device, dtype=torch.float32) * (H ** -0.5)).requires_grad_(True)

    def _run_standalone(xi, w1i, w2i):
        return nvfp4_relu2_mlp(xi, w1i, w2i, use_rht=True, use_bwd_sr=True, amax_ring=ring_s)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_s = grad_ckpt(_run_standalone, xs2, w1_s, w2_s, use_reentrant=use_reentrant)
    out_s.float().square().mean().backward()

    hist_s = ring_s.view(torch.float32).cpu()
    for site in (SITE_X, SITE_W1, SITE_W2, SITE_A, SITE_DY, SITE_DH):
        assert hist_s[site, 0].item() == pytest.approx(5.0), f"reentrant={use_reentrant} site={site} h={hist_s[site].tolist()}"
        assert hist_s[site, 1].item() == pytest.approx(1.0)
        assert hist_s[site, 2].item() == pytest.approx(2.0)
        assert hist_s[site, 3].item() == pytest.approx(3.0)
        assert hist_s[site, 4].item() == pytest.approx(5.0)
        assert hist_s[site, 5].item() > 0.0

    # 3. torch.no_grad() MUST NEVER mutate amax_ring or _RING_SEEDED_MASK (neither seeded nor cold rings!)
    if not use_reentrant:
        snap_f = ring_f.clone()
        snap_s = ring_s.clone()
        cold_ng = create_nvfp4_amax_ring(device)
        cold_snap = cold_ng.clone()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6, amax_ring=ring_f)
            nvfp4_relu2_mlp(xs2, w1_s, w2_s, amax_ring=ring_s)
            fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, eps=1e-6, amax_ring=cold_ng)
            nvfp4_relu2_mlp(xs2, w1_s, w2_s, amax_ring=cold_ng)
        assert torch.equal(ring_f, snap_f)
        assert torch.equal(ring_s, snap_s)
        assert torch.equal(cold_ng, cold_snap)
        assert nvfp4_mod._RING_SEEDED_MASK.get(nvfp4_mod._ring_key(cold_ng), 0) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_wave6a_t16_to_t8_headroom_250_no_scale_clipping() -> None:
    """P1-1: SITE_DY / SITE_DH 2.50x headroom handles 4x T=16 -> T=8 (~2.15x dy jump) with ZERO FP8 448.0 scale clipping."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    assert DEFAULT_SITE_HEADROOMS[SITE_DY] == 2.50
    assert DEFAULT_SITE_HEADROOMS[SITE_DH] == 2.50

    torch.manual_seed(803)
    M, K = 512, 512
    # Fixed base tensor so T=8 = 2.15 * T=16 has an exact 2.15x post-RHT amax jump (exceeds old 2.00x, inside 2.50x!)
    dy_base = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    h_pre = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
    da_base = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5

    ring_250 = create_nvfp4_amax_ring(device)
    ring_200 = create_nvfp4_amax_ring(device)

    # 4 consecutive T=16 steps saturate the 4-slot history window with T=16 scale
    for _ in range(4):
        _nvfp4_rotate_amax_ring_v1(ring_250)
        _nvfp4_rotate_amax_ring_v1(ring_200)
        nvfp4_single_load_quant_delayed(dy_base, ring_250, SITE_DY, headroom=DEFAULT_SITE_HEADROOMS[SITE_DY], fuse_mode=0, use_rht=True)
        nvfp4_single_load_quant_delayed(dy_base, ring_200, SITE_DY, headroom=2.00, fuse_mode=0, use_rht=True)
        nvfp4_single_load_quant_delayed(h_pre, ring_250, SITE_DH, da=da_base, headroom=DEFAULT_SITE_HEADROOMS[SITE_DH], fuse_mode=2, use_rht=True)
        nvfp4_single_load_quant_delayed(h_pre, ring_200, SITE_DH, da=da_base, headroom=2.00, fuse_mode=2, use_rht=True)

    # Now switch T=16 -> T=8: per-token gradient jumps 2.15x!
    _nvfp4_rotate_amax_ring_v1(ring_250)
    _nvfp4_rotate_amax_ring_v1(ring_200)
    dy_t8 = (dy_base.float() * 2.15).to(torch.bfloat16)
    da_t8 = (da_base.float() * 2.15).to(torch.bfloat16)

    _, sdy_r_250, _, sdy_c_250, _ = nvfp4_single_load_quant_delayed(
        dy_t8, ring_250, SITE_DY, headroom=DEFAULT_SITE_HEADROOMS[SITE_DY], fuse_mode=0, use_rht=True,
    )
    _, sdy_r_200, _, sdy_c_200, _ = nvfp4_single_load_quant_delayed(
        dy_t8, ring_200, SITE_DY, headroom=2.00, fuse_mode=0, use_rht=True,
    )
    assert (_unswizzle_e4m3_scales(sdy_r_250, M, K // 16) >= 448.0).sum().item() == 0
    assert (_unswizzle_e4m3_scales(sdy_c_250, K, M // 16) >= 448.0).sum().item() == 0
    # Confirm old 2.00x headroom WOULD clip on the exact same 2.15x T=16 -> T=8 jump!
    clipped_200_dy = (
        (_unswizzle_e4m3_scales(sdy_r_200, M, K // 16) >= 448.0).sum().item()
        + (_unswizzle_e4m3_scales(sdy_c_200, K, M // 16) >= 448.0).sum().item()
    )
    assert clipped_200_dy > 0

    _, sdh_r_250, _, sdh_c_250, _ = nvfp4_single_load_quant_delayed(
        h_pre, ring_250, SITE_DH, da=da_t8, headroom=DEFAULT_SITE_HEADROOMS[SITE_DH], fuse_mode=2, use_rht=True,
    )
    _, sdh_r_200, _, sdh_c_200, _ = nvfp4_single_load_quant_delayed(
        h_pre, ring_200, SITE_DH, da=da_t8, headroom=2.00, fuse_mode=2, use_rht=True,
    )
    assert (_unswizzle_e4m3_scales(sdh_r_250, M, K // 16) >= 448.0).sum().item() == 0
    assert (_unswizzle_e4m3_scales(sdh_c_250, K, M // 16) >= 448.0).sum().item() == 0
    clipped_200_dh = (
        (_unswizzle_e4m3_scales(sdh_r_200, M, K // 16) >= 448.0).sum().item()
        + (_unswizzle_e4m3_scales(sdh_c_200, K, M // 16) >= 448.0).sum().item()
    )
    assert clipped_200_dh > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_wave6a_unified_sr_seed_divergence_faketensor_autocast_and_cooldown() -> None:
    """Verify P0-1 public AutocastCUDA/FakeTensor, P0-3 unified SR counter, reset_nvfp4_amax_rings, & 0-recompile CD."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    # P0-1 static audit: ZERO private Autocast internals or Wave6* monkey-patch subclasses in nvfp4_mlp.py!
    src_code = "\n".join(ln for ln in inspect.getsource(nvfp4_mod).splitlines() if not ln.lstrip().startswith("#"))
    assert "_lib.impl" not in src_code
    assert "_ExcludeDispatchKeyGuard" not in src_code
    assert "_opoverload" not in src_code
    assert "__class__ =" not in src_code
    assert "_WAVE6_SR_STEP_COUNTER" not in src_code

    # P0-1: All 3 new custom ops live under `second_opt::` and support FakeTensorMode + AutocastCUDA!
    assert hasattr(torch.ops.second_opt, "nvfp4_single_load_delayed_v1")
    assert hasattr(torch.ops.second_opt, "nvfp4_rotate_amax_ring_v1")
    assert hasattr(torch.ops.second_opt, "fused_rmsnorm_nvfp4_w6_v1")

    M, K = 320, 512
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fx = torch.empty((M, K), device="cuda", dtype=torch.float32)
        fe = torch.empty((0,), device="cuda", dtype=torch.float32)
        fnw = torch.empty((K,), device="cuda", dtype=torch.float32)
        fring = torch.empty((NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS), device="cuda", dtype=torch.int32)

        assert _nvfp4_rotate_amax_ring_v1(fring) is None
        fq_r, fs_r, fq_c, fs_c, fsg = _nvfp4_single_load_delayed_v1(
            fx, fe, fring, SITE_W1, 1.25, 0, True, False, False, 0, True, True, False
        )
        assert fq_r.shape == (320, K // 2) and fq_r.dtype == torch.float4_e2m1fn_x2 and fq_r.is_contiguous()
        assert fs_r.shape == (384, (K // 64) * 4) and fs_r.dtype == torch.float8_e4m3fn and fs_r.is_contiguous()
        assert fq_c.shape == (K, 160) and fq_c.dtype == torch.float4_e2m1fn_x2 and fq_c.is_contiguous()
        assert fs_c.shape == (512, 5 * 4) and fs_c.dtype == torch.float8_e4m3fn and fs_c.is_contiguous()
        assert fsg.shape == (1,) and fsg.dtype == torch.float32

        fxs, frs, w6_qr, w6_sr, w6_qc, w6_sc, w6_sgr, w6_sgc = _fused_rmsnorm_nvfp4_w6_v1(
            fx, fx, fnw, 1e-6, True, True, True, True, True, True
        )
        assert fxs.shape == (M, K) and fxs.dtype == torch.bfloat16 and fxs.is_contiguous()
        assert frs.shape == (M,) and frs.dtype == torch.float32 and frs.is_contiguous()
        assert w6_qr.dtype == torch.float4_e2m1fn_x2 and w6_sr.dtype == torch.float8_e4m3fn
        assert w6_qc.dtype == torch.float4_e2m1fn_x2 and w6_sc.dtype == torch.float8_e4m3fn
        assert w6_sgr.dtype == torch.float32 and w6_sgc.dtype == torch.float32

    # Eager AutocastCUDA parity check: FP32 inputs cast to BF16 while RMSNorm weight stays strictly FP32!
    torch.manual_seed(804)
    x_fp32 = torch.randn(256, 512, device=device, dtype=torch.float32) * 0.5
    r_fp32 = torch.randn(256, 512, device=device, dtype=torch.float32) * 0.5
    # Fine FP32 weight (1.0 + 1e-3 cannot be represented exactly in BF16) to verify weight stays FP32 in autocast
    w_fp32 = torch.full((512,), 1.0 + 1e-3, device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_ac, rstd_ac, qr_ac, sr_ac, qc_ac, sc_ac, sgr_ac, sgc_ac = _fused_rmsnorm_nvfp4_w6_v1(
            x_fp32, r_fp32, w_fp32, 1e-6, True, True, True, True, True, True
        )
    assert xs_ac.dtype == torch.bfloat16 and rstd_ac.dtype == torch.float32
    expected_sgr = (1.0 + 1e-3) * (512.0 ** 0.5) / nvfp4_mod.NVFP4_MAX_PRODUCT
    assert abs(float(sgr_ac.item()) - expected_sgr) < 1e-7

    # P0-3: Unified single SR counter across _nvfp4_single_load_delayed_v1(..., auto_sr=True) & _nvfp4_quant_dual_auto_sr_v1
    x_sr = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.7
    empty = x_sr.new_empty((0,))
    ring_sr = create_nvfp4_amax_ring(device)
    # Seed ring once cleanly
    nvfp4_single_load_quant_delayed(x_sr, ring_sr, SITE_DY, headroom=2.50, use_rht=True, use_sr=False)

    seed_nvfp4_sr_rank(rank=0, base_seed=123)
    c0_before = nvfp4_mod._SR_STEP_COUNTER
    q_r0_s123_a, *_ = _nvfp4_single_load_delayed_v1(
        x_sr, empty, ring_sr, SITE_DY, 2.50, 0, True, True, True, 0, True, False, False
    )
    c0_after_delayed = nvfp4_mod._SR_STEP_COUNTER
    assert c0_after_delayed != c0_before
    # Auto-SR op must advance the exact same unified counter!
    _nvfp4_quant_dual_auto_sr_v1(x_sr, empty, 0, True, True, True, False)
    assert nvfp4_mod._SR_STEP_COUNTER != c0_after_delayed

    # Re-seeding identical (rank=0, base_seed=123) reproduces bit-exact identical output
    seed_nvfp4_sr_rank(rank=0, base_seed=123)
    q_r0_s123_b, *_ = _nvfp4_single_load_delayed_v1(
        x_sr, empty, ring_sr, SITE_DY, 2.50, 0, True, True, True, 0, True, False, False
    )
    assert torch.equal(q_r0_s123_a.view(torch.uint8), q_r0_s123_b.view(torch.uint8))

    # Different rank diverges; different base_seed diverges
    seed_nvfp4_sr_rank(rank=1, base_seed=123)
    q_r1_s123, *_ = _nvfp4_single_load_delayed_v1(
        x_sr, empty, ring_sr, SITE_DY, 2.50, 0, True, True, True, 0, True, False, False
    )
    seed_nvfp4_sr_rank(rank=0, base_seed=456)
    q_r0_s456, *_ = _nvfp4_single_load_delayed_v1(
        x_sr, empty, ring_sr, SITE_DY, 2.50, 0, True, True, True, 0, True, False, False
    )
    assert not torch.equal(q_r0_s123_a.view(torch.uint8), q_r1_s123.view(torch.uint8))
    assert not torch.equal(q_r0_s123_a.view(torch.uint8), q_r0_s456.view(torch.uint8))

    # reset_nvfp4_amax_rings + automatic reset inside set_nvfp4_enabled(model, True) + 0-recompile cooldown
    blocks = nn.ModuleList([
        VOSHybridBlock(
            d_model=512, d_ff=1024, kind="G", l_cache=(4, 16, 16),
            mlp_type="relu2", head_dim=128, rope_mode="2d_spatial",
        )
        for _ in range(4)
    ]).to(device)
    model = nn.Module()
    model.blocks = blocks  # type: ignore[assignment]
    fp8_cfg = FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False)
    for blk in blocks:
        replace_linear_with_fp8(blk, fp8_cfg)
    enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=256, min_dim=512, use_rht=True, use_bwd_sr=True)

    # Populate rings and mark seeded on enabled blocks[0..2]
    for i in range(3):
        ring = blocks[i].mlp._nvfp4_amax_ring
        ring.fill_(_f32_to_i32(2.0))
        mark_nvfp4_amax_ring_seeded(ring, 0xFF)
    assert reset_nvfp4_amax_rings(model) == 3
    for i in range(3):
        ring = blocks[i].mlp._nvfp4_amax_ring
        assert int(ring.abs().sum().item()) == 0
        assert nvfp4_mod._RING_SEEDED_MASK.get(nvfp4_mod._ring_key(ring), 0) == 0

    # Re-populate, then disable -> re-enable via set_nvfp4_enabled: True MUST auto-reset rings!
    for i in range(3):
        ring = blocks[i].mlp._nvfp4_amax_ring
        ring.fill_(_f32_to_i32(3.0))
        mark_nvfp4_amax_ring_seeded(ring, 0xFF)
    assert set_nvfp4_enabled(model, False) == 3
    assert set_nvfp4_enabled(model, True) == 3
    for i in range(3):
        ring = blocks[i].mlp._nvfp4_amax_ring
        assert int(ring.abs().sum().item()) == 0
        assert nvfp4_mod._RING_SEEDED_MASK.get(nvfp4_mod._ring_key(ring), 0) == 0

    # Zero-recompile cooldown verification: compiled helper surrounding eager VOSHybridBlock toggles NVFP4 with 0 recompiles!
    torch._dynamo.reset()
    compiled_tail = torch.compile(lambda t: F.gelu(t) + 0.1 * t, fullgraph=True)
    x_cd = torch.randn(1, 512, 512, device=device, dtype=torch.bfloat16)
    r_cd = torch.randn(1, 512, 512, device=device, dtype=torch.bfloat16)

    def _run_step() -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = blocks[0]._apply_norm2_mlp(x_cd, r_cd, 0.0)
            return compiled_tail(y)

    # Warm up compiled_tail with NVFP4 active
    _run_step().float().square().mean().backward()
    frames_after_warmup = int(torch._dynamo.utils.counters["frames"]["total"])

    # Cooldown: disable NVFP4 -> run -> re-enable NVFP4 -> run: MUST incur 0 Dynamo recompiles!
    set_nvfp4_enabled(model, False)
    assert not can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_cd)
    _run_step().float().square().mean().backward()
    set_nvfp4_enabled(model, True)
    assert can_use_fused_add_rmsnorm_nvfp4_mlp(blocks[0].norm2, blocks[0].mlp, x_cd)
    _run_step().float().square().mean().backward()
    assert int(torch._dynamo.utils.counters["frames"]["total"]) == frames_after_warmup
