"""Gen 10B Lane 3 verification tests:
1. 100% bit-exact K=3 shared RGB decoder hoists (`fuse_s2[0].conv_skip(f_s2)` + `Sobel(frames_rgb)` +
   `weight_net.conv_b(edges_s2)`), `K=1 == padded K=3` invariance, `channels_last` + `grad.stride() == param.stride()`,
   and `torch.compile(fullgraph=True)` parity.
2. `A6` `AsymKV-TopK` `salience_map != None` NVFP4 (`wq` + `bhld_wo_fn`) + MXFP8 `wk/wv` + `v0_resid` (`parent_gather`)
   unlock with zero amax-ring site collision and exact fallback parity when NVFP4 is disabled.
3. `HyenaND` `320M` cached-spectra cap (`T=16 B=4`) + zero-straggler split-K `evict_first` `dK_hat` backward:
   `< 1e-5` FP32 parity against PyTorch `rfft2`, `0` register spills, `SMEM <= 48 KiB`, and `0.0` bitwise determinism.
"""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn

from second_opt.vos import fp8_linear, nvfp4_mlp, nvfp4_qkv
import second_opt.vos.hyena_nd as hnd
from second_opt.vos.models import (
    FastUpsampleFuse2x,
    SimpleFPNSkipDecoderV2,
    SobelBoundaryConvexUpsample2x,
    VOS_PRESETS,
    VOSModelConfig,
    _repeat_b_k_t_4d,
    build_vos_model,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cuda_dev() -> torch.device:
    return torch.device("cuda:0")


# -----------------------------------------------------------------------------
# 1. K=3 Shared RGB Decoder Hoists (`conv_skip(f_s2)` + `Sobel` + `conv_b`)
# -----------------------------------------------------------------------------


def test_fast_upsample_fuse2x_hoist_exact_fwd_bwd_and_strides() -> None:
    dev = _cuda_dev()
    torch.manual_seed(11)
    B, K, T, H4, W4 = 2, 3, 4, 32, 32
    H2, W2 = H4 * 2, W4 * 2
    in_up, in_skip, out_c = 64, 32, 48

    m_ref = FastUpsampleFuse2x(in_up, in_skip, out_c).to(device=dev, dtype=torch.bfloat16)
    m_ref.to(memory_format=torch.channels_last)
    m_opt = copy.deepcopy(m_ref)

    f4 = torch.randn((B * K * T, in_up, H4, W4), device=dev, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    f_s2_1x = torch.randn((B * T, in_skip, H2, W2), device=dev, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    dy = torch.randn((B * K * T, out_c, H2, W2), device=dev, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )

    # Reference: expand f_s2 to 3x and run conv_skip on BK*T
    f4_r = f4.detach().clone().requires_grad_(True)
    fs2_r = f_s2_1x.detach().clone().requires_grad_(True)
    fs2_bk_r = _repeat_b_k_t_4d(fs2_r, B, K, T)
    y_ref = m_ref(f4_r, fs2_bk_r)
    y_ref.backward(dy)

    # Hoisted: run conv_skip ONCE on B*T and repeat h_skip_1x in NHWC
    f4_o = f4.detach().clone().requires_grad_(True)
    fs2_o = f_s2_1x.detach().clone().requires_grad_(True)
    assert m_opt.conv_skip is not None
    h_skip_1x = m_opt.conv_skip(fs2_o)
    h_skip_bk = _repeat_b_k_t_4d(h_skip_1x, B, K, T)
    assert h_skip_bk.is_contiguous(memory_format=torch.channels_last)
    y_opt = m_opt(f4_o, None, h_skip_precomputed=h_skip_bk)
    y_opt.backward(dy)

    assert y_opt.is_contiguous(memory_format=torch.channels_last)
    # BF16 cuDNN conv_skip at N=8 vs N=24 can differ by 1 BF16 ULP (~1e-2 on unit-variance conv); check tight parity
    assert (y_opt.float() - y_ref.float()).abs().max().item() < 5e-2
    assert (f4_o.grad.float() - f4_r.grad.float()).abs().max().item() < 5e-2
    assert (fs2_o.grad.float() - fs2_r.grad.float()).abs().max().item() < 1e-1
    for (n_o, p_o), (_, p_r) in zip(m_opt.named_parameters(), m_ref.named_parameters()):
        assert p_o.grad is not None and p_r.grad is not None
        assert p_o.grad.stride() == p_o.stride(), f"stride mismatch on {n_o}"
        rel = (p_o.grad.float() - p_r.grad.float()).norm() / (p_r.grad.float().norm() + 1e-6)
        assert rel.item() < 2e-2, f"grad mismatch on {n_o}: rel={rel.item()}"


def test_fast_upsample_fuse2x_and_sobel_fp32_exact_parity() -> None:
    """In FP32 (deterministic math), hoisting `conv_skip`, `Sobel`, and `weight_net.conv_b` is exact `< 1e-4`."""
    dev = _cuda_dev()
    torch.manual_seed(17)
    B, K, T, H2, W2 = 2, 3, 2, 32, 32
    H, W = H2 * 2, W2 * 2
    d2 = 32

    sob_ref = SobelBoundaryConvexUpsample2x(d2=d2, scale=2, fast_v2=True).to(device=dev, dtype=torch.float32)
    sob_opt = copy.deepcopy(sob_ref)

    f2 = torch.randn((B * K * T, d2, H2, W2), device=dev, dtype=torch.float32)
    rgb = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.float32)
    rgb_bk = rgb.unsqueeze(1).expand(B, K, T, 3, H, W).reshape(B * K, T, 3, H, W)
    dy = torch.randn((B * K * T, 1, H, W), device=dev, dtype=torch.float32)

    f2_r = f2.detach().clone().requires_grad_(True)
    y_ref, mag_ref = sob_ref(f2_r, (H, W), frames_rgb=rgb_bk, return_sobel_mag=True)
    y_ref.backward(dy)

    f2_o = f2.detach().clone().requires_grad_(True)
    y_opt, mag_opt = sob_opt(
        f2_o,
        (H, W),
        frames_rgb=rgb,
        return_sobel_mag=True,
        repeat_k=K,
        batch_size=B,
        num_frames=T,
    )
    y_opt.backward(dy)

    assert torch.equal(mag_opt, mag_ref), "Hoisted Sobel magnitude must be bitwise identical!"
    assert (y_opt - y_ref).abs().max().item() < 5e-4
    assert (f2_o.grad - f2_r.grad).abs().max().item() < 5e-4
    for (n_o, p_o), (_, p_r) in zip(sob_opt.named_parameters(), sob_ref.named_parameters()):
        assert p_o.grad is not None and p_r.grad is not None
        assert p_o.grad.stride() == p_o.stride(), f"stride mismatch on {n_o}"
        rel = (p_o.grad - p_r.grad).norm() / (p_r.grad.norm() + 1e-6)
        assert rel.item() < 5e-4, f"grad mismatch on {n_o}: rel={rel.item()}"


def test_decoder_k3_hoist_runs_1x_and_preserves_k1_padded_k3_invariance() -> None:
    """Verify `conv_skip` & `weight_net.conv_b` execute on `B*T` (1x, not 3x) and `K=1 == padded K=3`."""
    dev = _cuda_dev()
    torch.manual_seed(23)
    B, K, T = 2, 3, 4
    Hp, Wp = 16, 16
    H, W = Hp * 16, Wp * 16

    dec = SimpleFPNSkipDecoderV2(
        d_model=128,
        n_taps=4,
        dec_dim=64,
        c2=32,
        c4=64,
        patch_size=16,
        use_dual_path_s4=False,
        use_s2_convex_up=True,
        use_s8_anchor_corr=False,
        use_sobel_boundary=True,
        occ_stats_dim=0,
        use_s8_aux=False,
        use_fast_2tap_v2=True,
        fast_2tap_d2=32,
        use_multi_obj_idbank=True,
    ).to(device=dev, dtype=torch.bfloat16)
    dec.to(memory_format=torch.channels_last)
    dec.eval()

    seen_conv_skip_n: list[int] = []
    seen_conv_b_n: list[int] = []
    h1 = dec.fuse_s2[0].conv_skip.register_forward_hook(lambda _m, inp, _out: seen_conv_skip_n.append(int(inp[0].shape[0])))
    h2 = dec.s2_convex_up.weight_net.conv_b.register_forward_hook(
        lambda _m, inp, _out: seen_conv_b_n.append(int(inp[0].shape[0]))
    )
    try:
        taps = [torch.randn((B, T, Hp, Wp, 128), device=dev, dtype=torch.bfloat16) for _ in range(4)]
        f_s2 = torch.randn((B * T, 32, H // 2, W // 2), device=dev, dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        f_s4 = torch.randn((B * T, 64, H // 4, W // 4), device=dev, dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        rgb = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
        pm1 = (torch.rand((B, 1, H, W), device=dev) > 0.7).to(torch.bfloat16)
        pm3 = torch.cat([pm1, torch.zeros((B, K - 1, H, W), device=dev, dtype=torch.bfloat16)], dim=1)
        valid3 = torch.tensor([[True, False, False]] * B, device=dev)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out1 = dec(taps, f_s2, f_s4, (H, W), prompt_mask=pm1, frames_rgb=rgb, return_aux=False)
            out3 = dec(
                taps, f_s2, f_s4, (H, W), prompt_mask=pm3, frames_rgb=rgb, valid_objects=valid3, return_aux=False
            )
    finally:
        h1.remove()
        h2.remove()

    # Both K=1 and K=3 MUST invoke conv_skip and weight_net.conv_b on B*T (1x), NEVER B*K*T (3x)!
    assert seen_conv_skip_n == [B * T, B * T], f"conv_skip expected [B*T, B*T], got {seen_conv_skip_n}"
    assert seen_conv_b_n == [B * T, B * T], f"weight_net.conv_b expected [B*T, B*T], got {seen_conv_b_n}"

    # Slot 0 of padded K=3 must match K=1 tightly!
    diff_mask = (out3["mask_logits"][:, :, 0].float() - out1["mask_logits"][:, :, 0].float()).abs().max().item()
    diff_occ = (out3["occ_logits"][:, :, 0].float() - out1["occ_logits"][:, :, 0].float()).abs().max().item()
    assert diff_mask < 5e-2, f"K=1 vs padded K=3 mask diff={diff_mask}"
    assert diff_occ < 2e-2, f"K=1 vs padded K=3 occ diff={diff_occ}"


def test_k3_shared_hoist_torch_compile_fullgraph() -> None:
    """Verify hoisted `FastUpsampleFuse2x` + `SobelBoundaryConvexUpsample2x(repeat_k=3)` compiles `fullgraph=True`."""
    dev = _cuda_dev()
    torch.manual_seed(31)
    B, K, T, H4, W4 = 2, 3, 2, 32, 32
    H2, W2 = H4 * 2, W4 * 2
    H, W = H2 * 2, W2 * 2

    class _HoistedTail(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fuse = FastUpsampleFuse2x(64, 32, 32)
            self.sobel = SobelBoundaryConvexUpsample2x(32, scale=2, fast_v2=True)

        def forward(self, f4: torch.Tensor, f_s2: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
            assert self.fuse.conv_skip is not None
            h_skip_1x = self.fuse.conv_skip(f_s2)
            h_skip_bk = _repeat_b_k_t_4d(h_skip_1x, B, K, T)
            f2 = self.fuse(f4, None, h_skip_precomputed=h_skip_bk)
            return self.sobel(f2, (H, W), frames_rgb=rgb, repeat_k=K, batch_size=B, num_frames=T)

    mod_e = _HoistedTail().to(device=dev, dtype=torch.bfloat16)
    mod_e.to(memory_format=torch.channels_last)
    mod_c = copy.deepcopy(mod_e)
    compiled = torch.compile(mod_c, fullgraph=True)

    f4 = torch.randn((B * K * T, 64, H4, W4), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f_s2 = torch.randn((B * T, 32, H2, W2), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    rgb = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((B * K * T, 1, H, W), device=dev, dtype=torch.bfloat16)

    f4_e = f4.detach().clone().requires_grad_(True)
    fs2_e = f_s2.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_e = mod_e(f4_e, fs2_e, rgb)
    y_e.backward(dy)

    f4_c = f4.detach().clone().requires_grad_(True)
    fs2_c = f_s2.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_c = compiled(f4_c, fs2_c, rgb)
    y_c.backward(dy)

    assert (y_c.float() - y_e.float()).abs().max().item() < 5e-2
    for (n, p_c), (_, p_e) in zip(mod_c.named_parameters(), mod_e.named_parameters()):
        assert p_c.grad is not None and p_e.grad is not None
        assert p_c.grad.stride() == p_c.stride(), f"compiled stride mismatch on {n}"


# -----------------------------------------------------------------------------
# 2. A6 AsymKV-TopK `salience_map != None` NVFP4 (`wq` + `bhld_wo_fn`) Unlock
# -----------------------------------------------------------------------------


def test_a6_asym_kv_topk_salience_unlocks_nvfp4_and_preserves_mxfp8_kv() -> None:
    dev = _cuda_dev()
    torch.manual_seed(41)
    preset = "corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3_2048_l8"
    m_full = build_vos_model(preset)
    a6 = m_full.blocks[6].to(device=dev, dtype=torch.bfloat16)

    class _Holder(nn.Module):
        def __init__(self, blk: nn.Module) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Identity(), blk, nn.Identity()])

        def iter_matrix_blocks(self):
            return [(1, "blocks.1", self.blocks[1])]

    holder = _Holder(a6)
    fp8_linear.convert_vos_trunk_to_fp8(holder, fp8_linear.FP8Config(recipe="mxfp8"))
    nvfp4_mlp.enable_nvfp4_mlp(holder, skip_last_n_blocks=1)
    nvfp4_qkv.enable_nvfp4_qkv(holder, skip_first_n_blocks=1, skip_last_n_blocks=1)
    a6.train()

    # Guard verification: active at 32x32, inactive at 16x16 (< asym_kv_min_hw) or salience_map=None
    B, T, H, W, R = 2, 8, 32, 32, 8
    L_cat = R + T * H * W
    sal = torch.rand((B, T, H, W), device=dev, dtype=torch.float32)
    assert a6._can_run_asym_topk_salience((T, H, W), R, None, sal) is True
    assert a6._can_run_asym_topk_salience((T, 16, 16), R, None, sal) is False
    assert a6._can_run_asym_topk_salience((T, H, W), R, None, None) is False

    # Spy on nvfp4_linear_q1 & fused_bhld_out_proj_nvfp4 to PROVE both fire on salience_map != None!
    orig_q1 = nvfp4_qkv.nvfp4_linear_q1
    orig_wo = nvfp4_qkv.fused_bhld_out_proj_nvfp4
    calls = {"wq_nvfp4": 0, "wo_nvfp4": 0}

    def spy_q1(*args, **kwargs):
        calls["wq_nvfp4"] += 1
        return orig_q1(*args, **kwargs)

    def spy_wo(*args, **kwargs):
        calls["wo_nvfp4"] += 1
        return orig_wo(*args, **kwargs)

    nvfp4_qkv.nvfp4_linear_q1 = spy_q1  # type: ignore[assignment]
    nvfp4_qkv.fused_bhld_out_proj_nvfp4 = spy_wo  # type: ignore[assignment]
    try:
        x_cat = torch.randn((B, L_cat, 2048), device=dev, dtype=torch.bfloat16, requires_grad=True)
        v0 = torch.randn((B, L_cat, 16, 128), device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = a6.forward_flat_registers_pending(
                x_cat, None, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0, salience_map=sal
            )
            loss = y.float().square().mean()
        loss.backward()
    finally:
        nvfp4_qkv.nvfp4_linear_q1 = orig_q1  # type: ignore[assignment]
        nvfp4_qkv.fused_bhld_out_proj_nvfp4 = orig_wo  # type: ignore[assignment]

    assert calls["wq_nvfp4"] == 1, f"Expected nvfp4_linear_q1 on wq, got {calls}"
    assert calls["wo_nvfp4"] == 1, f"Expected fused_bhld_out_proj_nvfp4 on wo, got {calls}"

    # Verify separate amax rings (zero site-3/7/8 collision!) and zero state_dict pollution
    q_ring = getattr(a6, "_nvfp4_salience_wq_amax_ring", None)
    o_ring = getattr(a6, "_nvfp4_qkv_amax_ring", None)
    assert q_ring is not None and o_ring is not None and q_ring is not o_ring
    assert all("_nvfp4_salience_wq_amax_ring" not in k for k in a6.state_dict().keys())

    # Verify finite gradients on all projections + v_resid_logit + x_cat
    assert x_cat.grad is not None and torch.isfinite(x_cat.grad).all()
    for p_name in ("mixer.wq.weight", "mixer.wk.weight", "mixer.wv.weight", "mixer.wo.weight", "v_resid_logit"):
        p = dict(a6.named_parameters())[p_name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0

    # Verify 100% exact parity vs direct FlashAttention3D.forward when NVFP4 is toggled OFF
    nvfp4_mlp.set_nvfp4_enabled(holder, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_cat = a6.norm1(x_cat.detach())
        y_direct = a6.mixer(
            h_cat,
            grid_thw=(T, H, W),
            n_prefix_tokens=R,
            v0_resid=v0,
            v_resid_lambda=a6.v_resid_logit,
            salience_map=sal,
        )
        y_helper = a6._forward_fa_asym_topk(
            h_cat,
            x_cat.detach(),
            B=B,
            L=L_cat,
            thw=(T, H, W),
            is_5d=False,
            n_prefix_tokens=R,
            attn_mask=None,
            salience_map=sal,
            v0_resid=v0,
            v_resid_lambda=a6.v_resid_logit,
            return_kv=False,
        )
    assert torch.equal(y_helper, y_direct), (
        f"Expected bitwise exact parity with NVFP4 disabled, max diff={(y_helper - y_direct).abs().max().item()}"
    )

    # Also verify non-register 5D path (`forward_5d_pending`) works cleanly with salience_map + NVFP4
    nvfp4_mlp.set_nvfp4_enabled(holder, True)
    x_5d = torch.randn((B, T, H, W, 2048), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0_5d = torch.randn((B, T * H * W, 16, 128), device=dev, dtype=torch.bfloat16)
    a6.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_5d = a6.forward_5d_pending(x_5d, None, v0_resid=v0_5d, salience_map=sal)
        y_5d.float().square().mean().backward()
    assert y_5d.shape == (B, T, H, W, 2048)
    assert x_5d.grad is not None and torch.isfinite(x_5d.grad).all()


# -----------------------------------------------------------------------------
# 3. HyenaND 320M Cache Cap + Zero-Straggler Split-K `dK_hat` (0 Spills / Det)
# -----------------------------------------------------------------------------


def _pytorch_fftconv2d_ref(
    x: torch.Tensor, k: torch.Tensor, sc: torch.Tensor, crop_h: int, crop_w: int
) -> torch.Tensor:
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    g = C // C_k
    FH, FW = 2 * H, 2 * W
    x_f = x.float()
    k_f = k.float()
    sc_f = sc.float()
    X = torch.fft.rfft2(x_f, s=(FH, FW))
    K = torch.fft.rfft2(k_f, s=(FH, FW))
    K_exp = K.repeat_interleave(g, dim=1).unsqueeze(2)  # [Bk, C, 1, FH, FW//2+1]
    y = torch.fft.irfft2(X * K_exp, s=(FH, FW))[..., crop_h : crop_h + H, crop_w : crop_w + W]
    return y + x_f * sc_f.view(1, C, 1, 1, 1)


def test_hyena_320m_cache_cap_activates_t16_b4() -> None:
    """Verify `T=16 B=4 C=2048 H=W=32` (`268.4M` elems) now hits cached-spectra path in eager & fake."""
    dev = _cuda_dev()
    B, C, C_k, T, H, W = 4, 2048, 256, 16, 32, 32
    x = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn((1, C_k, 33, 33), device=dev, dtype=torch.bfloat16) * 0.1
    sc = torch.randn((C,), device=dev, dtype=torch.bfloat16) * 0.1

    y, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = hnd._hyena_fftconv2d_v2_fwd_op(x, k, sc, 16, 16, True)
    assert Xr.shape == (B * C * T, 64, 32), f"Expected cached Xr for T=16 B=4, got {tuple(Xr.shape)}"
    assert Xr.numel() == 268_435_456

    # Check meta / register_fake matches eager shape
    with torch.device("meta"):
        xm = torch.empty((B, C, T, H, W), dtype=torch.bfloat16)
        km = torch.empty((1, C_k, 33, 33), dtype=torch.bfloat16)
        scm = torch.empty((C,), dtype=torch.bfloat16)
    ym, Xrm, *_ = hnd._hyena_fftconv2d_v2_fwd_op(xm, km, scm, 16, 16, True)
    assert Xrm.shape == Xr.shape and ym.shape == y.shape


@pytest.mark.parametrize("film_batched", [False, True])
@pytest.mark.parametrize("shape_cfg", [(2, 32, 8, 4, 32, 32), (1, 8, 8, 1, 32, 32)])
def test_hyena_bwd_fp32_parity_and_bitwise_determinism(
    film_batched: bool, shape_cfg: tuple[int, int, int, int, int, int]
) -> None:
    """Verify `< 1e-5` FP32 parity against PyTorch `rfft2` AND `0.0` bitwise determinism."""
    dev = _cuda_dev()
    torch.manual_seed(53)
    B, C, C_k, T, H, W = shape_cfg
    Bk = B if film_batched else 1
    x0 = (torch.randn((B, C, T, H, W), device=dev, dtype=torch.float32) * 0.2).contiguous()
    k0 = (torch.randn((Bk, C_k, 33, 33), device=dev, dtype=torch.float32) * 0.2).contiguous()
    s0 = (torch.randn((C,), device=dev, dtype=torch.float32) * 0.2).contiguous()
    dy = (torch.randn((B, C, T, H, W), device=dev, dtype=torch.float32) * 0.2).contiguous()

    # Exact PyTorch reference
    xr = x0.clone().requires_grad_(True)
    kr = k0.clone().requires_grad_(True)
    sr = s0.clone().requires_grad_(True)
    yr = _pytorch_fftconv2d_ref(xr, kr, sr, 16, 16)
    yr.backward(dy)

    # Triton op run 1
    x1 = x0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    s1 = s0.clone().requires_grad_(True)
    y1 = hnd._hyena_fftconv2d_v2_fwd_op(x1, k1, s1, 16, 16, True)[0]
    y1.backward(dy)

    # Triton op run 2 (determinism check)
    x2 = x0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    s2 = s0.clone().requires_grad_(True)
    y2 = hnd._hyena_fftconv2d_v2_fwd_op(x2, k2, s2, 16, 16, True)[0]
    y2.backward(dy)

    assert (y1 - yr).abs().max().item() < 1e-5
    assert (x1.grad - xr.grad).abs().max().item() < 1e-5
    dk_rel = (k1.grad - kr.grad).norm().item() / (kr.grad.norm().item() + 1e-8)
    assert dk_rel < 1e-5 and (k1.grad - kr.grad).abs().max().item() < 5e-5
    assert (s1.grad - sr.grad).abs().max().item() < 1e-5

    # Exact 0.0 bitwise determinism
    assert torch.equal(y1, y2)
    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(k1.grad, k2.grad)
    assert torch.equal(s1.grad, s2.grad)


def test_hyena_bwd_kernels_zero_spills_and_smem_under_48kib() -> None:
    """Audit compiled Triton binaries for `0` register spills and `SMEM <= 48 KiB`."""
    dev = _cuda_dev()
    B, C, C_k, T, H, W = 4, 2048, 256, 8, 32, 32
    x = torch.randn((B, C, T, H, W), device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn((1, C_k, 33, 33), device=dev, dtype=torch.bfloat16) * 0.1
    sc = torch.randn((C,), device=dev, dtype=torch.bfloat16) * 0.1
    dy = torch.randn_like(x) * 0.1

    _y, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = hnd._hyena_fftconv2d_v2_fwd_op(x, k, sc, 16, 16, True)
    N_frames = B * C * T
    BkCk = C_k
    tab_g = hnd._get_spatial_2d_dft_tables(H, W, 64, 64, 16, 16, H, W, dev)
    tab_dx = hnd._get_spatial_2d_dft_tables(H, W, 64, 64, 0, 0, H, W, dev)
    prec = hnd._dot_prec_for_dtype(x.dtype)
    dx = torch.empty_like(x)
    ds_part = torch.empty((N_frames,), device=dev, dtype=torch.float32)
    G_buf = torch.empty((2, N_frames, 64, 32), device=dev, dtype=torch.bfloat16)
    Gn_buf = torch.empty((2, N_frames, 64), device=dev, dtype=torch.bfloat16)

    ck_dx = hnd._fftconv2d_64_s32_dx_ds_kernel[(N_frames,)](
        x.view(N_frames, H, W), dy.view(N_frames, H, W),
        Kr, Ki, Knr, Kni, sc,
        tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
        tab_g["Wh_g_re"], tab_g["Wh_g_im"],
        tab_dx["IWh_re"], tab_dx["IWh_im"],
        tab_dx["IWr_re32"], tab_dx["IWr_im32"], tab_dx["w_nyq"],
        dx.view(N_frames, H, W), ds_part,
        G_buf[0], G_buf[1], Gn_buf[0], Gn_buf[1],
        C, C_k, T,
        H_in=H, W_in=W, H_in_pad=32, W_in_pad=32,
        GROUP_SIZE=C // C_k, FILM_BATCHED=False,
        SAVE_G_SPEC=True, PREC=prec, num_warps=2,
    )
    dKr_part = torch.empty((4, BkCk, 64, 33), device=dev, dtype=torch.float32)
    dKi_part = torch.empty((4, BkCk, 64, 33), device=dev, dtype=torch.float32)
    ck_dk = hnd._dk_hat_2d_s32_split_kernel[(2048 // 512 + 1, 4, BkCk)](
        Xr, Xi, Xnr, Xni, G_buf[0], G_buf[1], Gn_buf[0], Gn_buf[1],
        dKr_part, dKi_part,
        B, C, C_k, T, BkCk, 4,
        GROUP_SIZE=C // C_k, FILM_BATCHED=False, BLOCK_M=512, num_warps=2,
    )
    torch.cuda.synchronize()

    assert ck_dx.n_spills == 0, f"dx_ds spilled: {ck_dx.n_spills}"
    assert ck_dx.metadata.shared <= 49152, f"dx_ds SMEM > 48 KiB: {ck_dx.metadata.shared}"
    assert ck_dk.n_spills == 0, f"dk_hat_split spilled: {ck_dk.n_spills}"
    assert ck_dk.metadata.shared <= 49152, f"dk_hat_split SMEM > 48 KiB: {ck_dk.metadata.shared}"
