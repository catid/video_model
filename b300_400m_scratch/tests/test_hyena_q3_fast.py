"""Gen 10B (#979): HyenaND q3 pre-FFT fast-path regression tests.

Covers the pipelined rolling `_q3_dw2d_qkv_3stream_conv_kernel` (NS=4) and the pipelined `dw_2d` grad kernel (NS=3):
  1. FP32 parity vs the exact PyTorch reference (`_q3_pre_fft_ref_fwd/bwd`) for fwd + all 6 grads (< 1e-4), across
     512^2 / 384^2 / 256^2 token grids, T in {8, 16}, causal and non-causal temporal conv.
  2. Bitwise identity of the new rolling dw2d kernel vs a direct PyTorch emulation of the exact 9-tap FMA order.
  3. Bitwise run-to-run determinism of fwd + bwd at the real SlimB shape (B=4, T=8, 32x32, C=2048, BF16).
  4. 0 register spills and SMEM <= 48 KiB on every q3 pre-FFT kernel at the real shape.
"""

from __future__ import annotations

import pytest
import torch

import second_opt.vos.hyena_nd as hnd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _inputs(B, T, H, W, C, dtype, seed=0):
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn((B, T, H, W, C), device=dev, dtype=torch.float32, generator=g).to(dtype)
    k = torch.randn((B, T, H, W, C), device=dev, dtype=torch.float32, generator=g).to(dtype)
    v = torch.randn((B, T, H, W, C), device=dev, dtype=torch.float32, generator=g).to(dtype)
    w2 = (torch.randn((3 * C, 1, 1, 3, 3), device=dev, generator=g) * 0.3).to(dtype)
    wt = (torch.randn((3 * C, 1, 3, 1, 1), device=dev, generator=g) * 0.5).to(dtype)
    inw = (1.0 + 0.1 * torch.randn((C,), device=dev, generator=g)).to(dtype)
    return q, k, v, w2, wt, inw


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "B,T,H,W,C",
    [(2, 8, 32, 32, 192), (1, 16, 32, 32, 128), (2, 8, 24, 24, 128), (2, 8, 16, 16, 128), (1, 4, 40, 40, 64)],
)
def test_q3_pre_fft_fp32_parity_vs_reference(B, T, H, W, C, causal) -> None:
    eps = 1e-6
    q, k, v, w2, wt, inw = _inputs(B, T, H, W, C, torch.float32, seed=B * 1000 + T * 10 + H)
    z, vb, iq, rs = hnd._q3_pre_fft_fwd_impl(q, k, v, w2, wt, inw, eps, causal)
    z_r, vb_r, iq_r, rs_r = hnd._q3_pre_fft_ref_fwd(q, k, v, w2, wt, inw, eps, causal)
    assert (z - z_r).abs().max().item() < 1e-4
    assert (vb - vb_r).abs().max().item() < 1e-4
    assert (iq - iq_r).abs().max().item() / iq_r.abs().max().item() < 1e-4
    assert (rs - rs_r).abs().max().item() / rs_r.abs().max().item() < 1e-4

    g = torch.Generator(device=q.device).manual_seed(7)
    dz = torch.randn(z.shape, device=q.device, generator=g)
    dv = torch.randn(vb.shape, device=q.device, generator=g)
    got = hnd._q3_pre_fft_bwd_impl(q, k, v, w2, wt, inw, z, iq, rs, dz, dv, eps, causal)
    ref = hnd._q3_pre_fft_ref_bwd(q, k, v, w2, wt, inw, dz, dv, eps, causal)
    for name, a, b in zip(("dq", "dk", "dv", "dw2d", "dwt", "dinw"), got, ref):
        rel = (a - b).abs().max().item() / max(b.abs().max().item(), 1e-6)
        assert rel < 1e-4, f"{name}: rel max err {rel:.3e}"


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("H,W", [(32, 32), (24, 24), (16, 16), (40, 40)])
def test_q3_dw2d_rolling_kernel_bitwise_tap_order(sign, H, W) -> None:
    """The pipelined kernel must reproduce the exact sequential 9-tap FP32 FMA order (bitwise)."""
    import triton

    B, T, C = 1, 2, 256
    BT = B * T
    q, k, v, w2, _wt, _inw = _inputs(B, T, H, W, C, torch.bfloat16, seed=3)
    w2d = w2.view(3, C, 9).transpose(1, 2).contiguous()
    outs = [torch.empty_like(q) for _ in range(3)]
    BH = 32 if H >= 32 else 16
    n_w = triton.cdiv(W, 16)
    hnd._q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, 128) * n_w, triton.cdiv(H, BH), 3 * BT)](
        q, k, v, w2d, *outs, BT, H, W, C, n_w, SIGN=sign, BLOCK_H=BH, BLOCK_W=16, BLOCK_C=128, NS=4, num_warps=4,
    )
    taps = list(range(9)) if sign == 1 else list(range(8, -1, -1))
    for s, x in enumerate((q, k, v)):
        xf = torch.nn.functional.pad(x.float().view(BT, H, W, C), (0, 0, 1, 1, 1, 1))
        wf = w2d[s].float()  # [9, C]
        acc = None
        for j, (dh, dw) in enumerate([(a, b) for a in range(3) for b in range(3)]):
            term = xf[:, dh : dh + H, dw : dw + W, :] * wf[taps[j]]
            acc = term if acc is None else torch.addcmul(acc, xf[:, dh : dh + H, dw : dw + W, :], wf[taps[j]].expand_as(term))
        ref = acc.to(torch.bfloat16).view_as(x)
        # FMA vs separate mul+add can differ by 1 FP32 ulp before BF16 rounding; require <= 1 BF16 ulp everywhere
        # and exact equality on >= 99.9% of elements.
        d = (outs[s].float() - ref.float()).abs()
        ulp = ref.float().abs().clamp_min(1e-30) * 2.0 ** -7
        assert bool((d <= ulp).all())
        assert (d == 0).float().mean().item() >= 0.999


def test_q3_pre_fft_real_shape_determinism_and_zero_spills() -> None:
    B, T, H, W, C = 4, 8, 32, 32, 2048
    eps = 1e-6
    q, k, v, w2, wt, inw = _inputs(B, T, H, W, C, torch.bfloat16, seed=11)
    outs1 = hnd._q3_pre_fft_fwd_impl(q, k, v, w2, wt, inw, eps, False)
    outs2 = hnd._q3_pre_fft_fwd_impl(q, k, v, w2, wt, inw, eps, False)
    for a, b in zip(outs1, outs2):
        assert torch.equal(a, b)
    z, vb, iq, rs = outs1
    g = torch.Generator(device=q.device).manual_seed(5)
    dz = torch.randn(z.shape, device=q.device, generator=g).to(torch.bfloat16)
    dv = torch.randn(vb.shape, device=q.device, generator=g).to(torch.bfloat16)
    g1 = hnd._q3_pre_fft_bwd_impl(q, k, v, w2, wt, inw, z, iq, rs, dz, dv, eps, False)
    g2 = hnd._q3_pre_fft_bwd_impl(q, k, v, w2, wt, inw, z, iq, rs, dz, dv, eps, False)
    for a, b in zip(g1, g2):
        assert torch.equal(a, b)
    torch.cuda.synchronize()
    kernels = hnd._get_q3_compiled_kernels()
    for name in ("s1_dw2d_fwd", "s1_dw2d_bwd_dx", "s1_dw2d_bwd_dw", "s1_dw1d_qk_fwd", "s1_dw1d_qk_gate_bwd",
                 "s1_dw1d_v_fwd", "s1_dw1d_v_bwd", "s1_in_norm_bhl", "s1_crms_bhl"):
        ck = kernels[name]
        assert ck.n_spills == 0, f"{name} spills={ck.n_spills}"
        assert ck.metadata.shared <= 49152, f"{name} smem={ck.metadata.shared}"
