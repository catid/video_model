"""Adversarial CPU & GB300 GPU verification suite for `S18 Pure Lossless` (`s18_corr_loss_640_fast.py`).

Covers all 3 silicon-proven pure-lossless pillars:
  1. `Hyena Q3 Pre-FFT` (`_s18_q3_dw2d_qkv_3stream_h4_hshift_kernel` + `_s18_q3_dw2d_qkv_dw_splitw_kernel` + `_s18_q3_dw1d_qk_gate_bf16ring_bwd_kernel`),
  2. `AnchorBwdWarp` Blackwell Split-C `128+64` 2D-TMA (`lse_col`, `fwd`, `bwd_dq`, `bwd_dk`),
  3. `AnchorCV2` Zero-Spill Pipelined Backward (`nw=8 ns=2` `bwd_dq` + `Q=32 K=64 nw=4 ns=3` `bwd_dk`),
plus static hygiene, `AutocastCUDA` FP64 preservation, `FakeTensorMode` non-aliasing, FP64 `gradcheck`,
400M meta order-invariance with `S17`/`Q2`, `fullgraph=True` compile, `0.0` determinism, and `0`-spill /
`SMEM <= 99 KiB` hardware audit across 100% of compiled S18 kernels.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import (
    anchor_bwd_warp_ref_fp64,
    anchor_cv_v2_ref_fp64,
    get_s18_compiled_kernels,
    patch_s18_corr_loss_640_fast,
    reset_s18_compiled_kernels,
    s18_hyena_q3_pre_fft,
    triton_anchor_bwd_warp_s18,
    triton_anchor_cv_s18,
    unpatch_s18_corr_loss_640_fast,
)
from second_opt.vos import corr_kernels as _ck
from second_opt.vos import hyena_nd as _hnd

_SRC_PATH = pathlib.Path(s18.__file__).resolve()


# =============================================================================
# 1. CPU Tests — Static Hygiene, Spec-Bits Bijection, FakeTensor, FP64 Gradcheck, 400M Meta
# =============================================================================


def test_static_hygiene_and_public_autocast_registration() -> None:
    src = _SRC_PATH.read_text(encoding="utf-8")
    for forbidden in ("class RMSNorm2D", "RMSNorm2D(", "TrunkCUDAGraph(", "_C._dispatch", "atomic_add", "second_opt::", "gb300_s17::"):
        assert forbidden not in src, f"Forbidden token {forbidden!r} found in {_SRC_PATH.name}"

    expected_ops = (
        "hyena_q3_pre_fft_fwd",
        "hyena_q3_pre_fft_bwd",
        "anchor_bwd_warp_fwd",
        "anchor_bwd_warp_bwd",
        "anchor_cv_s18_fwd",
        "anchor_cv_s18_bwd",
    )
    for op_name in expected_ops:
        pkt = getattr(torch.ops.gb300_s18, op_name)
        assert pkt is not None
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"gb300_s18::{op_name}", "AutocastCUDA"), (
            f"Missing AutocastCUDA impl for gb300_s18::{op_name}"
        )

    # Verify `_triton_spec_bits` exact bijection with `_triton_arg_spec_sig` and `-1` bailout on `int == 1`
    a_al = torch.empty((32,), dtype=torch.float32)
    a_un = a_al[1:]
    b_bf = torch.empty((32,), dtype=torch.bfloat16)
    b_u8 = torch.empty((32,), dtype=torch.uint8)
    samples = [
        (a_al, 16, 32, True, 1e-6),
        (a_un, 16, 32, True, 1e-6),
        (b_bf, 16, 32, True, 1e-6),
        (b_u8, 16, 32, True, 1e-6),
        (a_al, 15, 32, True, 1e-6),
        (a_al, 16, 1 << 32, True, 1e-6),
        (a_al, 16, (1 << 32) + 3, True, 1e-6),
        (a_al, 16, 32, False, 1e-6),
    ]
    sig_to_bits: dict[tuple[Any, ...], int] = {}
    bits_to_sig: dict[int, tuple[Any, ...]] = {}
    for rt in samples:
        sig = s18._triton_arg_spec_sig(rt)
        bits = s18._triton_spec_bits(rt)
        assert bits > 0
        if sig in sig_to_bits:
            assert sig_to_bits[sig] == bits
        else:
            sig_to_bits[sig] = bits
        if bits in bits_to_sig:
            assert bits_to_sig[bits] == sig
        else:
            bits_to_sig[bits] = sig

    # `int == 1` MUST bail out (`-1`), while `bool(True)` must NOT trigger `int == 1`!
    assert s18._triton_spec_bits((a_al, 1, 32)) == -1
    assert s18._triton_spec_bits((a_al, True, 32)) > 0


def test_fake_tensor_meta_non_aliasing_and_zero_size() -> None:
    with FakeTensorMode():
        B, T, H, W, C = 2, 4, 8, 8, 32
        N = H * W
        q5 = torch.empty((B, T, H, W, C), dtype=torch.bfloat16)
        k5 = torch.empty((B, T, H, W, C), dtype=torch.bfloat16)
        v5 = torch.empty((B, T, H, W, C), dtype=torch.bfloat16)
        w2d = torch.empty((3 * C, 1, 1, 3, 3), dtype=torch.float32)
        wt = torch.empty((3 * C, 1, 3, 1, 1), dtype=torch.float32)
        inw = torch.empty((C,), dtype=torch.float32)

        z_bhl, v_blh, iql2, rstd = s18._s18_hyena_q3_pre_fft_fwd_op(q5, k5, v5, w2d, wt, inw, 1e-6, False)
        assert z_bhl.shape == (B, C, T, H, W) and z_bhl.dtype == torch.bfloat16 and z_bhl.is_contiguous()
        assert v_blh.shape == (B, T, H, W, C) and v_blh.dtype == torch.bfloat16 and v_blh.is_contiguous()
        assert iql2.shape == (B, T, N) and iql2.dtype == torch.float32
        assert rstd.shape == (B, T, N) and rstd.dtype == torch.float32
        assert len({t.untyped_storage() for t in (z_bhl, v_blh, iql2, rstd)}) == 4

        grads_p1 = s18._s18_hyena_q3_pre_fft_bwd_op(
            q5, k5, v5, w2d, wt, inw, z_bhl, iql2, rstd, z_bhl, v_blh, 1e-6, True
        )
        assert [g.shape for g in grads_p1] == [q5.shape, k5.shape, v5.shape, w2d.shape, wt.shape, inw.shape]
        assert [g.dtype for g in grads_p1] == [q5.dtype, k5.dtype, v5.dtype, w2d.dtype, wt.dtype, inw.dtype]
        assert len({g.untyped_storage() for g in grads_p1}) == 6

        q4 = torch.empty((B, T, N, C), dtype=torch.bfloat16)
        k3 = torch.empty((B, N, C), dtype=torch.bfloat16)
        y3 = torch.empty((B, T, N), dtype=torch.float32)
        sc = torch.empty((1,), dtype=torch.float32)
        lc = torch.empty((B, T, N), dtype=torch.float32)

        pb1, lc1 = s18._s18_anchor_bwd_warp_fwd_op(q4, k3, y3, sc, lc, True)
        assert pb1.shape == (B, T, N) and lc1.shape == (0,)
        assert pb1.untyped_storage() != lc1.untyped_storage()

        pb2, lc2 = s18._s18_anchor_bwd_warp_fwd_op(q4, k3, y3, sc, sc, False)
        assert pb2.shape == (B, T, N) and lc2.shape == (B, T, N)
        assert pb2.untyped_storage() != lc2.untyped_storage()

        dq_bw, dk_bw, dsc_bw = s18._s18_anchor_bwd_warp_bwd_op(q4, k3, y3, sc, lc, pb1, pb1)
        assert dq_bw.shape == q4.shape and dk_bw.shape == k3.shape and dsc_bw.shape == (1,)
        assert len({t.untyped_storage() for t in (dq_bw, dk_bw, dsc_bw)}) == 3

        m0 = torch.empty((B, N, 2), dtype=torch.float32)
        fg = torch.empty((B, N), dtype=torch.uint8)
        hfg = torch.empty((B,), dtype=torch.uint8)
        hbg = torch.empty((B,), dtype=torch.uint8)
        coords = torch.empty((N, 2), dtype=torch.float32)
        zd = torch.empty((1,), dtype=torch.float32)

        for comp_fw in (True, False):
            for use_cyc in (True, False):
                outs = s18._s18_anchor_cv_fwd_op(
                    q4, k3, m0, fg, hfg, hbg, coords, zd, sc, True, comp_fw, use_cyc, use_cyc
                )
                assert outs[0].shape == (B, T, N, 2)
                assert outs[1].shape == ((B, T, N, C) if comp_fw else (0,))
                assert outs[10].shape == ((B, T, N) if use_cyc else (1,))
                assert len({t.untyped_storage() for t in outs}) == len(outs)
                bwd_outs = s18._s18_anchor_cv_bwd_op(
                    q4, k3, m0, fg, hfg, hbg, coords, sc,
                    outs[0], outs[1], outs[2], outs[3], outs[6], outs[7],
                    outs[8], outs[9], outs[10], outs[11], outs[12],
                    outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7],
                    True, comp_fw, use_cyc,
                )
                assert [t.shape for t in bwd_outs] == [q4.shape, k3.shape, (1,), (1,)]
                assert len({t.untyped_storage() for t in bwd_outs}) == 4

    # Zero-size real tensors on CPU (zero crash!)
    q0 = torch.empty((0, 2, 4, 4, 8), dtype=torch.float32)
    z0, v0 = s18_hyena_q3_pre_fft(
        q0, q0, q0,
        torch.empty((24, 1, 1, 3, 3)), torch.empty((24, 1, 3, 1, 1)), torch.ones(8), 1e-6, False,
    )
    assert z0.shape == (0, 8, 2, 4, 4) and v0.shape == (0, 2, 4, 4, 8)
    pb0 = triton_anchor_bwd_warp_s18(
        torch.empty((0, 2, 16, 8)), torch.empty((0, 16, 8)), torch.empty((0, 2, 16)), 10.0
    )
    assert pb0.shape == (0, 2, 16)


@pytest.mark.parametrize("causal", [False, True])
def test_fp64_gradcheck_pillar1_hyena_q3_pre_fft(causal: bool) -> None:
    torch.manual_seed(17 if causal else 11)
    B, T, H, W, C = 1, 3, 3, 4, 4
    q = torch.randn((B, T, H, W, C), dtype=torch.float64, requires_grad=True)
    k = torch.randn((B, T, H, W, C), dtype=torch.float64, requires_grad=True)
    v = torch.randn((B, T, H, W, C), dtype=torch.float64, requires_grad=True)
    w2d = torch.randn((3 * C, 1, 1, 3, 3), dtype=torch.float64, requires_grad=True)
    wt = torch.randn((3 * C, 1, 3, 1, 1), dtype=torch.float64, requires_grad=True)
    inw = torch.randn((C,), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda qq, kk, vv, ww2, wwt, iiw: s18_hyena_q3_pre_fft(qq, kk, vv, ww2, wwt, iiw, 1e-5, causal),
        (q, k, v, w2d, wt, inw),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_fp64_gradcheck_pillar2_anchor_bwd_warp() -> None:
    torch.manual_seed(23)
    B, T, N, C = 1, 2, 5, 4
    q = (torch.randn((B, T, N, C), dtype=torch.float64) * 0.3).requires_grad_(True)
    k = (torch.randn((B, N, C), dtype=torch.float64) * 0.3).requires_grad_(True)
    y = torch.rand((B, T, N), dtype=torch.float64)
    sc = torch.tensor([3.5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda qq, kk, ss: triton_anchor_bwd_warp_s18(qq, kk, y, ss, lse_col=None),
        (q, k, sc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    sim = torch.matmul(q.detach(), k.detach().unsqueeze(1).transpose(-1, -2)) * sc.detach()
    lc = torch.logsumexp(sim, dim=-2)
    assert torch.autograd.gradcheck(
        lambda qq, kk, ss: triton_anchor_bwd_warp_s18(qq, kk, y, ss, lse_col=lc),
        (q, k, sc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("has_dustbin,compute_f_warp,use_cycle", [(True, True, True), (False, False, False)])
def test_fp64_gradcheck_pillar3_anchor_cv(has_dustbin: bool, compute_f_warp: bool, use_cycle: bool) -> None:
    torch.manual_seed(31)
    B, T, H, W, C = 1, 2, 2, 3, 4
    N = H * W
    q = (torch.randn((B, T, N, C), dtype=torch.float64) * 0.3).requires_grad_(True)
    k = (torch.randn((B, N, C), dtype=torch.float64) * 0.3).requires_grad_(True)
    fg = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    sc = torch.tensor([2.5], dtype=torch.float64, requires_grad=True)
    zd = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)

    def _fn(qq, kk, ss, zz):
        out = triton_anchor_cv_s18(
            qq, kk, fg, zz if has_dustbin else None, ss,
            grid_hw=(H, W), compute_f_warp=compute_f_warp, use_dual_softmax_cycle=use_cycle,
        )
        parts = [out["p_warp"], out["u_flow"], out["u_fg_flow"], out["fg_bg_margin"], out["p_dust"], out["p_cycle"]]
        if compute_f_warp:
            parts.append(out["f_warp"])
        return tuple(parts)

    if has_dustbin:
        assert torch.autograd.gradcheck(_fn, (q, k, sc, zd), eps=1e-6, atol=1e-5, rtol=1e-4)
    else:
        assert torch.autograd.gradcheck(lambda qq, kk, ss: _fn(qq, kk, ss, zd), (q, k, sc), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_400m_meta_pure_lossless_and_order_invariance() -> None:
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
        patch_s17_stem_gdn2_640_fast,
        unpatch_s17_stem_gdn2_640_fast,
    )
    from second_opt.vos.models import AllPairsAnchorCostVolumeV2, build_vos_model

    orig_q3_fn = _hnd.hyena_q3_pre_fft
    orig_bw_fn = _ck.triton_anchor_bwd_warp
    try:
        for preset, exp_gn in (
            ("corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8", 16),
            ("corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8", 22),
        ):
            with torch.device("meta"):
                m_a = build_vos_model(preset, t_len=8, img_size=640, hyena_backend="triton", grad_checkpoint=False)
                m_b = build_vos_model(preset, t_len=8, img_size=640, hyena_backend="triton", grad_checkpoint=False)

            gn_before = sum(1 for mod in m_a.modules() if isinstance(mod, nn.GroupNorm))
            assert gn_before == exp_gn
            param_ids_before = {k: id(v) for k, v in m_a.named_parameters()}
            sd_keys_before = list(m_a.state_dict().keys())

            # Order A: Q2 -> S17 -> S18
            patch_mfbank_corr_q2_wave7(m_a)
            patch_s17_stem_gdn2_640_fast(m_a)
            rep1 = patch_s18_corr_loss_640_fast(m_a)
            assert rep1.patched_hyena_q3_pre_fft == 1
            assert rep1.eligible_hyena_modules == 2
            assert rep1.patched_anchor_bwd_warp == 1
            assert rep1.patched_anchor_cv == 2
            assert _hnd.hyena_q3_pre_fft is s18_hyena_q3_pre_fft
            assert _ck.triton_anchor_bwd_warp is triton_anchor_bwd_warp_s18

            # Idempotent 2nd call
            rep2 = patch_s18_corr_loss_640_fast(m_a)
            assert rep2.patched_anchor_cv == 0
            assert rep2.skipped_already_patched == 2

            # 100% pure lossless: GroupNorm intact, 0 RMSNorm2D, exact param IDs & state_dict keys
            assert sum(1 for mod in m_a.modules() if isinstance(mod, nn.GroupNorm)) == exp_gn
            assert sum(1 for mod in m_a.modules() if type(mod).__name__ == "RMSNorm2D") == 0
            assert {k: id(v) for k, v in m_a.named_parameters()} == param_ids_before
            assert list(m_a.state_dict().keys()) == sd_keys_before

            # Clean unpatch
            n_rest = unpatch_s18_corr_loss_640_fast(m_a)
            assert n_rest == 4  # 2 anchor_cv + 2 module hooks
            assert unpatch_s18_corr_loss_640_fast(m_a) == 0
            assert _hnd.hyena_q3_pre_fft is orig_q3_fn
            assert _ck.triton_anchor_bwd_warp is orig_bw_fn
            unpatch_s17_stem_gdn2_640_fast(m_a)

            # Order B: S18 -> Q2 -> S17 (Q2 must NOT clobber S18 AnchorCV2!)
            rep_b = patch_s18_corr_loss_640_fast(m_b)
            assert rep_b.patched_anchor_cv == 2
            patch_mfbank_corr_q2_wave7(m_b)
            patch_s17_stem_gdn2_640_fast(m_b)
            for mod in m_b.modules():
                if isinstance(mod, AllPairsAnchorCostVolumeV2):
                    assert getattr(mod, "_s18_acv_patched", False) is True
                    assert mod.forward.__func__ is s18._s18_anchor_cv_forward
            assert _hnd.hyena_q3_pre_fft is s18_hyena_q3_pre_fft
            assert _ck.triton_anchor_bwd_warp is triton_anchor_bwd_warp_s18

            unpatch_s18_corr_loss_640_fast(m_b)
            unpatch_s17_stem_gdn2_640_fast(m_b)
    finally:
        unpatch_s18_corr_loss_640_fast(None, restore_module_hooks=True)
        assert _hnd.hyena_q3_pre_fft is orig_q3_fn
        assert _ck.triton_anchor_bwd_warp is orig_bw_fn


# =============================================================================
# 2. GB300 GPU Tests — Parity, Determinism, Autocast/FP64, Hooks, Compile, 0-Spill Audit
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,C,dtype,causal",
    [
        (2, 8, 40, 40, 256, torch.bfloat16, False),   # 640^2 stride-16 (non-pow2 W=40)
        (2, 8, 32, 32, 256, torch.bfloat16, True),    # 512^2 causal (T_SHIFT=2)
        (2, 4, 24, 24, 192, torch.bfloat16, False),   # 384^2 C=192
        (1, 1, 1, 7, 67, torch.float32, False),       # equal_to_1 + H=1 + odd W, C
        (1, 2, 7, 13, 128, torch.float32, True),      # causal T=2 + odd H, W
        (1, 1, 5, 9, 64, torch.float32, True),        # causal T=1 edge case!
    ],
)
def test_gpu_pillar1_hyena_q3_pre_fft_parity_and_determinism(
    B: int, T: int, H: int, W: int, C: int, dtype: torch.dtype, causal: bool
) -> None:
    torch.manual_seed(101 + H + int(causal))
    dev = torch.device("cuda")
    q0 = (torch.randn((B, T, H, W, C), device=dev, dtype=dtype) * 0.25)
    k0 = (torch.randn((B, T, H, W, C), device=dev, dtype=dtype) * 0.25)
    v0 = (torch.randn((B, T, H, W, C), device=dev, dtype=dtype) * 0.25)
    w20 = (torch.randn((3 * C, 1, 1, 3, 3), device=dev, dtype=torch.float32) * 0.15)
    wt0 = (torch.randn((3 * C, 1, 3, 1, 1), device=dev, dtype=torch.float32) * 0.15)
    inw0 = (torch.randn((C,), device=dev, dtype=torch.float32) * 0.2 + 1.0)
    dz = torch.randn((B, C, T, H, W), device=dev, dtype=dtype) * 0.1
    dv = torch.randn((B, T, H, W, C), device=dev, dtype=dtype) * 0.1

    z_ref, v_ref, _, _ = _hnd._q3_pre_fft_ref_fwd(q0, k0, v0, w20, wt0, inw0, 1e-6, causal)
    g_ref = _hnd._q3_pre_fft_ref_bwd(q0, k0, v0, w20, wt0, inw0, dz, dv, 1e-6, causal)

    def _run_s18():
        qt = q0.clone().requires_grad_(True)
        kt = k0.clone().requires_grad_(True)
        vt = v0.clone().requires_grad_(True)
        w2t = w20.clone().requires_grad_(True)
        wtt = wt0.clone().requires_grad_(True)
        inwt = inw0.clone().requires_grad_(True)
        zo, vo = s18_hyena_q3_pre_fft(qt, kt, vt, w2t, wtt, inwt, 1e-6, causal)
        (zo * dz).sum().add((vo * dv).sum()).backward()
        return zo.detach(), vo.detach(), [t.grad.detach() for t in (qt, kt, vt, w2t, wtt, inwt)]

    z1, v1, g1 = _run_s18()
    z2, v2, g2 = _run_s18()

    # Exact 0.0 bitwise determinism (zero atomics!)
    assert torch.equal(z1, z2)
    assert torch.equal(v1, v2)
    for a, b in zip(g1, g2):
        assert torch.equal(a, b)

    # Also compare directly against upstream Triton `hyena_q3_pre_fft` (same BF16 transient staging!)
    qt_u = q0.clone().requires_grad_(True)
    kt_u = k0.clone().requires_grad_(True)
    vt_u = v0.clone().requires_grad_(True)
    w2t_u = w20.clone().requires_grad_(True)
    wtt_u = wt0.clone().requires_grad_(True)
    inwt_u = inw0.clone().requires_grad_(True)
    zu, vu = _hnd.hyena_q3_pre_fft(qt_u, kt_u, vt_u, w2t_u, wtt_u, inwt_u, 1e-6, causal)
    (zu * dz).sum().add((vu * dv).sum()).backward()
    g_up = [t.grad.detach() for t in (qt_u, kt_u, vt_u, w2t_u, wtt_u, inwt_u)]

    # Parity vs exact PyTorch oracle + tight drop-in parity vs upstream Triton Q3
    atol = 6e-2 if dtype == torch.bfloat16 else 2e-4
    rtol = 4e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(z1, z_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(v1, v_ref, atol=atol, rtol=rtol)
    assert torch.nn.functional.cosine_similarity(z1.float().flatten(), z_ref.float().flatten(), dim=0).item() > (0.9999 if dtype == torch.bfloat16 else 0.999999)
    for idx, (gs, gr, gu) in enumerate(zip(g1, g_ref, g_up)):
        cos_ref = torch.nn.functional.cosine_similarity(gs.float().flatten(), gr.float().flatten(), dim=0).item()
        cos_up = torch.nn.functional.cosine_similarity(gs.float().flatten(), gu.float().flatten(), dim=0).item()
        assert cos_ref > (0.9995 if dtype == torch.bfloat16 else 0.99999), f"Grad[{idx}] vs ref cos={cos_ref:.6f}"
        assert cos_up > (0.9999 if dtype == torch.bfloat16 else 0.999999), f"Grad[{idx}] vs upstream cos={cos_up:.6f}"
        rel_l2 = (gs.float() - gr.float()).norm().item() / max(gr.float().norm().item(), 1e-6)
        assert rel_l2 < (1e-2 if dtype == torch.bfloat16 else 1e-4), f"Grad[{idx}] rel_l2={rel_l2:.5f}"
        if dtype == torch.float32 or idx < 3:
            g_atol = 6e-2 if dtype == torch.bfloat16 else (1e-3 if idx >= 3 else 3e-4)
            g_rtol = 5e-2 if dtype == torch.bfloat16 else 2e-3
            torch.testing.assert_close(gs.float(), gr.float(), atol=g_atol, rtol=g_rtol)
        torch.testing.assert_close(
            gs.float(), gu.float(),
            atol=(6e-2 if idx >= 3 else 3e-2) if dtype == torch.bfloat16 else 3e-4,
            rtol=3e-2 if dtype == torch.bfloat16 else 1e-3,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_triton_hook_bypass_and_fp64_autocast_safety() -> None:
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(77)

    # 1. Live Triton launch_enter_hook MUST bypass `_TRITON_CK_CACHE` fast-run and fire!
    hook_hits: list[int] = []
    orig_hook = triton.knobs.runtime.launch_enter_hook
    q = torch.randn((2, 4, 8, 8, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q).detach().requires_grad_(True)
    v = torch.randn_like(q).detach().requires_grad_(True)
    w2 = torch.randn((192, 1, 1, 3, 3), device=dev, dtype=torch.float32, requires_grad=True)
    wt = torch.randn((192, 1, 3, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    inw = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)

    # Warm cache first without hook
    z_w, v_w = s18_hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, False)
    (z_w.sum() + v_w.sum()).backward()
    try:
        triton.knobs.runtime.launch_enter_hook = lambda _meta: hook_hits.append(1)
        assert s18._has_triton_hooks() is True
        q2 = q.detach().clone().requires_grad_(True)
        z_h, v_h = s18_hyena_q3_pre_fft(q2, k.detach(), v.detach(), w2.detach(), wt.detach(), inw.detach(), 1e-6, False)
        (z_h.sum() + v_h.sum()).backward()
        assert len(hook_hits) >= 2, f"Expected live Triton launch_enter_hook to fire, got {len(hook_hits)}"
    finally:
        triton.knobs.runtime.launch_enter_hook = orig_hook

    # 2. FP64 preservation under active CUDA BF16 autocast across ALL 3 pillars!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q64 = torch.randn((1, 2, 3, 4, 4), device=dev, dtype=torch.float64)
        z64, v64 = s18_hyena_q3_pre_fft(
            q64, q64, q64,
            torch.randn((12, 1, 1, 3, 3), device=dev, dtype=torch.float64),
            torch.randn((12, 1, 3, 1, 1), device=dev, dtype=torch.float64),
            torch.ones((4,), device=dev, dtype=torch.float64),
            1e-6,
            False,
        )
        assert z64.dtype == torch.float64 and v64.dtype == torch.float64

        qb64 = torch.randn((1, 2, 6, 4), device=dev, dtype=torch.float64)
        kb64 = torch.randn((1, 6, 4), device=dev, dtype=torch.float64)
        yb64 = torch.rand((1, 2, 6), device=dev, dtype=torch.float64)
        pb64 = triton_anchor_bwd_warp_s18(qb64, kb64, yb64, 5.0)
        assert pb64.dtype == torch.float64

        fg64 = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 0.0]], device=dev, dtype=torch.float64)
        cv64 = triton_anchor_cv_s18(qb64, kb64, fg64, 0.1, 5.0, grid_hw=(2, 3))
        assert cv64["p_warp"].dtype == torch.float64 and cv64["f_warp"].dtype == torch.float64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,N,C,dtype,pass_lse",
    [
        (2, 8, 1600, 192, torch.bfloat16, True),   # 640^2 C=192 Split-C 2D-TMA!
        (2, 8, 1600, 128, torch.bfloat16, False),  # 640^2 C=128 TMA + lse_col kernel!
        (2, 8, 1024, 192, torch.bfloat16, False),  # 512^2 C=192 TMA + lse_col kernel!
        (2, 4, 576, 192, torch.bfloat16, True),    # 384^2 C=192 TMA!
        (2, 4, 256, 256, torch.bfloat16, True),    # C=256 TMA!
        (2, 3, 77, 192, torch.bfloat16, False),    # Non-multiple-of-64 pointer fallback!
        (2, 3, 65, 96, torch.float32, True),       # FP32 non-pow2 C pointer fallback!
    ],
)
def test_gpu_pillar2_anchor_bwd_warp_tma_parity_and_determinism(
    B: int, T: int, N: int, C: int, dtype: torch.dtype, pass_lse: bool
) -> None:
    torch.manual_seed(202 + N + C)
    dev = torch.device("cuda")
    q0 = torch.randn((B, T, N, C), device=dev, dtype=dtype) * 0.12
    k0 = torch.randn((B, N, C), device=dev, dtype=dtype) * 0.12
    y = (torch.rand((B, T, N), device=dev, dtype=torch.float32) > 0.65).float()
    sc0 = torch.tensor([10.0], device=dev, dtype=torch.float32)
    dpb = torch.randn((B, T, N), device=dev, dtype=torch.float32) * 0.1

    with torch.no_grad():
        sim_ref = torch.matmul(q0.float(), k0.unsqueeze(1).float().transpose(-1, -2)) * sc0
        lc_nat = torch.logsumexp(sim_ref, dim=-2)

    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    sc_ref = sc0.clone().requires_grad_(True)
    pb_ref = anchor_bwd_warp_ref_fp64(q_ref, k_ref, y, sc_ref, lse_col=None)
    (pb_ref.float() * dpb).sum().backward()

    def _run_s18():
        qt = q0.clone().requires_grad_(True)
        kt = k0.clone().requires_grad_(True)
        sct = sc0.clone().requires_grad_(True)
        pb = triton_anchor_bwd_warp_s18(qt, kt, y, sct, lse_col=lc_nat if pass_lse else None)
        (pb.float() * dpb).sum().backward()
        return pb.detach(), qt.grad.detach(), kt.grad.detach(), sct.grad.detach()

    pb1, dq1, dk1, dsc1 = _run_s18()
    pb2, dq2, dk2, dsc2 = _run_s18()

    # Exact 0.0 bitwise determinism
    assert torch.equal(pb1, pb2)
    assert torch.equal(dq1, dq2)
    assert torch.equal(dk1, dk2)
    assert torch.equal(dsc1, dsc2)

    atol = 1.5e-2 if dtype == torch.bfloat16 else 5e-4
    rtol = 1.5e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(pb1.float(), pb_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dq1.float(), q_ref.grad.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk1.float(), k_ref.grad.float(), atol=atol * 2.0, rtol=rtol * 2.0)
    torch.testing.assert_close(dsc1.float(), sc_ref.grad.float(), atol=atol * 4.0, rtol=rtol * 2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,W,C,dtype,has_dustbin,compute_f_warp,use_cycle,mask_mode",
    [
        (2, 8, 40, 40, 192, torch.bfloat16, True, True, True, "mixed"),    # 640^2 mid_corr C=192 TMA!
        (2, 8, 40, 40, 128, torch.bfloat16, True, True, True, "mixed"),    # 640^2 corr_in C=128 TMA!
        (2, 4, 32, 32, 192, torch.bfloat16, True, False, True, "mixed"),   # 512^2 compute_f_warp=False!
        (2, 4, 24, 24, 192, torch.bfloat16, False, True, False, "mixed"),  # 384^2 no dustbin, no cycle!
        (2, 4, 16, 16, 256, torch.bfloat16, True, True, True, "mixed"),    # C=256 TMA!
        (2, 3, 7, 11, 192, torch.bfloat16, True, True, True, "mixed"),     # N=77 pointer fallback!
        (2, 4, 8, 8, 128, torch.float32, True, True, True, "empty_full"),  # FP32 + all-empty & all-fg!
    ],
)
def test_gpu_pillar3_anchor_cv_s18_parity_and_determinism(
    B: int, T: int, H: int, W: int, C: int, dtype: torch.dtype,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, mask_mode: str,
) -> None:
    torch.manual_seed(303 + H * 13 + C)
    dev = torch.device("cuda")
    N = H * W
    q0 = torch.randn((B, T, N, C), device=dev, dtype=dtype) * 0.12
    k0 = torch.randn((B, N, C), device=dev, dtype=dtype) * 0.12
    if mask_mode == "empty_full":
        fg = torch.zeros((B, N), device=dev, dtype=torch.float32)
        fg[1].fill_(1.0)
    else:
        fg = (torch.rand((B, N), device=dev, dtype=torch.float32) > 0.7).float()
        fg[:, 0] = 1.0
        fg[:, -1] = 0.0
    sc0 = torch.tensor([8.5], device=dev, dtype=torch.float32)
    zd0 = torch.tensor([0.3], device=dev, dtype=torch.float32)
    y_ds = (torch.rand((B, T, N), device=dev, dtype=torch.float32) > 0.7).float()

    w_pw = torch.randn((B, T, N, 2), device=dev, dtype=torch.float32) * 0.05
    w_fw = torch.randn((B, T, N, C), device=dev, dtype=torch.float32) * 0.05
    w_uf = torch.randn((B, T, N, 2), device=dev, dtype=torch.float32) * 0.05
    w_ufg = torch.randn((B, T, N, 2), device=dev, dtype=torch.float32) * 0.05
    w_mrg = torch.randn((B, T, N, 1), device=dev, dtype=torch.float32) * 0.05
    w_pd = torch.randn((B, T, N, 1), device=dev, dtype=torch.float32) * 0.05
    w_pc = torch.randn((B, T, N, 1), device=dev, dtype=torch.float32) * 0.05

    def _loss(out: dict[str, Any]) -> torch.Tensor:
        tot = (
            (out["p_warp"].float() * w_pw).sum()
            + (out["u_flow"].float() * w_uf).sum()
            + (out["u_fg_flow"].float() * w_ufg).sum()
            + (out["fg_bg_margin"].float() * w_mrg).sum()
            + (out["p_dust"].float() * w_pd).sum()
            + (out["p_cycle"].float() * w_pc).sum()
        )
        if compute_f_warp:
            tot = tot + (out["f_warp"].float() * w_fw).sum()
        return tot

    q_r = q0.clone().requires_grad_(True)
    k_r = k0.clone().requires_grad_(True)
    sc_r = sc0.clone().requires_grad_(True)
    zd_r = zd0.clone().requires_grad_(True)
    out_r = anchor_cv_v2_ref_fp64(
        q_r, k_r, fg, zd_r if has_dustbin else None, sc_r,
        grid_hw=(H, W), compute_f_warp=compute_f_warp, use_dual_softmax_cycle=use_cycle,
        return_aux_maps=True, target_masks_ds=y_ds,
    )
    _loss(out_r).backward()

    def _run_s18():
        qt = q0.clone().requires_grad_(True)
        kt = k0.clone().requires_grad_(True)
        sct = sc0.clone().requires_grad_(True)
        zdt = zd0.clone().requires_grad_(True)
        out = triton_anchor_cv_s18(
            qt, kt, fg, zdt if has_dustbin else None, sct,
            grid_hw=(H, W), compute_f_warp=compute_f_warp, use_dual_softmax_cycle=use_cycle,
            return_aux_maps=True, target_masks_ds=y_ds,
        )
        _loss(out).backward()
        return (
            out,
            qt.grad.detach(),
            kt.grad.detach(),
            sct.grad.detach(),
            zdt.grad.detach() if has_dustbin else None,
        )

    out1, dq1, dk1, dsc1, dzd1 = _run_s18()
    out2, dq2, dk2, dsc2, dzd2 = _run_s18()

    # Exact 0.0 bitwise determinism
    for k_name in ("p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle"):
        assert torch.equal(out1[k_name], out2[k_name])
    assert torch.equal(out1["aux_maps"]["p_bwd"], out2["aux_maps"]["p_bwd"])
    assert torch.equal(dq1, dq2) and torch.equal(dk1, dk2) and torch.equal(dsc1, dsc2)
    if has_dustbin:
        assert torch.equal(dzd1, dzd2)

    # Zero NaNs & exact parity
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    for k_name in ("p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle"):
        assert torch.isfinite(out1[k_name]).all()
        torch.testing.assert_close(out1[k_name].float(), out_r[k_name].float(), atol=atol, rtol=rtol)
    if compute_f_warp:
        torch.testing.assert_close(out1["f_warp"].float(), out_r["f_warp"].float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out1["aux_maps"]["p_bwd"].float(), out_r["aux_maps"]["p_bwd"].float(), atol=atol, rtol=rtol)

    for g_name, gs, gr in (("dq", dq1, q_r.grad), ("dk", dk1, k_r.grad)):
        assert torch.isfinite(gs).all()
        cos = torch.nn.functional.cosine_similarity(gs.float().flatten(), gr.float().flatten(), dim=0).item()
        assert cos > (0.999 if dtype == torch.bfloat16 else 0.99999), f"{g_name} cos={cos:.6f}"
    torch.testing.assert_close(dsc1.float(), sc_r.grad.float(), atol=atol * 5.0, rtol=rtol * 3.0)
    if has_dustbin:
        torch.testing.assert_close(dzd1.float(), zd_r.grad.float(), atol=atol * 3.0, rtol=rtol * 2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_fullgraph_compile_all_three_pillars() -> None:
    from second_opt.vos.models import AllPairsAnchorCostVolumeV2
    from second_opt.vos.regional_compile import _patch_anchor_cv_coords_for_compile

    dev = torch.device("cuda")
    torch.manual_seed(404)

    # 1. Pillar 1 fullgraph=True compile
    def _p1(q, k, v, w2, wt, inw):
        z, vo = s18_hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, False)
        return z.sum() + vo.sum()

    c_p1 = torch.compile(_p1, fullgraph=True, dynamic=False)
    q1 = torch.randn((2, 4, 16, 16, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn_like(q1).detach().requires_grad_(True)
    v1 = torch.randn_like(q1).detach().requires_grad_(True)
    w2 = torch.randn((192, 1, 1, 3, 3), device=dev, dtype=torch.float32, requires_grad=True)
    wt = torch.randn((192, 1, 3, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    inw = torch.ones((64,), device=dev, dtype=torch.float32, requires_grad=True)
    loss_p1 = c_p1(q1, k1, v1, w2, wt, inw)
    loss_p1.backward()
    assert q1.grad is not None and torch.isfinite(q1.grad).all()

    # 2. Pillar 2 fullgraph=True compile
    def _p2(q, k, y, sc):
        return triton_anchor_bwd_warp_s18(q, k, y, sc, lse_col=None).sum()

    c_p2 = torch.compile(_p2, fullgraph=True, dynamic=False)
    q2 = torch.randn((2, 4, 256, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.randn((2, 256, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y2 = torch.rand((2, 4, 256), device=dev, dtype=torch.float32)
    sc2 = torch.tensor([8.0], device=dev, dtype=torch.float32, requires_grad=True)
    loss_p2 = c_p2(q2, k2, y2, sc2)
    loss_p2.backward()
    assert q2.grad is not None and k2.grad is not None and sc2.grad is not None

    # 3. Pillar 3 AllPairsAnchorCostVolumeV2 fullgraph=True compile
    acv = AllPairsAnchorCostVolumeV2(feat_dim=192).to(dev)
    try:
        patch_s18_corr_loss_640_fast(acv)
        _patch_anchor_cv_coords_for_compile(acv)
        c_acv = torch.compile(acv, fullgraph=True, dynamic=False)
        phi = torch.randn((2, 4, 16, 16, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
        pm = (torch.rand((2, 1, 64, 64), device=dev, dtype=torch.float32) > 0.7).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = c_acv(phi, pm, compute_f_warp=True, return_corr_aux=True)
            loss = out["dense"].float().sum() + out["occ_stats"].float().sum()
        loss.backward()
        assert phi.grad is not None and torch.isfinite(phi.grad).all()
    finally:
        unpatch_s18_corr_loss_640_fast(acv)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_hardware_audit_zero_spills_and_smem_le_99k() -> None:
    """Every compiled S18 Triton kernel across all 3 pillars MUST have `n_spills == 0` and `SMEM <= 99 KiB`."""
    reset_s18_compiled_kernels()
    dev = torch.device("cuda")
    torch.manual_seed(505)

    # Exercise all 3 pillars on real 640^2 & 512^2 shapes (incl. C=512 16B-vec H4 & BC=256 dw2d_dw!)
    for H, W, C_hy in ((40, 40, 512), (32, 32, 256)):
        for causal in (False, True):
            q = torch.randn((2, 8, H, W, C_hy), device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn_like(q).detach().requires_grad_(True)
            v = torch.randn_like(q).detach().requires_grad_(True)
            w2 = torch.randn((3 * C_hy, 1, 1, 3, 3), device=dev, dtype=torch.float32, requires_grad=True)
            wt = torch.randn((3 * C_hy, 1, 3, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            inw = torch.ones((C_hy,), device=dev, dtype=torch.float32, requires_grad=True)
            z, vo = s18_hyena_q3_pre_fft(q, k, v, w2, wt, inw, 1e-6, causal)
            (z.float().sum() + vo.float().sum()).backward()

    for (Hp, Wp), C_c in (((40, 40), 192), ((40, 40), 128), ((32, 32), 192), ((7, 11), 192)):
        N = Hp * Wp
        q = torch.randn((2, 4, N, C_c), device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn((2, N, C_c), device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = torch.rand((2, 4, N), device=dev, dtype=torch.float32)
        sc = torch.tensor([10.0], device=dev, dtype=torch.float32, requires_grad=True)
        pb = triton_anchor_bwd_warp_s18(q, k, y, sc, lse_col=None)
        pb.float().sum().backward()

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        fg = (torch.rand((2, N), device=dev, dtype=torch.float32) > 0.7).float()
        fg[:, 0] = 1.0
        fg[:, -1] = 0.0
        out = triton_anchor_cv_s18(
            q2, k2, fg, 0.2, 10.0, grid_hw=(Hp, Wp), compute_f_warp=True, use_dual_softmax_cycle=True
        )
        (out["p_warp"].float().sum() + out["f_warp"].float().sum() + out["p_cycle"].float().sum()).backward()

    compiled = get_s18_compiled_kernels()
    assert len(compiled) >= 10, f"Expected >= 10 compiled S18 kernels, got {len(compiled)}: {list(compiled.keys())}"
    max_smem = 0
    for tag, ck in compiled.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        max_smem = max(max_smem, smem)
        assert spills == 0, f"Kernel {tag} spilled {spills} registers!"
        assert smem <= 99 * 1024, f"Kernel {tag} exceeded 99 KiB SMEM: {smem} bytes!"
    assert max_smem <= 99 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_e2e_s17_plus_s18_model_parity_and_ddp_strides() -> None:
    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7
    from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import (
        patch_s17_stem_gdn2_640_fast,
        unpatch_s17_stem_gdn2_640_fast,
    )
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp

    dev = torch.device("cuda")
    torch.manual_seed(606)

    def _build():
        return build_vos_model(
            "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
            t_len=4, img_size=640, hyena_backend="triton", grad_checkpoint=False,
        ).to(dev)

    m_s17 = _build()
    m_s18 = _build()
    m_s18.load_state_dict(m_s17.state_dict())

    B, T, H, W = 1, 4, 640, 640
    frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16) * 0.2
    prompt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
    prompt[:, :, H // 4 : H // 2, W // 4 : W // 2] = 1.0
    targets = prompt.unsqueeze(1).expand(B, T, 1, H, W).squeeze(2).contiguous()

    try:
        # Baseline: Q2 + S17
        patch_mfbank_corr_q2_wave7(m_s17)
        patch_s17_stem_gdn2_640_fast(m_s17)
        if hasattr(m_s17, "enable_channels_last_conv"):
            m_s17.enable_channels_last_conv()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out17 = m_s17(frames, prompt, return_aux=True)
            aux17 = _enrich_corr_aux_bwd_warp(out17["corr_aux"], targets)
            aux17_list = aux17 if isinstance(aux17, list) else [aux17]
            loss17 = out17["mask_logits"].float().pow(2).mean() + sum(a["p_bwd"].float().mean() for a in aux17_list)
        loss17.backward()

        # Candidate: Q2 + S17 + S18
        patch_mfbank_corr_q2_wave7(m_s18)
        patch_s17_stem_gdn2_640_fast(m_s18)
        patch_s18_corr_loss_640_fast(m_s18)
        if hasattr(m_s18, "enable_channels_last_conv"):
            m_s18.enable_channels_last_conv()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out18 = m_s18(frames, prompt, return_aux=True)
            aux18 = _enrich_corr_aux_bwd_warp(out18["corr_aux"], targets)
            aux18_list = aux18 if isinstance(aux18, list) else [aux18]
            loss18 = out18["mask_logits"].float().pow(2).mean() + sum(a["p_bwd"].float().mean() for a in aux18_list)
        loss18.backward()

        assert torch.isfinite(loss18)
        torch.testing.assert_close(loss18.float(), loss17.float(), atol=2e-2, rtol=2e-2)
        for (n1, p1), (n2, p2) in zip(m_s17.named_parameters(), m_s18.named_parameters()):
            assert n1 == n2
            assert (p1.grad is None) == (p2.grad is None)
            if p1.grad is not None and p2.grad is not None:
                assert torch.isfinite(p2.grad).all(), f"Non-finite grad in {n2}"
                assert p2.grad.stride() == p1.grad.stride(), f"DDP grad stride mismatch in {n2}"
    finally:
        unpatch_s18_corr_loss_640_fast(m_s18)
        unpatch_s17_stem_gdn2_640_fast(m_s18)
        unpatch_s17_stem_gdn2_640_fast(m_s17)


# -----------------------------------------------------------------------------
# #933-10: CPU / fallback inputs keep live AnchorCV2 semantics; compiled Q3 fallback backward works.
# -----------------------------------------------------------------------------


def test_s18_anchor_cv_fallback_delegates_to_live_forward_cpu() -> None:
    from second_opt.vos.models import AllPairsAnchorCostVolumeV2

    torch.manual_seed(0)
    mod = AllPairsAnchorCostVolumeV2(8)
    phi = torch.randn(1, 3, 4, 4, 8)
    prompt = (torch.rand(1, 1, 16, 16) > 0.6).float()
    ref = mod(phi, prompt, compute_f_warp=True, pre_normalized=False, return_corr_aux=True)
    try:
        s18.patch_s18_corr_loss_640_fast(mod, patch_hyena_q3_pre_fft=False, patch_anchor_bwd_warp=False, patch_anchor_cv=True)
        assert hasattr(mod, "_orig_s18_anchor_cv_forward")
        out = mod(phi, prompt, compute_f_warp=True, pre_normalized=False, return_corr_aux=True)
    finally:
        s18.unpatch_s18_corr_loss_640_fast(mod, restore_module_hooks=True)
    assert set(out) == set(ref)
    assert set(out["corr_aux"]) == set(ref["corr_aux"])  # incl. `sim` -> reverse corr supervision kept
    for k, v in ref.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(out[k], v), k


def test_s18_q3_pre_fft_fallback_backward_under_compile_cpu() -> None:
    torch.manual_seed(0)
    B, T, H, W, C = 1, 3, 2, 2, 4
    mk = lambda *s: torch.randn(*s, dtype=torch.float32, requires_grad=True)  # noqa: E731
    q, k, v = mk(B, T, H, W, C), mk(B, T, H, W, C), mk(B, T, H, W, C)
    w2, wt, inw = mk(3 * C, 1, 1, 3, 3), mk(3 * C, 1, 3, 1, 1), mk(C)
    args = (q, k, v, w2, wt, inw)

    def run(fn):  # noqa: ANN001, ANN202
        z, vv = fn(*args, 1e-6, False)
        return torch.autograd.grad((z.square().sum() + vv.square().sum()), args)

    g_eager = run(s18.s18_hyena_q3_pre_fft)
    torch._dynamo.reset()
    compiled = torch.compile(s18.s18_hyena_q3_pre_fft, fullgraph=True, backend=lambda gm, _ex: gm.forward)
    g_comp = run(compiled)
    for a, b in zip(g_eager, g_comp):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)
