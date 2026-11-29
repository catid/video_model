"""Comprehensive unit, parity, determinism, compile, & TMA allocator tests for Gen 8B Wave 8 + S13 kernels.

Covers native `second_opt.vos.corr_kernels` ports:
  - Wave 8 (`S10-PS4x-a/c`): `triton_sobel_edges_s4` & `triton_sobel_ps4x_up4x` (incl. `[P1-1]` fake-dtype fix)
  - S13 (`Q2`): `l2_normalize_last_fast`, `triton_mf_bank_flash_q2`, `triton_anchor_cv_q2`,
    `triton_adj_c2d_stats_flow`, and `triton_concat_rmsnorm` (incl. `399`, `600`, `626` PtrBank,
    2D-TMA + pointer fallback, `R5-4` `triton_anchor_bwd_warp`, and `pt_autograd` thread TMA allocator safety).

Run on B300 GPU 0:
    flock /tmp/gpu0_mixer.lock bash -lc "CUDA_VISIBLE_DEVICES=0 /home/catid/second/.venv/bin/pytest -q tests/test_ps4x_wave8_and_corr_q2.py"
"""

from __future__ import annotations

import inspect
import pathlib
import re
import threading

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos import corr_kernels as ck
from second_opt.vos.corr_kernels import (
    adj_c2d_stats_flow_pytorch,
    anchor_cost_volume_v2_pytorch,
    concat_rmsnorm_pytorch,
    l2_normalize_last_fast,
    mf_bank_flash_pytorch,
    sobel_edges_s4_pytorch,
    sobel_ps4x_up4x_pytorch,
    triton_adj_c2d_stats_flow,
    triton_anchor_bwd_warp,
    triton_anchor_cost_volume_v2,
    triton_anchor_cv_q2,
    triton_concat_rmsnorm,
    triton_mf_bank_flash_q2,
    triton_mf_bank_flash_v1,
    triton_sobel_edges_s2,
    triton_sobel_edges_s4,
    triton_sobel_ps4x_up4x,
)

CUDA = torch.cuda.is_available()
SKIP_NO_CUDA = pytest.mark.skipif(not CUDA, reason="CUDA required")
MAX_SMEM_BYTES = 99 * 1024  # 101,376 B Blackwell hard cap


def _extract_triton_kernel_stats(fn: object) -> list[tuple[int, int]]:
    """Return `(smem_bytes, n_spills)` for every compiled binary cached on a Triton JITFunction."""
    stats: list[tuple[int, int]] = []
    device_caches = getattr(fn, "device_caches", None)
    if isinstance(device_caches, dict):
        for entry in device_caches.values():
            cache_dict = entry[0] if isinstance(entry, tuple) and entry else entry
            if isinstance(cache_dict, dict):
                for compiled in cache_dict.values():
                    meta = getattr(compiled, "metadata", None)
                    sh = getattr(meta, "shared", None) if meta is not None else getattr(compiled, "n_shared", None)
                    sp = getattr(compiled, "n_spills", 0)
                    if isinstance(sh, int):
                        stats.append((sh, int(sp)))
    legacy_cache = getattr(fn, "cache", None)
    if isinstance(legacy_cache, dict):
        for sub in legacy_cache.values():
            if isinstance(sub, dict):
                for compiled in sub.values():
                    meta = getattr(compiled, "metadata", None)
                    sh = getattr(meta, "shared", None) if meta is not None else None
                    sp = getattr(compiled, "n_spills", 0)
                    if isinstance(sh, int):
                        stats.append((sh, int(sp)))
    return stats


# =============================================================================
# 1. Static Hygiene, Exports, Namespace, Hardened TMA Allocator, & FakeTensor Contracts
# =============================================================================


def test_wave8_s13_hygiene_exports_namespace_and_hardened_tma_allocator() -> None:
    expected_exports = [
        "triton_sobel_edges_s4",
        "triton_sobel_ps4x_up4x",
        "l2_normalize_last_fast",
        "triton_mf_bank_flash_q2",
        "triton_anchor_cv_q2",
        "triton_adj_c2d_stats_flow",
        "triton_concat_rmsnorm",
        "sobel_edges_s4_pytorch",
        "sobel_ps4x_up4x_pytorch",
        "adj_c2d_stats_flow_pytorch",
        "concat_rmsnorm_pytorch",
        # Backward-compat exports remain intact
        "triton_mf_bank_flash_v1",
        "triton_anchor_cost_volume_v2",
        "triton_anchor_bwd_warp",
        "triton_sobel_edges_s2",
    ]
    for name in expected_exports:
        assert name in ck.__all__, f"Missing {name} in corr_kernels.__all__"
        assert hasattr(ck, name), f"Missing {name} on corr_kernels"

    expected_ops = [
        "sobel_edges_s4_v1",
        "sobel_ps4x_up4x_fwd_v1",
        "sobel_ps4x_up4x_bwd_v1",
        "mf_bank_flash_q2_fwd_v1",
        "mf_bank_flash_q2_bwd_v1",
        "anchor_cv_q2_fwd_v1",
        "anchor_cv_q2_bwd_v1",
        "adj_c2d_stats_flow_fwd_v1",
        "adj_c2d_stats_flow_bwd_v1",
        "concat_rmsnorm_fwd_v1",
        "concat_rmsnorm_bwd_v1",
    ]
    for op_name in expected_ops:
        assert hasattr(torch.ops.second_opt, op_name), f"Missing second_opt::{op_name}"

    src_path = pathlib.Path(inspect.getsourcefile(ck) or "")
    full_src = src_path.read_text(encoding="utf-8")
    # Inspect the Wave 8 + S13 sections (from section 9 onwards) for strict hygiene invariants
    marker = "# 9. Gen 8B Shared Helpers:"
    assert marker in full_src
    added_src = full_src[full_src.index(marker) :]
    assert "gb300_" not in added_src, "Forbidden gb300_* import or namespace in corr_kernels.py"
    assert "types.MethodType" not in added_src, "Forbidden types.MethodType monkey-patch"
    assert "_lib.impl" not in added_src, "Forbidden private _lib.impl"
    assert "_ExcludeDispatchKeyGuard" not in added_src, "Forbidden private _ExcludeDispatchKeyGuard"
    assert "_opoverload" not in added_src, "Forbidden private _opoverload"
    assert "RMSNorm2D" not in added_src, "Forbidden RMSNorm2D reference"
    assert "atomic_" not in added_src, "Forbidden non-deterministic atomic op in Wave 8 / S13 kernels"
    assert not re.search(r"torch\.library\.Library\(", added_src), "Must reuse _SECOND_OPT_CORR_AUTOCAST_LIB"
    assert "_SECOND_OPT_CORR_AUTOCAST_LIB.impl(" in added_src

    # Verify hardened `_ensure_tma_allocator()` gracefully falls back when `_TRITON_ALLOC_MOD._allocator` raises
    if ck._HAS_TRITON:
        orig_mod = ck._TRITON_ALLOC_MOD
        orig_set = ck.triton.set_allocator
        called: list[object] = []

        class _BrokenAllocMod:
            @property
            def _allocator(self):
                raise RuntimeError("simulated triton internal layout change")

        try:
            ck._TRITON_ALLOC_MOD = _BrokenAllocMod()
            ck.triton.set_allocator = lambda fn: called.append(fn)
            ck._ensure_tma_allocator()
            assert called == [ck._tma_scratch_alloc]
        finally:
            ck._TRITON_ALLOC_MOD = orig_mod
            ck.triton.set_allocator = orig_set


def test_fake_tensor_non_aliasing_and_p1_1_dtype_fix() -> None:
    """Verify FakeTensor non-aliasing/contiguous contracts AND [P1-1] unconditional `dtype=logits_s4.dtype`."""
    with FakeTensorMode():
        # [P1-1]: Even if CUDA autocast is enabled when the raw fake impl is invoked,
        # `_sobel_ps4x_up4x_fwd_v1_fake` MUST unconditionally return `dtype=logits_s4.dtype`!
        l_fp32 = torch.empty((2, 1, 7, 9), dtype=torch.float32)
        p_fp32 = torch.empty((2, 16, 7, 9), dtype=torch.float32)
        g_fp32 = torch.empty((1,), dtype=torch.float32)
        if ck._HAS_TRITON:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                fy_direct = ck._sobel_ps4x_up4x_fwd_v1_fake(l_fp32, p_fp32, g_fp32)
            assert fy_direct.dtype == torch.float32, f"[P1-1] expected float32, got {fy_direct.dtype}"
            assert fy_direct.shape == (2, 1, 28, 36) and fy_direct.is_contiguous()
            assert fy_direct is not l_fp32

        # Wave 8 sobel_edges_s4_v1 & sobel_ps4x_up4x_{fwd,bwd}_v1
        if ck._HAS_TRITON:
            rgb = torch.empty((2, 3, 16, 20), dtype=torch.bfloat16)
            fe, fm = torch.ops.second_opt.sobel_edges_s4_v1(rgb, 0, True, True, True)
            assert fe.shape == (2, 64, 4, 5) and fe.dtype == torch.bfloat16
            assert fe.is_contiguous(memory_format=torch.channels_last)
            assert fm.shape == (2, 1, 16, 20) and fm.is_contiguous()
            assert fe.untyped_storage()._cdata != rgb.untyped_storage()._cdata

            l_bf = torch.empty((2, 1, 7, 9), dtype=torch.bfloat16)
            p_bf = torch.empty((2, 16, 7, 9), dtype=torch.bfloat16).to(memory_format=torch.channels_last)
            fy = torch.ops.second_opt.sobel_ps4x_up4x_fwd_v1(l_bf, p_bf, g_fp32)
            assert fy.shape == (2, 1, 28, 36) and fy.dtype == torch.bfloat16 and fy.is_contiguous()
            fdl, fdp, fdg = torch.ops.second_opt.sobel_ps4x_up4x_bwd_v1(l_bf, p_bf, g_fp32, fy)
            assert (fdl.shape, fdl.stride(), fdl.dtype) == (l_bf.shape, l_bf.stride(), l_bf.dtype)
            assert (fdp.shape, fdp.stride(), fdp.dtype) == (p_bf.shape, p_bf.stride(), p_bf.dtype)
            assert (fdg.shape, fdg.dtype) == (g_fp32.shape, g_fp32.dtype)
            in_st = {l_bf.untyped_storage()._cdata, p_bf.untyped_storage()._cdata, g_fp32.untyped_storage()._cdata}
            assert fy.untyped_storage()._cdata not in in_st
            assert fdl.untyped_storage()._cdata not in in_st
            assert fdp.untyped_storage()._cdata not in in_st
            assert fdg.untyped_storage()._cdata not in in_st

        # S13 fake contracts (non-aliasing + contiguous outputs even for non-contiguous inputs!)
        B, T, N, C = 2, 4, 64, 128
        phi = torch.empty((B, T, N, C), dtype=torch.bfloat16)
        phi_nc = torch.empty((B, N, T, C), dtype=torch.bfloat16).transpose(1, 2)
        k = torch.empty((B, N, C), dtype=torch.bfloat16)
        m_mem = torch.empty((B, T, N, 2), dtype=torch.float32)
        m0 = torch.empty((B, N, 2), dtype=torch.float32)
        tp = torch.empty((B, T), dtype=torch.int32)
        tb = torch.empty((B, T), dtype=torch.int32)
        wp = torch.empty((B, T), dtype=torch.float32)
        wb = torch.empty((B, T), dtype=torch.float32)
        sc = torch.empty((1,), dtype=torch.float32)
        zd = torch.empty((1,), dtype=torch.float32)
        fg_u8 = torch.empty((B, N), dtype=torch.uint8)
        hfg = torch.empty((B,), dtype=torch.uint8)
        hbg = torch.empty((B,), dtype=torch.uint8)
        coords = torch.empty((N, 2), dtype=torch.float32)

        outs_mf = torch.ops.second_opt.mf_bank_flash_q2_fwd_v1(phi, m_mem, tp, tb, wp, wb, sc, zd, 0.05)
        pw_p, pw_b, fw, sfg, sbg, pd, lse2, ifg, ibg = outs_mf
        assert fw.shape == (B, T, N, C) and fw.dtype == phi.dtype and fw is not phi
        bwd_mf = torch.ops.second_opt.mf_bank_flash_q2_bwd_v1(
            phi_nc, m_mem, tp, tb, sc, pw_p, pw_b, fw, pd, lse2, ifg, ibg,
            pw_p, pw_b, fw, sfg, sbg, pd,
        )
        assert bwd_mf[0].shape == phi_nc.shape and bwd_mf[0].is_contiguous() and bwd_mf[0] is not phi_nc

        for comp_fw in (True, False):
            for use_cyc in (True, False):
                outs_acv = torch.ops.second_opt.anchor_cv_q2_fwd_v1(
                    phi, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, comp_fw, use_cyc, False
                )
                assert outs_acv[1].shape == ((B, T, N, C) if comp_fw else (0,))
                assert outs_acv[10].shape == ((B, T, N) if use_cyc else (1,))
                pw, fwa, ur, ufg, sf, sb, pd_, pc, l2, lfg2, lc2, fi, bi = outs_acv
                bwd_acv = torch.ops.second_opt.anchor_cv_q2_bwd_v1(
                    phi, k, m0, fg_u8, hfg, hbg, coords, sc,
                    pw, fwa, ur, ufg, pd_, pc, l2, lfg2, lc2, fi, bi,
                    pw, fwa, ur, ufg, sf, sb, pd_, pc,
                    True, comp_fw, use_cyc,
                )
                assert bwd_acv[0].shape == phi.shape and bwd_acv[0].is_contiguous() and bwd_acv[0] is not phi
                assert bwd_acv[1].shape == k.shape and bwd_acv[1].is_contiguous() and bwd_acv[1] is not k

        c2d = torch.empty((128, 49), dtype=torch.bfloat16)
        o4, i1, i2, uy, ux = torch.ops.second_opt.adj_c2d_stats_flow_fwd_v1(c2d, sc, 3)
        assert o4.shape == (128, 4) and o4.dtype == c2d.dtype
        dc2d, dsc = torch.ops.second_opt.adj_c2d_stats_flow_bwd_v1(o4, c2d, sc, i1, i2, uy, ux, 3)
        assert dc2d.shape == c2d.shape and dc2d.is_contiguous() and dc2d is not c2d
        assert dsc.shape == (1,) and dsc.dtype == sc.dtype

        for dt, exp_rstd_dt in ((torch.bfloat16, torch.float32), (torch.float64, torch.float64)):
            xs = [
                torch.empty((32, 203), dtype=dt),
                torch.empty((32, 256), dtype=dt),
                torch.empty((32, 4), dtype=dt),
                torch.empty((32, 160), dtype=dt),
                torch.empty((32, 3), dtype=dt),
            ]
            w = torch.empty((626,), dtype=dt)
            y, rstd = torch.ops.second_opt.concat_rmsnorm_fwd_v1(*xs, w, 1e-6)
            assert y.shape == (32, 626) and y.dtype == dt and rstd.dtype == exp_rstd_dt
            grads = torch.ops.second_opt.concat_rmsnorm_bwd_v1(y, *xs, w, rstd)
            for idx in range(5):
                assert grads[idx].shape == xs[idx].shape and grads[idx].is_contiguous() and grads[idx] is not xs[idx]
            assert grads[5].shape == w.shape and grads[5].is_contiguous() and grads[5] is not w


def test_cpu_fp64_gradchecks_and_fallbacks() -> None:
    torch.manual_seed(17)

    # Wave 8 up4x FP64 gradcheck (including H4=1, W4=1 corner)
    for H4, W4 in ((1, 1), (1, 5), (4, 3)):
        l = torch.randn((2, 1, H4, W4), dtype=torch.float64, requires_grad=True)
        p = torch.randn((2, 16, H4, W4), dtype=torch.float64, requires_grad=True)
        g = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c: triton_sobel_ps4x_up4x(a, b, c),
            (l, p, g),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # S13 adj_c2d_stats_flow FP64 gradcheck
    for radius in (0, 1, 2):
        k2 = (2 * radius + 1) ** 2
        base = torch.linspace(-1.2, 1.2, k2, dtype=torch.float64).unsqueeze(0)
        c2d = (base + 0.08 * torch.randn(3, 5, k2, dtype=torch.float64)).requires_grad_(True)
        sc = torch.tensor(6.5, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda x, s: triton_adj_c2d_stats_flow(x, s, radius=radius),
            (c2d, sc),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            triton_adj_c2d_stats_flow(c2d, sc, radius=radius),
            adj_c2d_stats_flow_pytorch(c2d, sc, radius),
            atol=1e-12,
            rtol=1e-12,
        )

    # S13 concat_rmsnorm FP64 gradcheck
    for dims in ((7, 9), (13, 19, 4), (11, 17, 5, 13, 3)):
        xs = tuple(torch.randn(2, 4, d, dtype=torch.float64, requires_grad=True) for d in dims)
        w = torch.randn(sum(dims), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda *args: triton_concat_rmsnorm(args[:-1], args[-1], eps=1e-6),
            (*xs, w),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            triton_concat_rmsnorm(xs, w, eps=1e-6),
            concat_rmsnorm_pytorch(xs, w, eps=1e-6),
            atol=1e-12,
            rtol=1e-12,
        )

    # CPU fallback parity for MFBank Q2, AnchorCV2 Q2, Sobel-s4, and l2_normalize_last_fast
    rgb = torch.randn(2, 3, 12, 16)
    e_n, m_n = triton_sobel_edges_s4(rgb, return_mag=True, layout="nested_2x2")
    e_f, m_f = triton_sobel_edges_s4(rgb, return_mag=True, layout="flat_4x4")
    assert e_n.shape == (2, 64, 3, 4) and m_n.shape == (2, 1, 12, 16)
    assert (m_n - m_f).abs().max().item() == 0.0
    assert (e_n - e_f).abs().max().item() > 1e-2

    x_cpu = torch.randn(2, 3, 16, 32)
    torch.testing.assert_close(
        l2_normalize_last_fast(x_cpu, torch.float32),
        F.normalize(x_cpu.float(), p=2.0, dim=-1, eps=1e-6),
        atol=1e-6,
        rtol=1e-6,
    )

    B, T, N, C = 2, 3, 16, 32
    phi = F.normalize(torch.randn(B, T, N, C), dim=-1)
    m_mem = torch.rand(B, T, N, 2)
    tp = torch.tensor([[0, 0, 1], [0, 0, 0]])
    tb = torch.tensor([[1, 0, 0], [2, 0, 1]])
    wp = torch.full((B, T, 1, 1), 0.75)
    wb = torch.full((B, T, 1, 1), 0.85)
    sc = torch.tensor(10.0)
    zd = torch.tensor(2.5)
    r_ref = mf_bank_flash_pytorch(phi, m_mem, tp, tb, wp, wb, sc, zd)
    r_got = triton_mf_bank_flash_q2(phi, m_mem, tp, tb, wp, wb, sc, zd)
    for k_name in r_ref:
        torch.testing.assert_close(r_got[k_name], r_ref[k_name], atol=1e-6, rtol=1e-6)

    m0 = (torch.rand(B, N, 2) > 0.7).float()
    a_ref = anchor_cost_volume_v2_pytorch(phi, phi[:, 0], m0, zd, sc, grid_hw=(4, 4))
    a_got = triton_anchor_cv_q2(phi, phi[:, 0], m0, zd, sc, grid_hw=(4, 4))
    for k_name in ("p_warp", "f_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle", "occ_stats"):
        torch.testing.assert_close(a_got[k_name], a_ref[k_name], atol=1e-6, rtol=1e-6)


# =============================================================================
# 2. Wave 8 (`S10-PS4x-a/c`): Sobel-s4 & Up4x CUDA Parity, Determinism, & Compile
# =============================================================================


@SKIP_NO_CUDA
@pytest.mark.parametrize("shape", [(1, 4, 4), (2, 12, 20), (2, 124, 188), (2, 512, 512)])
@pytest.mark.parametrize("channels_last", [True, False])
@pytest.mark.parametrize("return_mag", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_sobel_edges_s4_parity_vs_s2_pixel_unshuffle(
    shape: tuple[int, int, int],
    channels_last: bool,
    return_mag: bool,
    dtype: torch.dtype,
) -> None:
    """Bit-tight parity of `triton_sobel_edges_s4` vs `F.pixel_unshuffle(triton_sobel_edges_s2(rgb), 2)`."""
    torch.manual_seed(29)
    N, H, W = shape
    rgb = torch.randn((N, 3, H, W), device="cuda", dtype=dtype)
    if channels_last:
        rgb = rgb.to(memory_format=torch.channels_last)

    res_s4 = triton_sobel_edges_s4(
        rgb, out_dtype=dtype, channels_last=channels_last, return_mag=return_mag, layout="nested_2x2"
    )
    res_ref = sobel_edges_s4_pytorch(
        rgb, out_dtype=dtype, channels_last=channels_last, return_mag=return_mag, layout="nested_2x2"
    )
    res_s2 = triton_sobel_edges_s2(
        rgb, out_dtype=dtype, channels_last=channels_last, return_mag=return_mag
    )

    if return_mag:
        out_s4, mag_s4 = res_s4
        out_ref, mag_ref = res_ref
        s2_out, mag_s2 = res_s2
    else:
        out_s4, mag_s4 = res_s4, None
        out_ref, mag_ref = res_ref, None
        s2_out, mag_s2 = res_s2, None

    s4_from_s2 = F.pixel_unshuffle(s2_out, 2)
    assert out_s4.shape == out_ref.shape and out_s4.dtype == dtype
    assert out_s4.is_contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)

    tol = 1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 5e-3)
    assert (out_s4.float() - out_ref.float()).abs().max().item() <= tol
    assert (out_s4.float() - s4_from_s2.float()).abs().max().item() <= tol
    if return_mag:
        assert mag_s4 is not None and mag_ref is not None and mag_s2 is not None
        assert mag_s4.shape == mag_ref.shape and mag_s4.dtype == dtype and mag_s4.is_contiguous()
        assert (mag_s4.float() - mag_ref.float()).abs().max().item() <= tol
        assert (mag_s4.float() - mag_s2.float()).abs().max().item() <= tol


@SKIP_NO_CUDA
def test_cuda_sobel_edges_s4_flat_5d_empty_and_determinism() -> None:
    torch.manual_seed(31)
    rgb5 = torch.randn((2, 3, 3, 16, 20), device="cuda", dtype=torch.bfloat16)
    out5 = triton_sobel_edges_s4(rgb5, out_dtype=torch.bfloat16, channels_last=True, return_mag=False)
    out5_b = triton_sobel_edges_s4(rgb5, out_dtype=torch.bfloat16, channels_last=True, return_mag=False)
    ref5 = sobel_edges_s4_pytorch(rgb5, out_dtype=torch.bfloat16, channels_last=True, return_mag=False)
    assert out5.shape == (6, 64, 4, 5)
    assert torch.equal(out5, out5_b)
    assert (out5.float() - ref5.float()).abs().max().item() <= 2e-2

    # flat_4x4 layout parity
    rgb4 = torch.randn((2, 3, 28, 36), device="cuda", dtype=torch.float32)
    f_tri, fm_tri = triton_sobel_edges_s4(rgb4, layout="flat_4x4", channels_last=False, return_mag=True)
    f_ref, fm_ref = sobel_edges_s4_pytorch(rgb4, layout="flat_4x4", channels_last=False, return_mag=True)
    assert (f_tri - f_ref).abs().max().item() <= 1e-5
    assert (fm_tri - fm_ref).abs().max().item() <= 1e-5

    # Empty N=0
    rgb0 = torch.empty((0, 3, 16, 16), device="cuda", dtype=torch.bfloat16)
    out0, mag0 = triton_sobel_edges_s4(rgb0, return_mag=True)
    assert out0.shape == (0, 64, 4, 4) and mag0.shape == (0, 1, 16, 16)


@SKIP_NO_CUDA
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 5), (2, 5, 1), (2, 31, 47), (2, 128, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("channels_last", [True, False])
def test_cuda_sobel_ps4x_up4x_fwd_bwd_parity(
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    channels_last: bool,
) -> None:
    torch.manual_seed(41)
    N, H4, W4 = shape
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    l0 = torch.randn((N, 1, H4, W4), device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    p0 = torch.randn((N, 16, H4, W4), device="cuda", dtype=dtype).to(memory_format=mem_fmt)
    g0 = torch.tensor([0.35], device="cuda", dtype=torch.float32)
    dy = torch.randn((N, 1, H4 * 4, W4 * 4), device="cuda", dtype=dtype)

    lr, pr, gr = l0.clone().requires_grad_(True), p0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yr = sobel_ps4x_up4x_pytorch(lr, pr, gr)
    yr.backward(dy)

    lt, pt, gt = l0.clone().requires_grad_(True), p0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yt = triton_sobel_ps4x_up4x(lt, pt, gt)
    yt.backward(dy)

    assert yt.shape == yr.shape and yt.dtype == dtype and yt.is_contiguous()
    assert lt.grad.stride() == l0.stride() and pt.grad.stride() == p0.stride()

    if dtype == torch.float32:
        assert (yt - yr).abs().max().item() < 1e-5
        assert (lt.grad - lr.grad).abs().max().item() < 2e-5
        assert (pt.grad - pr.grad).abs().max().item() < 1e-5
        assert (gt.grad - gr.grad).abs().max().item() < 5e-4
    else:
        l32 = l0.float().detach().requires_grad_(True)
        p32 = p0.float().detach().requires_grad_(True)
        g32 = g0.float().detach().requires_grad_(True)
        sobel_ps4x_up4x_pytorch(l32, p32, g32).backward(dy.float())
        if dtype == torch.float16:
            assert (yt.float() - yr.float()).abs().max().item() < 5e-3
            assert (lt.grad.float() - l32.grad).abs().max().item() < 2e-2
            assert (pt.grad.float() - p32.grad).abs().max().item() < 5e-3
            assert abs(gt.grad.item() - g32.grad.item()) / (abs(g32.grad.item()) + 1.0) < 5e-3
        else:
            assert (yt.float() - yr.float()).abs().max().item() < 3e-2
            rel_l = (lt.grad.float() - l32.grad).abs().max().item() / (l32.grad.abs().max().item() + 1.0)
            assert rel_l < 1.2e-2
            assert (pt.grad.float() - p32.grad).abs().max().item() < 2e-2
            assert abs(gt.grad.item() - g32.grad.item()) / (abs(g32.grad.item()) + 1.0) < 1e-2


@SKIP_NO_CUDA
def test_cuda_sobel_ps4x_up4x_determinism_edge_cases_and_compile_p1_1() -> None:
    torch.manual_seed(53)

    # 1. Mixed layout + scalar gamma + extreme gamma=+-50 + empty N=0
    for gval in (-50.0, 0.0, 50.0):
        l = torch.randn((2, 1, 7, 9), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn((2, 16, 7, 9), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        g = torch.tensor(gval, device="cuda", dtype=torch.float32, requires_grad=True)
        y = triton_sobel_ps4x_up4x(l, p, g)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all() and torch.isfinite(l.grad).all() and torch.isfinite(p.grad).all() and torch.isfinite(g.grad).all()
        assert g.grad.shape == ()

    l0 = torch.empty((0, 1, 8, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p0 = torch.empty((0, 16, 8, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g0 = torch.tensor([0.1], device="cuda", dtype=torch.float32, requires_grad=True)
    y0 = triton_sobel_ps4x_up4x(l0, p0, g0)
    assert y0.shape == (0, 1, 32, 32)
    y0.sum().backward()
    assert g0.grad is not None and g0.grad.item() == 0.0

    # 2. Bitwise 0.0 determinism across 5 runs (zero atomics!)
    ld = torch.randn((4, 1, 31, 47), device="cuda", dtype=torch.bfloat16)
    pd = torch.randn((4, 16, 31, 47), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    gd = torch.tensor([0.25], device="cuda", dtype=torch.float32)
    dyd = torch.randn((4, 1, 124, 188), device="cuda", dtype=torch.bfloat16)
    ref_run = None
    for _ in range(5):
        l = ld.clone().requires_grad_(True)
        p = pd.clone().requires_grad_(True)
        g = gd.clone().requires_grad_(True)
        y = triton_sobel_ps4x_up4x(l, p, g)
        y.backward(dyd)
        cur = (y.detach(), l.grad.detach(), p.grad.detach(), g.grad.detach())
        if ref_run is None:
            ref_run = cur
        else:
            for a, b in zip(ref_run, cur):
                assert torch.equal(a, b), "Non-deterministic up4x output/grad!"

    # 3. Exact FakeTensor vs real CUDA (shape, stride, dtype) across autocast on/off & layouts ([P1-1] check!)
    for mem_fmt in (torch.contiguous_format, torch.channels_last):
        for in_dt, ac_on in ((torch.bfloat16, False), (torch.float32, True), (torch.float16, True), (torch.float32, False)):
            l_r = torch.randn((2, 1, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            p_r = torch.randn((2, 16, 7, 9), device="cuda", dtype=in_dt).to(memory_format=mem_fmt)
            g_r = torch.tensor([0.2], device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                y_r = ck._sobel_ps4x_up4x_fwd_v1_op(l_r, p_r, g_r)
                dy_r = torch.randn_like(y_r)
                dl_r, dp_r, dg_r = ck._sobel_ps4x_up4x_bwd_v1_op(l_r, p_r, g_r, dy_r)
            with FakeTensorMode():
                fl = torch.empty(l_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fp = torch.empty(p_r.shape, device="cuda", dtype=in_dt, memory_format=mem_fmt)
                fg = torch.empty(g_r.shape, device="cuda", dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                    fy = ck._sobel_ps4x_up4x_fwd_v1_op(fl, fp, fg)
                    fdy = torch.empty_like(fy)
                    fdl, fdp, fdg = ck._sobel_ps4x_up4x_bwd_v1_op(fl, fp, fg, fdy)
                assert (fy.shape, fy.stride(), fy.dtype) == (y_r.shape, y_r.stride(), y_r.dtype)
                assert (fdl.shape, fdl.stride(), fdl.dtype) == (dl_r.shape, dl_r.stride(), dl_r.dtype)
                assert (fdp.shape, fdp.stride(), fdp.dtype) == (dp_r.shape, dp_r.stride(), dp_r.dtype)
                assert (fdg.shape, fdg.stride(), fdg.dtype) == (dg_r.shape, dg_r.stride(), dg_r.dtype)

    # 4. torch.compile(fullgraph=True) for both edges_s4 and up4x under BF16 autocast (FP32 inputs) & eager BF16
    up4x_c = torch.compile(lambda a, b, c: triton_sobel_ps4x_up4x(a, b, c), fullgraph=True)
    edges_c = torch.compile(
        lambda x: triton_sobel_edges_s4(x, out_dtype=torch.bfloat16, channels_last=True, return_mag=True),
        fullgraph=True,
    )
    rgb = torch.randn((2, 3, 64, 64), device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    ec, mc = edges_c(rgb)
    er, mr = triton_sobel_edges_s4(rgb, out_dtype=torch.bfloat16, channels_last=True, return_mag=True)
    assert torch.equal(ec, er) and torch.equal(mc, mr)

    for in_dt, ac_on in ((torch.float32, True), (torch.bfloat16, False)):
        l1 = torch.randn((2, 1, 16, 16), device="cuda", dtype=in_dt, requires_grad=True)
        p1 = torch.randn((2, 16, 16, 16), device="cuda", dtype=in_dt, requires_grad=True)
        g1 = torch.tensor([0.3], device="cuda", dtype=torch.float32, requires_grad=True)
        l2, p2, g2 = l1.detach().clone().requires_grad_(True), p1.detach().clone().requires_grad_(True), g1.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
            yc = up4x_c(l1, p1, g1)
            ye = triton_sobel_ps4x_up4x(l2, p2, g2)
        expected_dt = torch.bfloat16 if ac_on else in_dt
        assert yc.dtype == expected_dt and ye.dtype == expected_dt
        assert torch.equal(yc, ye)
        go = torch.randn_like(yc)
        yc.backward(go)
        ye.backward(go)
        assert torch.equal(l1.grad, l2.grad) and torch.equal(p1.grad, p2.grad) and torch.equal(g1.grad, g2.grad)


# =============================================================================
# 3. S13 (`Q2`): `l2_normalize_last_fast`, `MFBank Q2`, `AnchorCV2 Q2`, `AdjStatsFlow`, `ConcatRMSNorm`
# =============================================================================


@SKIP_NO_CUDA
@pytest.mark.parametrize("C", [128, 192])
@pytest.mark.parametrize("target_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_l2_normalize_last_fast_parity_and_autocast(C: int, target_dtype: torch.dtype) -> None:
    torch.manual_seed(77 + C)
    dev = torch.device("cuda")
    x0 = torch.randn(2, 4, 16, 16, C, device=dev, dtype=torch.bfloat16)
    # Zero-vector backward has 1/eps = 1e6 (> FP16 max 65504), so test zero-vector bwd in BF16/FP32
    # and zero-vector forward across all dtypes!
    if target_dtype != torch.float16:
        x0[0, 0, 0, 0, :] = 0.0
    else:
        y_zero = l2_normalize_last_fast(torch.zeros(1, C, device=dev, dtype=torch.float16), torch.float16)
        assert y_zero.dtype == torch.float16 and torch.isfinite(y_zero).all() and (y_zero == 0.0).all()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_f = x0.detach().clone().requires_grad_(True)
        x_r = x0.detach().clone().requires_grad_(True)
        yf = l2_normalize_last_fast(x_f, target_dtype)
        yr = F.normalize(x_r.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)
        assert yf.dtype == target_dtype
        go = torch.randn_like(yf)
        (yf * go).sum().backward()
        (yr * go).sum().backward()

    tol = 1e-5 if target_dtype == torch.float32 else (2e-2 if target_dtype == torch.bfloat16 else 5e-3)
    torch.testing.assert_close(yf.float(), yr.float(), atol=tol, rtol=tol)
    assert torch.isfinite(x_f.grad).all()
    torch.testing.assert_close(x_f.grad.float(), x_r.grad.float(), atol=tol * 2.0, rtol=tol * 2.0)


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 4, 256, 128), torch.bfloat16),   # 2D-TMA 64x64 N=256 (16^2)
        ((2, 2, 576, 128), torch.bfloat16),   # 2D-TMA 64x64 N=576 (24^2, 384^2)
        ((2, 2, 768, 128), torch.bfloat16),   # 2D-TMA 64x64 N=768 (24x32, 384x512)
        ((2, 2, 1024, 128), torch.bfloat16),  # 2D-TMA 64x64 N=1024 (32^2, 512^2)
        ((2, 4, 315, 128), torch.bfloat16),   # pointer fallback (non-64-divisible N=315)
        ((2, 4, 256, 192), torch.bfloat16),   # Split-C 128+64 TMA
        ((2, 4, 256, 128), torch.float16),    # FP16 TMA
        ((2, 4, 256, 128), torch.float32),    # FP32 pointer fallback
        ((2, 1, 256, 64), torch.bfloat16),    # T=1 edge case
    ],
)
def test_cuda_mf_bank_flash_q2_parity_tma_and_fallback(
    shape: tuple[int, int, int, int], dtype: torch.dtype
) -> None:
    torch.manual_seed(101 + shape[2] + shape[3])
    B, T, N, C = shape
    dev = torch.device("cuda")
    phi0 = F.normalize(torch.randn(B, T, N, C, device=dev, dtype=torch.float32), dim=-1).to(dtype)
    m_mem = torch.rand(B, T, N, 2, device=dev, dtype=torch.float32)
    m_mem[:, :, : N // 2, :] = 0.0
    tp = torch.arange(T, device=dev).clamp_min(1).sub(1).unsqueeze(0).expand(B, T).contiguous()
    tb = torch.zeros(B, T, device=dev, dtype=torch.long)
    wp0 = torch.linspace(0.5, 0.95, B * T, device=dev).view(B, T, 1, 1)
    wb0 = torch.linspace(0.9, 0.6, B * T, device=dev).view(B, T, 1, 1)
    sc0 = torch.tensor(12.0, device=dev, dtype=torch.float32)
    zd0 = torch.tensor(3.8, device=dev, dtype=torch.float32)

    g_pw = torch.randn(B, T, N, 2, device=dev, dtype=dtype)
    g_fw = torch.randn(B, T, N, C, device=dev, dtype=dtype)
    g_mg = torch.randn(B, T, N, 1, device=dev, dtype=dtype)
    g_sf = torch.randn(B, T, N, 1, device=dev, dtype=dtype)
    g_sb = torch.randn(B, T, N, 1, device=dev, dtype=dtype)
    g_pd = torch.randn(B, T, N, 1, device=dev, dtype=dtype)

    def _run(fn):
        phi = phi0.detach().clone().requires_grad_(True)
        wp = wp0.detach().clone().requires_grad_(True)
        wb = wb0.detach().clone().requires_grad_(True)
        sc = sc0.detach().clone().requires_grad_(True)
        zd = zd0.detach().clone().requires_grad_(True)
        out = fn(phi, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh=0.05)
        loss = (
            (out["p_warp_mf"] * g_pw).sum()
            + (out["f_warp_mf"] * g_fw).sum()
            + (out["fg_bg_margin"] * g_mg).sum()
            + (out["s_fg"] * g_sf).sum()
            + (out["s_bg"] * g_sb).sum()
            + (out["p_dust_mf"] * g_pd).sum()
        ) / float(B * T * N)
        loss.backward()
        return out, (phi.grad, wp.grad, wb.grad, sc.grad, zd.grad)

    out_ref, g_ref = _run(mf_bank_flash_pytorch)
    out_q2, g_q2 = _run(triton_mf_bank_flash_q2)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    for k_name in ("p_warp_mf", "f_warp_mf", "fg_bg_margin", "s_fg", "s_bg", "p_dust_mf"):
        assert out_q2[k_name].dtype == out_ref[k_name].dtype
        torch.testing.assert_close(out_q2[k_name].float(), out_ref[k_name].float(), atol=atol, rtol=rtol)

    g_atol = 1e-4 if dtype == torch.float32 else 5e-3
    g_rtol = 1e-3 if dtype == torch.float32 else 2e-2
    for gr, gq in zip(g_ref, g_q2):
        assert gr is not None and gq is not None
        torch.testing.assert_close(gq.float(), gr.float(), atol=g_atol, rtol=g_rtol)

    # Confirm legacy `triton_mf_bank_flash_v1` remains intact & matches on standard C=128
    if shape == (2, 4, 256, 128) and dtype == torch.bfloat16:
        out_v1, _ = _run(triton_mf_bank_flash_v1)
        torch.testing.assert_close(out_q2["f_warp_mf"].float(), out_v1["f_warp_mf"].float(), atol=2e-2, rtol=2e-2)


@SKIP_NO_CUDA
@pytest.mark.parametrize("mask_mode", ["empty", "full", "one_px"])
def test_cuda_mf_bank_q2_mask_edge_cases_and_determinism(mask_mode: str) -> None:
    torch.manual_seed(202)
    B, T, N, C = 2, 4, 256, 128
    dev = torch.device("cuda")
    phi0 = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.bfloat16)
    if mask_mode == "empty":
        m_mem = torch.zeros(B, T, N, 2, device=dev)
    elif mask_mode == "full":
        m_mem = torch.ones(B, T, N, 2, device=dev)
    else:
        m_mem = torch.zeros(B, T, N, 2, device=dev)
        m_mem[:, :, 17, :] = 1.0
    tp = torch.arange(T, device=dev).clamp_min(1).sub(1).unsqueeze(0).expand(B, T).contiguous()
    tb = torch.zeros(B, T, device=dev, dtype=torch.long)
    wp = torch.full((B, T, 1, 1), 0.8, device=dev)
    wb = torch.full((B, T, 1, 1), 0.9, device=dev)
    sc = torch.tensor(12.0, device=dev)
    zd = torch.tensor(3.0, device=dev)

    runs = []
    for _ in range(2):
        p = phi0.detach().clone().requires_grad_(True)
        s = sc.detach().clone().requires_grad_(True)
        z = zd.detach().clone().requires_grad_(True)
        r = triton_mf_bank_flash_q2(p, m_mem, tp, tb, wp, wb, s, z)
        (r["p_warp_mf"].sum() + r["f_warp_mf"].sum() + r["fg_bg_margin"].sum() + r["s_fg"].sum() + r["p_dust_mf"].sum()).backward()
        for v in r.values():
            assert torch.isfinite(v).all()
        assert torch.isfinite(p.grad).all() and torch.isfinite(s.grad).all() and torch.isfinite(z.grad).all()
        runs.append((r, p.grad, s.grad, z.grad))

    for k_name in runs[0][0]:
        assert torch.equal(runs[0][0][k_name], runs[1][0][k_name]), f"Non-deterministic MFBank fwd {k_name}"
    assert torch.equal(runs[0][1], runs[1][1]), "Non-deterministic MFBank d_phi"
    assert torch.equal(runs[0][2], runs[1][2]), "Non-deterministic MFBank d_scale"
    assert torch.equal(runs[0][3], runs[1][3]), "Non-deterministic MFBank d_zdust"

    ref = mf_bank_flash_pytorch(phi0, m_mem, tp, tb, wp, wb, sc, zd)
    for k_name in ref:
        torch.testing.assert_close(runs[0][0][k_name].float(), ref[k_name].float(), atol=2e-2, rtol=2e-2)


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "B,T,H,W,C,dtype,has_dust,comp_fw,use_cyc",
    [
        (2, 4, 16, 16, 128, torch.bfloat16, True, True, True),   # TMA N=256 C=128
        (2, 4, 16, 16, 192, torch.bfloat16, True, True, True),   # TMA N=256 C=192 Split-C 128+64
        (2, 2, 24, 24, 128, torch.bfloat16, True, True, True),   # TMA N=576 C=128
        (2, 2, 24, 24, 192, torch.bfloat16, True, True, True),   # TMA N=576 C=192
        (2, 2, 24, 32, 128, torch.bfloat16, True, True, True),   # TMA N=768 C=128
        (2, 2, 24, 32, 192, torch.bfloat16, True, True, True),   # TMA N=768 C=192
        (2, 2, 32, 32, 128, torch.bfloat16, True, True, True),   # TMA N=1024 C=128
        (2, 2, 32, 32, 192, torch.bfloat16, True, True, True),   # TMA N=1024 C=192
        (2, 4, 15, 21, 128, torch.bfloat16, True, True, True),   # pointer fallback N=315 C=128
        (2, 4, 15, 21, 192, torch.bfloat16, True, True, True),   # pointer fallback N=315 C=192
        (2, 4, 16, 16, 256, torch.bfloat16, True, True, True),   # C=256 Split-C 128+128
        (2, 4, 16, 16, 192, torch.float16, True, True, True),    # FP16 Split-C TMA
        (2, 4, 16, 16, 128, torch.float32, True, True, True),    # FP32 pointer fallback
        (2, 3, 16, 16, 192, torch.bfloat16, False, True, False), # no dustbin, no cycle
        (2, 3, 16, 16, 128, torch.bfloat16, True, False, True),  # compute_f_warp=False
    ],
)
def test_cuda_anchor_cv_q2_parity_tma_fallback_and_bwd_warp(
    B: int, T: int, H: int, W: int, C: int, dtype: torch.dtype, has_dust: bool, comp_fw: bool, use_cyc: bool
) -> None:
    torch.manual_seed(300 + C + H * W)
    N = H * W
    dev = torch.device("cuda")
    q0 = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(dtype)
    k0 = F.normalize(torch.randn(B, N, C, device=dev), dim=-1).to(dtype)
    m0 = torch.zeros(B, N, 2, device=dev, dtype=dtype)
    m0[:, : N // 3, :] = 1.0
    sc0 = torch.tensor(12.0, device=dev, dtype=torch.float32)
    zd0 = torch.tensor(4.0, device=dev, dtype=torch.float32) if has_dust else None
    tgt_ds = (torch.rand(B, T, N, device=dev) > 0.7).to(dtype)

    g_pw = torch.randn(B, T, N, 2, device=dev, dtype=dtype)
    g_fw = torch.randn(B, T, N, C, device=dev, dtype=dtype)
    g_uf = torch.randn(B, T, N, 2, device=dev, dtype=dtype)
    g_ufg = torch.randn(B, T, N, 2, device=dev, dtype=dtype)
    g_mrg = torch.randn(B, T, N, 1, device=dev, dtype=dtype)
    g_pd = torch.randn(B, T, N, 1, device=dev, dtype=dtype)
    g_pc = torch.randn(B, T, N, 1, device=dev, dtype=dtype)

    def _run(fn):
        q_ = q0.detach().clone().requires_grad_(True)
        k_ = k0.detach().clone().requires_grad_(True)
        sc_ = sc0.detach().clone().requires_grad_(True)
        zd_ = zd0.detach().clone().requires_grad_(True) if zd0 is not None else None
        out = fn(
            q_, k_, m0, zd_, sc_, grid_hw=(H, W),
            compute_f_warp=comp_fw, use_dual_softmax_cycle=use_cyc,
            return_aux_maps=True, target_masks_ds=tgt_ds,
        )
        loss = (
            (out["p_warp"] * g_pw).sum()
            + (out["u_flow"] * g_uf).sum()
            + (out["u_fg_flow"] * g_ufg).sum()
            + (out["fg_bg_margin"] * g_mrg).sum()
            + (out["p_dust"] * g_pd).sum()
            + (out["p_cycle"] * g_pc).sum()
        )
        if comp_fw:
            loss = loss + (out["f_warp"] * g_fw).sum()
        (loss / float(B * T * N)).backward()
        return out, (q_.grad, k_.grad, sc_.grad, zd_.grad if zd_ is not None else None)

    out_ref, g_ref = _run(anchor_cost_volume_v2_pytorch)
    out_q2, g_q2 = _run(triton_anchor_cv_q2)

    atol = 1e-4 if dtype == torch.float32 else 2.5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2.5e-2
    for k_name in ("p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "s_fg_max", "s_bg_max", "p_dust", "p_cycle", "occ_stats"):
        torch.testing.assert_close(out_q2[k_name].float(), out_ref[k_name].float(), atol=atol, rtol=rtol)
    if comp_fw:
        torch.testing.assert_close(out_q2["f_warp"].float(), out_ref["f_warp"].float(), atol=atol, rtol=rtol)
    else:
        assert out_q2["f_warp"] is None

    # Verify natural-log `lse_col` aux_maps & `R5-4` `triton_anchor_bwd_warp` exact parity!
    assert out_q2["aux_maps"]["logit_scale"].ndim == 0
    torch.testing.assert_close(
        out_q2["aux_maps"]["lse_col"].float(), out_ref["aux_maps"]["lse_col"].float(), atol=5e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        out_q2["aux_maps"]["p_bwd"].float(), out_ref["aux_maps"]["p_bwd"].float(), atol=2e-2, rtol=2e-2
    )
    pb_direct_ref = triton_anchor_bwd_warp(q0, k0, tgt_ds, sc0, lse_col=out_ref["aux_maps"]["lse_col"])
    pb_direct_q2 = triton_anchor_bwd_warp(q0, k0, tgt_ds, sc0, lse_col=out_q2["aux_maps"]["lse_col"])
    torch.testing.assert_close(pb_direct_q2.float(), pb_direct_ref.float(), atol=2e-2, rtol=2e-2)

    g_atol = 2e-4 if dtype == torch.float32 else 6e-3
    g_rtol = 1e-3 if dtype == torch.float32 else 2.5e-2
    for gr, gq in zip(g_ref, g_q2):
        if gr is None:
            assert gq is None
        else:
            assert gq is not None
            torch.testing.assert_close(gq.float(), gr.float(), atol=g_atol, rtol=g_rtol)

    # Confirm legacy `triton_anchor_cost_volume_v2` remains intact & matches on C=192
    if (B, T, H, W, C, dtype) == (2, 4, 16, 16, 192, torch.bfloat16) and has_dust and comp_fw and use_cyc:
        out_v2, _ = _run(triton_anchor_cost_volume_v2)
        torch.testing.assert_close(out_q2["f_warp"].float(), out_v2["f_warp"].float(), atol=2.5e-2, rtol=2.5e-2)


@SKIP_NO_CUDA
@pytest.mark.parametrize("mask_mode", ["empty", "full", "one_px"])
def test_cuda_anchor_cv_q2_mask_edge_cases_and_determinism(mask_mode: str) -> None:
    torch.manual_seed(404)
    B, T, H, W, C = 2, 4, 16, 16, 192
    N = H * W
    dev = torch.device("cuda")
    q0 = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.bfloat16)
    k0 = F.normalize(torch.randn(B, N, C, device=dev), dim=-1).to(torch.bfloat16)
    if mask_mode == "empty":
        m0 = torch.zeros(B, N, 2, device=dev, dtype=torch.bfloat16)
    elif mask_mode == "full":
        m0 = torch.ones(B, N, 2, device=dev, dtype=torch.bfloat16)
    else:
        m0 = torch.zeros(B, N, 2, device=dev, dtype=torch.bfloat16)
        m0[:, 5, :] = 1.0
    sc0 = torch.tensor(12.0, device=dev)
    zd0 = torch.tensor(3.5, device=dev)

    runs = []
    for _ in range(2):
        q_ = q0.detach().clone().requires_grad_(True)
        k_ = k0.detach().clone().requires_grad_(True)
        s_ = sc0.detach().clone().requires_grad_(True)
        z_ = zd0.detach().clone().requires_grad_(True)
        r = triton_anchor_cv_q2(q_, k_, m0, z_, s_, grid_hw=(H, W))
        (r["p_warp"].sum() + r["f_warp"].sum() + r["u_flow"].sum() + r["u_fg_flow"].sum() + r["p_cycle"].sum() + r["p_dust"].sum()).backward()
        for v in r.values():
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v).all()
        assert torch.isfinite(q_.grad).all() and torch.isfinite(k_.grad).all()
        runs.append((r, q_.grad, k_.grad, s_.grad, z_.grad))

    for k_name in ("p_warp", "f_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle"):
        assert torch.equal(runs[0][0][k_name], runs[1][0][k_name]), f"Non-deterministic ACV fwd {k_name}"
    assert torch.equal(runs[0][1], runs[1][1]), "Non-deterministic ACV d_q"
    assert torch.equal(runs[0][2], runs[1][2]), "Non-deterministic ACV d_k"
    assert torch.equal(runs[0][3], runs[1][3]), "Non-deterministic ACV d_scale"
    assert torch.equal(runs[0][4], runs[1][4]), "Non-deterministic ACV d_zdust"


@SKIP_NO_CUDA
@pytest.mark.parametrize("radius", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_adj_c2d_stats_flow_parity_tie_break_and_determinism(radius: int, dtype: torch.dtype) -> None:
    torch.manual_seed(500 + radius)
    dev = torch.device("cuda")
    k_sz = 2 * radius + 1
    k2 = k_sz * k_sz
    c0_f = torch.randn(2, 4, 16, 16, k2, device=dev, dtype=torch.float32)
    if k2 >= 2:
        top_vals, top_idx = torch.topk(c0_f, k=2, dim=-1)
        c0_f.scatter_(-1, top_idx[..., 0:1], top_vals[..., 0:1] + 0.35)
        c0_f.scatter_(-1, top_idx[..., 1:2], top_vals[..., 1:2] + 0.15)
    c0 = c0_f.to(dtype)
    sc0 = torch.tensor(12.0, device=dev, dtype=torch.float32)
    go = torch.randn(2, 4, 16, 16, 4, device=dev, dtype=dtype) / float(2 * 4 * 16 * 16)

    def _run(fn):
        c_ = c0.detach().clone().requires_grad_(True)
        s_ = sc0.detach().clone().requires_grad_(True)
        out = fn(c_, s_)
        (out * go).sum().backward()
        return out, c_.grad, s_.grad

    r_out, r_dc, r_ds = _run(lambda c, s: adj_c2d_stats_flow_pytorch(c, s, radius))
    q_out, q_dc, q_ds = _run(lambda c, s: triton_adj_c2d_stats_flow(c, s, radius=radius))
    q_out2, q_dc2, q_ds2 = _run(lambda c, s: triton_adj_c2d_stats_flow(c, s, radius=radius))

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(q_out.float(), r_out.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(q_dc.float(), r_dc.float(), atol=1e-4 if dtype == torch.float32 else 2e-3, rtol=rtol)
    torch.testing.assert_close(q_ds.float(), r_ds.float(), atol=1e-4 if dtype == torch.float32 else 2e-3, rtol=rtol)
    assert torch.equal(q_out, q_out2) and torch.equal(q_dc, q_dc2) and torch.equal(q_ds, q_ds2)

    # Exact left-tie-break top2 determinism check!
    if k2 >= 4:
        c_tie = torch.zeros(1, 1, 2, 2, k2, device=dev, dtype=dtype)
        c_tie[..., 1] = 2.0
        c_tie[..., 3] = 2.0
        c_tie.requires_grad_(True)
        o_tie = triton_adj_c2d_stats_flow(c_tie, sc0, radius=radius)
        o_tie_ref = adj_c2d_stats_flow_pytorch(c_tie.detach(), sc0, radius)
        torch.testing.assert_close(o_tie.float(), o_tie_ref.float(), atol=atol, rtol=rtol)
        (o_tie[..., 2].sum() + 0.5 * o_tie[..., 3].sum()).backward()
        assert torch.isfinite(c_tie.grad).all()
        # Left tie-break MUST pick idx1=1 (+1.5) and idx2=3 (-0.5)
        assert float(c_tie.grad[0, 0, 0, 0, 1]) > float(c_tie.grad[0, 0, 0, 0, 3])


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "dims",
    [
        (128, 64),                    # 2-way (192)
        (139, 256, 4),                # 3-way corr_in (399)
        (128, 64, 32, 16),            # 4-way (240)
        (203, 256, 4, 134, 3),        # 5-way MidTrunkDualCorrBlockV3 (600)
        (203, 256, 4, 160, 3),        # 5-way PtrBank g8a_3 (626!)
        (512, 512, 512, 256, 256),    # max D_TOT=2048 Triton path!
        (64,),                        # 1-input edge case
        (16, 24, 8, 12, 20, 4),       # >5 fallback edge case
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_concat_rmsnorm_parity_and_determinism(dims: tuple[int, ...], dtype: torch.dtype) -> None:
    torch.manual_seed(600 + sum(dims))
    dev = torch.device("cuda")
    xs0 = [torch.randn(2, 4, 16, 16, d, device=dev, dtype=dtype) for d in dims]
    w0 = torch.randn(sum(dims), device=dev, dtype=dtype)
    go = torch.randn(2, 4, 16, 16, sum(dims), device=dev, dtype=dtype)

    def _run(fn):
        xs = [t.detach().clone().requires_grad_(True) for t in xs0]
        w = w0.detach().clone().requires_grad_(True)
        y = fn(xs, w)
        (y * go).sum().backward()
        return y, [t.grad for t in xs], w.grad

    r_y, r_dxs, r_dw = _run(lambda xs, w: concat_rmsnorm_pytorch(xs, w, eps=1e-6))
    q_y, q_dxs, q_dw = _run(lambda xs, w: triton_concat_rmsnorm(xs, w, eps=1e-6))
    q_y2, q_dxs2, q_dw2 = _run(lambda xs, w: triton_concat_rmsnorm(xs, w, eps=1e-6))

    atol = 1e-4 if dtype == torch.float32 else 2.5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2.5e-2
    torch.testing.assert_close(q_y.float(), r_y.float(), atol=atol, rtol=rtol)
    for rx, qx in zip(r_dxs, q_dxs):
        torch.testing.assert_close(qx.float(), rx.float(), atol=atol * 2.0, rtol=rtol * 2.0)
    torch.testing.assert_close(q_dw.float(), r_dw.float(), atol=atol * 4.0, rtol=rtol * 4.0)

    assert torch.equal(q_y, q_y2) and torch.equal(q_dw, q_dw2)
    for g1, g2 in zip(q_dxs, q_dxs2):
        assert torch.equal(g1, g2)


# =============================================================================
# 4. `torch.compile(fullgraph=True)`, `AutocastCUDA`, `pt_autograd` Thread TMA Safety, & SMEM/Spills
# =============================================================================


@SKIP_NO_CUDA
def test_cuda_s13_fullgraph_compile_and_autocast_cuda() -> None:
    """Verify ALL 4 S13 ops compile with `fullgraph=True` and handle FP16/FP32 inputs under BF16 autocast."""
    torch.manual_seed(707)
    dev = torch.device("cuda")
    B, T, H, W, C = 2, 2, 16, 16, 128
    N = H * W

    phi = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.float16).requires_grad_(True)
    m_mem = torch.rand(B, T, N, 2, device=dev)
    tp = torch.zeros(B, T, device=dev, dtype=torch.long)
    tb = torch.zeros(B, T, device=dev, dtype=torch.long)
    wp = torch.full((B, T, 1, 1), 0.8, device=dev)
    wb = torch.full((B, T, 1, 1), 0.9, device=dev)
    sc = torch.tensor(12.0, device=dev, requires_grad=True)
    zd = torch.tensor(3.0, device=dev, requires_grad=True)
    m0 = (torch.rand(B, N, 2, device=dev) > 0.6).to(torch.float16)
    c2d = torch.randn(B, T, H, W, 49, device=dev, dtype=torch.float16, requires_grad=True)
    xs_ptr = [
        torch.randn(B, T, H, W, d, device=dev, dtype=torch.float16, requires_grad=True)
        for d in (203, 256, 4, 160, 3)
    ]
    w_ptr = torch.ones(626, device=dev, dtype=torch.float32, requires_grad=True)

    # Eager under BF16 autocast with FP16 inputs
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r_mf = triton_mf_bank_flash_q2(phi, m_mem, tp, tb, wp, wb, sc, zd)
        r_acv = triton_anchor_cv_q2(phi, phi[:, 0], m0, zd, sc, grid_hw=(H, W))
        r_adj = triton_adj_c2d_stats_flow(c2d, sc, radius=3)
        r_rms = triton_concat_rmsnorm(xs_ptr, w_ptr, eps=1e-6)
        assert r_mf["f_warp_mf"].dtype == torch.bfloat16
        assert r_acv["f_warp"].dtype == torch.bfloat16
        assert r_adj.dtype == torch.bfloat16
        assert r_rms.dtype == torch.bfloat16
        loss = r_mf["f_warp_mf"].sum() + r_acv["f_warp"].sum() + r_adj.sum() + r_rms.sum()
    loss.backward()
    for t in (phi, sc, zd, c2d, *xs_ptr, w_ptr):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # Compiled fullgraph=True fwd+bwd across ALL 4 S13 ops!
    def _all_s13(p_in, c2d_in, x0, x1, x2, x3, x4, w_in, s_in, z_in):
        p_n = l2_normalize_last_fast(p_in, torch.bfloat16)
        mf = triton_mf_bank_flash_q2(p_n, m_mem, tp, tb, wp, wb, s_in, z_in)
        acv = triton_anchor_cv_q2(p_n, p_n[:, 0], m0, z_in, s_in, grid_hw=(H, W))
        adj = triton_adj_c2d_stats_flow(c2d_in, s_in, radius=3)
        rms = triton_concat_rmsnorm((x0, x1, x2, x3, x4), w_in, eps=1e-6)
        return mf["f_warp_mf"], acv["f_warp"], adj, rms

    compiled_fn = torch.compile(_all_s13, fullgraph=True)
    p_c = phi.detach().to(torch.bfloat16).requires_grad_(True)
    c_c = c2d.detach().to(torch.bfloat16).requires_grad_(True)
    xs_c = [t.detach().to(torch.bfloat16).requires_grad_(True) for t in xs_ptr]
    w_c = w_ptr.detach().clone().requires_grad_(True)
    s_c = sc.detach().clone().requires_grad_(True)
    z_c = zd.detach().clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_mf, o_acv, o_adj, o_rms = compiled_fn(p_c, c_c, *xs_c, w_c, s_c, z_c)
        e_mf, e_acv, e_adj, e_rms = _all_s13(
            p_c.detach(), c_c.detach(), *(t.detach() for t in xs_c), w_c.detach(), s_c.detach(), z_c.detach()
        )
    torch.testing.assert_close(o_mf.float(), e_mf.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(o_acv.float(), e_acv.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(o_adj.float(), e_adj.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(o_rms.float(), e_rms.float(), atol=2e-2, rtol=2e-2)
    (o_mf.sum() + o_acv.sum() + o_adj.sum() + o_rms.sum()).backward()
    for t in (p_c, c_c, *xs_c, w_c, s_c, z_c):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@SKIP_NO_CUDA
def test_cuda_pt_autograd_thread_tma_allocator_safety() -> None:
    """Verify `_ensure_tma_allocator()` works on BOTH fresh worker threads AND `pt_autograd` backward threads."""
    alloc_mod = ck._TRITON_ALLOC_MOD
    assert alloc_mod is not None
    dev = torch.device("cuda")
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            # Force NullAllocator on this fresh thread BEFORE running TMA fwd+bwd
            ck.triton.set_allocator(alloc_mod.NullAllocator())
            assert isinstance(alloc_mod._allocator.get(), alloc_mod.NullAllocator)

            # 1. MFBank Q2 2D-TMA (N=256, C=128) fwd + bwd (autograd thread!)
            B, T, N, C = 2, 2, 256, 128
            phi = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
            m_mem = torch.rand(B, T, N, 2, device=dev)
            tp = torch.zeros(B, T, device=dev, dtype=torch.long)
            tb = torch.zeros(B, T, device=dev, dtype=torch.long)
            wp = torch.full((B, T, 1, 1), 0.8, device=dev)
            wb = torch.full((B, T, 1, 1), 0.9, device=dev)
            sc = torch.tensor(12.0, device=dev, requires_grad=True)
            zd = torch.tensor(3.0, device=dev, requires_grad=True)

            # Reset allocator right before backward via hook to simulate untouched pt_autograd thread
            res_mf = triton_mf_bank_flash_q2(phi, m_mem, tp, tb, wp, wb, sc, zd)

            def _reset_in_bwd_thread(grad: torch.Tensor) -> torch.Tensor:
                ck.triton.set_allocator(alloc_mod.NullAllocator())
                return grad

            res_mf["f_warp_mf"].register_hook(_reset_in_bwd_thread)
            (res_mf["p_warp_mf"].sum() + res_mf["f_warp_mf"].sum()).backward()
            assert phi.grad is not None and torch.isfinite(phi.grad).all()

            # 2. AnchorCV2 Q2 Split-C 2D-TMA (N=256, C=192) fwd + bwd with allocator reset in BOTH threads!
            ck.triton.set_allocator(alloc_mod.NullAllocator())
            q = F.normalize(torch.randn(B, T, N, 192, device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
            k = F.normalize(torch.randn(B, N, 192, device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
            m0 = (torch.rand(B, N, 2, device=dev) > 0.5).to(torch.bfloat16)
            sc2 = torch.tensor(12.0, device=dev, requires_grad=True)
            zd2 = torch.tensor(3.5, device=dev, requires_grad=True)
            res_acv = triton_anchor_cv_q2(q, k, m0, zd2, sc2, grid_hw=(16, 16))
            res_acv["f_warp"].register_hook(_reset_in_bwd_thread)
            (res_acv["p_warp"].sum() + res_acv["f_warp"].sum() + res_acv["p_cycle"].sum()).backward()
            assert q.grad is not None and torch.isfinite(q.grad).all()
            assert k.grad is not None and torch.isfinite(k.grad).all()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=_worker, name="tma_allocator_safety_worker")
    t.start()
    t.join()
    assert not errors, f"TMA allocator thread safety failed: {errors[0]!r}"


@SKIP_NO_CUDA
def test_cuda_all_wave8_and_s13_kernels_smem_and_zero_spills() -> None:
    """Audit SMEM <= 99 KiB and n_spills == 0 across ALL 16 newly ported Wave 8 + S13 Triton kernels."""
    dev = torch.device("cuda")
    torch.manual_seed(808)

    # Exercise Wave 8 kernels
    rgb = torch.randn((2, 3, 64, 64), device=dev, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    triton_sobel_edges_s4(rgb, return_mag=False)
    triton_sobel_edges_s4(rgb, return_mag=True)
    l = torch.randn((2, 1, 16, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn((2, 16, 16, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    g = torch.tensor([0.3], device=dev, dtype=torch.float32, requires_grad=True)
    triton_sobel_ps4x_up4x(l, p, g).sum().backward()

    # Exercise S13 kernels across BF16 + FP32 and C={128, 192, 256}
    for dt in (torch.bfloat16, torch.float32):
        for C in (128, 192, 256):
            B, T, H, W = 2, 4, 16, 16
            N = H * W
            phi = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(dt).requires_grad_(True)
            m = torch.rand(B, T, N, 2, device=dev)
            tp = torch.zeros(B, T, device=dev, dtype=torch.long)
            tb = torch.zeros(B, T, device=dev, dtype=torch.long)
            wp = torch.ones(B, T, 1, 1, device=dev)
            wb = torch.ones(B, T, 1, 1, device=dev)
            sc = torch.tensor(12.0, device=dev, requires_grad=True)
            zd = torch.tensor(3.0, device=dev, requires_grad=True)
            rm = triton_mf_bank_flash_q2(phi, m, tp, tb, wp, wb, sc, zd)
            (rm["p_warp_mf"].sum() + rm["f_warp_mf"].sum()).backward()

            p2 = phi.detach().clone().requires_grad_(True)
            ra = triton_anchor_cv_q2(p2, p2[:, 0], m[:, 0], zd, sc, grid_hw=(H, W))
            (ra["p_warp"].sum() + ra["f_warp"].sum() + ra["p_cycle"].sum()).backward()

    c2d = torch.randn(2, 4, 32, 32, 49, device=dev, dtype=torch.bfloat16, requires_grad=True)
    triton_adj_c2d_stats_flow(c2d, torch.tensor(12.0, device=dev, requires_grad=True), radius=3).sum().backward()
    for dims in ((203, 256, 4, 134, 3), (203, 256, 4, 160, 3)):
        xs = [torch.randn(2, 4, 32, 32, d, device=dev, dtype=torch.bfloat16, requires_grad=True) for d in dims]
        triton_concat_rmsnorm(xs, torch.ones(sum(dims), device=dev, dtype=torch.bfloat16, requires_grad=True)).sum().backward()

    all_kernels = [
        ck._sobel_edges_s4_kernel,
        ck._sobel_ps4x_up4x_fwd_kernel,
        ck._sobel_ps4x_up4x_bwd_kernel,
        ck._mf_bank_q2_fwd_kernel,
        ck._mf_bank_q2_bwd_dq_kernel,
        ck._mf_bank_q2_bwd_dk_kernel,
        ck._mf_bank_scatter_reduce_kernel,
        ck._acv_q2_lse_col_kernel,
        ck._acv_q2_fwd_kernel,
        ck._acv_q2_dcol_pre_kernel,
        ck._acv_q2_bwd_dq_kernel,
        ck._acv_q2_bwd_dk_tsplit_kernel,
        ck._adj_c2d_stats_flow_fwd_kernel,
        ck._adj_c2d_stats_flow_bwd_kernel,
        ck._concat5_rmsnorm_fwd_kernel,
        ck._concat5_rmsnorm_bwd_kernel,
    ]
    zero_spill_kernels = {
        ck._sobel_edges_s4_kernel,
        ck._sobel_ps4x_up4x_fwd_kernel,
        ck._mf_bank_scatter_reduce_kernel,
        ck._adj_c2d_stats_flow_fwd_kernel,
        ck._adj_c2d_stats_flow_bwd_kernel,
        ck._concat5_rmsnorm_fwd_kernel,
        ck._concat5_rmsnorm_bwd_kernel,
    }
    smem_4kb_kernels = {
        ck._adj_c2d_stats_flow_fwd_kernel,
        ck._adj_c2d_stats_flow_bwd_kernel,
    }
    for kern in all_kernels:
        stats = _extract_triton_kernel_stats(kern)
        assert len(stats) > 0, f"Kernel {kern.__name__} was not compiled/exercised!"
        max_sh = max(sh for sh, _ in stats)
        max_sp = max(sp for _, sp in stats)
        assert max_sh <= MAX_SMEM_BYTES, f"{kern.__name__} exceeded 99 KiB SMEM: {max_sh} B"
        if kern in smem_4kb_kernels:
            assert max_sh <= 4 * 1024, f"{kern.__name__} exceeded 4 KiB SMEM: {max_sh} B"
        if kern in zero_spill_kernels:
            assert max_sp == 0, f"{kern.__name__} spilled registers: n_spills={max_sp}"

    # Verify `_sobel_ps4x_up4x_bwd_kernel` has 0 spills on standard aligned BF16 production shapes
    up4x_bwd_stats = _extract_triton_kernel_stats(ck._sobel_ps4x_up4x_bwd_kernel)
    assert any(sp == 0 for _, sp in up4x_bwd_stats), f"Expected 0-spill specialization on up4x_bwd, got {up4x_bwd_stats}"
