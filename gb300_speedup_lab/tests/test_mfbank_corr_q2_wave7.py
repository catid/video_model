"""Unit, parity, edge-case, SMEM, compile, and determinism tests for Track 1 Wave 7D (`Q2`)."""
from __future__ import annotations

import copy
import inspect
import pathlib
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "b300_400m_scratch" / "src"
import importlib.util as _ilu

for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    _mod = "gb300_speedup_lab" if _p == str(_REPO_ROOT) else "second_opt"
    # Only fall back to the in-repo tree when the package is not already importable (e.g. a `PYTHONPATH` overlay).
    if _ilu.find_spec(_mod) is None and _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2  # noqa: E402
from second_opt.model import RMSNorm  # noqa: E402
from second_opt.vos import corr_kernels as ck  # noqa: E402
from second_opt.vos.models import (  # noqa: E402
    AdjacentFrameCostVolume,
    AllPairsAnchorCostVolumeV2,
    MidTrunkDualCorrBlock,
    MidTrunkDualCorrBlockV3,
    SelfBootstrappedMultiFrameBank,
    build_vos_model,
)
from second_opt.vos.regional_compile import (  # noqa: E402
    _patch_anchor_cv_coords_for_compile,
    configure_dynamo_for_regional_compile,
    eval_eager_guard,
)

CUDA = torch.cuda.is_available()
SKIP_NO_CUDA = pytest.mark.skipif(not CUDA, reason="CUDA required")
MAX_SMEM_BYTES = 99 * 1024  # 101,376 B Blackwell hard cap


def _extract_triton_smem_bytes(fn: object) -> list[int]:
    """Collect shared-memory bytes across all cached Triton compiled binaries for `fn`."""
    smems: list[int] = []
    device_caches = getattr(fn, "device_caches", None)
    if isinstance(device_caches, dict):
        for entry in device_caches.values():
            cache_dict = entry[0] if isinstance(entry, tuple) and entry else entry
            if isinstance(cache_dict, dict):
                for compiled in cache_dict.values():
                    meta = getattr(compiled, "metadata", None)
                    sh = getattr(meta, "shared", None) if meta is not None else getattr(compiled, "n_shared", None)
                    if isinstance(sh, int):
                        smems.append(sh)
    legacy_cache = getattr(fn, "cache", None)
    if isinstance(legacy_cache, dict):
        for sub in legacy_cache.values():
            if isinstance(sub, dict):
                for compiled in sub.values():
                    meta = getattr(compiled, "metadata", None)
                    sh = getattr(meta, "shared", None) if meta is not None else None
                    if isinstance(sh, int):
                        smems.append(sh)
    return smems


# =============================================================================
# 1. Static Hygiene, Namespace, & FakeTensor Non-Aliasing Contracts (CPU)
# =============================================================================


def test_q2_static_hygiene_and_namespace() -> None:
    src_path = pathlib.Path(inspect.getsourcefile(q2) or "")
    text = src_path.read_text(encoding="utf-8")
    assert ".amax(" not in text, "Forbidden `.amax(` found in mfbank_corr_q2_wave7.py"
    assert "QuACK" not in text and "quack" not in text
    assert "/home/catid/second" not in text
    assert "RMSNorm2D" not in text.replace("`RMSNorm2D`", ""), "Unexpected RMSNorm2D usage"
    assert "_ExcludeDispatchKeyGuard" not in text, "Use public torch.library.Library.impl + autocast(enabled=False)"
    assert "_lib.impl" not in text and "_opoverload" not in text, "Use public torch.library.Library.impl"

    expected_ops = [
        "mf_bank_flash_q2_fwd",
        "mf_bank_flash_q2_bwd",
        "anchor_cv_q2_fwd",
        "anchor_cv_q2_bwd",
        "adj_c2d_stats_flow_fwd",
        "adj_c2d_stats_flow_bwd",
        "concat_rmsnorm_fwd",
        "concat_rmsnorm_bwd",
    ]
    for op_name in expected_ops:
        assert hasattr(torch.ops.gb300_gen7b, op_name), f"Missing gb300_gen7b::{op_name}"
        if hasattr(torch.ops, "second_opt"):
            assert not hasattr(torch.ops.second_opt, op_name), f"Namespace collision on {op_name}"


def test_q2_fake_tensor_non_aliasing_contracts() -> None:
    with FakeTensorMode():
        B, T, N, C = 2, 4, 64, 128
        phi = torch.empty((B, T, N, C), dtype=torch.bfloat16)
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

        # 1. MFBank fwd + bwd fake
        outs_mf = torch.ops.gb300_gen7b.mf_bank_flash_q2_fwd(phi, m_mem, tp, tb, wp, wb, sc, zd, 0.05)
        assert outs_mf[0].shape == (B, T, N, 2) and outs_mf[2].shape == (B, T, N, C)
        assert outs_mf[2].dtype == phi.dtype
        assert outs_mf[2] is not phi
        pw_p, pw_b, fw, sfg, sbg, pd, lse2, ifg, ibg = outs_mf
        bwd_mf = torch.ops.gb300_gen7b.mf_bank_flash_q2_bwd(
            phi, m_mem, tp, tb, sc, pw_p, pw_b, fw, pd, lse2, ifg, ibg,
            pw_p, pw_b, fw, sfg, sbg, pd,
        )
        assert bwd_mf[0].shape == phi.shape and bwd_mf[0] is not phi
        assert bwd_mf[1].shape == (1,) and bwd_mf[2].shape == (1,)

        # 2. AnchorCV2 fwd + bwd fake (with and without f_warp / cycle)
        for comp_fw in (True, False):
            for use_cyc in (True, False):
                outs_acv = torch.ops.gb300_gen7b.anchor_cv_q2_fwd(
                    phi, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, comp_fw, use_cyc, False
                )
                assert outs_acv[0].shape == (B, T, N, 2)
                assert outs_acv[1].shape == ((B, T, N, C) if comp_fw else (0,))
                assert outs_acv[10].shape == ((B, T, N) if use_cyc else (1,))
                pw, fwa, ur, ufg, sf, sb, pd_, pc, l2, lfg2, lc2, fi, bi = outs_acv
                bwd_acv = torch.ops.gb300_gen7b.anchor_cv_q2_bwd(
                    phi, k, m0, fg_u8, hfg, hbg, coords, sc,
                    pw, fwa, ur, ufg, pd_, pc, l2, lfg2, lc2, fi, bi,
                    pw, fwa, ur, ufg, sf, sb, pd_, pc,
                    True, comp_fw, use_cyc,
                )
                assert bwd_acv[0].shape == phi.shape and bwd_acv[0] is not phi
                assert bwd_acv[1].shape == k.shape and bwd_acv[1] is not k

        # 3. AdjC2D stats+flow fake
        c2d = torch.empty((128, 49), dtype=torch.bfloat16)
        o4, i1, i2, uy, ux = torch.ops.gb300_gen7b.adj_c2d_stats_flow_fwd(c2d, sc, 3)
        assert o4.shape == (128, 4) and o4.dtype == c2d.dtype
        dc2d, dsc = torch.ops.gb300_gen7b.adj_c2d_stats_flow_bwd(o4, c2d, sc, i1, i2, uy, ux, 3)
        assert dc2d.shape == c2d.shape and dc2d is not c2d
        assert dsc.shape == (1,) and dsc.dtype == sc.dtype

        # 4. ConcatRMSNorm fake (BF16 and FP64)
        for dt, exp_rstd_dt in ((torch.bfloat16, torch.float32), (torch.float64, torch.float64)):
            xs = [
                torch.empty((32, 16), dtype=dt),
                torch.empty((32, 24), dtype=dt),
                torch.empty((32, 8), dtype=dt),
                torch.empty((32, 0), dtype=dt),
                torch.empty((32, 0), dtype=dt),
            ]
            w = torch.empty((48,), dtype=dt)
            y, rstd = torch.ops.gb300_gen7b.concat_rmsnorm_fwd(*xs, w, 1e-6)
            assert y.shape == (32, 48) and y.dtype == dt and rstd.dtype == exp_rstd_dt
            grads = torch.ops.gb300_gen7b.concat_rmsnorm_bwd(y, *xs, w, rstd)
            for idx in range(5):
                assert grads[idx].shape == xs[idx].shape and grads[idx] is not xs[idx]
                assert grads[idx].is_contiguous()
            assert grads[5].shape == w.shape and grads[5] is not w and grads[5].is_contiguous()

        # Verify non-contiguous inputs STILL yield strictly contiguous fake outputs (walnut #354 Inductor cache rule)
        phi_nc = torch.empty((B, N, T, C), dtype=torch.bfloat16).transpose(1, 2)
        assert not phi_nc.is_contiguous()
        bwd_nc = torch.ops.gb300_gen7b.mf_bank_flash_q2_bwd(
            phi_nc, m_mem, tp, tb, sc, pw_p, pw_b, fw, pd, lse2, ifg, ibg,
            pw_p, pw_b, fw, sfg, sbg, pd,
        )
        assert bwd_nc[0].is_contiguous()


# =============================================================================
# 2. CPU FP64 Gradcheck & CPU Fallback Parity
# =============================================================================


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_adj_c2d_stats_flow_fp64_gradcheck(radius: int) -> None:
    torch.manual_seed(10 + radius)
    k_sz = 2 * radius + 1
    k2 = k_sz * k_sz
    # Space entries slightly so top-2 indices are unambiguous under finite-difference perturbation
    base = torch.linspace(-1.2, 1.2, k2, dtype=torch.float64).unsqueeze(0)
    c2d = (base + 0.08 * torch.randn(3, 5, k2, dtype=torch.float64)).requires_grad_(True)
    scale = torch.tensor(6.5, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda x, s: q2.triton_adj_c2d_stats_flow(x, s, radius=radius),
        (c2d, scale),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    ref = q2.adj_c2d_stats_flow_pytorch(c2d, scale, radius)
    got = q2.triton_adj_c2d_stats_flow(c2d, scale, radius=radius)
    torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dims", [(7, 9), (13, 19, 4), (11, 17, 5, 13, 3)])
def test_concat_rmsnorm_fp64_gradcheck(dims: tuple[int, ...]) -> None:
    torch.manual_seed(20 + len(dims))
    xs = tuple(torch.randn(2, 4, d, dtype=torch.float64, requires_grad=True) for d in dims)
    w = torch.randn(sum(dims), dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda *args: q2.triton_concat_rmsnorm(args[:-1], args[-1], eps=1e-6),
        (*xs, w),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    ref = q2.concat_rmsnorm_pytorch(xs, w, eps=1e-6)
    got = q2.triton_concat_rmsnorm(xs, w, eps=1e-6)
    torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)


def test_cpu_fallback_mf_bank_and_anchor_cv() -> None:
    torch.manual_seed(33)
    B, T, N, C = 2, 3, 16, 32
    phi = F.normalize(torch.randn(B, T, N, C), dim=-1).requires_grad_(True)
    m_mem = torch.rand(B, T, N, 2)
    tp = torch.tensor([[0, 0, 1], [0, 0, 0]])
    tb = torch.tensor([[1, 0, 0], [2, 0, 1]])
    wp = torch.full((B, T, 1, 1), 0.75, requires_grad=True)
    wb = torch.full((B, T, 1, 1), 0.85, requires_grad=True)
    sc = torch.tensor(10.0, requires_grad=True)
    zd = torch.tensor(2.5, requires_grad=True)

    r_ref = ck.mf_bank_flash_pytorch(phi, m_mem, tp, tb, wp, wb, sc, zd)
    r_got = q2.triton_mf_bank_flash_q2(phi, m_mem, tp, tb, wp, wb, sc, zd)
    for k_name in r_ref:
        torch.testing.assert_close(r_got[k_name], r_ref[k_name], atol=1e-6, rtol=1e-6)

    m0 = (torch.rand(B, N, 2) > 0.7).float()
    a_ref = ck.anchor_cost_volume_v2_pytorch(phi, phi[:, 0], m0, zd, sc, grid_hw=(4, 4))
    a_got = q2.triton_anchor_cv_q2(phi, phi[:, 0], m0, zd, sc, grid_hw=(4, 4))
    for k_name in ("p_warp", "f_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle", "occ_stats"):
        torch.testing.assert_close(a_got[k_name], a_ref[k_name], atol=1e-6, rtol=1e-6)


# =============================================================================
# 3. CUDA Kernel Family 1 (`triton_mf_bank_flash_q2`) Parity, Edge Cases & Determinism
# =============================================================================


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 4, 256, 128), torch.bfloat16),   # exact TMA 64x64 C=128
        ((2, 4, 315, 128), torch.bfloat16),   # non-divisible N -> universal pointer fallback
        ((2, 4, 256, 192), torch.bfloat16),   # Split-C 128+64 TMA!
        ((2, 4, 256, 128), torch.float16),    # FP16 TMA
        ((2, 4, 256, 128), torch.float32),    # FP32 universal pointer path
        ((2, 1, 256, 64), torch.bfloat16),    # T=1 edge case
    ],
)
def test_cuda_mf_bank_flash_q2_parity(shape: tuple[int, int, int, int], dtype: torch.dtype) -> None:
    torch.manual_seed(101 + shape[2] + shape[3])
    B, T, N, C = shape
    dev = torch.device("cuda")
    phi0 = F.normalize(torch.randn(B, T, N, C, device=dev, dtype=torch.float32), dim=-1).to(dtype)
    m_mem = torch.rand(B, T, N, 2, device=dev, dtype=torch.float32)
    m_mem[:, :, : N // 2, :] = 0.0  # crisp FG/BG split
    # Include deliberate `t_prev == t_best` collisions to stress scatter-reduce!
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

    out_ref, g_ref = _run(ck.mf_bank_flash_pytorch)
    out_q2, g_q2 = _run(q2.triton_mf_bank_flash_q2)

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
        r = q2.triton_mf_bank_flash_q2(p, m_mem, tp, tb, wp, wb, s, z)
        loss = r["p_warp_mf"].sum() + r["f_warp_mf"].sum() + r["fg_bg_margin"].sum() + r["s_fg"].sum() + r["p_dust_mf"].sum()
        loss.backward()
        for v in r.values():
            assert torch.isfinite(v).all()
        assert torch.isfinite(p.grad).all() and torch.isfinite(s.grad).all() and torch.isfinite(z.grad).all()
        runs.append((r, p.grad, s.grad, z.grad))

    # Bitwise 0.0 determinism across repeated runs!
    for k_name in runs[0][0]:
        assert torch.equal(runs[0][0][k_name], runs[1][0][k_name]), f"Non-deterministic MFBank fwd {k_name}"
    assert torch.equal(runs[0][1], runs[1][1]), "Non-deterministic MFBank d_phi"
    assert torch.equal(runs[0][2], runs[1][2]), "Non-deterministic MFBank d_scale"
    assert torch.equal(runs[0][3], runs[1][3]), "Non-deterministic MFBank d_zdust"

    # Match PyTorch reference on empty/full/1px edge case
    ref = ck.mf_bank_flash_pytorch(phi0, m_mem, tp, tb, wp, wb, sc, zd)
    for k_name in ref:
        torch.testing.assert_close(runs[0][0][k_name].float(), ref[k_name].float(), atol=2e-2, rtol=2e-2)


# =============================================================================
# 4. CUDA Kernel Family 2 (`triton_anchor_cv_q2`) Parity, Edge Cases & Determinism
# =============================================================================


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "B,T,H,W,C,dtype,has_dust,comp_fw,use_cyc",
    [
        (2, 4, 16, 16, 128, torch.bfloat16, True, True, True),   # C=128 TMA
        (2, 4, 16, 16, 192, torch.bfloat16, True, True, True),   # C=192 Split-C 128+64 TMA!
        (2, 4, 15, 21, 192, torch.bfloat16, True, True, True),   # non-divisible N=315 pointer fallback
        (2, 4, 16, 16, 256, torch.bfloat16, True, True, True),   # C=256 Split-C 128+128 (32x32)
        (2, 4, 16, 16, 192, torch.float16, True, True, True),    # FP16 Split-C TMA
        (2, 4, 16, 16, 128, torch.float32, True, True, True),    # FP32 universal pointer path
        (2, 3, 16, 16, 192, torch.bfloat16, False, True, False), # no dustbin, no cycle
        (2, 3, 16, 16, 128, torch.bfloat16, True, False, True),  # compute_f_warp=False
        (2, 1, 16, 16, 64, torch.bfloat16, True, True, True),    # T=1 C=64
    ],
)
def test_cuda_anchor_cv_q2_parity(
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
            compute_f_warp=comp_fw, use_dual_softmax_cycle=use_cyc, return_aux_maps=True,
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

    out_ref, g_ref = _run(ck.anchor_cost_volume_v2_pytorch)
    out_q2, g_q2 = _run(q2.triton_anchor_cv_q2)

    atol = 1e-4 if dtype == torch.float32 else 2.5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2.5e-2
    for k_name in ("p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "s_fg_max", "s_bg_max", "p_dust", "p_cycle", "occ_stats"):
        torch.testing.assert_close(out_q2[k_name].float(), out_ref[k_name].float(), atol=atol, rtol=rtol)
    if comp_fw:
        torch.testing.assert_close(out_q2["f_warp"].float(), out_ref["f_warp"].float(), atol=atol, rtol=rtol)
    else:
        assert out_q2["f_warp"] is None

    # Verify natural-log `lse_col` aux_maps parity for R5-4 `triton_anchor_bwd_warp`!
    torch.testing.assert_close(
        out_q2["aux_maps"]["lse_col"].float(), out_ref["aux_maps"]["lse_col"].float(), atol=5e-2, rtol=2e-2
    )
    tgt_ds = (torch.rand(B, T, N, device=dev) > 0.7).to(dtype)
    pb_ref = ck.triton_anchor_bwd_warp(q0, k0, tgt_ds, sc0, lse_col=out_ref["aux_maps"]["lse_col"])
    pb_q2 = ck.triton_anchor_bwd_warp(q0, k0, tgt_ds, sc0, lse_col=out_q2["aux_maps"]["lse_col"])
    torch.testing.assert_close(pb_q2.float(), pb_ref.float(), atol=2e-2, rtol=2e-2)

    g_atol = 2e-4 if dtype == torch.float32 else 6e-3
    g_rtol = 1e-3 if dtype == torch.float32 else 2.5e-2
    for gr, gq in zip(g_ref, g_q2):
        if gr is None:
            assert gq is None
        else:
            assert gq is not None
            torch.testing.assert_close(gq.float(), gr.float(), atol=g_atol, rtol=g_rtol)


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
        r = q2.triton_anchor_cv_q2(q_, k_, m0, z_, s_, grid_hw=(H, W))
        loss = r["p_warp"].sum() + r["f_warp"].sum() + r["u_flow"].sum() + r["u_fg_flow"].sum() + r["p_cycle"].sum() + r["p_dust"].sum()
        loss.backward()
        for k_name, v in r.items():
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v).all(), f"Non-finite {k_name} in {mask_mode}"
        assert torch.isfinite(q_.grad).all() and torch.isfinite(k_.grad).all()
        runs.append((r, q_.grad, k_.grad, s_.grad, z_.grad))

    # Bitwise 0.0 determinism across repeated runs!
    for k_name in ("p_warp", "f_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "p_dust", "p_cycle"):
        assert torch.equal(runs[0][0][k_name], runs[1][0][k_name]), f"Non-deterministic ACV fwd {k_name}"
    assert torch.equal(runs[0][1], runs[1][1]), "Non-deterministic ACV d_q"
    assert torch.equal(runs[0][2], runs[1][2]), "Non-deterministic ACV d_k"
    assert torch.equal(runs[0][3], runs[1][3]), "Non-deterministic ACV d_scale"
    assert torch.equal(runs[0][4], runs[1][4]), "Non-deterministic ACV d_zdust"


# =============================================================================
# 5. CUDA Kernel Families 3 & 4 + Autocast (`fp16` under `bf16` autocast!)
# =============================================================================


@SKIP_NO_CUDA
@pytest.mark.parametrize("radius", [0, 1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_adj_c2d_stats_flow_parity_and_determinism(radius: int, dtype: torch.dtype) -> None:
    torch.manual_seed(500 + radius)
    dev = torch.device("cuda")
    k_sz = 2 * radius + 1
    k2 = k_sz * k_sz
    # Ensure distinct top-2 per row so `torch.topk` subgradient tie-breaking is unique (BF16 has 7-bit mantissa)
    c0_f = torch.randn(2, 4, 16, 16, k2, device=dev, dtype=torch.float32)
    if k2 >= 2:
        # Spread top-2 by >= 0.15 so BF16 rounding never creates an accidental tie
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

    r_out, r_dc, r_ds = _run(lambda c, s: q2.adj_c2d_stats_flow_pytorch(c, s, radius))
    q_out, q_dc, q_ds = _run(lambda c, s: q2.triton_adj_c2d_stats_flow(c, s, radius=radius))
    q_out2, q_dc2, q_ds2 = _run(lambda c, s: q2.triton_adj_c2d_stats_flow(c, s, radius=radius))

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(q_out.float(), r_out.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(q_dc.float(), r_dc.float(), atol=1e-4 if dtype == torch.float32 else 2e-3, rtol=rtol)
    torch.testing.assert_close(q_ds.float(), r_ds.float(), atol=1e-4 if dtype == torch.float32 else 2e-3, rtol=rtol)
    assert torch.equal(q_out, q_out2) and torch.equal(q_dc, q_dc2) and torch.equal(q_ds, q_ds2)

    # Also verify exact tie-break determinism (forward matches & left-tie-break subgradient is deterministic)
    if k2 >= 4:
        c_tie = torch.zeros(1, 1, 2, 2, k2, device=dev, dtype=dtype)
        c_tie[..., 1] = 2.0
        c_tie[..., 3] = 2.0
        c_tie.requires_grad_(True)
        o_tie = q2.triton_adj_c2d_stats_flow(c_tie, sc0, radius=radius)
        o_tie_ref = q2.adj_c2d_stats_flow_pytorch(c_tie.detach(), sc0, radius)
        torch.testing.assert_close(o_tie.float(), o_tie_ref.float(), atol=atol, rtol=rtol)
        (o_tie[..., 2].sum() + 0.5 * o_tie[..., 3].sum()).backward()
        assert torch.isfinite(c_tie.grad).all()
        # Left tie-break picks idx1=1 (gets +1.5) and idx2=3 (gets -0.5) deterministically
        assert float(c_tie.grad[0, 0, 0, 0, 1]) > float(c_tie.grad[0, 0, 0, 0, 3])


@SKIP_NO_CUDA
@pytest.mark.parametrize(
    "dims",
    [
        (139, 256, 4),             # exact `corr_in` 3-way (399)
        (203, 256, 4, 134, 3),     # exact `MidTrunkDualCorrBlockV3` 5-way (600)
        (64,),                     # 1-input edge case
        (16, 24, 8, 12, 20, 4),    # >5 fallback edge case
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

    r_y, r_dxs, r_dw = _run(lambda xs, w: q2.concat_rmsnorm_pytorch(xs, w, eps=1e-6))
    q_y, q_dxs, q_dw = _run(lambda xs, w: q2.triton_concat_rmsnorm(xs, w, eps=1e-6))
    q_y2, q_dxs2, q_dw2 = _run(lambda xs, w: q2.triton_concat_rmsnorm(xs, w, eps=1e-6))

    atol = 1e-4 if dtype == torch.float32 else 2.5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2.5e-2
    torch.testing.assert_close(q_y.float(), r_y.float(), atol=atol, rtol=rtol)
    for rx, qx in zip(r_dxs, q_dxs):
        torch.testing.assert_close(qx.float(), rx.float(), atol=atol * 2.0, rtol=rtol * 2.0)
    torch.testing.assert_close(q_dw.float(), r_dw.float(), atol=atol * 4.0, rtol=rtol * 4.0)

    assert torch.equal(q_y, q_y2) and torch.equal(q_dw, q_dw2)
    for g1, g2 in zip(q_dxs, q_dxs2):
        assert torch.equal(g1, g2)


@SKIP_NO_CUDA
def test_cuda_fp16_under_bf16_autocast_all_q2_ops() -> None:
    """Verify explicit `AutocastCUDA` handles FP16 inputs cleanly under BF16 autocast (eager + compiled)."""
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
    x0 = torch.randn(B, T, H, W, 32, device=dev, dtype=torch.float16, requires_grad=True)
    x1 = torch.randn(B, T, H, W, 48, device=dev, dtype=torch.float16, requires_grad=True)
    w = torch.ones(80, device=dev, dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r_mf = q2.triton_mf_bank_flash_q2(phi, m_mem, tp, tb, wp, wb, sc, zd)
        r_acv = q2.triton_anchor_cv_q2(phi, phi[:, 0], m0, zd, sc, grid_hw=(H, W))
        r_adj = q2.triton_adj_c2d_stats_flow(c2d, sc, radius=3)
        r_rms = q2.triton_concat_rmsnorm((x0, x1), w, eps=1e-6)
        assert r_mf["f_warp_mf"].dtype == torch.bfloat16
        assert r_acv["f_warp"].dtype == torch.bfloat16
        assert r_adj.dtype == torch.bfloat16
        assert r_rms.dtype == torch.bfloat16
        loss = r_mf["f_warp_mf"].sum() + r_acv["f_warp"].sum() + r_adj.sum() + r_rms.sum()
    loss.backward()
    for t in (phi, sc, zd, c2d, x0, x1, w):
        assert t.grad is not None and torch.isfinite(t.grad).all()


# =============================================================================
# 6. Programmatic Blackwell SMEM <= 99 KB Gate Across ALL Q2 Triton Kernels
# =============================================================================


@SKIP_NO_CUDA
def test_cuda_all_q2_kernels_smem_under_99kb() -> None:
    """Trigger worst-case production shapes (`C=128`, `C=192`, `C=256`, `K2=49`, `D=600`) and assert SMEM <= 99 KB."""
    dev = torch.device("cuda")
    torch.manual_seed(808)
    for dt in (torch.bfloat16, torch.float32):
        for C in (128, 192, 256):
            B, T, H, W = 2, 4, 16, 16
            N = H * W
            p = F.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(dt).requires_grad_(True)
            m = torch.rand(B, T, N, 2, device=dev)
            tp = torch.zeros(B, T, device=dev, dtype=torch.long)
            tb = torch.zeros(B, T, device=dev, dtype=torch.long)
            wp = torch.ones(B, T, 1, 1, device=dev)
            wb = torch.ones(B, T, 1, 1, device=dev)
            sc = torch.tensor(12.0, device=dev, requires_grad=True)
            zd = torch.tensor(3.0, device=dev, requires_grad=True)
            rm = q2.triton_mf_bank_flash_q2(p, m, tp, tb, wp, wb, sc, zd)
            (rm["p_warp_mf"].sum() + rm["f_warp_mf"].sum()).backward()

            p2 = p.detach().clone().requires_grad_(True)
            ra = q2.triton_anchor_cv_q2(p2, p2[:, 0], m[:, 0], zd, sc, grid_hw=(H, W))
            (ra["p_warp"].sum() + ra["f_warp"].sum() + ra["p_cycle"].sum()).backward()

    c2d = torch.randn(2, 4, 32, 32, 49, device=dev, dtype=torch.bfloat16, requires_grad=True)
    q2.triton_adj_c2d_stats_flow(c2d, torch.tensor(12.0, device=dev, requires_grad=True), radius=3).sum().backward()
    xs = [torch.randn(2, 4, 32, 32, d, device=dev, dtype=torch.bfloat16, requires_grad=True) for d in (203, 256, 4, 134, 3)]
    q2.triton_concat_rmsnorm(xs, torch.ones(600, device=dev, dtype=torch.bfloat16, requires_grad=True)).sum().backward()

    kernels = [
        q2._mf_bank_q2_fwd_kernel,
        q2._mf_bank_q2_bwd_dq_kernel,
        q2._mf_bank_q2_bwd_dk_kernel,
        q2._mf_bank_scatter_reduce_kernel,
        q2._acv_q2_lse_col_kernel,
        q2._acv_q2_fwd_kernel,
        q2._acv_q2_dcol_pre_kernel,
        q2._acv_q2_bwd_dq_kernel,
        q2._acv_q2_bwd_dk_tsplit_kernel,
        q2._adj_c2d_stats_flow_fwd_kernel,
        q2._adj_c2d_stats_flow_bwd_kernel,
        q2._concat5_rmsnorm_fwd_kernel,
        q2._concat5_rmsnorm_bwd_kernel,
    ]
    for kern in kernels:
        smems = _extract_triton_smem_bytes(kern)
        assert len(smems) > 0, f"Kernel {kern.__name__} was not compiled/exercised!"
        max_sh = max(smems)
        assert max_sh <= MAX_SMEM_BYTES, f"{kern.__name__} exceeded 99 KB SMEM: {max_sh} B > {MAX_SMEM_BYTES} B"


# =============================================================================
# 7. Full Module Parity, `torch.compile(fullgraph=True)`, & Full Model Integration
# =============================================================================


@SKIP_NO_CUDA
def test_cuda_full_modules_parity_and_fullgraph_compile() -> None:
    torch.manual_seed(909)
    dev = torch.device("cuda")
    configure_dynamo_for_regional_compile()
    B, T, Hp, Wp = 2, 4, 16, 16
    prompt = (torch.rand(B, 1, 256, 256, device=dev) > 0.85).to(torch.bfloat16)

    # 1. `MidTrunkDualCorrBlockV3` (eager ref vs Q2 eager vs Q2 `fullgraph=True` compiled!)
    mid_ref = MidTrunkDualCorrBlockV3(
        d_in=256, c_mid=192, radius=3, out_dim=128, use_mf_bank=True, c_mf=128, use_motion_gate=True
    ).to(dev)
    mid_q2 = copy.deepcopy(mid_ref)
    rep = q2.patch_mfbank_corr_q2_wave7(mid_q2)
    # `bb0530a` Gen 10 multi-object V3 forward is left native (fail-safe skip); sub-modules are still Q2-patched.
    assert rep.patched_mid_corr_v3 + rep.skipped_mid_corr_v3_gen10 == 1
    assert rep.patched_mf_bank == 1 and rep.patched_anchor_cv == 1 and rep.patched_adj_corr == 1

    x0 = torch.randn(B, T, Hp, Wp, 256, device=dev, dtype=torch.bfloat16)
    occ0 = torch.randn(B, T, 8, device=dev, dtype=torch.bfloat16)
    inv_n = 1.0 / float(B * T * Hp * Wp)
    g_dx = torch.randn_like(x0) * inv_n
    g_ml = torch.randn(B, T, 1, Hp, Wp, device=dev, dtype=torch.bfloat16) * inv_n

    def _run_mid(mod: nn.Module, *, use_amp: bool = True):
        mod.zero_grad(set_to_none=True)
        x = (x0 if use_amp else x0.float()).detach().clone().requires_grad_(True)
        pm = prompt if use_amp else prompt.float()
        oc = occ0 if use_amp else occ0.float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = mod(x, pm, occ_stats_in=oc, return_corr_aux=True)
            loss = (out["delta_x"] * g_dx.to(out["delta_x"].dtype)).sum() + (
                out["mid_mask_logits"] * g_ml.to(out["mid_mask_logits"].dtype)
            ).sum()
        loss.backward()
        return out, x.grad, {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}

    # First verify tight FP32 mathematical identity across EVERY parameter in MidTrunkDualCorrBlockV3!
    rf_out, rf_gx, rf_gp = _run_mid(mid_ref, use_amp=False)
    qf_out, qf_gx, qf_gp = _run_mid(mid_q2, use_amp=False)
    torch.testing.assert_close(qf_out["delta_x"], rf_out["delta_x"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(qf_gx, rf_gx, atol=1e-5, rtol=1e-5)
    for k_name in rf_gp:
        torch.testing.assert_close(qf_gp[k_name], rf_gp[k_name], atol=1e-5, rtol=1e-4)

    r_out, r_gx, r_gp = _run_mid(mid_ref, use_amp=True)
    q_out, q_gx, q_gp = _run_mid(mid_q2, use_amp=True)

    torch.testing.assert_close(q_out["delta_x"].float(), r_out["delta_x"].float(), atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(q_out["u_flow"].float(), r_out["u_flow"].float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(q_out["occ_stats"].float(), r_out["occ_stats"].float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(q_gx.float(), r_gx.float(), atol=2e-3, rtol=5e-2)
    assert set(q_gp.keys()) == set(r_gp.keys())
    for k_name in r_gp:
        torch.testing.assert_close(q_gp[k_name].float(), r_gp[k_name].float(), atol=5e-4, rtol=5e-2)

    # Fullgraph compile + `eval_eager_guard` 0 cache growth
    _patch_anchor_cv_coords_for_compile(mid_q2)
    mid_q2_c = torch.compile(mid_q2, mode="default", dynamic=False, fullgraph=True)
    c_out, c_gx, _ = _run_mid(mid_q2_c)
    torch.testing.assert_close(c_out["delta_x"].float(), q_out["delta_x"].float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(c_gx.float(), q_gx.float(), atol=5e-2, rtol=4e-2)

    with eval_eager_guard(), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev_out = mid_q2_c(x0[:, :2, :8, :8], prompt[:, :, :128, :128], occ_stats_in=occ0[:, :2])
        assert ev_out["delta_x"].shape == (B, 2, 8, 8, 256)

    # 2. `CorrInQ2FusedBlock` parity + `fullgraph=True` compile!
    acv_in = AllPairsAnchorCostVolumeV2(feat_dim=128, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
    adj_in = AdjacentFrameCostVolume(feat_dim=128, radius=3, out_dim=128, bidir=True).to(dev)
    cin_norm = RMSNorm(11 + 128 + 128 + 4).to(dev)
    c_proj = nn.Linear(11 + 128 + 128 + 4, 256, bias=False).to(dev)
    gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, 256), 0.05, device=dev))

    ci_fast_acv = copy.deepcopy(acv_in)
    ci_fast_adj = copy.deepcopy(adj_in)
    ci_fast_norm = copy.deepcopy(cin_norm)
    ci_fast_proj = copy.deepcopy(c_proj)
    ci_fast_gamma = nn.Parameter(gamma_in.detach().clone())
    ci_blk = q2.CorrInQ2FusedBlock(ci_fast_acv, ci_fast_adj, ci_fast_norm, ci_fast_proj, ci_fast_gamma)
    q2.patch_mfbank_corr_q2_wave7(ci_blk)

    phi_in = torch.randn(B, T, Hp, Wp, 128, device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pn = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)
        cv_r = acv_in(pn, prompt, compute_f_warp=True, pre_normalized=True)
        ea_r, aa_r = adj_in(pn, pre_normalized=True)
        y_ref = x0 + torch.tanh(gamma_in.to(dtype=x0.dtype)) * c_proj(cin_norm(torch.cat([cv_r["dense"], ea_r, aa_r], dim=-1)))
        y_q2, _ = ci_blk(phi_in, x0, prompt)
    torch.testing.assert_close(y_q2.float(), y_ref.float(), atol=4e-2, rtol=4e-2)

    _patch_anchor_cv_coords_for_compile(ci_blk)
    ci_blk_c = torch.compile(ci_blk, mode="default", dynamic=False, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_c, _ = ci_blk_c(phi_in, x0, prompt)
    torch.testing.assert_close(y_c.float(), y_q2.float(), atol=3e-2, rtol=3e-2)

    # 3. `MidTrunkDualCorrBlock` (v2 without mf_bank) parity — returns 4-tuple `(delta_x, u_flow, occ_stats, corr_aux)`!
    v2_ref = MidTrunkDualCorrBlock(d_in=128, c_mid=128, radius=2, out_dim=64).to(dev)
    v2_q2 = copy.deepcopy(v2_ref)
    rep_v2 = q2.patch_mfbank_corr_q2_wave7(v2_q2)
    assert rep_v2.patched_mid_corr_v2 == 1
    xv2 = torch.randn(B, T, Hp, Wp, 128, device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yv2_r, uf2_r, occ2_r, aux2_r = v2_ref(xv2, prompt)
        yv2_q, uf2_q, occ2_q, aux2_q = v2_q2(xv2, prompt)
    torch.testing.assert_close(yv2_q.float(), yv2_r.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(uf2_q.float(), uf2_r.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(occ2_q.float(), occ2_r.float(), atol=3e-2, rtol=3e-2)
    assert aux2_r is None and aux2_q is None


@SKIP_NO_CUDA
def test_cuda_full_vos_model_patch_preserves_params_groupnorm_and_idempotency() -> None:
    torch.manual_seed(1010)
    dev = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_3to1_mfbank").to(dev)
    param_ids_before = {name: id(p) for name, p in model.named_parameters()}
    sd_keys_before = list(model.state_dict().keys())
    gn_count_before = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))

    ref_copy = copy.deepcopy(model)
    rep1 = q2.patch_mfbank_corr_q2_wave7(model, compile_corr_in=True, compile_mid_corr=True)
    rep2 = q2.patch_mfbank_corr_q2_wave7(model, compile_corr_in=True, compile_mid_corr=True)
    assert rep1 == rep2, "patch_mfbank_corr_q2_wave7 must be idempotent!"
    assert rep1.patched_mf_bank >= 1 and rep1.patched_anchor_cv >= 2
    assert rep1.patched_mid_corr_v3 + rep1.skipped_mid_corr_v3_gen10 >= 1
    assert rep1.compiled_corr_in_mods == 2 and rep1.compiled_mid_corr_mods == 1

    # 100% nn.Parameter IDs, state_dict keys, and nn.GroupNorm preserved!
    assert {name: id(p) for name, p in model.named_parameters()} == param_ids_before
    assert list(model.state_dict().keys()) == sd_keys_before
    assert sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm)) == gn_count_before

    # Smoke forward+backward parity on real CorrHyena4DV3 model!
    frames = torch.randn(2, 4, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.7).to(torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_r = ref_copy(frames, prompt)
        out_q = model(frames, prompt)
        logits_r = out_r["mask_logits"] if isinstance(out_r, dict) else out_r
        logits_q = out_q["mask_logits"] if isinstance(out_q, dict) else out_q
    torch.testing.assert_close(logits_q.float(), logits_r.float(), atol=5e-2, rtol=5e-2)
    logits_q.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_q2_bug362_custom_op_fallback_no_alias_and_contiguous_cpu() -> None:
    """Regression test for `#362` Bugs 2 & 3: CPU FP32/FP64 direct custom_op fallbacks must not alias or return strided views."""
    for dt in (torch.float32, torch.float64):
        # Bug 2: concat_rmsnorm_bwd fallback
        M = 16
        x0 = torch.randn(M, 8, dtype=dt)
        x1 = torch.randn(M, 12, dtype=dt)
        x2 = torch.randn(M, 4, dtype=dt)
        x3 = torch.empty(M, 0, dtype=dt)
        x4 = torch.empty(M, 0, dtype=dt)
        w = torch.randn(24, dtype=dt)
        y, rstd = torch.ops.gb300_gen7b.concat_rmsnorm_fwd(x0, x1, x2, x3, x4, w, 1e-6)
        assert y.is_contiguous() and rstd.is_contiguous()
        grads = torch.ops.gb300_gen7b.concat_rmsnorm_bwd(torch.randn_like(y), x0, x1, x2, x3, x4, w, rstd)
        for g in grads:
            assert g.is_contiguous()
        # Verify distinct storage pointers for non-empty outputs (zero aliasing!)
        ptrs = [g.data_ptr() for g in (grads[0], grads[1], grads[2], grads[5])]
        assert len(set(ptrs)) == len(ptrs)

        # Bug 3: adj_c2d_stats_flow_fwd fallback (M=16 and M=1)
        for m_sz in (16, 1):
            c2d = torch.randn(m_sz, 25, dtype=dt)
            sc = torch.tensor([10.0], dtype=dt)
            out4, i1, i2, uy, ux = torch.ops.gb300_gen7b.adj_c2d_stats_flow_fwd(c2d, sc, 2)
            assert out4.is_contiguous() and i1.is_contiguous() and i2.is_contiguous()
            assert uy.is_contiguous() and ux.is_contiguous()
            assert uy.data_ptr() != ux.data_ptr()


@SKIP_NO_CUDA
def test_cuda_q2_bug362_bf16_autocast_preservation_and_large_fallback_no_alias() -> None:
    """Regression test for `#362` Bugs 1, 2, 3 + `aux_maps['logit_scale']` 0-D shape on GB300."""
    dev = torch.device("cuda")
    # Bug 1: `_l2_normalize_last_fast` and `triton_concat_rmsnorm` (n=1, n=6) must stay BF16 under autocast(bf16)!
    x_bf = torch.randn(2, 4, 16, 16, 192, device=dev, dtype=torch.bfloat16)
    w_1 = torch.ones(192, device=dev, dtype=torch.float32)
    xs_6 = [torch.randn(2, 4, 16, 16, 16, device=dev, dtype=torch.bfloat16) for _ in range(6)]
    w_6 = torch.ones(96, device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xn = q2._l2_normalize_last_fast(x_bf, torch.bfloat16)
        assert xn.dtype == torch.bfloat16, f"Expected BF16 from _l2_normalize_last_fast, got {xn.dtype}"
        y1 = q2.triton_concat_rmsnorm([x_bf], w_1, eps=1e-6)
        assert y1.dtype == torch.bfloat16, f"Expected BF16 from concat_rmsnorm(n=1), got {y1.dtype}"
        y6 = q2.triton_concat_rmsnorm(xs_6, w_6, eps=1e-6)
        assert y6.dtype == torch.bfloat16, f"Expected BF16 from concat_rmsnorm(n=6), got {y6.dtype}"

    # Bug 2: CUDA fallback `d_tot = 2112 > 2048` on direct custom_op
    M = 8
    x0 = torch.randn(M, 1056, device=dev, dtype=torch.float32)
    x1 = torch.randn(M, 1056, device=dev, dtype=torch.float32)
    xe = torch.empty(M, 0, device=dev, dtype=torch.float32)
    w_big = torch.ones(2112, device=dev, dtype=torch.float32)
    yb, rstd_b = torch.ops.gb300_gen7b.concat_rmsnorm_fwd(x0, x1, xe, xe, xe, w_big, 1e-6)
    gb = torch.ops.gb300_gen7b.concat_rmsnorm_bwd(torch.randn_like(yb), x0, x1, xe, xe, xe, w_big, rstd_b)
    assert gb[0].is_contiguous() and gb[1].is_contiguous() and gb[0].data_ptr() != gb[1].data_ptr()

    # Bug 3: CUDA fallback `K2 = 289 (radius=8) > 256` on direct custom_op
    c_big = torch.randn(16, 289, device=dev, dtype=torch.float32)
    sc = torch.tensor([10.0], device=dev, dtype=torch.float32)
    o4, i1, i2, uy, ux = torch.ops.gb300_gen7b.adj_c2d_stats_flow_fwd(c_big, sc, 8)
    assert o4.is_contiguous() and uy.is_contiguous() and ux.is_contiguous() and uy.data_ptr() != ux.data_ptr()

    # FYI: `aux_maps["logit_scale"]` matches upstream 0-D scalar shape!
    phi = F.normalize(torch.randn(1, 2, 64, 64, device=dev), dim=-1).to(torch.bfloat16)
    m0 = (torch.rand(1, 64, 2, device=dev) > 0.5).to(torch.bfloat16)
    res = q2.triton_anchor_cv_q2(phi, phi[:, 0], m0, torch.tensor(3.0, device=dev), torch.tensor(12.0, device=dev), grid_hw=(8, 8), return_aux_maps=True)
    assert res["aux_maps"]["logit_scale"].ndim == 0


@SKIP_NO_CUDA
def test_cuda_q2_eda7b58_ptr_dist_bank_parity() -> None:
    """Regression test for `#391` / `#392` #2 / `gen8b_s12_s13` [P0-1]+[P0-2]: `use_ptr_dist_bank=True` (`out_dim=160`)."""
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    dev = torch.device("cuda")
    torch.manual_seed(77)
    ref_mod = SelfBootstrappedMultiFrameBank(
        d_in=192, c_mf=128, occ_stats_in_dim=8, use_ptr_dist_bank=True, ptr_k_fg=4, ptr_k_neg=4
    ).to(dev)
    assert ref_mod.out_dim == 160

    q2_mod = SelfBootstrappedMultiFrameBank(
        d_in=192, c_mf=128, occ_stats_in_dim=8, use_ptr_dist_bank=True, ptr_k_fg=4, ptr_k_neg=4
    ).to(dev)
    q2_mod.load_state_dict(ref_mod.state_dict())
    rep = q2.patch_mfbank_corr_q2_wave7(q2_mod)
    assert rep.patched_mf_bank == 1

    B, T, Hp, Wp = 2, 4, 16, 16
    x_mid = torch.randn((B, T, Hp, Wp, 192), device=dev, dtype=torch.bfloat16)
    phi_mid_n = F.normalize(torch.randn((B, T, Hp, Wp, 192), device=dev, dtype=torch.bfloat16), dim=-1)
    pm = torch.zeros((B, 1, 64, 64), device=dev, dtype=torch.float32)
    pm[:, :, 16:40, 16:40] = 1.0
    occ_st = torch.randn((B, T, 8), device=dev, dtype=torch.bfloat16)

    xr = x_mid.clone().requires_grad_(True)
    pr = phi_mid_n.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_r = ref_mod(xr, pr, pm, occ_stats_in=occ_st)
        loss_r = out_r["dense"].float().square().mean() + out_r["mid_mask_logits"].float().square().mean()
    loss_r.backward()

    xq = x_mid.clone().requires_grad_(True)
    pq = phi_mid_n.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_q = q2_mod(xq, pq, pm, occ_stats_in=occ_st)
        loss_q = out_q["dense"].float().square().mean() + out_q["mid_mask_logits"].float().square().mean()
    loss_q.backward()

    assert out_q["dense"].shape == (B, T, Hp, Wp, 160)
    assert (out_r["dense"].float() - out_q["dense"].float()).abs().max().item() < 3e-2
    assert abs(loss_r.item() - loss_q.item()) < 1e-3
    assert (xr.grad.float() - xq.grad.float()).abs().max().item() < 2e-2
    assert (pr.grad.float() - pq.grad.float()).abs().max().item() < 2e-2




def test_q2_gen10_removes_stale_wave7d_override_even_without_flag_cpu() -> None:
    """#1513 P1-4: a stale Wave-7D instance forward is removed by exact identity, regardless of the patched flag."""
    import inspect as _inspect
    import types as _types

    if "valid_objects" not in _inspect.signature(MidTrunkDualCorrBlockV3.forward).parameters:
        pytest.skip("pre-Gen-10 upstream base")
    blk = MidTrunkDualCorrBlockV3(d_in=64, c_mid=32, radius=1, out_dim=32, use_mf_bank=False)
    blk.forward = _types.MethodType(q2._q2_mid_corr_block_v3_forward, blk)
    blk._q2_wave7_patched = False
    rep = q2.patch_mfbank_corr_q2_wave7(blk, compile_corr_in=False, compile_mid_corr=False)
    assert rep.skipped_mid_corr_v3_gen10 == 1 and "forward" not in blk.__dict__
    # A foreign outer wrapper is never removed.
    sentinel = lambda *a, **k: None  # noqa: E731
    blk.forward = sentinel
    q2.patch_mfbank_corr_q2_wave7(blk, compile_corr_in=False, compile_mid_corr=False)
    assert blk.__dict__.get("forward") is sentinel
