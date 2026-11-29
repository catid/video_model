"""Unit tests for Gen 8B native `S14` (`L2` Cross-Block Deferred Residual + `Q1` Interior `NVFP4` Shared-QKV/O)."""

from __future__ import annotations

import gc
import inspect
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.vos import nvfp4_mlp as nvfp4_mlp_mod
from second_opt.vos import nvfp4_qkv as nvfp4_qkv_mod
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_fused import fused_rmsnorm_asym_kv_qkv_mxfp8, fused_rmsnorm_shared_qkv_mxfp8
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.models import BaseVOSModel, VOSHybridBlock, VOSMLP, partition_vos_model
from second_opt.vos.nvfp4_mlp import (
    NVFP4_RING_SLOTS,
    enable_nvfp4_mlp,
    is_nvfp4_available,
    mark_nvfp4_amax_ring_seeded,
    reset_nvfp4_amax_rings,
    seed_nvfp4_sr_rank,
    set_nvfp4_enabled,
)
from second_opt.vos.nvfp4_qkv import (
    DEFAULT_QKV_HEADROOMS,
    NVFP4_QKV_RING_NUM_SITES,
    QKV_SITE_DK,
    QKV_SITE_DO,
    QKV_SITE_DQ,
    QKV_SITE_DQKV,
    QKV_SITE_DV,
    QKV_SITE_O_IN,
    QKV_SITE_WK,
    QKV_SITE_WO,
    QKV_SITE_WQ,
    QKV_SITE_WQKV,
    QKV_SITE_WV,
    _s14_fused_add_cat_prefix_v1,
    _s14_fused_rmsnorm_mxfp8_quant_v1,
    _s14_fused_rmsnorm_nvfp4_quant_v1,
    _s14_nvfp4_batched3_delayed_v1,
    _s14_nvfp4_bhld_quant_delayed_v1,
    _s14_rmsnorm_bwd_asym_kv_dsum_v1,
    can_use_l2_rmsnorm_asym_qkv,
    can_use_l2_rmsnorm_qkv,
    can_use_nvfp4_qkv,
    create_nvfp4_qkv_amax_ring,
    enable_nvfp4_qkv,
    fused_add_cat_prefix,
    fused_add_rmsnorm_asym_kv_qkv_mxfp8,
    fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8,
    fused_add_rmsnorm_shared_qkv_mxfp8,
    fused_add_rmsnorm_shared_qkv_nvfp4,
    fused_bhld_out_proj_nvfp4,
    nvfp4_linear_q1,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _f32_to_i32(v: float) -> int:
    return int(torch.tensor(v, dtype=torch.float32).view(torch.int32).item())


def _eager_rmsnorm_qkv_ref(
    x: torch.Tensor,
    res: torch.Tensor | None,
    nw: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_sum = (x + res) if res is not None else x
    rstd = torch.rsqrt(x_sum.float().square().mean(dim=-1, keepdim=True) + eps)
    h = x_sum.float() * rstd * nw.float()
    q = F.linear(h, wq.float())
    k = F.linear(h, wk.float())
    v = F.linear(h, wv.float())
    return x_sum, h, q, k, v


def _eager_asym_rmsnorm_qkv_ref(
    x: torch.Tensor,
    res: torch.Tensor | None,
    nw: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    thw: tuple[int, int, int],
    n_prefix: int,
    stride: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, D = x.shape
    T, H, W = thw
    x_sum = (x + res) if res is not None else x
    rstd = torch.rsqrt(x_sum.float().square().mean(dim=-1, keepdim=True) + eps)
    h = x_sum.float() * rstd * nw.float()
    cut = n_prefix + H * W
    h_full = h[:, :cut]
    h_rest = h[:, cut:].reshape(B * (T - 1), H, W, D).permute(0, 3, 1, 2).contiguous()
    h_pool = F.avg_pool2d(h_rest, kernel_size=stride, stride=stride, ceil_mode=True, count_include_pad=False)
    H_k, W_k = h_pool.shape[2], h_pool.shape[3]
    h_kv = torch.cat([h_full, h_pool.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, D)], dim=1)
    q = F.linear(h, wq.float())
    k = F.linear(h_kv, wk.float())
    v = F.linear(h_kv, wv.float())
    return x_sum, q, k, v


def test_s14_hygiene_and_static_invariants() -> None:
    """Verify zero monkey-patching, zero gb300_lab/private Autocast internals, zero duplicate SR counter, and 2.50x headrooms."""
    src_code = "\n".join(ln for ln in inspect.getsource(nvfp4_qkv_mod).splitlines() if not ln.lstrip().startswith("#"))
    for forbidden in (
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        "__class__ =",
        "types.MethodType",
        "gb300_speedup_lab",
        "gb300_lab::",
        "_SR_STEP_COUNTER =",
        "_Wave7GDN2CoreWoFusedFn",
        "_Wave7HyenaOuterGateWo",
        "patch_trunk_crossblock_l2_q1",
        "run_crossblock_trunk_sequence",
        "RMSNorm2D",
    ):
        assert forbidden not in src_code, f"Forbidden pattern found in nvfp4_qkv.py: {forbidden!r}"

    # Verify 2.50x gradient headroom on DQ, DK, DV, DO, DQKV
    for site in (QKV_SITE_DQ, QKV_SITE_DK, QKV_SITE_DV, QKV_SITE_DO, QKV_SITE_DQKV):
        assert DEFAULT_QKV_HEADROOMS[site] == 2.50
    for site in (QKV_SITE_WQ, QKV_SITE_WK, QKV_SITE_WV, QKV_SITE_WO, QKV_SITE_WQKV):
        assert DEFAULT_QKV_HEADROOMS[site] == 1.25

    # Verify all 6 custom ops are registered under second_opt::s14_*
    for op_name in (
        "s14_fused_rmsnorm_mxfp8_quant_v1",
        "s14_fused_rmsnorm_nvfp4_quant_v1",
        "s14_nvfp4_batched3_delayed_v1",
        "s14_rmsnorm_bwd_asym_kv_dsum_v1",
        "s14_fused_add_cat_prefix_v1",
        "s14_nvfp4_bhld_quant_delayed_v1",
    ):
        assert hasattr(torch.ops.second_opt, op_name), f"Missing second_opt::{op_name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [2048, 1536])
@pytest.mark.parametrize("has_res", [False, True])
@pytest.mark.parametrize("return_y", [False, True])
def test_s14_l2_shared_qkv_mxfp8_parity_d2048_and_d1536(D: int, has_res: bool, return_y: bool) -> None:
    """Verify `L2` fused `(Add+)RMSNorm + Shared-QKV MXFP8` matches FP32 ref & `fp8_fused` on D=2048 and D=1536."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ required")

    torch.manual_seed(901 + D)
    B, L = 2, 168  # M = 336 (non-128-multiple!)
    x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5 if has_res else None
    nw0 = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    wq0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wk0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wv0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)

    gq = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gk = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gv = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gy = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.3
    gs = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.3

    xf, nwf, wqf, wkf, wvf = [t.clone().requires_grad_(True) for t in (x0, nw0, wq0, wk0, wv0)]
    rf = r0.clone().requires_grad_(True) if r0 is not None else None
    xr, nwr, wqr, wkr, wvr = [t.float().detach().requires_grad_(True) for t in (x0, nw0, wq0, wk0, wv0)]
    rr = r0.float().detach().requires_grad_(True) if r0 is not None else None

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_f, y_f, q_f, k_f, v_f = fused_add_rmsnorm_shared_qkv_mxfp8(
            xf, rf, nwf, wqf, wkf, wvf, eps=1e-6, return_y=return_y
        )
    xs_r, y_r, q_r, k_r, v_r = _eager_rmsnorm_qkv_ref(xr, rr, nwr, wqr, wkr, wvr, eps=1e-6)

    assert _cos_sim(xs_f, xs_r) >= 0.9999
    if return_y:
        assert y_f is not None and _cos_sim(y_f, y_r) >= 0.9995
    else:
        assert y_f is None
    for nm, a, b in (("q", q_f, q_r), ("k", k_f, k_r), ("v", v_f, v_r)):
        assert _cos_sim(a, b) >= 0.995, f"L2 MXFP8 D={D} {nm} fwd cos={_cos_sim(a, b):.5f}"

    # Also compare vs existing fp8_fused.fused_rmsnorm_shared_qkv_mxfp8 when has_res=False
    if not has_res:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, q_ff, k_ff, v_ff = fused_rmsnorm_shared_qkv_mxfp8(x0, nw0, wq0, wk0, wv0, eps=1e-6, return_y=return_y)
        assert _cos_sim(q_f, q_ff) >= 0.9999
        assert _cos_sim(k_f, k_ff) >= 0.9999
        assert _cos_sim(v_f, v_ff) >= 0.9999

    loss_f = (q_f.float() * gq.float()).sum() + (k_f.float() * gk.float()).sum() + (v_f.float() * gv.float()).sum()
    loss_r = (q_r * gq.float()).sum() + (k_r * gk.float()).sum() + (v_r * gv.float()).sum()
    if return_y and y_f is not None:
        loss_f = loss_f + (y_f.float() * gy.float()).sum()
        loss_r = loss_r + (y_r * gy.float()).sum()
    if has_res:
        loss_f = loss_f + (xs_f.float() * gs.float()).sum()
        loss_r = loss_r + (xs_r * gs.float()).sum()
    loss_f.backward()
    loss_r.backward()

    # Exact FP32 dw check!
    for w_param in (wqf, wkf, wvf):
        assert w_param.grad is not None and w_param.grad.dtype == torch.float32
    for nm, a, b in (
        ("dx", xf.grad, xr.grad),
        ("dnw", nwf.grad, nwr.grad),
        ("dwq", wqf.grad, wqr.grad),
        ("dwk", wkf.grad, wkr.grad),
        ("dwv", wvf.grad, wvr.grad),
    ):
        assert a is not None and torch.isfinite(a).all()
        assert _cos_sim(a, b) >= 0.990, f"L2 MXFP8 D={D} {nm} bwd cos={_cos_sim(a, b):.5f}"
    if has_res:
        assert rf is not None and rf.grad is not None and rr is not None and rr.grad is not None
        assert _cos_sim(rf.grad, rr.grad) >= 0.990


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [2048, 1536])
def test_s14_q1_shared_qkv_nvfp4_packed3_partial_grad_and_large_shapes(D: int) -> None:
    """Verify `Q1` NVFP4 Shared-QKV (Step-0 seed -> Step-1..3 packed-3 WQKV/DQKV + partial-grad unpack + FP32 dw)."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(902 + D)
    ring = create_nvfp4_qkv_amax_ring(device)
    nw0 = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    wq0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wk0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wv0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)

    # Step 0 (cold exact seed -> seeds WQ/WK/WV -> WQKV and DQ/DK/DV -> DQKV) -> Steps 1..2 (packed-3 1-GEMM wgrad+dgrad!)
    B, L = 2, 168  # M = 336 (non-128-multiple)
    for step in range(3):
        x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * (0.5 + 0.05 * step)
        r0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
        gq = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
        gk = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
        gv = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
        gy = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.2
        gs = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.2

        xf, rf, nwf, wqf, wkf, wvf = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
        xr, rr, nwr, wqr, wkr, wvr = [t.float().detach().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_f, y_f, q_f, k_f, v_f = fused_add_rmsnorm_shared_qkv_nvfp4(
                xf, rf, nwf, wqf, wkf, wvf,
                amax_ring=ring, eps=1e-6, return_y=True, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
            )
        xs_r, y_r, q_r, k_r, v_r = _eager_rmsnorm_qkv_ref(xr, rr, nwr, wqr, wkr, wvr, eps=1e-6)

        assert _cos_sim(xs_f, xs_r) >= 0.9999
        assert y_f is not None and _cos_sim(y_f, y_r) >= 0.9995
        for nm, a, b in (("q", q_f, q_r), ("k", k_f, k_r), ("v", v_f, v_r)):
            assert _cos_sim(a, b) >= 0.975, f"Q1 D={D} step={step} {nm} fwd cos={_cos_sim(a, b):.5f}"

        (
            (q_f.float() * gq.float()).sum()
            + (k_f.float() * gk.float()).sum()
            + (v_f.float() * gv.float()).sum()
            + (y_f.float() * gy.float()).sum()
            + (xs_f.float() * gs.float()).sum()
        ).backward()
        (
            (q_r * gq.float()).sum()
            + (k_r * gk.float()).sum()
            + (v_r * gv.float()).sum()
            + (y_r * gy.float()).sum()
            + (xs_r * gs.float()).sum()
        ).backward()

        assert wqf.grad is not None and wqf.grad.dtype == torch.float32
        assert wkf.grad is not None and wkf.grad.dtype == torch.float32
        assert wvf.grad is not None and wvf.grad.dtype == torch.float32
        for nm, a, b in (
            ("dx", xf.grad, xr.grad),
            ("dres", rf.grad, rr.grad),
            ("dnw", nwf.grad, nwr.grad),
            ("dwq", wqf.grad, wqr.grad),
            ("dwk", wkf.grad, wkr.grad),
            ("dwv", wvf.grad, wvr.grad),
        ):
            assert a is not None and torch.isfinite(a).all()
            assert _cos_sim(a, b) >= 0.955, f"Q1 D={D} step={step} {nm} bwd cos={_cos_sim(a, b):.5f}"

        # Confirm packed-3 WQKV and DQKV are seeded after Step 0!
        assert nvfp4_mlp_mod._is_ring_site_seeded(ring, QKV_SITE_WQKV)
        assert nvfp4_mlp_mod._is_ring_site_seeded(ring, QKV_SITE_DQKV)

    # Partial-grad unpack test: ring has WQKV seeded (packed_w=True in forward), backward receives grad_k=None!
    x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gq = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gv = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    xf, rf, nwf, wqf, wkf, wvf = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]
    xr, rr, nwr, wqr, wkr, wvr = [t.float().detach().requires_grad_(True) for t in (x0, r0, nw0, wq0, wk0, wv0)]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, _, q_f, _, v_f = fused_add_rmsnorm_shared_qkv_nvfp4(
            xf, rf, nwf, wqf, wkf, wvf, amax_ring=ring, eps=1e-6, return_y=False, use_rht=True, use_bwd_sr=True
        )
    _, _, q_r, _, v_r = _eager_rmsnorm_qkv_ref(xr, rr, nwr, wqr, wkr, wvr, eps=1e-6)
    ((q_f.float() * gq.float()).sum() + (v_f.float() * gv.float()).sum()).backward()
    ((q_r * gq.float()).sum() + (v_r * gv.float()).sum()).backward()

    assert wkf.grad is None
    assert wqf.grad is not None and wqf.grad.dtype == torch.float32
    assert wvf.grad is not None and wvf.grad.dtype == torch.float32
    for nm, a, b in (("dx", xf.grad, xr.grad), ("dres", rf.grad, rr.grad), ("dnw", nwf.grad, nwr.grad), ("dwq", wqf.grad, wqr.grad), ("dwv", wvf.grad, wvr.grad)):
        assert a is not None and torch.isfinite(a).all()
        assert _cos_sim(a, b) >= 0.955, f"Partial-grad unpack D={D} {nm} cos={_cos_sim(a, b):.5f}"

    # Verify production Gen 8B token counts (M=18464 @ 384^2, M=32800 @ 512^2 T=8, M=65600 @ T=16 on D=2048)
    if D == 2048:
        for M_prod in (18464, 32800, 65600):
            xp = torch.randn(1, M_prod, D, device=device, dtype=torch.bfloat16) * 0.4
            rp = torch.randn(1, M_prod, D, device=device, dtype=torch.bfloat16) * 0.4
            xp.requires_grad_(True)
            rp.requires_grad_(True)
            wq_p = wq0.clone().requires_grad_(True)
            wk_p = wk0.clone().requires_grad_(True)
            wv_p = wv0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs_p, _, q_p, k_p, v_p = fused_add_rmsnorm_shared_qkv_nvfp4(
                    xp, rp, nw0, wq_p, wk_p, wv_p, amax_ring=ring, eps=1e-6
                )
            assert q_p.shape == (1, M_prod, D) and torch.isfinite(q_p).all()
            (q_p.float().mean() + k_p.float().mean() + v_p.float().mean() + xs_p.float().mean()).backward()
            assert xp.grad is not None and torch.isfinite(xp.grad).all()
            assert wq_p.grad is not None and wq_p.grad.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [2048, 1536])
@pytest.mark.parametrize("has_res", [False, True])
def test_s14_asym_kv_l2_mxfp8_and_q1_hybrid_q_nvfp4_kv_mxfp8(D: int, has_res: bool) -> None:
    """Verify AsymKV `L2` MXFP8 and `Q1` Hybrid (`wq` NVFP4 + `wk/wv` strictly MXFP8) with `HAS_DSUM=True`."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(903 + D)
    B, T, H, W, R_pre, stride = 2, 4, 16, 16, 8, 2
    L = R_pre + T * H * W
    L_kv = R_pre + H * W + (T - 1) * ((H + stride - 1) // stride) * ((W + stride - 1) // stride)

    x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    r0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5 if has_res else None
    nw0 = 1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)
    wq0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wk0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    wv0 = torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)
    gq = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5
    gk = torch.randn(B, L_kv, D, device=device, dtype=torch.bfloat16) * 0.5
    gv = torch.randn(B, L_kv, D, device=device, dtype=torch.bfloat16) * 0.5
    gs = torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.3

    # Reference FP32
    xr, nwr, wqr, wkr, wvr = [t.float().detach().requires_grad_(True) for t in (x0, nw0, wq0, wk0, wv0)]
    rr = r0.float().detach().requires_grad_(True) if r0 is not None else None
    xs_r, q_r, k_r, v_r = _eager_asym_rmsnorm_qkv_ref(xr, rr, nwr, wqr, wkr, wvr, (T, H, W), R_pre, stride)
    loss_r = (q_r * gq.float()).sum() + (k_r * gk.float()).sum() + (v_r * gv.float()).sum()
    if has_res:
        loss_r = loss_r + (xs_r * gs.float()).sum()
    loss_r.backward()

    # 1. L2 AsymKV MXFP8
    x8, nw8, wq8, wk8, wv8 = [t.clone().requires_grad_(True) for t in (x0, nw0, wq0, wk0, wv0)]
    r8 = r0.clone().requires_grad_(True) if r0 is not None else None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_8, q_8, k_8, v_8 = fused_add_rmsnorm_asym_kv_qkv_mxfp8(
            x8, r8, nw8, wq8, wk8, wv8, thw=(T, H, W), n_prefix_tokens=R_pre, stride=stride, eps=1e-6
        )
    assert _cos_sim(xs_8, xs_r) >= 0.9999
    assert _cos_sim(q_8, q_r) >= 0.995
    assert _cos_sim(k_8, k_r) >= 0.995
    assert _cos_sim(v_8, v_r) >= 0.995
    if not has_res:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_ff, k_ff, v_ff = fused_rmsnorm_asym_kv_qkv_mxfp8(
                x0, nw0, wq0, wk0, wv0, thw=(T, H, W), n_prefix_tokens=R_pre, stride=stride, eps=1e-6
            )
        assert _cos_sim(q_8, q_ff) >= 0.9999
        assert _cos_sim(k_8, k_ff) >= 0.9999
        assert _cos_sim(v_8, v_ff) >= 0.9999

    loss_8 = (q_8.float() * gq.float()).sum() + (k_8.float() * gk.float()).sum() + (v_8.float() * gv.float()).sum()
    if has_res:
        loss_8 = loss_8 + (xs_8.float() * gs.float()).sum()
    loss_8.backward()
    for nm, a, b in (("dx", x8.grad, xr.grad), ("dnw", nw8.grad, nwr.grad), ("dwq", wq8.grad, wqr.grad), ("dwk", wk8.grad, wkr.grad), ("dwv", wv8.grad, wvr.grad)):
        assert a is not None and _cos_sim(a, b) >= 0.990, f"L2 AsymKV D={D} {nm} cos={_cos_sim(a, b):.5f}"
    if has_res:
        assert r8 is not None and r8.grad is not None and rr is not None and rr.grad is not None
        assert _cos_sim(r8.grad, rr.grad) >= 0.990

    # 2. Q1 Hybrid AsymKV (wq NVFP4, wk/wv strictly MXFP8 -> wk/wv fwd+bwd match L2 MXFP8 bit-tightly!)
    ring = create_nvfp4_qkv_amax_ring(device)
    for step in range(2):
        x4, nw4, wq4, wk4, wv4 = [t.clone().requires_grad_(True) for t in (x0, nw0, wq0, wk0, wv0)]
        r4 = r0.clone().requires_grad_(True) if r0 is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_4, q_4, k_4, v_4 = fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                x4, r4, nw4, wq4, wk4, wv4,
                thw=(T, H, W), n_prefix_tokens=R_pre, stride=stride,
                amax_ring=ring, eps=1e-6, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
            )
        # k_4 and v_4 MUST be strictly MXFP8 (matching k_8 / v_8 with >= 0.9999 cos!)
        assert _cos_sim(k_4, k_8) >= 0.9999, f"AsymKV wk must stay MXFP8, cos={_cos_sim(k_4, k_8):.6f}"
        assert _cos_sim(v_4, v_8) >= 0.9999, f"AsymKV wv must stay MXFP8, cos={_cos_sim(v_4, v_8):.6f}"
        assert _cos_sim(q_4, q_r) >= 0.975

        loss_4 = (q_4.float() * gq.float()).sum() + (k_4.float() * gk.float()).sum() + (v_4.float() * gv.float()).sum()
        if has_res:
            loss_4 = loss_4 + (xs_4.float() * gs.float()).sum()
        loss_4.backward()
        assert wq4.grad is not None and wq4.grad.dtype == torch.float32
        assert wk4.grad is not None and wk4.grad.dtype == torch.float32
        assert wv4.grad is not None and wv4.grad.dtype == torch.float32
        # Verify WK/WV ring sites were NEVER touched (strictly MXFP8!)
        assert int(ring[QKV_SITE_WK].abs().sum().item()) == 0
        assert int(ring[QKV_SITE_WV].abs().sum().item()) == 0
        assert int(ring[QKV_SITE_DK].abs().sum().item()) == 0
        assert int(ring[QKV_SITE_DV].abs().sum().item()) == 0
        # Verify dwk/dwv match L2 MXFP8 almost bit-exactly
        assert _cos_sim(wk4.grad, wk8.grad) >= 0.9999
        assert _cos_sim(wv4.grad, wv8.grad) >= 0.9999
        for nm, a, b in (("dx", x4.grad, xr.grad), ("dnw", nw4.grad, nwr.grad), ("dwq", wq4.grad, wqr.grad)):
            assert a is not None and _cos_sim(a, b) >= 0.955, f"Q1 AsymKV D={D} step={step} {nm} cos={_cos_sim(a, b):.5f}"
        if has_res:
            assert r4 is not None and r4.grad is not None and rr is not None and rr.grad is not None
            assert _cos_sim(r4.grad, rr.grad) >= 0.955


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("H,L", [(16, 4616), (12, 8200)])
def test_s14_bhld_out_proj_nvfp4_and_nvfp4_linear_q1_parity(H: int, L: int) -> None:
    """Verify strided `BHLD -> NVFP4` (`FA3D wo`, `H=16/12, head_dim=128, L=4616/8200`) and `nvfp4_linear_q1`."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(904 + H)
    B, D = 1, 128
    C = H * D
    # Build non-contiguous strided BHLD matching SDPA output (B, L, H, D).transpose(1, 2)
    base_blhd = torch.randn(B, L, H, D, device=device, dtype=torch.bfloat16) * 0.5
    attn_bhld_0 = base_blhd.transpose(1, 2)  # strided [B, H, L, D] with stride(3) == 1
    assert not attn_bhld_0.is_contiguous() and attn_bhld_0.stride(3) == 1
    wo0 = torch.randn(C, C, device=device, dtype=torch.float32) * (C ** -0.5)
    g_out = torch.randn(B, L, C, device=device, dtype=torch.bfloat16) * 0.5

    ring = create_nvfp4_qkv_amax_ring(device)
    for step in range(2):
        af = attn_bhld_0.detach().clone().requires_grad_(True)
        wf = wo0.clone().requires_grad_(True)
        ar = attn_bhld_0.detach().float().requires_grad_(True)
        wr = wo0.clone().requires_grad_(True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yf = fused_bhld_out_proj_nvfp4(
                af, wf, amax_ring=ring, rotate_ring=True, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
            )
        yr = F.linear(ar.transpose(1, 2).reshape(B, L, C), wr)
        assert yf.shape == (B, L, C) and _cos_sim(yf, yr) >= 0.975

        (yf.float() * g_out.float()).sum().backward()
        (yr * g_out.float()).sum().backward()
        assert wf.grad is not None and wf.grad.dtype == torch.float32
        assert af.grad is not None and af.grad.shape == (B, H, L, D)
        assert _cos_sim(af.grad, ar.grad) >= 0.960
        assert _cos_sim(wf.grad, wr.grad) >= 0.960

    # Standalone nvfp4_linear_q1 parity + FP32 dw
    ring_lin = create_nvfp4_qkv_amax_ring(device)
    x_lin = torch.randn(2, 168, C, device=device, dtype=torch.bfloat16) * 0.5
    gl = torch.randn(2, 168, C, device=device, dtype=torch.bfloat16) * 0.5
    for step in range(2):
        xf = x_lin.clone().requires_grad_(True)
        wf = wo0.clone().requires_grad_(True)
        xr = x_lin.float().detach().requires_grad_(True)
        wr = wo0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yf = nvfp4_linear_q1(xf, wf, amax_ring=ring_lin, rotate_ring=True, use_rht=True, use_bwd_sr=True)
        yr = F.linear(xr, wr)
        assert _cos_sim(yf, yr) >= 0.975
        (yf.float() * gl.float()).sum().backward()
        (yr * gl.float()).sum().backward()
        assert wf.grad is not None and wf.grad.dtype == torch.float32
        assert xf.grad is not None and _cos_sim(xf.grad, xr.grad) >= 0.960
        assert _cos_sim(wf.grad, wr.grad) >= 0.960


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("R", [0, 8])
def test_s14_fused_add_cat_prefix_and_faketensor_autocast(R: int) -> None:
    """Verify `fused_add_cat_prefix` fwd/bwd parity + FakeTensorMode/AutocastCUDA on all 6 `second_opt::s14_*` ops."""
    device = torch.device("cuda")
    torch.manual_seed(905 + R)
    B, L_tok, D = 2, 160, 512
    regs0 = torch.randn(B, R, D, device=device, dtype=torch.bfloat16) * 0.5
    x0 = torch.randn(B, L_tok, D, device=device, dtype=torch.bfloat16) * 0.5
    res0 = torch.randn(B, L_tok, D, device=device, dtype=torch.bfloat16) * 0.5
    g = torch.randn(B, R + L_tok, D, device=device, dtype=torch.bfloat16) * 0.5

    rf, xf, sf = [t.clone().requires_grad_(True) for t in (regs0, x0, res0)]
    rr, xr, sr = [t.float().detach().requires_grad_(True) for t in (regs0, x0, res0)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_f = fused_add_cat_prefix(rf, xf, sf)
    out_r = torch.cat([rr, xr + sr], dim=1)
    assert out_f.shape == (B, R + L_tok, D) and out_f.dtype == torch.bfloat16
    assert _cos_sim(out_f, out_r) >= 0.9999

    (out_f.float() * g.float()).sum().backward()
    (out_r * g.float()).sum().backward()
    assert rf.grad is not None and xf.grad is not None and sf.grad is not None
    if R > 0:
        assert _cos_sim(rf.grad, rr.grad) >= 0.9999
    assert _cos_sim(xf.grad, xr.grad) >= 0.9999
    assert _cos_sim(sf.grad, sr.grad) >= 0.9999

    if R == 8:
        M, K = 320, 512
        with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fx = torch.empty((M, K), device="cuda", dtype=torch.float32)
            fnw = torch.empty((K,), device="cuda", dtype=torch.float32)
            frstd = torch.empty((M,), device="cuda", dtype=torch.float32)
            fw = torch.empty((K, K), device="cuda", dtype=torch.float32)
            fring = torch.empty((NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS), device="cuda", dtype=torch.int32)

            xs8, y8, rs8, qr8, sr8, qc8, sc8 = _s14_fused_rmsnorm_mxfp8_quant_v1(fx, fx, fnw, 1e-6, True, True, True)
            assert xs8.dtype == torch.bfloat16 and y8.dtype == torch.bfloat16 and rs8.dtype == torch.float32
            assert qr8.dtype == torch.float8_e4m3fn and sr8.dtype == torch.float8_e8m0fnu

            xs4, y4, rs4, qr4, sr4, qc4, sc4, sgr, sgc = _s14_fused_rmsnorm_nvfp4_quant_v1(
                fx, fx, fnw, 1e-6, True, True, True, True, True
            )
            assert xs4.dtype == torch.bfloat16 and qr4.dtype == torch.float4_e2m1fn_x2 and sr4.dtype == torch.float8_e4m3fn
            assert sgr.dtype == torch.float32 and sgc.dtype == torch.float32

            bqr, bsr, bqc, bsc, bsg = _s14_nvfp4_batched3_delayed_v1(
                fw, fw, fw, fring, QKV_SITE_WQKV, 1.25, 0, True, False, False, 0, True, True
            )
            assert bqr.shape == (3, K, K // 2) and bqr.dtype == torch.float4_e2m1fn_x2 and bsg.dtype == torch.float32

            M_a = 2 * (8 + 4 * 16 * 16)
            M_kv_a = 2 * (8 + 16 * 16 + 3 * 8 * 8)
            fxa = torch.empty((M_a, K), device="cuda", dtype=torch.float32)
            fkv = torch.empty((M_kv_a, K), device="cuda", dtype=torch.float32)
            frstda = torch.empty((M_a,), device="cuda", dtype=torch.float32)
            fdxa, fdwa = _s14_rmsnorm_bwd_asym_kv_dsum_v1(
                fxa, fnw, frstda, fxa, fkv, fkv, fxa, True, True, True, True, 2, 8 + 4 * 16 * 16, 8, 4, 16, 16, 2
            )
            assert fdxa.dtype == torch.bfloat16 and fdwa.dtype == torch.float32

            fcat = _s14_fused_add_cat_prefix_v1(
                torch.empty((2, 8, K), device="cuda", dtype=torch.float32),
                torch.empty((2, 64, K), device="cuda", dtype=torch.float32),
                torch.empty((2, 64, K), device="cuda", dtype=torch.float32),
            )
            assert fcat.shape == (2, 72, K) and fcat.dtype == torch.bfloat16

            fbhld = torch.empty((2, 4, 80, 128), device="cuda", dtype=torch.float32)
            bhr, bhsr, bhc, bhsc, bhsg = _s14_nvfp4_bhld_quant_delayed_v1(
                fbhld, fring, QKV_SITE_O_IN, 1.5, True, True, True, False
            )
            assert bhr.dtype == torch.float4_e2m1fn_x2 and bhsr.dtype == torch.float8_e4m3fn and bhsg.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_s14_grad_checkpoint_single_rotate_and_no_grad_zero_mutation(use_reentrant: bool) -> None:
    """Verify `[P1-1]` `torch.no_grad()` ZERO ring mutation across all 4 NVFP4 primitives & `grad_checkpoint` single rotate."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(906)
    B, T, H, W, R_pre, D = 2, 2, 8, 8, 4, 256
    L = R_pre + T * H * W
    L_kv = R_pre + H * W + (T - 1) * 4 * 4

    def _make_marker_ring() -> torch.Tensor:
        ring = create_nvfp4_qkv_amax_ring(device)
        vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 5.0], device=device, dtype=torch.float32).view(torch.int32)
        ring.copy_(vals.unsqueeze(0).expand(NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS))
        mark_nvfp4_amax_ring_seeded(ring, (1 << NVFP4_QKV_RING_NUM_SITES) - 1)
        return ring

    # 1. Shared-QKV NVFP4 under grad_checkpoint: exact 1-slot shift!
    ring_qkv = _make_marker_ring()
    x = (torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    r = (torch.randn(B, L, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw = (1.0 + 0.1 * torch.randn(D, device=device, dtype=torch.float32)).requires_grad_(True)
    wq = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
    wk = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
    wv = (torch.randn(D, D, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)

    def _run_qkv(xi, ri, nwi, wqi, wki, wvi):
        xs, _, q, k, v = fused_add_rmsnorm_shared_qkv_nvfp4(
            xi, ri, nwi, wqi, wki, wvi, amax_ring=ring_qkv, eps=1e-6, use_rht=True, use_bwd_sr=True
        )
        return xs + q + k + v

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = grad_ckpt(_run_qkv, x, r, nw, wq, wk, wv, use_reentrant=use_reentrant)
    out.float().square().mean().backward()

    hist = ring_qkv.view(torch.float32).cpu()
    for site in (QKV_SITE_WQKV, QKV_SITE_DQKV):
        assert hist[site, 0].item() == pytest.approx(5.0), f"reentrant={use_reentrant} site={site} h={hist[site].tolist()}"
        assert hist[site, 1].item() == pytest.approx(1.0)
        assert hist[site, 2].item() == pytest.approx(2.0)
        assert hist[site, 3].item() == pytest.approx(3.0)
        assert hist[site, 4].item() == pytest.approx(5.0)
        assert hist[site, 5].item() > 0.0

    # 2. [P1-1] torch.no_grad() MUST NEVER mutate amax_ring or _RING_SEEDED_MASK across ALL 4 NVFP4 primitives!
    if not use_reentrant:
        attn_bhld = torch.randn(B, 2, L, 128, device=device, dtype=torch.bfloat16) * 0.5
        for seeded_case in (False, True):
            ring_ng = _make_marker_ring() if seeded_case else create_nvfp4_qkv_amax_ring(device)
            snap = ring_ng.clone()
            mask_before = nvfp4_mlp_mod._RING_SEEDED_MASK.get(nvfp4_mlp_mod._ring_key(ring_ng), 0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fused_add_rmsnorm_shared_qkv_nvfp4(x, r, nw, wq, wk, wv, amax_ring=ring_ng, use_delayed_amax=True)
                fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                    x, r, nw, wq, wk, wv, thw=(T, H, W), n_prefix_tokens=R_pre, stride=2,
                    amax_ring=ring_ng, use_delayed_amax=True,
                )
                fused_bhld_out_proj_nvfp4(attn_bhld, wq, amax_ring=ring_ng, rotate_ring=True, use_delayed_amax=True)
                nvfp4_linear_q1(x, wq, amax_ring=ring_ng, rotate_ring=True, use_delayed_amax=True)
            assert torch.equal(ring_ng, snap), f"[P1-1] no_grad mutated ring (seeded={seeded_case})!"
            assert nvfp4_mlp_mod._RING_SEEDED_MASK.get(nvfp4_mlp_mod._ring_key(ring_ng), 0) == mask_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s14_unified_lifecycle_enable_cooldown_reset_sr_seed_and_gc() -> None:
    """Verify §5.1 interior-only `enable_nvfp4_qkv`, `min_m`, unified `set_nvfp4_enabled`/`reset_nvfp4_amax_rings`/`seed_nvfp4_sr_rank`, and state_dict parity."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(907)
    blocks = nn.ModuleList([
        VOSHybridBlock(
            d_model=512, d_ff=1024, kind=("A" if i in (3, 7) else "G"),
            l_cache=(4, 16, 16), mlp_type="relu2", head_dim=128,
            rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=24,
        )
        for i in range(8)
    ]).to(device)
    class _MiniTrunk(BaseVOSModel):
        def __init__(self, blks: nn.ModuleList) -> None:
            super().__init__()
            self.blocks = blks

        def iter_matrix_blocks(self):
            for idx, b in enumerate(self.blocks):
                yield idx, f"blocks.{idx}", b

    model = _MiniTrunk(blocks)
    pre_ids = {n: id(p) for n, p in model.named_parameters()}
    pre_sd_keys = set(model.state_dict().keys())
    pre_part = partition_vos_model(model)
    pre_mat = [(s.name, id(s.param), s.layer_idx, s.role) for s in pre_part.matrix_params]
    pre_aux = {k: [(n, id(p)) for n, p in v] for k, v in pre_part.vos_aux_groups.items()}

    fp8_cfg = FP8Config(recipe="mxfp8", min_in_features=256, min_dim=256, min_m=128, fp8_eval=False)
    for blk in blocks:
        replace_linear_with_fp8(blk, fp8_cfg)

    mlp_stats = enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=10000, min_dim=512)
    qkv_stats = enable_nvfp4_qkv(model, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=10000)

    assert mlp_stats["enabled"] == 7 and mlp_stats["enabled_blocks"] == [0, 1, 2, 3, 4, 5, 6]
    assert qkv_stats["enabled"] == 6
    assert qkv_stats["enabled_blocks"] == [1, 2, 3, 4, 5, 6]
    assert qkv_stats["skipped_blocks"] == [0, 7]

    # Zero class mutation, zero state_dict drift, 100% bit-identical partition_vos_model(), non-persistent ring strictly on blocks[1..6]
    post_part = partition_vos_model(model)
    assert [(s.name, id(s.param), s.layer_idx, s.role) for s in post_part.matrix_params] == pre_mat
    assert {k: [(n, id(p)) for n, p in v] for k, v in post_part.vos_aux_groups.items()} == pre_aux

    # Verify L=12 interior-only rule (g8a_7: blocks[1..10] enabled, blocks[0,11] strictly MXFP8)
    blocks_l12 = nn.ModuleList([
        VOSHybridBlock(
            d_model=256, d_ff=512, kind=("A" if i in (3, 7, 11) else "G"),
            l_cache=(4, 16, 16), mlp_type="relu2", head_dim=128, rope_mode="2d_spatial",
        )
        for i in range(12)
    ]).to(device)
    model_l12 = _MiniTrunk(blocks_l12)
    for blk in blocks_l12:
        replace_linear_with_fp8(blk, fp8_cfg)
    qkv_stats_l12 = enable_nvfp4_qkv(model_l12, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=10000)
    assert qkv_stats_l12["enabled"] == 10
    assert qkv_stats_l12["enabled_blocks"] == list(range(1, 11))
    assert qkv_stats_l12["skipped_blocks"] == [0, 11]
    for i, blk in enumerate(blocks):
        assert type(blk) is VOSHybridBlock
        assert type(blk.mlp) is VOSMLP
        if 1 <= i <= 6:
            ring = blk._buffers.get("_nvfp4_qkv_amax_ring")
            assert isinstance(ring, torch.Tensor)
            assert ring.shape == (NVFP4_QKV_RING_NUM_SITES, NVFP4_RING_SLOTS) and ring.dtype == torch.int32
        else:
            assert "_nvfp4_qkv_amax_ring" not in blk._buffers
    assert {n: id(p) for n, p in model.named_parameters()} == pre_ids
    assert set(model.state_dict().keys()) == pre_sd_keys
    assert not any("_nvfp4_qkv_amax_ring" in k for k in model.state_dict())

    # M < min_m=10000 falls back to L2 MXFP8; M >= 10000 activates Q1 ONLY on blocks[1..6]!
    x_small = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16)
    x_large = torch.randn(1, 18464, 512, device=device, dtype=torch.bfloat16)
    assert not can_use_nvfp4_qkv(blocks[1], x_small, require_qkv=True)
    assert not can_use_nvfp4_qkv(blocks[1], x_small, require_qkv=False)
    assert can_use_l2_rmsnorm_qkv(blocks[1].norm1, blocks[1].mixer, x_small)
    assert not can_use_nvfp4_qkv(blocks[0], x_large, require_qkv=True)
    assert not can_use_nvfp4_qkv(blocks[7], x_large, require_qkv=True)
    assert can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)
    assert can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=False)
    assert can_use_l2_rmsnorm_asym_qkv(blocks[3].norm1, blocks[3].mixer, torch.randn(1, 8 + 4 * 24 * 24, 512, device=device, dtype=torch.bfloat16), thw=(4, 24, 24), n_prefix_tokens=8)

    # set_fp8_enabled(False) automatically disables Q1 NVFP4 too!
    set_fp8_enabled(model, False)
    assert not can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)
    assert not can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=False)
    set_fp8_enabled(model, True)
    assert can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)

    # eval() automatically disables Q1 NVFP4
    model.eval()
    assert not can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)
    model.train()

    # Unified reset_nvfp4_amax_rings resets BOTH 7 MLP rings + 6 QKV rings = 13!
    for i in range(7):
        blocks[i].mlp._nvfp4_amax_ring.fill_(_f32_to_i32(2.0))
        mark_nvfp4_amax_ring_seeded(blocks[i].mlp._nvfp4_amax_ring, 0xFF)
    for i in range(1, 7):
        blocks[i]._nvfp4_qkv_amax_ring.fill_(_f32_to_i32(3.0))
        mark_nvfp4_amax_ring_seeded(blocks[i]._nvfp4_qkv_amax_ring, 0xFFFF)
    assert reset_nvfp4_amax_rings(model) == 13
    for i in range(7):
        assert int(blocks[i].mlp._nvfp4_amax_ring.abs().sum().item()) == 0
    for i in range(1, 7):
        r_q = blocks[i]._nvfp4_qkv_amax_ring
        assert int(r_q.abs().sum().item()) == 0
        assert nvfp4_mlp_mod._RING_SEEDED_MASK.get(nvfp4_mlp_mod._ring_key(r_q), 0) == 0

    # Unified set_nvfp4_enabled(model, False/True) toggles BOTH 7 MLPs + 6 QKV blocks = 13 and auto-resets BOTH rings on True!
    for i in range(1, 7):
        blocks[i]._nvfp4_qkv_amax_ring.fill_(_f32_to_i32(4.0))
        mark_nvfp4_amax_ring_seeded(blocks[i]._nvfp4_qkv_amax_ring, 0xFFFF)
    assert set_nvfp4_enabled(model, False) == 13
    assert not can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)
    assert set_nvfp4_enabled(model, True) == 13
    assert can_use_nvfp4_qkv(blocks[1], x_large, require_qkv=True)
    for i in range(1, 7):
        assert int(blocks[i]._nvfp4_qkv_amax_ring.abs().sum().item()) == 0

    # Unified seed_nvfp4_sr_rank drives nvfp4_qkv backward SR stream (rank 0 != rank 1, reproducible per rank!)
    x_sr = torch.randn(1, 256, 256, device=device, dtype=torch.bfloat16) * 0.5
    w_sr = torch.randn(256, 256, device=device, dtype=torch.float32) * (256 ** -0.5)
    g_sr = torch.randn(1, 256, 256, device=device, dtype=torch.bfloat16) * 0.5
    seed_nvfp4_sr_rank(0, base_seed=77)
    x0a, w0a = x_sr.clone().requires_grad_(True), w_sr.clone().requires_grad_(True)
    nvfp4_linear_q1(x0a, w0a, use_rht=True, use_bwd_sr=True, use_delayed_amax=False).float().mul(g_sr.float()).sum().backward()
    seed_nvfp4_sr_rank(0, base_seed=77)
    x0b, w0b = x_sr.clone().requires_grad_(True), w_sr.clone().requires_grad_(True)
    nvfp4_linear_q1(x0b, w0b, use_rht=True, use_bwd_sr=True, use_delayed_amax=False).float().mul(g_sr.float()).sum().backward()
    seed_nvfp4_sr_rank(1, base_seed=77)
    x1a, w1a = x_sr.clone().requires_grad_(True), w_sr.clone().requires_grad_(True)
    nvfp4_linear_q1(x1a, w1a, use_rht=True, use_bwd_sr=True, use_delayed_amax=False).float().mul(g_sr.float()).sum().backward()
    assert w0a.grad is not None and w0b.grad is not None and w1a.grad is not None
    assert torch.equal(w0a.grad, w0b.grad)
    assert not torch.equal(w0a.grad, w1a.grad)

    # GC-safe weakref.finalize cleanup for QKV ring
    tmp_r = create_nvfp4_qkv_amax_ring(device)
    tmp_k = nvfp4_mlp_mod._ring_key(tmp_r)
    mark_nvfp4_amax_ring_seeded(tmp_r, 0xFFFF)
    assert tmp_k in nvfp4_mlp_mod._RING_SEEDED_MASK
    del tmp_r
    gc.collect()
    assert tmp_k not in nvfp4_mlp_mod._RING_SEEDED_MASK


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s14_gdn2_wo_fn_and_attention_3d_bhld_wo_fn_hooks() -> None:
    """Verify clean native `wo_fn` hook in `FrameChunkGatedDeltaNet2` and `bhld_wo_fn` hook in `FlashAttention3D`."""
    device = torch.device("cuda")
    if not is_nvfp4_available(device):
        pytest.skip("Blackwell sm_100+ NVFP4 required")

    torch.manual_seed(908)
    B, T, H_sp, W_sp, R_pre, D_model = 2, 2, 8, 8, 4, 512
    L = R_pre + T * H_sp * W_sp

    # 1. GDN2 `wo_fn` hook (S11 Wave-6 core preserved intact + NVFP4 `wo` via `wo_fn`)
    gdn = FrameChunkGatedDeltaNet2(d_model=D_model, head_dim=128, use_2d_rope=True).to(device)
    x_g = torch.randn(B, L, D_model, device=device, dtype=torch.bfloat16) * 0.5
    ring_g = create_nvfp4_qkv_amax_ring(device)

    wo_calls: list[tuple[int, ...]] = []

    def _gdn_wo_fn(o_flat: torch.Tensor) -> torch.Tensor:
        wo_calls.append(tuple(o_flat.shape))
        return nvfp4_linear_q1(o_flat, gdn.wo.weight, amax_ring=ring_g, rotate_ring=True, use_rht=True, use_bwd_sr=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q_g = gdn.wq(x_g)
        k_g = gdn.wk(x_g)
        v_g = gdn.wv(x_g)
        with torch.no_grad():
            out_ref = gdn._forward_from_qkv(x_g, q_g, k_g, v_g, B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R_pre)
        out_q1 = gdn._forward_from_qkv(
            x_g, q_g, k_g, v_g, B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R_pre, wo_fn=_gdn_wo_fn
        )
    assert wo_calls == [(B, L, D_model)]
    assert _cos_sim(out_q1, out_ref) >= 0.975
    out_q1.float().square().mean().backward()
    assert gdn.wo.weight.grad is not None and gdn.wo.weight.grad.dtype == torch.float32 and torch.isfinite(gdn.wo.weight.grad).all()
    assert gdn.wq.weight.grad is not None and torch.isfinite(gdn.wq.weight.grad).all()

    # 2. FlashAttention3D `bhld_wo_fn` hook (passes strided `[B, H, L, D]` directly into `fused_bhld_out_proj_nvfp4`!)
    fa = FlashAttention3D(d_model=D_model, head_dim=128, qk_norm=True, rope_mode="2d_spatial").to(device)
    x_a = torch.randn(B, L, D_model, device=device, dtype=torch.bfloat16) * 0.5
    ring_a = create_nvfp4_qkv_amax_ring(device)

    bhld_calls: list[tuple[int, ...]] = []

    def _fa_bhld_wo_fn(attn_bhld: torch.Tensor) -> torch.Tensor:
        bhld_calls.append(tuple(attn_bhld.shape))
        return fused_bhld_out_proj_nvfp4(
            attn_bhld, fa.wo.weight, amax_ring=ring_a, rotate_ring=True, use_rht=True, use_bwd_sr=True
        )

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q_a = fa.wq(x_a)
        k_a = fa.wk(x_a)
        v_a = fa.wv(x_a)
        with torch.no_grad():
            fa_ref = fa._forward_from_qkv(q_a, k_a, v_a, B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R_pre)
        fa_q1 = fa._forward_from_qkv(
            q_a, k_a, v_a, B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R_pre, bhld_wo_fn=_fa_bhld_wo_fn
        )
    assert bhld_calls == [(B, D_model // 128, L, 128)]
    assert _cos_sim(fa_q1, fa_ref) >= 0.975
    fa_q1.float().square().mean().backward()
    assert fa.wo.weight.grad is not None and fa.wo.weight.grad.dtype == torch.float32 and torch.isfinite(fa.wo.weight.grad).all()
    assert fa.wq.weight.grad is not None and torch.isfinite(fa.wq.weight.grad).all()
