"""Milestone 3 (`P1-K5`): Parity, Gradcheck, Compile, Stacking & VRAM Tests for `corr_hyena_fast.py`."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "b300_400m_scratch" / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from second_opt.vos import corr_kernels as _ck  # noqa: E402
from second_opt.vos.hyena_nd import HyenaND3D  # noqa: E402
from second_opt.vos.models import (  # noqa: E402
    AdjacentFrameCostVolume,
    AllPairsAnchorCostVolumeV2,
    Local4DCorrelationBlock,
    VOSHybridBlock,
)
from gb300_speedup_lab.loss_corr.corr_hyena_fast import (  # noqa: E402
    hyena_fused_dw1d_t_inner_gate,
    patch_anchor_cv_fast,
    patch_corr_hyena_fast,
    patch_hyena_fused_dw1d_gate,
    patch_local_4d_corr_fast,
    triton_anchor_bwd_warp_fast,
    triton_anchor_cost_volume_v2_fast,
    triton_local_4d_corr_fast,
    unpatch_corr_kernels_module,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 kernels")


def _fd_check(fn, inputs, *, eps=2e-3, rtol=3e-2, atol=5e-3, n_samples=16):
    cloned = [
        t.detach().clone().requires_grad_(True) if isinstance(t, torch.Tensor) and t.requires_grad else t
        for t in inputs
    ]
    out = fn(*cloned)
    outs = out if isinstance(out, tuple) else (out,)
    ws = [torch.randn_like(o) if o.is_floating_point() else None for o in outs]
    loss = sum((o * w).sum() for o, w in zip(outs, ws) if w is not None)
    loss.backward()
    for idx, t in enumerate(cloned):
        if not (isinstance(t, torch.Tensor) and t.requires_grad):
            continue
        ana = t.grad.detach().clone()
        flat_t = inputs[idx].detach().clone().flatten()
        inds = torch.linspace(0, flat_t.numel() - 1, min(n_samples, flat_t.numel()), dtype=torch.long)
        for k in inds.tolist():
            inp_p, inp_m = list(inputs), list(inputs)
            tp = flat_t.clone(); tp[k] += eps
            tm = flat_t.clone(); tm[k] -= eps
            inp_p[idx] = tp.view_as(inputs[idx])
            inp_m[idx] = tm.view_as(inputs[idx])
            with torch.no_grad():
                op = fn(*inp_p)
                om = fn(*inp_m)
                ops = op if isinstance(op, tuple) else (op,)
                oms = om if isinstance(om, tuple) else (om,)
                lp = sum((o.double() * w.double()).sum() for o, w in zip(ops, ws) if w is not None).item()
                lm = sum((o.double() * w.double()).sum() for o, w in zip(oms, ws) if w is not None).item()
            num = (lp - lm) / (2.0 * eps)
            a_val = ana.flatten()[k].item()
            assert abs(num - a_val) <= atol + rtol * max(abs(num), abs(a_val)), (
                f"FD mismatch arg {idx}[{k}]: ana={a_val:.6f} vs num={num:.6f}"
            )


# =============================================================================
# 1. AnchorCV2 & AnchorBwdWarp Tests
# =============================================================================
@pytest.mark.parametrize(
    "cfg",
    [
        # (B, T, Hp, Wp, C, dtype, dustbin, f_warp, cycle, fg_mode)
        (2, 4, 24, 24, 192, torch.float32, True, True, True, "mixed"),
        (2, 4, 32, 32, 192, torch.bfloat16, True, True, True, "mixed"),
        (2, 4, 32, 32, 256, torch.bfloat16, True, True, True, "mixed"),
        (2, 4, 19, 27, 64, torch.float32, True, True, True, "mixed"),     # prime non-square val
        (2, 1, 16, 16, 64, torch.float32, True, True, True, "mixed"),     # T=1
        (2, 4, 16, 16, 64, torch.float32, False, False, False, "mixed"),  # no dustbin / no fw / no cycle
        (2, 4, 16, 16, 64, torch.float32, True, True, True, "all_bg"),    # empty mask (has_fg=False)
        (2, 4, 16, 16, 64, torch.float32, True, True, True, "all_fg"),    # full mask (has_bg=False)
    ],
)
def test_anchor_cv2_and_bwd_warp_parity(cfg):
    unpatch_corr_kernels_module()
    B, T, Hp, Wp, C, dt, has_dust, f_warp, cycle, fg_mode = cfg
    N = Hp * Wp
    torch.manual_seed(17)
    q_r = F.normalize(torch.randn(B, T, N, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
    k_r = F.normalize(torch.randn(B, N, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
    q_f = q_r.detach().clone().requires_grad_(True)
    k_f = k_r.detach().clone().requires_grad_(True)

    if fg_mode == "mixed":
        fg = (torch.rand(B, N, 2, device="cuda") > 0.7).float()
    elif fg_mode == "all_bg":
        fg = torch.zeros(B, N, 2, device="cuda")
    else:
        fg = torch.ones(B, N, 2, device="cuda")

    zd_r = torch.tensor(0.4, device="cuda", requires_grad=True) if has_dust else None
    zd_f = zd_r.detach().clone().requires_grad_(True) if has_dust else None
    sc_r = torch.tensor(11.5, device="cuda", requires_grad=True)
    sc_f = sc_r.detach().clone().requires_grad_(True)
    ym = torch.rand(B, T, N, device="cuda")

    or_ = _ck.triton_anchor_cost_volume_v2(
        q_r, k_r, fg, zd_r, sc_r, grid_hw=(Hp, Wp),
        compute_f_warp=f_warp, use_dual_softmax_cycle=cycle, return_aux_maps=True, target_masks_ds=ym,
    )
    of_ = triton_anchor_cost_volume_v2_fast(
        q_f, k_f, fg, zd_f, sc_f, grid_hw=(Hp, Wp),
        compute_f_warp=f_warp, use_dual_softmax_cycle=cycle, return_aux_maps=True, target_masks_ds=ym,
    )

    is_bf16 = dt == torch.bfloat16
    tol = 2e-2 if is_bf16 else 2e-5
    keys = ["p_warp", "u_flow", "u_fg_flow", "fg_bg_margin", "s_fg_max", "s_bg_max", "p_dust", "p_cycle", "occ_stats"]
    if f_warp:
        keys.append("f_warp")
    for key in keys:
        diff = (or_[key].float() - of_[key].float()).abs().max().item()
        assert diff < tol, f"{key} max diff {diff:.3e} >= {tol}"
    assert (or_["aux_maps"]["p_bwd"].float() - of_["aux_maps"]["p_bwd"].float()).abs().max().item() < tol

    ws = {key: torch.randn_like(or_[key]) for key in keys if key != "occ_stats"}
    wb = torch.randn_like(or_["aux_maps"]["p_bwd"])
    lr = sum((or_[key] * ws[key]).sum() for key in ws) + (or_["aux_maps"]["p_bwd"] * wb).sum()
    lf = sum((of_[key] * ws[key]).sum() for key in ws) + (of_["aux_maps"]["p_bwd"] * wb).sum()
    lr.backward()
    lf.backward()

    min_cos = 0.9995 if is_bf16 else 0.99999
    assert F.cosine_similarity(q_r.grad.float().flatten(), q_f.grad.float().flatten(), dim=0).item() >= min_cos
    assert F.cosine_similarity(k_r.grad.float().flatten(), k_f.grad.float().flatten(), dim=0).item() >= min_cos
    assert abs(sc_r.grad.item() - sc_f.grad.item()) / max(abs(sc_r.grad.item()), 1e-5) < (5e-3 if is_bf16 else 1e-4)
    if has_dust:
        assert abs(zd_r.grad.item() - zd_f.grad.item()) / max(abs(zd_r.grad.item()), 1e-5) < (5e-3 if is_bf16 else 1e-4)

    # Also test standalone `triton_anchor_bwd_warp_fast` with `lse_col=None`
    q2_r = q_r.detach().clone().requires_grad_(True)
    k2_r = k_r.detach().clone().requires_grad_(True)
    q2_f = q_r.detach().clone().requires_grad_(True)
    k2_f = k_r.detach().clone().requires_grad_(True)
    pb_r = _ck.triton_anchor_bwd_warp(q2_r, k2_r, ym, 10.0, lse_col=None)
    pb_f = triton_anchor_bwd_warp_fast(q2_f, k2_f, ym, 10.0, lse_col=None)
    assert (pb_r.float() - pb_f.float()).abs().max().item() < tol
    (pb_r * wb).sum().backward()
    (pb_f * wb).sum().backward()
    assert F.cosine_similarity(q2_r.grad.float().flatten(), q2_f.grad.float().flatten(), dim=0).item() >= min_cos
    assert F.cosine_similarity(k2_r.grad.float().flatten(), k2_f.grad.float().flatten(), dim=0).item() >= min_cos


def test_anchor_cv2_gradcheck_and_compile():
    unpatch_corr_kernels_module()
    torch.manual_seed(3)
    B, T, Hp, Wp, C = 1, 2, 4, 4, 32
    N = Hp * Wp
    q = F.normalize(torch.randn(B, T, N, C, device="cuda"), dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(B, N, C, device="cuda"), dim=-1).detach().requires_grad_(True)
    fg = (torch.rand(B, N, 2, device="cuda") > 0.5).float()
    zd = torch.tensor(0.3, device="cuda", requires_grad=True)
    sc = torch.tensor(4.0, device="cuda", requires_grad=True)
    ym = torch.rand(B, T, N, device="cuda")

    def _cv_fn(q_, k_, zd_, sc_):
        o = triton_anchor_cost_volume_v2_fast(
            q_, k_, fg, zd_, sc_, grid_hw=(Hp, Wp), compute_f_warp=True, use_dual_softmax_cycle=True
        )
        return o["p_warp"], o["f_warp"], o["u_flow"], o["p_dust"], o["p_cycle"]

    _fd_check(_cv_fn, [q, k, zd, sc], eps=2e-3, rtol=3e-2, atol=5e-3)
    _fd_check(lambda q_, k_, sc_: triton_anchor_bwd_warp_fast(q_, k_, ym, sc_), [q, k, sc], eps=2e-3, rtol=3e-2, atol=5e-3)

    # Module drop-in patch + torch.compile + autocast + clean restore
    mod = AllPairsAnchorCostVolumeV2(feat_dim=64, use_dustbin=True, use_dual_softmax_cycle=True).cuda()
    phi = torch.randn(2, 3, 8, 8, 64, device="cuda", requires_grad=True)
    pm = (torch.rand(2, 1, 16, 16, device="cuda") > 0.7).float()
    try:
        patch_anchor_cv_fast(mod)
        assert _ck.triton_anchor_cost_volume_v2 is triton_anchor_cost_volume_v2_fast
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        def _call_fast(q_, k_):
            o = triton_anchor_cost_volume_v2_fast(q_, k_, fg, zd, sc, grid_hw=(Hp, Wp), compute_f_warp=True, use_dual_softmax_cycle=True)
            return o["f_warp"], o["p_warp"]

        compiled = torch.compile(_call_fast, fullgraph=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fw_c, pw_c = compiled(q, k)
            out_m = mod(phi, pm, return_corr_aux=True)
        assert fw_c.dtype == torch.bfloat16 and pw_c.dtype == torch.bfloat16
        assert out_m["dense"].dtype == torch.bfloat16
        (fw_c.sum() + pw_c.sum()).backward()
        out_m["dense"].sum().backward()
        n1 = torch._dynamo.utils.counters["frames"]["ok"]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fw_c2, _ = compiled(q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True))
        fw_c2.sum().backward()
        assert torch._dynamo.utils.counters["frames"]["ok"] == n1
    finally:
        unpatch_corr_kernels_module()
        assert _ck.triton_anchor_cost_volume_v2 is not triton_anchor_cost_volume_v2_fast


# =============================================================================
# 2. HyenaND3D Fused `dwconv1d_t + inner_gate` Tests
# =============================================================================
@pytest.mark.parametrize(
    "cfg",
    [
        # (B, T, H, W, C, dtype, causal, st_mode, is_flat)
        (2, 4, 24, 24, 256, torch.float32, False, "2d_plus_1d_bidir", False),
        (2, 4, 24, 24, 256, torch.float32, True, "2d_plus_1d_causal", False),
        (2, 4, 19, 27, 256, torch.float32, False, "2d_plus_1d_bidir", True),  # prime non-square + 3D flat
        (2, 1, 16, 16, 256, torch.float32, False, "2d_plus_1d_bidir", False), # T=1
        (2, 2, 16, 16, 256, torch.float32, True, "2d_plus_1d_causal", False), # T=2 causal
        (2, 4, 16, 16, 256, torch.float32, False, "3d", False),               # joint 3D mode
        (2, 8, 24, 24, 512, torch.bfloat16, False, "2d_plus_1d_bidir", False),
        (2, 8, 32, 32, 512, torch.bfloat16, True, "2d_plus_1d_causal", False),
    ],
)
def test_hyena_fused_dw1d_gate_module_parity(cfg):
    B, T, H, W, C, dt, causal, st_mode, is_flat = cfg
    torch.manual_seed(29)
    ref = HyenaND3D(
        d_model=C,
        l_cache=(T, H, W),
        short_conv_mode="separable",
        causal_temporal=causal,
        spatial_temporal_mode=st_mode,
        film_mode="none",
    ).to(device="cuda", dtype=dt)
    fast = copy.deepcopy(ref)
    assert patch_hyena_fused_dw1d_gate(fast) == 1
    assert patch_hyena_fused_dw1d_gate(fast) == 0  # idempotent

    shape = (B, T * H * W, C) if is_flat else (B, T, H, W, C)
    x_r = torch.randn(*shape, device="cuda", dtype=dt, requires_grad=True)
    x_f = x_r.detach().clone().requires_grad_(True)
    dy = torch.randn(*shape, device="cuda", dtype=dt)

    kw = {"grid_thw": (T, H, W)} if is_flat else {}
    yr = ref(x_r, **kw)
    yf = fast(x_f, **kw)
    is_bf16 = dt == torch.bfloat16
    tol = 3e-2 if is_bf16 else 5e-5
    assert (yr.float() - yf.float()).abs().max().item() < tol

    yr.backward(dy)
    yf.backward(dy)
    min_cos = 0.999 if is_bf16 else 0.99998
    assert F.cosine_similarity(x_r.grad.float().flatten(), x_f.grad.float().flatten(), dim=0).item() >= min_cos
    for (name, pr), (_, pf) in zip(ref.named_parameters(), fast.named_parameters()):
        if pr.grad is None:
            assert pf.grad is None
            continue
        if pr.grad.float().norm().item() < 1e-6:
            continue
        cs = F.cosine_similarity(pr.grad.float().flatten(), pf.grad.float().flatten(), dim=0).item()
        assert cs >= min_cos, f"param {name} cos={cs:.6f}"


def test_hyena_fused_dw1d_gate_gradcheck_compile_stacking_and_vram():
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8

    # 1. Finite-difference gradcheck (both bidir and causal!)
    torch.manual_seed(5)
    B, T, H, W, C = 1, 4, 3, 3, 32
    for causal in (False, True):
        qs = torch.randn(B, T, H, W, C, device="cuda", requires_grad=True)
        ks = torch.randn(B, T, H, W, C, device="cuda", requires_grad=True)
        vs = torch.randn(B, T, H, W, C, device="cuda", requires_grad=True)
        wt = torch.randn(3 * C, 1, 3, 1, 1, device="cuda", requires_grad=True)
        nw = torch.randn(C, device="cuda", requires_grad=True)
        _fd_check(
            lambda q_, k_, v_, w_, n_: hyena_fused_dw1d_t_inner_gate(q_, k_, v_, w_, n_, 1e-6, causal),
            [qs, ks, vs, wt, nw],
            eps=2e-3, rtol=3e-2, atol=5e-3,
        )

    # 2. torch.compile(fullgraph=True) + BF16 autocast + 0 recompiles
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    def _run_c(q_, k_, v_, w_, n_):
        return hyena_fused_dw1d_t_inner_gate(q_, k_, v_, w_, n_, 1e-6, False)

    expl = torch._dynamo.explain(_run_c)(qs, ks, vs, wt, nw)
    assert expl.graph_break_count == 0
    compiled = torch.compile(_run_c, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zc, vc = compiled(qs, ks, vs, wt, nw)
    assert zc.dtype == torch.bfloat16 and vc.dtype == torch.bfloat16
    (zc.sum() + vc.sum()).backward()
    n1 = torch._dynamo.utils.counters["frames"]["ok"]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zc2, vc2 = compiled(qs.detach().clone().requires_grad_(True), ks, vs, wt, nw)
    (zc2.sum() + vc2.sum()).backward()
    assert torch._dynamo.utils.counters["frames"]["ok"] == n1

    # 3. Order-independent stacking with `fp8_trunk` (`VOSHybridBlock(kind="H")`)
    B2, T2, H2, W2, C2 = 2, 4, 16, 16, 256
    torch.manual_seed(77)
    ref_blk = VOSHybridBlock(
        d_model=C2, d_ff=C2 * 2, kind="H", l_cache=(T2, H2, W2),
        mlp_type="relu2", film_mode="none", short_conv_mode="separable",
        spatial_temporal_mode="2d_plus_1d_bidir",
    ).to(device="cuda", dtype=torch.bfloat16)
    x_r = torch.randn(B2, T2, H2, W2, C2, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x_r)
    yr = ref_blk(x_r)
    yr.backward(dy)

    for order in ("hyena_first", "fp8_first"):
        blk = copy.deepcopy(ref_blk)
        if order == "hyena_first":
            assert patch_hyena_fused_dw1d_gate(blk) == 1
            patch_trunk_fused_rmsnorm_mxfp8(blk)
        else:
            patch_trunk_fused_rmsnorm_mxfp8(blk)
            assert patch_hyena_fused_dw1d_gate(blk) == 1
        xm = x_r.detach().clone().requires_grad_(True)
        ym = blk(xm)
        ym.backward(dy)
        assert F.cosine_similarity(yr.float().flatten(), ym.float().flatten(), dim=0).item() >= 0.9995
        assert F.cosine_similarity(x_r.grad.float().flatten(), xm.grad.float().flatten(), dim=0).item() >= 0.999

    # 4. VRAM savings guard at 512^2 (B=4, T=8, H=32, W=32, C=2048 BF16 -> must save >= 0.24 GiB/layer!)
    from second_opt.vos.hyena_nd import _hyena_dwconv1d_t_qkv_fwd_op, _hyena_inner_gate_fwd_op

    torch.cuda.empty_cache()
    qsb = torch.randn(4, 8, 32, 32, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ksb = torch.randn(4, 8, 32, 32, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vsb = torch.randn(4, 8, 32, 32, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wtb = torch.randn(3 * 2048, 1, 3, 1, 1, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nwb = torch.randn(2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    qr, kr, vr = _hyena_dwconv1d_t_qkv_fwd_op(qsb, ksb, vsb, wtb, False)
    zr, _, _ = _hyena_inner_gate_fwd_op(qr, kr, nwb, 1e-6)
    sv_ref = (torch.cuda.memory_allocated() - base) / (1024**3)
    del qr, kr, vr, zr
    torch.cuda.synchronize()
    base2 = torch.cuda.memory_allocated()
    zf, vf = hyena_fused_dw1d_t_inner_gate(qsb, ksb, vsb, wtb, nwb, 1e-6, False)
    sv_fst = (torch.cuda.memory_allocated() - base2) / (1024**3)
    del zf, vf
    torch.cuda.synchronize()
    leak_mib = (torch.cuda.memory_allocated() - base2) / (1024**2)
    assert (sv_ref - sv_fst) >= 0.24, f"Expected >=0.24 GiB saved activations, got {sv_ref:.3f} -> {sv_fst:.3f} GiB"
    assert abs(leak_mib) < 1.0, f"Leak detected: {leak_mib:.2f} MiB"


# =============================================================================
# 3. Local4DCorr Tests
# =============================================================================
@pytest.mark.parametrize(
    "cfg",
    [
        # (mode, B, T, H, W, C, radius, dtype, ret_c2d)
        ("same_t", 2, 4, 24, 24, 192, 3, torch.float32, True),
        ("same_t", 2, 8, 32, 32, 192, 3, torch.bfloat16, True),
        ("same_t", 2, 4, 19, 27, 96, 3, torch.float32, True),     # prime non-square val
        ("same_t", 2, 1, 16, 16, 64, 3, torch.float32, False),    # T=1
        ("same_t", 2, 3, 16, 16, 48, 1, torch.float32, True),     # radius=1
        ("same_t", 2, 3, 16, 16, 64, 2, torch.float32, True),     # radius=2
        ("same_t", 2, 3, 16, 16, 64, 4, torch.float32, True),     # radius=4
        ("same_t", 2, 3, 12, 12, 320, 3, torch.float32, True),    # C > 256 fallback
        ("pair_5d", 2, 4, 24, 24, 192, 3, torch.float32, True),
        ("pair_bcast", 2, 4, 16, 16, 128, 3, torch.bfloat16, True),
        ("pair_4d", 4, 1, 16, 16, 128, 3, torch.float32, False),
    ],
)
def test_local_4d_corr_fast_parity(cfg):
    unpatch_corr_kernels_module()
    mode, B, T, H, W, C, r, dt, ret_c2d = cfg
    torch.manual_seed(31)
    is_bf16 = dt == torch.bfloat16
    tol = 2e-2 if is_bf16 else 2e-5
    min_cos = 0.9995 if is_bf16 else 0.99999

    ref_fn = _ck.triton_local_4d_corr if is_bf16 else _ck.local_4d_corr_pytorch
    if mode == "same_t":
        pa_r = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pa_f = pa_r.detach().clone().requires_grad_(True)
        or_ = ref_fn(pa_r, radius=r, return_c2d=ret_c2d)
        of_ = triton_local_4d_corr_fast(pa_f, radius=r, return_c2d=ret_c2d)
        pb_r = pb_f = None
    elif mode == "pair_5d":
        pa_r = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pb_r = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pa_f = pa_r.detach().clone().requires_grad_(True)
        pb_f = pb_r.detach().clone().requires_grad_(True)
        or_ = ref_fn(pa_r, pb_r, radius=r, return_c2d=ret_c2d)
        of_ = triton_local_4d_corr_fast(pa_f, pb_f, radius=r, return_c2d=ret_c2d)
    elif mode == "pair_bcast":
        pa_r = F.normalize(torch.randn(B, T, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pb_r = F.normalize(torch.randn(B, 1, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pa_f = pa_r.detach().clone().requires_grad_(True)
        pb_f = pb_r.detach().clone().requires_grad_(True)
        or_ = ref_fn(pa_r, pb_r, radius=r, return_c2d=ret_c2d)
        of_ = triton_local_4d_corr_fast(pa_f, pb_f, radius=r, return_c2d=ret_c2d)
    else:
        pa_r = F.normalize(torch.randn(B, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pb_r = F.normalize(torch.randn(B, H, W, C, device="cuda", dtype=dt), dim=-1).requires_grad_(True)
        pa_f = pa_r.detach().clone().requires_grad_(True)
        pb_f = pb_r.detach().clone().requires_grad_(True)
        or_ = ref_fn(pa_r, pb_r, radius=r, return_c2d=ret_c2d)
        of_ = triton_local_4d_corr_fast(pa_f, pb_f, radius=r, return_c2d=ret_c2d)

    if ret_c2d:
        c4_r, c2_r = or_; c4_f, c2_f = of_
        assert (c4_r.float() - c4_f.float()).abs().max().item() < tol
        assert (c2_r.float() - c2_f.float()).abs().max().item() < tol
        w4, w2 = torch.randn_like(c4_r), torch.randn_like(c2_r)
        (c4_r * w4).sum().add((c2_r * w2).sum()).backward()
        (c4_f * w4).sum().add((c2_f * w2).sum()).backward()
    else:
        assert (or_.float() - of_.float()).abs().max().item() < tol
        w4 = torch.randn_like(or_)
        (or_ * w4).sum().backward()
        (of_ * w4).sum().backward()

    assert F.cosine_similarity(pa_r.grad.float().flatten(), pa_f.grad.float().flatten(), dim=0).item() >= min_cos
    if pb_r is not None:
        assert F.cosine_similarity(pb_r.grad.float().flatten(), pb_f.grad.float().flatten(), dim=0).item() >= min_cos


def test_local_4d_corr_gradcheck_compile_and_unified_patcher():
    unpatch_corr_kernels_module()
    torch.manual_seed(9)
    pa = F.normalize(torch.randn(1, 3, 6, 6, 32, device="cuda"), dim=-1).detach().requires_grad_(True)
    pb = F.normalize(torch.randn(1, 3, 6, 6, 32, device="cuda"), dim=-1).detach().requires_grad_(True)
    _fd_check(lambda a: triton_local_4d_corr_fast(a, radius=2, return_c2d=True), [pa], eps=5e-3)
    _fd_check(lambda a, b: triton_local_4d_corr_fast(a, b, radius=2, return_c2d=True), [pa, pb], eps=5e-3)

    # torch.compile(fullgraph=True) + autocast
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    def _run_l4(a):
        return triton_local_4d_corr_fast(a, radius=3, return_c2d=True)

    expl = torch._dynamo.explain(_run_l4)(pa)
    assert expl.graph_break_count == 0
    compiled = torch.compile(_run_l4, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c4, c2 = compiled(pa)
    assert c4.dtype == torch.bfloat16 and c2.dtype == torch.bfloat16
    (c4.sum() + c2.sum()).backward()
    n1 = torch._dynamo.utils.counters["frames"]["ok"]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c4_2, c2_2 = compiled(pa.detach().clone().requires_grad_(True))
    (c4_2.sum() + c2_2.sum()).backward()
    assert torch._dynamo.utils.counters["frames"]["ok"] == n1

    # Unified `patch_corr_hyena_fast` across a mini model containing ALL 3 modules!
    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.cv = AllPairsAnchorCostVolumeV2(feat_dim=64)
            self.adj = AdjacentFrameCostVolume(feat_dim=64, radius=3, out_dim=64, bidir=True)
            self.loc = Local4DCorrelationBlock(feat_dim=64, radius=2, out_dim=64)
            self.hy = HyenaND3D(d_model=64, l_cache=(3, 8, 8), short_conv_mode="separable", film_mode="none")

    m = _MiniModel().to(device="cuda", dtype=torch.bfloat16)
    try:
        counts = patch_corr_hyena_fast(m)
        assert counts["anchor_cv_funcs"] == 2
        assert counts["local_4d_corr_funcs"] == 1
        assert counts["hyena_fused_dw1d_gate"] == 1
        x = torch.randn(2, 3, 8, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        pm = (torch.rand(2, 1, 16, 16, device="cuda") > 0.7).float()
        o1 = m.cv(x, pm)["dense"]
        o2, _ = m.adj(x)
        o3 = m.loc(x)
        o4 = m.hy(x)
        (o1.sum() + o2.sum() + o3.sum() + o4.sum()).backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
    finally:
        unpatch_corr_kernels_module()
