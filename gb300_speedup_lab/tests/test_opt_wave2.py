"""Comprehensive Unit, Parity, Adversarial, & Real-Model Tests for Track 1 Wave 2 (`opt_wave2.py`)."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import MatrixParamSpec, build_sharding_plan
from second_opt.optimizers import build_hyb_norokls_normuon_v3_optimizer
from second_opt.optimizers.common import CautiousAdamW
from second_opt.optimizers.muon import NorMuonOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.vos.train_vos import GPUZClip

from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    _SCHUR_WS_CACHE,
    clear_schur_workspace_cache,
    enable_canonical_cudagraph_muon,
    optimize_hybrid_optimizer_m3,
    patch_okls_fast_refresh,
)
from gb300_speedup_lab.opt_ema.fused_zclip import (
    FusedGPUZClip,
    attach_clip_scale_to_optimizer,
)
from gb300_speedup_lab.opt_ema.opt_wave2 import (
    LateTailSWA,
    build_late_tail_swa,
    enable_dynamic_cg_aux_conv,
    enable_fast_cadamw,
    enable_fast_ns_muon,
    enable_fast_okls_wave2,
    optimize_hybrid_optimizer_wave2,
)
from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
    UnifiedAuxConvNorMuonOptimizer,
    patch_hybrid_optimizer_unified_aux_conv,
)

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA_AVAILABLE else "cpu")


def _clone_model_preserving_attrs(model: nn.Module) -> nn.Module:
    cloned = copy.deepcopy(model)
    for (_, p_src), (_, p_dst) in zip(model.named_parameters(), cloned.named_parameters()):
        if p_src.ndim == 4 and p_src.is_contiguous(memory_format=torch.channels_last):
            p_dst.data = p_dst.data.to(memory_format=torch.channels_last)
        for attr in ("_lr_scale", "_weight_decay", "_no_weight_decay"):
            if hasattr(p_src, attr):
                setattr(p_dst, attr, getattr(p_src, attr))
    return cloned


# =============================================================================
# 1. Fast Newton-Schulz + Fused AOL Parity & Zero-Pad Invariance
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Wave-2 fast NS requires CUDA")
@pytest.mark.parametrize("ns_precond", ["aol", "specnorm"])
def test_fast_ns_muon_aol_and_diag_poly_parity_and_zero_pad(ns_precond: str) -> None:
    """Verify fused AOL + `(aI+B)@X` matches baseline NorMuon on canonical & zero-padded shapes."""
    torch.manual_seed(101)
    # Include canonical MLP shapes (512, 1920) & (1920, 512) + square (512, 512)
    params_ref = [
        nn.Parameter(torch.randn(1920, 512, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(512, 1920, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02),
    ]
    params_opt = [nn.Parameter(p.detach().clone()) for p in params_ref]

    muon_kw: dict[str, Any] = dict(
        lr=1.05e-3,
        weight_decay=0.043,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond=ns_precond,
        nesterov_alpha=0.5,
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=True,
        profile_timings=False,
    )
    opt_ref = NorMuonOptimizer(params_ref, **muon_kw)
    opt_fast = NorMuonOptimizer(params_opt, **muon_kw)
    enable_canonical_cudagraph_muon(opt_fast, use_cudagraph=True)
    enable_fast_ns_muon(opt_fast)

    for step in range(1, 16):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(700 + step)
        for idx, (pr, pf) in enumerate(zip(params_ref, params_opt)):
            # Step 5: inject exact zero matrix on param#2 to verify zero-row AOL safety (no NaN/Inf!)
            if step == 5 and idx == 2:
                g = torch.zeros_like(pr)
            else:
                g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.015
            pr.grad = g.clone()
            pf.grad = g.clone()  # fresh pointer every step!

        opt_ref.step()
        opt_fast.step()
    torch.cuda.synchronize()

    assert opt_fast._group_plans[0].cg_capture_count == 1
    for idx, (pr, pf) in enumerate(zip(params_ref, params_opt)):
        assert torch.isfinite(pf.data).all(), f"Non-finite param#{idx}"
        cos = F.cosine_similarity(pr.data.flatten(), pf.data.flatten(), dim=0).item()
        rel = (pr.data - pf.data).norm().item() / pr.data.norm().clamp_min(1e-12).item()
        assert cos > 0.9999, f"precond={ns_precond} p#{idx}: cos={cos:.6f}"
        assert rel < 1.5e-2, f"precond={ns_precond} p#{idx}: rel={rel:.4e}"


# =============================================================================
# 2. Dynamic-Grad-Ptr CUDAGraph for Unified `aux_conv` (`cg_cap == 1` under set_to_none!)
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Dynamic-CG aux_conv requires CUDA")
@pytest.mark.parametrize("profile_timings", [True, False])
def test_dynamic_cg_aux_conv_set_to_none_parity_and_single_capture(profile_timings: bool) -> None:
    """Verify `enable_dynamic_cg_aux_conv` captures 1 CG under `set_to_none=True` with tight parity."""
    torch.manual_seed(202)
    # Build realistic channels_last 4D conv mix matching corrgdn2_v2 aux_conv + aux_corr groups
    shapes = [
        (64, 3, 3, 3),
        (128, 64, 3, 3),
        (256, 128, 3, 3),
        (256, 256, 1, 1),
        (128, 256, 3, 3),
        (64, 128, 3, 3),
        (96, 64, 3, 3),
        (64, 96, 1, 1),
    ]
    base_ref, base_opt = [], []
    corr_ref, corr_opt = [], []
    for i, sh in enumerate(shapes):
        t = torch.randn(sh, device=DEVICE, dtype=torch.float32) * 0.02
        t = t.to(memory_format=torch.channels_last)
        p_r = nn.Parameter(t.clone())
        p_o = nn.Parameter(t.clone())
        if i >= 6:
            corr_ref.append(p_r)
            corr_opt.append(p_o)
        else:
            base_ref.append(p_r)
            base_opt.append(p_o)

    all_ref = base_ref + corr_ref
    all_opt = base_opt + corr_opt
    lr_mults = [1.0] * len(base_opt) + [1.5] * len(corr_opt)
    wd_mults = [1.0] * len(base_opt) + [1.5] * len(corr_opt)

    common_kw: dict[str, Any] = dict(
        lr=1e-3,
        weight_decay=0.03,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="aol",
        nesterov_alpha=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=True,
        max_padded_buckets=4,
        use_cudagraph=True,
        profile_timings=profile_timings,
    )
    opt_ref = UnifiedAuxConvNorMuonOptimizer(
        [{"params": all_ref, "base_lr": 1e-3, "lr_mults": lr_mults, "wd_mults": wd_mults}],
        **common_kw,
    )
    opt_w2 = UnifiedAuxConvNorMuonOptimizer(
        [{"params": all_opt, "base_lr": 1e-3, "lr_mults": lr_mults, "wd_mults": wd_mults}],
        **common_kw,
    )
    zc_ref = GPUZClip(DEVICE, warmup_steps=3, max_norm=3.0)
    zc_w2 = FusedGPUZClip(DEVICE, warmup_steps=3, max_norm=3.0, apply_scale=False)

    enable_fast_ns_muon(opt_w2)
    enable_dynamic_cg_aux_conv(opt_w2, use_cudagraph=True)
    attach_clip_scale_to_optimizer(opt_w2, zc_w2)

    for step in range(1, 13):
        lr_cur = 1e-3 * (0.25 + 0.75 * (step / 12.0))
        opt_ref.param_groups[0]["lr"] = lr_cur
        opt_w2.param_groups[0]["lr"] = lr_cur

        g_scale = 0.08 if step == 6 else 0.01  # trigger ZClip spike at step 6
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(2200 + step)
        for pr, po in zip(all_ref, all_opt):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * g_scale
            g = g.to(memory_format=torch.channels_last)
            pr.grad = g.clone()
            po.grad = g.clone()  # fresh allocation every step (set_to_none=True!)

        zc_ref.clip(all_ref)
        zc_w2.clip(all_opt)
        opt_ref.step()
        opt_w2.step()
    torch.cuda.synchronize()

    # Baseline UnifiedAuxConvNorMuonOptimizer captures 0 CGs under set_to_none=True;
    # Wave-2 dynamic CG must capture EXACTLY 1 CG and replay on steps 3..12!
    assert opt_w2._group_plans[0].cg_capture_count == 1
    for idx, (pr, po) in enumerate(zip(all_ref, all_opt)):
        assert torch.isfinite(po.data).all()
        assert po.is_contiguous(memory_format=torch.channels_last)
        diff = (pr.data - po.data).abs().max().item()
        assert diff < 5e-4, f"profile={profile_timings} conv#{idx}: max_diff={diff:.3e}"


# =============================================================================
# 3. Unified Flat-Block-Table Dynamic-Grad-Ptr `CautiousAdamW` + CUDAGraph
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Fast CautiousAdamW requires CUDA")
@pytest.mark.parametrize("attach_order", ["standalone", "zclip_then_w2", "w2_then_zclip"])
def test_fast_cadamw_multi_group_dynamic_grad_ptrs_and_zclip_both_orders(attach_order: str) -> None:
    """Verify `enable_fast_cadamw` bit-exact parity, 1-CG replay, ZClip both orders, NaN guard & fallback."""
    torch.manual_seed(303)
    # Group 0: cautious+cwd ndim>=2 (2D embed + 4D channels_last conv + 1D bias mixed!)
    # Group 1: plain aux_norms (1D/0D)
    # Group 2: aux_lr_scaled (low-LR 2D SIREN + 1D bias, cautious=False, cwd=False)
    conv4d = (torch.randn(32, 16, 3, 3, device=DEVICE) * 0.02).to(memory_format=torch.channels_last)
    g0_ref = [
        nn.Parameter(torch.randn(128, 64, device=DEVICE) * 0.02),
        nn.Parameter(conv4d.clone()),
        nn.Parameter(torch.randn(32, device=DEVICE) * 0.02),
    ]
    g1_ref = [
        nn.Parameter(torch.ones(256, device=DEVICE)),
        nn.Parameter(torch.zeros(256, device=DEVICE)),
        nn.Parameter(torch.tensor(0.5, device=DEVICE)),
    ]
    g2_ref = [
        nn.Parameter(torch.randn(64, 3, device=DEVICE) * 0.02),
        nn.Parameter(torch.zeros(64, device=DEVICE)),
    ]
    g0_opt = [nn.Parameter(p.detach().clone()) for p in g0_ref]
    g0_opt[1].data = g0_opt[1].data.to(memory_format=torch.channels_last)
    g1_opt = [nn.Parameter(p.detach().clone()) for p in g1_ref]
    g2_opt = [nn.Parameter(p.detach().clone()) for p in g2_ref]

    all_ref = g0_ref + g1_ref + g2_ref
    all_opt = g0_opt + g1_opt + g2_opt

    def _mk_groups(g0: list[nn.Parameter], g1: list[nn.Parameter], g2: list[nn.Parameter]) -> list[dict[str, Any]]:
        return [
            {"params": g0, "lr": 1e-3, "weight_decay": 0.02, "cautious": True, "cautious_wd": True, "caut_cap": 2.5},
            {"params": g1, "lr": 1e-3, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
            {"params": g2, "lr": 6e-6, "weight_decay": 0.0, "cautious": False, "cautious_wd": False},
        ]

    opt_ref = CautiousAdamW(_mk_groups(g0_ref, g1_ref, g2_ref), betas=(0.9, 0.95), eps=1e-8)
    opt_w2 = CautiousAdamW(_mk_groups(g0_opt, g1_opt, g2_opt), betas=(0.9, 0.95), eps=1e-8)

    use_zclip = attach_order != "standalone"
    zc_ref = GPUZClip(DEVICE, warmup_steps=3, max_norm=2.5) if use_zclip else None
    zc_w2 = (
        FusedGPUZClip(DEVICE, warmup_steps=3, max_norm=2.5, apply_scale=False, guard_nonfinite=True)
        if use_zclip
        else None
    )

    if attach_order == "standalone":
        enable_fast_cadamw(opt_w2, use_cudagraph=True)
    elif attach_order == "zclip_then_w2":
        assert zc_w2 is not None
        attach_clip_scale_to_optimizer(opt_w2, zc_w2)
        enable_fast_cadamw(opt_w2, use_cudagraph=True)
    else:
        assert zc_w2 is not None
        enable_fast_cadamw(opt_w2, use_cudagraph=True)
        attach_clip_scale_to_optimizer(opt_w2, zc_w2)

    # 1. Run 14 normal + spike steps with changing WSD LR and freshly allocated grads every step
    for step in range(1, 15):
        lr_s = 0.3 + 0.7 * (step / 14.0)
        for opt_cur in (opt_ref, opt_w2):
            opt_cur.param_groups[0]["lr"] = 1e-3 * lr_s
            opt_cur.param_groups[1]["lr"] = 1e-3 * lr_s
            opt_cur.param_groups[2]["lr"] = 6e-6 * lr_s

        g_scale = 0.25 if step in (5, 11) else 0.02
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(3300 + step)
        for pr, po in zip(all_ref, all_opt):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * g_scale
            if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                g = g.to(memory_format=torch.channels_last)
            pr.grad = g.clone()
            po.grad = g.clone()

        if use_zclip:
            assert zc_ref is not None and zc_w2 is not None
            zc_ref.clip(all_ref)
            zc_w2.clip(all_opt)

        opt_ref.step()
        opt_w2.step()
    torch.cuda.synchronize()

    assert opt_w2._wave2_cadamw_plan is not None
    assert opt_w2._wave2_cadamw_plan.cg_capture_count == 1
    for idx, (pr, po) in enumerate(zip(all_ref, all_opt)):
        diff = (pr.data - po.data).abs().max().item()
        assert diff < 1e-5, f"order={attach_order} p#{idx}: max_diff={diff:.3e}"

    # 2. Adversarial NaN/Inf spike with guard_nonfinite=True -> clip_scale=0.0 -> zero NaN poison!
    if use_zclip:
        assert zc_w2 is not None
        for po in all_opt:
            po.grad = torch.randn_like(po) * 0.01
        all_opt[0].grad[0, 0] = float("nan")  # type: ignore[index]
        all_opt[3].grad[0] = float("inf")  # type: ignore[index]
        zc_w2.clip(all_opt)
        opt_w2.step()
        torch.cuda.synchronize()
        for idx, po in enumerate(all_opt):
            assert torch.isfinite(po.data).all(), f"NaN/Inf poison in param#{idx} under guard_nonfinite!"
            st = opt_w2.state[po]
            assert torch.isfinite(st["exp_avg"]).all() and torch.isfinite(st["exp_avg_sq"]).all()

    # 3. Partial-grad fallback (grad=None on one param) + load_state_dict invalidation
    for pr, po in zip(all_ref, all_opt):
        g = torch.randn_like(pr) * 0.01
        pr.grad = g.clone()
        po.grad = g.clone()
    all_ref[0].grad = None
    all_opt[0].grad = None
    if use_zclip:
        assert zc_ref is not None and zc_w2 is not None
        zc_w2.clip_scale.fill_(1.0)
    opt_ref.step()
    opt_w2.step()
    torch.cuda.synchronize()
    for po in all_opt:
        assert torch.isfinite(po.data).all()

    sd = opt_w2.state_dict()
    opt_w2.load_state_dict(sd)
    assert opt_w2._wave2_cadamw_plan is None


# =============================================================================
# 4. Fast Blackwell OKLS Wave-2 (TF32 WY + Zero-Mem U_buf SYRK + min_block=256)
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="OKLS Wave-2 requires CUDA")
@pytest.mark.parametrize("order", ["wave2_only", "m3_stagger_then_w2", "w2_then_m3_stagger"])
def test_fast_okls_wave2_wy_tf32_cublas_syrk_and_zero_vram_overhead(order: str) -> None:
    """Verify OKLS Wave-2 parity, M3 staggered-refresh composition, & zero persistent VRAM overhead."""
    clear_schur_workspace_cache()
    torch.manual_seed(404)
    params_ref = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    params_w2 = [nn.Parameter(p.detach().clone()) for p in params_ref]

    okls_kw: dict[str, Any] = dict(
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=8,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=404,
        use_cudagraph=True,
    )
    opt_ref = OKLSOptimizer(params_ref, **okls_kw)
    opt_w2 = OKLSOptimizer(params_w2, **okls_kw)

    if order == "wave2_only":
        enable_fast_okls_wave2(opt_w2, fast_wy_tf32=True, fast_syrk_cublas=True, schur_min_block=256)
    elif order == "m3_stagger_then_w2":
        patch_okls_fast_refresh(opt_w2, refresh_freq=8, min_block=512, staggered_refresh=True)
        enable_fast_okls_wave2(opt_w2, fast_wy_tf32=True, fast_syrk_cublas=True, schur_min_block=256)
    else:
        enable_fast_okls_wave2(opt_w2, fast_wy_tf32=True, fast_syrk_cublas=True, schur_min_block=256)
        patch_okls_fast_refresh(opt_w2, refresh_freq=8, min_block=256, staggered_refresh=True)

    # Record VRAM after steady capture (step 2), then run through full refresh(es) to step 14
    mem_steady = 0
    for step in range(1, 15):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(4400 + step)
        for pr, pw in zip(params_ref, params_w2):
            g = torch.randn(512, 512, generator=gen, device=DEVICE, dtype=torch.float32) * 0.01
            pr.grad = g.clone()
            pw.grad = g.clone()
        opt_ref.step()
        opt_w2.step()
        if step == 2:
            torch.cuda.synchronize()
            mem_steady = torch.cuda.memory_allocated(DEVICE)

    torch.cuda.synchronize()
    mem_post = torch.cuda.memory_allocated(DEVICE)
    assert len(_SCHUR_WS_CACHE) == 0
    assert mem_post - mem_steady < 16 * (1024**2), (
        f"OKLS Wave-2 persistent VRAM delta={(mem_post - mem_steady) / (1024**2):.2f} MiB"
    )
    assert opt_w2._group_plans[0].steady_graphs is not None
    assert opt_w2._schur_min_block == 256

    for idx, (pr, pw) in enumerate(zip(params_ref, params_w2)):
        assert torch.isfinite(pw.data).all()
        rel = (pr.data - pw.data).norm().item() / pr.data.norm().clamp_min(1e-12).item()
        bound = 2e-3 if order == "wave2_only" else 3e-2  # staggered refreshes half earlier
        assert rel < bound, f"order={order} p#{idx}: rel_diff={rel:.4e} > {bound}"
    clear_schur_workspace_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="OKLS exact_cov_every=2 test requires CUDA")
def test_fast_okls_wave2_exact_cov_every_2_dual_cg_parity() -> None:
    """Verify opt-in `exact_cov_every=2` captures & replays dual steady CUDAGraphs cleanly."""
    clear_schur_workspace_cache()
    torch.manual_seed(505)
    params_ref = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    params_c2 = [nn.Parameter(p.detach().clone()) for p in params_ref]

    okls_kw: dict[str, Any] = dict(
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=505,
        use_cudagraph=True,
    )
    opt_ref = OKLSOptimizer(params_ref, **okls_kw)
    opt_c2 = OKLSOptimizer(params_c2, **okls_kw)
    enable_fast_okls_wave2(opt_c2, exact_cov_every=2, schur_min_block=256)

    for step in range(1, 17):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(5500 + step)
        for pr, pc in zip(params_ref, params_c2):
            g = torch.randn(512, 512, generator=gen, device=DEVICE, dtype=torch.float32) * 0.01
            pr.grad = g.clone()
            pc.grad = g.clone()
        opt_ref.step()
        opt_c2.step()
    torch.cuda.synchronize()

    pl = opt_c2._group_plans[0]
    assert pl.steady_graphs is not None
    assert getattr(pl, "_wave2_sketch_only_g_stats", None) is not None
    assert getattr(pl, "_wave2_v_keepalive", None) is not None
    for idx, (pr, pc) in enumerate(zip(params_ref, params_c2)):
        assert torch.isfinite(pc.data).all()
        rel = (pr.data - pc.data).norm().item() / pr.data.norm().clamp_min(1e-12).item()
        assert rel < 1.5e-2, f"exact_cov_every=2 p#{idx}: rel_diff={rel:.4e}"
    clear_schur_workspace_cache()


# =============================================================================
# 5. Pure-BF16 Late-Tail SWA (`SWA_90` / `SWA_85`) w/ Philox SR & ZeRO-1 Sharding
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="LateTailSWA Triton SR test requires CUDA")
def test_late_tail_swa_bf16_sr_zero_early_cost_unbiased_and_zero1_sharded() -> None:
    """Verify `LateTailSWA`: 0 early VRAM/cost, unbiased Philox BF16 SR vs FP32 over 400 steps, & ZeRO-1."""
    torch.manual_seed(606)

    # 1. Preset SWA_90 / SWA_85 early-phase zero-VRAM & zero-cost checks
    m_small = nn.Sequential(
        nn.Conv2d(8, 32, 3, padding=1),
        nn.Linear(32, 32),
    ).to(DEVICE)
    m_small[0].weight.data = m_small[0].weight.data.to(memory_format=torch.channels_last)
    swa90 = build_late_tail_swa(m_small, preset="swa_90", total_steps=100)
    swa85 = build_late_tail_swa(m_small, preset="swa_85", total_steps=100)
    assert swa90.start_step == 91 and swa85.start_step == 86
    for s in range(1, 91):
        assert swa90.update(s) is False
    assert swa90.vram_bytes() == 0 and not swa90.is_active
    assert swa90.swap_in() is False

    # 2. Prove Philox Stochastic Rounding eliminates BF16 mantissa stall across 400 steps!
    #    Create a weight drifting linearly from +0.5/-0.5 to +1.5/-1.5 over 400 steps (exact mean = +/-1.0).
    #    Naive round-to-nearest BF16 SWA stalls once 1/n < 2^-8 (~step 256), whereas Philox SR stays unbiased!
    m_sr = nn.Module()
    m_sr.w = nn.Parameter(torch.empty(64, 512, device=DEVICE, dtype=torch.float32))
    m_sr.w.data[:32].fill_(0.5)
    m_sr.w.data[32:].fill_(-0.5)
    m_sr.z = nn.Parameter(torch.zeros(128, device=DEVICE, dtype=torch.float32))  # exact zero invariance

    swa_sr = LateTailSWA(m_sr, start_step=1, dtype=torch.bfloat16, use_stochastic_rounding=True, seed=77)
    swa_rn = LateTailSWA(m_sr, start_step=1, dtype=torch.bfloat16, use_stochastic_rounding=False)
    swa_fp32 = LateTailSWA(m_sr, start_step=1, dtype=torch.float32, use_stochastic_rounding=False)

    n_steps = 400
    for step in range(1, n_steps + 1):
        frac = (step - 1) / float(n_steps - 1)  # 0.0 -> 1.0
        with torch.no_grad():
            m_sr.w.data[:32].fill_(0.5 + frac)
            m_sr.w.data[32:].fill_(-(0.5 + frac))
        swa_sr.update(step)
        swa_rn.update(step)
        swa_fp32.update(step)
    torch.cuda.synchronize()

    assert swa_sr.shadows is not None and swa_rn.shadows is not None and swa_fp32.shadows is not None
    # Exact zeros must stay bit-exact zero
    assert (swa_sr.shadows[1] == 0.0).all()
    # Compare group mean bias against exact FP32 SWA (= +1.0 on top half, -1.0 on bottom half!)
    fp32_pos = swa_fp32.shadows[0][:32].mean().item()
    fp32_neg = swa_fp32.shadows[0][32:].mean().item()
    sr_pos = swa_sr.shadows[0][:32].float().mean().item()
    sr_neg = swa_sr.shadows[0][32:].float().mean().item()
    rn_pos = swa_rn.shadows[0][:32].float().mean().item()

    assert abs(fp32_pos - 1.0) < 1e-5 and abs(fp32_neg + 1.0) < 1e-5
    # Philox SR mean bias must be tiny (< 1e-3) and vastly beat stalled round-to-nearest BF16!
    assert abs(sr_pos - fp32_pos) < 1.5e-3, f"Philox SR pos bias too large: {sr_pos} vs {fp32_pos}"
    assert abs(sr_neg - fp32_neg) < 1.5e-3, f"Philox SR neg bias too large: {sr_neg} vs {fp32_neg}"
    assert abs(sr_pos - fp32_pos) < 0.25 * abs(rn_pos - fp32_pos), (
        f"Expected SR ({abs(sr_pos - fp32_pos):.5f}) to crush stalled RN ({abs(rn_pos - fp32_pos):.5f})"
    )
    # VRAM check: BF16 shadow is exactly 2x smaller than FP32 shadow (and 6x smaller than 3x FP32 EMA!)
    assert swa_sr.vram_bytes() * 2 == swa_fp32.vram_bytes()

    # 3. Verify swap_in / swap_out / state_dict round-trip AND mock 8-rank ZeRO-1 sharding VRAM cut
    class _MiniSharded(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mats = nn.ParameterList([nn.Parameter(torch.randn(128, 128, device=DEVICE) * 0.02) for _ in range(8)])
            self.norm = nn.Parameter(torch.ones(128, device=DEVICE))

    m_unsh = _MiniSharded()
    m_ranks = [copy.deepcopy(m_unsh) for _ in range(8)]
    specs_by_r = [
        [MatrixParamSpec(name=f"mats.{i}", param=m_ranks[r].mats[i], layer_idx=i, role="wq") for i in range(8)]
        for r in range(8)
    ]
    plans = [build_sharding_plan(specs_by_r[r], rank=r, world_size=8) for r in range(8)]
    swa_unsh = LateTailSWA(m_unsh, start_step=3, dtype=torch.float32, shard_swa=False)
    swas_r = [LateTailSWA(m_ranks[r], start_step=3, dtype=torch.bfloat16, sharding=plans[r], shard_swa=True) for r in range(8)]

    for step in range(1, 8):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(6600 + step)
        deltas = [torch.randn(p.shape, generator=gen, device=DEVICE) * 0.01 for p in m_unsh.parameters()]
        with torch.no_grad():
            for p, d in zip(m_unsh.parameters(), deltas):
                p.add_(d)
            for m_r in m_ranks:
                for p, d in zip(m_r.parameters(), deltas):
                    p.add_(d)
        swa_unsh.update(step)
        for swa_r in swas_r:
            swa_r.update(step)
    torch.cuda.synchronize()

    # Each sharded BF16 rank holds only 1/8 matrices + tiny norm -> >10x less VRAM than unsharded FP32!
    assert swas_r[0].is_sharded
    assert swas_r[0].vram_bytes() * 10 < swa_unsh.vram_bytes()

    # Verify swap_in + swap_out restores live weights bit-exact, and state_dict round-trip works
    live_snap = [p.data.clone() for p in m_ranks[0].parameters()]
    assert swas_r[0].swap_in(sync_all_gather=False) is True
    # Owned matrix 0 matches unsharded SWA within BF16 precision (look up by name!)
    assert swa_unsh.shadows is not None
    unsh_by_name = dict(zip(swa_unsh._tracked_names, swa_unsh.shadows))
    assert (m_ranks[0].mats[0].data - unsh_by_name["mats.0"]).abs().max().item() < 2e-3
    swas_r[0].swap_out()
    for p, snap in zip(m_ranks[0].parameters(), live_snap):
        assert torch.equal(p.data, snap)

    sd = swas_r[0].state_dict()
    swa_reload = LateTailSWA(m_ranks[0], start_step=3, dtype=torch.bfloat16, sharding=plans[0], shard_swa=True)
    swa_reload.load_state_dict(sd)
    assert swa_reload.n_avg == swas_r[0].n_avg
    assert swa_reload.shadows is not None and swas_r[0].shadows is not None
    for s1, s2 in zip(swa_reload.shadows, swas_r[0].shadows):
        assert torch.equal(s1, s2)


# =============================================================================
# 6. Full Stacked S3 + Wave-2 20-Step Parity on REAL `corrgdn2_v2_2048_l8` (396.59M)
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Real corrgdn2_v2 Wave-2 20-step test requires GB300")
def test_wave2_full_stack_20_steps_real_corrgdn2_v2_and_zero_vram_regression() -> None:
    """Full 20-step real `corrgdn2_v2_2048_l8` parity stacking S3 W6 + Wave-2 under `set_to_none=True`."""
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import partition_vos_model

    clear_schur_workspace_cache()
    torch.manual_seed(2050)

    model_ref = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
    ).to(DEVICE)
    model_ref.enable_channels_last_conv()
    model_w2 = _clone_model_preserving_attrs(model_ref)

    part_ref = partition_vos_model(model_ref)
    part_w2 = partition_vos_model(model_w2)
    # Rank 0 of 8-GPU ZeRO-1 partition exercises all 225 real params (4x2048 OKLS + 2x7680x2048 NorMuon +
    # all 36 channels_last aux_conv/aux_corr + all 183 CautiousAdamW aux params!)
    sh_ref = build_sharding_plan(part_ref.matrix_params, rank=0, world_size=8)
    sh_w2 = build_sharding_plan(part_w2.matrix_params, rank=0, world_size=8)

    opt_kw: dict[str, Any] = {
        "mlp_lr": 0.00105,
        "mlp_wd": 0.043,
        "mlp_ns_precond": "aol",
        "aux_conv_lr": 0.001,
        "aux_conv_wd": 0.03,
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": 2050,
        "refresh_freq": 10,  # exercises 2 full Block-Schur refreshes across 20 steps!
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "profile_timings": True,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref, sh_ref, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )
    opt_w2 = build_hyb_norokls_normuon_v3_optimizer(
        part_w2, sh_w2, lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )

    # Stack full S3 W6 + Wave-2 on opt_w2!
    zc_ref = GPUZClip(DEVICE, warmup_steps=4, max_norm=5.0)
    zc_w2 = FusedGPUZClip(DEVICE, warmup_steps=4, max_norm=5.0, apply_scale=False)
    patch_hybrid_optimizer_unified_aux_conv(opt_w2, max_padded_buckets=4)
    optimize_hybrid_optimizer_m3(
        opt_w2,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        schur_min_block=512,
        okls_refresh_freq=10,
        staggered_refresh=False,
    )
    attach_clip_scale_to_optimizer(opt_w2, zc_w2)
    w2_info = optimize_hybrid_optimizer_wave2(opt_w2, schur_min_block=256)
    assert all(w2_info.values()), f"Expected all 5 Wave-2 sub-patches active, got {w2_info}"

    active_ids_ref = {id(p) for g in opt_ref.param_groups for p in g["params"]}
    active_ids_w2 = {id(p) for g in opt_w2.param_groups for p in g["params"]}
    ref_named = [(n, p) for n, p in model_ref.named_parameters() if id(p) in active_ids_ref]
    w2_named = [(n, p) for n, p in model_w2.named_parameters() if id(p) in active_ids_w2]
    assert [n for n, _ in ref_named] == [n for n, _ in w2_named]

    mem_step3 = 0
    for step in range(1, 21):
        lr_scale = min(1.0, step / 5.0) if step <= 12 else max(0.2, 1.0 - (step - 12) * 0.1)
        for g in opt_ref.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale
        for g in opt_w2.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale

        # Simulate real train_vos.py `zero_grad(set_to_none=True)` with freshly allocated grads every step!
        opt_ref.zero_grad(set_to_none=True)
        opt_w2.zero_grad(set_to_none=True)
        g_scale = 0.008 if step in (7, 16) else 0.0005
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(25000 + step)
        with torch.no_grad():
            for (_, pr), (_, pw) in zip(ref_named, w2_named):
                g_val = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=pr.dtype) * g_scale
                if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                    g_val = g_val.to(memory_format=torch.channels_last)
                pr.grad = g_val.clone()
                pw.grad = g_val.clone()

        zc_ref.clip(p for _, p in ref_named)
        zc_w2.clip(p for _, p in w2_named)
        r_ref = opt_ref.step_async()
        r_w2 = opt_w2.step_async()
        torch.cuda.synchronize()
        _ = r_ref()
        _ = r_w2()
        if step == 3:
            mem_step3 = torch.cuda.memory_allocated(DEVICE)

    mem_step20 = torch.cuda.memory_allocated(DEVICE)
    assert len(_SCHUR_WS_CACHE) == 0
    assert mem_step20 - mem_step3 < 16 * (1024**2), (
        f"Wave-2 persistent VRAM growth: {(mem_step20 - mem_step3) / (1024**2):.2f} MiB"
    )

    # Verify ALL FOUR optimizers captured single CUDAGraphs even under zero_grad(set_to_none=True)!
    assert opt_w2.matrix_opt.mlp_opt._group_plans[0].cg_capture_count == 1  # type: ignore[union-attr]
    assert opt_w2.matrix_opt.attn_opt._group_plans[0].steady_graphs is not None  # type: ignore[union-attr]
    aux_subs = list(opt_w2.aux_opt.sub_optimizers)  # type: ignore[union-attr]
    cadamw_sub = next(s for s in aux_subs if isinstance(s, CautiousAdamW))
    auxconv_sub = next(s for s in aux_subs if isinstance(s, UnifiedAuxConvNorMuonOptimizer))
    assert cadamw_sub._wave2_cadamw_plan.cg_capture_count == 1
    assert auxconv_sub._group_plans[0].cg_capture_count == 1

    # Verify tight parameter parity across ALL 225 real corrgdn2_v2_2048_l8 parameters!
    worst_diff = 0.0
    worst_name = ""
    for (name, pr), (_, pw) in zip(ref_named, w2_named):
        assert torch.isfinite(pw.data).all(), f"Non-finite parameter: {name}"
        d = (pr.data - pw.data).abs().max().item()
        if d > worst_diff:
            worst_diff = d
            worst_name = name
    assert worst_diff < 1e-3, f"20-step corrgdn2_v2 Wave-2 parity drift: {worst_name} max_diff={worst_diff:.3e}"

    del model_ref, model_w2, opt_ref, opt_w2
    clear_schur_workspace_cache()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Bug-hunter #64 regression tests require CUDA")
def test_bug_hunter_64_regressions() -> None:
    """Explicit regression tests covering all 4 `@bug-hunter` #64 findings."""
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        SplitPhaseShardingPlan,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(6464)

    # 1. #64 Bug #1: LateTailSWA.swap_in(sync_all_gather=True) on plain ShardingPlan (no comm_dtype arg!)
    #    AND on SplitPhaseShardingPlan (accepts comm_dtype=torch.float32)!
    m_sw = nn.Module()
    m_sw.mats = nn.ParameterList([nn.Parameter(torch.randn(64, 64, device=DEVICE) * 0.02) for _ in range(2)])
    specs_sw = [
        MatrixParamSpec(name=f"mats.{i}", param=m_sw.mats[i], layer_idx=i, role="wq") for i in range(2)
    ]
    plain_sh = build_sharding_plan(specs_sw, rank=0, world_size=2)
    called_plain: list[str] = []

    def _mock_plain_sync(group: Any = None) -> None:
        # Strict signature matching second_opt.distributed.ShardingPlan.sync_parameters(self, group=None)!
        called_plain.append("plain_ok")

    plain_sh.sync_parameters = _mock_plain_sync  # type: ignore[method-assign]
    swa_plain = LateTailSWA(m_sw, start_step=1, dtype=torch.bfloat16, sharding=plain_sh, shard_swa=True)
    swa_plain.update(1)
    assert swa_plain.swap_in(sync_all_gather=True) is True
    assert called_plain == ["plain_ok"]
    swa_plain.swap_out()

    # Also test SplitPhaseShardingPlan (accepts comm_dtype=torch.float32!)
    m_r0 = copy.deepcopy(m_sw)
    sp0 = SplitPhaseShardingPlan(
        build_sharding_plan(
            [MatrixParamSpec(name=f"mats.{i}", param=m_r0.mats[i], layer_idx=i, role="wq") for i in range(2)],
            rank=0,
            world_size=2,
        ),
    )
    swa0 = LateTailSWA(m_r0, start_step=1, dtype=torch.bfloat16, sharding=sp0, shard_swa=True)
    swa0.update(1)
    seen_comm_dt: list[torch.dtype] = []
    orig_sp0_sync = sp0.sync_parameters

    def _spy_sp0_sync(*, comm_dtype: torch.dtype = torch.bfloat16, group: Any = None) -> None:
        seen_comm_dt.append(comm_dtype)

    sp0.sync_parameters = _spy_sp0_sync  # type: ignore[method-assign]
    assert swa0.swap_in(sync_all_gather=True) is True
    assert seen_comm_dt == [torch.float32]
    swa0.swap_out()
    sp0.sync_parameters = orig_sp0_sync  # type: ignore[method-assign]

    # 2. #64 Bug #2: Calling enable_fast_okls_wave2(..., staggered_refresh=True) AFTER M3 staggered_refresh=True
    #    must NOT double-wrap `_step_staggered` (dt_vec must advance by +1/step, NOT +2/step!)
    ps_st = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    opt_st = OKLSOptimizer(
        ps_st,
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=6402,
        use_cudagraph=True,
    )
    patch_okls_fast_refresh(opt_st, refresh_freq=10, min_block=512, staggered_refresh=True)
    enable_fast_okls_wave2(opt_st, refresh_freq=10, staggered_refresh=True, schur_min_block=256)
    for step in range(1, 7):
        for p in ps_st:
            p.grad = torch.randn_like(p) * 0.01
        opt_st.step()
    torch.cuda.synchronize()
    db_st = opt_st._group_plans[0].dim_buckets[0]
    assert db_st._dt_vec == [6, 6, 6, 6, 1, 1, 1, 1], f"Double-wrapped _step_staggered: {db_st._dt_vec}"

    # 3. #64 Bug #3: Mixed 2-sided + 1-sided OKLS buckets must NOT double-update 2-sided S_a/S_b!
    ps_mix_ref = [
        nn.Parameter(torch.randn(128, 128, device=DEVICE) * 0.02),  # 2-sided
        nn.Parameter(torch.randn(512, 128, device=DEVICE) * 0.02),  # 1-sided (512 > 256)
    ]
    ps_mix_w2 = [nn.Parameter(p.detach().clone()) for p in ps_mix_ref]
    mix_kw: dict[str, Any] = dict(
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        one_sided_dim_threshold=256,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=6403,
        use_cudagraph=True,
    )
    opt_mix_ref = OKLSOptimizer(ps_mix_ref, **mix_kw)
    opt_mix_w2 = OKLSOptimizer(ps_mix_w2, **mix_kw)
    enable_fast_okls_wave2(opt_mix_w2, schur_min_block=256)
    for step in range(1, 7):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(6430 + step)
        for pr, pw in zip(ps_mix_ref, ps_mix_w2):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE) * 0.01
            pr.grad = g.clone()
            pw.grad = g.clone()
        opt_mix_ref.step()
        opt_mix_w2.step()
    torch.cuda.synchronize()
    for idx, (pr, pw) in enumerate(zip(ps_mix_ref, ps_mix_w2)):
        diff = (pr.data - pw.data).abs().max().item()
        assert diff < 1e-4, f"Mixed 2-sided/1-sided bucket p#{idx} drift (double-update?): {diff:.3e}"

    # 4a/4b. #64 Bug #4b: exact_cov_every=2 in EAGER mode (use_cudagraph=False) must actually skip S on odd steps!
    ps_eag = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(2)]
    opt_eag = OKLSOptimizer(
        ps_eag,
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=6404,
        use_cudagraph=False,
    )
    enable_fast_okls_wave2(opt_eag, exact_cov_every=2, schur_min_block=256)
    # Step 1 (pl.step == 0 -> warm-start initializes S)
    for p in ps_eag:
        p.grad = torch.randn_like(p) * 0.01
    opt_eag.step()
    torch.cuda.synchronize()
    S_after_step1 = opt_eag._group_plans[0].dim_buckets[0].S.clone()
    # Step 2 (pl.step == 1 -> odd step! Eager mode must skip S update -> S bit-exact unchanged!)
    for p in ps_eag:
        p.grad = torch.randn_like(p) * 0.01
    opt_eag.step()
    torch.cuda.synchronize()
    S_after_step2 = opt_eag._group_plans[0].dim_buckets[0].S.clone()
    assert torch.equal(S_after_step1, S_after_step2), "Eager exact_cov_every=2 failed to skip S on odd step!"
    # Step 3 (pl.step == 2 -> even step! Must update S cleanly!)
    for p in ps_eag:
        p.grad = torch.randn_like(p) * 0.01
    opt_eag.step()
    torch.cuda.synchronize()
    S_after_step3 = opt_eag._group_plans[0].dim_buckets[0].S.clone()
    assert not torch.equal(S_after_step2, S_after_step3), "Eager exact_cov_every=2 failed to update S on even step!"

    # 4c. #64 Bug #4c: Patching AFTER warmup (step 3 -> patch -> steps 4..7) must reset warmup cleanly!
    ps_pw = [nn.Parameter(torch.randn(512, 256, device=DEVICE) * 0.02)]
    opt_pw = NorMuonOptimizer(
        ps_pw,
        lr=1e-3,
        weight_decay=0.02,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="aol",
        use_bf16_ns=True,
        profile_timings=False,
    )
    enable_canonical_cudagraph_muon(opt_pw, use_cudagraph=True)
    for _ in range(3):
        ps_pw[0].grad = torch.randn_like(ps_pw[0]) * 0.01
        opt_pw.step()
    assert opt_pw._group_plans[0].cg_capture_count == 1
    old_pw_graph = opt_pw._group_plans[0].cg_graph
    assert old_pw_graph is not None
    # Now patch fast NS AFTER CG already captured! Must invalidate, reset warmup, and recapture cleanly!
    enable_fast_ns_muon(opt_pw)
    assert opt_pw._group_plans[0].cg_warmup_done is False
    assert opt_pw._group_plans[0].cg_graph is None
    for _ in range(4):
        ps_pw[0].grad = torch.randn_like(ps_pw[0]) * 0.01
        opt_pw.step()
    torch.cuda.synchronize()
    assert opt_pw._group_plans[0].cg_graph is not None
    assert opt_pw._group_plans[0].cg_graph is not old_pw_graph
    assert opt_pw._group_plans[0].cg_capture_count >= 1
    assert torch.isfinite(ps_pw[0].data).all()

    # 4d. Minor: _fast_cadamw_step returns closure loss even on fallback path!
    p_cl = nn.Parameter(torch.randn(32, 32, device=DEVICE) * 0.02)
    p_cl2 = nn.Parameter(torch.randn(32, device=DEVICE) * 0.02)
    opt_cl = CautiousAdamW([p_cl, p_cl2], lr=1e-3)
    enable_fast_cadamw(opt_cl, use_cudagraph=True)
    p_cl.grad = None  # triggers fallback!
    p_cl2.grad = torch.randn_like(p_cl2) * 0.01
    ret_loss = opt_cl.step(closure=lambda: torch.tensor(1.234))
    assert ret_loss is not None and abs(float(ret_loss.item()) - 1.234) < 1e-6

    clear_schur_workspace_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Monolithic OKLS CG regression test requires CUDA")
def test_p0_ed592bc_wave2_monolithic_cg_and_exact_cov_every_2() -> None:
    """P0 regression (`ed592bc`): verify `enable_fast_okls_wave2` with `profile_timings=False`
    (monolithic `steady_mono_graph` mode):
      1. Patching AFTER `steady_mono_graph` capture cleanly invalidates & recaptures `steady_mono_graph`.
      2. `exact_cov_every=2` in `profile_timings=False` CUDAGraph mode skips `S` update on odd steps
         (via `_wave2_sketch_only_mono_graph`) and updates `S` cleanly on even steps!
    """
    clear_schur_workspace_cache()
    torch.manual_seed(5922)

    # 1. Post-capture invalidation of steady_mono_graph
    ps1 = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(2)]
    opt1 = OKLSOptimizer(
        ps1,
        lr=0.015,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=5922,
        use_cudagraph=True,
        profile_timings=False,
    )
    for _ in range(3):
        for p in ps1:
            p.grad = torch.randn_like(p) * 0.01
        opt1.step()
    torch.cuda.synchronize()
    old_mono = opt1._group_plans[0].steady_mono_graph
    assert old_mono is not None

    enable_fast_okls_wave2(opt1, schur_min_block=256)
    assert opt1._group_plans[0].steady_mono_graph is None
    for _ in range(3):
        for p in ps1:
            p.grad = torch.randn_like(p) * 0.01
        opt1.step()
    torch.cuda.synchronize()
    new_mono = opt1._group_plans[0].steady_mono_graph
    assert new_mono is not None and new_mono is not old_mono

    # 2. exact_cov_every=2 in profile_timings=False monolithic CUDAGraph mode
    ps2 = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(2)]
    opt2 = OKLSOptimizer(
        ps2,
        lr=0.015,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=20,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=5923,
        use_cudagraph=True,
        profile_timings=False,
    )
    enable_fast_okls_wave2(opt2, exact_cov_every=2, schur_min_block=256)
    # Steps 1..3: warm-start (pl.step=0), warmup (pl.step=1), even capture (pl.step=2)
    for _ in range(3):
        for p in ps2:
            p.grad = torch.randn_like(p) * 0.01
        opt2.step()
    torch.cuda.synchronize()
    assert opt2._group_plans[0].steady_mono_graph is not None
    S_after_even = opt2._group_plans[0].dim_buckets[0].S.clone()

    # Step 4 (pl.step == 3 -> odd!): must swap _wave2_sketch_only_mono_graph -> S bit-exact unchanged!
    for p in ps2:
        p.grad = torch.randn_like(p) * 0.01
    opt2.step()
    torch.cuda.synchronize()
    S_after_odd = opt2._group_plans[0].dim_buckets[0].S.clone()
    assert getattr(opt2._group_plans[0], "_wave2_sketch_only_mono_graph", None) is not None
    assert torch.equal(S_after_even, S_after_odd), "Monolithic CG exact_cov_every=2 failed to skip S on odd step!"

    # Step 5 (pl.step == 4 -> even!): must restore & replay full steady_mono_graph -> S updates cleanly!
    for p in ps2:
        p.grad = torch.randn_like(p) * 0.01
    opt2.step()
    torch.cuda.synchronize()
    S_after_even2 = opt2._group_plans[0].dim_buckets[0].S.clone()
    assert not torch.equal(S_after_odd, S_after_even2), "Monolithic CG exact_cov_every=2 failed to update S on even step!"
    for p in ps2:
        assert torch.isfinite(p.data).all()
    clear_schur_workspace_cache()
