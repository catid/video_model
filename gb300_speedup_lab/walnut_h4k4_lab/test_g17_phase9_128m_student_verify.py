#!/usr/bin/env python3
"""Tests + acceptance gates for Task G17-B (Phase-9 128M SPRINT-VOS v2 + QM-K2 bounded-state student audit).

Modes:
  cpu        adversarial loss-isolation regressions (NaN ignore, negative / void targets, negative / NaN sample weights,
             all-void lanes / frames / batch -> 0 loss, 0 grad, 0 denom), clean-input bit-identity of the fixed legacy
             QM loss + `_pool_qm_targets` vs the pre-G17 implementations, 2-process gloo DDP global-denominator
             exactness (uneven valid lanes == single-rank concatenated batch) for the QM aux loss AND the masked KD
             terms, convex query carry (FP64 gradcheck, CPU FP64 vs FP32 parity, finite guard, inference_mode, bound)
  gpu_kd     8x8x512 KD harness (400M H4-K4 frozen teacher -> 128M student): step time, peak VRAM, graph breaks,
             non-finite grads; masked path vs unmasked
  ptxas      0/0/0 B spills (-O3 and -O3 -lineinfo --regAllocOptLevel=2), barrier scan, atomics on every inductor
             kernel compiled by the KD harness run (CPU only, after `gpu_kd`)
  stream     g17-stream's 1,100-frame streaming / FPS gates (`g17_phase9_128m_stream_gate`)
  ddp2node   live 2-node RoCE DDP: uneven valid lanes across ranks, global denominators, cross-rank bitwise parity
JSON: --json OUT (one section per mode, each stamped with the sha256 of every touched file).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g17_phase9_128m_student_verify as V  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import looped_moe_128m as lm  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}
TOUCHED = ("alf_and_query_mask_dropin.py", "looped_moe_128m.py", "phase7_128m_online_distill.py",
           "g12_phase9_e2e_kd_dagger_polish.py", "g17_phase9_128m_student_verify.py",
           "test_g17_phase9_128m_student_verify.py", "g17_phase9_128m_stream_gate.py")


# ---------------------------------------------------------------------------------------------------------------
# pre-G17 reference implementations (verbatim copies) for clean-input bit-identity
# ---------------------------------------------------------------------------------------------------------------


def _orig_compute_qm_coarse_mask_loss(qm_coarse_logits, target_masks, *, ignore_pixel_mask=None, valid_frame_mask=None,
                                      sample_weights=None):
    B, T, C, Hp, Wp = qm_coarse_logits.shape
    logits = qm_coarse_logits.float()
    tgt = target_masks.float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    if tgt.shape[2] > C:
        tgt = tgt.amax(dim=2, keepdim=True)
    if tgt.shape[-2:] != (Hp, Wp):
        tgt = F.adaptive_avg_pool2d(tgt.reshape(B * T, C, tgt.shape[-2], tgt.shape[-1]), (Hp, Wp)).view(B, T, C, Hp, Wp)
    tgt = tgt.clamp(0.0, 1.0)
    valid = torch.ones((B, T, 1, Hp, Wp), device=logits.device, dtype=torch.float32)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.float()
        if ign.ndim == 4:
            ign = ign.unsqueeze(2)
        if ign.shape[2] > 1:
            ign = ign.amax(dim=2, keepdim=True)
        if ign.shape[-2:] != (Hp, Wp):
            ign = F.adaptive_max_pool2d(ign.reshape(B * T, 1, ign.shape[-2], ign.shape[-1]), (Hp, Wp)).view(B, T, 1, Hp, Wp)
        valid = valid * (ign <= 0.5).float()
    if valid_frame_mask is not None:
        valid = valid * valid_frame_mask.float().view(B, T, 1, 1, 1)
    bce_map = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * valid
    bce_per = bce_map.sum(dim=(1, 2, 3, 4)) / valid.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
    probs = torch.sigmoid(logits) * valid
    tgt_v = tgt * valid
    inter = (probs * tgt_v).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + tgt_v.sum(dim=(1, 2, 3, 4))
    dice_per = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    loss_per = 0.5 * bce_per + 0.5 * dice_per
    if sample_weights is not None:
        sw = sample_weights.float().to(device=logits.device).view(B)
        return (loss_per * sw).sum() / sw.sum().clamp_min(1e-6)
    return loss_per.mean()


def _orig_pool_qm_targets(target_masks, ignore_pixel_mask, shape):
    B, T, C, Hp, Wp = shape
    tgt = target_masks.float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    if tgt.shape[2] > C:
        tgt = tgt.amax(dim=2, keepdim=True)
    tgt = torch.where(tgt > 1.5, torch.full_like(tgt, float("nan")), tgt).clamp(0.0, 1.0)
    H0, W0 = int(tgt.shape[-2]), int(tgt.shape[-1])
    if (H0, W0) != (Hp, Wp):
        tgt = F.adaptive_avg_pool2d(tgt.reshape(B * T, C, H0, W0), (Hp, Wp)).view(B, T, C, Hp, Wp)
    void = ~torch.isfinite(tgt)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.to(device=tgt.device).float()
        if ign.ndim == 4:
            ign = ign.unsqueeze(2)
        if ign.shape[2] > 1:
            ign = ign.amax(dim=2, keepdim=True)
        if ign.shape[-2:] != (Hp, Wp):
            ign = F.adaptive_max_pool2d(ign.reshape(B * T, 1, ign.shape[-2], ign.shape[-1]), (Hp, Wp)).view(B, T, 1, Hp, Wp)
        void = void | (ign > 0.5)
    return torch.where(void, torch.zeros_like(tgt), tgt), void


def _qm_inputs(B: int = 4, T: int = 3, Hp: int = 4, Wp: int = 5, s: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(B, T, 1, Hp, Wp, generator=g, dtype=torch.float32) * 2.0
    tgt = (torch.rand(B, T, 1, Hp * s, Wp * s, generator=g) > 0.6).float()
    ign = (torch.rand(B, T, Hp * s, Wp * s, generator=g) > 0.97).float()
    return lg, tgt, ign


def _grad(fn, lg: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
    x = lg.detach().clone().requires_grad_(True)
    loss = fn(x, **kw)
    loss.backward()
    return loss.detach(), x.grad.detach()


# ---------------------------------------------------------------------------------------------------------------
# CPU: QM loss isolation + legacy bit-identity
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_pool_qm_targets_clean_bit_identical_and_void_rules():
    lg, tgt, ign = _qm_inputs()
    for ig in (None, ign):
        a_t, a_v = g3._pool_qm_targets(tgt, ig, tuple(lg.shape))
        b_t, b_v = _orig_pool_qm_targets(tgt, ig, tuple(lg.shape))
        assert torch.equal(a_t, b_t) and torch.equal(a_v, b_v)
    # NaN ignore entry -> void (pre-G17: NaN > 0.5 == False -> silently valid)
    ig = torch.zeros_like(ign)
    ig[0, 0, 0, 0] = float("nan")
    _, v = g3._pool_qm_targets(tgt, ig, tuple(lg.shape))
    _, v_old = _orig_pool_qm_targets(tgt, ig, tuple(lg.shape))
    assert bool(v[0, 0, 0, 0, 0]) and not bool(v_old[0, 0, 0, 0, 0])
    # negative ignore targets (< -0.5) -> void; -0.4 is a (clamped) valid label
    t2 = tgt.clone()
    t2[1, 1, 0, :8, :8] = -1.0
    t2[1, 2, 0, :8, :8] = -0.4
    tt, v2 = g3._pool_qm_targets(t2, None, tuple(lg.shape))
    assert bool(v2[1, 1, 0, 0, 0]) and not bool(v2[1, 2, 0, 0, 0]) and float(tt[1, 1, 0, 0, 0]) == 0.0
    # +inf / void_255 / NaN targets -> void; void cells are zeroed
    for bad in (float("inf"), 255.0, float("nan")):
        t3 = tgt.clone()
        t3[2, 0, 0, 9, 9] = bad
        tt, v3 = g3._pool_qm_targets(t3, None, tuple(lg.shape))
        assert bool(v3[2, 0, 0, 1, 1]) and torch.isfinite(tt).all() and float(tt[2, 0, 0, 1, 1]) == 0.0


def test_cpu_qm_isolated_adversarial_masks():
    lg, tgt, ign = _qm_inputs(seed=1)
    base_l, base_g = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, ignore_pixel_mask=ign)
    # (1) poison every void pixel with NaN / inf / 255 / -7: loss and grads unchanged, grads on void cells exactly 0
    t_bad = tgt.clone()
    ib = ign > 0.5
    t_bad[:, :, 0][ib] = float("nan")
    l1, g1 = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=t_bad, ignore_pixel_mask=ign)
    assert torch.equal(l1, base_l) and torch.equal(g1, base_g)
    _, void = g3._pool_qm_targets(tgt, ign, tuple(lg.shape))
    assert float(g1[void].abs().max()) == 0.0 if bool(void.any()) else True
    # (2) NaN ignore entries void their cell (same as marking them 1.0)
    ign_nan = ign.clone()
    ign_nan[ign > 0.5] = float("nan")
    l2, g2 = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, ignore_pixel_mask=ign_nan)
    assert torch.equal(l2, base_l) and torch.equal(g2, base_g)
    # (3) negative / NaN sample weights count as 0 (== dropping those lanes' weight)
    sw = torch.tensor([1.0, -3.0, float("nan"), 0.5])
    l3, g3_ = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, ignore_pixel_mask=ign, sample_weights=sw)
    sw0 = torch.tensor([1.0, 0.0, 0.0, 0.5])
    l3r, g3r = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, ignore_pixel_mask=ign, sample_weights=sw0)
    assert torch.equal(l3, l3r) and torch.equal(g3_, g3r) and float(g3_[1:3].abs().max()) == 0.0
    # (4) all-void lane / frame / batch: 0 contribution, 0 grad; all-void batch -> loss 0, grad 0, den 0
    vf = torch.ones(4, 3)
    vf[1] = 0.0
    vf[2, 1] = float("nan")                                  # NaN frame -> void
    l4, g4 = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, ignore_pixel_mask=ign, valid_frame_mask=vf)
    assert float(g4[1].abs().max()) == 0.0 and float(g4[2, 1].abs().max()) == 0.0 and torch.isfinite(l4)
    l5, g5 = _grad(g3.compute_qm_mask_loss_isolated, lg, target_masks=tgt, valid_frame_mask=torch.zeros(4, 3))
    _, _, den = g3._qm_iso_terms(lg, tgt, None, torch.zeros(4, 3), None)
    assert float(l5) == 0.0 and float(g5.abs().max()) == 0.0 and float(den.abs().sum()) == 0.0
    RESULTS["qm_isolated_adversarial"] = {"ok": True}


def test_cpu_legacy_qm_loss_fixed_and_clean_bit_identical():
    lg, tgt, ign = _qm_inputs(seed=2)
    vf = torch.ones(4, 3)
    sw = torch.tensor([1.0, 0.5, 2.0, 0.25])
    for kw in ({}, {"ignore_pixel_mask": ign}, {"valid_frame_mask": vf}, {"sample_weights": sw},
               {"ignore_pixel_mask": ign, "valid_frame_mask": vf, "sample_weights": sw}):
        a = lm.compute_qm_coarse_mask_loss(lg, tgt, **kw)
        b = _orig_compute_qm_coarse_mask_loss(lg, tgt, **kw)
        assert torch.equal(a, b), kw
        ga = _grad(lambda x, **k: lm.compute_qm_coarse_mask_loss(x, tgt, **k), lg, **kw)[1]
        gb = _grad(lambda x, **k: _orig_compute_qm_coarse_mask_loss(x, tgt, **k), lg, **kw)[1]
        assert torch.equal(ga, gb), kw
    # NaN target on an ignored pixel: pre-G17 gave NaN (NaN * 0); fixed gives the clean value
    t_bad = tgt.clone()
    t_bad[0, 0, 0, 0, 0] = float("nan")
    ig = torch.zeros_like(ign)
    ig[0, 0, 0, 0] = 1.0
    assert not torch.isfinite(_orig_compute_qm_coarse_mask_loss(lg, t_bad, ignore_pixel_mask=ig))
    l_fix, g_fix = _grad(lambda x, **k: lm.compute_qm_coarse_mask_loss(x, t_bad, **k), lg, ignore_pixel_mask=ig)
    l_cln = lm.compute_qm_coarse_mask_loss(lg, tgt, ignore_pixel_mask=ig)
    assert torch.isfinite(l_fix) and torch.equal(l_fix, l_cln) and torch.isfinite(g_fix).all()
    # all-void lane is excluded from the per-sample mean denominator (pre-G17 diluted the mean)
    vf2 = torch.ones(4, 3)
    vf2[3] = 0.0
    l_v = lm.compute_qm_coarse_mask_loss(lg, tgt, valid_frame_mask=vf2)
    l_3 = lm.compute_qm_coarse_mask_loss(lg[:3], tgt[:3])
    assert torch.allclose(l_v, l_3, rtol=1e-6, atol=0) and float(_orig_compute_qm_coarse_mask_loss(lg, tgt, valid_frame_mask=vf2)) < float(l_3)
    # wrapper `qm_loss="legacy"` contract (test_alf_and_query_mask_dropin.py:1253) still equals the function
    assert torch.equal(g3.compute_qm_coarse_mask_loss(lg, tgt, ignore_pixel_mask=ign), lm.compute_qm_coarse_mask_loss(lg, tgt, ignore_pixel_mask=ign))
    # all-void batch -> 0 loss, 0 grad
    l0, g0 = _grad(lambda x, **k: lm.compute_qm_coarse_mask_loss(x, tgt, **k), lg, valid_frame_mask=torch.zeros(4, 3))
    assert float(l0) == 0.0 and float(g0.abs().max()) == 0.0
    RESULTS["legacy_qm_loss"] = {"clean_bit_identical": True}


def test_cpu_kd_masked_isolation_and_unmasked_path_untouched():
    a = V.kd_inputs(B=3, T=4, S=32, Hp=4, D=16, seed=0)
    w = torch.tensor([0.5, 0.1, 0.1, 0.25, 0.5])
    # all-valid masked == unmasked KD (same math, different summation order -> allclose)
    s_m, t_m = p7.phase7_kd_terms_masked(*a, w, torch.ones(3, 4))
    s_u, t_u = p7.phase7_kd_terms(*a, w)
    assert torch.allclose(s_m, s_u, rtol=1e-5, atol=1e-7) and torch.allclose(t_m, t_u, rtol=1e-5, atol=1e-7)
    # void frames / pixels / NaN teacher on void frames: no NaN, 0 grad on void elements
    fv = torch.ones(3, 4)
    fv[1, 2:] = 0.0
    fv[2, 0] = float("nan")
    ign = torch.zeros(3, 4, 32, 32)
    ign[0, 1, :8, :8] = 1.0
    ign[0, 3, 5, 5] = float("nan")
    a_bad = list(a)
    a_bad[1] = a_bad[1].clone()
    a_bad[1][1, 2:] = float("nan")                              # teacher garbage on void frames
    xs = [x.detach().clone().requires_grad_(i in (0, 2, 4, 6)) for i, x in enumerate(a_bad)]
    s_b, _ = p7.phase7_kd_terms_masked(*xs, w, fv, ign, torch.tensor([1.0, -2.0, 0.5]))
    s_b.backward()
    assert torch.isfinite(s_b) and all(torch.isfinite(xs[i].grad).all() for i in (0, 2, 4, 6))
    assert float(xs[0].grad[1].abs().max()) == 0.0                       # lane weight -2 -> 0
    assert float(xs[0].grad[2, 0].abs().max()) == 0.0                    # NaN frame -> void
    assert float(xs[0].grad[0, 1, :, :8, :8].abs().max()) == 0.0         # void pixels
    # all-void batch -> exactly 0
    s0, t0 = p7.phase7_kd_terms_masked(*a, w, torch.zeros(3, 4))
    assert float(s0) == 0.0 and float(t0.abs().sum()) == 0.0
    RESULTS["kd_masked_isolation"] = {"ok": True}


def test_cpu_sanitize_void_masks():
    B, T, H, W = 2, 3, 8, 8
    tg = (torch.rand(B, T, 1, H, W) > 0.5).float()
    tg[0, 0, 0, 0, 0] = float("nan")
    tg[0, 1, 0, 1, 1] = 255.0
    tg[1, 2, 0, 2, 2] = -1.0
    ign = torch.zeros(B, T, H, W)
    ign[1, 0, 3, 3] = float("nan")
    vf = torch.tensor([[1.0, float("nan"), 1.0], [0.2, 1.0, 1.0]])
    sw = torch.tensor([float("inf"), -1.0])
    ig2, vf2, sw2, t2 = p7.sanitize_void_masks(tg, ign, vf, sw)
    assert ig2[0, 0, 0, 0] == 1 and ig2[0, 1, 1, 1] == 1 and ig2[1, 2, 2, 2] == 1 and ig2[1, 0, 3, 3] == 1
    assert int(ig2.sum()) == 4 and torch.equal(vf2, torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]))
    assert torch.equal(sw2, torch.tensor([0.0, 0.0])) and torch.isfinite(t2).all()
    assert float(t2[0, 1].abs().sum()) == 0.0 and float(t2[1, 0].abs().sum()) == 0.0   # void frames zeroed
    assert ((t2 >= 0) & (t2 <= 1)).all()


# ---------------------------------------------------------------------------------------------------------------
# CPU: DDP global-denominator exactness (2-process gloo, uneven valid lanes)
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_ddp_global_denominators_exact_uneven_lanes():
    r = V.ddp_denominator_exactness_cpu(world_size=2)
    RESULTS["ddp_global_denoms_cpu"] = r
    print("ddp exactness", r)
    assert r["qm"]["max_rel_grad_diff"] < 1e-6 and r["kd"]["max_rel_grad_diff"] < 1e-6, r
    assert r["qm"]["loss_rel_diff"] < 1e-6 and r["kd"]["loss_rel_diff"] < 1e-6, r
    assert r["local_denoms_differ"], r                     # the lanes really were uneven across ranks
    assert r["kd_local_mean_bias_rel"] > 1e-3, r           # ...and the pre-G17 local denominators would be biased


def test_cpu_global_denoms_tiny_D_exact_clamp_before_divide():
    """bug-hunter #2655: with 0 < D_global < world_size the per-rank `max(D/ws, 1)` clamp scaled the DDP gradient by
    D/ws.  Simulated 2-rank DDP via the override hooks (rank losses / grads averaged) must equal the single-rank
    concatenated batch for tiny, unit and normal global denominators -- KD (parts + global denoms + finalize) and the
    isolated QM aux loss (tiny sample weights => D_bce << world_size)."""
    ws = 2
    w = torch.tensor([0.5, 0.1, 0.1, 0.25, 0.5])
    for d_scale in (0.0, 0.3, 1.0, 5.0, 1e3):
        nums = [torch.rand(4, dtype=torch.float64).float() * d_scale for _ in range(ws)]
        dens = [torch.tensor([0.2, 0.05, 0.6, 0.1]) * d_scale, torch.tensor([0.1, 0.0, 0.3, 0.4]) * d_scale]
        dg = dens[0] + dens[1]
        per = [p7.phase7_kd_finalize(nums[r], p7.phase7_kd_global_denoms(dens[r], ddp_denoms_override=dg,
                                                                          ddp_world_size_override=ws), w)[1] for r in range(ws)]
        ref = p7.phase7_kd_finalize(nums[0] + nums[1], p7.phase7_kd_global_denoms(dg, sync_ddp_denoms=False), w)[1]
        got = (per[0] + per[1]) / ws        # == the loss whose gradient DDP's averaging produces
        assert torch.allclose(got, ref, rtol=1e-6, atol=0.0), (d_scale, got, ref)
        # single-process path unchanged: nums / max(dens, 1)
        assert torch.equal(p7.phase7_kd_finalize(nums[0], p7.phase7_kd_global_denoms(dens[0], sync_ddp_denoms=False), w)[1],
                           nums[0] / dens[0].clamp_min(1.0))
    lg, tgt, ign = _qm_inputs(B=4, seed=5)
    for sw_scale in (1e-3, 0.05, 1.0):
        sw = torch.tensor([1.0, 2.0, 0.5, 1.5]) * sw_scale
        _, _, den = g3._qm_iso_terms(lg, tgt, ign, None, sw)
        l_ref, g_ref = _grad(lambda x: g3.compute_qm_mask_loss_isolated(x, tgt, ignore_pixel_mask=ign, sample_weights=sw,
                                                                        sync_ddp_denoms=False, compiled=False), lg)
        tot_l, gs = 0.0, []
        for r in range(ws):
            sl = slice(2 * r, 2 * r + 2)
            l_r, g_r = _grad(lambda x: g3.compute_qm_mask_loss_isolated(  # noqa: B023
                x, tgt[sl], ignore_pixel_mask=ign[sl], sample_weights=sw[sl], ddp_denoms_override=den,
                ddp_world_size_override=ws, compiled=False), lg[sl])
            tot_l += float(l_r) / ws
            gs.append(g_r / ws)
        assert abs(tot_l - float(l_ref)) <= 1e-6 * abs(float(l_ref)), (sw_scale, tot_l, float(l_ref), den.tolist())
        assert torch.allclose(torch.cat(gs), g_ref, rtol=1e-5, atol=1e-12), sw_scale
    RESULTS["global_denoms_tiny_D"] = {"kd_d_scales": [0.0, 0.3, 1.0, 5.0, 1e3], "qm_sw_scales": [1e-3, 0.05, 1.0], "pass": True}


# ---------------------------------------------------------------------------------------------------------------
# CPU: convex query carry
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_convex_carry_gradcheck_bound_finite_guard_inference_mode():
    r = V.convex_carry_audit_cpu()
    RESULTS["convex_carry_cpu"] = r
    print("convex carry", r)
    assert r["gradcheck_fp64"] and r["fp32_vs_fp64_max_rel"] < 1e-5 and r["finite_guard_ok"] and r["inference_mode_ok"], r
    assert r["bound_violations"] == 0 and r["default_carry"] == "convex", r


# ---------------------------------------------------------------------------------------------------------------
# GPU / multi-node modes live in the verify module; runner
# ---------------------------------------------------------------------------------------------------------------


def _run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_") and callable(globals()[n])]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st = "FAIL"
            fails += 1
            traceback.print_exc()
        results[n] = {"status": st, "sec": round(time.perf_counter() - t0, 3)}
        print(f"{st:6s} {results[n]['sec']:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": results, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    files = [_HERE / f for f in TOUCHED if (_HERE / f).exists()]
    rec = {**rec, "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu", "torch": torch.__version__,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu_kd", "ptxas", "stream", "ddp2node"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--mbs", type=int, default=8)
    ap.add_argument("--det", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    r = V.run_mode(a)
    if a.json and int(os.environ.get("RANK", "0")) == 0:
        key = a.mode if a.mode != "ddp2node" else f"ddp2node_det{a.det}"
        _write(a.json, key + os.environ.get("G17_JSON_KEY_SUFFIX", ""), {"result": r})
    sys.exit(1 if isinstance(r, dict) and r.get("fails") else 0)
