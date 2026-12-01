"""Tests for `gb300_speedup_lab/loss_corr/ic2_fused_proto_margin_sm103.py` (fused IC2 prototype-pool + cosine margin).

CPU:  CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -q gb300_speedup_lab/tests/test_ic2_fused_proto_margin_sm103.py
GPU:  gb300_speedup_lab/infra/gpu_lock.sh -- "$GB300_PYTHON" -m pytest -q gb300_speedup_lab/tests/test_ic2_fused_proto_margin_sm103.py -k gpu
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

if __name__ != "__main__":
    import gb300_speedup_lab.loss_corr.ic2_fused_proto_margin_sm103 as pm

HAS_CUDA = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@contextlib.contextmanager
def _tf32_off():
    old_m, old_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_m
        torch.backends.cudnn.allow_tf32 = old_c


def _masks(B, H8, W8, mode, device, scale=4):
    from second_opt.vos.models import _extract_s4_fg_bg_masks

    prompt = torch.zeros(B, 1, H8 * scale, W8 * scale, device=device)
    if mode == "box":
        prompt[:, :, H8 : 2 * H8 + 1, W8 : 2 * W8 + 3] = 1.0
    elif mode == "rand":
        prompt = (torch.rand(B, 1, H8 * scale, W8 * scale, device=device) > 0.7).float()
    elif mode == "full":
        prompt.fill_(1.0)
    elif mode == "empty":
        pass
    elif mode == "none":
        return None, torch.zeros(B, 1, H8, W8, device=device), torch.ones(B, 1, H8, W8, device=device)
    m_fg, m_bg = _extract_s4_fg_bg_masks(prompt, H8, W8)
    return prompt, m_fg, m_bg


def _inputs(B, T, C, H8, W8, *, mode="box", dtype=torch.float32, device="cpu", occ_mode="rand", p1_mode="rand", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sem = torch.randn(B * T, C, H8, W8, generator=g).to(device=device, dtype=dtype)
    _, m_fg, m_bg = _masks(B, H8, W8, mode, device)
    p1 = torch.rand(B, T, 1, H8, W8, generator=g).to(device)
    if p1_mode == "zero":
        p1.zero_()
    elif p1_mode == "one":
        p1.fill_(1.0)
    u1 = (torch.rand(B, T, 1, H8, W8, generator=g) * 0.6).to(device)
    u1[:, 0] = 0.0
    occ = torch.rand(B, T, 1, 1, 1, generator=g).to(device)
    if occ_mode == "zero":
        occ.zero_()
    occ[:, 0] = 1.0
    return sem, m_fg, m_bg, p1, u1, occ


# Adversarial geometry / prompt matrix: (B, T, C, H8, W8, mask_mode, occ_mode, p1_mode)
ADV_CASES = [
    (2, 3, 8, 6, 9, "box", "rand", "rand"),  # non-square
    (1, 1, 8, 5, 7, "box", "rand", "rand"),  # T=1
    (2, 3, 8, 6, 6, "empty", "rand", "rand"),  # empty fg prompt (bg = full complement)
    (2, 3, 8, 6, 6, "full", "rand", "rand"),  # empty bg prompt (fg fills frame)
    (2, 3, 8, 6, 6, "none", "rand", "rand"),  # prompt_mask=None path
    (2, 3, 8, 6, 6, "box", "zero", "rand"),  # all-occluded -> no dynamic fg
    (2, 3, 8, 6, 6, "box", "rand", "zero"),  # p1 == 0 -> no dynamic fg/bg
    (2, 3, 8, 6, 6, "box", "rand", "one"),  # p1 == 1 -> no dynamic bg (dilation - p1 = 0)
    (1, 2, 4, 1, 11, "box", "rand", "rand"),  # H8 == 1
    (1, 2, 4, 11, 1, "box", "rand", "rand"),  # W8 == 1
]


# -----------------------------------------------------------------------------
# CPU: torch mirror vs verbatim upstream extraction
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("case", ADV_CASES)
def test_cpu_fp32_fwd_matches_upstream_reference(case):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode)
    r_phi, r_aff = pm.ic2_proto_margin_upstream_reference(sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.float32)
    f_phi, f_aff = pm.ic2_fused_proto_margin(sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.float32)
    assert f_phi.shape == r_phi.shape and f_aff.shape == r_aff.shape
    assert f_phi.dtype == r_phi.dtype and f_aff.dtype == r_aff.dtype
    assert f_phi.is_contiguous() and f_aff.is_contiguous()
    torch.testing.assert_close(f_phi, r_phi, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f_aff, r_aff, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("case", ADV_CASES)
@pytest.mark.parametrize("half", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("variant", ["bb0530a", "b6a1e0c"])
def test_cpu_half_rms_fwd_bitwise_matches_upstream_reference(case, half, variant):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, dtype=half)
    r_phi, r_aff = pm.ic2_proto_margin_upstream_reference(
        sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=half, _force_rms=True, variant=variant
    )
    f_phi, f_aff = pm.ic2_fused_proto_margin(
        sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=half, _force_rms=True, variant=variant
    )
    assert f_phi.dtype == half and f_aff.dtype == half
    assert torch.equal(f_phi, r_phi), (f_phi.float() - r_phi.float()).abs().max()
    # bmm accumulation order differs from CPU MKL; allow <= 1 half-ulp of |aff| <= 2.
    torch.testing.assert_close(f_aff.float(), r_aff.float(), atol=1.6e-2, rtol=0)
    assert (f_aff != r_aff).float().mean().item() < 0.02


@pytest.mark.parametrize("case", ADV_CASES)
def test_cpu_fp32_bwd_matches_upstream_autograd(case):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, seed=3)
    g = torch.Generator().manual_seed(11)
    gphi = torch.randn(B, T, H, W, C, generator=g)
    gaff = torch.randn(B * T, 6, H, W, generator=g)
    grads = []
    for fn in (pm.ic2_proto_margin_upstream_reference, pm.ic2_fused_proto_margin):
        s = sem.clone().requires_grad_(True)
        a, b = fn(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.float32)
        ((a * gphi).sum() + (b * gaff).sum()).backward()
        grads.append(s.grad)
    torch.testing.assert_close(grads[1], grads[0], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("case", ADV_CASES)
def test_cpu_fp64_gradcheck(case):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, seed=5)
    d = torch.float64
    mf, mb, p1, u1, occ = (t.to(d) for t in (mf, mb, p1, u1, occ))
    s = sem.to(d).requires_grad_(True)

    def fn(x):
        return pm.ic2_fused_proto_margin(x, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=d)

    assert torch.autograd.gradcheck(fn, (s,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_cpu_fp64_gradcheck_single_output_paths():
    """Only-`phi` and only-`proto_aff_6` cotangents (materialized-zero vs None grads)."""
    B, T, C, H, W = 2, 3, 6, 5, 6
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, seed=9)
    d = torch.float64
    mf, mb, p1, u1, occ = (t.to(d) for t in (mf, mb, p1, u1, occ))
    s = sem.to(d).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: pm.ic2_fused_proto_margin(x, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=d)[0], (s,), eps=1e-6, atol=1e-5
    )
    assert torch.autograd.gradcheck(
        lambda x: pm.ic2_fused_proto_margin(x, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=d)[1], (s,), eps=1e-6, atol=1e-5
    )


def test_cpu_opcheck_schema_fake_autograd():
    B, T, C, H, W = 2, 3, 8, 5, 6
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W)
    args = (
        sem.permute(0, 2, 3, 1).contiguous().requires_grad_(True),
        mf.reshape(B, H, W),
        mb.reshape(B, H, W),
        p1.reshape(B, T, H, W),
        u1.reshape(B, T, H, W),
        occ.reshape(B, T),
        T,
        False,
        0,
        False,
    )
    torch.library.opcheck(torch.ops.gb300_ic2pm.proto_margin_fwd.default, args)
    outs = torch.ops.gb300_ic2pm.proto_margin_fwd(*[a.detach() if isinstance(a, torch.Tensor) else a for a in args])
    phi, aff, E, ER, SC, Wt = outs
    bargs = (torch.randn_like(phi), torch.randn_like(aff), args[0].detach(), Wt, E, ER, SC, phi, T, False)
    torch.library.opcheck(torch.ops.gb300_ic2pm.proto_margin_bwd.default, bargs)
    # None cotangents
    bargs_none = (None, torch.randn_like(aff), *bargs[2:])
    torch.library.opcheck(torch.ops.gb300_ic2pm.proto_margin_bwd.default, bargs_none)


def test_cpu_fake_tensor_shapes_no_alias():
    from torch._subclasses.fake_tensor import FakeTensorMode

    B, T, C, H, W = 2, 4, 64, 7, 9
    with FakeTensorMode():
        sem = torch.empty(B * T, H, W, C, dtype=torch.bfloat16)
        mf = torch.empty(B, H, W)
        p1 = torch.empty(B, T, H, W)
        occ = torch.empty(B, T)
        phi, aff, E, ER, SC, Wt = torch.ops.gb300_ic2pm.proto_margin_fwd(sem, mf, mf, p1, p1, occ, T, True, 1, False)
        assert phi.shape == (B * T, H, W, C) and phi.dtype == torch.bfloat16
        assert aff.shape == (B * T, 6, H, W) and aff.dtype == torch.bfloat16
        assert E.shape == (B, 4, C) and ER.shape == (B, 4, C) and SC.shape == (B, 16)
        assert E.dtype == torch.float32 and Wt.shape == (B * T, 2, H, W) and Wt.dtype == torch.float32
        ds = torch.ops.gb300_ic2pm.proto_margin_bwd(phi, aff, sem, Wt, E, ER, SC, phi, T, True)
        assert ds.shape == sem.shape and ds.dtype == sem.dtype


def test_cpu_shape_validation_and_empty():
    B, T, C, H, W = 1, 2, 4, 3, 3
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W)
    with pytest.raises(ValueError):
        torch.ops.gb300_ic2pm.proto_margin_fwd(
            sem.permute(0, 2, 3, 1).contiguous(), mf.reshape(B, H, W), mb.reshape(B, H, W),
            p1.reshape(B, T, H, W), u1.reshape(B, T, H, W), occ.reshape(B, T), 3, False, 0, False,
        )
    # B = 0
    e = torch.empty(0, 4, 3, 3)
    phi, aff = pm.ic2_fused_proto_margin(
        e, torch.empty(0, 1, 3, 3), torch.empty(0, 1, 3, 3), torch.empty(0, 2, 1, 3, 3), torch.empty(0, 2, 1, 3, 3),
        torch.empty(0, 2, 1, 1, 1), B=0, T=2, comp_dtype=torch.float32,
    )
    assert phi.shape == (0, 2, 3, 3, 4) and aff.shape == (0, 6, 3, 3)


def test_cpu_upstream_variant_detection_matches_live_source():
    import inspect

    from second_opt.vos.models import DecoderIterCorr2Pass

    src = inspect.getsource(DecoderIterCorr2Pass.forward)
    want = "b6a1e0c" if "[AMP-P1-3]" in src else "bb0530a"
    assert pm.ic2_upstream_variant() == want
    with pytest.raises(ValueError):
        pm.ic2_fused_proto_margin(*_inputs(1, 1, 4, 3, 3), B=1, T=1, comp_dtype=torch.float32, variant="nope")


def test_cpu_cold_variant_cache_fullgraph_compile():
    """#1432: `patch -> torch.compile(fullgraph=True) -> step 1` with a cold variant cache must not trace inspect."""
    B, T, H8, W8 = 2, 3, 6, 6
    torch.manual_seed(21)
    m_ref = _ic2_module()
    f4 = torch.randn(B * T, 32, 2 * H8, 2 * W8)
    prompt, _, _ = _masks(B, H8, W8, "box", "cpu", scale=8)
    occ = torch.randn(B * T)
    out_r, gf_r, _ = _run_module(m_ref, f4, prompt, occ, B, T)
    for direct in (False, True):
        pm._VARIANT_CACHE.clear()
        torch._dynamo.reset()
        if direct:
            sem, mf, mb, p1, u1, occ5 = _inputs(B, T, 8, H8, W8, seed=3)
            fn = torch.compile(
                lambda s: pm.ic2_fused_proto_margin(s, mf, mb, p1, u1, occ5, B=B, T=T, comp_dtype=torch.float32),
                backend="aot_eager", fullgraph=True,
            )
            s = sem.clone().requires_grad_(True)
            a, b = fn(s)
            (a.sum() + b.sum()).backward()
            ra, rb = pm.ic2_proto_margin_upstream_reference(sem, mf, mb, p1, u1, occ5, B=B, T=T, comp_dtype=torch.float32)
            torch.testing.assert_close(a, ra, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(b, rb, atol=2e-6, rtol=1e-5)
        else:
            m = copy.deepcopy(m_ref)
            pm.patch_ic2_fused_proto_margin(m)
            pm._VARIANT_CACHE.clear()  # even if the patch-time prime is lost, Dynamo must not trace inspect
            mc = torch.compile(m, backend="aot_eager", fullgraph=True)
            out_g, gf_g, _ = _run_module(mc, f4, prompt, occ, B, T)
            for x, y in zip(out_g, out_r):
                torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(gf_g, gf_r, atol=2e-5, rtol=2e-5)
    torch._dynamo.reset()


def test_cpu_determinism():
    B, T, C, H, W = 2, 3, 8, 6, 6
    sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W)
    outs = []
    for _ in range(2):
        s = sem.clone().requires_grad_(True)
        a, b = pm.ic2_fused_proto_margin(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.float32)
        (a.square().sum() + b.sum()).backward()
        outs.append((a.detach(), b.detach(), s.grad))
    for x, y in zip(*outs):
        assert torch.equal(x, y)


# -----------------------------------------------------------------------------
# CPU: live upstream module parity + patch composition with Gen 9 / wave-6
# -----------------------------------------------------------------------------


def _ic2_module(d4=32, c_corr=16, seed=0):
    from second_opt.vos.models import DecoderIterCorr2Pass

    torch.manual_seed(seed)
    m = DecoderIterCorr2Pass(d4=d4, c_corr=c_corr, radius=2, norm_type="gn", fast_v2=True)
    nn.init.normal_(m.iter_fb_s4[2].weight, std=0.05)
    return m


def _run_module(m, f4, prompt, occ, B, T, gseed=1):
    f = f4.clone().requires_grad_(True)
    m.zero_grad(set_to_none=True)
    y, l1, u1 = m(f, prompt, occ, B=B, T=T)
    g = torch.Generator(device="cpu").manual_seed(gseed)
    gy = torch.randn(y.shape, generator=g).to(y)
    ((y * gy).sum() + l1.float().square().mean() + u1.float().square().mean()).backward()
    grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    return (y.detach(), l1.detach(), u1.detach()), f.grad.clone(), grads


MODULE_CASES = [(2, 3, 8, 8, "box"), (1, 1, 8, 8, "box"), (2, 2, 6, 10, "rand"), (2, 3, 8, 8, "none"), (2, 3, 8, 8, "empty")]


@pytest.mark.parametrize("B,T,H8,W8,mode", MODULE_CASES)
def test_cpu_fp32_full_module_patched_matches_upstream(B, T, H8, W8, mode):
    m_ref = _ic2_module()
    m_got = copy.deepcopy(m_ref)
    rep = pm.patch_ic2_fused_proto_margin(m_got)
    assert rep.patched == 1
    torch.manual_seed(7)
    f4 = torch.randn(B * T, 32, 2 * H8, 2 * W8)
    prompt, _, _ = _masks(B, H8, W8, mode, "cpu", scale=8)
    occ = torch.randn(B * T)
    out_r, gf_r, gp_r = _run_module(m_ref, f4, prompt, occ, B, T)
    out_g, gf_g, gp_g = _run_module(m_got, f4, prompt, occ, B, T)
    for a, b in zip(out_g, out_r):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(gf_g, gf_r, atol=2e-5, rtol=2e-5)
    assert gp_g.keys() == gp_r.keys()
    for n in gp_r:
        tol = 1e-5 * float(gp_r[n].abs().max().clamp_min(1.0))
        torch.testing.assert_close(gp_g[n], gp_r[n], atol=tol, rtol=1e-5, msg=f"grad mismatch {n}")


def test_cpu_patch_composes_with_gen9_and_wave6_any_order():
    from gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 import patch_ic2_devos_fast_wave6
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
        patch_gen9_decoder_2tap_ic2_fast,
        unpatch_gen9_decoder_2tap_ic2_fast,
    )

    B, T, H8, W8 = 1, 2, 6, 6
    torch.manual_seed(3)
    f4 = torch.randn(B * T, 32, 2 * H8, 2 * W8)
    prompt, _, _ = _masks(B, H8, W8, "box", "cpu", scale=8)
    occ = torch.randn(B * T)
    m_ref = _ic2_module()
    out_r, _, _ = _run_module(m_ref, f4, prompt, occ, B, T)

    calls = []
    orig_fn = pm.ic2_fused_proto_margin

    def spy(*a, **k):
        calls.append(1)
        return orig_fn(*a, **k)

    pm.ic2_fused_proto_margin = spy
    try:
        for order in ("mine_first", "gen9_first", "wave6_first", "mine_then_wave6"):
            m = copy.deepcopy(m_ref)
            gen9_wrapped = False
            if order == "mine_first":
                assert pm.patch_ic2_fused_proto_margin(m).patched == 1
                patch_gen9_decoder_2tap_ic2_fast(m)
                # Gen 9 may skip Gen10/b6a1e0c-native IC2 modules entirely (feature-detected upstream).
                gen9_wrapped = "_orig_g9_ic2_forward" in m.__dict__
            elif order == "gen9_first":
                patch_gen9_decoder_2tap_ic2_fast(m)
                assert pm.patch_ic2_fused_proto_margin(m).patched == 1
            elif order == "wave6_first":
                patch_ic2_devos_fast_wave6(m)
                assert pm.patch_ic2_fused_proto_margin(m).patched == 1
            else:
                # #1381 [P2]: wave-6 applied after us routes fast_v2 to `type(self).forward` (bypass) ...
                assert pm.patch_ic2_fused_proto_margin(m).patched == 1
                patch_ic2_devos_fast_wave6(m)
                cur = m.__dict__.get("forward")
                wave6_wrapped = getattr(getattr(cur, "__func__", None), "__name__", "") == "_wave6_iter_corr_2pass_forward"
                calls.clear()
                out_b, _, _ = _run_module(m, f4, prompt, occ, B, T)
                # (wave-6 may skip Gen10/b6a1e0c-native IC2 modules entirely, in which case nothing is bypassed)
                assert calls == ([] if wave6_wrapped else [1])
                for a, b in zip(out_b, out_r):
                    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
                # ... and re-patching detects the bypassing wrapper and re-wraps outermost.
                assert pm.patch_ic2_fused_proto_margin(m).rewrapped == (1 if wave6_wrapped else 0)
            calls.clear()
            out_g, _, _ = _run_module(m, f4, prompt, occ, B, T)
            assert calls == [1], order
            for a, b in zip(out_g, out_r):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
            # idempotent
            assert pm.patch_ic2_fused_proto_margin(m).skipped_already_patched == 1
            # global kill-switch -> previous forward
            pm.set_ic2_fused_proto_margin_enabled(False)
            try:
                calls.clear()
                _run_module(m, f4, prompt, occ, B, T)
                assert calls == []
            finally:
                pm.set_ic2_fused_proto_margin_enabled(True)
            assert pm.unpatch_ic2_fused_proto_margin(m) == 1
            calls.clear()
            out_u, _, _ = _run_module(m, f4, prompt, occ, B, T)
            assert calls == []
            for a, b in zip(out_u, out_r):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
            if gen9_wrapped:
                # gen9 wrapped us -> unpatch disables in place; gen9 unpatch then restores upstream cleanly
                assert unpatch_gen9_decoder_2tap_ic2_fast(m) >= 1
                calls.clear()
                _run_module(m, f4, prompt, occ, B, T)
                assert calls == []
    finally:
        pm.ic2_fused_proto_margin = orig_fn


def test_cpu_patch_skips_non_fast_v2_and_ddp_wrapped():
    from second_opt.vos.models import DecoderIterCorr2Pass

    m_slow = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=2, fast_v2=False)
    rep = pm.patch_ic2_fused_proto_margin(m_slow)
    assert rep.patched == 0 and rep.skipped_not_fast_v2 == 1
    holder = nn.Module()
    holder.module = nn.Sequential(_ic2_module(), _ic2_module(seed=1))
    rep = pm.patch_ic2_fused_proto_margin(holder)
    assert rep.patched == 2
    assert pm.unpatch_ic2_fused_proto_margin(holder) == 2
    for sub in holder.module:
        assert "forward" not in sub.__dict__


# -----------------------------------------------------------------------------
# CPU: Triton kernels under TRITON_INTERPRET=1 (subprocess; env must precede `import triton`)
# -----------------------------------------------------------------------------


def _interp_main() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["IC2PM_INTERPRET"] = "1"
    sys.path.insert(0, REPO)
    import gb300_speedup_lab.loss_corr.ic2_fused_proto_margin_sm103 as m

    res = []
    for case in ADV_CASES[:9]:
        B, T, C, H, W, mode, occ_mode, p1_mode = case
        sem, mf, mb, p1, u1, occ = _inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, seed=13)
        base = (
            sem.permute(0, 2, 3, 1).contiguous(), mf.reshape(B, H, W), mb.reshape(B, H, W),
            p1.reshape(B, T, H, W), u1.reshape(B, T, H, W), occ.reshape(B, T),
        )
        for rms, out_dt, rnd in (
            (False, torch.float32, False), (False, torch.float64, False), (True, torch.bfloat16, True),
            (True, torch.bfloat16, False),
        ):
            a = tuple(x.to(torch.float64) for x in base) if out_dt == torch.float64 else base
            if rms:
                a = (a[0].to(out_dt),) + a[1:]
            ref = m._ic2pm_fwd_torch(*a, T, rms, out_dt, rnd)
            got = m._ic2pm_fwd_triton(*a, T, rms, out_dt, rnd)
            fwd_err = max((r.double() - g.double()).abs().max().item() for r, g in zip(ref, got))
            gphi = torch.randn(ref[0].shape, dtype=torch.float64).to(out_dt)
            gaff = torch.randn(ref[1].shape, dtype=torch.float64).to(out_dt)
            bwd_err = 0.0
            for dp, da in ((gphi, gaff), (None, gaff), (gphi, None)):
                rb = m._ic2pm_bwd_torch(dp, da, a[0], ref[5], ref[2], ref[3], ref[4], ref[0], T, rms)
                gb = m._ic2pm_bwd_triton(dp, da, a[0], got[5], got[2], got[3], got[4], got[0], T, rms)
                bwd_err = max(bwd_err, ((rb.double() - gb.double()).abs().max() / rb.double().abs().max().clamp_min(1e-12)).item())
            res.append({"case": list(case), "rms": rms, "rnd": rnd, "dt": str(out_dt), "fwd": fwd_err, "bwd_rel": bwd_err})
    print("IC2PM_INTERP_JSON " + json.dumps(res))


def test_cpu_triton_interpreter_kernels_match_torch_mirror():
    env = dict(os.environ, TRITON_INTERPRET="1", IC2PM_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--interp"], capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("IC2PM_INTERP_JSON ")]
    assert line, r.stdout[-2000:]
    res = json.loads(line[0].split(" ", 1)[1])
    assert len(res) == 36
    for e in res:
        if e["dt"] == "torch.float64":
            assert e["fwd"] < 1e-12 and e["bwd_rel"] < 1e-12, e
        elif e["dt"] == "torch.float32":
            assert e["fwd"] < 1e-5 and e["bwd_rel"] < 1e-5, e
        else:  # interpreter truncates bf16 casts (not RTNE) -> loose; RTNE parity is checked on GPU
            assert e["fwd"] < 6e-2 and e["bwd_rel"] < 6e-2, e


# -----------------------------------------------------------------------------
# Offline sm_103a spill / SMEM audit (compile-only; no GPU needed)
# -----------------------------------------------------------------------------


def _ptxas_path():
    import triton

    return os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")


def _audit_specs():
    import triton.language as tl

    m = pm
    specs = []
    for out_t, rms in (("*bf16", True), ("*fp16", True), ("*fp32", False)):
        sem_t = out_t
        for BC, BP in ((64, 64), (32, 64), (128, 32)):
            NW_TILE = pm._tile_warps(BC)
            specs.append((
                f"pool_fwd_{out_t[1:]}_c{BC}", m._ic2pm_pool_fwd_kernel,
                {"sem_ptr": sem_t, "phi_ptr": out_t, "w_ptr": "*fp32", "part_ptr": "*fp32",
                 "T": "i32", "P": "i32", "CHUNK": "i32", "NCH": "i32", "eps_rms": "fp32", "s_scale": "fp32"},
                {"C": BC, "RMS": rms, "ACC": tl.float32, "BP": BP, "BC": BC}, NW_TILE,
            ))
            specs.append((
                f"aff_fwd_{out_t[1:]}_c{BC}", m._ic2pm_aff_fwd_kernel,
                {"phi_ptr": out_t, "e_ptr": "*fp32", "sc_ptr": "*fp32", "aff_ptr": out_t, "T": "i32", "P": "i32"},
                {"C": BC, "RND": rms, "ACC": tl.float32, "BP": BP, "BC": BC}, NW_TILE,
            ))
            if rms:  # b6a1e0c: half phi, FP32 protos/sims
                specs.append((
                    f"aff_fwd_{out_t[1:]}_c{BC}_fp32protos", m._ic2pm_aff_fwd_kernel,
                    {"phi_ptr": out_t, "e_ptr": "*fp32", "sc_ptr": "*fp32", "aff_ptr": out_t, "T": "i32", "P": "i32"},
                    {"C": BC, "RND": False, "ACC": tl.float32, "BP": BP, "BC": BC}, NW_TILE,
                ))
            specs.append((
                f"gpool_bwd_{out_t[1:]}_c{BC}", m._ic2pm_gpool_bwd_kernel,
                {"phi_ptr": out_t, "daff_ptr": out_t, "sc_ptr": "*fp32", "gpart_ptr": "*fp32",
                 "T": "i32", "P": "i32", "CHUNK": "i32", "NCH": "i32"},
                {"C": BC, "ACC": tl.float32, "BP": BP, "BC": BC}, NW_TILE,
            ))
            for has_dphi, has_daff in ((True, True), (False, True), (True, False)):
                specs.append((
                    f"dsem_bwd_{out_t[1:]}_c{BC}_p{int(has_dphi)}a{int(has_daff)}", m._ic2pm_dsem_bwd_kernel,
                    {"sem_ptr": sem_t, "dphi_ptr": out_t, "daff_ptr": out_t, "w_ptr": "*fp32",
                     "e_ptr": "*fp32", "sc_ptr": "*fp32", "ds_ptr": "*fp32", "dsem_ptr": sem_t,
                     "T": "i32", "P": "i32", "CHUNK": "i32", "eps_rms": "fp32", "s_scale": "fp32"},
                    {"C": BC, "RMS": rms, "HAS_DPHI": has_dphi, "HAS_DAFF": has_daff,
                     "ACC": tl.float32, "BP": BP, "BC": BC}, NW_TILE,
                ))
            specs.append((
                f"finalize_fwd_{out_t[1:]}_c{BC}", m._ic2pm_finalize_fwd_kernel,
                {"part_ptr": "*fp32", "dpart_ptr": "*fp32", "e_ptr": "*fp32", "er_ptr": "*fp32", "sc_ptr": "*fp32",
                 "T": "i32", "NCH": "i32", "NBW": "i32"},
                {"RND": rms, "OUT_DT": {"*bf16": tl.bfloat16, "*fp16": tl.float16, "*fp32": tl.float32}[out_t],
                 "ACC": tl.float32, "RB": pm._FIN_RB, "BC": BC}, pm._FIN_NW,
            ))
            if rms:
                specs.append((
                    f"finalize_fwd_{out_t[1:]}_c{BC}_fp32protos", m._ic2pm_finalize_fwd_kernel,
                    {"part_ptr": "*fp32", "dpart_ptr": "*fp32", "e_ptr": "*fp32", "er_ptr": "*fp32", "sc_ptr": "*fp32",
                     "T": "i32", "NCH": "i32", "NBW": "i32"},
                    {"RND": False, "OUT_DT": {"*bf16": tl.bfloat16, "*fp16": tl.float16}[out_t],
                     "ACC": tl.float32, "RB": pm._FIN_RB, "BC": BC}, pm._FIN_NW,
                ))
        specs.append((
            f"weights_{out_t[1:]}", m._ic2pm_weights_kernel,
            {"mfg_ptr": "*fp32", "mbg_ptr": "*fp32", "p1_ptr": "*fp32", "u1_ptr": "*fp32", "occ_ptr": "*fp32",
             "w_ptr": "*fp32", "dpart_ptr": "*fp32", "T": "i32", "H": "i32", "W": "i32", "NBW": "i32"},
            {"ROUND": rms, "W_DT": {"*bf16": tl.bfloat16, "*fp16": tl.float16, "*fp32": tl.float32}[out_t],
             "ACC": tl.float32, "BLOCK": pm._W_BLOCK}, 4,
        ))
    for BC in (32, 64, 128):
        for has_g in (True, False):
            specs.append((
                f"finalize_bwd_c{BC}_g{int(has_g)}", m._ic2pm_finalize_bwd_kernel,
                {"gpart_ptr": "*fp32", "er_ptr": "*fp32", "sc_ptr": "*fp32", "ds_ptr": "*fp32", "NROWS": "i32"},
                {"HAS_G": has_g, "ACC": tl.float32, "RB": pm._FIN_RB, "BC": BC}, pm._FIN_NW,
            ))
    # Mirror runtime JIT specialization: torch pointers are 16B-aligned; ints get `tt.divisibility=16` when the
    # runtime value is (e.g. 64x64 grids). Audit both the div-16 and the non-divisible (odd H8/W8) variants.
    out = []
    div_ints = {"H", "W", "P", "CHUNK", "NCH", "NROWS", "NBW"}
    for name, fn, sig, cexpr, nw in specs:
        for tag, ints in (("d16", div_ints), ("nod", set())):
            attrs = {}
            for k, ty in sig.items():
                idx = fn.arg_names.index(k)
                if ty.startswith("*") or (k in ints and ty == "i32"):
                    attrs[(idx,)] = [["tt.divisibility", 16]]
            out.append((f"{name}_{tag}", fn, sig, cexpr, nw, attrs))
    return out


@pytest.mark.skipif(not pm._HAS_TRITON if __name__ != "__main__" else True, reason="triton required")
def test_offline_sm103a_zero_spills_and_smem():
    import tempfile

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = _ptxas_path()
    if not os.path.isfile(ptxas):
        pytest.skip(f"missing {ptxas}")
    target = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")
    reg_re = re.compile(r"Used (\d+) registers")
    report = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as td:
        for name, fn, sig, cexpr, nw, attrs in _audit_specs():
            ck = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=cexpr, attrs=attrs), target=target, options={"num_warps": nw}
            )
            smem = int(ck.metadata.shared)
            assert smem <= 99 * 1024, (name, smem)
            ptx_path = os.path.join(td, f"{name}.ptx")
            with open(ptx_path, "w") as f:
                f.write(ck.asm["ptx"])
            r = subprocess.run(
                [ptxas, "--gpu-name=sm_103a", "-v", "--regAllocOptLevel=2", ptx_path, "-o", os.devnull],
                capture_output=True, text=True, timeout=120,
            )
            assert r.returncode == 0, (name, r.stderr)
            msp = spill_re.search(r.stderr)
            assert msp is not None, (name, r.stderr)
            st, ld = int(msp.group(1)), int(msp.group(2))
            mreg = reg_re.search(r.stderr)
            report[name] = {"spill_st": st, "spill_ld": ld, "regs": int(mreg.group(1)) if mreg else -1, "smem": smem}
            assert st == 0 and ld == 0, (name, st, ld)
    out = os.environ.get("IC2PM_SPILL_REPORT")
    if out:
        with open(out, "w") as f:
            json.dump(report, f, indent=1)
    assert len(report) == len(_audit_specs())


# -----------------------------------------------------------------------------
# GPU
# -----------------------------------------------------------------------------


def _gpu_inputs(B, T, C, H, W, mode="rand", seed=0, **kw):
    return _inputs(B, T, C, H, W, mode=mode, device="cuda", seed=seed, **kw)


@NEED_CUDA
@pytest.mark.parametrize("B,T,C,H,W", [(4, 8, 64, 64, 64), (2, 1, 64, 64, 64), (2, 3, 64, 40, 72), (1, 4, 32, 17, 23)])
@pytest.mark.parametrize("half", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("variant", ["bb0530a", "b6a1e0c"])
def test_gpu_half_fwd_parity_vs_upstream(B, T, C, H, W, half, variant):
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W)
    sem = sem.to(half).to(memory_format=torch.channels_last)
    with _tf32_off(), torch.amp.autocast("cuda", dtype=half):
        r_phi, r_aff = pm.ic2_proto_margin_upstream_reference(
            sem, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=half, variant=variant
        )
        f_phi, f_aff = pm.ic2_fused_proto_margin(sem, mf, mb, p1, u1, occ, B=B, T=T, variant=variant)
    assert f_phi.dtype == half and f_aff.dtype == half and f_phi.shape == r_phi.shape and f_aff.shape == r_aff.shape
    phi_mis = (f_phi != r_phi).float().mean().item()
    assert phi_mis < 1e-3, phi_mis  # ATen rms_norm vs Triton rsqrt: rare 1-ulp ties only
    torch.testing.assert_close(f_phi.float(), r_phi.float(), atol=8e-3, rtol=0)
    # `proto_aff_6` differs from cuBLAS only by accumulation-order noise: <= 1 output half-ulp (|aff| <= 2 -> 2^-7),
    # no material bias, and mean error far below 1 ulp (a single prototype component landing on the other side of a
    # half rounding boundary shifts many sims by 1 ulp on tiny grids; FP16 flips more often but at 8x smaller size).
    d = (f_aff.float() - r_aff.float())
    ulp = torch.finfo(half).eps * 2.0
    assert d.abs().max().item() <= ulp + 1e-7, d.abs().max().item()
    assert d.abs().mean().item() < 1e-3, d.abs().mean().item()
    assert abs(d.mean().item()) < 2e-4, d.mean().item()


@NEED_CUDA
@pytest.mark.parametrize("case", ADV_CASES)
def test_gpu_fp32_fwd_bwd_parity_vs_upstream(case):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, seed=4)
    gphi = torch.randn(B, T, H, W, C, device="cuda")
    gaff = torch.randn(B * T, 6, H, W, device="cuda")
    outs = []
    with _tf32_off():
        for fn in (pm.ic2_proto_margin_upstream_reference, pm.ic2_fused_proto_margin):
            s = sem.clone().requires_grad_(True)
            a, b = fn(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.float32)
            ((a * gphi).sum() + (b * gaff).sum()).backward()
            outs.append((a.detach(), b.detach(), s.grad))
    torch.testing.assert_close(outs[1][0], outs[0][0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(outs[1][1], outs[0][1], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(outs[1][2], outs[0][2], atol=2e-5, rtol=2e-5)


@NEED_CUDA
@pytest.mark.parametrize("case", [ADV_CASES[i] for i in (0, 1, 2, 4, 5, 7)])
def test_gpu_fp64_gradcheck_triton(case):
    B, T, C, H, W, mode, occ_mode, p1_mode = case
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W, mode=mode, occ_mode=occ_mode, p1_mode=p1_mode, seed=6)
    d = torch.float64
    mf, mb, p1, u1, occ = (t.to(d) for t in (mf, mb, p1, u1, occ))
    s = sem.to(d).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: pm.ic2_fused_proto_margin(x, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=d), (s,), eps=1e-6, atol=1e-5, rtol=1e-4
    )


@NEED_CUDA
@pytest.mark.parametrize("B,T", [(4, 8), (2, 1)])
@pytest.mark.parametrize("variant", ["bb0530a", "b6a1e0c"])
def test_gpu_bf16_bwd_parity_vs_upstream_autograd(B, T, variant):
    C, H, W = 64, 64, 64
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W, seed=8)
    sem = sem.bfloat16().to(memory_format=torch.channels_last)
    gphi = torch.randn(B, T, H, W, C, device="cuda").bfloat16()
    gaff = torch.randn(B * T, 6, H, W, device="cuda").bfloat16()
    grads = []
    for fn in (pm.ic2_proto_margin_upstream_reference, pm.ic2_fused_proto_margin):
        s = sem.clone().requires_grad_(True)
        with _tf32_off(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a, b = fn(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.bfloat16, variant=variant)
        ((a.float() * gphi.float()).sum() + (b.float() * gaff.float()).sum()).backward()
        grads.append(s.grad.float())
    rel_fused_vs_up = ((grads[1] - grads[0]).norm() / grads[0].norm()).item()
    assert rel_fused_vs_up < 2e-2, rel_fused_vs_up
    torch.testing.assert_close(grads[1], grads[0], atol=2e-2, rtol=5e-2)


@NEED_CUDA
def test_gpu_b6_fp32_protos_tf32_on_fused_not_less_accurate():
    """b6a1e0c runs the FP32 proto `bmm`s in TF32 under `allow_tf32=True`; the fused path stays exact FP32."""
    B, T, C, H, W = 4, 8, 64, 64, 64
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W, seed=12)
    sem = sem.bfloat16().to(memory_format=torch.channels_last)
    kw = dict(B=B, T=T, comp_dtype=torch.bfloat16, variant="b6a1e0c")
    with _tf32_off(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exact_phi, exact_aff = pm.ic2_proto_margin_upstream_reference(sem, mf, mb, p1, u1, occ, **kw)
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tf_phi, tf_aff = pm.ic2_proto_margin_upstream_reference(sem, mf, mb, p1, u1, occ, **kw)
            f_phi, f_aff = pm.ic2_fused_proto_margin(sem, mf, mb, p1, u1, occ, **kw)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    e_fused = (f_aff.float() - exact_aff.float()).abs().mean().item()
    e_tf32 = (tf_aff.float() - exact_aff.float()).abs().mean().item()
    assert e_fused <= e_tf32 + 1e-6, (e_fused, e_tf32)
    assert (f_phi != exact_phi).float().mean().item() < 1e-3


@NEED_CUDA
def test_gpu_determinism_and_no_extra_outputs_alias():
    B, T, C, H, W = 4, 8, 64, 64, 64
    sem, mf, mb, p1, u1, occ = _gpu_inputs(B, T, C, H, W, seed=10)
    sem = sem.bfloat16()
    res = []
    for _ in range(2):
        s = sem.clone().requires_grad_(True)
        a, b = pm.ic2_fused_proto_margin(s, mf, mb, p1, u1, occ, B=B, T=T, comp_dtype=torch.bfloat16)
        (a.float().square().sum() + b.float().sum()).backward()
        res.append((a.detach().clone(), b.detach().clone(), s.grad.clone()))
        assert a.data_ptr() != s.data_ptr()
    for x, y in zip(*res):
        assert torch.equal(x, y)


@NEED_CUDA
@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("T,mode", [(4, "rand"), (1, "none"), (3, "empty")])
def test_gpu_full_module_patched_vs_upstream_bf16_and_fp32(use_compile, T, mode):
    from second_opt.vos.models import DecoderIterCorr2Pass

    torch.manual_seed(900 + T)
    B, H4, W4 = 2, 32, 48
    m_ref = DecoderIterCorr2Pass(d4=128, c_corr=64, radius=2, fast_v2=True).cuda().to(memory_format=torch.channels_last)
    nn.init.normal_(m_ref.iter_fb_s4[2].weight, std=0.05)
    m_got = copy.deepcopy(m_ref)
    assert pm.patch_ic2_fused_proto_margin(m_got).patched == 1
    prompt, _, _ = _masks(B, H4 // 2, W4 // 2, mode, "cuda", scale=8)
    occ = torch.randn(B * T, device="cuda")

    if not use_compile:
        f4_32 = torch.randn(B * T, 128, H4, W4, device="cuda").to(memory_format=torch.channels_last)
        with _tf32_off():
            out_r, gf_r, gp_r = _run_module(m_ref, f4_32, prompt, occ, B, T)
            out_g, gf_g, gp_g = _run_module(m_got, f4_32, prompt, occ, B, T)
        for a, b in zip(out_g, out_r):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(gf_g, gf_r, atol=5e-4, rtol=5e-4)
        for n in gp_r:
            torch.testing.assert_close(gp_g[n], gp_r[n], atol=5e-4, rtol=5e-4, msg=f"FP32 grad {n}")

    f4 = torch.randn(B * T, 128, H4, W4, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    fn_got = torch.compile(m_got, fullgraph=True) if use_compile else m_got
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_r, gf_r, gp_r = _run_module(m_ref, f4, prompt, occ, B, T)
        f = f4.clone().requires_grad_(True)
        m_got.zero_grad(set_to_none=True)
        y, l1, u1 = fn_got(f, prompt, occ, B=B, T=T)
        g = torch.Generator(device="cpu").manual_seed(1)
        gy = torch.randn(y.shape, generator=g).to(y)
        ((y * gy).sum() + l1.square().mean() + u1.square().mean()).backward()
    torch.testing.assert_close(y.float(), out_r[0].float(), atol=8e-2, rtol=5e-2)
    torch.testing.assert_close(l1.float(), out_r[1].float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(u1.float(), out_r[2].float(), atol=5e-2, rtol=4e-2)
    torch.testing.assert_close(f.grad.float(), gf_r.float(), atol=2e-2, rtol=5e-2)
    for n, p in m_got.named_parameters():
        if n not in gp_r:
            continue
        assert p.grad is not None and p.grad.stride() == p.stride(), n
        denom = gp_r[n].float().abs().clamp_min(1e-2)
        rel = ((p.grad.float() - gp_r[n].float()).abs() / denom).median().item()
        assert rel < 5e-2, (n, rel)


if __name__ == "__main__":
    if "--interp" in sys.argv:
        sys.path.insert(0, REPO)
        _interp_main()
