#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite for Wave G29 (`g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py`)."""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import socket
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any
import weakref

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
if importlib.util.find_spec("gb300_speedup_lab") is None and str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))
if importlib.util.find_spec("second_opt") is None and str(_REPO / "b300_400m_scratch" / "src") not in sys.path:
    sys.path.append(str(_REPO / "b300_400m_scratch" / "src"))

from gb300_speedup_lab.walnut_h4k4_lab import (
    g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af, bf).item() / (na * nb))


def _is_sm103_gpu_available() -> bool:
    if not torch.cuda.is_available():
        return False
    return tuple(int(x) for x in torch.cuda.get_device_capability(0)) == (10, 3)


requires_sm103 = pytest.mark.skipif(
    not _is_sm103_gpu_available(),
    reason="Requires NVIDIA GB300 (sm_103) GPU",
)


# =============================================================================
# Part 1: Pure-CPU Contract, Parity, Lifecycle, Multi-GA, & Strict Causality Gates
# =============================================================================


def test_hyena_caller_in_scope_teacher_precedence(monkeypatch):
    monkeypatch.setattr(g29, "_HYENA_GLOBAL_REFS", [1])
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", None, raising=False)
    assert g29._hyena_caller_in_scope()
    g29._TLS.active_g29_teacher_v2 = SimpleNamespace(enable_hyena_tc_fft_eval=False)
    assert not g29._hyena_caller_in_scope()


def test_cpu_api_contract_and_files_sha256() -> None:
    shas = g29.files_sha256()
    for rel in g29.OWN_FILES:
        assert rel in shas, f"Missing {rel} in files_sha256()"
        assert len(shas[rel]) == 64

    g29.reset_g29_stats()
    st0 = g29.get_g29_stats()
    assert all(v == 0 for v in st0.values())

    for n_fft in (64, 128):
        mats = g29.dft_mats_f64(n_fft)
        hw = n_fft // 2
        b1 = mats["b1"]
        assert b1.shape == (n_fft, n_fft)
        c = b1[:hw]
        si = b1[hw:]
        gram = c @ c.t() + si @ si.t()
        assert float((gram - torch.eye(hw, dtype=torch.float64)).abs().max().item()) < 1e-13

    with pytest.raises(ValueError):
        g29.dft_mats_f64(96)


def test_cpu_tc_fft_n64_n128_g8_g16_and_special_tensors() -> None:
    torch.manual_seed(17)
    for n_fft, hw in ((64, 32), (128, 64)):
        for gs in (8, 16):
            ck = 2
            c = ck * gs
            kh, kw = 2 * hw - 1, 2 * hw - 1
            crop_h, crop_w = hw - 1, hw - 1

            x = torch.randn((2, 2, c, hw, hw), dtype=torch.float32, requires_grad=True)
            kern = torch.randn((1, ck, kh, kw), dtype=torch.float32, requires_grad=True)
            sc = torch.randn((c,), dtype=torch.float32, requires_grad=True)
            dy = torch.randn_like(x)

            y = g29.g29_hyena_tc_conv(x, kern, sc, crop_h, crop_w, n_fft)
            y.backward(dy)
            assert x.grad is not None and kern.grad is not None and sc.grad is not None

            # Exact FP64 FFT2 reference
            x64 = x.detach().double().requires_grad_(True)
            k64 = kern.detach().double().requires_grad_(True)
            sc64 = sc.detach().double().requires_grad_(True)
            uh = (torch.arange(kh) - crop_h) % n_fft
            uw = (torch.arange(kw) - crop_w) % n_fft
            kc = torch.zeros((ck, n_fft, n_fft), dtype=torch.float64)
            kc[:, uh[:, None], uw[None, :]] = k64[0]
            kf = torch.fft.fft2(kc).repeat_interleave(gs, dim=0)
            xp = torch.zeros((2, 2, c, n_fft, n_fft), dtype=torch.float64)
            xp[:, :, :, :hw, :hw] = x64
            y_ref = torch.fft.ifft2(torch.fft.fft2(xp) * kf[None, None]).real[:, :, :, :hw, :hw]
            y_ref = y_ref + x64 * sc64.view(1, 1, c, 1, 1)
            y_ref.backward(dy.double())

            assert _cos(y, y_ref.float()) > 0.99999
            assert _cos(x.grad, x64.grad.float()) > 0.99999
            assert _cos(kern.grad, k64.grad.float()) > 0.99995
            assert _cos(sc.grad, sc64.grad.float()) > 0.99999

            # Empty shortcut + non-contiguous + `nn.Parameter(ZeroTensor)` & `nn.Parameter(_neg_view)`
            sc_emp = torch.empty((0,), dtype=torch.float32)
            x_nc = x.detach().transpose(0, 1)
            p_zt = nn.Parameter(torch._efficientzerotensor((1, ck, kh, kw), dtype=torch.float32), requires_grad=False)
            y_z = g29.g29_hyena_tc_conv(x_nc, p_zt, sc_emp, crop_h, crop_w, n_fft)
            assert float(y_z.abs().max().item()) == 0.0

            p_neg = nn.Parameter(torch._neg_view(kern.detach().clone()), requires_grad=False)
            y_pos = g29.g29_hyena_tc_conv(x.detach(), kern.detach(), sc_emp, crop_h, crop_w, n_fft)
            y_neg = g29.g29_hyena_tc_conv(x.detach(), p_neg, sc_emp, crop_h, crop_w, n_fft)
            assert float((y_pos + y_neg).abs().max().item()) < 1e-4

            # Empty batch B=0
            x_b0 = torch.empty((0, 2, c, hw, hw), dtype=torch.float32)
            y_b0 = g29.g29_hyena_tc_conv(x_b0, kern.detach(), sc_emp, crop_h, crop_w, n_fft)
            assert y_b0.shape == x_b0.shape


def test_cpu_fft_dk_training_specializations(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise the real launcher with metadata-only tensors and inspect the
    # scalar arguments that control Triton's divisibility specializations.
    calls = set()

    class Kernel:
        def __getitem__(self, grid):
            def launch(x, dy, acc, b1, ct, sit, c, gs, ck, bt, bts, **kwargs):
                assert grid[2] == 4 and x.shape == dy.shape
                calls.add((acc.size(-1), x.dtype, gs, bt, bts))
            return launch

    monkeypatch.setattr(g29, "_can_run_tc_fft_triton", lambda *args: True)
    monkeypatch.setattr(g29, "get_dft_mats", lambda *args: dict.fromkeys(("b1", "ct", "sit")))
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    for n in (64, 128):
        monkeypatch.setattr(g29, f"_g29_tc_dk_n{n}_kernel", Kernel(), raising=False)
    g29._exercise_tc_dk_training_shapes(torch.device("meta"))
    assert calls == {
        (n, dt, gs, bt, bts) for n in (64, 128) for dt in (torch.bfloat16, torch.float16)
        for gs in (8, 16) for bt, bts in ((32, 8), (64, 16))
    }


def test_cpu_staircase_fp8_ops_and_odd_grid_reconcile() -> None:
    torch.manual_seed(29)
    # 1. Odd-grid `25x25` ceil-div vs floor-div reconciliation (`R=4, T=3, HW=625`: `floor=12 -> 144` vs `ceil=13 -> 169`)
    desc_bad = g29.make_g29_staircase_mask(3, 625, kv_hw=144, n_prefix_tokens=4)
    l_q = 4 + 3 * 625
    l_kv_true = 4 + 625 + 2 * 169
    rec = g29.reconcile_staircase_desc(desc_bad, L_q=l_q, L_kv=l_kv_true)
    assert rec is not None and rec.khw == 169 and rec.T == 3 and rec.HW == 625 and rec.R == 4

    # 2. CPU custom_op fwd+bwd parity & ZeroTensor / _neg_view handling
    B, H, T, HW, khw, R, D = 2, 2, 3, 16, 4, 4, 128
    Lq = R + T * HW
    Lkv = R + HW + (T - 1) * khw
    q = torch.randn((B, H, Lq, D), dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((B, H, Lkv, D), dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((B, H, Lkv, D), dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn((B, H, Lq, D), dtype=torch.bfloat16)

    out = g29.g29_staircase_fp8_attn_fwd_op(q, k, v, T, HW, khw, R)[0]
    out.backward(do)
    assert q.grad is not None and k.grad is not None and v.grad is not None

    m_d = g29.dense_staircase_mask(T, HW, khw, R, "cpu")
    q_r = q.detach().float().requires_grad_(True)
    k_r = k.detach().float().requires_grad_(True)
    v_r = v.detach().float().requires_grad_(True)
    o_r = F.scaled_dot_product_attention(q_r, k_r, v_r, attn_mask=m_d)
    o_r.backward(do.float())

    assert _cos(out.float(), o_r) > 0.998
    assert _cos(q.grad.float(), q_r.grad) > 0.997
    assert _cos(k.grad.float(), k_r.grad) > 0.997
    assert _cos(v.grad.float(), v_r.grad) > 0.998

    # FP16 autograd rejection
    q16 = torch.randn((1, 1, Lq, D), dtype=torch.float16, requires_grad=True)
    k16 = torch.randn((1, 1, Lkv, D), dtype=torch.float16)
    v16 = torch.randn((1, 1, Lkv, D), dtype=torch.float16)
    with pytest.raises(ValueError, match="FP16"):
        _ = g29.g29_staircase_fp8_attn_fwd_op(q16, k16, v16, T, HW, khw, R)[0]

    # ZeroTensor & _neg_view parameters
    v_zt = nn.Parameter(torch._efficientzerotensor((B, H, Lkv, D), dtype=torch.bfloat16), requires_grad=False)
    o_zt = g29.g29_staircase_fp8_attn_fwd_op(q.detach(), k.detach(), v_zt, T, HW, khw, R)[0]
    assert float(o_zt.float().abs().max().item()) == 0.0

    v_neg = nn.Parameter(torch._neg_view(v.detach().clone()), requires_grad=False)
    o_neg = g29.g29_staircase_fp8_attn_fwd_op(q.detach(), k.detach(), v_neg, T, HW, khw, R)[0]
    assert _cos(o_neg.float(), -out.detach().float()) > 0.9999

    # Causal FlashAttention3D with `asym_kv_topk_k > 0` + `salience_map` rejection
    from second_opt.vos.models import VOSHybridBlock

    blk = VOSHybridBlock(
        d_model=256,
        d_ff=512,
        kind="A",
        l_cache=(2, 4, 4),
        film_mode="none",
        causal_temporal=True,
        asym_kv_pool=True,
        asym_kv_min_hw=2,
        asym_kv_topk_k=4,
    )
    with g29.install_g29_student(blk, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
        x_5d = torch.randn((1, 2, 4, 4, 256))
        sal = torch.randn((1, 2, 16))
        with pytest.raises(ValueError, match="asym_kv_topk_k"):
            _ = blk(x_5d, salience_map=sal)


def test_cpu_student_lifecycle_buried_copy_pickle_and_gc_drain() -> None:
    from second_opt.vos import hyena_nd as hnd
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.models import VOSHybridBlock

    class _MiniStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blk = VOSHybridBlock(
                d_model=256,
                d_ff=512,
                kind="A",
                l_cache=(2, 4, 4),
                film_mode="none",
                causal_temporal=True,
            )
            self.qm_refiner = nn.Linear(16, 16)

    m = _MiniStudent()
    orig_hnd_elig = hnd.nvsubq_fft2d_eligible
    orig_run_sdpa = FlashAttention3D.__dict__["_run_sdpa"]

    h1 = g29.install_g29_student(m)
    assert h1.active

    # `#3249 [P1] #1`: Constructing a new `VOSHybridBlock(asym_kv_topk_k > 0)` WHILE G29 is installed
    # MUST preserve `inspect.signature(self.mixer.forward)` (`_fa_accepts_salience == True`)!
    import inspect as _inspect

    blk_sal = VOSHybridBlock(
        d_model=256,
        d_ff=512,
        kind="A",
        l_cache=(2, 4, 4),
        film_mode="none",
        causal_temporal=False,
        asym_kv_pool=True,
        asym_kv_min_hw=2,
        asym_kv_topk_k=2,
    )
    assert "salience_map" in _inspect.signature(blk_sal.mixer.forward).parameters
    assert bool(getattr(blk_sal, "_fa_accepts_salience", True)) is True

    # `#3249 [P1] #2`: Registering a `forward_pre_hook` on `m.blk.mixer` post-install MUST receive a dense `torch.Tensor` mask!
    assert isinstance(m.blk._get_block_causal_mask(2, 16), g29.G29StaircaseMask)
    ph = m.blk.mixer.register_forward_pre_hook(lambda _mod, _inp: None)
    try:
        m_hooked = m.blk._get_block_causal_mask(2, 16)
        assert isinstance(m_hooked, torch.Tensor)
    finally:
        ph.remove()
    assert isinstance(m.blk._get_block_causal_mask(2, 16), g29.G29StaircaseMask)

    # Inert shallow copy, deep copy, and pickle round-trip MUST NOT uninstall live `h1`!
    h_copy = copy.copy(h1)
    h_deep = copy.deepcopy(h1)
    h_pick = pickle.loads(pickle.dumps(h1))
    assert not h_copy.active and not h_deep.active and not h_pick.active
    h_copy.uninstall()
    h_deep.uninstall()
    h_pick.uninstall()
    assert h1.active

    # Bury `hnd.nvsubq_fft2d_eligible` under a foreign wrapper, uninstall `h1`, verify inactive bypass & clean resurface!
    g29_shim_ref = hnd.nvsubq_fft2d_eligible

    def _foreign_elig(*a: Any, **kw: Any) -> Any:
        return g29_shim_ref(*a, **kw)

    hnd.nvsubq_fft2d_eligible = _foreign_elig  # type: ignore[assignment]
    h1.uninstall()
    assert not h1.active
    assert hnd.nvsubq_fft2d_eligible is _foreign_elig
    assert g29._HYENA_SHIM_REFS[0] == 0

    # Reinstall while buried -> reactivates; then foreign unwraps -> uninstall restores true original!
    h2 = g29.install_g29_student(m)
    assert h2.active and g29._HYENA_SHIM_REFS[0] == 1
    hnd.nvsubq_fft2d_eligible = g29_shim_ref  # type: ignore[assignment]
    h2.uninstall()
    assert hnd.nvsubq_fft2d_eligible is orig_hnd_elig
    assert FlashAttention3D.__dict__["_run_sdpa"] is orig_run_sdpa
    assert "_get_block_causal_mask" not in m.blk.__dict__

    # Verify zero strong-ref leak & automatic lock-free GC drain when installed student is garbage-collected!
    m_ephemeral = _MiniStudent()
    m_wref = weakref.ref(m_ephemeral)
    _h_eph = g29.install_g29_student(m_ephemeral)
    assert g29._HYENA_SHIM_REFS[0] == 1
    del _h_eph, m_ephemeral
    gc.collect()
    assert m_wref() is None, "install_g29_student leaked a strong reference to model!"
    drained = g29.drain_g29_gc()
    assert drained == 1
    assert g29._HYENA_SHIM_REFS[0] == 0
    assert FlashAttention3D.__dict__["_run_sdpa"] is orig_run_sdpa


def test_cpu_qm_multiga_grad_controller_and_zero_grad_abort() -> None:
    torch.manual_seed(41)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enforce_no_alive_qm_grad = False
            self.trunk = nn.Linear(8, 8)
            self.qm_refiner = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.enforce_no_alive_qm_grad and torch.is_grad_enabled():
                alive = [p for p in self.qm_refiner.parameters() if p.grad is not None]
                if alive:
                    raise RuntimeError("QM refiner .grad alive at model entry (mimics _g3_qm_forward)!")
            return self.qm_refiner(self.trunk(x))

    class _OuterStudentUnit(nn.Module):
        def __init__(self, student: _ToyModel) -> None:
            super().__init__()
            self.student = student

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.student(x)

    m_ref = _OuterStudentUnit(_ToyModel())
    m_cg = copy.deepcopy(m_ref)
    m_cg.student.enforce_no_alive_qm_grad = True
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
    opt_cg = torch.optim.AdamW(m_cg.parameters(), lr=1e-3)

    xs = [torch.randn((3, 8)) for _ in range(3)]
    ys = [torch.randn((3, 4)) for _ in range(3)]

    with g29.install_g29_student(
        m_cg,
        optimizer=opt_cg,
        enable_hyena_tc_fft_btchw=False,
        enable_strict_causal_guard=False,
    ):
        # Simulate CUDAGraph pool `.grad` buffer reuse on `qm_refiner` across 3 microbatches
        pool_bufs = {id(p): torch.zeros_like(p) for p in m_cg.student.qm_refiner.parameters()}

        # Test aborted step + `zero_grad()` clears stashed grads cleanly
        loss_abort = F.mse_loss(m_cg(xs[0]), ys[0])
        loss_abort.backward()
        _ = m_cg(xs[1])  # triggers stash of microbatch 0 BEFORE `_ToyModel.forward` checks `.grad`!
        opt_cg.zero_grad()

        opt_ref.zero_grad()
        for mb in range(3):
            (F.mse_loss(m_ref(xs[mb]), ys[mb]) / 3.0).backward()

            out_mb = m_cg(xs[mb])
            grads = torch.autograd.grad(
                F.mse_loss(out_mb, ys[mb]) / 3.0,
                list(m_cg.parameters()),
            )
            qm_set = {id(p) for p in m_cg.student.qm_refiner.parameters()}
            for p, g in zip(m_cg.parameters(), grads):
                if id(p) in qm_set:
                    # Overwrite fixed pool buffer in-place (exact CUDAGraph pool overwrite hazard!)
                    buf = pool_bufs[id(p)]
                    buf.copy_(g)
                    p.grad = buf
                else:
                    p.grad = g.clone() if p.grad is None else (p.grad + g)

        opt_ref.step()
        opt_cg.step()

        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
            assert n1 == n2
            assert float((p1 - p2).abs().max().item()) < 1e-6, f"Multi-GA mismatch on {n1}"


def test_cpu_strict_causality_zero_future_leakage() -> None:
    """Verify `0.0` future-frame leakage across causal `GDN2` (`R=8, T=4`), `FastIC2` (+ `G25-B1`), & `MFBank`."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.models import DecoderIterCorr2Pass, SelfBootstrappedMultiFrameBank

    torch.manual_seed(73)
    B, T, t_cut = 2, 4, 1

    # 1. Causal `FrameChunkGatedDeltaNet2` (`R=8, T=4`, both `use_m3=False` and `use_m3=True`, plus `return_state=True`)
    for use_m3 in (False, True):
        gdn = FrameChunkGatedDeltaNet2(
            d_model=128,
            n_heads=2,
            head_dim=64,
            bidirectional=False,
            use_m3=use_m3,
            backend="pytorch",
        ).eval()
        R, H_sp, W_sp = 8, 4, 4
        N_sp = H_sp * W_sp
        base_x = torch.randn((B, R + T * N_sp, 128))
        fut_x = base_x.clone()
        fut_x[:, R + (t_cut + 1) * N_sp :] = torch.randn_like(fut_x[:, R + (t_cut + 1) * N_sp :]) * 5.0

        with g29.install_g29_student(gdn, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            xa = base_x.clone().requires_grad_(True)
            xb = fut_x.clone().requires_grad_(True)
            with pytest.raises(ValueError, match="initial_state"):
                gdn(xa, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, init_state=torch.randn(B, 1, 64, 64))
            ya, s_fin_a = gdn(xa, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, return_state=True)
            yb, s_fin_b = gdn(xb, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, return_state=True)

            valid_end = R + (t_cut + 1) * N_sp
            assert float((ya[:, :valid_end] - yb[:, :valid_end]).abs().max().item()) == 0.0
            # `return_state=True` must STILL reflect full-clip final state (differing when future frames differ!)
            assert float((s_fin_a - s_fin_b).abs().max().item()) > 1e-4

            ya[:, :valid_end].sum().backward()
            assert xa.grad is not None
            assert float(xa.grad[:, valid_end:].abs().max().item()) == 0.0

    # 2. Causal `DecoderIterCorr2Pass` (`fast_v2=True` & `fast_v2=False`, including pre-installed instance `forward`!)
    for fast_v2 in (True, False):
        ic2 = DecoderIterCorr2Pass(d4=64, c_corr=32, radius=1, fast_v2=fast_v2).eval()
        # Make final zero-init conv non-zero so pass-2 dynamic prototypes actively drive `f4_2`!
        for m_sub in ic2.iter_fb_s4.modules():
            if isinstance(m_sub, nn.Conv2d):
                nn.init.normal_(m_sub.weight, std=0.15)
        ic2.set_pass2_gate(1.0)

        if fast_v2:
            # Simulate `G25-B1` pre-attaching a bound method on `ic2.__dict__["forward"]`
            orig_cls_fwd = DecoderIterCorr2Pass.forward
            ic2.__dict__["forward"] = orig_cls_fwd.__get__(ic2, DecoderIterCorr2Pass)

        H4, W4 = 16, 16
        f4_base = torch.randn((B, T, 64, H4, W4))
        f4_fut = f4_base.clone()
        f4_fut[:, t_cut + 1 :] = torch.randn_like(f4_fut[:, t_cut + 1 :]) * 6.0
        pm = (torch.rand((B, 1, H4 * 4, W4 * 4)) > 0.5).float()
        occ_base = torch.randn((B, T, 1))
        occ_fut = occ_base.clone()
        occ_fut[:, t_cut + 1 :] = torch.randn_like(occ_fut[:, t_cut + 1 :]) * 4.0

        with g29.install_g29_student(ic2, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            fa = f4_base.clone().requires_grad_(True)
            fb = f4_fut.clone().requires_grad_(True)
            out_a, m1_a, u1_a = ic2(fa.reshape(B * T, 64, H4, W4), pm, occ_base, B=B, T=T)
            out_b, m1_b, u1_b = ic2(fb.reshape(B * T, 64, H4, W4), pm, occ_fut, B=B, T=T)

            oa_bt = out_a.view(B, T, 64, H4, W4)
            ob_bt = out_b.view(B, T, 64, H4, W4)
            assert float((oa_bt[:, : t_cut + 1] - ob_bt[:, : t_cut + 1]).abs().max().item()) == 0.0
            assert float((m1_a[:, : t_cut + 1] - m1_b[:, : t_cut + 1]).abs().max().item()) == 0.0
            assert float((u1_a[:, : t_cut + 1] - u1_b[:, : t_cut + 1]).abs().max().item()) == 0.0

            oa_bt[:, : t_cut + 1].sum().backward()
            assert fa.grad is not None
            assert float(fa.grad[:, t_cut + 1 :].abs().max().item()) == 0.0

        if fast_v2:
            assert "forward" in ic2.__dict__ and not isinstance(ic2.__dict__["forward"], g29._G29CausalIC2InstShim)

    # 3. `SelfBootstrappedMultiFrameBank(causal_best=False)` -> `causal_best=True` & clean restoration
    mfb = SelfBootstrappedMultiFrameBank(d_in=64, c_mf=32).eval()
    mfb.causal_best = False  # type: ignore[attr-defined]
    assert mfb.causal_best is False
    with g29.install_g29_student(mfb, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
        assert mfb.causal_best is True
    assert mfb.causal_best is False


@pytest.mark.parametrize("missing", ["O3", "RA2", "RUL2", None])
def test_cpu_ptxas_requires_spill_diagnostics(monkeypatch: pytest.MonkeyPatch, missing: str | None) -> None:
    def run(cmd, **kwargs):
        mode = "RA2" if "--regAllocOptLevel=2" in cmd else "RUL2" if "--register-usage-level=2" in cmd else "O3"
        diag = "Used 64 registers\n"
        if mode != missing:
            diag += "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=diag)

    monkeypatch.setattr(g29.subprocess, "run", run)
    if missing is not None:
        with pytest.raises(RuntimeError, match=f"spill diagnostics.*{missing}"):
            g29._audit_ptx_with_ptxas("// kernel", "ptxas")
    else:
        audit = g29._audit_ptx_with_ptxas("// kernel", "ptxas")
        for mode in ("O3", "RA2", "RUL2"):
            assert audit[f"spills_{mode}"] == (0, 0, 0)


def test_cpu_atomic_ptx_publish_and_rollback(tmp_path: Path) -> None:
    ptx_dir = tmp_path / "g29_ptx_test"
    shas1 = g29._atomic_publish_g29_ptx_directory(ptx_dir, [("00_k1.ptx", "// ptx 1\n"), ("01_k2.ptx", "// ptx 2\n")])
    assert len(shas1) == 2
    assert (ptx_dir / "g29_ptx_manifest.json").is_file()

    # Preserve extra user note file across atomic `RENAME_EXCHANGE` re-publish
    note = ptx_dir / "README.txt"
    note.write_text("keep me\n")
    shas2 = g29._atomic_publish_g29_ptx_directory(ptx_dir, [("00_k1.ptx", "// ptx 1b\n")])
    assert len(shas2) == 1
    assert note.read_text() == "keep me\n"
    assert not (ptx_dir / "01_k2.ptx").exists()

    manifest = ptx_dir / "g29_ptx_manifest.json"
    original = manifest.read_text()
    for key, value in (("module", "foreign"), ("arch", "sm_90a"), ("arch", None)):
        foreign = json.dumps({**json.loads(original), key: value})
        manifest.write_text(foreign)
        with pytest.raises(ValueError, match="Foreign"):
            g29._atomic_publish_g29_ptx_directory(ptx_dir, [("00_k1.ptx", "// new")])
        assert manifest.read_text() == foreign
        assert (ptx_dir / "00_k1.ptx").read_text() == "// ptx 1b\n"
    manifest.write_text(original)

    # Tampering with a manifest-listed PTX file must refuse overwrite
    (ptx_dir / "00_k1.ptx").write_text("// tampered!\n")
    with pytest.raises(FileExistsError):
        g29._atomic_publish_g29_ptx_directory(ptx_dir, [("00_k1.ptx", "// new\n")])

    # Symlink directory must be rejected
    sym_dir = tmp_path / "sym_ptx"
    os.symlink(ptx_dir, sym_dir)
    with pytest.raises(ValueError, match="symlink"):
        g29._atomic_publish_g29_ptx_directory(sym_dir, [("00_k1.ptx", "// x\n")])

    # `#3262 P1-11`, `#3267 P2-C7`: Reject path traversal, subdirs, manifest collision, & non-`.ptx`; enforce 0o755/0o644
    prev_umask = os.umask(0o077)
    try:
        ptx_perm = tmp_path / "g29_ptx_perm"
        for bad_name in ("../escaped.ptx", "sub/00_k.ptx", "sub\\00_k.ptx", "g29_ptx_manifest.json", "00_k.txt", ""):
            with pytest.raises(ValueError):
                g29._atomic_publish_g29_ptx_directory(ptx_perm, [(bad_name, "// bad\n")])
        assert not (tmp_path / "escaped.ptx").exists()

        g29._atomic_publish_g29_ptx_directory(ptx_perm, [("00_ok.ptx", "// ok\n")])
        assert stat.S_IMODE(os.stat(ptx_perm).st_mode) == 0o755
        assert stat.S_IMODE(os.stat(ptx_perm / "00_ok.ptx").st_mode) == 0o644
        assert stat.S_IMODE(os.stat(ptx_perm / "g29_ptx_manifest.json").st_mode) == 0o644
        cur_umask = os.umask(prev_umask)
        assert cur_umask == 0o077
    finally:
        os.umask(prev_umask)


def test_cpu_opcheck_all_7_custom_ops_cold_bwd_first() -> None:
    """`#3262 P1-4`, `#3267 P1-C2`: Cold CPU `torch.library.opcheck` across all 7 custom ops (`tc_fft_bwd` FIRST)."""
    torch.manual_seed(101)
    x = torch.randn((1, 2, 16, 32, 32), dtype=torch.bfloat16, requires_grad=True)
    kern = torch.randn((1, 2, 63, 63), dtype=torch.float32, requires_grad=True)
    sc = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    kfh_cold = torch.randn((2, 2, 64, 64), dtype=torch.float16)
    sg_cold = torch.ones((2,), dtype=torch.float32)
    dy_cold = torch.randn_like(x.detach())
    torch.library.opcheck(
        g29.g29_hyena_tc_fft_bwd_op,
        (x.detach(), dy_cold, kfh_cold, sg_cold, sc.detach(), 63, 63, 31, 31, 64, 0),
    )
    torch.library.opcheck(g29.g29_hyena_tc_fft_fwd_op, (x, kern, sc, 31, 31, 64))
    _y, kfh, sg = g29.g29_hyena_tc_fft_fwd_op(x.detach(), kern.detach(), sc.detach(), 31, 31, 64)
    torch.library.opcheck(g29.g29_hyena_tc_fft_eval_fwd_op, (x.detach(), kfh, sg, sc.detach(), 64))

    T, HW, khw, R = 2, 16, 4, 4
    Lq = R + T * HW
    Lkv = R + HW + (T - 1) * khw
    q = torch.randn((1, Lq, 2, 128), dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k = torch.randn((1, Lkv, 2, 128), dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v = torch.randn((1, Lkv, 2, 128), dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    torch.library.opcheck(g29.g29_staircase_fp8_attn_fwd_op, (q, k, v, T, HW, khw, R))
    o, lse, qf, kf, vf, qsc = g29.g29_staircase_fp8_attn_fwd_op(q.detach(), k.detach(), v.detach(), T, HW, khw, R)
    torch.library.opcheck(g29.g29_staircase_fp8_attn_bwd_op, (torch.randn_like(o), qf, kf, vf, o, lse, qsc, T, HW, khw, R))

    B, Tn, Nn, Rn, Hn, Dn = 1, 2, 4, 2, 2, 16
    Ln = Rn + Tn * Nn
    qa = torch.randn((B, Ln, Hn, Dn), dtype=torch.bfloat16, requires_grad=True)
    ka = torch.randn((B, Ln, Hn, Dn), dtype=torch.bfloat16, requires_grad=True)
    va = torch.randn((B, Ln, Hn, Dn), dtype=torch.bfloat16, requires_grad=True)
    spi = (torch.rand((B, Tn, Nn, Hn), dtype=torch.float32) + 0.1).requires_grad_(True)
    at = torch.sigmoid(torch.randn((B, Tn, Hn, Dn), dtype=torch.float32)).requires_grad_(True)
    sbt = (0.35 * torch.sigmoid(torch.randn((B, Tn, Hn, Dn), dtype=torch.float32))).requires_grad_(True)
    wt = torch.sigmoid(torch.randn((B, Tn, Hn, Dn), dtype=torch.float32)).requires_grad_(True)
    onw = torch.ones((Dn,), dtype=torch.bfloat16, requires_grad=True)
    dsk = torch.full((Hn,), 0.1, dtype=torch.bfloat16, requires_grad=True)
    ang = torch.randn((Tn * Nn, Dn // 2), dtype=torch.float32)
    cos, sin = ang.cos(), ang.sin()
    init_s = torch.randn((B, Hn, Dn, Dn), dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(
        g29.g29_causal_gdn2_core_fwd_op,
        (qa, ka, va, spi, at, sbt, wt, onw, dsk, cos, sin, init_s, True, Rn, Tn, Nn, Hn, True, 1e-6),
    )
    out_g, sfin_g, rq, rk, G_g, U_g, Sall_g, ro_g, ei_g = g29.g29_causal_gdn2_core_fwd_op(
        qa.detach(), ka.detach(), va.detach(), spi.detach(), at.detach(), sbt.detach(), wt.detach(),
        onw.detach(), dsk.detach(), cos, sin, init_s.detach(), True, Rn, Tn, Nn, Hn, True, 1e-6,
    )
    torch.library.opcheck(
        g29.g29_causal_gdn2_core_bwd_op,
        (
            torch.randn_like(out_g), torch.randn_like(sfin_g), True,
            qa.detach(), ka.detach(), va.detach(), spi.detach(), at.detach(), sbt.detach(), wt.detach(),
            onw.detach(), dsk.detach(), cos, sin, rq, rk, G_g, U_g, Sall_g, sfin_g, ro_g, ei_g,
            True, Rn, Tn, Nn, Hn, True, 1e-6,
        ),
    )


def test_cpu_causal_gdn2_all_10_grads_compile_fullgraph_and_saved_hooks() -> None:
    """`#3262 P0-1, P2-7`, `#3264 P0-3`, `#3267 P1-C1/C2`: Exact 10-grad recurrence + `aot_eager` `fullgraph=True` + pack hooks."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    torch.manual_seed(211)
    B, T, N, R, H, D = 2, 3, 4, 3, 2, 16
    L = R + T * N
    ang = torch.randn((T * N, D // 2), dtype=torch.float32)
    cos, sin = ang.cos(), ang.sin()

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 0.025)):
        base_inps = [
            torch.randn((B, L, H, D), dtype=dt),
            torch.randn((B, L, H, D), dtype=dt),
            torch.randn((B, L, H, D), dtype=dt),
            torch.rand((B, T, N, H), dtype=torch.float32) + 0.1,
            torch.sigmoid(torch.randn((B, T, H, D), dtype=torch.float32)),
            0.45 * torch.sigmoid(torch.randn((B, T, H, D), dtype=torch.float32)),
            torch.sigmoid(torch.randn((B, T, H, D), dtype=torch.float32)),
            torch.randn((D,), dtype=dt),
            torch.randn((H,), dtype=dt),
            torch.randn((B, H, D, D), dtype=torch.float32),
        ]
        dy = torch.randn((B, L, H, D), dtype=dt)
        dsf = torch.randn((B, H, D, D), dtype=torch.float32)

        in_op = [t.clone().requires_grad_(True) for t in base_inps]
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
            o1, sf1 = g29.g29_causal_gdn2_core_fwd_op(
                in_op[0], in_op[1], in_op[2], in_op[3], in_op[4], in_op[5], in_op[6],
                in_op[7], in_op[8], cos, sin, in_op[9], True, R, T, N, H, True, 1e-6,
            )[:2]
            ((o1.float() * dy.float()).sum() + (sf1.float() * dsf).sum()).backward()

        in_rf = [t.float().clone().requires_grad_(True) for t in base_inps]
        o2, sf2 = g29._causal_gdn2_cpu_differentiable_ref(
            in_rf[0].to(dt), in_rf[1].to(dt), in_rf[2].to(dt),
            in_rf[3], in_rf[4], in_rf[5], in_rf[6], in_rf[7].to(dt), in_rf[8].to(dt),
            cos, sin, in_rf[9], True, R, T, N, True, 1e-6,
        )[:2]
        ((o2.float() * dy.float()).sum() + (sf2.float() * dsf).sum()).backward()

        for idx, (p_o, p_r) in enumerate(zip(in_op, in_rf)):
            assert p_o.grad is not None and p_r.grad is not None
            rel = float((p_o.grad.float() - p_r.grad.float()).norm().item() / max(float(p_r.grad.float().norm().item()), 1e-12))
            assert rel < tol, f"dt={dt} grad[{idx}] rel_l2={rel} >= {tol}"
        # Explicitly verify `dv[:, :R]` preserves BOTH prefix skip AND spatial/`dS_fin` `d_eff_init` (`#3262 P0-1b`)!
        rel_vpre = float(
            (in_op[2].grad[:, :R].float() - in_rf[2].grad[:, :R].float()).norm().item()
            / max(float(in_rf[2].grad[:, :R].float().norm().item()), 1e-12)
        )
        assert rel_vpre < tol, f"dt={dt} dv[:, :R] rel_l2={rel_vpre} >= {tol}"

    # Verify `torch.compile(gdn, backend='aot_eager', fullgraph=True)` works under `install_g29_student` (`#3267 P1-C1/C2`)
    for use_m3 in (False, True):
        gdn = FrameChunkGatedDeltaNet2(
            d_model=64,
            n_heads=2,
            head_dim=32,
            bidirectional=False,
            use_m3=use_m3,
            backend="pytorch",
        )
        x_base = torch.randn((2, 4 + 3 * 4, 64))
        x_fut = x_base.clone()
        x_fut[:, 4 + 2 * 4 :] = torch.randn_like(x_fut[:, 4 + 2 * 4 :]) * 7.0
        valid_end = 4 + 2 * 4

        with g29.install_g29_student(gdn, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            comp_gdn = torch.compile(
                lambda z: gdn(z, grid_thw=(3, 2, 2), n_prefix_tokens=4, return_state=True),
                backend="aot_eager",
                fullgraph=True,
            )
            xa = x_base.clone().requires_grad_(True)
            xb = x_fut.clone().requires_grad_(True)
            ya, sfa = comp_gdn(xa)
            yb, _sfb = comp_gdn(xb)
            assert float((ya[:, :valid_end] - yb[:, :valid_end]).abs().max().item()) == 0.0
            (ya[:, :valid_end].sum() + 0.0 * sfa.sum()).backward()
            assert xa.grad is not None
            assert float(xa.grad[:, valid_end:].abs().max().item()) == 0.0


@pytest.mark.parametrize("causal", [False, True])
def test_cpu_causal_topk_length_coincidence_hooks_and_flat_reg_mask_synth(causal: bool) -> None:
    """`#3262 P0-2`, `#3264 P0-1, P0-2`: `4x4, k=12` length-coincidence TopK rejection under hooks + flat-reg mask synth."""
    from second_opt.vos.models import VOSHybridBlock

    torch.manual_seed(223)
    # 1. Exact `4x4, k=12` length-coincidence (`R + 16 + 16 - 4 == R + 16 + 12`) across all 5 hook regimes!
    blk_tk = VOSHybridBlock(
        d_model=128,
        d_ff=256,
        kind="A",
        l_cache=(2, 4, 4),
        film_mode="none",
        causal_temporal=True,
        asym_kv_pool=True,
        asym_kv_min_hw=2,
        asym_kv_topk_k=12,
    ).eval()
    x_tk = torch.randn((1, 2, 4, 4, 128))
    sal_tk = torch.randn((1, 2, 16))

    with g29.install_g29_student(blk_tk, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
        with pytest.raises(ValueError, match="asym_kv_topk_k"):
            _ = blk_tk(x_tk, salience_map=sal_tk)

        for reg_fn in (
            lambda: blk_tk.mixer.register_forward_pre_hook(lambda _m, _i: None),
            lambda: blk_tk.mixer.register_forward_hook(lambda _m, _i, _o: None),
            lambda: nn.modules.module.register_module_forward_pre_hook(lambda _m, _i: None),
            lambda: nn.modules.module.register_module_forward_hook(lambda _m, _i, _o: None),
        ):
            hk = reg_fn()
            try:
                with pytest.raises(ValueError, match="asym_kv_topk_k"):
                    _ = blk_tk(x_tk, salience_map=sal_tk)
            finally:
                hk.remove()

    # 2. `b300_400m_scratch` flat-register `attn_mask=None` causal mask synthesis (`4x4` and odd `5x5`, pooled & unpooled)!
    for h_sp, asym_p in ((4, False), (4, True), (5, True)):
        blk_fr = VOSHybridBlock(
            d_model=128,
            d_ff=256,
            kind="A",
            l_cache=(3, h_sp, h_sp),
            film_mode="none",
            causal_temporal=True,
            asym_kv_pool=asym_p,
            asym_kv_min_hw=2,
            asym_kv_topk_k=0,
        ).eval()
        R_p, T_p, N_p = 2, 3, h_sp * h_sp
        L_p = R_p + T_p * N_p
        cut = R_p + 2 * N_p
        x_a = torch.randn((1, L_p, 128))
        x_b = x_a.clone()
        x_b[:, cut:] = torch.randn_like(x_b[:, cut:]) * 9.0

        with g29.install_g29_student(blk_fr, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            mx = blk_fr.mixer
            # Direct `FlashAttention3D.forward(..., attn_mask=None, grid_thw=..., n_prefix_tokens=R)`
            xa1 = x_a.clone().requires_grad_(True)
            xb1 = x_b.clone().requires_grad_(True)
            ya1 = mx(xa1, attn_mask=None, is_causal=causal, grid_thw=(T_p, h_sp, h_sp), n_prefix_tokens=R_p)
            yb1 = mx(xb1, attn_mask=None, is_causal=causal, grid_thw=(T_p, h_sp, h_sp), n_prefix_tokens=R_p)
            assert float((ya1[:, :cut] - yb1[:, :cut]).abs().max().item()) == 0.0
            if causal:
                ref = mx(xa1, attn_mask=None, is_causal=False, grid_thw=(T_p, h_sp, h_sp), n_prefix_tokens=R_p)
                torch.testing.assert_close(ya1, ref)
                for allowed in (torch.ones(1, 1, 1, 1, dtype=torch.bool), torch.zeros(1, 1, 1, 1)):
                    full = mx(xa1, attn_mask=allowed, is_causal=True, grid_thw=(T_p, h_sp, h_sp), n_prefix_tokens=R_p)
                    torch.testing.assert_close(full, ref)
            ya1[:, :cut].sum().backward()
            assert xa1.grad is not None and float(xa1.grad[:, cut:].abs().max().item()) == 0.0

            # Flat-register `_forward_from_qkv(..., attn_mask=None, thw=..., n_prefix_tokens=R)` (`models.py:9945`)
            if hasattr(mx, "_forward_from_qkv") and hasattr(mx, "wq") and hasattr(mx, "wk") and hasattr(mx, "wv"):
                xa2 = x_a.clone().requires_grad_(True)
                xb2 = x_b.clone().requires_grad_(True)

                def _run_fqkv(z_in: torch.Tensor) -> torch.Tensor:
                    qf = mx.wq(z_in)
                    if asym_p and hasattr(blk_fr, "_pool_flat_tokens_t_gt_0"):
                        z_kv = blk_fr._pool_flat_tokens_t_gt_0(z_in, 1, (T_p, h_sp, h_sp), R_p, int(mx.asym_kv_stride))
                    else:
                        z_kv = z_in
                    kf = mx.wk(z_kv)
                    vf = mx.wv(z_kv)
                    return mx._forward_from_qkv(
                        qf, kf, vf, B=1, L=L_p, thw=(T_p, h_sp, h_sp), is_5d=False,
                        attn_mask=None, is_causal=causal, n_prefix_tokens=R_p,
                    )

                ya2 = _run_fqkv(xa2)
                yb2 = _run_fqkv(xb2)
                assert float((ya2[:, :cut] - yb2[:, :cut]).abs().max().item()) == 0.0
                ya2[:, :cut].sum().backward()
                assert xa2.grad is not None and float(xa2.grad[:, cut:].abs().max().item()) == 0.0


@pytest.mark.parametrize("k", [1, 12])
def test_cpu_causal_topk_preprojected_and_external_kv(k: int) -> None:
    from second_opt.vos.models import VOSHybridBlock

    thw = (3, 4, 4)
    block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=thw, film_mode="none",
                           causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=2, asym_kv_topk_k=k).eval()
    mx = block.mixer
    x = torch.randn(1, 48, 128, requires_grad=True)
    # Frame 2's pooled keys precede frame 1's selected keys. With k=12 even
    # the total length agrees with dense attention. Neither entry sees salience.
    kv, rope = mx.build_asym_kv_topk(x, torch.randn(1, 3, 16), 1, thw)
    key, value = mx.wk(kv), mx.wv(kv)
    external = tuple(z.view(1, kv.size(1), mx.n_kv_heads, mx.head_dim) for z in (key, value))
    with g29.install_g29_student(block, enable_hyena_tc_fft_btchw=False):
        for mask in (None, torch.ones(48, kv.size(1), dtype=torch.bool)):
            with pytest.raises(ValueError, match="asym_kv_topk_k"):
                mx._forward_from_qkv(mx.wq(x), key, value, B=1, L=48, thw=thw, is_5d=False,
                                     kv_cos_sin=rope, attn_mask=mask)
            with pytest.raises(ValueError, match="asym_kv_topk_k"):
                mx(x, grid_thw=thw, external_kv=external, attn_mask=mask)

        # Canonical pooled KV without the appended selection stays causal.
        pooled = tuple(z[:, :24] for z in external)
        out = mx(x, grid_thw=thw, external_kv=pooled)
        changed = tuple(z.detach().clone() for z in pooled)
        for z in changed:
            z[:, 20:] += 10
        alt = mx(x, grid_thw=thw, external_kv=changed)
        torch.testing.assert_close(out[:, :32], alt[:, :32], atol=0, rtol=0)
        assert torch.autograd.grad(out[:, :32].sum(), x)[0][:, 32:].count_nonzero() == 0


@pytest.mark.parametrize("configured_k", [12, 0])
@pytest.mark.parametrize("path", ["external", "batched", "squeezed", "no_rope"])
def test_cpu_causal_topk_stride_override_matches_pooled_length(configured_k: int, path: str) -> None:
    from second_opt.vos.models import VOSHybridBlock

    thw = (3, 8, 8)
    block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=thw, film_mode="none",
                           causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=2, asym_kv_topk_k=configured_k).eval()
    mx = block.mixer
    assert mx.asym_kv_stride == 2
    mx.use_3d_rope = path != "no_rope"
    override = 60 if path == "no_rope" and configured_k == 0 else 12
    length = 64 + 2 * (4 + override)
    x = torch.randn(1, 192, 128, requires_grad=True)
    changed = x.detach().clone()
    changed[:, 128:] += 10
    salience = torch.randn(1, 3, 64)

    def run(z, mask):
        kv, rope = mx.build_asym_kv_topk(z, salience, 1, thw, stride=4, k_per_frame=None if configured_k else override)
        # 4 pooled + 12 or 60 selected looks like ordinary pooled or dense
        # KV. In both cases frame 2 actually starts at offset 68.
        assert kv.size(1) == length
        if path == "squeezed":
            rope = tuple(t.squeeze(0) for t in rope)
        key, value = mx.wk(kv), mx.wv(kv)
        if path == "external":
            pair = tuple(t.view(1, length, mx.n_kv_heads, mx.head_dim) for t in (key, value))
            return mx(z, grid_thw=thw, external_kv=pair, attn_mask=mask)
        return mx._forward_from_qkv(mx.wq(z), key, value, B=1, L=192, thw=thw, is_5d=False,
                                    kv_cos_sin=rope, attn_mask=mask)

    with g29.install_g29_student(block, enable_hyena_tc_fft_btchw=False):
        for mask in (None, torch.ones(192, length, dtype=torch.bool)):
            prefix = run(x, mask)[:, :128]
            torch.testing.assert_close(prefix, run(changed, mask)[:, :128], atol=0, rtol=0)
            grad, = torch.autograd.grad(prefix.sum(), x)
            assert grad[:, :128].count_nonzero() > 0
            assert grad[:, 128:].count_nonzero() == 0


@pytest.mark.parametrize("configured_k", [0, 12])
def test_cpu_ordinary_pooled_attention_without_rope(configured_k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from second_opt.vos.models import VOSHybridBlock

    thw = (3, 8, 8)
    block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=thw, film_mode="none",
                           causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=2, asym_kv_topk_k=configured_k).eval()
    mx = block.mixer
    mx.use_3d_rope = False
    x = torch.randn(1, 192, 128, requires_grad=True)
    mask = g29.dense_staircase_mask(3, 64, 16, 0)
    ref = mx(x, grid_thw=thw, attn_mask=mask)

    # The GPU fused block projects directly and bypasses mixer.forward.
    def project(self, z, *, thw, n_prefix_tokens):
        pooled = self.mixer._pool_asym_kv_tokens(z, 1, thw, n_prefix_tokens, 2)
        return z, None, self.mixer.wq(z), self.mixer.wk(pooled), self.mixer.wv(pooled), True

    monkeypatch.setattr(VOSHybridBlock, "_run_norm1_qkv_pending", project)
    with g29.install_g29_student(block, enable_hyena_tc_fft_btchw=False):
        for supplied in (None, torch.ones_like(mask)):
            out = mx(x, grid_thw=thw, attn_mask=supplied)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            grad, = torch.autograd.grad(out[:, 64:128].sum(), x)
            assert grad[:, 128:].count_nonzero() == 0
        _, _, q, k, v, _ = block._run_norm1_qkv_pending(x, thw=thw, n_prefix_tokens=0)
        fused = mx._forward_from_qkv(q, k, v, B=1, L=192, thw=thw, is_5d=False)
        torch.testing.assert_close(fused, ref, atol=0, rtol=0)
    assert VOSHybridBlock._run_norm1_qkv_pending is project


def test_cpu_causal_inherited_mask_and_conflicting_5d_grid() -> None:
    from second_opt.vos.models import VOSHybridBlock

    block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(3, 2, 2),
                           film_mode="none", causal_temporal=True, asym_kv_pool=False).eval()
    mx = block.mixer
    mx.is_causal = True
    x = torch.randn(1, 3, 2, 2, 128, requires_grad=True)
    changed = x.detach().clone()
    changed[:, 1:] += 10
    with g29.install_g29_student(block, enable_hyena_tc_fft_btchw=False):
        with pytest.raises(ValueError, match="grid_thw"):
            mx(x, grid_thw=(1, 3, 4), is_causal=True)
        ref = mx(x)[:, :1]
        for mask in (torch.ones(12, 12, dtype=torch.bool), torch.zeros(12, 12)):
            for kwargs in ({}, {"is_causal": False}, {"is_causal": True}):
                out = mx(x, attn_mask=mask, **kwargs)[:, :1]
                torch.testing.assert_close(out, ref)
                torch.testing.assert_close(mx(changed, attn_mask=mask, **kwargs)[:, :1], out, atol=0, rtol=0)
                assert torch.autograd.grad(out.sum(), x)[0][:, 1:].count_nonzero() == 0
            flat = x.flatten(1, 3)
            out = mx._forward_from_qkv(mx.wq(flat), mx.wk(flat), mx.wv(flat), B=1, L=12,
                                       thw=(3, 2, 2), is_5d=False, attn_mask=mask)
            torch.testing.assert_close(out[:, :4], ref.flatten(1, 3))
        # Strict masking must preserve restrictions on otherwise visible keys.
        restrict = torch.ones(12, 12, dtype=torch.bool)
        restrict[:, :2] = False
        assert not torch.equal(mx(x, attn_mask=restrict)[:, :1], ref)


@pytest.mark.parametrize("same_install", [False, True])
def test_cpu_shared_mixer_keeps_causality_after_owner_gc(same_install: bool) -> None:
    from second_opt.vos.models import VOSHybridBlock

    first = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(3, 2, 2),
                           film_mode="none", causal_temporal=True, asym_kv_pool=False).eval()
    second = copy.deepcopy(first)
    mx = second.mixer = first.mixer
    root = nn.ModuleList([first, second]) if same_install else first
    second_ref = weakref.ref(second)
    with g29.install_g29_student(root, enable_hyena_tc_fft_btchw=False):
        if same_install:
            del root[1]
        else:
            handle = g29.install_g29_student(second, enable_hyena_tc_fft_btchw=False)
            handle.uninstall()
            assert g29._causal_mixer_owner(mx) is first
        del second
        gc.collect()
        assert second_ref() is None
        x = torch.randn(1, 3, 2, 2, 128, requires_grad=True)
        changed = x.detach().clone()
        changed[:, 1:] += 10
        out = mx(x, is_causal=False)[:, :1]
        torch.testing.assert_close(mx(changed, is_causal=False)[:, :1], out, atol=0, rtol=0)
        assert torch.autograd.grad(out.sum(), x)[0][:, 1:].count_nonzero() == 0
        flat = x.flatten(1, 3)
        raw = mx._forward_from_qkv(mx.wq(flat), mx.wk(flat), mx.wv(flat), B=1, L=12,
                                   thw=(3, 2, 2), is_5d=False, attn_mask=None)
        assert torch.autograd.grad(raw[:, :4].sum(), x)[0][:, 1:].count_nonzero() == 0
    assert id(mx) not in g29._INSTALLED_MIXER_FP8_PREF


def test_cpu_staircase_mask_cache_survives_inplace_pre_hook() -> None:
    from second_opt.vos.models import VOSHybridBlock

    block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(3, 2, 2),
                           film_mode="none", causal_temporal=True, asym_kv_pool=False).eval()
    x = torch.randn(1, 3, 2, 2, 128, requires_grad=True)
    strict = g29.dense_staircase_mask(3, 4, 4, 0)
    desc = g29.make_g29_staircase_mask(3, 4)
    fallback = g29._G29BlockMaskShim(block, block._get_block_causal_mask)
    fallback(3, 4, x.device).fill_(True)
    torch.testing.assert_close(block._get_block_causal_mask(3, 4, x.device), strict)
    for supplied in (None, desc):
        g29._combine_staircase_mask(strict, supplied, x.device).fill_(True)
        assert not strict[..., :4, 4:].any()

    seen = []

    def overwrite_mask(mod, args, kwargs):
        mask = kwargs["attn_mask"]
        seen.append(mask.clone())
        mask.fill_(True)

    with g29.install_g29_student(block, enable_hyena_tc_fft_btchw=False), \
            block.mixer.register_forward_pre_hook(overwrite_mask, with_kwargs=True):
        for _ in range(2):
            mask = block._get_block_causal_mask(3, 4, x.device)
            torch.testing.assert_close(mask, strict)
            out = block.mixer(x, attn_mask=mask)
            assert torch.autograd.grad(out[:, :1].sum(), x)[0][:, 1:].count_nonzero() == 0
        assert len(seen) == 2
        for observed in seen:
            torch.testing.assert_close(observed, strict)


def test_cpu_t1_staircase_raw_bwd_validation_and_tc_fft_guards() -> None:
    """`#3262 P0-3, P2-5/6`, `#3264 P1-4, P1-5, P1-9`, `#3267 P1-C3`: `T==1 kv_hw!=HW`, raw bwd validation, TC-FFT guards."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(239)
    # 1. `T == 1` with `HW = 16, kv_hw = 4, R = 4` (`L_q = 20`, `L_kv = 8`)
    d_t1 = g29.make_g29_staircase_mask(1, 16, kv_hw=4, n_prefix_tokens=4)
    assert d_t1.shape == (1, 1, 20, 8)
    assert g29.staircase_frame_ranges(1, 16, 4, 4) == [(0, 20, 8)]
    m_t1 = g29.dense_staircase_mask(1, 16, 4, 4, "cpu")
    assert m_t1.shape == (1, 1, 20, 8) and bool(m_t1.all().item())
    rec_t1 = g29.reconcile_staircase_desc(g29.make_g29_staircase_mask(1, 16, kv_hw=16, n_prefix_tokens=4), L_q=20, L_kv=8)
    assert rec_t1 is not None and rec_t1.khw == 4 and rec_t1.shape == (1, 1, 20, 8)

    q1 = torch.randn((1, 2, 20, 128), dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn((1, 2, 8, 128), dtype=torch.bfloat16, requires_grad=True)
    v1 = torch.randn((1, 2, 8, 128), dtype=torch.bfloat16, requires_grad=True)
    o1 = g29.g29_staircase_attention(q1, k1, v1, d_t1, use_fp8=True)
    o1.sum().backward()
    assert o1.shape == (1, 2, 20, 128) and q1.grad is not None and k1.grad is not None and v1.grad is not None

    # 2. Raw `g29_staircase_fp8_attn_bwd_op` validation in BOTH eager and `FakeTensorMode`!
    T, HW, khw, R = 2, 16, 4, 4
    o_ok, lse_ok, qf_ok, kf_ok, vf_ok, qsc_ok = g29.g29_staircase_fp8_attn_fwd_op(
        torch.randn((1, 2, R + T * HW, 128), dtype=torch.bfloat16),
        torch.randn((1, 2, R + HW + khw, 128), dtype=torch.bfloat16),
        torch.randn((1, 2, R + HW + khw, 128), dtype=torch.bfloat16),
        T, HW, khw, R,
    )
    do_ok = torch.randn_like(o_ok)

    def _assert_bwd_rejects(do_t: torch.Tensor, out_t: torch.Tensor, t_v: int, hw_v: int, khw_v: int, r_v: int) -> None:
        with pytest.raises((ValueError, TypeError)):
            g29.g29_staircase_fp8_attn_bwd_op(do_t, qf_ok, kf_ok, vf_ok, out_t, lse_ok, qsc_ok, t_v, hw_v, khw_v, r_v)
        with FakeTensorMode() as fm:
            f_args = [fm.from_tensor(t) for t in (do_t, qf_ok, kf_ok, vf_ok, out_t, lse_ok, qsc_ok)]
            with pytest.raises((ValueError, TypeError)):
                g29.g29_staircase_fp8_attn_bwd_op(*f_args, t_v, hw_v, khw_v, r_v)

    _assert_bwd_rejects(do_ok, torch.zeros(o_ok.shape, dtype=torch.uint8), T, HW, khw, R)
    _assert_bwd_rejects(do_ok, o_ok.float(), T, HW, khw, R)
    _assert_bwd_rejects(do_ok.to(torch.float8_e4m3fn), o_ok, T, HW, khw, R)
    _assert_bwd_rejects(do_ok, o_ok, T, HW, 0, R)
    _assert_bwd_rejects(do_ok, o_ok, T, HW, -1, R)
    _assert_bwd_rejects(do_ok, o_ok, 0, HW, khw, R)

    # 3. TC-FFT kernel support (`kh > n_fft`), `kfh` dtype, `shortcut` dtype & non-contiguous `reshape`, `inference_mode` input `x`, & `_EVAL_KF_TC_SIDE` `_version`!
    x_tc = torch.randn((1, 2, 8, 32, 32), dtype=torch.bfloat16)
    sc_nc = torch.randn((2, 4), dtype=torch.float32).t()  # non-contiguous `4x2` (`numel == 8`) -> `reshape` works!
    assert not sc_nc.is_contiguous()
    k_ok = torch.randn((1, 1, 63, 63), dtype=torch.float32)
    y_nc = g29.g29_hyena_tc_conv(x_tc, k_ok, sc_nc, 31, 31, 64)
    assert y_nc.shape == x_tc.shape

    for bad_kh in (65, 70):
        with pytest.raises(ValueError, match="Invalid TC-FFT kernel/crop bounds"):
            g29.g29_hyena_tc_conv(x_tc, torch.randn((1, 1, bad_kh, 63)), sc_nc, 31, 31, 64)

    with pytest.raises(ValueError, match="shortcut"):
        g29.g29_hyena_tc_conv(x_tc, k_ok, torch.ones((8,), dtype=torch.int32), 31, 31, 64)

    with pytest.raises(ValueError, match="kfh"):
        g29.g29_hyena_tc_fft_eval_fwd_op(
            x_tc, torch.randn((2, 1, 64, 64), dtype=torch.float32), torch.ones((1,)), torch.ones((8,)), 64
        )

    # `inference_mode` input tensor `x_inf` (`is_inference() == True`!) passed outside `inference_mode` with trainable `kern` (`#3264 P1-9`)
    with torch.inference_mode():
        x_inf = torch.randn((1, 2, 8, 32, 32), dtype=torch.float32)
    assert x_inf.is_inference()
    k_tr = k_ok.clone().requires_grad_(True)
    y_inf = g29.g29_hyena_tc_conv(x_inf, k_tr, torch.ones((8,), dtype=torch.float32), 31, 31, 64)
    y_inf.sum().backward()
    assert k_tr.grad is not None and torch.isfinite(k_tr.grad).all()

    # `_EVAL_KF_TC_SIDE` `_version` invalidation on in-place `kf.zero_()` + unpinned `inference_mode` rejection (`#3262 P1-10`, `#3264 P1-13`)
    kf_t = torch.randn((1, 64, 33), dtype=torch.complex64)
    kfh_dummy, sg_dummy = g29.build_kf_hat_general(k_ok, 31, 31, 64)
    g29._register_eval_kf_side(kf_t, kfh_dummy, sg_dummy, 64)
    assert g29._lookup_eval_kf_side(kf_t) is not None
    ptr_before = kf_t.data_ptr()
    kf_t.zero_()
    assert kf_t.data_ptr() == ptr_before
    assert g29._lookup_eval_kf_side(kf_t) is None

    with torch.inference_mode():
        kf_inf = torch.randn((1, 64, 33), dtype=torch.complex64)
    g29._register_eval_kf_side(kf_inf, kfh_dummy, sg_dummy, 64)
    assert g29._lookup_eval_kf_side(kf_inf) is None


def test_cpu_qm_multiga_ddp_gradscaler_clip_unused_frozen_multi_and_deepcopy() -> None:
    """`#3262 P1-1..3, P2-8`, `#3264 P1-6/7, P2-4`, `#3267 §3`: Full `_QMMultiGAGradController` autograd-hook matrix."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.manual_seed(251)

    class _DualQMModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_aux_branch = True
            self.trunk = nn.Linear(6, 6)
            self.qm_refiner = nn.ModuleDict({
                "main": nn.Linear(6, 4),
                "cond": nn.Linear(6, 4, bias=False),
                "unused_head": nn.Linear(6, 4),
            })
            self.sub_unit = nn.Module()
            self.sub_unit.qm_refiner = nn.Linear(4, 4)  # 2nd distinct `qm_refiner` (`#3264 P2-4`)!

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.trunk(x))
            y = self.qm_refiner["main"](h)
            if self.use_aux_branch:
                y = y + self.qm_refiner["cond"](h)
            return self.sub_unit.qm_refiner(y)

    # 1. Unused param (`grad is None`), mb0-only param, `model.zero_grad()` abort, `GradScaler` + `clip_grad_norm_`, `optimizer=None`, & `deepcopy`!
    m_ref = _DualQMModel()
    m_tst = copy.deepcopy(m_ref)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=0.1)
    opt_tst = torch.optim.AdamW(m_tst.parameters(), lr=1e-2, weight_decay=0.1)
    scaler_ref = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.0)
    scaler_tst = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.0)

    xs = [torch.randn((3, 6)) for _ in range(2)]
    ys = [torch.randn((3, 4)) for _ in range(2)]

    with g29.install_g29_student(m_tst, optimizer=opt_tst, enable_hyena_tc_fft_btchw=False, enable_strict_causal_guard=False):
        # `model.zero_grad()` (NOT `optimizer.zero_grad()`) after partial microbatch + stash MUST clear stash!
        scaler_tst.scale(F.mse_loss(m_tst(xs[0]), ys[0])).backward()
        _ = m_tst(xs[1])  # stashes microbatch 0
        m_tst.zero_grad(set_to_none=True)

        # Deepcopy while installed MUST NOT mutate `m_tst`'s stash!
        m_copy = copy.deepcopy(m_tst)
        F.mse_loss(m_copy(xs[0]), ys[0]).backward()
        _ = m_copy(xs[1])
        m_copy.zero_grad(set_to_none=True)

        # Full `ga=2` step where `cond` is active ONLY on `mb=0` (`use_aux_branch=False` on `mb=1`) and `unused_head` is never used!
        opt_ref.zero_grad(set_to_none=True)
        for mb in range(2):
            m_ref.use_aux_branch = (mb == 0)
            m_tst.use_aux_branch = (mb == 0)
            scaler_ref.scale(F.mse_loss(m_ref(xs[mb]), ys[mb]) / 2.0).backward()
            scaler_tst.scale(F.mse_loss(m_tst(xs[mb]), ys[mb]) / 2.0).backward()

        assert m_tst.qm_refiner["unused_head"].weight.grad is None, "Unused param acquired fake zero grad (weight-decay bug)!"
        # No explicit finalize before unscale and clipping.
        assert m_tst.qm_refiner["cond"].weight.grad is not None

        scaler_ref.unscale_(opt_ref)
        scaler_tst.unscale_(opt_tst)
        gn_ref = float(torch.nn.utils.clip_grad_norm_(m_ref.parameters(), max_norm=0.25).item())
        gn_tst = float(torch.nn.utils.clip_grad_norm_(m_tst.parameters(), max_norm=0.25).item())
        assert abs(gn_ref - gn_tst) < 1e-5, f"clip_grad_norm_ mismatch: {gn_ref} vs {gn_tst}"
        scaler_ref.step(opt_ref)
        scaler_tst.step(opt_tst)
        scaler_ref.update()
        scaler_tst.update()

        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_tst.named_parameters()):
            assert n1 == n2
            assert float((p1 - p2).abs().max().item()) < 1e-6, f"Param drift on {n1} (incl. unused weight-decay check!)"

        # A frozen leaf must shed its published gradient before the next forward.
        m_tst.zero_grad(set_to_none=True)
        m_tst.use_aux_branch = True
        F.mse_loss(m_tst(xs[0]), ys[0]).backward()
        _ = m_tst(xs[1])  # stashes `mb=0`
        frozen = m_tst.qm_refiner["cond"].weight.requires_grad_(False)
        assert frozen.grad is not None
        before = frozen.detach().clone()
        m_tst.use_aux_branch = False
        seen = []
        with m_tst.trunk.register_forward_pre_hook(lambda *_: seen.append(frozen.grad)):
            F.mse_loss(m_tst(xs[1]), ys[1]).backward()
        assert seen == [None]
        assert id(frozen) not in g29._QM_CONTROLLERS[id(m_tst)][1]._stash
        g29.finalize_g29_qm_grads(m_tst)
        assert frozen.grad is None
        opt_tst.step()
        torch.testing.assert_close(frozen, before, rtol=0, atol=0)
        m_tst.qm_refiner["cond"].weight.requires_grad_(True)

    # `optimizer=None` manual loop: final `.backward()` autograd hook already folds stashed grad into `.grad`!
    m_noopt = copy.deepcopy(m_ref)
    m_noopt_ref = copy.deepcopy(m_ref)
    m_noopt.use_aux_branch = True
    m_noopt_ref.use_aux_branch = True
    with g29.install_g29_student(m_noopt, optimizer=None, enable_hyena_tc_fft_btchw=False, enable_strict_causal_guard=False):
        m_noopt.zero_grad(set_to_none=True)
        m_noopt_ref.zero_grad(set_to_none=True)
        for mb in range(2):
            (F.mse_loss(m_noopt(xs[mb]), ys[mb]) / 2.0).backward()
            (F.mse_loss(m_noopt_ref(xs[mb]), ys[mb]) / 2.0).backward()
        for (n1, p1), (_n2, p2) in zip(m_noopt_ref.named_parameters(), m_noopt.named_parameters()):
            if p1.grad is None:
                assert p2.grad is None
            else:
                assert p2.grad is not None and float((p1.grad - p2.grad).abs().max().item()) < 1e-6, f"optimizer=None mismatch on {n1}"

    # 2. Two-rank CPU DDP, including a bias used only in the no_sync microbatch.
    _run_2rank_cpu_gloo_ddp_qm_check()


class _DDPQMTop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Linear(6, 6)
        self.qm_refiner = nn.Linear(6, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.trunk(x))
        if getattr(self, "skip_refiner", False):
            return h[:, :4]
        if getattr(self, "skip_bias", False):
            return F.linear(h, self.qm_refiner.weight)
        return self.qm_refiner(h)


def _ddp_cpu_gloo_worker(rank: int, port: int, payload_path: str, store: Any = None) -> None:
    from torch.nn.parallel import DistributedDataParallel as DDP

    data = torch.load(payload_path, map_location="cpu", weights_only=True)
    init_sd = data["init_sd"]
    rank_inputs = data["rank_inputs"]
    rank_targets = data["rank_targets"]
    expected_grads = data["expected_grads"]

    # Installation can precede both process group initialization and wrapping in DDP.
    loc = _DDPQMTop()
    opt = torch.optim.SGD(loc.parameters(), lr=1.0)
    handle = g29.install_g29_student(loc, optimizer=opt, enable_hyena_tc_fft_btchw=False)
    dist.init_process_group(
        backend="gloo" if store is None else "threaded",
        store=store,
        init_method=f"tcp://127.0.0.1:{port}" if store is None else None,
        rank=rank,
        world_size=2,
    )
    try:
        # The final microbatch bypasses every QM leaf. No refiner
        # post-accumulation hook can run to retire rank-local copies.
        with handle:
            ddp_m = DDP(loc, find_unused_parameters=True, gradient_as_bucket_view=True)
            bias = loc.qm_refiner.bias
            before = bias.detach().clone()
            with ddp_m.no_sync():
                (ddp_m(rank_inputs[rank][0]).sum() * (rank + 0.5)).backward()
            loc.skip_refiner = True
            ddp_m(rank_inputs[rank][1]).sum().backward()
            torch.testing.assert_close(bias.grad, torch.full_like(bias, 2.0))
            # A second synchronized backward may restore the very same bucket
            # view. Its reduced value already includes the earlier contribution.
            ddp_m(rank_inputs[rank][1]).sum().backward()
            reduced = bias.grad
            torch.testing.assert_close(reduced, torch.full_like(bias, 2.0))
            opt.step()
            assert bias.grad is reduced
            torch.testing.assert_close(bias, before - 2.0)
        dist.barrier()

        for static_graph_flag in (False, True):
            loc = _DDPQMTop()
            loc.load_state_dict(init_sd)
            ddp_m = DDP(loc, static_graph=static_graph_flag, find_unused_parameters=not static_graph_flag,
                        gradient_as_bucket_view=not static_graph_flag)
            with g29.install_g29_student(
                ddp_m, optimizer=None, enable_hyena_tc_fft_btchw=False, enable_strict_causal_guard=False
            ):
                ddp_m.zero_grad(set_to_none=True)
                if not static_graph_flag:
                    with ddp_m.no_sync():
                        (F.mse_loss(ddp_m(rank_inputs[rank][0]), rank_targets[rank][0]) / 2.0).backward()
                    loc.skip_bias = True
                    (F.mse_loss(ddp_m(rank_inputs[rank][1]), rank_targets[rank][1]) / 2.0).backward()
                else:
                    (F.mse_loss(ddp_m(rank_inputs[rank][0]), rank_targets[rank][0]) / 2.0).backward()
                    (F.mse_loss(ddp_m(rank_inputs[rank][1]), rank_targets[rank][1]) / 2.0).backward()
                # Flushing after DDP must preserve bucket views, including unused leaves.
                g29.finalize_g29_qm_grads(ddp_m)
                for k_nm, p_loc in loc.named_parameters():
                    assert p_loc.grad is not None
                    expected = expected_grads if static_graph_flag else data["conditional_grads"]
                    diff = float((p_loc.grad - expected[k_nm]).abs().max().item())
                    assert diff < 1e-5, f"DDP static_graph={static_graph_flag} rank={rank} {k_nm} diff={diff}"
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_2rank_cpu_gloo_ddp_qm_check() -> None:
    import tempfile

    torch.manual_seed(777)
    init_sd = _DDPQMTop().state_dict()
    rank_inputs = [
        [torch.randn((2, 6)), torch.randn((2, 6))],
        [torch.randn((2, 6)), torch.randn((2, 6))],
    ]
    rank_targets = [
        [torch.randn((2, 4)), torch.randn((2, 4))],
        [torch.randn((2, 4)), torch.randn((2, 4))],
    ]
    ref_ddp = _DDPQMTop()
    ref_ddp.load_state_dict(init_sd)
    ref_ddp.zero_grad(set_to_none=True)
    for r_i in range(2):
        for mb in range(2):
            (F.mse_loss(ref_ddp(rank_inputs[r_i][mb]), rank_targets[r_i][mb]) / 4.0).backward()
    expected_grads = {k: p.grad.detach().clone() for k, p in ref_ddp.named_parameters() if p.grad is not None}

    ref_ddp.zero_grad(set_to_none=True)
    for r_i in range(2):
        for mb in range(2):
            ref_ddp.skip_bias = mb == 1
            (F.mse_loss(ref_ddp(rank_inputs[r_i][mb]), rank_targets[r_i][mb]) / 4.0).backward()
    conditional_grads = {k: p.grad.detach().clone() for k, p in ref_ddp.named_parameters()}

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
    except PermissionError:
        port = None

    with tempfile.NamedTemporaryFile(prefix="g29_ddp_", suffix=".pt", delete=True) as tf:
        torch.save(
            {
                "init_sd": init_sd,
                "rank_inputs": rank_inputs,
                "rank_targets": rank_targets,
                "expected_grads": expected_grads,
                "conditional_grads": conditional_grads,
            },
            tf.name,
        )
        if port is None:
            # Keep two real DDP reducers and collectives in socket-free CPU sandboxes.
            from concurrent.futures import ThreadPoolExecutor
            from torch.testing._internal.distributed import multi_threaded_pg as pg

            store = dist.HashStore()

            def worker(rank: int) -> None:
                try:
                    _ddp_cpu_gloo_worker(rank, 0, tf.name, store)
                except Exception as exc:
                    pg.ProcessLocalGroup.exception_handle(exc)
                    raise

            # The two ranks share DDP's process-wide marker. Interleaved
            # forward contexts can leave a worker marked active after join.
            ddp = nn.parallel.DistributedDataParallel
            previous_ddp = ddp._get_active_ddp_module()
            torch._C._distributed_c10d._set_thread_isolation_mode(True)
            pg._install_threaded_pg()
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs = [pool.submit(worker, r) for r in (0, 1)]
                    for job in jobs:
                        job.result(timeout=60)
            finally:
                ddp._active_ddp_module = previous_ddp
                pg.ProcessLocalGroup.reset()
                pg._uninstall_threaded_pg()
                torch._C._distributed_c10d._set_thread_isolation_mode(False)
            return
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_ddp_cpu_gloo_worker, args=(r, port, tf.name)) for r in (0, 1)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60.0)
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
            assert p.exitcode == 0, f"DDP spawned worker failed with exitcode={p.exitcode}"


def test_cpu_overlapping_student_handles_non_lifo_retry_ic2_deepcopy_and_fullgraph() -> None:
    """`#3262 P1-9, P2-8/9`, `#3264 P1-14, P2-3`, `#3267 P1-C1, P1-C4`: Non-LIFO overlap, retryable uninstall, IC2 deepcopy+compile."""
    from second_opt.vos.models import DecoderIterCorr2Pass, SelfBootstrappedMultiFrameBank, VOSHybridBlock

    class _OverlapStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(d_model=128, d_ff=256, kind="H", l_cache=(2, 8, 8), film_mode="none", causal_temporal=True),
                VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(2, 8, 8), film_mode="none", causal_temporal=True),
            ])
            self.mfb = SelfBootstrappedMultiFrameBank(d_in=64, c_mf=32)
            self.mfb.causal_best = False  # type: ignore[attr-defined]
            self.qm_refiner = nn.Linear(8, 8)

    m = _OverlapStudent()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    h1 = g29.install_g29_student(m, optimizer=opt, use_fp8_staircase=True, enable_g1_seam_fusions=True)
    h2 = g29.install_g29_student(m, optimizer=opt, use_fp8_staircase=False, enable_g1_seam_fusions=True)
    assert h1.active and h2.active
    assert m.mfb.causal_best is True
    assert any(bool(getattr(s, "_g1_save_qkv_spatial_installed", False)) for s in m.modules())

    # Out-of-order uninstall (`h1` FIRST!) MUST preserve `h2`'s `causal_best=True`, `G1` seam fusions, `use_fp8=False`, & `zero_grad`!
    h1.uninstall()
    assert (not h1.active) and h2.active
    assert m.mfb.causal_best is True
    assert any(bool(getattr(s, "_g1_save_qkv_spatial_installed", False)) for s in m.modules())
    mx_ent = g29._INSTALLED_MIXER_FP8_PREF.get(id(m.blocks[1].mixer))
    assert mx_ent is not None and mx_ent[2][-1][1] is False
    assert (id(m), "zero_grad") in g29._WRAPPED_ZERO_GRAD_STATE
    assert (id(opt), "zero_grad") in g29._WRAPPED_ZERO_GRAD_STATE

    # Retryable `uninstall()` when an injected transient failure occurs mid-cleanup!
    orig_unpatch = g29.unpatch_g29_hyena_tc_fft_btchw

    def _boom_once() -> None:
        raise RuntimeError("injected transient teardown failure")

    g29.unpatch_g29_hyena_tc_fft_btchw = _boom_once  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="injected transient"):
            h2.uninstall()
        assert h2.active
    finally:
        g29.unpatch_g29_hyena_tc_fft_btchw = orig_unpatch  # type: ignore[assignment]

    h2.uninstall()
    assert not h2.active
    assert m.mfb.causal_best is False
    assert not any(bool(getattr(s, "_g1_save_qkv_spatial_installed", False)) for s in m.modules())
    assert "zero_grad" not in m.__dict__
    assert (id(opt), "zero_grad") not in g29._WRAPPED_ZERO_GRAD_STATE

    # 25-cycle install/uninstall loop -> `0` leaked handles/finalizers
    for _ in range(25):
        hx = g29.install_g29_student(m, enable_hyena_tc_fft_btchw=False)
        hx.uninstall()
    assert len(g29._LIVE_STUDENT_HANDLES) == 0

    # Standalone `IC2` with pre-bound `ic2.__dict__["forward"]`: zero strong-ref cycle, `deepcopy` independence, & `fullgraph=True`!
    ic2 = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=1, fast_v2=True).eval()
    ic2.__dict__["forward"] = DecoderIterCorr2Pass.forward.__get__(ic2, DecoderIterCorr2Pass)
    with g29.install_g29_student(ic2, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
        ic2_copy = copy.deepcopy(ic2)
        f_in = torch.randn((2, 32, 8, 8))
        pm = (torch.rand((1, 1, 32, 32)) > 0.5).float()
        occ = torch.randn((1, 2, 1))
        out_cp, _, _ = ic2_copy(f_in, pm, occ, B=1, T=2)
        assert out_cp.shape == (2, 32, 8, 8)

        comp_ic2 = torch.compile(
            lambda z: ic2(z, pm, occ, B=1, T=2),
            backend="aot_eager",
            fullgraph=True,
        )
        out_c, _, _ = comp_ic2(f_in)
        assert float((out_c - out_cp).abs().max().item()) < 1e-5

    ic2_eph = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=1, fast_v2=True).eval()
    ic2_eph.__dict__["forward"] = DecoderIterCorr2Pass.forward.__get__(ic2_eph, DecoderIterCorr2Pass)
    ic2_wref = weakref.ref(ic2_eph)
    _h_ic2 = g29.install_g29_student(ic2_eph, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False)
    del _h_ic2, ic2_eph
    gc.collect()
    assert ic2_wref() is None, "_G29CausalIC2InstShim leaked a strong reference to owner!"
    g29.drain_g29_gc()


def test_cpu_g1_unpatch_failure_preserves_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from second_opt.vos.models import VOSHybridBlock

    model = nn.Module()
    model.blocks = nn.ModuleList([VOSHybridBlock(d_model=128, d_ff=256, kind="H", l_cache=(2, 8, 8),
                                                film_mode="none", causal_temporal=True)])
    handle = g29.install_g29_student(model)

    def fail(root):
        assert root is model
        raise RuntimeError("G1 unpatch failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(g1, "unpatch_walnut_h4k4_g1_fusions", fail)
            with pytest.raises(RuntimeError, match="G1 unpatch failed"):
                handle.uninstall()
            assert handle.active and handle._token in g29._G1_VOS_ROOT_OWNERS[id(model)][2]
    finally:
        handle.uninstall()
    assert id(model) not in g29._G1_VOS_ROOT_OWNERS
    assert not any(getattr(m, "_g1_save_qkv_spatial_installed", False) for m in model.modules())


def test_cpu_qm_zero_grad_restoration_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _DDPQMTop()
    original = model.zero_grad
    model.zero_grad = original
    handle = g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False)
    shim = model.zero_grad
    setter = type(model).__setattr__

    def fail_restore(obj, name, value):
        if obj is model and name == "zero_grad":
            raise RuntimeError("zero_grad restoration failed")
        setter(obj, name, value)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(type(model), "__setattr__", fail_restore)
            with pytest.raises(RuntimeError, match="zero_grad restoration failed"):
                handle.uninstall()
            assert handle.active and model.zero_grad is shim
            assert g29._WRAPPED_ZERO_GRAD_STATE[id(model), "zero_grad"][1] is shim
    finally:
        handle.uninstall()
    assert model.zero_grad == original
    assert (id(model), "zero_grad") not in g29._WRAPPED_ZERO_GRAD_STATE
    assert id(model) not in g29._QM_CONTROLLERS


@pytest.mark.parametrize("rollback_failure", [False, True])
def test_cpu_qm_partial_registration_rolls_back(monkeypatch: pytest.MonkeyPatch, rollback_failure: bool) -> None:
    model = nn.Sequential(_DDPQMTop())
    refiner = model[0].qm_refiner
    original = vars(nn.Parameter).get("grad")
    handles = set(g29._LIVE_STUDENT_HANDLES)

    def fail_registration(hook):
        assert refiner.weight._post_accumulate_grad_hooks
        raise RuntimeError("QM registration failed")

    def fail_restore(shim, obj):
        raise RuntimeError("QM rollback failed")

    with monkeypatch.context() as patch:
        patch.setattr(refiner.bias, "register_post_accumulate_grad_hook", fail_registration)
        if rollback_failure:
            patch.setattr(g29._G29MethodPreHookShim, "restore_on", fail_restore)
        with pytest.raises(RuntimeError, match="QM rollback failed" if rollback_failure else "QM registration failed"):
            g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False)
    if rollback_failure:
        assert g29.uninstall_g29_student(model)
    assert not refiner.weight._post_accumulate_grad_hooks
    for mod in (model, model[0], refiner):
        assert not mod._forward_pre_hooks and not mod._forward_hooks
        assert "zero_grad" not in vars(mod)
        assert (id(mod), "zero_grad") not in g29._WRAPPED_ZERO_GRAD_STATE
    assert id(model) not in g29._QM_CONTROLLERS and id(model) not in g29._STUDENT_INSTALL_STACK
    assert set(g29._LIVE_STUDENT_HANDLES) == handles
    assert vars(nn.Parameter).get("grad") is original
    with g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False):
        assert len(refiner.weight._post_accumulate_grad_hooks) == 1


@pytest.mark.parametrize("optimizer_hook", [False, True])
def test_cpu_qm_hook_removal_retries(monkeypatch: pytest.MonkeyPatch, optimizer_hook: bool) -> None:
    model = _DDPQMTop()
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    handle = g29.install_g29_student(model, optimizer=opt, enable_hyena_tc_fft_btchw=False)
    ctrl = g29._QM_CONTROLLERS[id(model)][1]
    hook = ctrl._optimizer_hooks[handle._token] if optimizer_hook else ctrl._hooks[-1]
    hooks = hook.hooks_dict_ref()

    def fail():
        raise RuntimeError("QM hook removal failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(hook, "remove", fail)
            with pytest.raises(RuntimeError, match="QM hook removal failed"):
                handle.uninstall()
            assert handle.active and hook.id in hooks
    finally:
        handle.uninstall()
    assert hook.id not in hooks and id(model) not in g29._QM_CONTROLLERS


def test_cpu_gc_cleanup_retries_failed_token(monkeypatch: pytest.MonkeyPatch) -> None:
    g29.drain_g29_gc()
    refs = g29._HYENA_SHIM_REFS[0]
    first, second = nn.Linear(1, 1), nn.Linear(1, 1)
    handle = g29.install_g29_student(first)
    other = g29.install_g29_student(second)
    tok, raw_id = handle._token, id(first)
    unpatch = g29.unpatch_g29_hyena_tc_fft_btchw
    calls = 0

    def fail_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient GC cleanup failure")
        return unpatch()

    monkeypatch.setattr(g29, "unpatch_g29_hyena_tc_fft_btchw", fail_once)
    del first
    gc.collect()
    del second
    gc.collect()
    with pytest.raises(RuntimeError, match="transient GC cleanup failure"):
        g29.drain_g29_gc()
    assert tok in g29._LIVE_STUDENT_HANDLES and tok in g29._STUDENT_INSTALL_STACK[raw_id]
    assert other._token not in g29._LIVE_STUDENT_HANDLES
    assert calls == 2 and g29._HYENA_SHIM_REFS[0] == refs + 1
    assert g29.drain_g29_gc() == 1
    assert g29.drain_g29_gc() == 0
    assert not handle.active and raw_id not in g29._STUDENT_INSTALL_STACK
    assert calls == 3 and g29._HYENA_SHIM_REFS[0] == refs


def _run_cpu_triton_staircase_checks() -> None:
    # At normal LSE the two dominant keys have |dS| = sqrt(128)/2,
    # well above the 1024-key estimate of 0.354.
    flags = torch.empty((1, 7), dtype=torch.int32)
    lse = torch.tensor([23.14, 23.14, 80., -100., math.nan, math.inf, -math.inf])
    peaks = torch.zeros(7, 4)
    peaks[0, 0] = math.sqrt(128) / 2
    scales = torch.full((7, 3), 0.354 / 448)
    g29._g29_stair_repair_flags_kernel[(7, 1)](lse, peaks, scales, flags, 7, 0, 1, BLOCK=256)
    assert flags.tolist() == [[1, 0, 1, 1, 1, 1, 1]]

    q = torch.ones(1, 2, 1, 128)
    k = torch.ones_like(q)
    k[0, 1, 0, 1] = -1
    q[..., 1] = 0
    v = torch.ones_like(q)
    v[0, 1] = -1
    do = torch.ones_like(q)
    grads = [torch.empty_like(q) for _ in range(3)]
    stats = [torch.empty(2), torch.empty(2)]
    for case in ("equal_scores", "unequal_scores", "constant_v"):
        if case == "unequal_scores":
            k[0, 1, 0, :12] = 0
            v[0, 1] = -0.25
        if case == "constant_v":
            k.fill_(-10)
            v.fill_(0.12345)
        delta = torch.full((2,), math.nan)
        for kv in (False, True):
            g29._g29_stair_repair_kernel[(2, 1, 1)](
                flags, q, k, v, do, delta, torch.ones(4), torch.ones(3), *stats, *grads,
                1, 2, 2, 0, 2, 2, 2, 128 ** -0.5, KV=kv,
            )
        if case == "constant_v":
            assert grads[0].count_nonzero() == grads[1].count_nonzero() == 0
            torch.testing.assert_close(grads[2], do)
        else:
            inputs = [x.transpose(1, 2).requires_grad_() for x in (q, k, v)]
            F.scaled_dot_product_attention(*inputs).sum().backward()
            for got, ref in zip(grads, inputs):
                torch.testing.assert_close(got, ref.grad.transpose(1, 2))

    x = torch.tensor([math.inf, -math.inf, math.nan, 1.0])
    q8, k8, v8 = [torch.empty_like(x, dtype=torch.float8_e4m3fn) for _ in range(3)]
    g29._g29_fp8_quant_per_frame_q_kernel[(1, 1)](
        x, torch.ones(1), q8, 1, 1, 4, 1, 1, Inv_stride=1, Inv_col=0, BLOCK=4,
    )
    g29._g29_fp8_quant_kv_causal_pad128_kernel[(1, 1)](
        x, x, torch.ones(3), k8, v8, 1, 1, 1, 4, 1, 1, BLOCK=4,
    )
    for quant in (q8, k8, v8):
        assert torch.isnan(quant.float()[:3]).all() and quant.float()[-1] == 1


@pytest.mark.skipif(not g29._HAS_TRITON, reason="Triton interpreter unavailable")
def test_cpu_triton_staircase_repair_and_inf_encoding() -> None:
    # Triton sets interpreter mode at import time, so isolate it from other tests.
    subprocess.run(
        [sys.executable, "-B", "-c", f"from {Path(__file__).stem} import _run_cpu_triton_staircase_checks as run; run()"],
        cwd=_HERE, env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "",
                        "PYTHONDONTWRITEBYTECODE": "1"}, check=True, timeout=60,
    )


@pytest.mark.parametrize("length", [127, 128])
def test_cpu_extreme_lse_recomputes_probabilities(length: int) -> None:
    q, k, v = [torch.randn(1, 1, length, 128, dtype=torch.bfloat16) for _ in range(3)]
    args = (1, length, length, 0)
    o, lse, q8, k8, v8, scales = g29.g29_staircase_fp8_attn_fwd_op(q, k, v, *args)
    do = torch.randn_like(o)

    def backward(stats):
        return g29.g29_staircase_fp8_attn_bwd_op(do, q8, k8, v8, o, stats, scales, *args)

    expected = backward(lse)
    lse[..., :5] = torch.tensor([math.nan, math.inf, -math.inf, 1000., -1000.])
    for result, ref in zip(backward(lse), expected):
        torch.testing.assert_close(result, ref, atol=0.002, rtol=0.01)


def test_cpu_extreme_negative_lse_constant_values_zero_score_gradients() -> None:
    q = torch.full((1, 1, 8, 128), 4., dtype=torch.bfloat16)
    k = -q
    v = torch.full_like(q, 0.3)
    v[..., 0] = 1.0  # FP8 scale makes the other components inexact in BF16.
    args = (1, 8, 8, 0)
    out, lse, q8, k8, v8, scales = g29.g29_staircase_fp8_attn_fwd_op(q, k, v, *args)
    assert lse.max() < -75
    do = torch.ones_like(out)
    dq, dk, dv = g29.g29_staircase_fp8_attn_bwd_op(do, q8, k8, v8, out, lse, scales, *args)
    assert dq.count_nonzero() == dk.count_nonzero() == 0
    torch.testing.assert_close(dv, do)


def test_cpu_gdn2_exported_geometry_and_init_storage() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    for mode in (contextlib.nullcontext(), FakeTensorMode()):
        with mode:
            q, k, v = [torch.randn(1, 6, 2, 16) for _ in range(3)]
            gates = [torch.rand(1, 2, 2, 16) for _ in range(3)]
            args = (q, k, v, torch.rand(1, 2, 3, 2), *gates,
                    torch.ones(16), torch.ones(2), torch.empty(1), torch.empty(1))
            init = torch.randn(1, 2, 16, 16)
            fwd = g29.g29_causal_gdn2_core_fwd_op
            bwd = g29.g29_causal_gdn2_core_bwd_op
            out, state, rq, rk, G, U, states, ro, eff = fwd(*args, init, True, 0, 2, 3, 2, False, 1e-6)
            if not isinstance(mode, FakeTensorMode):
                torch.testing.assert_close(eff, init)
                assert init.data_ptr() != eff.data_ptr()
            for shape in ((1, 1, 16, 16), (2, 2, 16, 16), (1, 2, 1, 16), (1, 2, 16, 1), (2, 16, 16)):
                bad = torch.randn(shape)
                with pytest.raises(ValueError, match="initial_state"):
                    fwd(*args, bad, True, 0, 2, 3, 2, False, 1e-6)
                with pytest.raises(ValueError, match="initial_state"):
                    bwd(out, state, True, *args, rq, rk, G, U, states, state, ro, bad, True, 0, 2, 3, 2, False, 1e-6)
            for geom in ((1, 2, 3, 2), (0, 2, 3, 1), (0, 2, 3, 3), (-2, 2, 4, 2),
                         (6, 0, 3, 2), (6, 2, 0, 2)):
                with pytest.raises(ValueError, match="Causal GDN2"):
                    fwd(*args, init, True, *geom, False, 1e-6)
                with pytest.raises(ValueError, match="Causal GDN2"):
                    bwd(out, state, True, *args, rq, rk, G, U, states, state, ro, eff, True, *geom, False, 1e-6)


@pytest.mark.parametrize("fake", [False, True])
def test_cpu_gdn2_core_operand_validation(fake: bool) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    fwd = g29.g29_causal_gdn2_core_fwd_op
    bwd = g29.g29_causal_gdn2_core_bwd_op
    with FakeTensorMode() if fake else contextlib.nullcontext():
        # A prefix creates a live eff_init even without an explicit initial state.
        q = torch.zeros(1, 7, 2, 16)
        gate = torch.ones(1, 2, 2, 16)
        common = dict(
            q_all=q, k_all=q, v_all=q, sqrt_pi=torch.ones(1, 2, 3, 2),
            a_t=gate, sb_t=gate, w_t=gate, o_norm_w=torch.ones(16), d_skip=torch.ones(2),
            cos=torch.ones(6, 8), sin=torch.zeros(6, 8), has_init=False, R=1, T=2, N=3,
            n_fwd_heads=2, use_rope=True, rms_norm_eps=1e-6,
        )
        forward = dict(common, init_state=torch.empty(1))
        out, state, rq, rk, G, U, states, ro, eff = fwd(**forward)
        backward = dict(
            common, dy_4d=out, dS_fin_ext=state, has_dS_fin_ext=True,
            rstd_q=rq, rstd_k=rk, G=G, U=U, S_all=states, S_final=state, rstd_o=ro, eff_init=eff,
        )
        bwd(**dict(backward, has_dS_fin_ext=False, dS_fin_ext=torch.empty(1)))
        for name in ("dy_4d", "dS_fin_ext", "rstd_q", "rstd_k", "rstd_o", "G", "U", "S_all", "S_final", "eff_init"):
            value = backward[name]
            invalid = [value.new_zeros(()).expand_as(value), value.new_empty((*value.shape, 2))[..., 0]]
            if value.shape[0] == 1:
                # PyTorch considers a zero stride on a singleton dimension contiguous.
                invalid.append(value.as_strided(value.shape, (0, *value.stride()[1:])))
            for bad in invalid:
                with pytest.raises(ValueError, match=f"{name}.*contiguous"):
                    bwd(**{**backward, name: bad})
        for op, inputs in ((fwd, forward), (bwd, backward)):
            for name, value in inputs.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if name != "init_state":
                    with pytest.raises(ValueError, match=name):
                        op(**{**inputs, name: value.unsqueeze(0)})
                    if name != "q_all":
                        with pytest.raises(ValueError, match=name):
                            op(**{**inputs, name: value[..., :-1]})
                if not fake:
                    with pytest.raises(ValueError, match="device mismatch"):
                        op(**{**inputs, name: torch.empty_like(value, device="meta")})


def test_cpu_gdn2_core_storage_extent() -> None:
    q = torch.zeros(1, 6, 2, 16)
    gate = torch.ones(1, 2, 2, 16)
    args = (q, q, q, torch.ones(1, 2, 3, 2), gate, gate, gate, torch.ones(16), torch.ones(2),
            torch.ones(6, 8), torch.zeros(6, 8))
    init = torch.zeros(1, 2, 16, 16)
    meta = (True, 0, 2, 3, 2, True, 1e-6)
    fwd = g29.g29_causal_gdn2_core_fwd_op
    bwd = g29.g29_causal_gdn2_core_bwd_op
    out, state, rq, rk, G, U, states, ro, eff = fwd(*args, init, *meta)
    for op, inputs in (
        (fwd, (*args, init, *meta)),
        (bwd, (out, state, True, *args, rq, rk, G, U, states, state, ro, eff, *meta)),
    ):
        for i, value in enumerate(inputs):
            if isinstance(value, torch.Tensor):
                short = torch.empty_like(value)
                short.untyped_storage().resize_(short.nbytes - 1)
                with pytest.raises(ValueError, match="required storage"):
                    op(*inputs[:i], short, *inputs[i + 1:])


def test_cpu_gdn2_singleton_expanded_initial_state_backward() -> None:
    q = torch.randn(1, 6, 2, 16)
    gate = torch.rand(1, 2, 2, 16)
    init = torch.randn(2, 16, 16, requires_grad=True)
    expanded = init.expand(2, -1, -1, -1)[:1]
    assert expanded.stride() == (0, 256, 16, 1)

    def run(initial):
        out, state, *_, eff = g29.g29_causal_gdn2_core_fwd_op(
            q, q, q, torch.ones(1, 2, 3, 2), gate, gate, gate, torch.ones(16), torch.ones(2),
            torch.empty(1), torch.empty(1), initial, True, 0, 2, 3, 2, False, 1e-6,
        )
        assert eff.is_contiguous() and 0 not in eff.stride()
        grad, = torch.autograd.grad(out.sum() + state.sum(), init)
        return out, state, grad

    torch.testing.assert_close(run(expanded), run(init.unsqueeze(0)))


def test_cpu_gdn2_sum_backward_materializes_dense_gradients() -> None:
    # A one-frame scan can also produce a transposed rstd_o in the CPU reference.
    q = torch.randn(1, 3, 2, 16, requires_grad=True)
    gate = torch.ones(1, 1, 2, 16)
    out, state = g29.g29_causal_gdn2_core_fwd_op(
        q, q, q, torch.ones(1, 1, 3, 2), gate, gate, gate, torch.ones(16), torch.ones(2),
        torch.empty(1), torch.empty(1), torch.empty(1), False, 0, 1, 3, 2, False, 1e-6,
    )[:2]
    grads = (torch.ones_like(out), torch.ones_like(state))
    dense, = torch.autograd.grad((out, state), q, grads, retain_graph=True)
    for views in (
        tuple(g.as_strided(g.shape, (0, *g.stride()[1:])) for g in grads),
        tuple(torch.ones(*g.shape, 2)[..., 0] for g in grads),
    ):
        actual, = torch.autograd.grad((out, state), q, views, retain_graph=True)
        torch.testing.assert_close(actual, dense)
    (out.sum() + state.sum()).backward()
    torch.testing.assert_close(q.grad, dense)


@pytest.mark.parametrize("retain", [True, False])
def test_cpu_qm_grad_queries_do_not_consume_stash(retain: bool) -> None:
    model = _DDPQMTop()
    x = torch.randn(4, 6)
    p = model.qm_refiner.weight
    with g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False):
        model(x).sum().backward()
        first = p.grad.clone()
        loss = model(x).sum() * 3
        ctrl = g29._QM_CONTROLLERS[id(model)][1]
        saved = ctrl._stash[id(p)]
        query, = torch.autograd.grad(loss, p, retain_graph=retain)
        torch.testing.assert_close(query, 3 * first)
        assert ctrl._stash[id(p)] is saved
        torch.testing.assert_close(saved, first)
        torch.testing.assert_close(p.grad, first)
        (loss if retain else model(x).sum() * 3).backward()
        assert id(p) not in ctrl._stash
        torch.testing.assert_close(p.grad, 4 * first)


@pytest.mark.parametrize("inplace", [False, True])
def test_cpu_qm_manual_grad_accumulation(inplace: bool) -> None:
    model = _DDPQMTop()
    x = torch.randn(2, 6)
    p = model.qm_refiner.bias
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    before = p.detach().clone()
    with g29.install_g29_student(model, optimizer=opt, enable_hyena_tc_fft_btchw=False):
        model(x).sum().backward()
        for factor in (2, 4):
            grad, = torch.autograd.grad(model(x).sum() * factor, p)
            if inplace:
                p.grad.add_(grad)
            else:
                p.grad = p.grad + grad
        opt.step()
        torch.testing.assert_close(p.grad, torch.full_like(p, 14.0))
        torch.testing.assert_close(p, before - 14.0)


@pytest.mark.parametrize("use_scaler", [False, True])
def test_cpu_qm_replay_before_unscale_and_clip(use_scaler: bool) -> None:
    from torch.nn.utils import clip_grad_norm_

    model = _DDPQMTop()
    p = model.qm_refiner.bias
    before = p.detach().clone()
    opt = torch.optim.SGD([p], lr=1.0)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, enabled=use_scaler)
    x = torch.randn(2, 6)
    with g29.install_g29_student(model, optimizer=opt, enable_hyena_tc_fft_btchw=False):
        scaler.scale(model(x).sum()).backward()
        pool = p.grad
        replay, = torch.autograd.grad(scaler.scale(1.5 * model(x).sum()), p)
        pool.copy_(replay)
        p.grad = pool
        # No explicit finalize, intervening forward, or grad read.
        if use_scaler:
            scaler.unscale_(opt)
            torch.testing.assert_close(p.grad, torch.full_like(p, 5.0))
        norm = clip_grad_norm_([p], 2.0)
        torch.testing.assert_close(norm, torch.tensor(10.0))
        scaler.step(opt)
        torch.testing.assert_close(p.grad, torch.ones_like(p))
        torch.testing.assert_close(p, before - 1.0)


@pytest.mark.parametrize("use_scaler", [False, True])
@pytest.mark.parametrize("first_reader", ["clip", "finalize", "step"])
def test_cpu_qm_distinct_replay_pools(use_scaler: bool, first_reader: str) -> None:
    model = _DDPQMTop()
    p = model.qm_refiner.bias
    opt = torch.optim.SGD([p], lr=1.0)
    before = p.detach().clone()
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, enabled=use_scaler)
    pools = {t: torch.empty_like(p) for t in (16, 8)}
    with g29.install_g29_student(model, optimizer=opt, enable_hyena_tc_fft_btchw=False):
        for t, factor in ((16, 2), (8, 3)):
            loss = model(torch.randn(1, t, 6)).sum() * (factor / t)
            grad, = torch.autograd.grad(scaler.scale(loss), p)
            pools[t].copy_(grad)
            p.grad = pools[t]
        if first_reader == "finalize":
            assert g29.finalize_g29_qm_grads(model)
        if first_reader != "step":
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_([p], max_norm=100.0)
            torch.testing.assert_close(norm, torch.tensor(10.0))
        scaler.step(opt)
        torch.testing.assert_close(p.grad, torch.full_like(p, 5.0))
        torch.testing.assert_close(p, before - 5.0)


@pytest.mark.parametrize("use_scaler", [False, True])
@pytest.mark.parametrize("between_forwards", [False, True])
def test_cpu_qm_interleaved_replay_and_native(use_scaler: bool, between_forwards: bool) -> None:
    model = _DDPQMTop()
    p = model.qm_refiner.bias
    opt = torch.optim.SGD([p], lr=1.0)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, enabled=use_scaler)
    x = torch.randn(1, 6)
    with g29.install_g29_student(model, optimizer=opt, enable_hyena_tc_fft_btchw=False):
        scaler.scale(2 * model(x).sum()).backward()
        pool = p.grad
        replay, = torch.autograd.grad(scaler.scale(3 * model(x).sum()), p)
        pool.copy_(replay)
        p.grad = pool
        native = model(x) if between_forwards else p
        scaler.scale(7 * native.sum()).backward()
        if between_forwards:
            model(x)
        pool.fill_(5 * scaler.get_scale())
        p.grad = pool.detach()
        # The first read of the newly published pool may come from unscale or clipping.
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_([p], max_norm=100.0)
        torch.testing.assert_close(norm, torch.tensor(34.0))
        torch.testing.assert_close(p.grad, torch.full_like(p, 17.0))


def test_cpu_qm_grad_reader_scope_and_storage_offset() -> None:
    original = vars(nn.Parameter).get("grad")
    first, second = _DDPQMTop(), _DDPQMTop()
    second.qm_refiner = first.qm_refiner
    p = first.qm_refiner.bias
    unrelated = nn.Parameter(torch.zeros_like(p))
    pool = torch.full((2, p.numel()), 2.0)
    with g29.install_g29_student(first, enable_hyena_tc_fft_btchw=False):
        with g29.install_g29_student(second, enable_hyena_tc_fft_btchw=False):
            unrelated.grad = pool[0]
            del unrelated.grad
            assert unrelated.grad is None
        p.grad = pool[0]
        first(torch.randn(2, 6))
        unrelated.grad = pool[0].fill_(3)
        assert unrelated.grad is not None and unrelated.grad.eq(3).all()
        p.grad = pool[0]
        torch.testing.assert_close(p.grad, torch.full_like(p, 5.0))
        # A replacement in a disjoint slice already includes the accumulation.
        replacement = pool[1].fill_(7)
        p.grad = replacement
        g29.finalize_g29_qm_grads(first)
        assert p.grad is replacement
    assert vars(nn.Parameter).get("grad") is original


@pytest.mark.parametrize("publish", ["original", "view", "detach"])
@pytest.mark.parametrize("next_op", ["finalize", "forward", "native"])
def test_cpu_qm_replay_alias_and_native_accumulation(publish: str, next_op: str) -> None:
    model = _DDPQMTop()
    p = model.qm_refiner.bias
    x = torch.randn(2, 6)
    with g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False):
        pool = torch.full_like(p, 2.0)
        p.grad = pool
        model(x)
        pool.fill_(3.0)
        p.grad = {"original": pool, "view": pool.view_as(p), "detach": pool.detach()}[publish]
        del pool
        if next_op == "native":
            (7 * p.sum()).backward()
        elif next_op == "forward":
            model(x)
        g29.finalize_g29_qm_grads(model)
        expected = 12.0 if next_op == "native" else 5.0
        torch.testing.assert_close(p.grad, torch.full_like(p, expected))


@pytest.mark.parametrize("next_forward", [False, True])
def test_cpu_qm_unwrapped_replay_with_initialized_group(next_forward: bool) -> None:
    # Register PyTorch's in-process backend so this also runs without sockets.
    from torch.testing._internal.distributed import multi_threaded_pg

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        unrelated = nn.parallel.DistributedDataParallel(nn.Linear(2, 2), gradient_as_bucket_view=True)
        model = _DDPQMTop()
        x = torch.randn(2, 6)
        bias = model.qm_refiner.bias
        with g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False):
            model(x).sum().backward()
            pool = bias.grad
            model.skip_bias = True
            model(x).sum().backward()
            pool.fill_(3.0)
            bias.grad = pool
            if next_forward:
                model(x)
            g29.finalize_g29_qm_grads(model)
            torch.testing.assert_close(bias.grad, torch.full_like(bias, 5.0))
            # An active reducer for another model must not suppress a pool switch.
            with unrelated._inside_ddp_forward():
                model(x)
            bias.grad = torch.full_like(bias, 7.0)
            torch.testing.assert_close(bias.grad, torch.full_like(bias, 12.0))
    finally:
        dist.destroy_process_group()
        multi_threaded_pg.ProcessLocalGroup.reset()


def test_cpu_qm_freeze_after_publication_keeps_other_leaves() -> None:
    model = _DDPQMTop()
    x = torch.randn(2, 6)
    frozen, active = model.qm_refiner.bias, model.qm_refiner.weight
    unused = nn.Parameter(torch.zeros(1))
    model.qm_refiner.register_parameter("unused", unused)
    pool = torch.tensor([2.0])
    with g29.install_g29_student(model, enable_hyena_tc_fft_btchw=False):
        model(x).sum().backward()
        unused.grad = pool
        loss = model(x).sum()
        ctrl = g29._QM_CONTROLLERS[id(model)][1]
        saved = ctrl._stash[id(frozen)]
        expected = saved.clone()
        frozen.requires_grad_(False)
        loss.backward()
        assert id(active) not in ctrl._stash
        assert ctrl._stash[id(frozen)] is saved
        pool.fill_(3.0)
        unused.grad = pool
        g29.finalize_g29_qm_grads(model)
        assert frozen.grad is saved
        torch.testing.assert_close(frozen.grad, expected)
        torch.testing.assert_close(unused.grad, torch.tensor([5.0]))


@pytest.mark.parametrize("finalize", [False, True])
def test_cpu_qm_unbound_zero_grad_after_query(finalize: bool) -> None:
    model = _DDPQMTop()
    x = torch.randn(1, 6)
    p = model.qm_refiner.bias
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    with g29.install_g29_student(model, optimizer=None, enable_hyena_tc_fft_btchw=False):
        (model(x).sum() * 2).backward()
        torch.autograd.grad(model(x).sum(), p)
        opt.zero_grad(set_to_none=True)
        if finalize:
            g29.finalize_g29_qm_grads(model)
            assert p.grad is None
        (model(x).sum() * 7).backward()
        torch.testing.assert_close(p.grad, torch.full_like(p, 7.0))


def test_cpu_non_lifo_instance_methods_and_distinct_optimizers() -> None:
    from second_opt.vos.models import DecoderIterCorr2Pass, VOSHybridBlock

    model = nn.Module()
    model.block = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(2, 4, 4),
                                 film_mode="none", causal_temporal=True)
    model.ic = DecoderIterCorr2Pass(d4=32, c_corr=16, radius=1, fast_v2=True)
    model.qm_refiner = nn.Linear(4, 4)
    model.ic.forward = model.ic.forward
    ic_orig = model.ic.forward
    mask_orig = model.block._get_block_causal_mask
    for mask_fn in (mask_orig, lambda *a, **kw: mask_orig(*a, **kw)):
        model.block._get_block_causal_mask = mask_fn
        opt_a, opt_b = [torch.optim.SGD(model.parameters(), lr=0.1) for _ in range(2)]
        with contextlib.ExitStack() as stack:
            a, b = [stack.enter_context(g29.install_g29_student(
                model, optimizer=opt, enable_hyena_tc_fft_btchw=False, enable_g1_seam_fusions=False,
            )) for opt in (opt_a, opt_b)]
            a.uninstall()
            assert model.ic.forward.live and model.block._get_block_causal_mask.live
            assert "zero_grad" not in vars(opt_a) and not opt_a._optimizer_step_pre_hooks
            assert "zero_grad" in vars(opt_b) and opt_b._optimizer_step_pre_hooks
            b.uninstall()
        assert vars(model.ic)["forward"] == ic_orig
        assert vars(model.block)["_get_block_causal_mask"] == mask_fn
        assert "zero_grad" not in vars(opt_b) and not opt_b._optimizer_step_pre_hooks


def test_cpu_g29_benchmark_finite_inputs_and_mixed_kd_gates() -> None:
    good = {"p": torch.ones(2)}
    for bad in (math.nan, math.inf, -math.inf):
        corrupt = {"p": torch.tensor([1.0, bad])}
        for a, b in ((good, corrupt), (corrupt, good), ({}, corrupt), (corrupt, {})):
            with pytest.raises(AssertionError, match="Nonfinite.*p"):
                g29.validate_g29_parity_inputs(a, b)
    g29.validate_g29_parity_inputs(good, good)
    for batch in (2, 4):
        masks = torch.randn(batch, 16, 1, 16, 16)
        occ = torch.zeros(batch, 16, 1)
        target, ignore = g29.g29_kd_benchmark_targets(masks, torch.rand_like(masks) < 0.03)
        # The B300 tree predates self_kd. Verify the target mix on both trees.
        visible = target[:, 1:].bool().flatten(3).any(-1)
        assert visible.float().mean().item() == pytest.approx(0.8)
        assert not ignore[:, 5::5].any()
        assert target[:, 4::5].float().mean() < 0.1
        if importlib.util.find_spec("second_opt.vos.self_kd") is None:
            continue
        from second_opt.vos import self_kd as skd

        cfg = skd.SelfKDConfig(weight=0.5, teacher_ckpt="test", mask_weight=1.0, occ_weight=0.1,
                               feat_weight=0.0, iou_ramp_lo=0.10, iou_ramp_hi=0.30, occ_vis_min=0.20)
        loss, metrics = skd.compute_self_kd_loss(
            -masks, masks, target, cfg=cfg, student_occ_logits=occ, teacher_occ_logits=occ,
            ignore_pixel_mask=ignore, sync_ddp_denoms=False,
        )
        assert torch.isfinite(loss)
        for key in ("kd_mask_gate_frac", "kd_occ_gate_frac"):
            assert 0.5 < metrics[key].item() < 0.99


def test_cpu_prefetch_gc_consumption_and_foreign_stream_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    teacher = Mock(model=nn.Linear(2, 2))
    x = torch.randn(2, 2)
    teacher.forward_teacher.return_value = ({"mask_logits": x}, None)
    for action in ("reset", "close", None):
        pref = g29.G29AsyncTeacherPrefetcher(teacher)
        future = pref.submit(x, x)
        if action:
            getattr(pref, action)()
            with pytest.raises(RuntimeError):
                future.wait()
        del pref
        gc.collect()
        assert future._pref_ref() is None
        with pytest.raises(RuntimeError, match="closed"):
            future.wait()

    pref = g29.G29AsyncTeacherPrefetcher(teacher)
    fut = pref.submit(x, x)
    dev = torch.device("cuda", 0)
    producer, consumer, release = [Mock(cuda_stream=i) for i in (1, 2, 3)]
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: producer)
    monkeypatch.setattr(g29, "_is_capturing", lambda _: False)
    ready = g29._cache_producer(dev)
    g29._wait_for_cache((x,), dev, ready)
    producer.wait_event.assert_not_called()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: consumer)
    cache = g29._G29TeacherMoECache()
    w1, w2 = Mock(device=dev), Mock(device=dev)
    monkeypatch.setattr(cache, "_weight_sig", lambda w: (id(w),))
    cache._linear_2d[id(w1)] = ((id(w1),), (x, x), ready)
    cache._experts_3d[id(w1) ^ (id(w2) << 1)] = (((id(w1),), (id(w2),)), (x, x, x, x), ready)
    assert cache.get_or_quant_linear_2d(w1)[0] is x
    consumer.wait_event.assert_called_once_with(producer.record_event.return_value)
    consumer.wait_event.reset_mock()
    assert cache.get_or_quant_experts_3d(w1, w2)[0] is x
    consumer.wait_event.assert_called_once_with(producer.record_event.return_value)
    fut._dev, fut._ready_ev, fut._consumed_ev = dev, Mock(), Mock()
    fut.wait()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: release)
    fut.mark_consumed()
    fut.mark_consumed()
    fut._consumed_ev.record.assert_called_once_with(consumer)
    with pytest.raises(RuntimeError, match="consumed"):
        fut.wait()
    pref.close()


def test_cpu_capture_misses_foreign_mxfp8_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock
    from second_opt.vos import fp8_linear
    from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as gmm

    dev = torch.device("cuda", 0)
    stream = Mock(cuda_stream=10)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(g29, "_is_capturing", lambda _: True)
    cache = g29._G29TeacherMoECache()
    monkeypatch.setattr(cache, "_weight_sig", lambda w: (id(w), 0))
    linear, w1, w2 = [Mock(device=dev, is_cuda=True) for _ in range(3)]
    linear.detach.return_value = torch.ones(2, 2)
    w1.detach.return_value = w2.detach.return_value = torch.ones(2, 2, 2)
    stale = torch.zeros(1)
    ready = (10, Mock())
    cache._linear_2d[id(linear)] = (cache._weight_sig(linear), (stale,) * 2, ready)
    cache._experts_3d[id(w1) ^ (id(w2) << 1)] = (
        (cache._weight_sig(w1), cache._weight_sig(w2)), (stale,) * 4, ready,
    )
    assert cache.get_or_quant_linear_2d(linear)[0] is stale
    assert cache.get_or_quant_experts_3d(w1, w2)[0] is stale
    stream.cuda_stream = 20

    def quant(x, *args, **kwargs):
        return x, x, None, None

    monkeypatch.setattr(fp8_linear, "_exec_mxfp8_quant_swizzled", quant)
    monkeypatch.setattr(gmm, "_quantize_weights_mxfp8_3d", quant)
    assert all(t.eq(1).all() for t in cache.get_or_quant_linear_2d(linear))
    assert all(t.eq(1).all() for t in cache.get_or_quant_experts_3d(w1, w2))
    stream.wait_event.assert_not_called()
    stream.cuda_stream = 10
    assert cache.get_or_quant_linear_2d(linear)[0] is stale
    assert cache.get_or_quant_experts_3d(w1, w2)[0] is stale


def test_cpu_prefetch_wait_keeps_cuda_slot_until_consumed(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    teacher = Mock(model=nn.Linear(1, 1))
    teacher.forward_teacher.side_effect = lambda x, *a, **kw: ({"mask_logits": x}, x + 10)
    consumer, producer = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: consumer)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(g29, "_is_capturing", lambda _: False)
    with g29.G29AsyncTeacherPrefetcher(teacher) as pref:
        pref.device, pref.teacher_stream = torch.device("cuda", 0), producer
        pref._input_events, pref._ready_events, pref._consumed_events = [[Mock(), Mock()] for _ in range(3)]
        x = torch.ones(1)
        first = pref.submit(x, x)
        out, feat = first.wait()
        second = pref.submit(2 * x, x)
        second.wait()
        with pytest.raises(RuntimeError, match="mark_consumed"):
            pref.submit(3 * x, x)
        assert out["mask_logits"].item() == 1 and feat.item() == 11
        first._consumed_ev.record.assert_not_called()
        first.mark_consumed()
        first._consumed_ev.record.assert_called_once_with(consumer)
        third = pref.submit(3 * x, x)
        producer.wait_event.assert_called_with(first._consumed_ev)
        reused, _ = third.wait()
        assert reused["mask_logits"].data_ptr() == out["mask_logits"].data_ptr()
        assert reused["mask_logits"].item() == 3
        second.mark_consumed()
        third.mark_consumed()


@pytest.mark.parametrize("namespace", [__name__, "gb300_speedup_lab.custom", "second_opt.vos.custom"])
def test_cpu_teacher_mutable_hook_bypasses_graph_and_prompt_aliases(monkeypatch: pytest.MonkeyPatch, namespace: str) -> None:
    class Decoder(nn.Module):
        def forward(self, taps):
            return taps[-1]

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Decoder()

        def forward(self, frames, prompt_mask, **kwargs):
            return {"mask_logits": self.decoder([frames + prompt_mask])}

    model = Model()
    teacher = g29.build_g29_fast_fv3_teacher_v2(model, use_compile=False, use_cudagraph=True, capture_feat_tap=True)
    base = g29._g28a1.G28FastFlagshipV3Teacher
    run = base._run_core
    graph_enabled = []

    def observe(self, *args, **kwargs):
        graph_enabled.append(self.use_cudagraph)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(base, "_run_core", observe)
    x = torch.ones(1)
    state = {"scale": 2}

    def scale_output(mod, args, out):
        return out * state["scale"]

    scale_output.__module__ = namespace
    try:
        with model.decoder.register_forward_hook(scale_output):
            first, _ = teacher.forward_teacher(frames=x, prompt_in=x)
            state["scale"] = 5
            second, _ = teacher.forward_teacher(frames=x, prompt_mask=x)
            assert first["mask_logits"].item() == 4 and second["mask_logits"].item() == 10
            assert graph_enabled == [False, False]
        def observer(mod, args):
            pass

        observer._g28a_observer = None
        with model.decoder.register_forward_pre_hook(observer):
            teacher.forward_teacher(x, x)
            assert graph_enabled[-1] is True

        from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import _FeatTap

        phase7 = _FeatTap()
        with phase7.install(model):
            for frames in (x, 3 * x):
                teacher.forward_teacher(frames, x)
                assert graph_enabled[-1] is False
                torch.testing.assert_close(phase7.pop().float(), frames + x)
        assert teacher.use_cudagraph
        from gb300_speedup_lab.walnut_h4k4_lab.g20_phase9_live_kd_bridge import _TapsGrab

        grab = _TapsGrab()
        with model.decoder.register_forward_pre_hook(grab, with_kwargs=True):
            teacher.forward_teacher(x, x)
            assert graph_enabled[-1] is False
            torch.testing.assert_close(grab.pop()[-1].float(), x + x)
        # Only the FV3 source tree ships this additional decoder observer.
        if importlib.util.find_spec("second_opt.vos.self_kd") is not None:
            from second_opt.vos.self_kd import _DecoderTapCapture

            with contextlib.closing(_DecoderTapCapture(model, require_grad_enabled=False)) as ext_cap:
                ext_cap.activate()
                teacher.forward_teacher(x, x)
                assert graph_enabled[-1] is False
                torch.testing.assert_close(ext_cap.pop().float(), x + x)
        _, tap = teacher.forward_teacher(x, x)
        torch.testing.assert_close(tap.float(), x + x)
        assert graph_enabled[-1] is True
        with pytest.raises(TypeError, match="exactly one"):
            teacher.forward_teacher(x, prompt_in=x, prompt_mask=x)
        with pytest.raises(TypeError, match="exactly one"):
            teacher.forward_teacher(x)
    finally:
        teacher.close()


def test_cpu_teacher_cached_signature_tracks_wave13_flags() -> None:
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as wave13
    from second_opt.vos.fp8_linear import FP8Linear

    model = nn.Sequential(FP8Linear(16, 16))
    teacher = g29.build_g29_fast_fv3_teacher_v2(model, use_compile=False, use_cudagraph=False)
    try:
        wave13.patch_trunk_wave13_mxfp8_sm103(model)
        teacher._cudagraphs["test"] = object()
        enabled = teacher._dependency_signature()
        ok, quick = teacher._quick_param_buf_prim_sig()
        assert ok and teacher._g29_fast_sig_pair == (quick, enabled)
        assert wave13.set_wave13_mxfp8_enabled(model, False) == 1
        cached = teacher._dependency_signature()
        assert teacher._quick_param_buf_prim_sig() != (ok, quick)
        teacher._g29_fast_sig_pair = None
        assert cached == teacher._dependency_signature() != enabled
        wave13.set_wave13_mxfp8_enabled(model, True)
        assert teacher._dependency_signature() == enabled
    finally:
        teacher._cudagraphs.clear()
        wave13.unpatch_trunk_wave13_mxfp8_sm103(model)
        teacher.close()


def test_cpu_teacher_hooks_cache_eval_and_batched_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout())
    teacher = g29.build_g29_fast_fv3_teacher_v2(model, use_compile=False, use_cudagraph=False)
    try:
        teacher._cudagraphs["test"] = object()
        sig = teacher._dependency_signature()
        ok, quick = teacher._quick_param_buf_prim_sig()
        assert ok
        for register in (model[0].register_forward_pre_hook, model[1].register_forward_hook,
                         nn.modules.module.register_module_forward_hook,
                         nn.modules.module.register_module_forward_pre_hook):
            with register(lambda *args: None):
                assert teacher._dependency_signature() != sig
                assert teacher._quick_param_buf_prim_sig() != (ok, quick)
            assert teacher._dependency_signature() == sig

        teacher._g29_moe_cache._linear_2d[1] = ((), (torch.ones(1), torch.ones(1)), (0, None))
        report = teacher.invalidate_caches(refresh_shadows=False, clear_cudagraphs=False)
        assert report["cleared_g29_moe"] == 1 and teacher._g29_moe_cache.num_entries == 0
        teacher._cudagraphs.clear()
        teacher.use_static_mxfp8 = False
        assert not g29._teacher_mxfp8_enabled(teacher)
        teacher.use_static_mxfp8 = True
        assert g29._teacher_mxfp8_enabled(teacher)
        with torch.inference_mode():
            model.register_buffer("unversioned", torch.ones(1))
        assert not g29._teacher_mxfp8_enabled(teacher)

        def run_core(frames, prompt, **kwargs):
            assert not model[1].training
            return {"mask_logits": frames, "extra": frames + 2, "scalar": torch.tensor(7)}, frames + 3

        monkeypatch.setattr(teacher, "_run_core", run_core)
        model[1].train()
        x = torch.arange(12).reshape(3, 4)
        teacher(x, x)
        assert not model[1].training
        parts = [x[:1], x[1:]]
        for (out, feat), part in zip(teacher.forward_teacher_batched(parts, parts), parts, strict=True):
            assert torch.equal(out["extra"], part + 2) and out["scalar"].item() == 7
            assert torch.equal(feat, part + 3)
    finally:
        teacher._cudagraphs.clear()
        teacher.close()


def test_cpu_teacher_batched_flattened_frames() -> None:
    def forward_teacher(frames, prompts, *, valid_objects):
        flat = frames.flatten(0, 1)
        return {"batch": frames, "flat": flat, "vector": flat[:, 0], "scalar": torch.tensor(7)}, flat + 1

    teacher = SimpleNamespace(forward_teacher=forward_teacher)
    batched = g29.G29FastFlagshipV3TeacherV2.forward_teacher_batched
    frames = torch.arange(24).reshape(3, 4, 2)
    parts = [frames[:1], frames[1:]]
    results = batched(teacher, parts, parts)
    for (out, feat), part in zip(results, parts, strict=True):
        assert torch.equal(out["batch"], part)
        assert torch.equal(out["flat"], part.flatten(0, 1))
        assert torch.equal(feat, part.flatten(0, 1) + 1)
        assert torch.equal(out["vector"], frames.flatten(0, 1)[:, 0])
        assert out["scalar"].item() == 7
    with pytest.raises(ValueError, match="temporal length"):
        batched(teacher, [parts[0], parts[1][:, :3]], parts)
    with pytest.raises(ValueError, match="temporal"):
        batched(teacher, [parts[0], torch.ones(2)], parts)


def test_cpu_gmoe_shared_quant_respects_linear_config() -> None:
    from second_opt.vos.fp8_linear import FP8Config

    gm = nn.Module()
    gm.proj = nn.Linear(32, 64)
    gm.shared = nn.Module()
    gm.shared.fc1 = nn.Linear(32, 128)
    gm.shared.fc2 = nn.Linear(64, 32)
    gm.merge = nn.Linear(64, 32)
    assert g29._can_share_gmoe_x_quant(gm, 8)
    for mod in (gm.proj, gm.shared.fc1, gm.shared.fc2, gm.merge):
        mod.fp8_enabled = False
        assert not g29._can_share_gmoe_x_quant(gm, 8)
        mod.fp8_enabled = True
        for override in (dict(fp8_eval=False), dict(mode="fp8"), dict(min_m=9), dict(min_dim=33),
                         dict(recipe="rowwise", mode="mxfp8")):
            mod.fp8_cfg = SimpleNamespace(**override)
            assert not g29._can_share_gmoe_x_quant(gm, 8)
        mod.fp8_cfg = FP8Config(recipe="mxfp8", fp8_eval=True, min_m=8, min_dim=32, min_in_features=33)
        assert not g29._can_share_gmoe_x_quant(gm, 8)
        mod.fp8_cfg = SimpleNamespace(recipe="mxfp8", mode="fp8", min_m=8, min_dim=32)
        mod.effective_min_dim = 33
        assert not g29._can_share_gmoe_x_quant(gm, 8)
        mod.effective_min_dim = 32
        assert g29._can_share_gmoe_x_quant(gm, 8)


@pytest.mark.parametrize("static_experts", [False, True])
def test_cpu_gmoe_below_min_m_preserves_bf16(monkeypatch: pytest.MonkeyPatch, static_experts: bool) -> None:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as gmm

    gm = VideoGroupedMoE(d_model=128, groups=2, experts_per_group=2, top_k=1, expert_ffn=64, shared_ffn=128).eval()
    gm.proj.fp8_cfg = SimpleNamespace(recipe="mxfp8", min_m=8)
    x = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    owner = nn.Module()
    owner.model = gm
    owner.use_static_mxfp8 = owner.use_shared_gmoe_x_quant = True
    owner.use_static_mxfp8_experts = static_experts
    owner._g29_moe_cache = SimpleNamespace(get_or_quant_experts_3d=lambda *_: (None,) * 4)
    monkeypatch.setitem(g29._G29_TEACHER_GMOE_OWNERS, id(gm), weakref.ref(owner))
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", owner, raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is x))
    monkeypatch.setattr(g29, "_device_is_sm103", lambda _: True)
    # Simulate only the GPU expert kernels. Exercise the real FP32 linears.
    monkeypatch.setattr(gmm, "_has_scaled_grouped_mm_v2", lambda: True)
    monkeypatch.setattr(g29, "_build_padded_route_meta_from_presorted", lambda *a, **kw: SimpleNamespace(offs_pad=None))
    monkeypatch.setattr(gmm, "_gather_mxfp8_padded", lambda t, *a, **kw: (t, t, None, None))
    monkeypatch.setattr(gmm, "_mxfp8_gmm_2d3d", lambda t, *_: t)
    monkeypatch.setattr(gmm, "_swiglu_mxfp8_padded", lambda t, _: (t, t))
    monkeypatch.setattr(gmm, "_combine_out", lambda t, *_: torch.zeros_like(t))
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = gm.shared(x) if static_experts else gm(x)
        actual = g29._exec_teacher_v2_gmoe_forward(type(gm).forward, gm, x)
    assert actual.dtype == x.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected)


def test_cpu_gmoe_observing_hooks() -> None:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    gm = VideoGroupedMoE(d_model=128, groups=2, experts_per_group=2, top_k=1, expert_ffn=64, shared_ffn=128)
    assert not g29._gmoe_has_observing_hooks(gm)
    for mod in (gm.proj, gm.shared, gm.shared.fc1, gm.shared.fc2, gm.experts, gm.merge):
        for register in (mod.register_forward_hook, mod.register_forward_pre_hook):
            with register(lambda *args: None):
                assert g29._gmoe_has_observing_hooks(gm)
    with nn.modules.module.register_module_forward_hook(lambda *args: None):
        assert g29._gmoe_has_observing_hooks(gm)


def test_cpu_teacher_v2_and_prefetcher_lifecycle_ema_depsig_and_rollback() -> None:
    """`#3262 P1-5..7`, `#3264 P1-10..12, P1-15, P2-5/7`, `#3267 P1-C5, P2-C6`: Teacher v2 + CPU Prefetcher contracts."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    h_compat = g29._g28a1.install_g28a_flagship_v3_compat()
    try:
        class _CPUTeacher(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._s15_fp8_sdpa_enabled = False
                self.child = nn.Dropout(p=0.5)
                self.gmoe = VideoGroupedMoE(
                    d_model=128,
                    groups=2,
                    experts_per_group=2,
                    top_k=1,
                    expert_ffn=64,
                    shared_ffn=128,
                )
                self.proj = nn.Linear(3, 128)
                self.head = nn.Linear(128, 1)

            def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, **_kw: Any) -> dict[str, torch.Tensor]:
                _ = prompt_mask
                B, T, _C, H, W = frames.shape
                x = self.proj(frames.mean(dim=(-2, -1)))
                x = self.child(x) + self.gmoe(x)
                m = self.head(x).view(B, T, 1, 1, 1).expand(B, T, 1, H, W)  # zero-stride expanded view!
                occ = self.head(x)
                return {"mask_logits": m, "occ_logits": occ}

        raw_m = _CPUTeacher().train(True)  # deliberately `.train(True)` before passing to Teacher v2!
        ema_src = copy.deepcopy(raw_m).eval()
        with torch.no_grad():
            for p in ema_src.parameters():
                p.add_(0.25)

        t_v2 = g29.build_g29_fast_fv3_teacher_v2(
            raw_m,
            use_static_mxfp8=True,
            use_static_mxfp8_experts=True,
            use_shared_gmoe_x_quant=True,
            enable_hyena_tc_fft_eval=True,
            use_compile=False,
            use_cudagraph=False,
        )
        try:
            # Recursive `.eval()` enforced on init!
            assert not raw_m.training and not raw_m.child.training
            rep_ref = t_v2.refresh_static_fp8_cache()
            assert isinstance(rep_ref, dict)
            rep_inv = t_v2.invalidate_caches(refresh_shadows=True, clear_cudagraphs=True, force_rope=True)
            assert isinstance(rep_inv, dict)

            # `update_from_ema` and `.to()` must succeed without `TypeError` (`#3262 P1-5`)!
            t_v2.update_from_ema(ema_src.state_dict())
            t_v2.to(dtype=torch.float32)

            # `_dependency_signature()` MUST change on every G29 flag, `_s15_fp8_sdpa_enabled`, and nested `.train(True)` (`#3267 P1-C5`)!
            s0 = t_v2._dependency_signature()
            t_v2.use_static_mxfp8_experts = False
            s1 = t_v2._dependency_signature()
            t_v2.use_shared_gmoe_x_quant = False
            s2 = t_v2._dependency_signature()
            t_v2.enable_hyena_tc_fft_eval = False
            s3 = t_v2._dependency_signature()
            raw_m._s15_fp8_sdpa_enabled = True
            s4 = t_v2._dependency_signature()
            raw_m.child.train(True)
            s5 = t_v2._dependency_signature()
            assert len({s0, s1, s2, s3, s4, s5}) == 6
            t_v2.enable_hyena_tc_fft_eval = True

            fr = torch.randn((2, 2, 3, 8, 8))
            pr = torch.ones((2, 1, 8, 8))
            o_t, _ = t_v2.forward_teacher(fr, pr)
            assert not raw_m.child.training  # recursive `.eval()` re-enforced before execution!
            assert o_t["mask_logits"].shape == (2, 2, 1, 8, 8)

            # `forward_teacher_batched` rejects mismatched frames vs prompt microbatch batch sizes (`#3264 P2-5`)!
            with pytest.raises(ValueError, match="batch-size mismatch"):
                t_v2.forward_teacher_batched([fr[:1], fr], [pr, pr])

            # Fault injection inside `super()._exec_eager_or_compiled` MUST roll back both global shim refcounts to 0 (`#3264 P1-10`)!
            orig_sup_exec = g29._g28a1.G28FastFlagshipV3Teacher._exec_eager_or_compiled

            def _raise_exec(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("injected teacher exec fault")

            g29._g28a1.G28FastFlagshipV3Teacher._exec_eager_or_compiled = _raise_exec  # type: ignore[method-assign]
            try:
                with pytest.raises(RuntimeError, match="injected teacher exec fault"):
                    t_v2.forward_teacher(fr, pr)
            finally:
                g29._g28a1.G28FastFlagshipV3Teacher._exec_eager_or_compiled = orig_sup_exec  # type: ignore[method-assign]
            assert g29._TEACHER_GMOE_SHIM_REFS[0] == 0
            assert g29._HYENA_SHIM_REFS[0] == 0

            # CPU `G29AsyncTeacherPrefetcher`: ring-overrun guard, independent non-inference backward-safe buffers, zero-stride staging, `reset()`, & post-`close()` rejection!
            pref = g29.G29AsyncTeacherPrefetcher(t_v2, num_slots=2)
            f0 = pref.submit(fr[:1], pr[:1])
            f1 = pref.submit(fr[1:], pr[1:])
            with pytest.raises(RuntimeError, match="ring overrun"):
                _ = pref.submit(fr[:1], pr[:1])
            out0, _ = f0.wait()
            out1, _ = f1.wait()
            assert not out0["mask_logits"].is_inference() and out0["mask_logits"].is_contiguous()
            assert out0["mask_logits"].data_ptr() != out1["mask_logits"].data_ptr()
            # Backward through student tensor against `out0['mask_logits']` works cleanly outside inference_mode!
            s_pred = torch.randn_like(out0["mask_logits"], requires_grad=True)
            F.mse_loss(s_pred, out0["mask_logits"]).backward()
            assert s_pred.grad is not None

            # `pref.reset()` recovers unconsumed lease slots cleanly!
            pref.reset()
            f_after_rst = pref.submit(fr[:1], pr[:1])
            pref.close()
            with pytest.raises(RuntimeError, match="closed"):
                _ = f_after_rst.wait()
        finally:
            t_v2.close()
    finally:
        h_compat.uninstall()


# =============================================================================
# Part 2: GB300 (`sm_103a`) GPU Custom-Op, Parity, Causality, Teacher v2, & PTX Gates
# =============================================================================


@requires_sm103
def test_gpu_opcheck_all_7_custom_ops() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(101)

    x = torch.randn((1, 2, 16, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    kern = torch.randn((1, 2, 63, 63), device=dev, dtype=torch.float32, requires_grad=True)
    sc = torch.randn((16,), device=dev, dtype=torch.float32, requires_grad=True)
    kfh_cold = torch.randn((2, 2, 64, 64), device=dev, dtype=torch.float16)
    sg_cold = torch.ones((2,), device=dev, dtype=torch.float32)
    torch.library.opcheck(
        g29.g29_hyena_tc_fft_bwd_op,
        (x.detach(), torch.randn_like(x.detach()), kfh_cold, sg_cold, sc.detach(), 63, 63, 31, 31, 64, 0),
    )
    torch.library.opcheck(g29.g29_hyena_tc_fft_fwd_op, (x, kern, sc, 31, 31, 64))

    y, kfh, sg = g29.g29_hyena_tc_fft_fwd_op(x.detach(), kern.detach(), sc.detach(), 31, 31, 64)
    dy = torch.randn_like(y)
    torch.library.opcheck(g29.g29_hyena_tc_fft_bwd_op, (x.detach(), dy, kfh, sg, sc.detach(), 63, 63, 31, 31, 64, 0))
    torch.library.opcheck(g29.g29_hyena_tc_fft_eval_fwd_op, (x.detach(), kfh, sg, sc.detach(), 64))

    T, HW, khw, R = 2, 256, 64, 8
    Lq = R + T * HW
    Lkv = R + HW + (T - 1) * khw
    q = torch.randn((1, Lq, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k = torch.randn((1, Lkv, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v = torch.randn((1, Lkv, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    torch.library.opcheck(g29.g29_staircase_fp8_attn_fwd_op, (q, k, v, T, HW, khw, R))

    o, lse, qf, kf, vf, qsc = g29.g29_staircase_fp8_attn_fwd_op(q.detach(), k.detach(), v.detach(), T, HW, khw, R)
    do = torch.randn_like(o)
    torch.library.opcheck(g29.g29_staircase_fp8_attn_bwd_op, (do, qf, kf, vf, o, lse, qsc, T, HW, khw, R))

    B_g, T_g, N_g, R_g, H_g, D_g = 1, 2, 16, 4, 2, 128
    L_g = R_g + T_g * N_g
    qa = torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16, requires_grad=True)
    ka = torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16, requires_grad=True)
    va = torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16, requires_grad=True)
    spi = (torch.rand((B_g, T_g, N_g, H_g), device=dev, dtype=torch.float32) + 0.1).requires_grad_(True)
    at = torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32)).requires_grad_(True)
    sbt = (0.35 * torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32))).requires_grad_(True)
    wt = torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32)).requires_grad_(True)
    onw = torch.ones((D_g,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dsk = torch.full((H_g,), 0.1, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ang = torch.randn((T_g * N_g, D_g // 2), device=dev, dtype=torch.float32)
    cos_g, sin_g = ang.cos().contiguous(), ang.sin().contiguous()
    init_g = torch.randn((B_g, H_g, D_g, D_g), device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(
        g29.g29_causal_gdn2_core_fwd_op,
        (qa, ka, va, spi, at, sbt, wt, onw, dsk, cos_g, sin_g, init_g, True, R_g, T_g, N_g, H_g, True, 1e-6),
    )
    out_g, sfin_g, rq, rk, G_g, U_g, Sall_g, ro_g, ei_g = g29.g29_causal_gdn2_core_fwd_op(
        qa.detach(), ka.detach(), va.detach(), spi.detach(), at.detach(), sbt.detach(), wt.detach(),
        onw.detach(), dsk.detach(), cos_g, sin_g, init_g.detach(), True, R_g, T_g, N_g, H_g, True, 1e-6,
    )
    torch.library.opcheck(
        g29.g29_causal_gdn2_core_bwd_op,
        (
            torch.randn_like(out_g), torch.randn_like(sfin_g), True,
            qa.detach(), ka.detach(), va.detach(), spi.detach(), at.detach(), sbt.detach(), wt.detach(),
            onw.detach(), dsk.detach(), cos_g, sin_g, rq, rk, G_g, U_g, Sall_g, sfin_g, ro_g, ei_g,
            True, R_g, T_g, N_g, H_g, True, 1e-6,
        ),
    )


@requires_sm103
def test_gpu_tc_fft_n64_n128_g8_g16_eval_and_fullgraph_compile() -> None:
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

    dev = torch.device("cuda", 0)
    torch.manual_seed(103)

    for n_fft, hw in ((64, 32), (128, 64)):
        for gs in (8, 16):
            ck = 4
            c = ck * gs
            kh = kw = 2 * hw - 1
            ch = cw = hw - 1
            x = torch.randn((2, 2, c, hw, hw), device=dev, dtype=torch.bfloat16, requires_grad=True)
            kern = torch.randn((1, ck, kh, kw), device=dev, dtype=torch.float32, requires_grad=True)
            sc = torch.randn((c,), device=dev, dtype=torch.float32, requires_grad=True)
            dy = torch.randn_like(x)

            y = g29.g29_hyena_tc_conv(x, kern, sc, ch, cw, n_fft)
            y.backward(dy)
            assert x.grad is not None and kern.grad is not None and sc.grad is not None

            # Reference FP32 FFT2
            xr = x.detach().float().requires_grad_(True)
            kr = kern.detach().float().requires_grad_(True)
            sr = sc.detach().float().requires_grad_(True)
            uh = (torch.arange(kh, device=dev) - ch) % n_fft
            uw = (torch.arange(kw, device=dev) - cw) % n_fft
            kc = torch.zeros((ck, n_fft, n_fft), device=dev, dtype=torch.float32)
            kc[:, uh[:, None], uw[None, :]] = kr[0]
            kf = torch.fft.fft2(kc).repeat_interleave(gs, dim=0)
            xp = torch.zeros((2, 2, c, n_fft, n_fft), device=dev, dtype=torch.float32)
            xp[:, :, :, :hw, :hw] = xr
            yr = torch.fft.ifft2(torch.fft.fft2(xp) * kf[None, None]).real[:, :, :, :hw, :hw]
            yr = yr + xr * sr.view(1, 1, c, 1, 1)
            yr.backward(dy.float())

            assert _cos(y.float(), yr) > 0.9999
            assert _cos(x.grad.float(), xr.grad) > 0.9999
            assert _cos(kern.grad.float(), kr.grad) > 0.9995
            assert _cos(sc.grad.float(), sr.grad) > 0.9999

    # Cached `.eval()` 5-tuple + cross-stream `record_stream` + post-unpatch compatibility + `fullgraph=True`
    g29.patch_g29_hyena_tc_fft_btchw()
    try:
        g29.reset_g29_stats()
        x64 = torch.randn((1, 2, 32, 32, 32), device=dev, dtype=torch.bfloat16)
        k64 = torch.randn((1, 4, 63, 63), device=dev, dtype=torch.float32)
        s64 = torch.randn((32,), device=dev, dtype=torch.float32)
        elig = nvsubq.nvsubq_fft2d_eligible(32, 32, 63, 63, 31, 31, 1, 2, torch.bfloat16, dev, channels=32)
        assert elig == 64
        bundle = nvsubq.nvsubq_build_eval_kf(k64, s64, 31, 31, 64, torch.bfloat16)
        assert isinstance(bundle, tuple) and len(bundle) == 5

        alt_s = torch.cuda.Stream(device=dev)
        alt_s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(alt_s):
            y_ev = nvsubq.nvsubq_eval_fftconv2d_btchw(x64, bundle)
        torch.cuda.current_stream(dev).wait_stream(alt_s)
        assert g29.get_g29_stats()["tc_fft_n64_eval"] >= 1

        comp_fn = torch.compile(
            lambda z, kw_t, sc_t: nvsubq.nvsubq_fused_fftconv2d_btchw(z, kw_t, sc_t, 31, 31, 64),
            fullgraph=True,
        )
        z_c = x64.clone().requires_grad_(True)
        yc = comp_fn(z_c, k64, s64)
        yc.sum().backward()
        assert _cos(yc.float(), y_ev.float()) > 0.9999

        # Non-16B-aligned contiguous storage slice (`data_ptr() % 16 == 2`) + GPU `_EVAL_KF_TC_SIDE` `_version` invalidation
        raw_mis = torch.empty((x64.numel() + 1,), device=dev, dtype=torch.bfloat16)
        raw_mis[1:].copy_(x64.reshape(-1))
        x64_mis = raw_mis[1:].view_as(x64).requires_grad_(True)
        assert x64_mis.is_contiguous() and (x64_mis.data_ptr() % 16) != 0
        y_mis = g29.g29_hyena_tc_conv(x64_mis, k64, s64, 31, 31, 64)
        y_mis.sum().backward()
        assert _cos(y_mis.float(), y_ev.float()) > 0.9999

        bundle_mut = nvsubq.nvsubq_build_eval_kf(k64.clone(), torch.zeros_like(s64), 31, 31, 64, torch.bfloat16)
        bundle_mut[0].zero_()  # in-place mutation at identical `data_ptr()` -> must invalidate sidecar!
        y_zero_kf = nvsubq.nvsubq_eval_fftconv2d_btchw(x64, bundle_mut)
        assert float(y_zero_kf.float().abs().max().item()) == 0.0
    finally:
        g29.unpatch_g29_hyena_tc_fft_btchw()

    # After unpatch, existing 5-tuple `bundle` must STILL execute cleanly on upstream fallback!
    y_after = nvsubq.nvsubq_eval_fftconv2d_btchw(x64, bundle)
    assert _cos(y_after.float(), y_ev.float()) > 0.9999


@requires_sm103
def test_gpu_fp8_staircase_midpad128_lse_fixup_causality_and_fullgraph() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(107)

    # 1. Parity at both `R=8` (`pad_mid=120` @ `512^2`) and `R=72` (`pad_mid=56` @ `1024^2`) staircase geometries
    for R, HW, khw, expected_pad in ((8, 1024, 256, 120), (72, 4096, 1024, 56)):
        assert (-(R + HW)) % 128 == expected_pad
        B, H, T, D = 2, 4, 4, 128
        Lq = R + T * HW
        Lkv = R + HW + (T - 1) * khw
        desc = g29.make_g29_staircase_mask(T, HW, kv_hw=khw, n_prefix_tokens=R)

        q = (torch.randn((B, Lq, H, D), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
        k = (torch.randn((B, Lkv, H, D), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
        v = (torch.randn((B, Lkv, H, D), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
        do = (torch.randn((B, Lq, H, D), device=dev, dtype=torch.bfloat16) * 0.5).transpose(1, 2)

        o = g29.g29_staircase_attention(q, k, v, desc, use_fp8=True)
        o.backward(do)
        assert q.grad is not None and k.grad is not None and v.grad is not None
        assert torch.isfinite(o).all() and torch.isfinite(q.grad).all()
        assert torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

        m_d = g29.dense_staircase_mask(T, HW, khw, R, dev)
        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        or_f = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=m_d)
        or_f.backward(do.float())

        assert _cos(o.float(), or_f) >= 0.998
        assert _cos(q.grad.float(), qr.grad) >= 0.998
        assert _cos(k.grad.float(), kr.grad) >= 0.998
        assert _cos(v.grad.float(), vr.grad) >= 0.998
        # `#3249 [P2] #5`: Verify 1.0x exact scale (`rel_l2`, not cosine alone!)
        for g_t, g_r in ((o.float(), or_f), (q.grad.float(), qr.grad), (k.grad.float(), kr.grad), (v.grad.float(), vr.grad)):
            rel_l2 = float((g_t - g_r).norm().item() / max(float(g_r.norm().item()), 1e-12))
            assert rel_l2 < 0.075, f"Unexpected gradient scale drift rel_l2={rel_l2}"

    # Two dominant keys in a 1024-key prefix. Check the cuDNN amax wiring
    # for finite saturation without padding or an extreme LSE.
    q_sat = torch.zeros((1, 1, 1024, 128), device=dev, dtype=torch.bfloat16)
    q_sat[..., :126] = 1
    k_sat = torch.zeros_like(q_sat)
    k_sat[:, :, :2, :126] = 2
    k_sat[:, :, 0, 126] = 2
    k_sat[:, :, 1, 126] = -2
    v_sat = torch.zeros_like(q_sat)
    v_sat[:, :, 0] = 1
    v_sat[:, :, 1] = -1
    sat = [t.requires_grad_() for t in (q_sat, k_sat, v_sat)]
    sat_ref = [t.detach().float().requires_grad_() for t in sat]
    o_sat, lse_sat = g29.g29_staircase_fp8_attn_fwd_op(*sat, 1, 1024, 1024, 0)[:2]
    assert 20 < lse_sat.mean().item() < 25
    o_sat.sum().backward()
    F.scaled_dot_product_attention(*sat_ref).sum().backward()
    for got, ref in zip(sat, sat_ref):
        torch.testing.assert_close(got.grad.float(), ref.grad, rtol=0.02, atol=0.002)

    # 2. Adversarial sub-`-75` LSE overflow (`Q=+50, K=-50` -> `q*k/sqrt(128) = -28,284`, `LSE << -88`!)
    #    Test BOTH `dO == 0` (where `(+Inf)*0 = NaN` in cuDNN mid-pad without fixup) AND `dO != 0`!
    R_a, HW_a, khw_a, T_a = 8, 256, 64, 3
    Lq_a = R_a + T_a * HW_a
    Lkv_a = R_a + HW_a + (T_a - 1) * khw_a
    desc_a = g29.make_g29_staircase_mask(T_a, HW_a, kv_hw=khw_a, n_prefix_tokens=R_a)
    q_adv = torch.full((1, Lq_a, 2, 128), 50.0, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k_adv = torch.full((1, Lkv_a, 2, 128), -50.0, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v_adv = torch.randn((1, Lkv_a, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    do_adv = torch.randn((1, Lq_a, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    do_adv[:, :, : (R_a + HW_a)].zero_()  # exact `D_i == 0` trigger for `(+Inf) * 0 = NaN`!

    o_adv = g29.g29_staircase_attention(q_adv, k_adv, v_adv, desc_a, use_fp8=True)
    o_adv.backward(do_adv)
    assert torch.isfinite(o_adv).all()
    assert q_adv.grad is not None and torch.isfinite(q_adv.grad).all()
    assert k_adv.grad is not None and torch.isfinite(k_adv.grad).all()
    assert v_adv.grad is not None and torch.isfinite(v_adv.grad).all()

    # 2b. `#3262 P2-2` + `#3264 P1-3`:
    #     (i) Sub-`-88` LSE (`mag=8.98` -> `LSE=-80.0`, `mag=10.0` -> `LSE=-99.3`) coherent 2-key anti-parallel `V`:
    #         FP32 repair keeps dQ and dV relative L2 below 0.04 and dK below 0.16.
    #     (ii) `kl = 1,032` (`T=2, HW=512, khw=512, R=8`) `kl`-adaptive `ds_mul`: ALL 3 (`dQ, dK, dV`) `rel_l2 < 0.06` vs FP32 SDPA!
    desc_2k = g29.make_g29_staircase_mask(1, 2, kv_hw=2, n_prefix_tokens=0)
    for mag in (8.98, 10.0):
        q_2k = torch.zeros((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)
        q_2k[:, :, :, 0] = mag * (128.0 ** 0.25)
        k_2k = torch.zeros((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)
        k_2k[:, :, :, 0] = -mag * (128.0 ** 0.25)
        k_2k[:, :, :, 1] = torch.tensor([[1.0, -1.0]], device=dev, dtype=torch.bfloat16)
        q_2k = q_2k.requires_grad_(True)
        k_2k = k_2k.requires_grad_(True)
        v_2k = torch.ones((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)
        v_2k[:, :, 1, :] = -1.0
        v_2k = v_2k.requires_grad_(True)
        do_2k = torch.randn((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)

        o_2k = g29.g29_staircase_attention(q_2k, k_2k, v_2k, desc_2k, use_fp8=True)
        o_2k.backward(do_2k)
        qr_2k = q_2k.detach().float().requires_grad_(True)
        kr_2k = k_2k.detach().float().requires_grad_(True)
        vr_2k = v_2k.detach().float().requires_grad_(True)
        or_2k = F.scaled_dot_product_attention(qr_2k, kr_2k, vr_2k)
        or_2k.backward(do_2k.float())
        for nm_2k, gt_2k, gr_2k, tol_2k in (
            ("dQ", q_2k.grad.float(), qr_2k.grad, 0.04),
            ("dV", v_2k.grad.float(), vr_2k.grad, 0.04),
            ("dK", k_2k.grad.float(), kr_2k.grad, 0.16),
        ):
            assert torch.isfinite(gt_2k).all()
            assert _cos(gt_2k, gr_2k) > 0.995
            rel_2k = float((gt_2k - gr_2k).norm().item() / max(float(gr_2k.norm().item()), 1e-12))
            assert rel_2k < tol_2k, f"mag={mag} {nm_2k} rel_l2={rel_2k} >= {tol_2k}!"

    desc_1k = g29.make_g29_staircase_mask(2, 512, kv_hw=512, n_prefix_tokens=8)
    q_1k = (torch.randn((1, 1032, 2, 128), device=dev, dtype=torch.bfloat16) * 0.7).transpose(1, 2).requires_grad_(True)
    k_1k = (torch.randn((1, 1032, 2, 128), device=dev, dtype=torch.bfloat16) * 0.7).transpose(1, 2).requires_grad_(True)
    v_1k = (torch.randn((1, 1032, 2, 128), device=dev, dtype=torch.bfloat16) * 0.7).transpose(1, 2).requires_grad_(True)
    do_1k = (torch.randn((1, 1032, 2, 128), device=dev, dtype=torch.bfloat16) * 0.5).transpose(1, 2)
    o_1k = g29.g29_staircase_attention(q_1k, k_1k, v_1k, desc_1k, use_fp8=True)
    o_1k.backward(do_1k)
    m_1k = g29.dense_staircase_mask(2, 512, 512, 8, dev)
    qr_1k = q_1k.detach().float().requires_grad_(True)
    kr_1k = k_1k.detach().float().requires_grad_(True)
    vr_1k = v_1k.detach().float().requires_grad_(True)
    F.scaled_dot_product_attention(qr_1k, kr_1k, vr_1k, attn_mask=m_1k).backward(do_1k.float())
    for gt_1k, gr_1k in ((q_1k.grad.float(), qr_1k.grad), (k_1k.grad.float(), kr_1k.grad), (v_1k.grad.float(), vr_1k.grad)):
        rel_1k = float((gt_1k - gr_1k).norm().item() / max(float(gr_1k.norm().item()), 1e-12))
        assert rel_1k < 0.06, f"kl=1032 ds_mul rel_l2={rel_1k} >= 0.06!"

    # Dirty allocator suffix check + `B=1, H=1, T=3, HW=33, khw=9, R=2` (`q0 = 35` -> `140 B` odd LSE offset!)
    _dirty_pool = torch.full((4 * 1024 * 1024,), 0x7F, device=dev, dtype=torch.uint8)
    del _dirty_pool
    B_o, H_o, T_o, HW_o, khw_o, R_o = 1, 1, 3, 33, 9, 2
    Lq_o = R_o + T_o * HW_o
    Lkv_o = R_o + HW_o + (T_o - 1) * khw_o
    q_odd = (torch.randn((B_o, Lq_o, H_o, 128), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
    k_odd = (torch.randn((B_o, Lkv_o, H_o, 128), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
    v_odd = (torch.randn((B_o, Lkv_o, H_o, 128), device=dev, dtype=torch.bfloat16) * 0.6).transpose(1, 2).requires_grad_(True)
    o_odd, lse_odd, qf_odd, kf_odd, vf_odd, qsc_odd = g29.g29_staircase_fp8_attn_fwd_op(
        q_odd.detach(), k_odd.detach(), v_odd.detach(), T_o, HW_o, khw_o, R_o
    )
    assert float(kf_odd[:, :, Lkv_o:].float().abs().max().item()) == 0.0
    assert float(vf_odd[:, :, Lkv_o:].float().abs().max().item()) == 0.0
    _ = g29.g29_staircase_fp8_attn_bwd_op(
        torch.randn_like(o_odd), qf_odd, kf_odd, vf_odd, o_odd, lse_odd, qsc_odd, T_o, HW_o, khw_o, R_o
    )

    # `T == 1` `kv_hw != HW` on GPU (`use_fp8=True` & `False`)
    d_t1_gpu = g29.make_g29_staircase_mask(1, 64, kv_hw=16, n_prefix_tokens=8)
    qt1 = torch.randn((1, 72, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    kt1 = torch.randn((1, 24, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    vt1 = torch.randn((1, 24, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    ot1 = g29.g29_staircase_attention(qt1, kt1, vt1, d_t1_gpu, use_fp8=True)
    ot1.sum().backward()
    assert ot1.shape == (1, 2, 72, 128) and qt1.grad is not None

    # 3. GPU `0.0` future-frame leakage + `0` host syncs + `torch.compile(fullgraph=True)` (`use_fp8=True` & `False`)
    q0 = torch.randn((1, Lq_a, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    k0 = torch.randn((1, Lkv_a, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    v0 = torch.randn((1, Lkv_a, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    q1 = q0.clone()
    k1 = k0.clone()
    v1 = v0.clone()
    q_cut = R_a + 2 * HW_a
    kv_cut = R_a + HW_a + khw_a
    q1[:, :, q_cut:] = torch.randn_like(q1[:, :, q_cut:]) * 250.0
    k1[:, :, kv_cut:] = torch.randn_like(k1[:, :, kv_cut:]) * 250.0
    v1[:, :, kv_cut:] = torch.randn_like(v1[:, :, kv_cut:]) * 250.0

    qa = q0.clone().requires_grad_(True)
    ka = k0.clone().requires_grad_(True)
    va = v0.clone().requires_grad_(True)
    qb = q1.clone().requires_grad_(True)
    kb = k1.clone().requires_grad_(True)
    vb = v1.clone().requires_grad_(True)
    oa = g29.g29_staircase_attention(qa, ka, va, desc_a, use_fp8=True)
    ob = g29.g29_staircase_attention(qb, kb, vb, desc_a, use_fp8=True)
    assert float((oa[:, :, :q_cut] - ob[:, :, :q_cut]).float().abs().max().item()) == 0.0
    oa[:, :, :q_cut].sum().backward()
    assert qa.grad is not None and ka.grad is not None and va.grad is not None
    assert float(qa.grad[:, :, q_cut:].float().abs().max().item()) == 0.0
    assert float(ka.grad[:, :, kv_cut:].float().abs().max().item()) == 0.0
    assert float(va.grad[:, :, kv_cut:].float().abs().max().item()) == 0.0

    # Zero host syncs on warmed steady-state fwd+bwd
    import warnings

    do_s = torch.randn_like(oa)
    torch.cuda.synchronize(dev)
    prev_sync = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")
    try:
        qs = q0.clone().requires_grad_(True)
        ks = k0.clone().requires_grad_(True)
        vs = v0.clone().requires_grad_(True)
        os_out = g29.g29_staircase_attention(qs, ks, vs, desc_a, use_fp8=True)
        os_out.backward(do_s)
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            torch.cuda.set_sync_debug_mode(prev_sync)
    torch.cuda.synchronize(dev)

    # `torch.compile(fullgraph=True)` (`0` breaks, `0` steady-state recompiles)
    for fp8_flag in (True, False):
        fn_c = torch.compile(
            lambda qq, kk, vv: g29.g29_staircase_attention(qq, kk, vv, desc_a, use_fp8=fp8_flag),
            fullgraph=True,
        )
        for _ in range(2):
            qc = q0.clone().requires_grad_(True)
            kc_t = k0.clone().requires_grad_(True)
            vc = v0.clone().requires_grad_(True)
            oc = fn_c(qc, kc_t, vc)
            oc.backward(do_s)
        assert _cos(oc.float(), oa.detach().float()) > 0.998


@requires_sm103
def test_gpu_strict_causality_gdn2_and_ic2_with_g25b1() -> None:
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.models import DecoderIterCorr2Pass
    from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as g25b1

    dev = torch.device("cuda", 0)
    torch.manual_seed(113)
    B, T, t_cut = 2, 4, 1

    # 1. GPU Causal `FrameChunkGatedDeltaNet2` (`R=8, T=4, D=128`, both `use_m3=False` w/ Gluon and `use_m3=True`)
    for use_m3 in (False, True):
        gdn = FrameChunkGatedDeltaNet2(
            d_model=256,
            n_heads=2,
            head_dim=128,
            bidirectional=False,
            use_m3=use_m3,
        ).to(device=dev, dtype=torch.bfloat16)
        R, H_sp, W_sp = 8, 8, 8
        N_sp = H_sp * W_sp
        valid_end = R + (t_cut + 1) * N_sp
        x_base = torch.randn((B, R + T * N_sp, 256), device=dev, dtype=torch.bfloat16)
        x_fut = x_base.clone()
        x_fut[:, valid_end:] = torch.randn_like(x_fut[:, valid_end:]) * 4.0

        with g29.install_g29_student(gdn, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            xa = x_base.clone().requires_grad_(True)
            xb = x_fut.clone().requires_grad_(True)
            ya = gdn(xa, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
            yb = gdn(xb, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
            assert float((ya[:, :valid_end] - yb[:, :valid_end]).float().abs().max().item()) == 0.0
            ya[:, :valid_end].sum().backward()
            assert xa.grad is not None
            assert float(xa.grad[:, valid_end:].float().abs().max().item()) == 0.0

    # 1b. `#3262 P0-1`, `#3267 P1-C2`: GPU `D=128` (`_gdn2_core_w6`) & `D=64` (`_gdn2_core`) all-10-gradient numerical parity
    #     vs `_causal_gdn2_cpu_differentiable_ref` in BOTH eager AND `torch.compile(..., fullgraph=True)`!
    for D_g in (64, 128):
        B_g, T_g, N_g, R_g, H_g = 2, 3, 16, 8, 2
        L_g = R_g + T_g * N_g
        ang_g = torch.randn((T_g * N_g, D_g // 2), device=dev, dtype=torch.float32)
        cos_g, sin_g = ang_g.cos().contiguous(), ang_g.sin().contiguous()
        base_g = [
            torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16) * 0.6,
            torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16) * 0.6,
            torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16) * 0.6,
            torch.rand((B_g, T_g, N_g, H_g), device=dev, dtype=torch.float32) + 0.1,
            torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32)),
            0.4 * torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32)),
            torch.sigmoid(torch.randn((B_g, T_g, H_g, D_g), device=dev, dtype=torch.float32)),
            torch.randn((D_g,), device=dev, dtype=torch.bfloat16),
            torch.randn((H_g,), device=dev, dtype=torch.bfloat16),
            torch.randn((B_g, H_g, D_g, D_g), device=dev, dtype=torch.float32) * 0.3,
        ]
        dy_g = torch.randn((B_g, L_g, H_g, D_g), device=dev, dtype=torch.bfloat16) * 0.5
        dsf_g = torch.randn((B_g, H_g, D_g, D_g), device=dev, dtype=torch.float32) * 0.5

        in_ref_g = [t.detach().float().clone().requires_grad_(True) for t in base_g]
        o_rf_g, sf_rf_g = g29._causal_gdn2_cpu_differentiable_ref(
            in_ref_g[0].bfloat16(), in_ref_g[1].bfloat16(), in_ref_g[2].bfloat16(),
            in_ref_g[3], in_ref_g[4], in_ref_g[5], in_ref_g[6],
            in_ref_g[7].bfloat16(), in_ref_g[8].bfloat16(),
            cos_g, sin_g, in_ref_g[9], True, R_g, T_g, N_g, True, 1e-6,
        )[:2]
        ((o_rf_g.float() * dy_g.float()).sum() + (sf_rf_g.float() * dsf_g).sum()).backward()

        comp_op_fn = torch.compile(
            lambda q_, k_, v_, sp_, a_, sb_, w_, on_, ds_, in_: g29.g29_causal_gdn2_core_fwd_op(
                q_, k_, v_, sp_, a_, sb_, w_, on_, ds_, cos_g, sin_g, in_, True, R_g, T_g, N_g, H_g, True, 1e-6
            )[:2],
            fullgraph=True,
        )
        for runner_fn in (
            lambda *xs_g: g29.g29_causal_gdn2_core_fwd_op(
                *xs_g[:9], cos_g, sin_g, xs_g[9], True, R_g, T_g, N_g, H_g, True, 1e-6
            )[:2],
            comp_op_fn,
        ):
            in_tst_g = [t.detach().clone().requires_grad_(True) for t in base_g]
            o_t_g, sf_t_g = runner_fn(*in_tst_g)
            assert _cos(o_t_g.float(), o_rf_g.float()) > 0.999
            ((o_t_g.float() * dy_g.float()).sum() + (sf_t_g.float() * dsf_g).sum()).backward()
            for idx_g, (pt_g, pr_g) in enumerate(zip(in_tst_g, in_ref_g)):
                assert pt_g.grad is not None and pr_g.grad is not None
                rel_g = float(
                    (pt_g.grad.float() - pr_g.grad.float()).norm().item()
                    / max(float(pr_g.grad.float().norm().item()), 1e-12)
                )
                assert rel_g < 0.03, f"GPU causal_gdn2 D={D_g} grad[{idx_g}] rel_l2={rel_g} >= 0.03"
            rel_vp_g = float(
                (in_tst_g[2].grad[:, :R_g].float() - in_ref_g[2].grad[:, :R_g].float()).norm().item()
                / max(float(in_ref_g[2].grad[:, :R_g].float().norm().item()), 1e-12)
            )
            assert rel_vp_g < 0.03, f"GPU causal_gdn2 D={D_g} dv[:, :R] rel_l2={rel_vp_g} >= 0.03"

    # 2. GPU Causal `DecoderIterCorr2Pass` WITH `G25-B1` installed beforehand (`0.0` future-frame leakage!)
    ic2 = DecoderIterCorr2Pass(d4=64, c_corr=32, radius=2, fast_v2=True).to(device=dev, dtype=torch.bfloat16)
    for m_sub in ic2.iter_fb_s4.modules():
        if isinstance(m_sub, nn.Conv2d):
            nn.init.normal_(m_sub.weight, std=0.15)
    ic2.set_pass2_gate(1.0)

    H4, W4 = 32, 32
    f4_base = torch.randn((B, T, 64, H4, W4), device=dev, dtype=torch.bfloat16)
    f4_fut = f4_base.clone()
    f4_fut[:, t_cut + 1 :] = torch.randn_like(f4_fut[:, t_cut + 1 :]) * 5.0
    pm = (torch.rand((B, 1, H4 * 4, W4 * 4), device=dev) > 0.5).to(torch.bfloat16)
    occ_base = torch.randn((B, T, 1), device=dev, dtype=torch.bfloat16)
    occ_fut = occ_base.clone()
    occ_fut[:, t_cut + 1 :] = torch.randn_like(occ_fut[:, t_cut + 1 :]) * 4.0

    with g25b1.install_g25b1(ic2):
        with g29.install_g29_student(ic2, enable_hyena_tc_fft_btchw=False, enable_qm_multiga_cudagraph=False):
            fa = f4_base.clone().requires_grad_(True)
            fb = f4_fut.clone().requires_grad_(True)
            oa, _, _ = ic2(fa.reshape(B * T, 64, H4, W4), pm, occ_base, B=B, T=T)
            ob, _, _ = ic2(fb.reshape(B * T, 64, H4, W4), pm, occ_fut, B=B, T=T)
            oa_bt = oa.view(B, T, 64, H4, W4)
            ob_bt = ob.view(B, T, 64, H4, W4)
            assert float((oa_bt[:, : t_cut + 1] - ob_bt[:, : t_cut + 1]).float().abs().max().item()) == 0.0
            oa_bt[:, : t_cut + 1].sum().backward()
            assert fa.grad is not None
            assert float(fa.grad[:, t_cut + 1 :].float().abs().max().item()) == 0.0


@requires_sm103
def test_gpu_teacher_v2_static_mxfp8_experts_cudagraph_batched_and_async_prefetch() -> None:
    import inspect as _inspect

    h_compat = g29._g28a1.install_g28a_flagship_v3_compat()
    try:
        from second_opt.vos.gmoe.layers import VideoGroupedMoE

        _gmoe_params = _inspect.signature(VideoGroupedMoE.__init__).parameters
        _gmoe_extra: dict[str, Any] = {}
        if "stabilize_v2" in _gmoe_params:
            _gmoe_extra["stabilize_v2"] = True
        if "yg_softcap_c" in _gmoe_params:
            _gmoe_extra["yg_softcap_c"] = 16.0

        dev = torch.device("cuda", 0)
        torch.manual_seed(127)

        class _MiniFlagshipV3Teacher(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Conv2d(4, 256, kernel_size=16, stride=16)
                self.norm = nn.RMSNorm(256)
                self.gmoe = VideoGroupedMoE(
                    d_model=256,
                    groups=2,
                    experts_per_group=4,
                    top_k=2,
                    expert_ffn=128,
                    shared_ffn=256,
                    **_gmoe_extra,
                )
                self.head = nn.Conv2d(256, 1, kernel_size=1)
                self.occ_head = nn.Linear(256, 1)

            def forward(
                self,
                frames: torch.Tensor,
                prompt_mask: torch.Tensor,
                *,
                valid_objects: torch.Tensor | None = None,
                return_aux: bool = False,
            ) -> dict[str, torch.Tensor]:
                _ = (valid_objects, return_aux)
                B, T, _, H, W = frames.shape
                pm = prompt_mask[:, :1].expand(B, T, -1, -1, -1) if prompt_mask.shape[1] == 1 else prompt_mask[:, :, :1]
                if pm.ndim == 5 and pm.shape[2] != 1:
                    pm = pm[:, :, :1]
                x_in = torch.cat([frames, pm.reshape(B, T, 1, H, W)], dim=2).reshape(B * T, 4, H, W)
                f = self.stem(x_in)
                _, C, Hs, Ws = f.shape
                tok = f.permute(0, 2, 3, 1).reshape(B, T * Hs * Ws, C)
                tok = tok + self.gmoe(self.norm(tok))
                f_out = tok.view(B * T, Hs, Ws, C).permute(0, 3, 1, 2)
                m_low = self.head(f_out)
                m_up = F.interpolate(m_low, size=(H, W), mode="bilinear", align_corners=False).view(B, T, 1, H, W)
                occ = self.occ_head(tok.mean(dim=1, keepdim=True)).view(B, 1, 1).expand(B, T, 1).contiguous()
                return {"mask_logits": m_up, "occ_logits": occ}

        raw_ref = _MiniFlagshipV3Teacher().to(device=dev, dtype=torch.bfloat16).eval()
        raw_t = copy.deepcopy(raw_ref).eval()
        raw_wref = weakref.ref(raw_t)

        frames = torch.randn((2, 2, 3, 256, 256), device=dev, dtype=torch.bfloat16)
        prompt = (torch.rand((2, 1, 1, 256, 256), device=dev) > 0.5).to(torch.bfloat16)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_out = raw_ref(frames, prompt)

        g29.reset_g29_stats()
        teacher = g29.G29FastFlagshipV3TeacherV2(
            raw_t,
            use_static_mxfp8=True,
            use_static_mxfp8_experts=True,
            use_shared_gmoe_x_quant=True,
            enable_hyena_tc_fft_eval=True,
            use_compile=False,
            use_cudagraph=True,
        )
        del raw_t
        assert teacher.static_mxfp8_experts_cache_bytes > 0

        out1, _ = teacher.forward_teacher(frames, prompt)
        out2, _ = teacher.forward_teacher(frames, prompt)  # steady-state CUDAGraph replay + fast_depsig_hit!
        st = g29.get_g29_stats()
        assert st["teacher_v2_mxfp8_experts_hits"] >= 1
        if g29._can_share_gmoe_x_quant(teacher.model.gmoe, 1024):
            assert st["teacher_v2_shared_x_quant_hits"] >= 1
        assert st["teacher_v2_fast_depsig_hits"] >= 1
        assert _cos(out1["mask_logits"].float(), ref_out["mask_logits"].float()) >= 0.996
        assert float((out1["mask_logits"] - out2["mask_logits"]).float().abs().max().item()) == 0.0

        # `forward_teacher_batched` parity vs sequential microbatches
        f_b0, f_b1 = frames[:1].contiguous(), frames[1:].contiguous()
        p_b0, p_b1 = prompt[:1].contiguous(), prompt[1:].contiguous()
        batched_res = teacher.forward_teacher_batched([f_b0, f_b1], [p_b0, p_b1])
        assert len(batched_res) == 2
        assert _cos(batched_res[0][0]["mask_logits"].float(), out2["mask_logits"][:1].float()) > 0.999
        assert _cos(batched_res[1][0]["mask_logits"].float(), out2["mask_logits"][1:].float()) > 0.999

        # `G29AsyncTeacherPrefetcher` 2-in-flight cross-stream overlap, zero CUDAGraph static-buffer clobbering, & ring-overrun guard
        assert g29._TEACHER_GMOE_SHIM_REFS[0] == 0
        assert g29._HYENA_SHIM_REFS[0] == 0
        with g29.G29AsyncTeacherPrefetcher(teacher, num_slots=2) as pref:
            fut0 = pref.submit(f_b0, p_b0)
            fut1 = pref.submit(f_b1, p_b1)  # 2nd concurrent submission while `fut0` is still un-waited!
            with pytest.raises(RuntimeError, match="ring overrun"):
                _ = pref.submit(f_b0, p_b0)
            o_p0, _ = fut0.wait()
            o_p1, _ = fut1.wait()
            assert not o_p0["mask_logits"].is_inference()
            assert o_p0["mask_logits"].data_ptr() != o_p1["mask_logits"].data_ptr()
            assert _cos(o_p0["mask_logits"].float(), batched_res[0][0]["mask_logits"].float()) > 0.9999
            assert _cos(o_p1["mask_logits"].float(), batched_res[1][0]["mask_logits"].float()) > 0.9999
            fut0.mark_consumed()
            fut1.mark_consumed()

        # In-place parameter mutation invalidates fast signature & refreshes static MXFP8 experts + CUDAGraph
        assert teacher.model is not None
        with torch.inference_mode(False), torch.no_grad():
            teacher.model.gmoe.experts.w2.add_(0.05)
        out3, _ = teacher.forward_teacher(frames, prompt)
        assert float((out3["mask_logits"] - out2["mask_logits"]).float().abs().max().item()) > 1e-4

        teacher.close()
        assert teacher.static_mxfp8_cache_bytes == 0
        assert teacher.static_mxfp8_experts_cache_bytes == 0
        del teacher
    finally:
        h_compat.uninstall()
    gc.collect()
    assert raw_wref() is None, "G29FastFlagshipV3TeacherV2 retained model reference after close()!"


@requires_sm103
def test_gpu_ptx_sm103a_zero_spills_atomics_div64_barriers(tmp_path: Path) -> None:
    ptx_out = tmp_path / "ptx_out"
    rep = g29.compile_all_specializations(device="cuda:0", save_ptx_dir=ptx_out)
    assert rep["num_specializations"] >= 20
    for n in (64, 128):
        for kind in ("conv", "dk"):
            tags = {row["spec"] for row in rep["specializations"] if row["kernel"] == f"_g29_tc_{kind}_n{n}_kernel"}
            for gs in (8, 16):
                assert any(f"_gs{gs}_" in tag for tag in tags)
                if kind == "dk":
                    for dt in (torch.bfloat16, torch.float16):
                        for bt, bts in ((32, 8), (64, 16)):
                            assert any(tag.startswith(f"dt{dt}_gs{gs}_") and f"_bt{bt}_bts{bts}" in tag for tag in tags)
    assert rep["max_spill_O3_bytes"] == 0
    assert rep["max_spill_RA2_bytes"] == 0
    assert rep["max_spill_RUL2_bytes"] == 0
    assert rep["total_atomics"] == 0
    assert rep["total_div64"] == 0
    assert rep["total_predicated_barriers"] == 0
    assert stat.S_IMODE(os.stat(ptx_out).st_mode) == 0o755
    assert (ptx_out / "g29_ptx_manifest.json").is_file()
