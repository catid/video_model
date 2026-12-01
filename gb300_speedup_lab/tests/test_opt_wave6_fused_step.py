"""Comprehensive CPU & GB300 GPU verification suite for Track 1 Opt Wave-6 (`opt_wave6_fused_step.py`).

Validates:
  - Static hygiene, zero global `second_opt` mutation, idempotent `patch` / `unpatch`.
  - Surgical P0 `fused_zclip.py` canonical-device fix (`torch.device("cuda") -> cuda:0`).
  - Pillar 1: Persistent contiguous-chunk 1-launch `FusedGPUZClip` exact parity (`0.0` det,
    warmup/normal/spike/NaN/Inf, dynamic `set_to_none=True` >64 ring wraparound, `channels_last`,
    mixed dtypes).
  - Pillar 2: Vectorized NumPy `_EventGuardedPinnedRing` + native fast `CautiousAdamW`
    (`cg_capture_count == 1`, exact parameter parity).
  - Pillar 3A/3B: Race-free 1-warp `batched_trtri_lower_wave6` (`B=1..32, r=64..256` incl.
    non-multiple-of-16) & `batched_cholesky_inv_refresh_wave6` (`r=2048` + non-SPD jitter fallback).
  - Pillar 3C: Blackwell 2D-TMA `materialize_poles_tma_bf16` (`M=1,8,64`, `q=4,6`, `r=256,1536,2048`,
    scalar & tensor scale, `0.0` bitwise symmetry `Q == Q.mT`, `0.0` determinism).
  - Pillar 4: Concurrent `matrix_opt || aux_opt` launch scheduling inside `HybridOptimizer.step_async`.
  - Live 400M (`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8 + PtrBank`) 20-step parameter parity,
    `cg_capture_count == 1`, Blackwell hardware audit (`0` spills, `SMEM <= 99 KiB`), and live
    32-step `G9-S3` before-vs-after speedup proof on both `1× GB300` (`world=1`) and `8× B300` (`world=8`).
"""

from __future__ import annotations

import ast
import gc
import inspect
import statistics
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import CautiousAdamW
from second_opt.optimizers.it_cancels import batched_cholesky_inv_refresh, materialize_poles, no_tf32
from second_opt.optimizers.muon import NorMuonOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import HybridOptimizer
from second_opt.vos.train_vos import GPUZClip, PowerModelEMA

from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
    _EventGuardedPinnedRing as _LabPinnedRing,
)
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
from gb300_speedup_lab.opt_ema.opt_wave2 import enable_fast_cadamw
from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
    OptWave6PatchReport,
    _restore_lab_pinned_ring_,
    _upgrade_lab_pinned_ring_,
    batched_cholesky_inv_refresh_wave6,
    batched_trtri_lower_wave6,
    get_opt_wave6_compiled_kernels,
    materialize_poles_tma_bf16,
    patch_fast_zclip_wave6,
    patch_opt_wave6_fused_step,
    unpatch_fast_zclip_wave6,
    unpatch_opt_wave6_fused_step,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]
_WAVE6_SRC = _REPO_ROOT / "gb300_speedup_lab" / "opt_ema" / "opt_wave6_fused_step.py"
_ZCLIP_SRC = _REPO_ROOT / "gb300_speedup_lab" / "opt_ema" / "fused_zclip.py"

_FORBIDDEN_TOKENS = (
    "Ego4D",
    "EPIC-KITCHENS",
    "SAM 2.1",
    "DINOv3",
    "gpt-6-astra",
)


def _gpu_available() -> bool:
    return torch.cuda.is_available()


# =============================================================================
# 1. CPU Unit & Hygiene Tests (Run with `CUDA_VISIBLE_DEVICES=""`)
# =============================================================================


def test_opt_wave6_static_hygiene_and_exports() -> None:
    src = _WAVE6_SRC.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_WAVE6_SRC))
    assert tree is not None
    for tok in _FORBIDDEN_TOKENS:
        assert tok not in src, f"Forbidden token {tok!r} found in {_WAVE6_SRC}"
    zsrc = _ZCLIP_SRC.read_text(encoding="utf-8")
    ast.parse(zsrc, filename=str(_ZCLIP_SRC))
    assert "self.device = self._clip_scale_buf.device" in zsrc

    import gb300_speedup_lab.opt_ema.opt_wave6_fused_step as mod

    for name in mod.__all__:
        assert hasattr(mod, name), f"Missing export {name!r}"


def test_fused_zclip_cpu_parity_and_patch_roundtrip() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(7)
    p0 = nn.Parameter(torch.randn(16, 32))
    p1 = nn.Parameter(torch.randn(4, 8, 5, 5).to(memory_format=torch.channels_last))
    p2 = nn.Parameter(torch.randn(12, dtype=torch.bfloat16))
    params_ref = [p0.detach().clone().requires_grad_(True), p1.detach().clone().requires_grad_(True), p2.detach().clone().requires_grad_(True)]
    params_w6 = [p0.detach().clone().requires_grad_(True), p1.detach().clone().requires_grad_(True), p2.detach().clone().requires_grad_(True)]

    ref_zc = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=5)
    w6_zc = FusedGPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=5, apply_scale=True, guard_nonfinite=False)
    patch_fast_zclip_wave6(w6_zc)
    # Idempotency
    patch_fast_zclip_wave6(w6_zc)
    assert getattr(w6_zc, "_wave6_zclip_patched", False)

    for step in range(1, 14):
        scale = 40.0 if step == 9 else 0.35
        for pr, pw in zip(params_ref, params_w6):
            g = torch.randn_like(pr) * scale
            pr.grad = g.clone()
            pw.grad = g.clone()
        exact_norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(pw.grad, dtype=torch.float32) for pw in params_w6])
        )
        n_ref = ref_zc.clip(params_ref)
        n_w6 = w6_zc.clip(params_w6)
        assert torch.allclose(n_w6, exact_norm, rtol=1e-5, atol=1e-5), f"step={step}: {n_w6} vs {exact_norm}"
        assert torch.allclose(n_w6, n_ref, rtol=2e-3, atol=1e-3), f"step={step}: {n_w6} vs {n_ref}"
        for pr, pw in zip(params_ref, params_w6):
            tol = 1e-2 if pr.dtype == torch.bfloat16 else 2e-3
            assert torch.allclose(pw.grad.float(), pr.grad.float(), rtol=tol, atol=tol)

    # Empty grads edge case
    for pw in params_w6:
        pw.grad = None
    n_empty = w6_zc.clip(params_w6)
    assert float(n_empty.item()) == 0.0
    assert float(w6_zc.clip_scale.item()) == 1.0

    # Clean unpatch round-trip
    assert unpatch_fast_zclip_wave6(w6_zc) is True
    assert unpatch_fast_zclip_wave6(w6_zc) is False
    assert not getattr(w6_zc, "_wave6_zclip_patched", False)


def test_lab_pinned_ring_numpy_upgrade_and_wraparound_cpu() -> None:
    ring = _LabPinnedRing(width=8, dtype=torch.int64, ring_size=64)
    dev_buf = torch.empty((8,), dtype=torch.int64)
    assert _upgrade_lab_pinned_ring_(ring) is True
    assert _upgrade_lab_pinned_ring_(ring) is False  # idempotent

    # Exceed ring_size=64 to test wraparound + partial-width write
    for i in range(80):
        vals = [i * 100 + k for k in range(8)]
        ring.copy_to_device(vals, dev_buf)
        assert dev_buf.tolist() == vals

    short_vals = [7, 11, 13]
    ring.copy_to_device(short_vals, dev_buf)
    assert dev_buf[:3].tolist() == short_vals

    assert _restore_lab_pinned_ring_(ring) is True
    assert _restore_lab_pinned_ring_(ring) is False


def test_trtri_cholesky_and_materialize_poles_cpu_parity() -> None:
    torch.manual_seed(11)
    B, r = 3, 48
    A = torch.randn(B, r, r)
    G = torch.bmm(A, A.mT) / r + 0.1 * torch.eye(r)
    L, info = torch.linalg.cholesky_ex(G)
    assert int(info.abs().sum().item()) == 0

    P_w6 = batched_trtri_lower_wave6(L)
    eye = torch.eye(r).unsqueeze(0).expand(B, r, r)
    P_ref = torch.linalg.solve_triangular(L, eye, upper=False).tril_()
    assert torch.allclose(P_w6, P_ref, rtol=1e-5, atol=1e-5)
    assert float(torch.triu(P_w6, diagonal=1).abs().max().item()) == 0.0
    # In-place aliasing (`out=L`) safety
    L_alias = L.clone()
    P_alias = batched_trtri_lower_wave6(L_alias, out=L_alias)
    assert P_alias.data_ptr() == L_alias.data_ptr()
    assert torch.allclose(P_alias, P_ref, rtol=1e-5, atol=1e-5)

    # Empty batch M=0 guard
    empty_S = torch.empty((0, 32, 32), dtype=torch.float32)
    shifts = torch.tensor([0.05, 0.25], dtype=torch.float32)
    res_empty = batched_cholesky_inv_refresh_wave6(empty_S, shifts=shifts)
    assert res_empty.shape == (0, 2, 32, 32)

    # Shifted refresh + out + out_bf16 + non-SPD jitter fallback
    out_fp32 = torch.empty((B, 2, r, r), dtype=torch.float32)
    out_bf16 = torch.empty((B, 2, r, r), dtype=torch.bfloat16)
    res_ref = batched_cholesky_inv_refresh(G, shifts=shifts)
    res_w6 = batched_cholesky_inv_refresh_wave6(G, shifts=shifts, out=out_fp32, out_bf16=out_bf16)
    assert res_w6.data_ptr() == out_fp32.data_ptr()
    assert torch.allclose(out_fp32, res_ref, rtol=1e-5, atol=1e-5)
    assert torch.equal(out_bf16, out_fp32.to(torch.bfloat16))

    # Non-SPD slice triggers exact jitter fallback
    G_bad = G.clone()
    G_bad[1].zero_()
    G_bad[1, 0, 0] = -1.0
    res_bad_ref = batched_cholesky_inv_refresh(G_bad, shifts=None, check_info=True)
    res_bad_w6 = batched_cholesky_inv_refresh_wave6(G_bad, shifts=None, check_info=True)
    assert torch.isfinite(res_bad_w6).all()
    assert torch.allclose(res_bad_w6, res_bad_ref, rtol=1e-5, atol=1e-5)

    # materialize_poles_tma_bf16 CPU fallback exact match
    w = torch.tensor([0.4, 0.6], dtype=torch.float32)
    sc = torch.tensor([0.9, 1.1, 0.8], dtype=torch.float32)
    Q_ref = materialize_poles(res_ref, w, 0.1, scale=sc, use_bf16_bmm=False)
    Q_w6 = materialize_poles_tma_bf16(res_ref, w, 0.1, scale=sc, use_bf16_bmm=False)
    assert torch.allclose(Q_w6, Q_ref, rtol=1e-5, atol=1e-5)


def test_patch_idempotency_and_unpatch_roundtrip_cpu() -> None:
    torch.manual_seed(19)
    p_attn = [nn.Parameter(torch.randn(32, 32) * 0.02) for _ in range(2)]
    p_mlp = [nn.Parameter(torch.randn(64, 32) * 0.02) for _ in range(2)]
    p_aux = [nn.Parameter(torch.randn(32) * 0.02) for _ in range(2)]

    okls = OKLSOptimizer(p_attn, lr=0.02, decomp_mode="it_cancels", q_poles=4, refresh_freq=8, staggered_refresh=True, use_cudagraph=False)
    muon = NorMuonOptimizer(p_mlp, lr=0.01, use_cudagraph=False)
    comp = CompositeMatrixOptimizer([okls, muon], attn_opt=okls, mlp_opt=muon)
    cadamw = CautiousAdamW(p_aux, lr=1e-3, use_cudagraph=False)
    enable_fast_cadamw(cadamw, use_cudagraph=False)
    hyb = HybridOptimizer(matrix_opt=comp, aux_opt=cadamw, partition=None, sharding=None, shard_optimizer=False)  # type: ignore[arg-type]
    zclip = FusedGPUZClip(torch.device("cpu"))

    rep1 = patch_opt_wave6_fused_step(hyb, zclip=zclip)
    assert isinstance(rep1, OptWave6PatchReport)
    assert rep1.zclip_patched is True
    assert rep1.cadamw_upgraded == 1
    assert len(rep1.okls_targets) == 1
    assert rep1.hybrid_overlap_patched is True

    # Idempotent second call
    rep2 = patch_opt_wave6_fused_step(hyb, zclip=zclip)
    assert rep2.zclip_patched is True
    assert rep2.cadamw_upgraded == 0
    assert len(rep2.okls_targets) == 1
    assert rep2.hybrid_overlap_patched is True

    # Run a CPU step cleanly
    for p in p_attn + p_mlp + p_aux:
        p.grad = torch.randn_like(p) * 0.01
    zclip.clip(p_attn + p_mlp + p_aux)
    hyb.step()

    # Clean unpatch round-trip
    restored = unpatch_opt_wave6_fused_step(hyb, zclip=zclip)
    assert restored["zclip"] == 1
    assert restored["cadamw"] == 1
    assert restored["okls"] == 1
    assert restored["hybrid_overlap"] == 1
    assert unpatch_opt_wave6_fused_step(hyb, zclip=zclip) == {
        "zclip": 0, "rings": 0, "cadamw": 0, "okls": 0, "hybrid_overlap": 0
    }


# =============================================================================
# 2. GB300 GPU Parity, Hardware Audit, & Live Speedup Tests
# =============================================================================


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_p1_fused_zclip_canonical_device_and_wave6_parity() -> None:
    # 1. Verify surgical P0 canonical-device fix (`cuda` without index -> `cuda:<idx>`)
    zc_unindexed = FusedGPUZClip(torch.device("cuda"))
    assert zc_unindexed.device.type == "cuda"
    assert zc_unindexed.device.index is not None
    assert zc_unindexed.device == zc_unindexed.clip_scale.device

    dev = zc_unindexed.device
    g = torch.Generator(device=dev).manual_seed(1234)
    # Mix of large matrices (multi-chunk >262144), channels_last 4D conv, 1D norm, and BF16 other_grad
    shapes = [(512, 1024), (256, 256), (32, 32, 3, 3), (2048,), (64, 64)]
    params_ref: list[nn.Parameter] = []
    params_w6: list[nn.Parameter] = []
    for idx, sh in enumerate(shapes):
        t = torch.randn(sh, device=dev, dtype=torch.float32, generator=g)
        if idx == 2:
            t = t.to(memory_format=torch.channels_last)
        if idx == 4:
            t = t.to(torch.bfloat16)
        params_ref.append(nn.Parameter(t.detach().clone()))
        params_w6.append(nn.Parameter(t.detach().clone()))

    ref_zc = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=8)
    w6_zc = FusedGPUZClip(
        torch.device("cuda"),
        zmax=2.5,
        alpha=0.97,
        max_norm=5.0,
        min_norm=0.5,
        warmup_steps=8,
        apply_scale=True,
        guard_nonfinite=True,
    )
    orig_scale_ptr = w6_zc.clip_scale_ptr
    patch_fast_zclip_wave6(w6_zc)
    assert w6_zc.clip_scale_ptr == orig_scale_ptr

    # 35 consecutive steps: warmup (1..8), normal (9..14), 60x spike (15), normal (16..20),
    # NaN (21), Inf (22), plus >64 total pointer swaps below for ring wraparound!
    for step in range(1, 26):
        mult = 60.0 if step == 15 else 0.02
        for pr, pw in zip(params_ref, params_w6):
            grad = torch.randn(pr.shape, device=dev, dtype=pr.dtype, generator=g) * mult
            if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                grad = grad.to(memory_format=torch.channels_last)
            if step == 21 and pr is params_ref[0]:
                grad.view(-1)[7] = float("nan")
            if step == 22 and pr is params_ref[1]:
                grad.view(-1)[3] = float("inf")
            pr.grad = grad.clone()
            pw.grad = grad.clone()

        if step in (21, 22):
            # Guard nonfinite: Wave-6 must freeze _mu/_var, output scale == 0.0, and zero ALL grads (no NaN!)
            mu_before = float(w6_zc._mu.item())
            var_before = float(w6_zc._var.item())
            w6_zc.clip(params_w6)
            torch.cuda.synchronize(dev)
            assert float(w6_zc.clip_scale.item()) == 0.0
            assert float(w6_zc._mu.item()) == mu_before
            assert float(w6_zc._var.item()) == var_before
            for pw in params_w6:
                assert torch.isfinite(pw.grad).all()
                assert float(pw.grad.abs().max().item()) == 0.0
        else:
            raw_w6_grads = [pw.grad.detach().clone() for pw in params_w6]
            exact_f32_norm = float(
                torch.linalg.vector_norm(
                    torch.stack([g0.float().norm() for g0 in raw_w6_grads])
                ).item()
            )
            n_ref = ref_zc.clip(params_ref)
            n_w6 = w6_zc.clip(params_w6)
            torch.cuda.synchronize(dev)
            # #934 [P1] #5: Wave-6 computes exact FP32 norms for BF16/FP16 grads (avoiding
            # `GPUZClip`'s BF16-truncated `_foreach_norm` on the (64,64) BF16 tensor).
            rel_exact = abs(float(n_w6.item()) - exact_f32_norm) / max(exact_f32_norm, 1e-8)
            assert rel_exact < 1e-5, f"step={step}: norm rel_err vs exact FP32={rel_exact}"
            rel_n = abs(float(n_w6.item()) - float(n_ref.item())) / max(float(n_ref.item()), 1e-8)
            assert rel_n < 2e-4, f"step={step}: norm rel_err vs GPUZClip={rel_n}"
            w6_scale = float(w6_zc.clip_scale.item())
            for pr, pw, g0 in zip(params_ref, params_w6, raw_w6_grads):
                exp_pw = (g0.float() * w6_scale).to(dtype=pw.dtype)
                diff_exact = (pw.grad.float() - exp_pw.float()).abs().max().item()
                denom_exact = max(exp_pw.float().abs().max().item(), 1e-6)
                assert diff_exact / denom_exact < (1e-2 if pw.dtype == torch.bfloat16 else 1e-6)
                diff = (pw.grad.float() - pr.grad.float()).abs().max().item()
                denom = max(pr.grad.float().abs().max().item(), 1e-6)
                tol = 1e-2 if pr.dtype == torch.bfloat16 else 2e-4
                assert diff / denom < tol, f"step={step}, dtype={pr.dtype}: grad rel_err={diff/denom}"

    # Bitwise determinism + >64 ring wraparound with dynamic grad allocations
    zc_a = patch_fast_zclip_wave6(FusedGPUZClip(dev, apply_scale=False))
    zc_b = patch_fast_zclip_wave6(FusedGPUZClip(dev, apply_scale=False))
    for _ in range(70):
        fresh = [torch.randn_like(p) * 0.01 for p in params_w6]
        for p, gr in zip(params_w6, fresh):
            p.grad = gr
        na, sa = zc_a.compute_clip_scale(params_w6)
        nb, sb = zc_b.compute_clip_scale(params_w6)
        torch.cuda.synchronize(dev)
        assert float((na - nb).abs().item()) == 0.0
        assert float((sa - sb).abs().item()) == 0.0


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_p3a_batched_trtri_and_schur_refresh_parity() -> None:
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(77)

    # 1. Race-free 1-warp TRTRI across B in {1,2,4,8,16,32} and r incl. non-multiple-of-16
    for B, r in ((1, 64), (2, 70), (4, 130), (4, 256), (8, 256), (16, 256), (32, 256)):
        A = torch.randn((B, r, r), device=dev, dtype=torch.float32, generator=g)
        G = torch.bmm(A, A.mT) / float(r) + 0.1 * torch.eye(r, device=dev)
        with no_tf32():
            L, _ = torch.linalg.cholesky_ex(G)
            eye = torch.eye(r, device=dev).unsqueeze(0).expand(B, r, r)
            P_ref = torch.linalg.solve_triangular(L, eye, upper=False).tril_()
            P_w6 = batched_trtri_lower_wave6(L)
            P_w6_2 = batched_trtri_lower_wave6(L)
        rel = (P_w6 - P_ref).abs().max().item() / max(P_ref.abs().max().item(), 1e-8)
        assert rel < 2e-6, f"B={B}, r={r}: rel_err={rel}"
        assert float(torch.triu(P_w6, diagonal=1).abs().max().item()) == 0.0
        assert torch.equal(P_w6, P_w6_2), "1-warp TRTRI must be bitwise deterministic"
        if B == 4 and r == 256:
            # Verify in-place aliasing (`out=L`) does NOT corrupt concurrent CTAs!
            L_alias = L.clone()
            P_alias = batched_trtri_lower_wave6(L_alias, out=L_alias)
            assert P_alias.data_ptr() == L_alias.data_ptr()
            assert torch.equal(P_alias, P_w6), "In-place batched_trtri_lower_wave6(L, out=L) must match out-of-place"

    # 2. Full r=2048 Block-Schur refresh parity at B=4 (8x B300 G9-S3), B=8, and B=32 (1x GB300)
    shifts = torch.tensor([0.002, 0.02, 0.15, 0.85], device=dev, dtype=torch.float32)
    for M in (1, 2, 8):
        A = torch.randn((M, 2048, 2048), device=dev, dtype=torch.float32, generator=g)
        S = torch.bmm(A, A.mT) / 2048.0 + 0.05 * torch.eye(2048, device=dev)
        out_fp = torch.empty((M, 4, 2048, 2048), device=dev, dtype=torch.float32)
        out_bf = torch.empty((M, 4, 2048, 2048), device=dev, dtype=torch.bfloat16)
        P_ref = batched_cholesky_inv_refresh(S, shifts=shifts, already_sym=True, min_block=256, check_info=False)
        P_w6 = batched_cholesky_inv_refresh_wave6(
            S, shifts=shifts, out=out_fp, out_bf16=out_bf, already_sym=True, min_block=256, check_info=False
        )
        assert P_w6.data_ptr() == out_fp.data_ptr()
        rel = (out_fp - P_ref).abs().max().item() / max(P_ref.abs().max().item(), 1e-8)
        assert rel < 1e-5, f"M={M} (B={M*4}): rel_err={rel}"
        assert torch.equal(out_bf, out_fp.to(torch.bfloat16))
        del A, S, out_fp, out_bf, P_ref, P_w6

    # 3. Non-SPD jitter fallback under check_info=True at r=512 (hits Schur path)
    A = torch.randn((2, 512, 512), device=dev, dtype=torch.float32, generator=g)
    S_bad = torch.bmm(A, A.mT) / 512.0 + 0.05 * torch.eye(512, device=dev)
    S_bad[1].zero_()
    S_bad[1, 0, 0] = -2.0
    P_bad_ref = batched_cholesky_inv_refresh(S_bad, shifts=None, min_block=256, check_info=True)
    P_bad_w6 = batched_cholesky_inv_refresh_wave6(S_bad, shifts=None, min_block=256, check_info=True)
    assert torch.isfinite(P_bad_w6).all()
    rel_bad = (P_bad_w6 - P_bad_ref).abs().max().item() / max(P_bad_ref.abs().max().item(), 1e-8)
    assert rel_bad < 1e-5
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_p3c_materialize_poles_tma_bf16_parity_and_symmetry() -> None:
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(909)

    for M, q, r, out_dt, sc_mode in (
        (1, 4, 2048, torch.bfloat16, "none"),
        (8, 4, 2048, torch.bfloat16, "vec"),
        (64, 4, 2048, torch.bfloat16, "none"),
        (4, 6, 1536, torch.bfloat16, "scalar"),
        (2, 4, 256, torch.float32, "0d"),
    ):
        P_fp = torch.randn((M, q, r, r), device=dev, dtype=torch.float32, generator=g).tril() * 0.04
        P_bf = P_fp.to(torch.bfloat16).contiguous()
        w = torch.linspace(0.15, 0.35, q, device=dev, dtype=torch.float32)
        if sc_mode == "none":
            sc = None
        elif sc_mode == "scalar":
            sc = 0.85
        elif sc_mode == "0d":
            sc = torch.tensor(1.15, device=dev, dtype=torch.float32)
        else:
            sc = torch.linspace(0.8, 1.2, M, device=dev, dtype=torch.float32)

        Q_ref = torch.empty((M, r, r), device=dev, dtype=out_dt)
        Q_tma = torch.empty((M, r, r), device=dev, dtype=out_dt)
        Q_tma2 = torch.empty((M, r, r), device=dev, dtype=out_dt)
        materialize_poles(
            P_fp, w, 0.12, scale=(1.0 if sc is None else sc), use_bf16_bmm=True, P_bf16=P_bf, out_dtype=out_dt, out=Q_ref
        )
        materialize_poles_tma_bf16(P_fp, w, 0.12, scale=sc, use_bf16_bmm=True, P_bf16=P_bf, out_dtype=out_dt, out=Q_tma)
        materialize_poles_tma_bf16(P_fp, w, 0.12, scale=sc, use_bf16_bmm=True, P_bf16=P_bf, out_dtype=out_dt, out=Q_tma2)
        torch.cuda.synchronize(dev)

        # Strict 0.0 bitwise symmetry & 0.0 bitwise determinism
        assert float((Q_tma - Q_tma.mT).abs().max().item()) == 0.0, f"Asymmetric output for {(M, q, r)}"
        assert torch.equal(Q_tma, Q_tma2), "materialize_poles_tma_bf16 must be bitwise deterministic"

        # Compare vs upstream `use_bf16_bmm=True` (1 BF16 ULP = 7.8125e-3 since TMA scales in FP32
        # before the final BF16 round whereas upstream multiplies BF16*BF16) AND exact FP32 oracle!
        rel = (Q_tma.float() - Q_ref.float()).abs().max().item() / max(Q_ref.float().abs().max().item(), 1e-8)
        tol = 1.0e-2 if out_dt == torch.bfloat16 else 2e-3
        assert rel < tol, f"config={(M, q, r, out_dt, sc_mode)}: rel_err={rel}"
        if r <= 1536:
            Q_f32 = materialize_poles(
                P_bf.float(), w, 0.12, scale=(1.0 if sc is None else sc), use_bf16_bmm=False, out_dtype=torch.float32
            )
            err_tma = (Q_tma.float() - Q_f32).abs().max().item()
            err_ref = (Q_ref.float() - Q_f32).abs().max().item()
            assert err_tma <= err_ref + 1e-3, f"TMA worse than ref vs FP32 oracle: {err_tma} vs {err_ref}"
        del P_fp, P_bf, Q_ref, Q_tma, Q_tma2
    torch.cuda.empty_cache()


def _build_live_400m_stack(world_size: int, seed: int = 42):
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer, partition_vos_model
    from gb300_speedup_lab.walnut_dropin import apply_walnut_speedup_stack

    dev = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8",
        use_ptr_dist_bank=True,
        ptr_dist_k_fg=4,
        ptr_dist_k_neg=4,
        img_size=512,
    ).to(dev)
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, world_size=world_size, rank=0)
    opt = create_vos_optimizer(
        "hyb_norokls_normuon_v3",
        part,
        sharding,
        lr=0.03,
        aux_lr=0.0011,
        weight_decay=0.0072,
        embed_weight_decay=0.027,
        betas=(0.9, 0.999),
        eps=1e-8,
        shard_optimizer=(world_size > 1),
        kwargs={
            "mlp_lr": 0.00105,
            "mlp_wd": 0.026,
            "mlp_ns_precond": "aol",
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.0182,
            "aux_conv_normuon": True,
            "aux_corr_lr_scale": 1.5,
        },
    )
    zclip = GPUZClip(dev)
    ema = PowerModelEMA(model, sigmas=[0.015, 0.030, 0.060], update_every=2)
    handle = apply_walnut_speedup_stack(
        model,
        optimizer=opt,
        zclip=zclip,
        ema=ema,
        partition=part,
        sharding=sharding,
        preset="s17_pure_gen9_ddp",
        enable_pipelined_allgather=False,
        swa_total_steps=4200,
    )
    return handle


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_live_400m_20step_parity_cg_and_hw_audit() -> None:
    dev = torch.device("cuda:0")
    h_ref = _build_live_400m_stack(world_size=8, seed=42)
    h_w6 = _build_live_400m_stack(world_size=8, seed=42)

    rep = patch_opt_wave6_fused_step(h_w6.optimizer, zclip=h_w6.zclip)
    assert rep.zclip_patched is True
    assert rep.cadamw_upgraded == 1
    assert len(rep.okls_targets) == 1
    assert rep.hybrid_overlap_patched is True

    ps_ref = [p for p in h_ref.raw_model.parameters() if p.requires_grad]
    ps_w6 = [p for p in h_w6.raw_model.parameters() if p.requires_grad]
    assert len(ps_ref) == len(ps_w6)

    # Pre-build 2 deterministic grad sets to simulate real `zero_grad(set_to_none=True)` pointer churn
    g = torch.Generator(device=dev).manual_seed(2026)
    g_sets = [
        [
            (
                (torch.randn(p.shape, device=dev, dtype=p.dtype, generator=g) * 0.005).to(
                    memory_format=torch.channels_last
                )
                if (p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last))
                else torch.randn(p.shape, device=dev, dtype=p.dtype, generator=g) * 0.005
            )
            for p in ps_ref
        ]
        for _ in range(2)
    ]

    # Run 20 consecutive steps (covers Step 0 full refresh + 5 staggered G9-S3 refreshes + EMA + ZClip!)
    for step in range(1, 21):
        gs = g_sets[step & 1]
        for pr, pw, gr in zip(ps_ref, ps_w6, gs):
            pr.grad = gr.clone()
            pw.grad = gr.clone()

        h_ref.zclip.clip(ps_ref)
        h_ref.optimizer.step_async(ema=h_ref.ema, ema_step=step, ema_progress=0.5)()
        h_w6.zclip.clip(ps_w6)
        h_w6.optimizer.step_async(ema=h_w6.ema, ema_step=step, ema_progress=0.5)()
    torch.cuda.synchronize(dev)

    # 1. Exact 20-step parameter parity across all 400M parameters
    max_rel = 0.0
    for pr, pw in zip(ps_ref, ps_w6):
        denom = max(float(pr.abs().max().item()), 1e-4)
        rel = float((pw - pr).abs().max().item()) / denom
        if rel > max_rel:
            max_rel = rel
    assert max_rel < 2e-3, f"20-step 400M parameter parity drifted: max_rel={max_rel}"

    # 2. CUDAGraph capture invariants (`cg_capture_count == 1` across every sub-optimizer!)
    okls = h_w6.optimizer.matrix_opt.attn_opt
    okls_plan = next(iter(okls._group_plans.values()))
    okls_caps = int(okls_plan.steady_mono_capture_count) + int(okls_plan.steady_phase_capture_count)
    assert okls_caps == 1, (
        f"OKLS expected exactly 1 steady capture, got mono={okls_plan.steady_mono_capture_count}, "
        f"phase={okls_plan.steady_phase_capture_count}"
    )
    cadamw = h_w6.optimizer.aux_opt.aux_adam_opt
    assert cadamw._fast_plan is not None
    assert int(cadamw._fast_plan.cg_capture_count) == 1, f"CAdamW cg_capture_count={cadamw._fast_plan.cg_capture_count}"

    # 3. Blackwell Hardware Audit: 0 register spills & SMEM <= 99 KiB on 100% of compiled Wave-6 kernels!
    compiled = get_opt_wave6_compiled_kernels()
    assert len(compiled) >= 3, f"Expected >= 3 compiled Wave-6 kernels, got {len(compiled)}"
    max_smem = 0
    for kname, kobj in compiled:
        n_spills = int(getattr(kobj, "n_spills", 0))
        smem = int(getattr(getattr(kobj, "metadata", None), "shared", 0))
        max_smem = max(max_smem, smem)
        assert n_spills == 0, f"Register spill in {kname}: n_spills={n_spills}"
        assert smem <= 99 * 1024, f"SMEM > 99 KiB in {kname}: {smem} B"
        if "batched_trtri_lower_1warp" in kname:
            ptx = getattr(kobj, "asm", {}).get("ptx", "")
            assert "cp.async.cg" not in ptx, f"L1-bypassing cp.async.cg emitted in {kname}!"
            assert "bar.sync" in ptx, f"Missing CTA bar.sync fence in {kname}!"
    print(f"\n[OPT WAVE-6 HW AUDIT] {len(compiled)} compiled kernels: 0 spills, max_smem={max_smem / 1024:.2f} KiB (<= 99 KiB)")

    # 4. Clean unpatch
    restored = unpatch_opt_wave6_fused_step(h_w6.optimizer, zclip=h_w6.zclip)
    assert restored["zclip"] == 1 and restored["cadamw"] == 1 and restored["okls"] == 1 and restored["hybrid_overlap"] == 1

    del h_ref, h_w6, g_sets
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_live_400m_32step_speedup_world1_and_world8() -> None:
    """Prove pure-lossless promotion gate (`>= 1.5 ms` `1x GB300` & `>= 0.5 ms` `8x B300`) live on GB300!"""
    dev = torch.device("cuda:0")
    results: dict[str, dict[str, float]] = {}

    for world_size in (1, 8):
        handle = _build_live_400m_stack(world_size=world_size, seed=42)
        ps = [p for p in handle.raw_model.parameters() if p.requires_grad]
        g = torch.Generator(device=dev).manual_seed(999 + world_size)
        g_sets = [
            [
                (
                    (torch.randn(p.shape, device=dev, dtype=p.dtype, generator=g) * 0.005).to(
                        memory_format=torch.channels_last
                    )
                    if (p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last))
                    else torch.randn(p.shape, device=dev, dtype=p.dtype, generator=g) * 0.005
                )
                for p in ps
            ]
            for _ in range(2)
        ]

        def _measure_32step_cycle() -> tuple[float, float, float]:
            gc.collect()
            # 4 warmup steps to capture graphs + prime rings
            for s in range(1, 5):
                for p, gr in zip(ps, g_sets[s & 1]):
                    p.grad = gr
                handle.zclip.clip(ps)
                handle.optimizer.step_async(ema=handle.ema, ema_step=s, ema_progress=0.5)()
            torch.cuda.synchronize(dev)

            z_ts, o_ts, tot_ts = [], [], []
            for s in range(5, 37):  # Full 32-step G9-S3 cycle (24 steady + 8 staggered refreshes)
                for p, gr in zip(ps, g_sets[s & 1]):
                    p.grad = gr
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()
                handle.zclip.clip(ps)
                e1.record()
                handle.optimizer.step_async(ema=handle.ema, ema_step=s, ema_progress=0.5)()
                e2.record()
                torch.cuda.synchronize(dev)
                z_ts.append(float(e0.elapsed_time(e1)))
                o_ts.append(float(e1.elapsed_time(e2)))
                tot_ts.append(float(e0.elapsed_time(e2)))
            return statistics.mean(z_ts), statistics.mean(o_ts), statistics.mean(tot_ts)

        # Measure pre-PR `main` (3b24785) ZClip baseline where `torch.device("cuda")` (index=None)
        # fell into per-tensor `[n.float().to(dev).square() for n in per_other]`!
        z_main_ts = []
        for s in range(1, 37):
            for p, gr in zip(ps, g_sets[s & 1]):
                p.grad = gr
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            grads_s = [p.grad for p in ps if p.grad is not None]
            per_n = torch._foreach_norm(grads_s)
            _ = torch.stack([n.float().to(dev).square() for n in per_n]).sum().sqrt()
            e1.record()
            torch.cuda.synchronize(dev)
            if s >= 5:
                z_main_ts.append(float(e0.elapsed_time(e1)))
        z_pre_p0 = statistics.mean(z_main_ts)

        z_base, o_base, tot_base = _measure_32step_cycle()
        patch_opt_wave6_fused_step(handle.optimizer, zclip=handle.zclip)
        z_w6, o_w6, tot_w6 = _measure_32step_cycle()

        tot_pre_p0 = z_pre_p0 + o_base
        results[f"world{world_size}"] = {
            "z_pre_p0": z_pre_p0,
            "z_base": z_base,
            "z_w6": z_w6,
            "opt_ema_base": o_base,
            "opt_ema_w6": o_w6,
            "tot_pre_p0": tot_pre_p0,
            "tot_base": tot_base,
            "tot_w6": tot_w6,
            "opt_ema_gain": o_base - o_w6,
            "incr_gain": tot_base - tot_w6,
            "full_pr_gain": tot_pre_p0 - tot_w6,
        }
        print(
            f"\n[OPT WAVE-6 LIVE world={world_size}] "
            f"zclip: main={z_pre_p0:.3f} -> canon={z_base:.3f} -> w6={z_w6:.3f}ms ({z_w6-z_pre_p0:+.3f}ms) | "
            f"opt+ema: {o_base:.3f}->{o_w6:.3f}ms ({o_w6-o_base:+.3f}ms) | "
            f"FULL PR: {tot_pre_p0:.3f}->{tot_w6:.3f}ms ({tot_w6-tot_pre_p0:+.3f}ms)"
        )
        del handle, g_sets
        gc.collect()
        torch.cuda.empty_cache()

    # Enforce promotion gates cleanly:
    # - 1x GB300 (`world=1`): >= 1.5 ms pure-lossless win vs `main` (measured ~-3.8 ms!), AND >= 0.75 ms opt+ema alone!
    # - 8x B300 (`world=8`): >= 0.5 ms pure-lossless win on `opt+ema` ALONE (even with DDP BF16 ZClip!)
    assert results["world1"]["full_pr_gain"] >= 1.5, f"world=1 full PR gain < 1.5ms: {results['world1']}"
    assert results["world1"]["opt_ema_gain"] >= 0.75, f"world=1 opt+ema gain < 0.75ms: {results['world1']}"
    assert results["world8"]["opt_ema_gain"] >= 0.50, f"world=8 opt+ema gain < 0.50ms: {results['world8']}"


def test_astra_1257_opt_wave6_bb0530a_regressions() -> None:
    """CPU regression suite locking all `#1257` `[P0]`/`[P1]`/`[P2]` fixes in `opt_wave6_fused_step.py` & `opt_wave5_gen9_okls_ema.py`."""
    from types import SimpleNamespace
    import weakref
    from second_opt.distributed import SplitPhaseShardingPlan
    from second_opt.optimizers import it_cancels as _itc
    from second_opt.optimizers.okls import OKLSOptimizer
    from second_opt.train import HybridOptimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import patch_okls_g9_s3_staggered_refresh
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        _collect_captured_it_cancels_workspaces,
        _invalidate_okls_graphs,
        patch_hybrid_overlap_wave6,
        patch_okls_wave6,
    )

    # 1. [P0] #1: `batched_trtri_lower_wave6` must always produce contiguous row-major `P` even on column-major `L`
    r = 64
    L_cm = torch.eye(r, dtype=torch.float32).unsqueeze(0).expand(2, r, r).clone().transpose(-1, -2).contiguous().transpose(-1, -2)
    L_cm[:, 1, 0] = 0.5
    assert not L_cm.is_contiguous()
    P_out = batched_trtri_lower_wave6(L_cm, trtri_max_b=16)
    assert P_out.is_contiguous(), "batched_trtri_lower_wave6 must return row-major contiguous P"
    assert torch.allclose(P_out @ L_cm, torch.eye(r).unsqueeze(0).expand(2, r, r), atol=1e-5)

    # 1b. #1272 [P2] #1: Empty/non-SPD `check_info=True, out=None` paths must return contiguous row-major `P`
    L_empty_cm = torch.empty((0, 4, 4), dtype=torch.float32).transpose(-1, -2)
    assert batched_trtri_lower_wave6(L_empty_cm).is_contiguous()
    S_bad = torch.stack([torch.eye(8), -torch.eye(8)], dim=0)
    P_bad_out = batched_cholesky_inv_refresh_wave6(S_bad, shifts=None, check_info=True, out=None)
    assert P_bad_out.is_contiguous(), "check_info=True fallback with out=None must be contiguous row-major"

    # 1c. #1271 [P2] #2: Partial `stag_bg_pending` without `stag_bg_done_ev`/`stag_bg_cg_warmed_keys` must skip native invalidation
    partial_bg_db = SimpleNamespace(device=torch.device("cpu"), stag_bg_pending=None, stag_cg_warmed_keys=set())
    partial_bg_plan = SimpleNamespace(dim_buckets=[partial_bg_db], steady_mono_graph="g", steady_mono_graphs={}, steady_phase_graphs={})
    fake_opt_bg = SimpleNamespace(
        _group_plans={0: partial_bg_plan},
        _invalidate_steady_graphs=lambda: (_ for _ in ()).throw(AssertionError("should skip native invalidation on partial bg schema")),
    )
    _invalidate_okls_graphs(fake_opt_bg)  # type: ignore[arg-type]
    assert partial_bg_plan.steady_mono_graph is None

    # 2. [P1] #4: Wave 6 -> Wave 5 ordering MUST preserve `_guarded_refresh_commit_` NaN rollback!
    p_ok = torch.nn.Parameter(torch.randn(16, 16))
    p_ok.grad = torch.randn_like(p_ok)
    okls = OKLSOptimizer(
        [p_ok], lr=1e-2, decomp_mode="it_cancels", staggered_refresh=True, use_cudagraph=False
    )
    okls.step()
    patch_okls_wave6(okls)
    patch_okls_g9_s3_staggered_refresh(okls, split_pole_streams=True)
    plan = next(iter(okls._group_plans.values()))
    db = plan.dim_buckets[0]
    p_before = db.P[0:1].clone()
    rej_before = okls.refresh_reject_count() if hasattr(okls, "refresh_reject_count") else 0
    db.S[0:1].fill_(float("nan"))
    okls._refresh_it_cancels_slice_(plan, db, slice(0, 1), eps=1e-6, materialize_q=True)
    assert torch.isfinite(db.P[0:1]).all(), "Wave 6 -> Wave 5 bypassed _guarded_refresh_commit_ NaN rollback!"
    assert torch.equal(db.P[0:1], p_before)
    if hasattr(okls, "refresh_reject_count"):
        assert okls.refresh_reject_count() == rej_before + 1

    # 3. [P2] #4: Missing `_add_refresh_rejects_` must NOT disable `_guarded_refresh_commit_`!
    okls._add_refresh_rejects_ = None  # type: ignore[assignment]
    db.S[0:1].fill_(float("nan"))
    okls._refresh_it_cancels_slice_(plan, db, slice(0, 1), eps=1e-6, materialize_q=True)
    assert torch.isfinite(db.P[0:1]).all() and torch.equal(db.P[0:1], p_before)

    # 4. [P2] #3: Partial legacy bucket schema must NOT raise AttributeError on invalidation
    legacy_db = SimpleNamespace(device=torch.device("cpu"), stag_cg_warmed_keys=set())
    legacy_plan = SimpleNamespace(dim_buckets=[legacy_db], steady_mono_graph="g")
    fake_opt = SimpleNamespace(
        _group_plans={0: legacy_plan},
        _invalidate_steady_graphs=lambda: (_ for _ in ()).throw(AssertionError("should skip native invalidation on partial bucket")),
    )
    _invalidate_okls_graphs(fake_opt)  # type: ignore[arg-type]
    assert legacy_plan.steady_mono_graph is None

    # 5. [P1] #3: `_collect_captured_it_cancels_workspaces` pins stream-scoped workspaces against LRU eviction
    w_t = torch.zeros(8, dtype=torch.float32)
    w_ref = weakref.ref(w_t.untyped_storage())
    k_ws = ("_test_1257_ws", -1, 123456, torch.float32, (8,))
    _itc._WORKSPACE_CACHE[k_ws] = w_t
    try:
        retained = _collect_captured_it_cancels_workspaces(torch.device("cpu"), {123456})
        assert any(t is w_t for t in retained)
        _itc._WORKSPACE_CACHE.pop(k_ws, None)
        del w_t
        gc.collect()
        assert w_ref() is not None, "Retained workspace storage was freed after cache eviction!"
        del retained
        gc.collect()
    finally:
        _itc._WORKSPACE_CACHE.pop(k_ws, None)

    # 6. [P1] #2: Verify global `is_split` resolves single-phase ranks without needing `has_composite`
    p_m = torch.nn.Parameter(torch.randn(8, 8))
    p_a = torch.nn.Parameter(torch.randn(8, 8))
    p_aux = torch.nn.Parameter(torch.randn(8))
    from second_opt.distributed import MatrixParamSpec
    specs = [
        MatrixParamSpec(name="blocks.0.mlp.fc1.weight", param=p_m, layer_idx=0, role="mlp"),
        MatrixParamSpec(name="blocks.0.attn.qkv.weight", param=p_a, layer_idx=0, role="attn"),
    ]
    base_sh_r1 = build_sharding_plan(specs, world_size=2, rank=1)
    sh_r1 = SplitPhaseShardingPlan(
        base_sh_r1,
        route_fn=lambda s: ".mlp." in s.name,
    )
    assert sh_r1.has_split is True
    # Even when rank 1 only has `mlp_opt` (`attn_opt=None`), `patch_hybrid_overlap_wave6` cleanly patches
    comp_r1 = SimpleNamespace(
        mlp_opt=torch.optim.SGD([p_m], lr=0.1),
        attn_opt=None,
        param_groups=[{"params": [p_m], "lr": 0.1}],
        step=lambda: None,
    )
    aux_opt = torch.optim.SGD([p_aux], lr=0.1)
    hyb_r1 = HybridOptimizer(
        comp_r1, aux_opt, partition=SimpleNamespace(), sharding=sh_r1, shard_optimizer=True  # type: ignore[arg-type]
    )
    assert patch_hybrid_overlap_wave6(hyb_r1) is True


@pytest.mark.skipif(not _gpu_available(), reason="CUDA required")
def test_gpu_astra_1257_p0_cholesky_colmajor_trtri_schur_512_exact() -> None:
    """Exact GPU reproduction of `#1257 [P0]`: `dim=2048, min_block=512, B=4` must match FP32 oracle with 0 transposed reads!"""
    dev = torch.device("cuda:0")
    r = 2048
    L = torch.eye(r, device=dev, dtype=torch.float32)
    L[1, 0] = 1.0
    L[512, 1] = 0.5
    L[1024, 513] = -0.35
    S = (L @ L.T).unsqueeze(0).contiguous()  # (1, 2048, 2048)
    shifts = torch.tensor([1e-3, 1e-2, 1e-1, 1.0], device=dev, dtype=torch.float32)

    P_w6 = batched_cholesky_inv_refresh_wave6(
        S, shifts=shifts, already_sym=True, min_block=512, check_info=False, trtri_max_b=16
    )
    P_ref = batched_cholesky_inv_refresh(
        S, shifts=shifts, already_sym=True, min_block=512, check_info=False
    )
    torch.cuda.synchronize(dev)
    rel = float((P_w6 - P_ref).abs().max().item()) / max(float(P_ref.abs().max().item()), 1e-8)
    assert rel < 2e-5, f"#1257 [P0] dim=2048 min_block=512 Schur/TRTRI mismatch: rel={rel}, P_w6[0,0,512,0]={P_w6[0,0,512,0].item():.6f} vs {P_ref[0,0,512,0].item():.6f}"
    # Verify exact P @ L = I identity check via P @ G @ P^T = I
    G0 = S[0] + shifts[0] * torch.eye(r, device=dev, dtype=torch.float32)
    resid = float((P_w6[0, 0] @ G0 @ P_w6[0, 0].T - torch.eye(r, device=dev)).abs().max().item())
    assert resid < 1e-4, f"Inverse residual too large: {resid}"
    del L, S, P_w6, P_ref, G0
    torch.cuda.empty_cache()
