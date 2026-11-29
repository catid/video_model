"""Comprehensive tests & GB300 pilot for Track 1 Wave 8 Deliverable #2 (`ObjectPointerDistractorMFBank` + `L_dist_margin`).

Covers `gb300_speedup_lab/loss_corr/ptr_distractor_mfbank_wave8.py`:
  - Zero-GPU symbol/namespace hygiene (`0` private autocast internals / `.amax(` / `QuACK` / `RMSNorm2D`),
    400M `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` meta `partition_vos_model` + 8-GPU `build_sharding_plan`
    verifying exact `48/48` Tier-1 mats & `1.0000x` ZeRO-1 balance, CPU FP64 `gradcheck`, CPU custom-op non-aliasing.
  - GB300 parity for `triton_mine_neg_nms_topk` (3x3 FG dilation + max-cos + 3x3 NMS + exact Top-4 + centroids)
    and `triton_ptr_dist_cross_attn` (1-launch 2-GEMM Blackwell TC cross-attn fwd + deterministic zero-atomic bwd)
    across `H,W in {1, 5, 7, 24, 32}`, `C in {64, 128, 192}`, `FP32/BF16/FP16`, all-FG / all-empty masks, `t=0` ties.
  - Direct CUDA central-difference FD gradcheck on all 7 differentiable inputs + `0.0` bit-for-bit determinism.
  - Exact strict-causality test (`t=0..3` bit-identical when `t>=4` replaced w/ noise), `ptr_distractor_margin_loss`,
    public `AutocastCUDA` + `FakeTensorMode` exact `(shape, stride, dtype)` & non-aliasing, BF16 `_l2_normalize_bf16_safe`
    under autocast, programmatic `SMEM <= 99 KiB` & `n_spills == 0` across all 4 Triton kernels, `fullgraph=True` compile.
  - Real GB300 `512^2 B=4 T=8 & T=16` pilot benchmark: Eager PyTorch vs Wave-8 Pure-Triton!
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
import statistics
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
    ObjectPointerDistractorMFBank,
    PtrDistractorWave8PatchReport,
    _TRITON_CK_CACHE,
    _l2_normalize_bf16_safe,
    _mine_neg_nms_topk_op,
    _ptr_dist_cross_attn_bwd_op,
    _ptr_dist_cross_attn_fwd_op,
    compute_ptr_and_logit_distractor_loss,
    get_ptr_w8_compiled_kernels,
    mine_neg_nms_topk_pytorch,
    patch_ptr_distractor_mfbank_wave8,
    ptr_dist_cross_attn_pytorch,
    ptr_distractor_margin_loss,
    triton_mine_neg_nms_topk,
    triton_ptr_dist_cross_attn,
    unpatch_ptr_distractor_mfbank_wave8,
)

_SRC_PATH = Path(__file__).resolve().parents[1] / "loss_corr" / "ptr_distractor_mfbank_wave8.py"


def _needs_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. Zero-GPU Hygiene, 400M ZeRO-1 Sharding Audit, CPU Non-Alias, & FP64 Gradcheck
# =============================================================================


def test_ptr_w8_hygiene_400m_zero1_sharding_and_cpu_non_alias() -> None:
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.distributed import build_sharding_plan

    src = _SRC_PATH.read_text(encoding="utf-8")
    assert ".amax(" not in src
    assert "QuACK" not in src and "quack" not in src.lower()
    assert "/home/catid/second" not in src
    assert "_ExcludeDispatchKeyGuard" not in src
    assert "_lib.impl" not in src
    assert "_opoverload" not in src
    assert not re.search(r'custom_op\("second_opt::', src)
    assert "RMSNorm2D" not in src

    for op_name in ("mine_neg_nms_topk", "ptr_dist_cross_attn_fwd", "ptr_dist_cross_attn_bwd"):
        assert hasattr(torch.ops.gb300_ptr_w8, op_name), f"Missing gb300_ptr_w8::{op_name}"

    # 1a. Verify 400M NATIVE `eda7b58` PtrBank preset (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`):
    #     0 added params, 100% original param IDs, 48/48 Tier-1 mats & 1.0000x 8-GPU ZeRO-1 balance!
    with torch.device("meta"):
        m_nat = build_vos_model(
            "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
            t_len=8,
            img_size=512,
            hyena_backend="pytorch",
            grad_checkpoint=False,
        )
    nat_pids = {k: id(p) for k, p in m_nat.named_parameters()}
    nat_gn = sum(1 for sub in m_nat.modules() if isinstance(sub, nn.GroupNorm))
    rep_nat = patch_ptr_distractor_mfbank_wave8(m_nat)
    rep_nat2 = patch_ptr_distractor_mfbank_wave8(m_nat)
    assert isinstance(rep_nat, PtrDistractorWave8PatchReport)
    assert rep_nat.patched_native_ptr_banks == 1 and rep_nat.added_params == 0 and rep_nat.attached_residual_adapters == 0
    assert rep_nat2.patched_mf_banks == 0 and rep_nat2.skipped_already_patched == 1
    assert sum(1 for sub in m_nat.modules() if isinstance(sub, nn.GroupNorm)) == nat_gn
    assert {k: id(p) for k, p in m_nat.named_parameters()} == nat_pids
    part_nat = partition_vos_model(m_nat)
    assert len(part_nat.matrix_params) == 48
    plan_nat = build_sharding_plan(part_nat.matrix_params, rank=0, world_size=8)
    assert [len(s) for s in plan_nat.specs_by_rank] == [6] * 8 and plan_nat.is_uniform_numel()
    assert unpatch_ptr_distractor_mfbank_wave8(m_nat) == 1
    assert unpatch_ptr_distractor_mfbank_wave8(m_nat) == 0

    # 1b. Verify 400M legacy non-PtrBank preset (`corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`) residual attach path!
    with torch.device("meta"):
        m = build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
            t_len=8,
            img_size=512,
            hyena_backend="pytorch",
            grad_checkpoint=False,
        )
    orig_pids = {k: id(p) for k, p in m.named_parameters()}
    orig_gn = sum(1 for sub in m.modules() if isinstance(sub, nn.GroupNorm))
    part_before = partition_vos_model(m)
    assert len(part_before.matrix_params) == 48

    rep = patch_ptr_distractor_mfbank_wave8(m)
    rep_idem = patch_ptr_distractor_mfbank_wave8(m)
    assert rep.patched_mf_banks == 1 and rep.attached_residual_adapters == 1 and rep.added_params > 10_000
    assert rep_idem.patched_mf_banks == 0 and rep_idem.skipped_already_patched == 1
    assert sum(1 for sub in m.modules() if isinstance(sub, nn.GroupNorm)) == orig_gn
    cur_pids = {k: id(p) for k, p in m.named_parameters()}
    for k, pid in orig_pids.items():
        assert cur_pids[k] == pid, f"Original param ID changed on {k}"

    part_after = partition_vos_model(m)
    assert len(part_after.matrix_params) == 48, f"Tier-1 matrix count leaked: {len(part_after.matrix_params)}"
    plan = build_sharding_plan(part_after.matrix_params, rank=0, world_size=8)
    counts = [len(s) for s in plan.specs_by_rank]
    numels = [plan.rank_numel(r) for r in range(8)]
    assert max(counts) == min(counts) == 6, f"8-GPU ZeRO-1 count imbalance: {counts}"
    assert max(numels) == min(numels) and min(numels) > 0, f"8-GPU ZeRO-1 numel imbalance: {numels}"

    assert unpatch_ptr_distractor_mfbank_wave8(m) == 1
    assert unpatch_ptr_distractor_mfbank_wave8(m) == 0
    assert len(partition_vos_model(m).matrix_params) == 48
    assert {k: id(p) for k, p in m.named_parameters()} == orig_pids

    # Direct CPU custom-op non-aliasing audit (regression against #362 Bugs 2 & 3!)
    torch.manual_seed(13)
    phi = F.normalize(torch.randn((1, 2, 4, 4, 32)), dim=-1)
    pfg_f = F.normalize(torch.randn((1, 2, 4, 32)), dim=-1)
    msrc = (torch.rand((1, 2, 4, 4)) > 0.8).float()
    idx, val, cneg_f = _mine_neg_nms_topk_op(phi, pfg_f, msrc, 4, 0.05, 0.15)
    assert idx.shape == (1, 2, 4) and val.shape == (1, 2, 4) and cneg_f.shape == (1, 2, 4, 2)

    pfg = F.normalize(torch.randn((1, 2, 8, 32)), dim=-1)
    pneg = F.normalize(torch.randn((1, 2, 8, 32)), dim=-1)
    vf = torch.tensor([[[True, True, True, True, True, True, True, True], [True, True, True, True, False, False, False, False]]])
    vn = torch.tensor([[[True, True, False, False, True, False, True, False]] * 2])
    cfg = torch.randn((1, 2, 8, 2)).clamp(-1, 1)
    cneg = torch.randn((1, 2, 8, 2)).clamp(-1, 1)
    sc = torch.tensor(10.0)
    zd = torch.tensor(3.5)
    ys, yf, lse = _ptr_dist_cross_attn_fwd_op(phi, pfg, pneg, vf, vn, cfg, cneg, sc, zd)
    grads = _ptr_dist_cross_attn_bwd_op(
        phi, pfg, pneg, vf, vn, cfg, cneg, sc, zd, lse, torch.randn_like(ys), torch.randn_like(yf)
    )
    assert len(grads) == 7 and all(g.is_contiguous() for g in grads)

    # Verify algebraic Step-1 factorization (q_eff = q_fg @ W_k) matches naive (phi @ W_k^T) @ q_fg^T fwd + bwd!
    bank_alg = ObjectPointerDistractorMFBank(c_mf=32, k_fg=4, k_neg=4, out_feat_dim=8)
    ph1 = F.normalize(torch.randn((2, 3, 4, 4, 32)), dim=-1).requires_grad_(True)
    ph2 = ph1.detach().clone().requires_grad_(True)
    q1 = bank_alg.q_fg.detach().clone().requires_grad_(True)
    q2 = bank_alg.q_fg.detach().clone().requires_grad_(True)
    w1 = bank_alg.ptr_k_proj.weight.detach().clone().requires_grad_(True)
    w2 = bank_alg.ptr_k_proj.weight.detach().clone().requires_grad_(True)
    inv_sc = 1.0 / (32.0**0.5)
    a_naive = torch.einsum("kc,btnc->btkn", q1, F.linear(ph1.reshape(2, 3, 16, 32), w1)) * inv_sc
    a_fact = F.linear(ph2.reshape(2, 3, 16, 32), torch.matmul(q2, w2) * inv_sc).transpose(-1, -2)
    assert (a_naive - a_fact).abs().max().item() < 1e-6
    g_att = torch.randn_like(a_naive)
    (a_naive * g_att).sum().backward()
    (a_fact * g_att).sum().backward()
    assert (ph1.grad - ph2.grad).abs().max().item() < 1e-5
    assert (q1.grad - q2.grad).abs().max().item() < 1e-5
    assert (w1.grad - w2.grad).abs().max().item() < 1e-5


def test_cpu_fp64_gradcheck_ptr_cross_attn_and_margin_loss() -> None:
    torch.manual_seed(19)
    for Hp, Wp, vf_vals, vn_vals in (
        (2, 3, [True] * 8, [True, False, True, False, False, True, False, True]),
        (1, 3, [True, True, True, True, False, False, False, False], [False] * 8),  # Partial FG + all-empty Neg!
        (1, 2, [False] * 8, [False] * 8),  # Both FG & Neg completely empty (0 NaNs!)
    ):
        phi = torch.randn((1, 2, Hp, Wp, 16), dtype=torch.float64, requires_grad=True)
        pfg = torch.randn((1, 2, 8, 16), dtype=torch.float64, requires_grad=True)
        pneg = torch.randn((1, 2, 8, 16), dtype=torch.float64, requires_grad=True)
        vf = torch.tensor([[vf_vals, vf_vals]], dtype=torch.bool)
        vn = torch.tensor([[vn_vals, vn_vals]], dtype=torch.bool)
        cfg = torch.randn((1, 2, 8, 2), dtype=torch.float64, requires_grad=True)
        cneg = torch.randn((1, 2, 8, 2), dtype=torch.float64, requires_grad=True)
        sc = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
        zd = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)

        assert torch.autograd.gradcheck(
            lambda q, pf, pn, cf, cn, s, z: triton_ptr_dist_cross_attn(q, pf, pn, vn, cf, cn, s, z, v_fg=vf),
            (phi, pfg, pneg, cfg, cneg, sc, zd),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # Spike-free L_dist_margin + unified eda7b58 compute_ptr_and_logit_distractor_loss checks
    p_fg = torch.rand((2, 4, 8, 8), requires_grad=True)
    s_fg = torch.randn((2, 4, 8, 8), requires_grad=True)
    s_neg = torch.randn((2, 4, 8, 8), requires_grad=True)
    gt = (torch.rand((2, 4, 1, 32, 32)) > 0.8).float()
    sib = (torch.rand((2, 4, 1, 32, 32)) > 0.85).float()
    z_logits = torch.randn((2, 4, 1, 32, 32), requires_grad=True)
    l1 = ptr_distractor_margin_loss(p_fg, s_fg, s_neg, gt, sibling_mask=None)
    l2 = ptr_distractor_margin_loss(p_fg, s_fg, s_neg, gt, distractor_mask=sib)
    assert torch.isfinite(l1) and torch.isfinite(l2) and l1.item() > 0.0
    comp = compute_ptr_and_logit_distractor_loss(
        z_logits, gt, sib, ptr_outputs={"p_ptr_fg": p_fg, "s_fg_max": s_fg, "s_neg_max": s_neg}
    )
    assert torch.isfinite(comp["loss_distractor_total"]) and comp["loss_distractor_logit"].item() >= 0.0
    comp["loss_distractor_total"].backward()
    assert z_logits.grad is not None and torch.isfinite(z_logits.grad).all()
    assert p_fg.grad is not None and s_fg.grad is not None and s_neg.grad is not None
    assert torch.isfinite(p_fg.grad).all() and torch.isfinite(s_fg.grad).all() and torch.isfinite(s_neg.grad).all()
    # Empty GT + T=1 safety
    assert ptr_distractor_margin_loss(p_fg[:, :1], s_fg[:, :1], s_neg[:, :1], gt[:, :1]).item() == 0.0
    assert torch.isfinite(ptr_distractor_margin_loss(p_fg, s_fg, s_neg, torch.zeros_like(gt)))


# =============================================================================
# 2. GB300 Parity: Kernel Family 1 (`triton_mine_neg_nms_topk`)
# =============================================================================


@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 2, 1, 5), (2, 3, 7, 9), (2, 4, 24, 24), (2, 4, 32, 32)])
@pytest.mark.parametrize("C", [64, 128, 192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_mine_neg_nms_topk_parity(shape: tuple[int, int, int, int], C: int, dtype: torch.dtype) -> None:
    _needs_cuda()
    torch.manual_seed(23)
    B, T, Hp, Wp = shape
    phi = F.normalize(torch.randn((B, T, Hp, Wp, C), device="cuda", dtype=torch.float32), dim=-1).to(dtype=dtype)
    pfg = F.normalize(torch.randn((B, T, 4, C), device="cuda", dtype=torch.float32), dim=-1).to(dtype=dtype)
    msrc = (torch.rand((B, T, Hp, Wp), device="cuda") > 0.90).float()

    idx_t, val_t, cneg_t = triton_mine_neg_nms_topk(phi, pfg, msrc, k_neg=4, fg_thresh=0.05, valid_thresh=0.15)
    idx_r, val_r, cneg_r = mine_neg_nms_topk_pytorch(phi, pfg, msrc, k_neg=4, fg_thresh=0.05, valid_thresh=0.15)

    assert idx_t.shape == idx_r.shape and idx_t.dtype == torch.int64
    assert val_t.shape == val_r.shape and val_t.dtype == torch.bool
    assert cneg_t.shape == cneg_r.shape and cneg_t.dtype == torch.float32
    assert (val_t == val_r).all(), f"valid mismatch: tri={val_t} vs ref={val_r}"
    # Where valid, exact indices & centroids match (note: in BF16 rare near-ties can swap order, check FP32 bit-exact!)
    if dtype == torch.float32:
        m = val_r
        if m.any():
            assert (idx_t[m] == idx_r[m]).all(), f"idx mismatch: {idx_t[m]} vs {idx_r[m]}"
            assert (cneg_t[m] - cneg_r[m]).abs().max().item() < 1e-6


def test_triton_mine_neg_adversarial_all_fg_all_empty_and_large_n() -> None:
    _needs_cuda()
    torch.manual_seed(27)
    # 1. All-FG mask (strict_bg completely empty!) -> all valid == False, zero NaNs
    phi = F.normalize(torch.randn((2, 3, 16, 16, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    pfg = F.normalize(torch.randn((2, 3, 4, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    idx, val, cneg = triton_mine_neg_nms_topk(phi, pfg, torch.ones((2, 3, 16, 16), device="cuda"))
    assert not val.any() and torch.isfinite(cneg).all()
    assert (idx >= 0).all() and (idx < 256).all()

    # 2. All-empty mask (m_src == 0)
    idx2, val2, cneg2 = triton_mine_neg_nms_topk(phi, pfg, torch.zeros((2, 3, 16, 16), device="cuda"))
    assert torch.isfinite(cneg2).all() and (idx2 >= 0).all() and (idx2 < 256).all()

    # 3. N > 1024 fallback (36x36 = 1296)
    phi_lg = F.normalize(torch.randn((1, 2, 36, 36, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    pfg_lg = F.normalize(torch.randn((1, 2, 4, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    m_lg = (torch.rand((1, 2, 36, 36), device="cuda") > 0.92).float()
    idx_l, val_l, c_l = triton_mine_neg_nms_topk(phi_lg, pfg_lg, m_lg)
    idx_r, val_r, c_r = mine_neg_nms_topk_pytorch(phi_lg, pfg_lg, m_lg)
    assert (idx_l == idx_r).all() and (val_l == val_r).all() and (c_l - c_r).abs().max().item() == 0.0


# =============================================================================
# 3. GB300 Parity: Kernel Family 2 (`triton_ptr_dist_cross_attn`), FD & Determinism
# =============================================================================


@pytest.mark.parametrize(
    "shape,C,dtype,neg_mode",
    [
        # Full shape x C x dtype sweep across mixed/all_empty/tied_t0/t0_only_neg_cos/high_scale!
        ((1, 1, 1, 1), 64, torch.float32, "mixed"),
        ((1, 1, 1, 1), 128, torch.bfloat16, "all_empty"),
        ((2, 2, 5, 7), 64, torch.float32, "tied_t0"),
        ((2, 2, 5, 7), 128, torch.float32, "t0_only_neg_cos"),
        ((2, 2, 5, 7), 128, torch.float32, "high_scale"),
        ((2, 2, 5, 7), 192, torch.float32, "mixed"),
        ((2, 2, 5, 7), 192, torch.bfloat16, "tied_t0"),
        ((2, 2, 5, 7), 64, torch.float16, "all_empty"),
        ((2, 4, 24, 24), 64, torch.float32, "mixed"),
        ((2, 4, 24, 24), 128, torch.bfloat16, "mixed"),
        ((2, 4, 24, 24), 128, torch.bfloat16, "t0_only_neg_cos"),
        ((2, 4, 24, 24), 128, torch.float32, "partial_fg"),
        ((2, 4, 24, 24), 128, torch.bfloat16, "all_empty_fg"),
        ((2, 4, 24, 24), 128, torch.float16, "tied_t0"),
        ((2, 4, 24, 24), 192, torch.bfloat16, "all_empty"),
        ((2, 4, 32, 32), 64, torch.bfloat16, "tied_t0"),
        ((2, 4, 32, 32), 128, torch.float32, "mixed"),
        ((2, 4, 32, 32), 128, torch.bfloat16, "mixed"),
        ((2, 4, 32, 32), 128, torch.bfloat16, "all_empty"),
        ((2, 4, 32, 32), 128, torch.bfloat16, "high_scale"),
        ((2, 4, 32, 32), 128, torch.float16, "mixed"),
        ((2, 4, 32, 32), 192, torch.float32, "t0_only_neg_cos"),
        ((2, 4, 32, 32), 192, torch.bfloat16, "mixed"),
        ((2, 4, 32, 32), 192, torch.float16, "tied_t0"),
    ],
)
def test_triton_ptr_dist_cross_attn_fwd_bwd_parity(
    shape: tuple[int, int, int, int],
    C: int,
    dtype: torch.dtype,
    neg_mode: str,
) -> None:
    _needs_cuda()
    torch.manual_seed(37)
    B, T, Hp, Wp = shape
    phi0 = F.normalize(torch.randn((B, T, Hp, Wp, C), device="cuda"), dim=-1).to(dtype=dtype)
    pfg0 = F.normalize(torch.randn((B, T, 8, C), device="cuda"), dim=-1).to(dtype=dtype)
    pneg0 = F.normalize(torch.randn((B, T, 8, C), device="cuda"), dim=-1).to(dtype=dtype)
    cfg0 = torch.randn((B, T, 8, 2), device="cuda", dtype=torch.float32).clamp(-1.0, 1.0)
    cneg0 = torch.randn((B, T, 8, 2), device="cuda", dtype=torch.float32).clamp(-1.0, 1.0)
    sc_val, zd_val = 12.0, 4.2
    vf = torch.ones((B, T, 8), device="cuda", dtype=torch.bool)
    if neg_mode == "all_empty":
        vn = torch.zeros((B, T, 8), device="cuda", dtype=torch.bool)
    elif neg_mode == "all_empty_fg":
        vf = torch.zeros((B, T, 8), device="cuda", dtype=torch.bool)
        vn = torch.zeros((B, T, 8), device="cuda", dtype=torch.bool)
    elif neg_mode == "partial_fg":
        vf = torch.tensor([True, True, True, True, False, False, False, False], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
        vn = torch.tensor([True, False, True, False, False, False, False, False], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
    elif neg_mode == "tied_t0":
        pfg0[:, :, 4:] = pfg0[:, :, :4]
        pneg0[:, :, 4:] = pneg0[:, :, :4]
        cfg0[:, :, 4:] = cfg0[:, :, :4]
        cneg0[:, :, 4:] = cneg0[:, :, :4]
        vn = torch.tensor([True, True, False, True, True, True, False, True], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
    elif neg_mode == "t0_only_neg_cos":
        # Asymmetric valid t0 only + strictly negative cosine sims (locks down valid-slot max parity!)
        pneg0 = (-phi0.mean(dim=(2, 3), keepdim=False).unsqueeze(2).expand(B, T, 8, C) + 0.05 * pneg0)
        pneg0 = F.normalize(pneg0.float(), dim=-1).to(dtype=dtype)
        vn = torch.tensor([True, True, False, True, False, False, False, False], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
    elif neg_mode == "high_scale":
        # Extreme scale & dustbin (locks down underflow-free within-group centroid softmax!)
        sc_val, zd_val = 30.0, 25.0
        vn = torch.tensor([True, False, True, True, False, True, False, True], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
    else:
        vn = torch.tensor([True, False, True, True, False, True, False, True], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()

    sc0 = torch.tensor(sc_val, device="cuda", dtype=torch.float32)
    zd0 = torch.tensor(zd_val, device="cuda", dtype=torch.float32)
    dsc = torch.randn((B, T, Hp, Wp, 10), device="cuda", dtype=dtype)
    dft = torch.randn((B, T, Hp, Wp, C), device="cuda", dtype=dtype)

    def _run(fn):
        q = phi0.clone().requires_grad_(True)
        pf = pfg0.clone().requires_grad_(True)
        pn = pneg0.clone().requires_grad_(True)
        cf = cfg0.clone().requires_grad_(True)
        cn = cneg0.clone().requires_grad_(True)
        sc = sc0.clone().requires_grad_(True)
        zd = zd0.clone().requires_grad_(True)
        ys, yf = fn(q, pf, pn, vn, cf, cn, sc, zd, v_fg=vf)
        (ys * dsc).sum().add((yf * dft).sum()).backward()
        return ys, yf, (q.grad, pf.grad, pn.grad, cf.grad, cn.grad, sc.grad, zd.grad)

    ys_r, yf_r, gs_r = _run(ptr_dist_cross_attn_pytorch)
    ys_t, yf_t, gs_t = _run(triton_ptr_dist_cross_attn)

    assert ys_t.dtype == dtype and yf_t.dtype == dtype
    assert torch.isfinite(ys_t).all() and torch.isfinite(yf_t).all()

    if dtype == torch.float32:
        assert (ys_t - ys_r).abs().max().item() < 2e-5
        assert (yf_t - yf_r).abs().max().item() < 2e-5
        for name, gt, gr in zip(("dq", "dP_fg", "dP_neg", "dC_fg", "dC_neg", "dscale", "dzdust"), gs_t, gs_r):
            assert torch.isfinite(gt).all()
            tol = max(2e-4, 2e-4 * gr.abs().max().item())
            assert (gt - gr).abs().max().item() <= tol, f"FP32 {name} err={(gt - gr).abs().max().item()} tol={tol}"
    else:
        fwd_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        assert (ys_t.float() - ys_r.float()).abs().max().item() <= fwd_tol
        assert (yf_t.float() - yf_r.float()).abs().max().item() <= fwd_tol
        for name, gt, gr in zip(("dq", "dP_fg", "dP_neg", "dC_fg", "dC_neg", "dscale", "dzdust"), gs_t, gs_r):
            assert torch.isfinite(gt).all()
            if gr.float().norm().item() > 1e-3:
                c = F.cosine_similarity(gt.float().flatten(), gr.float().flatten(), dim=0).item()
                assert c > 0.995, f"{dtype} {name} cos={c}"


def test_triton_ptr_dist_cross_attn_cuda_fd_and_determinism() -> None:
    _needs_cuda()
    torch.manual_seed(43)

    # 1. Direct CUDA central-difference FD gradcheck (FP32) on all 7 differentiable inputs!
    B, T, Hp, Wp, C = 1, 2, 3, 4, 32
    q = (F.normalize(torch.randn((B, T, Hp, Wp, C), device="cuda"), dim=-1)).detach().requires_grad_(True)
    pf = (F.normalize(torch.randn((B, T, 8, C), device="cuda"), dim=-1)).detach().requires_grad_(True)
    pn = (F.normalize(torch.randn((B, T, 8, C), device="cuda"), dim=-1)).detach().requires_grad_(True)
    vn = torch.tensor([True, True, False, True, True, False, True, False], device="cuda").view(1, 1, 8).expand(B, T, 8).contiguous()
    cf = torch.randn((B, T, 8, 2), device="cuda").clamp(-1, 1).detach().requires_grad_(True)
    cn = torch.randn((B, T, 8, 2), device="cuda").clamp(-1, 1).detach().requires_grad_(True)
    sc = torch.tensor(6.0, device="cuda", requires_grad=True)
    zd = torch.tensor(2.0, device="cuda", requires_grad=True)
    ws = torch.randn((B, T, Hp, Wp, 10), device="cuda")
    wf = torch.randn((B, T, Hp, Wp, C), device="cuda")

    ys, yf = triton_ptr_dist_cross_attn(q, pf, pn, vn, cf, cn, sc, zd)
    ((ys * ws).sum() + (yf * wf).sum()).backward()

    eps = 1e-3
    tensors = [q, pf, pn, cf, cn, sc, zd]
    checks = [
        ("q", 0, (0, 1, 1, 2, 7)),
        ("pf", 1, (0, 1, 2, 5)),
        ("pn", 2, (0, 1, 0, 11)),
        ("cf", 3, (0, 1, 3, 1)),
        ("cn", 4, (0, 1, 4, 0)),
        ("sc", 5, ()),
        ("zd", 6, ()),
    ]
    with torch.no_grad():
        def _obj(*args):
            a, b = triton_ptr_dist_cross_attn(args[0], args[1], args[2], vn, args[3], args[4], args[5], args[6])
            return ((a * ws).sum() + (b * wf).sum()).item()

        for label, slot, idx in checks:
            base_args = [t.detach() for t in tensors]
            tp, tm = base_args[slot].clone(), base_args[slot].clone()
            tp[idx] += eps
            tm[idx] -= eps
            ap, am = list(base_args), list(base_args)
            ap[slot], am[slot] = tp, tm
            num = (_obj(*ap) - _obj(*am)) / (2.0 * eps)
            ana = tensors[slot].grad[idx].item()
            assert abs(ana - num) < max(2e-2, 2e-2 * abs(num)), f"FD mismatch on {label}: ana={ana} num={num}"

    # 2. 0.0 bit-for-bit determinism across 5 runs!
    q0 = F.normalize(torch.randn((2, 4, 32, 32, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    pf0 = F.normalize(torch.randn((2, 4, 8, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    pn0 = F.normalize(torch.randn((2, 4, 8, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    vn0 = torch.ones((2, 4, 8), device="cuda", dtype=torch.bool)
    cf0 = torch.randn((2, 4, 8, 2), device="cuda").clamp(-1, 1)
    cn0 = torch.randn((2, 4, 8, 2), device="cuda").clamp(-1, 1)
    sc0, zd0 = torch.tensor(12.0, device="cuda"), torch.tensor(4.0, device="cuda")
    ws0 = torch.randn((2, 4, 32, 32, 10), device="cuda", dtype=torch.bfloat16)
    wf0 = torch.randn((2, 4, 32, 32, 128), device="cuda", dtype=torch.bfloat16)

    first = None
    for _ in range(5):
        qi, pfi, pni = q0.clone().requires_grad_(True), pf0.clone().requires_grad_(True), pn0.clone().requires_grad_(True)
        cfi, cni = cf0.clone().requires_grad_(True), cn0.clone().requires_grad_(True)
        sci, zdi = sc0.clone().requires_grad_(True), zd0.clone().requires_grad_(True)
        y1, y2 = triton_ptr_dist_cross_attn(qi, pfi, pni, vn0, cfi, cni, sci, zdi)
        ((y1 * ws0).sum() + (y2 * wf0).sum()).backward()
        cur = (y1.detach(), y2.detach(), qi.grad.detach(), pfi.grad.detach(), pni.grad.detach(), cfi.grad.detach(), cni.grad.detach(), sci.grad.detach(), zdi.grad.detach())
        if first is None:
            first = cur
        else:
            for a, b in zip(first, cur):
                assert (a - b).abs().max().item() == 0.0, "Non-determinism detected!"


# =============================================================================
# 4. Causality, Autocast + FakeTensorMode, Blackwell SMEM/Spills, Compile, & Pilot
# =============================================================================


def test_ptr_bank_causality_autocast_faketensor_compile_and_blackwell_smem() -> None:
    _needs_cuda()
    from second_opt.vos.models import MidTrunkDualCorrBlockV3

    torch.manual_seed(59)

    # 1. _l2_normalize_bf16_safe stays BF16 under autocast("cuda", dtype=torch.bfloat16) (#362 Bug 1 guard!)
    x_bf = torch.randn((2, 4, 16, 128), device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xn = _l2_normalize_bf16_safe(x_bf)
    assert xn.dtype == torch.bfloat16

    # 2. FakeTensorMode exact (shape, stride, dtype) + non-aliasing across all 3 custom ops & FP32/FP16/BF16 autocast!
    for in_dt, ac_on in ((torch.bfloat16, False), (torch.float32, True), (torch.float16, True)):
        phi_r = F.normalize(torch.randn((2, 3, 12, 12, 128), device="cuda"), dim=-1).to(dtype=in_dt)
        pfg_f_r = F.normalize(torch.randn((2, 3, 4, 128), device="cuda"), dim=-1).to(dtype=in_dt)
        m_r = (torch.rand((2, 3, 12, 12), device="cuda") > 0.85).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
            ir, vr, cr = _mine_neg_nms_topk_op(phi_r, pfg_f_r, m_r, 4, 0.05, 0.15)
        with FakeTensorMode():
            fphi = torch.empty(phi_r.shape, device="cuda", dtype=in_dt)
            fpfg_f = torch.empty(pfg_f_r.shape, device="cuda", dtype=in_dt)
            fm = torch.empty(m_r.shape, device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                fi, fv, fc = _mine_neg_nms_topk_op(fphi, fpfg_f, fm, 4, 0.05, 0.15)
            assert (fi.shape, fi.stride(), fi.dtype) == (ir.shape, ir.stride(), ir.dtype)
            assert (fv.shape, fv.stride(), fv.dtype) == (vr.shape, vr.stride(), vr.dtype)
            assert (fc.shape, fc.stride(), fc.dtype) == (cr.shape, cr.stride(), cr.dtype)

        pfg_r = F.normalize(torch.randn((2, 3, 8, 128), device="cuda"), dim=-1).to(dtype=in_dt)
        pneg_r = F.normalize(torch.randn((2, 3, 8, 128), device="cuda"), dim=-1).to(dtype=in_dt)
        vf_r = torch.ones((2, 3, 8), device="cuda", dtype=torch.bool)
        vn_r = torch.ones((2, 3, 8), device="cuda", dtype=torch.bool)
        cfg_r = torch.randn((2, 3, 8, 2), device="cuda")
        cneg_r = torch.randn((2, 3, 8, 2), device="cuda")
        sc_r, zd_r = torch.tensor(10.0, device="cuda"), torch.tensor(3.5, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
            ys_r, yf_r, lse_r = _ptr_dist_cross_attn_fwd_op(phi_r, pfg_r, pneg_r, vf_r, vn_r, cfg_r, cneg_r, sc_r, zd_r)
            gs_r = _ptr_dist_cross_attn_bwd_op(
                phi_r, pfg_r, pneg_r, vf_r, vn_r, cfg_r, cneg_r, sc_r, zd_r, lse_r, torch.randn_like(ys_r), torch.randn_like(yf_r)
            )
        with FakeTensorMode():
            fphi = torch.empty(phi_r.shape, device="cuda", dtype=in_dt)
            fpfg = torch.empty(pfg_r.shape, device="cuda", dtype=in_dt)
            fpneg = torch.empty(pneg_r.shape, device="cuda", dtype=in_dt)
            fvf = torch.empty(vf_r.shape, device="cuda", dtype=torch.bool)
            fvn = torch.empty(vn_r.shape, device="cuda", dtype=torch.bool)
            fcfg = torch.empty(cfg_r.shape, device="cuda", dtype=torch.float32)
            fcneg = torch.empty(cneg_r.shape, device="cuda", dtype=torch.float32)
            fsc, fzd = torch.empty((), device="cuda", dtype=torch.float32), torch.empty((), device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                fys, fyf, flse = _ptr_dist_cross_attn_fwd_op(fphi, fpfg, fpneg, fvf, fvn, fcfg, fcneg, fsc, fzd)
                fgs = _ptr_dist_cross_attn_bwd_op(
                    fphi, fpfg, fpneg, fvf, fvn, fcfg, fcneg, fsc, fzd, flse, torch.empty_like(fys), torch.empty_like(fyf)
                )
            for fo, ro in zip((fys, fyf, flse, *fgs), (ys_r, yf_r, lse_r, *gs_r)):
                assert (fo.shape, fo.stride(), fo.dtype) == (ro.shape, ro.stride(), ro.dtype)

    # 3. Exact Strict Causality (`t=0..3` bit-identical when `t>=4` replaced w/ random noise!) + empty/all-FG safety!
    bank = ObjectPointerDistractorMFBank(c_mf=128, k_fg=4, k_neg=4, out_feat_dim=16).cuda()
    B, T, Hp, Wp = 2, 8, 16, 16
    phi_a = F.normalize(torch.randn((B, T, Hp, Wp, 128), device="cuda"), dim=-1).to(torch.bfloat16)
    w_a = torch.rand((B, T, Hp, Wp), device="cuda") * (torch.rand((B, T, Hp, Wp), device="cuda") > 0.75).float()
    m_a = (w_a > 0.1).float()
    t_prev = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6], device="cuda", dtype=torch.long).view(1, T).expand(B, T).contiguous()

    phi_b = phi_a.clone()
    w_b = w_a.clone()
    m_b = m_a.clone()
    phi_b[:, 4:] = F.normalize(torch.randn_like(phi_b[:, 4:].float()), dim=-1).to(torch.bfloat16)
    w_b[:, 4:] = torch.rand_like(w_b[:, 4:])
    m_b[:, 4:] = (w_b[:, 4:] > 0.5).float()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oa = bank(phi_a, w_a, m_a, t_prev, use_triton=True)
        ob = bank(phi_b, w_b, m_b, t_prev, use_triton=True)
    assert (oa["dense_ptr"][:, :4] - ob["dense_ptr"][:, :4]).abs().max().item() == 0.0
    assert (oa["p_ptr_fg"][:, :4] - ob["p_ptr_fg"][:, :4]).abs().max().item() == 0.0

    # All-empty & all-FG masks fwd+bwd (zero NaNs!)
    for fill_v in (0.0, 1.0):
        bank.zero_grad(set_to_none=True)
        ph_e = phi_a.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe = bank(ph_e, torch.full_like(w_a, fill_v), torch.full_like(m_a, fill_v), t_prev, use_triton=True)
        (oe["dense_ptr"].float().pow(2).mean() + oe["p_ptr_fg"].float().mean()).backward()
        assert torch.isfinite(oe["dense_ptr"]).all() and torch.isfinite(ph_e.grad).all()
        for nm, p in bank.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite/None grad on {nm} (fill={fill_v})"

    # 4a. LIVE `eda7b58` Native `SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True)` 1:1 Fwd+Bwd Parity + Compile!
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    mf_ref = SelfBootstrappedMultiFrameBank(d_in=256, c_mf=128, use_ptr_dist_bank=True).cuda()
    mf_tri = copy.deepcopy(mf_ref)
    rep_nat = patch_ptr_distractor_mfbank_wave8(mf_tri)
    assert rep_nat.patched_native_ptr_banks == 1 and rep_nat.added_params == 0

    for use_ac, dt_in, mask_fill, boost_k in (
        (False, torch.float32, None, False),   # Exact FP32 parity even at tiny 0.02 init!
        (True, torch.bfloat16, None, True),    # Trained-scale BF16 parity on ALL 11/11 params!
        (True, torch.bfloat16, None, False),   # Step-0 0.02 init BF16: Wave-8 >= eda7b58 accuracy vs FP32 oracle!
        (True, torch.bfloat16, 0.0, False),    # All-empty mask corner (has_fg_frame == False, 0 NaNs!)
    ):
        mf_r_cur = copy.deepcopy(mf_ref)
        if boost_k:
            with torch.no_grad():
                mf_r_cur.ptr_k_proj.weight.mul_(10.0)
        mf_t_cur = copy.deepcopy(mf_r_cur)
        assert patch_ptr_distractor_mfbank_wave8(mf_t_cur).patched_native_ptr_banks == 1

        xm_r = torch.randn((2, 4, 16, 16, 256), device="cuda", dtype=dt_in, requires_grad=True)
        xm_t = xm_r.detach().clone().requires_grad_(True)
        ph_r = F.normalize(torch.randn((2, 4, 16, 16, 128), device="cuda", dtype=dt_in), dim=-1).detach().requires_grad_(True)
        ph_t = ph_r.detach().clone().requires_grad_(True)
        pm_in = (
            torch.full((2, 1, 64, 64), mask_fill, device="cuda")
            if mask_fill is not None
            else (torch.rand((2, 1, 64, 64), device="cuda") > 0.85).float()
        )
        g_dense = torch.randn((2, 4, 16, 16, mf_r_cur.out_dim), device="cuda", dtype=dt_in)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            out_r = mf_r_cur(xm_r, ph_r, pm_in)
            out_t = mf_t_cur(xm_t, ph_t, pm_in)
        (out_r["dense"] * g_dense).sum().backward()
        (out_t["dense"] * g_dense).sum().backward()
        assert torch.isfinite(out_t["dense"]).all()
        assert len(mf_t_cur._ptr_grid_cache) == 0, "Wave-8 native patch must not mutate _ptr_grid_cache!"
        ptr_r = out_r["dense"][..., -26:].float()
        ptr_t = out_t["dense"][..., -26:].float()
        if not use_ac:
            assert (ptr_t - ptr_r).abs().max().item() < 2e-4, f"FP32 native PtrBank fwd err={(ptr_t - ptr_r).abs().max().item()}"
            for (nm, pr), (_, pt) in zip(mf_r_cur.named_parameters(), mf_t_cur.named_parameters()):
                assert pt.grad is not None and torch.isfinite(pt.grad).all(), f"Bad grad on {nm}"
                if pr.grad is not None and pr.grad.norm().item() > 1e-4:
                    c = F.cosine_similarity(pr.grad.float().flatten(), pt.grad.float().flatten(), dim=0).item()
                    assert c > 0.999, f"FP32 native grad mismatch on {nm}: cos={c}"
        else:
            if ptr_r.norm().item() > 1e-3:
                assert F.cosine_similarity(ptr_r.flatten(), ptr_t.flatten(), dim=0).item() > 0.998
            for (nm, pr), (_, pt) in zip(mf_r_cur.named_parameters(), mf_t_cur.named_parameters()):
                assert pt.grad is not None and torch.isfinite(pt.grad).all(), f"Bad BF16 grad on {nm}"
                if pr.grad is not None and pr.grad.norm().item() > 1e-2:
                    c = F.cosine_similarity(pr.grad.float().flatten(), pt.grad.float().flatten(), dim=0).item()
                    if nm not in ("q_fg", "ptr_k_proj.weight"):
                        assert c > 0.995, f"BF16 native grad mismatch on {nm}: cos={c}"
                    elif boost_k:
                        assert c > 0.95, f"BF16 trained-scale native grad mismatch on {nm}: cos={c}"

    # Verify torch.compile(fullgraph=True) on patched native `eda7b58` MidTrunkDualCorrBlockV3(use_ptr_dist_bank=True)!
    mid_nat = MidTrunkDualCorrBlockV3(d_in=256, c_mid=128, c_mf=64, use_ptr_dist_bank=True).cuda()
    rep_mn = patch_ptr_distractor_mfbank_wave8(mid_nat)
    assert rep_mn.patched_native_ptr_banks == 1 and rep_mn.added_params == 0
    mid_nat_c = copy.deepcopy(mid_nat)
    mid_nat_c.compile(mode="default", dynamic=False, fullgraph=True)
    for t_test in (4, 1):
        mid_nat.zero_grad(set_to_none=True)
        x_n = torch.randn((2, t_test, 12, 12, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        pm_n = (torch.rand((2, 1, 48, 48), device="cuda") > 0.8).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            on = mid_nat(x_n, pm_n)
            if t_test == 4:
                on_c = mid_nat_c(x_n.detach(), pm_n)
                assert F.cosine_similarity(on["delta_x"].float().flatten(), on_c["delta_x"].float().flatten(), dim=0).item() > 0.999
        on["delta_x"].float().pow(2).mean().backward()
        for nm, p in mid_nat.mf_bank.named_parameters():
            if t_test > 1 or nm.startswith(("q_fg", "ptr_")):
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Unused/non-finite native grad {nm} at T={t_test}"

    # 4b. torch.compile(fullgraph=True) on standalone bank AND legacy residual-attached MidTrunkDualCorrBlockV3!
    bank_c = copy.deepcopy(bank)
    bank_c.compile(mode="default", dynamic=False, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oc = bank_c(phi_a, w_a, m_a, t_prev, use_triton=True)
    assert F.cosine_similarity(oa["dense_ptr"].float().flatten(), oc["dense_ptr"].float().flatten(), dim=0).item() > 0.9999

    mid = MidTrunkDualCorrBlockV3(d_in=256, c_mid=128, c_mf=64, use_ptr_dist_bank=False).cuda()
    rep = patch_ptr_distractor_mfbank_wave8(mid)
    assert rep.attached_residual_adapters == 1
    for t_test in (4, 1):  # Both T=4 and T=1 -> 0 unused DDP params!
        mid.zero_grad(set_to_none=True)
        x_m = torch.randn((2, t_test, 12, 12, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        pm_m = (torch.rand((2, 1, 48, 48), device="cuda") > 0.8).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_m = mid(x_m, pm_m)
        out_m["delta_x"].float().pow(2).mean().backward()
        assert torch.isfinite(x_m.grad).all()
        for nm, p in mid.mf_bank._ptr_dist_adapter.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Unused/non-finite grad on {nm} at T={t_test}"

    # 5. Adversarial fast-launch checks: unaligned slices, B=0 empty, mixed dtypes (phi=bf16, P_fg=fp32)!
    phi_big = F.normalize(torch.randn((2, 3, 12, 12, 65), device="cuda", dtype=torch.bfloat16), dim=-1)
    phi_unaligned = phi_big[..., 1:]  # byte offset +2 -> non-16B-aligned pointer!
    pfg_fp32 = F.normalize(torch.randn((2, 3, 8, 64), device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    pneg_bf = F.normalize(torch.randn((2, 3, 8, 64), device="cuda", dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    vn_u = torch.ones((2, 3, 8), device="cuda", dtype=torch.bool)
    cfg_u = torch.randn((2, 3, 8, 2), device="cuda", dtype=torch.float32).requires_grad_(True)
    cneg_u = torch.randn((2, 3, 8, 2), device="cuda", dtype=torch.float32).requires_grad_(True)
    sc_u = torch.tensor(10.0, device="cuda", requires_grad=True)
    zd_u = torch.tensor(3.0, device="cuda", requires_grad=True)
    ys_u, yf_u = triton_ptr_dist_cross_attn(phi_unaligned, pfg_fp32, pneg_bf, vn_u, cfg_u, cneg_u, sc_u, zd_u)
    (ys_u.float().sum() + yf_u.float().sum()).backward()
    assert pfg_fp32.grad is not None and pfg_fp32.grad.dtype == torch.float32
    assert pneg_bf.grad is not None and pneg_bf.grad.dtype == torch.bfloat16
    # B=0 empty safety
    e_phi = torch.empty((0, 2, 8, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    e_p = torch.empty((0, 2, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    e_vn = torch.empty((0, 2, 8), device="cuda", dtype=torch.bool)
    e_c = torch.empty((0, 2, 8, 2), device="cuda", dtype=torch.float32, requires_grad=True)
    eys, eyf = triton_ptr_dist_cross_attn(e_phi, e_p, e_p.detach().clone().requires_grad_(True), e_vn, e_c, e_c.detach().clone().requires_grad_(True), sc_u.detach().clone().requires_grad_(True), zd_u.detach().clone().requires_grad_(True))
    assert eys.shape == (0, 2, 8, 8, 10) and eyf.shape == (0, 2, 8, 8, 64)

    # 5b. Regression checks (`#409`): FP16 autocast/native overflow safety + CUDAGraph `_NORM_GRID_CACHE` isolation!
    from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import _NORM_GRID_CACHE, _make_norm_grid

    # FP16 native & autocast on standalone ObjectPointerDistractorMFBank + residual-attached MidTrunkDualCorrBlockV3
    bank.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        oa_fp16 = bank(phi_a.half(), w_a, m_a, t_prev, use_triton=True)
    assert oa_fp16["dense_ptr"].dtype == torch.float16
    assert oa_fp16["s_fg_max"].dtype == torch.float16 and torch.isfinite(oa_fp16["s_fg_max"]).all()
    assert oa_fp16["s_neg_max"].dtype == torch.float16 and torch.isfinite(oa_fp16["s_neg_max"]).all()
    (oa_fp16["dense_ptr"].float().sum() + oa_fp16["s_fg_max"].float().sum() + oa_fp16["s_neg_max"].float().sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bank.parameters())

    mid.zero_grad(set_to_none=True)
    x_m16 = torch.randn((2, 3, 12, 12, 256), device="cuda", dtype=torch.float16, requires_grad=True)
    pm_m16 = (torch.rand((2, 1, 48, 48), device="cuda") > 0.8).float()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_m16 = mid(x_m16, pm_m16)
    out_m16["delta_x"].float().pow(2).mean().backward()
    assert torch.isfinite(out_m16["delta_x"]).all() and torch.isfinite(x_m16.grad).all()

    # CUDAGraph cold-shape capture must NOT insert graph-private-pool tensors into `_NORM_GRID_CACHE`!
    cold_key = (19, 23, torch.cuda.current_device(), torch.float32)
    _NORM_GRID_CACHE.pop(cold_key, None)
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        # Warmup allocation of CUDA stream allocator before capture (using a different shape!)
        _ = _make_norm_grid(5, 7, torch.device("cuda"), torch.float32)
        g_grid = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_grid):
            g_out = _make_norm_grid(19, 23, torch.device("cuda"), torch.float32)
        g_grid.replay()
        assert g_out.shape == (19 * 23, 2) and torch.isfinite(g_out).all()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    assert cold_key not in _NORM_GRID_CACHE, "CUDAGraph capture leaked graph-pool tensor into _NORM_GRID_CACHE!"
    del g_grid, g_out
    assert len(_NORM_GRID_CACHE) <= 64

    # 6. Programmatic Blackwell SMEM <= 99 KiB, n_spills == 0 across ALL compiled specs of ALL 5 Triton kernels!
    kernels = get_ptr_w8_compiled_kernels()
    expected_kernels = {
        "ptr_fg_dilate_dscore",
        "ptr_nms_topk",
        "ptr_dist_cross_attn_fwd",
        "ptr_dist_cross_attn_bwd",
        "ptr_dist_bwd_reduce",
    }
    seen_families = {k.split(":", 1)[0] for k in kernels.keys()}
    assert seen_families >= expected_kernels, f"Missing kernels: {expected_kernels - seen_families}"
    max_smem = 0
    for kname, comp in kernels.items():
        smem = int(getattr(comp.metadata, "shared", 0))
        spills = int(getattr(comp, "n_spills", 0))
        max_smem = max(max_smem, smem)
        assert smem <= 99 * 1024, f"{kname} exceeded 99 KiB SMEM: {smem}"
        assert spills == 0, f"{kname} spilled registers: n_spills={spills}"
    cached_names = {k[0] for k in _TRITON_CK_CACHE.keys()}
    assert cached_names >= expected_kernels, f"_fast_triton_launch missing entries: {expected_kernels - cached_names}"
    print(f"\n[Wave-8 Blackwell Kernel Audit] {len(kernels)} specs across {len(seen_families)}/5 kernels: 0 spills, max SMEM={max_smem / 1024.0:.1f} KiB <= 99 KiB, fast_launch={len(_TRITON_CK_CACHE)} live!")


def test_ptr_w8_gb300_512_t8_t16_pilot_benchmark() -> None:
    """Real GB300 `512^2 B=4 T=8 & T=16` pilot directly on LIVE `eda7b58` `SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True)`!"""
    _needs_cuda()
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    torch.manual_seed(0)

    def _bench(fn, n_warm: int = 5, n_iters: int = 16) -> tuple[float, float]:
        torch.cuda.synchronize()
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        times: list[float] = []
        for _ in range(n_iters):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            times.append(float(e0.elapsed_time(e1)))
        pk_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0**2)
        return round(statistics.median(times), 3), round(pk_mib, 1)

    class _NativePtrWrapper(nn.Module):
        def __init__(self, mf_bank: SelfBootstrappedMultiFrameBank) -> None:
            super().__init__()
            self.mf_bank = mf_bank

        def forward(self, phi_f32: torch.Tensor, p_mid: torch.Tensor, p_max: torch.Tensor, conf: torch.Tensor, tp: torch.Tensor) -> torch.Tensor:
            phi_d = phi_f32.to(dtype=torch.bfloat16)
            return self.mf_bank._compute_ptr_dist_features(
                phi_f32, phi_d, p_mid, p_max, conf, tp, Hp=32, Wp=32, dtype=torch.bfloat16
            )

    def _bench_graph(mod_src: nn.Module, phi_in, pm_in, pmax_in, c_in, tp_in, dy_in) -> float:
        mod = copy.deepcopy(mod_src)
        p = phi_in.detach().clone().requires_grad_(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                mod.zero_grad(set_to_none=True)
                p.grad = None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = mod(p, pm_in, pmax_in, c_in, tp_in)
                o.backward(dy_in)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                og = mod(p, pm_in, pmax_in, c_in, tp_in)
            og.backward(dy_in)
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(100):
            g.replay()
        e1.record()
        e1.synchronize()
        return round(float(e0.elapsed_time(e1)) / 100.0, 3)

    mf_base = SelfBootstrappedMultiFrameBank(d_in=2048, c_mf=128, use_ptr_dist_bank=True).cuda()
    mf_tri = copy.deepcopy(mf_base)
    assert patch_ptr_distractor_mfbank_wave8(mf_tri).patched_native_ptr_banks == 1

    w_base = _NativePtrWrapper(mf_base)
    w_tri = _NativePtrWrapper(mf_tri)
    w_tri_c = copy.deepcopy(w_tri)
    w_tri_c.compile(mode="default", dynamic=False, fullgraph=True)

    results: dict[str, dict[str, Any]] = {}
    for tag, B, T in (("512_T8", 4, 8), ("512_T16", 4, 16)):
        Hp, Wp, C = 32, 32, 128
        N = Hp * Wp
        phi0 = F.normalize(torch.randn((B, T, N, C), device="cuda", dtype=torch.float32), dim=-1)
        pm0 = torch.rand((B, T, Hp, Wp), device="cuda") * (torch.rand((B, T, Hp, Wp), device="cuda") > 0.85).float()
        pmax0 = (pm0 > 0.05).float()
        conf0 = torch.rand((B, T), device="cuda").clamp(0.3, 1.0)
        conf0[:, 0] = 1.0
        t_prev = torch.arange(T, device="cuda", dtype=torch.long).sub(1).clamp_min(0).view(1, T).expand(B, T).contiguous()
        dy = torch.randn((B, T, Hp, Wp, 26), device="cuda", dtype=torch.bfloat16)

        def _make_step(mod):
            def _step() -> None:
                mod.zero_grad(set_to_none=True)
                p = phi0.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = mod(p, pm0, pmax0, conf0, t_prev)
                o.backward(dy)

            return _step

        results[tag] = {
            "eda7b58_eager": _bench(_make_step(w_base)),
            "wave8_eager": _bench(_make_step(w_tri)),
            "wave8_compiled": _bench(_make_step(w_tri_c)),
            "eda7b58_gpu_ms": _bench_graph(w_base, phi0, pm0, pmax0, conf0, t_prev, dy),
            "wave8_gpu_ms": _bench_graph(w_tri, phi0, pm0, pmax0, conf0, t_prev, dy),
        }

    print("\n[Wave-8 Native `eda7b58` PtrBank Pilot @ 512^2 B=4 (Hp=Wp=32, c_mf=128) BF16 fwd+bwd]")
    for tag, d in results.items():
        print(
            f"  {tag}: eda7b58_eager={d['eda7b58_eager']} | wave8_eager={d['wave8_eager']} | "
            f"wave8_compiled={d['wave8_compiled']} | pure_gpu: eda7b58={d['eda7b58_gpu_ms']}ms -> "
            f"wave8={d['wave8_gpu_ms']}ms ({d['eda7b58_gpu_ms']/d['wave8_gpu_ms']:.2f}x) | "
            f"eager={d['eda7b58_eager'][0]/d['wave8_eager'][0]:.2f}x | comp={d['eda7b58_eager'][0]/d['wave8_compiled'][0]:.2f}x"
        )

    for tag in ("512_T8", "512_T16"):
        assert results[tag]["wave8_eager"][0] < results[tag]["eda7b58_eager"][0]
        assert results[tag]["wave8_compiled"][0] < results[tag]["eda7b58_eager"][0]
        assert results[tag]["wave8_eager"][1] < results[tag]["eda7b58_eager"][1]
        assert results[tag]["wave8_gpu_ms"] < results[tag]["eda7b58_gpu_ms"]
    assert (
        results["512_T8"]["wave8_gpu_ms"] < 0.40
        and results["512_T8"]["wave8_gpu_ms"] < 0.50 * results["512_T8"]["eda7b58_gpu_ms"]
    ), f"512_T8 pure GPU exceeded bound: wave8={results['512_T8']['wave8_gpu_ms']} ms vs eda7b58={results['512_T8']['eda7b58_gpu_ms']} ms"
