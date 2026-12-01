"""Comprehensive CPU-only verification suite for Wave-25 Arch #45 `CompIC2` (`vid_vit5_s8_sprint_compic2_128m`).

Verifies:
  1. Exact param delta (+58,614 over `s8corr`, ~129.02M, <3.00% spread), +0 B extra carry state,
     0 `use_quack`, 0 `RMSNorm2D`, and proper `_no_muon` / `_no_weight_decay` tags.
  2. Exact 0.00e+00 Step-0 warm-start parity from BOTH untrained AND trained non-zero-gate `s8corr` checkpoints.
  3. Strictly non-negative monotone straight-through `comp_occ_eff` anti-trap (cannot invert sign on negative
     swings to amplify `absent_FP`; unit grad at 0.0; leaky 0.25 recovery for theta < 0).
  4. 10-step CPU toy training with empty-frame `absent_FP` + lookalike collision loss proving `comp_occ_gamma > 0`,
     non-zero `vis_pre_mlp` and `comp_ic2_refine_4` gradients, and decreasing loss.
  5. `K == 1` clean execution & exact `0.00e+00` padded-object invariance (both Step-0 and active gates,
     including negative coarse logits `< -2.0` testing sentinel safety).
  6. Exact `0.00e+00` temporal causality, `< 5e-4` odd-resolution `66x102` clip==stream parity, and `+0 B` state drift.
  7. BF16 autocast + pure `.to(torch.bfloat16)` safety + 0 silent FP32->BF16 downcasts inside `compic2.py`.
  8. 0 Dynamo graph breaks (`torch.compile(fullgraph=True)` on `PS4xCompIC2MaskDecoder`).
  9. 2-rank `gloo` `DDP(static_graph=True)` + `grad_checkpointing=True` + TBPTT `2+2==4` + 0 unused params
     (including all-prompt and `K=1` edge cases).
 10. `DISTILL_VOS_EVAL_MEM_POLICY=spread` compatibility (when Wave-25 `mem_policy` is present) + YAML config check.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from nvSubquadratic.nvsubquadratic.modules.rms_norm import RMSNorm

from src.models import (
    PS4xCompIC2MaskDecoder,
    SUPPORTED_DISTILL_ARCH_NAMES,
    WAVE25_DISTILL_ARCH_NAMES,
    build_distill_vos_model,
    tensor_tree_nbytes,
)
from src.models.compic2 import _leave_one_out_other_max_masked


def _make_tiny_clip(b: int = 2, t: int = 4, k: int = 3, h: int = 64, w: int = 96, seed: int = 4501):
    g = torch.Generator().manual_seed(seed)
    frames = torch.randn((b, t, 3, h, w), generator=g)
    pm = torch.zeros((b, t, k, h, w), dtype=torch.float32)
    pm[:, 0, 0, 6:26, 8:32] = 1.0
    if k >= 2:
        pm[:, 0, 1, 20:44, 34:64] = 1.0
    if k >= 3:
        pm[:, 0, 2, 34:58, 56:88] = 1.0
    hp = torch.zeros((b, t, k), dtype=torch.bool)
    hp[:, 0, :] = True
    valid = torch.ones((b, k), dtype=torch.bool)
    return frames, pm, hp, valid


def _activate_compic2_gates(model: torch.nn.Module) -> None:
    dec = model.mask_decoder if hasattr(model, "mask_decoder") else model
    with torch.no_grad():
        dec.s8_corr_gamma.fill_(0.35)
        dec.refine_gamma.fill_(0.45)
        dec.unc_refine_gamma.fill_(0.40)
        dec.ps4_gamma.fill_(0.30)
        dec.comp_feat_gamma.fill_(0.35)
        dec.comp_logit_gamma.fill_(0.40)
        dec.comp_occ_gamma.fill_(1.50)


def test_compic2_registry_params_state_and_invariants():
    assert "vid_vit5_s8_sprint_compic2_128m" in WAVE25_DISTILL_ARCH_NAMES
    assert "vid_vit5_s8_sprint_compic2_128m" in SUPPORTED_DISTILL_ARCH_NAMES

    m_base = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=4, window_t=4)
    m_comp = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=4, window_t=4)
    assert isinstance(m_comp.mask_decoder, PS4xCompIC2MaskDecoder)
    assert getattr(m_comp.mask_decoder, "supports_comp_ic2", False) is True

    n_base = sum(p.numel() for p in m_base.parameters())
    n_comp = sum(p.numel() for p in m_comp.parameters())
    delta = n_comp - n_base
    assert delta == 58_614, f"Expected exact +58,614 params over s8corr, got +{delta:,}"
    assert 125.5e6 <= n_comp <= 130.5e6, f"CompIC2 param count {n_comp/1e6:.3f}M outside 128M +/- 2%"

    # +0 B extra streaming carry state vs s8corr
    st_base = m_base.init_streaming_state(2, 3, 64, 96, torch.device("cpu"), torch.float32)
    st_comp = m_comp.init_streaming_state(2, 3, 64, 96, torch.device("cpu"), torch.float32)
    assert tensor_tree_nbytes(st_comp) == tensor_tree_nbytes(st_base)

    # Zero use_quack and zero RMSNorm2D
    bad_quack = [n for n, mod in m_comp.named_modules() if isinstance(mod, RMSNorm) and getattr(mod, "use_quack", False)]
    bad_rmsnorm2d = [n for n, mod in m_comp.named_modules() if type(mod).__name__ == "RMSNorm2D"]
    assert not bad_quack, f"use_quack found: {bad_quack}"
    assert not bad_rmsnorm2d, f"RMSNorm2D found: {bad_rmsnorm2d}"

    # Verify Muon & weight-decay exclusion tags on all new CompIC2 gates & 1x1/MLP heads
    dec = m_comp.mask_decoder
    for p in (dec.comp_feat_gamma, dec.comp_logit_gamma, dec.comp_occ_gamma):
        assert getattr(p, "_no_weight_decay", False) is True
        assert getattr(p, "_no_muon", False) is True
        assert float(p.item()) == 0.0
    for p in (
        dec.vis_pre_mlp[0].weight,
        dec.vis_pre_mlp[2].weight,
        dec.comp_gate_head.weight,
        dec.comp_delta_head.weight,
        dec.comp_feat_proj.weight,
    ):
        assert getattr(p, "_no_muon", False) is True

    # Config YAML sanity check
    cfg_path = REPO_ROOT / "configs" / "vid_vit5_s8_sprint_compic2_128m.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["arch"] == "vid_vit5_s8_sprint_compic2_128m"


def test_compic2_step0_exact_warmstart_parity_from_trained_s8corr():
    torch.manual_seed(4502)
    m_base = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=3, window_t=3).eval()
    # Simulate an ALREADY-TRAINED s8corr checkpoint with all residual & quality gates non-zero!
    with torch.no_grad():
        m_base.mask_decoder.s8_corr_gamma.fill_(0.42)
        m_base.mask_decoder.refine_gamma.fill_(0.63)
        m_base.mask_decoder.unc_refine_gamma.fill_(0.51)
        m_base.mask_decoder.ps4_gamma.fill_(0.29)
        m_base.propagator.mem_quality.mem_qual_gate.fill_(0.35)

    m_comp = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=3, window_t=3).eval()
    incompatible = m_comp.load_state_dict(m_base.state_dict(), strict=False)
    assert len(incompatible.unexpected_keys) == 0, f"Unexpected keys: {incompatible.unexpected_keys}"
    assert len(incompatible.missing_keys) > 0
    assert all("mask_decoder." in k for k in incompatible.missing_keys)

    frames, pm, hp, valid = _make_tiny_clip(b=2, t=3, k=3, h=64, w=96, seed=4503)
    with torch.no_grad():
        out_base = m_base(
            frames, pm, hp, valid_objects=valid, return_aux=True, return_carry=True
        )
        out_comp = m_comp(
            frames, pm, hp, valid_objects=valid, return_aux=True, return_carry=True
        )

    for key in ("logits", "obj_logits", "aux_logits_8", "coarse_logits", "pred_iou", "pred_occ"):
        diff = (out_comp[key].float() - out_base[key].float()).abs().max().item()
        assert diff == 0.0, f"Step-0 warm-start mismatch on {key}: max_abs={diff:.3e}"


def test_compic2_occ_gate_strictly_nonnegative_and_no_sign_inversion():
    dec = PS4xCompIC2MaskDecoder().eval()

    # 1. Exact non-negativity across negative & positive sweep + smooth unit/leaky backward slope
    for val in (-10.0, -1.0, -1e-3, 0.0):
        dec.comp_occ_gamma.data.fill_(val)
        dec.comp_occ_gamma.grad = None
        eff = dec._compute_comp_occ_eff()
        assert float(eff.item()) == 0.0, f"comp_occ_eff must be exact 0.0 at theta={val}, got {eff.item()}"
        eff.backward()
        g = float(dec.comp_occ_gamma.grad.item())
        if val == 0.0:
            assert abs(g - 1.0) < 1e-6, f"Expected unit slope 1.0 at theta=0.0, got {g}"
        else:
            assert g > 0.0, f"Expected positive leaky recovery slope at theta={val}, got {g}"

    prev_eff = 0.0
    for val in (1e-3, 0.5, 2.0, 6.0, 20.0, 100.0):
        dec.comp_occ_gamma.data.fill_(val)
        dec.comp_occ_gamma.grad = None
        eff = dec._compute_comp_occ_eff()
        val_f = float(eff.item())
        assert val_f > prev_eff and val_f <= 6.0 + 1e-6
        prev_eff = val_f
        eff.backward()
        assert float(dec.comp_occ_gamma.grad.item()) >= 0.0

    # 2. Functional anti-trap: negative comp_occ_gamma NEVER amplifies absent_FP logits!
    torch.manual_seed(4504)
    b, k, h16, w16 = 1, 2, 4, 6
    readout = torch.randn(b, k, 256, h16, w16)
    f16 = torch.randn(b, 256, h16, w16)
    p8 = torch.randn(b, 256, h16 * 2, w16 * 2)
    p4 = torch.randn(b, 128, h16 * 4, w16 * 4)
    corr_2d = torch.randn(b * k, 17, h16, w16)
    disc_2d = torch.randn(b * k, 6, h16, w16)
    prompt_ptr = torch.randn(b, k, 1, 256)
    valid = torch.ones(b, k, dtype=torch.bool)
    seen_prev = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        dec.comp_occ_gamma.fill_(0.0)
        l_zero, _ = dec(
            readout, f16, p8, p4, (64, 96), valid_objects=valid, seen_objects=valid,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
        dec.comp_occ_gamma.fill_(-3.5)
        l_neg, _ = dec(
            readout, f16, p8, p4, (64, 96), valid_objects=valid, seen_objects=valid,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
        dec.comp_occ_gamma.fill_(3.5)
        l_pos, _ = dec(
            readout, f16, p8, p4, (64, 96), valid_objects=valid, seen_objects=valid,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
    assert (l_neg - l_zero).abs().max().item() == 0.0, "Negative comp_occ_gamma altered logits!"
    assert (l_pos <= l_zero + 1e-6).all(), "Positive comp_occ_gamma failed to monotonically suppress logits!"
    assert (l_zero - l_pos).mean().item() > 0.05, "Positive comp_occ_gamma suppression too weak!"


def test_compic2_10step_toy_training_absent_fp_and_lookalike_collision():
    """Verify 10-step AdamW training opens comp_occ_gamma > 0 and trains vis_pre_mlp & comp_ic2 cleanly."""
    torch.manual_seed(4505)
    dec = PS4xCompIC2MaskDecoder().train()
    opt = torch.optim.AdamW(dec.parameters(), lr=3e-3, weight_decay=0.0)

    b, k, h16, w16 = 2, 2, 4, 6
    h, w = 64, 96
    # Sample 0: visible lookalike collision (obj 0 left, obj 1 right, strong anchor match)
    # Sample 1: obj 0 visible, obj 1 ABSENT (gt == 0 everywhere, weak anchor match / high dustbin)
    readout = torch.randn(b, k, 256, h16, w16) * 0.5
    f16 = torch.randn(b, 256, h16, w16) * 0.5
    p8 = torch.randn(b, 256, h16 * 2, w16 * 2) * 0.5
    p4 = torch.randn(b, 128, h16 * 4, w16 * 4) * 0.5
    # Give p4 distinct appearance features for left vs right objects so s4 competitor prototypes discriminate!
    p4[:, :32, :, : w16 * 2] += 1.5
    p4[:, 32:64, :, w16 * 2 :] += 1.5

    corr_2d = torch.zeros(b * k, 17, h16, w16)
    disc_2d = torch.zeros(b * k, 6, h16, w16)
    # Visible objects (0, 1, 2): strong anchor FG cos & low dustbin; Absent object (idx 3 = b=1,k=1): high dustbin, neg anchor
    for idx in (0, 1, 2):
        corr_2d[idx, 4] = 0.8   # margin_a
        corr_2d[idx, 5] = 0.9   # s_fg_a
        corr_2d[idx, 7] = 0.05  # p_dust_a
        disc_2d[idx, 1] = 0.8   # s_anc
        disc_2d[idx, 3] = 0.7   # m_anc
        disc_2d[idx, 5] = 0.85  # agree
    corr_2d[3, 4] = -0.7
    corr_2d[3, 5] = -0.3
    corr_2d[3, 7] = 0.95
    disc_2d[3, 1] = -0.9
    disc_2d[3, 3] = -0.8
    disc_2d[3, 5] = 0.02

    prompt_ptr = torch.randn(b, k, 1, 256)
    valid = torch.ones(b, k, dtype=torch.bool)
    seen_prev = torch.ones(b, k, dtype=torch.bool)

    gt = torch.zeros(b, k, h, w)
    gt[0, 0, 8:56, 8:46] = 1.0
    gt[0, 1, 8:56, 46:88] = 1.0
    gt[1, 0, 10:54, 10:50] = 1.0
    # gt[1, 1] == 0 everywhere (ABSENT object -> tests absent_FP suppression!)

    # Bias out_head slightly positive initially so absent frame has a real false-positive peak at step 0!
    with torch.no_grad():
        dec.out_head.bias.fill_(0.8)

    vis_mlp_nonzero_steps = 0
    comp_refine_nonzero_steps = 0
    losses = []

    for step in range(10):
        opt.zero_grad(set_to_none=True)
        obj_logits, _ = dec(
            readout, f16, p8, p4, (h, w),
            valid_objects=valid, seen_objects=valid,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
        bce = F.binary_cross_entropy_with_logits(obj_logits, gt)
        # Live Wave-25 empty-frame max-logit calibration penalty on absent object (b=1, k=1)
        empty_max = obj_logits[1, 1].amax()
        empty_loss = 0.30 * F.softplus(empty_max + 1.0)
        loss = bce + empty_loss
        loss.backward()

        for n, p in dec.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n} at step {step}"

        vis_gnorm = sum(p.grad.abs().sum().item() for p in dec.vis_pre_mlp.parameters() if p.grad is not None)
        comp_gnorm = sum(p.grad.abs().sum().item() for p in dec.comp_ic2_refine_4.parameters() if p.grad is not None)
        if vis_gnorm > 0.0:
            vis_mlp_nonzero_steps += 1
        if comp_gnorm > 0.0:
            comp_refine_nonzero_steps += 1

        opt.step()
        losses.append(float(loss.item()))

    assert float(dec.comp_occ_gamma.item()) > 0.0, f"comp_occ_gamma failed to open >0: {dec.comp_occ_gamma.item()}"
    assert float(dec._compute_comp_occ_eff().item()) > 0.0
    assert vis_mlp_nonzero_steps >= 8, f"vis_pre_mlp got non-zero grads on only {vis_mlp_nonzero_steps}/10 steps"
    assert comp_refine_nonzero_steps >= 8, f"comp_ic2_refine_4 got non-zero grads on only {comp_refine_nonzero_steps}/10 steps"
    assert losses[-1] < losses[0], f"Toy loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_compic2_k1_clean_and_padded_invariance_with_active_gates():
    # Direct sentinel test on negative logits (< -2.0)
    vals = torch.tensor([[[[-6.0, -4.0]], [[-5.0, -3.0]], [[-1.0, 2.0]]]])  # [1, 3, 1, 2]
    active = torch.tensor([[True, True, False]])
    other, has_other = _leave_one_out_other_max_masked(vals, active, sentinel=-16.0)
    assert has_other[0, 0].item() is True and has_other[0, 1].item() is True
    # Padded object 2 (-1.0, 2.0) must NEVER beat valid object 1 (-5.0, -3.0)!
    assert torch.allclose(other[0, 0], vals[0, 1])
    assert torch.allclose(other[0, 1], vals[0, 0])

    # K == 1 clean execution with active gates
    torch.manual_seed(4506)
    m = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=3, window_t=3).eval()
    _activate_compic2_gates(m)
    frames1, pm1, hp1, valid1 = _make_tiny_clip(b=1, t=3, k=1, h=64, w=96, seed=4507)
    with torch.no_grad():
        out1 = m(frames1, pm1, hp1, valid_objects=valid1, return_aux=True)
    assert torch.isfinite(out1["logits"]).all()
    assert out1["logits"].shape == (1, 3, 2, 64, 96)

    # Padded-object invariance:
    # (a) Exact 0.00e+00 against arbitrary garbage in padded slots at fixed K=4
    # (b) < 1e-5 (FP32 batch-tiling tolerance) between K=2 and K=4 even with ALL CompIC2 gates active!
    frames2, pm2, hp2, valid2 = _make_tiny_clip(b=2, t=3, k=2, h=64, w=96, seed=4508)
    pm4_a = torch.cat([pm2, torch.zeros_like(pm2)], dim=2)
    pm4_b = torch.cat([pm2, torch.ones_like(pm2)], dim=2)  # adversarial garbage in padded slots!
    hp4_a = torch.cat([hp2, torch.zeros_like(hp2)], dim=2)
    hp4_b = torch.cat([hp2, torch.ones_like(hp2)], dim=2)
    valid4 = torch.cat([valid2, torch.zeros_like(valid2)], dim=1)

    with torch.no_grad():
        out2 = m(frames2, pm2, hp2, valid_objects=valid2, return_aux=True)
        out4_a = m(frames2, pm4_a, hp4_a, valid_objects=valid4, return_aux=True)
        out4_b = m(frames2, pm4_b, hp4_b, valid_objects=valid4, return_aux=True)

    assert (out4_a["logits"][:, :, :3] - out4_b["logits"][:, :, :3]).abs().max().item() == 0.0
    assert (out4_a["obj_logits"][:, :, :2] - out4_b["obj_logits"][:, :, :2]).abs().max().item() == 0.0
    assert (out4_a["pred_occ"][:, :, :2] - out4_b["pred_occ"][:, :, :2]).abs().max().item() == 0.0

    diff_logits = (out2["logits"][:, :, :3] - out4_b["logits"][:, :, :3]).abs().max().item()
    diff_obj = (out2["obj_logits"] - out4_b["obj_logits"][:, :, :2]).abs().max().item()
    diff_occ = (out2["pred_occ"] - out4_b["pred_occ"][:, :, :2]).abs().max().item()
    assert diff_logits < 1e-5, f"Padded invariance broken on logits: {diff_logits:.3e}"
    assert diff_obj < 1e-5, f"Padded invariance broken on obj_logits: {diff_obj:.3e}"
    assert diff_occ < 1e-5, f"Padded invariance broken on pred_occ: {diff_occ:.3e}"


def test_compic2_causality_and_odd_resolution_streaming_parity():
    torch.manual_seed(4509)
    h, w = 66, 102  # odd non-divisible by 4/8/16!
    m = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(h, w), ref_t=4, window_t=4).eval()
    _activate_compic2_gates(m)

    frames, pm, hp, valid = _make_tiny_clip(b=1, t=4, k=2, h=h, w=w, seed=4510)
    frames_fut = frames.clone()
    frames_fut[:, 2:] = torch.randn_like(frames_fut[:, 2:]) * 5.0

    with torch.no_grad():
        out_a = m(frames, pm, hp, valid_objects=valid)
        out_b = m(frames_fut, pm, hp, valid_objects=valid)
    causal_diff = (out_a["logits"][:, :2] - out_b["logits"][:, :2]).abs().max().item()
    assert causal_diff == 0.0, f"Future frame leaked into t<2: {causal_diff:.3e}"

    # Clip == step-by-step streaming parity on odd 66x102 + 0B state drift
    with torch.no_grad():
        st = m.init_streaming_state(1, 2, h, w, torch.device("cpu"), torch.float32)
        bytes0 = tensor_tree_nbytes(st)
        step_logits = []
        for ti in range(4):
            lt, _, st = m.streaming_step(
                frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=valid
            )
            step_logits.append(lt)
            assert tensor_tree_nbytes(st) == bytes0, f"State drifted at t={ti}"
        stream_logits = torch.stack(step_logits, dim=1)

    parity_diff = (out_a["logits"] - stream_logits).abs().max().item()
    assert parity_diff < 5e-4, f"Odd-66x102 clip==stream parity failed: {parity_diff:.3e}"


def test_compic2_bf16_autocast_pure_bf16_and_zero_silent_downcasts():
    torch.manual_seed(4511)
    m = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=3, window_t=3).eval()
    _activate_compic2_gates(m)
    frames, pm, hp, valid = _make_tiny_clip(b=1, t=3, k=2, h=64, w=96, seed=4512)

    # 1. Runtime spy under autocast("cpu", dtype=torch.bfloat16) -> 0 FP32->BF16 downcasts inside compic2.py!
    downcasts = []
    watched = [
        (torch, "bmm"),
        (torch, "matmul"),
        (torch, "einsum"),
        (F, "linear"),
        (F, "conv2d"),
        (F, "scaled_dot_product_attention"),
    ]
    originals = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in [(x[0], x[1], None) for x in watched]]
    import traceback

    def _make_wrapper(orig_fn, name):
        def _wrapped(*args, **kwargs):
            ts = [a for a in list(args) + list(kwargs.values()) if isinstance(a, torch.Tensor) and a.is_floating_point()]
            out = orig_fn(*args, **kwargs)
            if ts and all(x.dtype == torch.float32 for x in ts):
                if isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16:
                    for fr in traceback.extract_stack():
                        if os.path.basename(fr.filename) == "compic2.py":
                            downcasts.append((name, fr.lineno, fr.line))
                            break
            return out

        return _wrapped

    try:
        for mod, attr, orig in originals:
            setattr(mod, attr, _make_wrapper(orig, attr))
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out_amp = m(frames, pm, hp, valid_objects=valid, return_aux=True)
    finally:
        for mod, attr, orig in originals:
            setattr(mod, attr, orig)

    assert torch.isfinite(out_amp["logits"]).all()
    assert not downcasts, f"Silent FP32->BF16 downcasts detected in compic2.py: {downcasts}"

    # 2. Pure .to(torch.bfloat16) decoder execution without autocast -> zero dtype crashes & finite outputs
    dec_bf16 = PS4xCompIC2MaskDecoder().to(dtype=torch.bfloat16).eval()
    _activate_compic2_gates(dec_bf16)
    b, k, h16, w16 = 1, 2, 4, 6
    with torch.no_grad():
        out_pure, aux_pure = dec_bf16(
            torch.randn(b, k, 256, h16, w16, dtype=torch.bfloat16),
            torch.randn(b, 256, h16, w16, dtype=torch.bfloat16),
            torch.randn(b, 256, h16 * 2, w16 * 2, dtype=torch.bfloat16),
            torch.randn(b, 128, h16 * 4, w16 * 4, dtype=torch.bfloat16),
            (64, 96),
            return_aux=True,
            valid_objects=torch.ones(b, k, dtype=torch.bool),
            seen_objects=torch.ones(b, k, dtype=torch.bool),
            local_corr_s8=torch.randn(b * k, 4, h16 * 2, w16 * 2, dtype=torch.bfloat16),
            corr_2d=torch.randn(b * k, 17, h16, w16, dtype=torch.bfloat16),
            disc_2d=torch.randn(b * k, 6, h16, w16, dtype=torch.bfloat16),
            prompt_ptr=torch.randn(b, k, 1, 256, dtype=torch.bfloat16),
            has_seen_prev=torch.ones(b, k, dtype=torch.bool),
        )
    assert torch.isfinite(out_pure).all() and torch.isfinite(aux_pure).all()


def test_compic2_zero_dynamo_graph_breaks():
    torch.manual_seed(4513)
    dec = PS4xCompIC2MaskDecoder().eval()
    _activate_compic2_gates(dec)
    compiled = torch.compile(dec, backend="eager", fullgraph=True)

    b, k, h16, w16 = 1, 2, 4, 6
    readout = torch.randn(b, k, 256, h16, w16)
    f16 = torch.randn(b, 256, h16, w16)
    p8 = torch.randn(b, 256, h16 * 2, w16 * 2)
    p4 = torch.randn(b, 128, h16 * 4, w16 * 4)
    local_corr = torch.randn(b * k, 4, h16 * 2, w16 * 2)
    corr_2d = torch.randn(b * k, 17, h16, w16)
    disc_2d = torch.randn(b * k, 6, h16, w16)
    prompt_ptr = torch.randn(b, k, 1, 256)
    valid = torch.ones(b, k, dtype=torch.bool)
    seen_prev = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        out_eager, aux_eager = dec(
            readout, f16, p8, p4, (64, 96), return_aux=True,
            valid_objects=valid, seen_objects=valid, local_corr_s8=local_corr,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
        out_comp, aux_comp = compiled(
            readout, f16, p8, p4, (64, 96), return_aux=True,
            valid_objects=valid, seen_objects=valid, local_corr_s8=local_corr,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=prompt_ptr, has_seen_prev=seen_prev,
        )
    assert (out_eager - out_comp).abs().max().item() < 1e-5
    assert (aux_eager - aux_comp).abs().max().item() < 1e-5


def test_compic2_tbptt_2plus2_equals_4_and_grad_checkpointing():
    torch.manual_seed(4514)
    m = build_distill_vos_model(
        "vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=4, window_t=4, grad_checkpointing=True
    ).eval()
    _activate_compic2_gates(m)
    frames, pm, hp, valid = _make_tiny_clip(b=1, t=4, k=2, h=64, w=96, seed=4515)

    # 1. Exact 0.00e+00 propagator + CompIC2 TBPTT 2+2 == 4 parity on shared backbone features
    with torch.no_grad():
        f16_seq, p8_seq, p4_seq = m.feature_encoder.forward_clip(frames)
        l_full, _, _, _ = m.propagator.forward_clip_from_features(
            f16_seq, p8_seq, p4_seq, (64, 96), pm, hp, valid_objects=valid,
            mask_encoder=m.mask_encoder, mask_decoder=m.mask_decoder, return_aux=False,
        )
        l_c1, _, _, st1 = m.propagator.forward_clip_from_features(
            f16_seq[:, :2], p8_seq[:, :2], p4_seq[:, :2], (64, 96), pm[:, :2], hp[:, :2], valid_objects=valid,
            mask_encoder=m.mask_encoder, mask_decoder=m.mask_decoder, return_aux=False,
        )
        l_c2, _, _, _ = m.propagator.forward_clip_from_features(
            f16_seq[:, 2:], p8_seq[:, 2:], p4_seq[:, 2:], (64, 96), pm[:, 2:], hp[:, 2:], valid_objects=valid,
            mask_encoder=m.mask_encoder, mask_decoder=m.mask_decoder, return_aux=False, state=st1,
        )
        cat_logits = torch.cat([l_c1, l_c2], dim=1)
    assert (l_full - cat_logits).abs().max().item() == 0.0

    # 2. Full model ChunkCarryState TBPTT 2+2 forward+backward under grad_checkpointing=True
    m.train()
    out_c1 = m(frames[:, :2], pm[:, :2], hp[:, :2], valid_objects=valid, return_aux=True, return_carry=True)
    out_c2 = m(
        frames[:, 2:], pm[:, 2:], hp[:, 2:], valid_objects=valid, return_aux=True,
        carry_state=out_c1["carry_state"], return_carry=True,
    )
    loss = out_c1["logits"].float().square().mean() + out_c2["logits"].float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    for n, p in m.mask_decoder.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"


def _ddp_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(4520)
        m = build_distill_vos_model(
            "vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=2, window_t=2, grad_checkpointing=True
        ).train()
        ddp_m = DDP(m, static_graph=True)

        # Step 1: normal K=2 multi-object clip (step 0 with zero-init gates!)
        frames, pm, hp, valid = _make_tiny_clip(b=1, t=2, k=2, h=64, w=96, seed=4521 + rank)
        out = ddp_m(frames, pm, hp, valid_objects=valid, return_aux=True)
        loss = (
            out["logits"].float().square().mean()
            + 0.1 * out["aux_logits_8"].float().square().mean()
            + 0.1 * out["coarse_logits"].float().square().mean()
            + 0.1 * out["pred_iou"].float().square().mean()
            + 0.1 * out["pred_occ"].float().square().mean()
        )
        loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"Rank {rank} unused DDP params: {missing[:10]}"

        # Step 2: edge case with ALL frames prompted (seen_prev == all False!) -> still 0 unused DDP params!
        ddp_m.zero_grad(set_to_none=True)
        hp_all = torch.ones_like(hp)
        out2 = ddp_m(frames, pm, hp_all, valid_objects=valid, return_aux=True)
        loss2 = (
            out2["logits"].float().square().mean()
            + 0.1 * out2["aux_logits_8"].float().square().mean()
            + 0.1 * out2["coarse_logits"].float().square().mean()
            + 0.1 * out2["pred_iou"].float().square().mean()
            + 0.1 * out2["pred_occ"].float().square().mean()
        )
        loss2.backward()
        missing2 = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing2, f"Rank {rank} unused DDP params on all-prompt clip: {missing2[:10]}"
    finally:
        dist.destroy_process_group()


def test_compic2_ddp_2rank_static_graph_zero_unused_params():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_ddp_worker, args=(2, port), nprocs=2, join=True)


def test_compic2_mem_policy_spread_compat_when_available(monkeypatch):
    """When Wave-25 mem_policy_spread is stacked, verify CompIC2 runs cleanly under spread/quality/fifo."""
    try:
        from src.models import mem_policy  # noqa: F401
    except ImportError:
        pytest.skip("Wave-25 mem_policy_spread patch not stacked in this tree")

    for policy in ("fifo", "quality", "spread"):
        monkeypatch.setenv("DISTILL_VOS_EVAL_MEM_POLICY", policy)
        torch.manual_seed(4530)
        m = build_distill_vos_model("vid_vit5_s8_sprint_compic2_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()
        _activate_compic2_gates(m)
        frames, pm, hp, valid = _make_tiny_clip(b=1, t=4, k=2, h=64, w=96, seed=4531)
        with torch.no_grad():
            out = m(frames, pm, hp, valid_objects=valid)
        assert torch.isfinite(out["logits"]).all(), f"Non-finite output under mem_policy={policy}"


def test_compic2_w25_carbon_c1_midstream_reprompt_no_suppression_or_stale_anchor_leak():
    """Regression test for W25-CARBON-C1: mid-stream re-prompt (`hp_mask == True` when `has_seen == True`)
    must mask `has_seen_prev` with `& (~hp_mask)` so prompted GT objects get exact 0.00e+00 absence suppression,
    exact 0.00e+00 stale t=0 anchor leak, and exact 0.00e+00 K>=2 competitor memory poisoning."""
    from src.models.components import CompAwareMaskValueEncoder
    from src.models.temporal_mem_attn import MemoryBankAttentionPropagatorS8Corr

    torch.manual_seed(20261201)
    d, p4_d, h16, w16 = 32, 16, 4, 6
    h, w = h16 * 16, w16 * 16

    prop = MemoryBankAttentionPropagatorS8Corr(
        mem_dim=d,
        num_layers=1,
        num_heads=4,
        max_recent_frames=5,
        num_object_slots=4,
        corr_dim=16,
        disc_dim=16,
        max_corr_tokens=256,
        num_recent_ptrs=2,
        num_long_ptrs=2,
        p8_dim=d,
        corr_s8_dim=8,
    ).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=d).eval()
    dec = PS4xCompIC2MaskDecoder(
        mem_dim=d,
        p8_dim=d,
        p4_dim=p4_d,
        proto8_dim=16,
        proto4_dim=16,
        unc_dim=16,
        ps4_dim=16,
        s8_corr_hidden=16,
        comp_hidden=16,
        vis_hidden=16,
    ).eval()
    with torch.no_grad():
        dec.out_head.bias.fill_(2.5)
        dec.s8_corr_gamma.fill_(0.50)
        dec.comp_feat_gamma.fill_(0.35)
        dec.comp_logit_gamma.fill_(0.40)
        dec.comp_occ_gamma.fill_(5.00)
        # Cue index 9 is `ptr_cos_pre`: trigger strongly whenever stale anchor disagrees (ptr_cos_pre < 0)
        dec.vis_pre_mlp[0].weight.zero_()
        dec.vis_pre_mlp[0].bias.zero_()
        dec.vis_pre_mlp[0].weight[0, 9] = -12.0
        dec.vis_pre_mlp[2].weight.zero_()
        dec.vis_pre_mlp[2].weight[0, 0] = -2.0
        dec.vis_pre_mlp[2].bias.fill_(4.0)

    b, t, k = 1, 5, 2
    f16 = torch.randn(b, t, d, h16, w16)
    p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
    p4 = torch.randn(b, t, p4_d, h16 * 4, w16 * 4)
    pm = torch.zeros(b, t, k, h, w)
    pm[0, 0, 0, 4:24, 4:28] = 1.0
    pm[0, 0, 1, 16:48, 24:64] = 1.0
    pm[0, 2, 0, 20:52, 28:68] = 1.0  # mid-stream RE-PROMPT on obj 0 overlapping obj 1!
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[0, 0, :] = True
    hp[0, 2, 0] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    def _run(occ_gamma_t2: float, stale_disagree_obj0: bool):
        with torch.no_grad():
            st = prop.init_state(b, k, h16, w16, f16.device, torch.float32)
            outs_obj, outs_agg = [], []
            prev_s8_t2 = None
            for ti in range(t):
                dec.comp_occ_gamma.fill_(occ_gamma_t2 if ti in (0, 2) else 0.0)
                if stale_disagree_obj0 and ti == 2:
                    st.corr_state.anchor_phi[:, 0].mul_(-1.0)
                    v_tmp = enc(
                        f16[:, 2],
                        pm[:, 2].reshape(b * k, 1, h, w),
                        torch.zeros(b * k, 1, h, w),
                        comp_fg_mask=torch.zeros(b * k, 1, h, w),
                    ).reshape(b, k, d, h16, w16)
                    st.ptr_state.prompt_ptr[:, 0] = -v_tmp[:, 0].mean(dim=(-2, -1)).unsqueeze(1)
                lg_t, obj_t, _, st = prop.step_from_features(
                    f16[:, ti], p8[:, ti], p4[:, ti], (h, w),
                    pm[:, ti], hp[:, ti], vo, st, enc, dec, return_aux=False,
                )
                if ti == 2:
                    prev_s8_t2 = st.corr_state.prev_prob_s8.clone()
                outs_obj.append(obj_t)
                outs_agg.append(lg_t)
            return torch.stack(outs_obj, dim=1), torch.stack(outs_agg, dim=1), prev_s8_t2

    obj_occ5, agg_occ5, prev_s8_occ5 = _run(occ_gamma_t2=5.0, stale_disagree_obj0=True)
    obj_occ0, agg_occ0, prev_s8_occ0 = _run(occ_gamma_t2=0.0, stale_disagree_obj0=True)
    obj_clean_anc, agg_clean_anc, prev_s8_clean = _run(occ_gamma_t2=0.0, stale_disagree_obj0=False)

    # 1. Exact 0.00e+00 suppression on BOTH t=0 initial prompt and t=2 mid-stream re-prompt for obj 0
    assert (obj_occ5[:, 0, 0] - obj_occ0[:, 0, 0]).abs().max().item() == 0.0
    assert (obj_occ5[:, 2, 0] - obj_occ0[:, 2, 0]).abs().max().item() == 0.0
    # 2. Exact 0.00e+00 stale t=0 anchor leak on t=2 re-prompt, competitor prev_prob_s8, and future t=3 frame
    assert (obj_occ0[:, 2, 0] - obj_clean_anc[:, 2, 0]).abs().max().item() == 0.0
    assert (prev_s8_occ0[:, 1] - prev_s8_clean[:, 1]).abs().max().item() == 0.0
    assert (agg_occ0[:, 3] - agg_clean_anc[:, 3]).abs().max().item() == 0.0
    # 3. Non-reprompted competitor obj 1 on t=2 STILL receives active suppression when occ_gamma=5.0
    assert (obj_occ5[:, 2, 1] <= obj_occ0[:, 2, 1] + 1e-6).all()
    assert (obj_occ0[:, 2, 1] - obj_occ5[:, 2, 1]).mean().item() > 0.01
    # 4. Zero unused DDP parameters on all-prompt / re-prompt multi-step clip (`hp_all = True` at t=0 and t=1)
    prop.train()
    enc.train()
    dec.train()
    hp_all = torch.ones(b, 2, k, dtype=torch.bool)
    lg_tr, obj_tr, aux_tr, _ = prop.forward_clip_from_features(
        f16[:, :2].detach().requires_grad_(True),
        p8[:, :2].detach().requires_grad_(True),
        p4[:, :2].detach().requires_grad_(True),
        (h, w),
        pm[:, :2],
        hp_all,
        vo,
        enc,
        dec,
        return_aux=True,
    )
    (lg_tr.sum() + obj_tr.sum() + aux_tr.sum()).backward()
    unused = [
        f"{tag}.{n}"
        for tag, mod in (("prop", prop), ("enc", enc), ("dec", dec))
        for n, p in mod.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not unused, f"Unexpected unused DDP params on re-prompt clip: {unused}"
