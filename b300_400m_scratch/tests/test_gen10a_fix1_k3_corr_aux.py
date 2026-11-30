"""Regression tests for Gen 10A Fix P0 #1: K=3 corr_aux guard & bwd-warp shape assertions."""

from __future__ import annotations

import pytest
import torch

from second_opt.vos.corr_kernels import (
    _anchor_bwd_warp_fast_bwd_impl,
    _anchor_bwd_warp_fast_fwd_impl,
    _anchor_bwd_warp_v1_bwd_op,
    _anchor_bwd_warp_v1_fwd_op,
    anchor_bwd_warp_pytorch,
    triton_anchor_bwd_warp,
)
from second_opt.vos.loss_kernels_q4 import make_vos_multi_obj_loss_q4
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import DEBUG_VOS_PRESETS, build_vos_model
from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_corr_kernels_bwd_warp_shape_assertions() -> None:
    """Ensure mismatched B/T/N/k/lse_col raise ValueError BEFORE any Triton kernel launch (zero OOB IMA!)."""
    dev = torch.device("cuda")
    B_q, T, N, C = 12, 4, 64, 64  # Exact K=3 (B*K=12) q vs K=1 (B=4) y_t failure shape
    q = torch.randn((B_q, T, N, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((B_q, N, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_bad_b = torch.rand((4, T, N), device=dev, dtype=torch.float32)
    y_bad_t = torch.rand((B_q, T - 1, N), device=dev, dtype=torch.float32)
    y_bad_n = torch.rand((B_q, T, N // 2), device=dev, dtype=torch.float32)
    k_bad_b = torch.randn((4, N, C), device=dev, dtype=torch.bfloat16)
    lse_bad = torch.zeros((4, T, N), device=dev, dtype=torch.float32)
    scale = torch.tensor([1.0], device=dev, dtype=torch.float32)
    empty_lse = torch.empty((1,), device=dev, dtype=torch.float32)

    for fn_name, call in [
        ("triton_bad_b", lambda: triton_anchor_bwd_warp(q, k, y_bad_b, scale)),
        ("triton_bad_t", lambda: triton_anchor_bwd_warp(q, k, y_bad_t, scale)),
        ("triton_bad_n", lambda: triton_anchor_bwd_warp(q, k, y_bad_n, scale)),
        ("triton_bad_k", lambda: triton_anchor_bwd_warp(q, k_bad_b, torch.rand((B_q, T, N), device=dev), scale)),
        ("triton_bad_lse", lambda: triton_anchor_bwd_warp(q, k, torch.rand((B_q, T, N), device=dev), scale, lse_col=lse_bad)),
        ("pytorch_bad_b", lambda: anchor_bwd_warp_pytorch(q, k, y_bad_b, scale)),
        ("fast_fwd_bad_b", lambda: _anchor_bwd_warp_fast_fwd_impl(q, k, y_bad_b, scale, empty_lse, False)),
        ("fast_fwd_bad_lse", lambda: _anchor_bwd_warp_fast_fwd_impl(q, k, torch.rand((B_q, T, N), device=dev), scale, lse_bad, True)),
        ("v1_fwd_bad_b", lambda: _anchor_bwd_warp_v1_fwd_op(q, k, y_bad_b, scale, empty_lse, False)),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            call()

    # Fast & v1 backward impl shape guards
    y_ok = torch.rand((B_q, T, N), device=dev, dtype=torch.float32)
    lse_ok = torch.zeros((B_q, T, N), device=dev, dtype=torch.float32)
    pbwd_ok = torch.zeros((B_q, T, N), device=dev, dtype=torch.float32)
    dpbwd_ok = torch.ones((B_q, T, N), device=dev, dtype=torch.float32)
    with pytest.raises(ValueError, match="mismatch"):
        _anchor_bwd_warp_fast_bwd_impl(q, k, y_bad_b, scale, lse_ok, pbwd_ok, dpbwd_ok)
    with pytest.raises(ValueError, match="mismatch"):
        _anchor_bwd_warp_fast_bwd_impl(q, k, y_ok, scale, lse_bad, pbwd_ok, dpbwd_ok)
    with pytest.raises(ValueError, match="mismatch"):
        _anchor_bwd_warp_v1_bwd_op(q, k, y_bad_b, scale, lse_ok, pbwd_ok, dpbwd_ok)

    # Matching shapes succeed fwd + bwd cleanly and match PyTorch reference
    p_tr = triton_anchor_bwd_warp(q, k, y_ok, scale)
    p_ref = anchor_bwd_warp_pytorch(q.detach(), k.detach(), y_ok, scale)
    assert p_tr.shape == (B_q, T, N)
    assert (p_tr.float() - p_ref.float()).abs().max().item() < 2e-2
    p_tr.float().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    torch.cuda.synchronize(dev)


def test_enrich_corr_aux_bwd_warp_shape_guard() -> None:
    """Verify `_enrich_corr_aux_bwd_warp` rejects B*K vs B mismatch and enriches matching K=1 cleanly."""
    dev = torch.device("cuda")
    B, T, H, W = 2, 4, 64, 64
    hp, wp = 4, 4
    N, C = hp * wp, 32

    q_k3 = torch.randn((B * 3, T, N, C), device=dev, dtype=torch.bfloat16)
    k_k3 = torch.randn((B * 3, N, C), device=dev, dtype=torch.bfloat16)
    scale = torch.tensor([1.0], device=dev, dtype=torch.float32)
    target_k1 = (torch.rand((B, T, 1, H, W), device=dev) > 0.7).float()

    with pytest.raises(ValueError, match="batch/time mismatch"):
        _enrich_corr_aux_bwd_warp([{"q": q_k3, "k": k_k3, "logit_scale": scale, "hw": (hp, wp)}], target_k1)

    q_k1 = torch.randn((B, T, N, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_k1 = torch.randn((B, N, C), device=dev, dtype=torch.bfloat16, requires_grad=True)
    enriched = _enrich_corr_aux_bwd_warp(
        [{"q": q_k1, "k": k_k1, "logit_scale": scale, "hw": (hp, wp)}], target_k1
    )
    assert isinstance(enriched, list) and "p_bwd" in enriched[0]
    assert enriched[0]["p_bwd"].shape == (B, T, N)
    enriched[0]["p_bwd"].float().sum().backward()
    assert q_k1.grad is not None and torch.isfinite(q_k1.grad).all()
    torch.cuda.synchronize(dev)


def _get_mo_debug_presets() -> list[str]:
    preferred = [
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3",
        "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3",
    ]
    found = [p for p in preferred if p in DEBUG_VOS_PRESETS]
    if not found:
        found = sorted(p for p in DEBUG_VOS_PRESETS if ("mo_idbank" in p or "apex_k3" in p))
    if not found:
        raise RuntimeError("No multi-object debug preset found in DEBUG_VOS_PRESETS")
    return found


@pytest.mark.parametrize("preset", _get_mo_debug_presets())
def test_k1_and_k3_fwd_bwd_with_corr_aux_and_vos_multiobj_loss_q4(preset: str) -> None:
    """E2E GPU-0 check under CUDA_LAUNCH_BLOCKING=1: K=1 (with corr_aux) & K=3 (VOSMultiObjLossQ4, 0 unused params)."""
    dev = torch.device("cuda")
    B, T, H, W = 2, 4, 128, 128

    model = build_vos_model(
        preset,
        t_len=T,
        img_size=H,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    model.train()

    base_crit = VOSLoss(loss_version="v2", corr_aux_weight=0.20, distractor_loss_weight=0.15)
    crit_mo = make_vos_multi_obj_loss_q4(base_crit, device=dev)

    frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
    valid = torch.ones((B, T), device=dev, dtype=torch.bool)
    sw = torch.ones((B,), device=dev, dtype=torch.float32)
    dist_mask = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
    dist_mask[:, :, :, 80:112, 80:112] = 1.0

    # ---- Case 1: K=1 with corr_aux enrichment enabled (exact legacy parity) ----
    prompt_k1 = torch.zeros((B, 1, H, W), device=dev, dtype=torch.bfloat16)
    prompt_k1[:, :, 32:80, 32:80] = 1.0
    target_k1 = torch.zeros((B, T, 1, H, W), device=dev, dtype=torch.float32)
    target_k1[:, :, :, 32:80, 32:80] = 1.0

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out1 = model(frames, prompt_k1, return_aux=True)
        corr_aux1 = out1.get("corr_aux")
        assert corr_aux1 is not None and len(corr_aux1) > 0
        corr_aux1 = _enrich_corr_aux_bwd_warp(corr_aux1, target_k1)
        assert any("p_bwd" in st for st in corr_aux1 if isinstance(st, dict))
        crit1_extra: dict[str, object] = {}
        if out1.get("unc_logits") is not None:
            crit1_extra["unc_logits"] = out1["unc_logits"]
            crit1_extra["unc_weight"] = 0.15
        if out1.get("pass1_mask_logits_s4") is not None:
            crit1_extra["pass1_mask_logits_s4"] = out1["pass1_mask_logits_s4"]
            crit1_extra["pass1_aux_weight"] = 0.25
        loss1, _ = crit_mo(
            out1["mask_logits"],
            target_k1,
            occ_logits=out1.get("occ_logits"),
            valid_frame_mask=valid,
            sample_weights=sw,
            aux_mask_logits=out1.get("aux_mask_logits"),
            corr_aux_dict=corr_aux1,
            corr_aux_weight=0.20,
            distractor_mask=dist_mask,
            return_metrics=False,
            **crit1_extra,
        )
    assert torch.isfinite(loss1)
    loss1.backward()
    torch.cuda.synchronize(dev)

    # ---- Case 2: K=3 with exact train_vos.py guard (skips _enrich_corr_aux_bwd_warp; 0 IMA, 0 unused params!) ----
    K = 3
    prompt_k3 = torch.zeros((B, K, H, W), device=dev, dtype=torch.bfloat16)
    target_k3 = torch.zeros((B, T, K, H, W), device=dev, dtype=torch.float32)
    for k_i in range(K):
        y0 = 16 + k_i * 32
        prompt_k3[:, k_i, y0 : y0 + 24, 24:72] = 1.0
        target_k3[:, :, k_i, y0 : y0 + 24, 24:72] = 1.0
    valid_objects = torch.tensor([[True, True, True], [True, True, False]], device=dev, dtype=torch.bool)
    prompt_k3[1, 2].zero_()
    target_k3[1, :, 2].zero_()
    present_k = (target_k3.sum(dim=(-2, -1)) > 0.5) & valid.unsqueeze(-1) & valid_objects.unsqueeze(1)

    model.zero_grad(set_to_none=True)
    use_mo_step = True
    use_aux_sup = True
    use_corr_aux = True
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out3 = model(
            frames,
            prompt_k3,
            return_aux=(use_aux_sup or (use_corr_aux and (not use_mo_step))),
            valid_objects=valid_objects,
        )
        corr_aux3 = out3.get("corr_aux") if (use_corr_aux and (not use_mo_step)) else None
        assert corr_aux3 is None
        crit3_extra: dict[str, object] = {}
        if out3.get("unc_logits") is not None:
            crit3_extra["unc_logits"] = out3["unc_logits"]
            crit3_extra["unc_weight"] = 0.15
        if out3.get("pass1_mask_logits_s4") is not None:
            crit3_extra["pass1_mask_logits_s4"] = out3["pass1_mask_logits_s4"]
            crit3_extra["pass1_aux_weight"] = 0.25
        loss3, _ = crit_mo(
            out3["mask_logits"],
            target_k3,
            occ_logits=out3.get("occ_logits"),
            valid_frame_mask=valid,
            sample_weights=sw,
            aux_mask_logits=out3.get("aux_mask_logits"),
            valid_objects=valid_objects,
            present_masks_k=present_k,
            pred_iou=out3.get("pred_iou"),
            pred_occ=out3.get("pred_occ"),
            distractor_mask=dist_mask,
            return_metrics=False,
            **crit3_extra,
        )
    assert torch.isfinite(loss3)
    loss3.backward()
    torch.cuda.synchronize(dev)

    # Verify ZERO unused trainable parameters (strict DDP static_graph=True compatibility!)
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"[{preset}] Unused trainable parameters under K=3 guard: {unused}"
    nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nonfinite, f"[{preset}] Non-finite gradients under K=3 guard: {nonfinite}"
