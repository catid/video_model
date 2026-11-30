"""Gen 10B Pre-Freeze Fix Sprint (`#1036` Lane 1) regression suite for `train_vos.py` & `ema_clip.py`.

Covers all 7 fix groups:
  1. [ASTRA P1-2] Deferred ZClip `grad_norm_t` buffer aliasing (ring snapshot + batched finite guard + clip hits).
  2. [CARBON P0-2 / ASTRA P1-4] `out["valid_objects"]` (post stochastic K=1 drop) forwarded to `VOSMultiObjLossQ4`.
  3. [CARBON P1-1 / ASTRA P1-3] Standalone K=1 Term-4 `MemQualityHead` (`pred_iou`, `pred_occ`) supervision.
  4. [CARBON P0-1 / P1-2 & ASTRA P1-6] `--resume-from-fork` fixes (param_groups dict identity + wrapper refresh,
     `is_stage_entry_step` on `fork_step+1`, pre-warmup stage/prefetcher advance + hw flush, `cur_okls_rf` restore,
     `weights_only=True`-safe RNG + optional S15 state restore, plus P2-9/P2-10/P3-6 hygiene).
  5. [ASTRA P1-8] Strictly-causal `_eval_roi_zoom_v3_batch` under `mode="causal_chunked"` (mutating frame 3 -> 0.0 diff on frame 1).
  6. [ASTRA P2-5, P2-6, P2-11, P2-12, P2-13] Native T=16 prefetcher augs/cooldown, C2 remaining-stage fraction split,
     mean-centered `_compute_causal_adj_frame_corr`, accurate T=16 frame counting, strict `--eval-only-checkpoint`.
  7. [SUPPLY-CHAIN #1016] All `torch.load` calls in `train_vos.py` use `weights_only=True`.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

import second_opt.vos.train_vos as tv
from second_opt.vos.data import AsyncVOSBatchPrefetcher
from second_opt.vos.ema_clip import FusedGPUZClip
from second_opt.vos.train_vos import (
    SelfCalibratingStepBudget,
    _build_t16_prefetcher_kwargs,
    _compute_causal_adj_frame_corr,
    _compute_k1_mem_quality_loss,
    _eval_roi_zoom_v3_batch,
    _load_optimizer_fork_state,
    _load_rng_fork_state,
    _load_s15_fork_state,
    _optimizer_fork_state,
    _remap_fork_stage_ends,
    _rng_fork_state,
    _s15_fork_state,
    build_vos_arg_parser,
    train_vos,
)

_TINY_KW = (
    '{"d_model": 128, "d_ff": 256, "n_layers": 2, "layer_pattern": ["H", "A"], "head_dim": 32, '
    '"dec_dim": 32, "stem_c2": 16, "stem_c4": 32, "use_fp8_sdpa": false}'
)


def _read_events(run_dir: Path, event: str = "train") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(run_dir / "metrics.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("event") == event:
                out.append(rec)
    return out


# =============================================================================
# 1. [ASTRA P1-2] Deferred ZClip grad_norm_t buffer aliasing
# =============================================================================


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"])
def test_fused_zclip_out_norm_ring_prevents_aliasing(dev_str: str) -> None:
    if dev_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device(dev_str)
    p = nn.Parameter(torch.zeros(4, device=dev, dtype=torch.float32))
    zc = FusedGPUZClip(dev, max_norm=5.0, apply_scale=False, guard_nonfinite=True, use_triton=(dev_str == "cuda"))

    # Without `out_norm`, all returned tensors alias `zc._total_norm_buf`.
    aliased: list[torch.Tensor] = []
    for val in (float("inf"), 3.0, 1.0):
        p.grad = torch.tensor([val, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
        aliased.append(zc.clip([p]))
    assert all(float(t.item()) == pytest.approx(1.0) for t in aliased)

    # With a pre-allocated ring and `out_norm=ring[slot]`, every deferred step keeps its exact norm.
    zc2 = FusedGPUZClip(dev, max_norm=5.0, apply_scale=False, guard_nonfinite=True, use_triton=(dev_str == "cuda"))
    ring_inf = torch.zeros((4,), device=dev, dtype=torch.float32)
    refs_inf: list[torch.Tensor] = []
    for i, val in enumerate((float("inf"), 3.0, 1.0)):
        p.grad = torch.tensor([val, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
        refs_inf.append(zc2.clip([p], out_norm=ring_inf[i]))
    stacked_inf = torch.stack([r.reshape(()) for r in refs_inf])
    assert not bool(torch.isfinite(stacked_inf).all().item())
    assert math.isinf(float(refs_inf[0].item()))
    assert float(refs_inf[1].item()) == pytest.approx(3.0, rel=1e-4)
    assert float(refs_inf[2].item()) == pytest.approx(1.0, rel=1e-4)

    ring_clip = torch.zeros((4,), device=dev, dtype=torch.float32)
    refs_clip: list[torch.Tensor] = []
    for i, val in enumerate((6.0, 2.0, 1.0)):
        p.grad = torch.tensor([val, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
        refs_clip.append(zc2.clip([p], out_norm=ring_clip[i]))
    vals_clip = [float(r.item()) for r in refs_clip]
    assert vals_clip[0] == pytest.approx(6.0, rel=1e-4)
    assert sum(1 for v in vals_clip if v > 5.0) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_train_vos_deferred_zclip_detects_nonfinite_and_counts_clip_hits_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _make_args(name: str) -> Any:
        return build_vos_arg_parser().parse_args(
            [
                "--run-name", name,
                "--output-dir", str(tmp_path),
                "--synthetic-smoke",
                "--synthetic-t", "4",
                "--synthetic-h", "64",
                "--synthetic-w", "64",
                "--synthetic-val-batches", "1",
                "--model-preset", "iso_bal_1408_3to1",
                "--model-kwargs", _TINY_KW,
                "--optimizer", "adamw",
                "--lr", "1e-3",
                "--steps", "5",
                "--warmup-steps", "1",
                "--micro-batch-size", "2",
                "--val-batch-size", "2",
                "--loss-version", "v2",
                "--zclip",
                "--zclip-max-norm", "5.0",
                "--time-budget-s", "120",
                "--log-every", "10",
                "--skip-init-eval",
                "--skip-final-eval",
                "--no-compile-regions",
            ]
        )

    # Case A: Shared persistent `_total_norm_buf` returns `[2.0, 2.0, Inf, 2.0, 1.0]` across deferred steps 3..5.
    # Steps 1 & 2 flush (stage entry), steps 3..5 accumulate in `pending` until step 5 flush.
    seq_a = [2.0, 2.0, float("inf"), 2.0, 1.0]
    idx_a = {"i": 0}

    def _fake_clip_inf(self: FusedGPUZClip, params: Any, **kw: Any) -> torch.Tensor:
        val = seq_a[min(idx_a["i"], len(seq_a) - 1)]
        idx_a["i"] += 1
        self._total_norm_buf.fill_(val)
        self._clip_scale_buf.fill_(1.0)
        return self._total_norm_buf

    monkeypatch.setattr(FusedGPUZClip, "clip", _fake_clip_inf)
    with pytest.raises(RuntimeError, match="Non-finite VOS loss or grad_norm"):
        train_vos(_make_args("zclip_deferred_inf"))

    # Case B: Shared persistent `_total_norm_buf` returns `[2.0, 2.0, 6.5, 2.0, 1.0]` (1 hit on deferred step 3).
    seq_b = [2.0, 2.0, 6.5, 2.0, 1.0]
    idx_b = {"i": 0}

    def _fake_clip_hit(self: FusedGPUZClip, params: Any, **kw: Any) -> torch.Tensor:
        val = seq_b[min(idx_b["i"], len(seq_b) - 1)]
        idx_b["i"] += 1
        self._total_norm_buf.fill_(val)
        self._clip_scale_buf.fill_(1.0)
        return self._total_norm_buf

    monkeypatch.setattr(FusedGPUZClip, "clip", _fake_clip_hit)
    res_b = train_vos(_make_args("zclip_deferred_hits"))
    assert res_b.summary["results"]["completed_steps"] == 5
    assert res_b.summary["results"]["grad_clip_frac"] == pytest.approx(1.0 / 5.0, abs=1e-6)


# =============================================================================
# 2. [CARBON P0-2 / ASTRA P1-4] out["valid_objects"] forwarded to VOSMultiObjLossQ4
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_k3_valid_objects_post_drop_reaches_multiobj_loss_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from second_opt.vos import loss_kernels_q4 as lk
    from second_opt.vos.models import DEBUG_VOS_PRESETS

    seen_valid: list[torch.Tensor] = []
    orig_loss_fwd = lk.VOSMultiObjLossQ4.forward

    @functools.wraps(orig_loss_fwd)
    def _spy_loss(self: Any, mask_logits: torch.Tensor, target_masks: torch.Tensor, *a: Any, **kw: Any) -> Any:
        vo = kw.get("valid_objects")
        if vo is not None:
            seen_valid.append(vo.detach().cpu().clone())
        return orig_loss_fwd(self, mask_logits, target_masks, *a, **kw)

    monkeypatch.setattr(lk.VOSMultiObjLossQ4, "forward", _spy_loss)

    orig_build = tv.build_vos_model

    def _build_with_forced_drop(*a: Any, **kw: Any) -> nn.Module:
        m = orig_build(*a, **kw)
        orig_m_fwd = m.forward

        @functools.wraps(orig_m_fwd)
        def _drop_fwd(*fa: Any, **fkw: Any) -> dict[str, Any]:
            out = orig_m_fwd(*fa, **fkw)
            # Simulate stochastic K=1 drop clearing siblings k=1,2 in `out["valid_objects"]`.
            b_sz = int(out["mask_logits"].shape[0])
            k_sz = int(out["mask_logits"].shape[2])
            dropped = torch.zeros((b_sz, k_sz), device=out["mask_logits"].device, dtype=torch.bool)
            dropped[:, 0] = True
            out["valid_objects"] = dropped
            return out

        m.forward = _drop_fwd  # type: ignore[method-assign]
        return m

    monkeypatch.setattr(tv, "build_vos_model", _build_with_forced_drop)

    dbg = DEBUG_VOS_PRESETS["debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3"]
    dbg_kw = json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in dbg.items() if k != "family"})
    args = build_vos_arg_parser().parse_args(
        [
            "--run-name", "k3_valid_obj_drop",
            "--output-dir", str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t", "4",
            "--synthetic-h", "128",
            "--synthetic-w", "128",
            "--synthetic-val-batches", "1",
            "--model-preset", "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8",
            "--model-kwargs", dbg_kw,
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--steps", "3",
            "--warmup-steps", "1",
            "--micro-batch-size", "2",
            "--val-batch-size", "2",
            "--loss-version", "v2",
            "--multi-obj-k", "3",
            "--log-every", "1",
            "--skip-init-eval",
            "--skip-final-eval",
            "--no-compile-regions",
        ]
    )
    res = train_vos(args)
    assert res.summary["results"]["completed_steps"] == 3
    assert len(seen_valid) == 3
    expected = torch.tensor([[True, False, False], [True, False, False]], dtype=torch.bool)
    for vo in seen_valid:
        assert torch.equal(vo.bool(), expected), vo


# =============================================================================
# 3. [CARBON P1-1 / ASTRA P1-3] Standalone K=1 Term-4 MemQualityHead supervision
# =============================================================================


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"])
def test_k1_mem_quality_loss_matches_multiobj_term4_and_edge_cases(dev_str: str) -> None:
    if dev_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
    from second_opt.vos.metrics import VOSLoss

    dev = torch.device(dev_str)
    gen = torch.Generator(device="cpu").manual_seed(123)
    B, T, H, W = 2, 4, 16, 16
    logits = torch.randn((B, T, 1, H, W), generator=gen).to(dev).requires_grad_(True)
    targets = (torch.rand((B, T, 1, H, W), generator=gen) > 0.65).float().to(dev)
    targets[1, 2] = 0.0  # empty frame in clip 1
    ignore = (torch.rand((B, T, 1, H, W), generator=gen) > 0.85).float().to(dev)
    vf = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]], device=dev)
    sw = torch.tensor([1.0, 0.5], device=dev)
    pred_iou = torch.rand((B, T, 1), generator=gen).to(dev).requires_grad_(True)
    pred_occ = torch.randn((B, T, 1), generator=gen).to(dev).requires_grad_(True)

    loss_k1 = _compute_k1_mem_quality_loss(
        logits,
        targets,
        pred_iou=pred_iou,
        pred_occ=pred_occ,
        valid_frame_mask=vf,
        ignore_pixel_mask=ignore,
        sample_weights=sw,
    )

    mo_crit = VOSMultiObjLossQ4(
        VOSLoss(loss_version="v2"),
        mo_ce_weight=0.0,
        mo_obj_weight=0.0,
        mo_compete_weight=0.0,
        mo_iou_weight=0.20,
        mo_occ_weight=0.25,
        mo_occ_focal_gamma=1.5,
        mo_occ_brier_weight=0.25,
        device=dev,
    )
    loss_mo, _ = mo_crit(
        logits.detach(),
        targets,
        pred_iou=pred_iou.detach(),
        pred_occ=pred_occ.detach(),
        valid_frame_mask=vf,
        ignore_pixel_mask=ignore,
        sample_weights=sw,
        return_metrics=False,
    )
    assert torch.isfinite(loss_k1)
    assert float(loss_k1.item()) == pytest.approx(float(loss_mo.item()), rel=1e-5, abs=1e-6)

    # Gradients flow to pred_iou & pred_occ, NEVER into mask_logits (detached IoU target!).
    loss_k1.backward()
    assert pred_iou.grad is not None and float(pred_iou.grad.abs().sum().item()) > 0.0
    assert pred_occ.grad is not None and float(pred_occ.grad.abs().sum().item()) > 0.0
    assert logits.grad is None or float(logits.grad.abs().sum().item()) == 0.0

    # Edge case: all-empty clip (zero visible frames) -> finite loss, 0 NaN, non-zero grad to pred_occ.
    pi_e = torch.full((B, T, 1), 0.3, device=dev, requires_grad=True)
    po_e = torch.full((B, T, 1), 0.7, device=dev, requires_grad=True)
    loss_empty = _compute_k1_mem_quality_loss(
        logits.detach(),
        torch.zeros_like(targets),
        pred_iou=pi_e,
        pred_occ=po_e,
        valid_frame_mask=vf,
    )
    assert torch.isfinite(loss_empty) and float(loss_empty.item()) > 0.0
    loss_empty.backward()
    assert pi_e.grad is not None and torch.isfinite(pi_e.grad).all()
    assert po_e.grad is not None and float(po_e.grad.abs().sum().item()) > 0.0

    # Edge case: all-invalid frames + [B, 1, T] shape alignment -> exact 0.0 & finite.
    loss_inv = _compute_k1_mem_quality_loss(
        logits.detach(),
        targets,
        pred_iou=pred_iou.detach().transpose(1, 2),
        pred_occ=pred_occ.detach().squeeze(-1),
        valid_frame_mask=torch.zeros_like(vf),
    )
    assert torch.isfinite(loss_inv) and float(loss_inv.item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_k1_mem_quality_head_supervised_in_real_train_vos_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}
    orig_mq = tv._compute_k1_mem_quality_loss

    def _spy_mq(*a: Any, **kw: Any) -> torch.Tensor:
        calls["n"] += 1
        return orig_mq(*a, **kw)

    monkeypatch.setattr(tv, "_compute_k1_mem_quality_loss", _spy_mq)

    orig_build = tv.build_vos_model
    mq_params_ref: dict[str, nn.Parameter] = {}

    def _build_with_mq_head(*a: Any, **kw: Any) -> nn.Module:
        m = orig_build(*a, **kw)
        m.test_mq_iou_bias = nn.Parameter(torch.full((1,), 0.25))  # type: ignore[attr-defined]
        m.test_mq_occ_bias = nn.Parameter(torch.full((1,), -0.50))  # type: ignore[attr-defined]
        mq_params_ref["iou"] = m.test_mq_iou_bias  # type: ignore[attr-defined]
        mq_params_ref["occ"] = m.test_mq_occ_bias  # type: ignore[attr-defined]
        orig_fwd = m.forward

        @functools.wraps(orig_fwd)
        def _fwd_mq(*fa: Any, **fkw: Any) -> dict[str, Any]:
            out = orig_fwd(*fa, **fkw)
            b_sz, t_sz = int(out["mask_logits"].shape[0]), int(out["mask_logits"].shape[1])
            out["pred_iou"] = m.test_mq_iou_bias.view(1, 1, 1).expand(b_sz, t_sz, 1)  # type: ignore[attr-defined]
            out["pred_occ"] = m.test_mq_occ_bias.view(1, 1, 1).expand(b_sz, t_sz, 1)  # type: ignore[attr-defined]
            return out

        m.forward = _fwd_mq  # type: ignore[method-assign]
        return m

    monkeypatch.setattr(tv, "build_vos_model", _build_with_mq_head)

    args = build_vos_arg_parser().parse_args(
        [
            "--run-name", "k1_mq_sup_e2e",
            "--output-dir", str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t", "4",
            "--synthetic-h", "64",
            "--synthetic-w", "64",
            "--synthetic-val-batches", "1",
            "--model-preset", "iso_bal_1408_3to1",
            "--model-kwargs", _TINY_KW,
            "--optimizer", "adamw",
            "--lr", "1e-2",
            "--steps", "4",
            "--warmup-steps", "1",
            "--micro-batch-size", "2",
            "--val-batch-size", "2",
            "--loss-version", "v2",
            "--log-every", "1",
            "--skip-init-eval",
            "--skip-final-eval",
            "--no-compile-regions",
        ]
    )
    res = train_vos(args)
    assert res.summary["results"]["completed_steps"] == 4
    assert math.isfinite(float(res.summary["results"]["final_train_loss"]))
    assert calls["n"] == 4
    # Both MemQualityHead biases must have moved off their initial values (0.25 / -0.50).
    assert abs(float(mq_params_ref["iou"].detach().cpu().item()) - 0.25) > 1e-4
    assert abs(float(mq_params_ref["occ"].detach().cpu().item()) - (-0.50)) > 1e-4


# =============================================================================
# 4. [CARBON P0-1 / P1-2 & ASTRA P1-6] --resume-from-fork fixes (+ P2-9/P2-10/P3-6)
# =============================================================================


def test_fork_load_optimizer_preserves_param_group_identity_and_lr_scale() -> None:
    from second_opt.model import ParameterPartition
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.train import HybridOptimizer, set_lr_scale

    p_attn = nn.Parameter(torch.randn(8, 8))
    p_mlp = nn.Parameter(torch.randn(8, 8))
    p_aux = nn.Parameter(torch.randn(8))
    opt_a = torch.optim.SGD([{"params": [p_attn], "lr": 0.1, "weight_decay": 0.01}], lr=0.1)
    opt_m = torch.optim.SGD([{"params": [p_mlp], "lr": 0.2, "weight_decay": 0.02}], lr=0.2)
    opt_aux = torch.optim.AdamW([{"params": [p_aux], "lr": 0.05, "weight_decay": 0.0, "is_aux": True}], lr=0.05)

    comp = CompositeMatrixOptimizer([opt_a, opt_m], attn_opt=opt_a, mlp_opt=opt_m)
    part = ParameterPartition(matrix_params=[], embedding_params=[("aux", p_aux)], norm_params=[])
    hyb = HybridOptimizer(comp, opt_aux, part, None, shard_optimizer=False)

    # Take one step so optimizer state is non-empty, then save fork state.
    for p in (p_attn, p_mlp, p_aux):
        p.grad = torch.ones_like(p)
    hyb.step()
    saved = _optimizer_fork_state(hyb)

    # Build fresh branch optimizer with overridden CLI lr & weight_decay.
    p_attn2 = nn.Parameter(p_attn.detach().clone())
    p_mlp2 = nn.Parameter(p_mlp.detach().clone())
    p_aux2 = nn.Parameter(p_aux.detach().clone())
    opt_a2 = torch.optim.SGD([{"params": [p_attn2], "lr": 0.04, "weight_decay": 0.05}], lr=0.04)
    opt_m2 = torch.optim.SGD([{"params": [p_mlp2], "lr": 0.08, "weight_decay": 0.06}], lr=0.08)
    opt_aux2 = torch.optim.AdamW([{"params": [p_aux2], "lr": 0.02, "weight_decay": 0.0, "is_aux": True}], lr=0.02)
    comp2 = CompositeMatrixOptimizer([opt_a2, opt_m2], attn_opt=opt_a2, mlp_opt=opt_m2)
    part2 = ParameterPartition(matrix_params=[], embedding_params=[("aux", p_aux2)], norm_params=[])
    hyb2 = HybridOptimizer(comp2, opt_aux2, part2, None, False)

    orig_ids = [id(g) for g in hyb2.param_groups]
    loaded, fresh = _load_optimizer_fork_state(hyb2, saved)
    assert len(loaded) == 3 and not fresh

    # Dict identities are preserved across HybridOptimizer, CompositeMatrixOptimizer, and every leaf!
    assert [id(g) for g in hyb2.param_groups] == orig_ids
    assert id(opt_a2.param_groups[0]) == id(hyb2.param_groups[0]) == id(comp2.param_groups[0])
    assert id(opt_m2.param_groups[0]) == id(hyb2.param_groups[1]) == id(comp2.param_groups[1])
    assert id(opt_aux2.param_groups[0]) == id(hyb2.param_groups[2])

    # Branch CLI hyperparams survived AND set_lr_scale live-updates every leaf!
    assert opt_a2.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert opt_m2.param_groups[0]["weight_decay"] == pytest.approx(0.06)
    set_lr_scale(hyb2, 0.25)
    assert opt_a2.param_groups[0]["lr"] == pytest.approx(0.01)
    assert opt_m2.param_groups[0]["lr"] == pytest.approx(0.02)
    assert opt_aux2.param_groups[0]["lr"] == pytest.approx(0.005)


def test_fork_remap_stage_ends_detects_changed_stage_specs() -> None:
    old_stages = [(256, 8, 0.15), (384, 8, 0.50), (512, 8, 1.0)]
    new_stages = [(256, 8, 0.10), (384, 8, 0.90), (512, 8, 1.0)]
    # Same count & matching specs -> reuses saved pinned ends.
    assert _remap_fork_stage_ends([150, 500, 1000], old_stages, 550, 1000, saved_stages_3d=old_stages) == [150, 500, 1000]
    # Same count but changed fractions -> re-derives from new_stages fractions (`ASTRA P2-9`).
    assert _remap_fork_stage_ends([150, 500, 1000], new_stages, 550, 1000, saved_stages_3d=old_stages) == [100, 900, 1000]


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"])
def test_fork_rng_and_s15_state_weights_only_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dev_str: str
) -> None:
    if dev_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from second_opt.vos import attention_3d as a3d

    dev = torch.device(dev_str)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    if dev.type == "cuda":
        torch.cuda.manual_seed(1234)
    g_extra = torch.Generator(device="cpu").manual_seed(777)
    _ = torch.rand(3, generator=g_extra)

    # Mock optional S15 export/restore helpers (Lane 3 interface).
    dummy_model = nn.Linear(4, 4).to(dev)
    restored_s15: list[Any] = []

    def _export_s15(m: nn.Module) -> dict[str, torch.Tensor]:
        assert m is dummy_model
        return {"ds_ring": torch.tensor([1.0, 2.0, 3.0], device=dev)}

    def _restore_s15(m: nn.Module, state: Any) -> None:
        assert m is dummy_model
        restored_s15.append(state)

    monkeypatch.setattr(a3d, "export_s15_state", _export_s15, raising=False)
    monkeypatch.setattr(a3d, "restore_s15_state", _restore_s15, raising=False)

    payload = {
        "rng": _rng_fork_state(dev, extra_generators={"t16": g_extra}),
        "s15_state": _s15_fork_state(dummy_model),
    }
    blob_path = tmp_path / "rank0.pt"
    torch.save(payload, blob_path)

    # Record expected next draws right after save.
    exp_py = random.random()
    exp_np = float(np.random.rand())
    exp_cpu = float(torch.rand(1).item())
    exp_cuda = float(torch.rand(1, device=dev).item()) if dev.type == "cuda" else None
    exp_gen = float(torch.rand(1, generator=g_extra).item())

    # Scramble all RNGs.
    random.seed(9999)
    np.random.seed(9999)
    torch.manual_seed(9999)
    if dev.type == "cuda":
        torch.cuda.manual_seed(9999)
    g_extra.manual_seed(9999)

    # Reload strictly with `weights_only=True` (`#1016`).
    loaded = torch.load(blob_path, map_location=dev, weights_only=True)
    assert _load_rng_fork_state(loaded["rng"], dev, extra_generators={"t16": g_extra}) is True
    assert _load_s15_fork_state(dummy_model, loaded["s15_state"]) is True

    assert random.random() == exp_py
    assert float(np.random.rand()) == exp_np
    assert float(torch.rand(1).item()) == exp_cpu
    if dev.type == "cuda":
        assert float(torch.rand(1, device=dev).item()) == exp_cuda
    assert float(torch.rand(1, generator=g_extra).item()) == exp_gen
    assert len(restored_s15) == 1
    assert torch.equal(restored_s15[0]["ds_ring"].cpu(), torch.tensor([1.0, 2.0, 3.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_resume_from_fork_stage_prefetcher_okls_rf_rng_and_s15_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from second_opt.vos import attention_3d as a3d

    def _mk_args(name: str, extra: list[str]) -> Any:
        return build_vos_arg_parser().parse_args(
            [
                "--run-name", name,
                "--output-dir", str(tmp_path),
                "--synthetic-smoke",
                "--synthetic-t", "4",
                "--synthetic-h", "64",
                "--synthetic-w", "64",
                "--synthetic-val-batches", "1",
                "--model-preset", "iso_bal_1408_3to1",
                "--model-kwargs", _TINY_KW,
                "--optimizer", "hyb_norokls_normuon_v3",
                "--okls-rf-anneal", "0.0:24,0.40:32,0.70:48",
                "--lr", "1e-3",
                "--steps", "20",
                "--warmup-steps", "4",
                "--lr-schedule", "wsd",
                "--wsd-decay-frac", "0.5",
                "--micro-batch-size", "2",
                "--val-batch-size", "2",
                "--prog-res-stages", "48:4:0.30,64:4:0.70",
                "--loss-version", "v2",
                "--zclip",
                "--ema-mode", "power",
                "--ema-power-sigmas", "0.05,0.10",
                "--log-every", "1",
                "--skip-init-eval",
                "--skip-final-eval",
                "--no-compile-regions",
            ]
            + extra
        )

    # Track optional S15 hooks cleanly through save + resume.
    s15_events: list[str] = []
    monkeypatch.setattr(a3d, "export_s15_state", lambda _m: (s15_events.append("export") or {"tag": torch.tensor([7.0])}), raising=False)
    monkeypatch.setattr(a3d, "restore_s15_state", lambda _m, st: s15_events.append(f"restore:{int(st['tag'].item())}"), raising=False)

    # Parent run saves fork at step 11/20 (progress=0.55 -> Stage 1 (64^2), OKLS rf=32).
    train_vos(_mk_args("parent_f", ["--save-fork-frac", "0.55", "--seed", "42"]))
    fork_dir = tmp_path / "parent_f" / "fork_step11"
    meta = json.loads((fork_dir / "fork_meta.json").read_text())
    assert meta["cur_okls_rf"] == 32
    assert s15_events == ["export"]

    # Both fork artifacts MUST load cleanly with `weights_only=True`!
    m_blob = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=True)
    r_blob = torch.load(fork_dir / "rank0.pt", map_location="cpu", weights_only=True)
    assert "rng" in r_blob and "s15_state" in r_blob
    assert m_blob["meta"]["fork_step"] == 11

    # Spy on warmup order, RNG restore, OKLS rf restore, and live leaf LR updates during branch resume!
    obs: dict[str, Any] = {"pre_warmup_stage_hw": None, "rng_restored_calls": 0, "okls_rf_before_warmup": None, "leaf_lrs_step12": []}
    orig_warmup = tv.warmup_prefetcher_pre_barrier
    orig_load_rng = tv._load_rng_fork_state
    orig_set_lr = tv.set_lr_scale

    def _spy_warmup(pref: Any, ctx: Any) -> None:
        obs["pre_warmup_stage_hw"] = getattr(pref, "_target_hw", "none")
        orig_warmup(pref, ctx)

    def _spy_load_rng(*a: Any, **kw: Any) -> bool:
        obs["rng_restored_calls"] += 1
        return orig_load_rng(*a, **kw)

    def _spy_set_lr(opt: Any, scale: float) -> float:
        lr_val = orig_set_lr(opt, scale)
        if not obs["leaf_lrs_step12"]:
            for _path, leaf in tv._iter_stateful_optimizer_leaves(opt):
                for g in leaf.param_groups:
                    obs["leaf_lrs_step12"].append((float(g["lr"]), float(g["base_lr"]) * float(scale)))
        return lr_val

    monkeypatch.setattr(tv, "warmup_prefetcher_pre_barrier", _spy_warmup)
    monkeypatch.setattr(tv, "_load_rng_fork_state", _spy_load_rng)
    monkeypatch.setattr(tv, "set_lr_scale", _spy_set_lr)

    # Same-seed branch (`--seed 42`): RNG MUST restore, S15 MUST restore, leaf LRs MUST track `set_lr_scale`,
    # prefetcher stage hw MUST already be Stage 1 (64 / None, NOT stale 48) BEFORE warmup_prefetcher_pre_barrier,
    # and `active_train_wall_s` MUST include parent's `fork_active_s` (`ASTRA P2-10`).
    res_same = train_vos(_mk_args("branch_same_seed", ["--resume-from-fork", str(fork_dir), "--seed", "42"]))
    assert obs["pre_warmup_stage_hw"] != 48, obs["pre_warmup_stage_hw"]
    assert obs["rng_restored_calls"] == 1
    assert s15_events == ["export", "restore:7"]
    assert obs["leaf_lrs_step12"], "expected leaf optimizer LRs on first resumed step"
    for actual_lr, exp_lr in obs["leaf_lrs_step12"]:
        assert actual_lr == pytest.approx(exp_lr, rel=1e-6, abs=1e-12)
    assert res_same.summary["results"]["active_train_wall_s"] >= meta["fork_active_s"] - 1e-3

    # Different-seed branch (`--seed 99`): RNG MUST NOT overwrite the explicit reseed!
    obs["rng_restored_calls"] = 0
    train_vos(_mk_args("branch_diff_seed", ["--resume-from-fork", str(fork_dir), "--seed", "99"]))
    assert obs["rng_restored_calls"] == 0


# =============================================================================
# 5. [ASTRA P1-8] Strictly-causal _eval_roi_zoom_v3_batch
# =============================================================================


def test_eval_roi_zoom_v3_causal_chunked_zero_future_leak() -> None:
    """Exact reproduction of ASTRA P1-8: mutating frame 3 MUST give 0.0 diff on frames 1 & 2."""
    import contextlib

    class _FrameLocalMockVOS(nn.Module):
        """Strictly frame-local predictor (zero cross-frame mixing) with distinct non-symmetric logits."""

        def forward(
            self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False
        ) -> dict[str, torch.Tensor]:
            _ = return_aux
            # Mask logits depend only on frame intensity + prompt crop at each frame independently.
            B, T, _, H, W = frames.shape
            # Asymmetric spatial signal so hflip TTA has non-trivial Guard-4 interaction.
            gx = torch.linspace(-1.0, 1.0, W, device=frames.device).view(1, 1, 1, 1, W)
            mask_l = frames[:, :, :1].float() + 0.5 * prompt.unsqueeze(1).float() + 0.3 * gx
            occ_l = torch.full((B, T, 1), 1.5, device=frames.device, dtype=torch.float32)
            return {"mask_logits": mask_l, "occ_logits": occ_l}

    B, T, H, W = 1, 8, 256, 256
    gen = torch.Generator(device="cpu").manual_seed(7)
    frames = torch.randn((B, T, 3, H, W), generator=gen) * 0.25
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    # 3x3 tiny prompt -> area_frac = 9 / 65536 = 0.000137 < 0.0005 (ultra tier)
    prompt[0, 0, 126:129, 126:129] = 1.0

    # Base Pass-1 logits: frames 1 & 2 have low peak (<0.50 -> sigmoid(-2.0) ≈ 0.12).
    base_logits_a = torch.full((B, T, 1, H, W), -2.0, dtype=torch.float32)
    # Run A: frame 3 has high peak (+2.0 -> sigmoid ≈ 0.88 > 0.50, does NOT trigger blind fallback).
    base_logits_a[0, 3, 0, 126:129, 126:129] = 2.0

    # Run B: mutate ONLY frame 3 so peak < 0.50 (triggers blind fallback!).
    base_logits_b = base_logits_a.clone()
    base_logits_b[0, 3] = -2.0
    base_occ = torch.full((B, T, 1), 2.0, dtype=torch.float32)

    model = _FrameLocalMockVOS()
    out_a, occ_a, dbg_a = _eval_roi_zoom_v3_batch(
        model,
        frames,
        prompt,
        base_logits_a,
        base_occ,
        contextlib.nullcontext,
        mode="causal_chunked",
        tta_hflip=True,
        return_occ=True,
        return_debug=True,
    )
    out_b, occ_b, dbg_b = _eval_roi_zoom_v3_batch(
        model,
        frames,
        prompt,
        base_logits_b,
        base_occ,
        contextlib.nullcontext,
        mode="causal_chunked",
        tta_hflip=True,
        return_occ=True,
        return_debug=True,
    )

    # STRICT CAUSALITY: mutating frame 3 produces EXACTLY 0.0 diff on frames 1 & 2!
    diff_t1 = float((out_a[:, 1] - out_b[:, 1]).abs().max().item())
    diff_t2 = float((out_a[:, 2] - out_b[:, 2]).abs().max().item())
    assert diff_t1 == 0.0, f"Causal leak at t=1: max diff {diff_t1}"
    assert diff_t2 == 0.0, f"Causal leak at t=2: max diff {diff_t2}"
    assert float((occ_a[:, 1:3] - occ_b[:, 1:3]).abs().max().item()) == 0.0

    # Also verify mutating frame 4 produces 0.0 diff on frames 1, 2, 3!
    base_logits_c = base_logits_b.clone()
    base_logits_c[0, 4, 0, 120:132, 120:132] = 3.0
    out_c, occ_c = _eval_roi_zoom_v3_batch(
        model,
        frames,
        prompt,
        base_logits_c,
        base_occ,
        contextlib.nullcontext,
        mode="causal_chunked",
        tta_hflip=True,
        return_occ=True,
    )
    assert float((out_b[:, 1:4] - out_c[:, 1:4]).abs().max().item()) == 0.0
    assert float((occ_b[:, 1:4] - occ_c[:, 1:4]).abs().max().item()) == 0.0


# =============================================================================
# 6. [ASTRA P2-5, P2-6, P2-11, P2-12, P2-13]
# =============================================================================


def test_p2_5_t16_prefetcher_kwargs_mirror_primary_and_preserve_t16_overrides() -> None:
    args = build_vos_arg_parser().parse_args(
        [
            "--run-name", "t16_aug_test",
            "--prompt-jitter-prob", "0.35",
            "--prompt-jitter-radius", "3",
            "--prompt-part-drop-prob", "0.20",
            "--scale-jitter-prob", "0.50",
            "--scale-jitter-range", "0.65,1.75",
            "--copy-paste-prob", "0.25",
            "--hard-distractor-prob", "0.30",
            "--frame-photo-drift-prob", "0.15",
            "--frame-blur-prob", "0.10",
            "--tiny-zoom-prob", "0.20",
            "--tiny-zoom-in-prob", "0.30",
            "--occ-aug-prob", "0.45",
            "--t16-occ-aug-prob", "0.05",
            "--zoom-out-mean-pad",
        ]
    )
    sig = inspect.signature(AsyncVOSBatchPrefetcher.__init__).parameters
    kw = _build_t16_prefetcher_kwargs(
        args,
        t16_pf_sig=sig,
        input_dtype=torch.bfloat16,
        t16_occ_aug_prob=0.05,
        worker_cpus=None,
        use_distractor_loss=True,
        b1_paste_to_distractor_eff=True,
        b1_skip_datasets_tuple=("sav_long",),
        base_b1_longstride=0.15,
        base_b1_occ=0.65,
        base_b1_dist_paste=0.55,
        base_b1_mo_paste=0.45,
        base_zoom_out_mean_pad=True,
        base_scale_jitter_range=(0.65, 1.75),
        temporal_stride_mode_arg="monotonic",
        gpu_aug_backend_eff="triton",
        multi_obj_k=1,
    )
    assert kw["prompt_jitter_prob"] == pytest.approx(0.35)
    assert kw["prompt_jitter_radius"] == 3
    assert kw["prompt_part_drop_prob"] == pytest.approx(0.20)
    assert kw["scale_jitter_prob"] == pytest.approx(0.50)
    assert kw["scale_jitter_range"] == (0.65, 1.75)
    assert kw["copy_paste_prob"] == pytest.approx(0.25)
    assert kw["hard_distractor_prob"] == pytest.approx(0.30)
    assert kw["zoom_out_mean_pad"] is True
    # Explicit T=16 overrides preserved (`occ_aug_prob` != primary 0.45, and `temporal_reverse_prob == 0.0` per ASTRA P2-16).
    assert kw["occ_aug_prob"] == pytest.approx(0.05)
    t_rev = kw.get("temporal_reverse_prob", kw.get("aug_kwargs", {}).get("temporal_reverse_prob"))
    assert t_rev == pytest.approx(0.0)


def test_p2_6_c2_remaining_stage_fraction_split_no_drift() -> None:
    """Exact ASTRA P2-6 repro: ends [100,350,850,1000], C2 at step 380, unchanged total 1000 -> [100,350,850,1000]."""
    stages_4 = [(256, 8, 0.10), (384, 8, 0.35), (512, 8, 0.85), (512, 16, 1.00)]
    sc = SelfCalibratingStepBudget(
        target_budget_s=1000.0,
        stages=stages_4,
        fp8_cooldown_frac=0.0,
        sprint_dense_cooldown_frac=0.0,
    )
    sc.stage_end_steps = [100, 350, 850, 1000]
    sc.check1_done = True

    # Compute exact remaining budget that yields rem_steps = 620 (unchanged total = 1000) under true remaining mix
    # (470 steps of 512x8 at 1.0s + 150 steps of 512x16 at ratio*1.0s).
    r_t16 = sc._stage_prior_ratio((512, 8), (512, 16))
    t_rem_exact = 470.0 * 1.0 + 150.0 * r_t16 + 0.01
    elapsed = 1000.0 - t_rem_exact
    locked = sc.update_check2(step=380, elapsed_wall_s=elapsed, ms_final=1000.0, stage_idx=2)
    assert locked == 1000
    assert sc.stage_end_steps == [100, 350, 850, 1000], sc.stage_end_steps


def test_p2_11_causal_adj_frame_corr_mean_centered_and_const() -> None:
    B, T, C, H, W = 1, 5, 3, 64, 64
    frames = torch.zeros((B, T, C, H, W), dtype=torch.float32)
    # Frame 0: quadrant spatial pattern
    quad = torch.zeros((C, H, W), dtype=torch.float32)
    quad[:, :32, :32] = 1.0
    quad[:, 32:, 32:] = -0.5
    frames[0, 0] = quad
    # Frame 1: exact same spatial structure + global additive exposure shift (+2.5)
    frames[0, 1] = quad + 2.5
    # Frame 2: inverted structure -> centered cosine == -1.0
    frames[0, 2] = -quad + 1.0
    # Frame 3: flat constant frame -> textured->constant cut == 0.0
    frames[0, 3] = 3.0
    # Frame 4: another flat constant frame (different exposure) -> constant->constant == 1.0
    frames[0, 4] = -1.0

    c_adj = _compute_causal_adj_frame_corr(frames)
    assert float(c_adj[0, 0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(c_adj[0, 1].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(c_adj[0, 2].item()) == pytest.approx(-1.0, abs=1e-5)
    assert float(c_adj[0, 3].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(c_adj[0, 4].item()) == pytest.approx(1.0, abs=1e-6)

    # Strictly causal: mutating frame 3 leaves c_adj[:, :3] bit-identical.
    frames2 = frames.clone()
    frames2[0, 3] = quad * 7.0
    c_adj2 = _compute_causal_adj_frame_corr(frames2)
    assert torch.equal(c_adj[:, :3], c_adj2[:, :3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p2_12_t16_frame_counting_accurate(tmp_path: Path) -> None:
    # Stage 1 (steps 1..2): 48x48, T=4 -> 2 * 4 = 8 frames/step (16 frames).
    # Stage 2 (steps 3..4): 48x48, T=8 -> 2 * 8 = 16 frames/step (32 frames).
    # Total frames MUST be 48 (NOT 4 * 8 = 32!).
    args = build_vos_arg_parser().parse_args(
        [
            "--run-name", "p2_12_t_frames",
            "--output-dir", str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t", "4",
            "--synthetic-h", "64",
            "--synthetic-w", "64",
            "--synthetic-val-batches", "1",
            "--model-preset", "iso_bal_1408_3to1",
            "--model-kwargs", _TINY_KW,
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--steps", "4",
            "--warmup-steps", "1",
            "--micro-batch-size", "2",
            "--val-batch-size", "2",
            "--prog-res-stages", "64:4:0.50,64:8:0.50",
            "--t16-t8-interleave-prob", "0.0",
            "--loss-version", "v2",
            "--log-every", "1",
            "--skip-init-eval",
            "--skip-final-eval",
            "--no-compile-regions",
        ]
    )
    res = train_vos(args)
    tc = res.summary["training_config"]
    assert tc["completed_steps"] == 4
    assert tc["total_frames_seen"] == 48, tc
    events = _read_events(tmp_path / "p2_12_t_frames", "train")
    assert [e["frames_seen"] for e in events] == [8, 16, 32, 48]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p2_13_eval_only_checkpoint_strict_and_weights_only(tmp_path: Path) -> None:
    # 1. Produce a genuine checkpoint via train_vos --save-checkpoint.
    base_args = [
        "--output-dir", str(tmp_path),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--synthetic-val-batches", "1",
        "--model-preset", "iso_bal_1408_3to1",
        "--model-kwargs", _TINY_KW,
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--micro-batch-size", "2",
        "--val-batch-size", "2",
        "--loss-version", "v2",
        "--skip-init-eval",
        "--no-compile-regions",
    ]
    train_vos(
        build_vos_arg_parser().parse_args(
            ["--run-name", "ckpt_src", "--steps", "2", "--warmup-steps", "1", "--save-checkpoint"] + base_args
        )
    )
    ckpt_path = tmp_path / "ckpt_src" / "checkpoint.pt"
    assert ckpt_path.is_file()

    # 2. Valid checkpoint loads cleanly via --eval-only-checkpoint (strict=True, weights_only=True).
    res_ok = train_vos(
        build_vos_arg_parser().parse_args(
            ["--run-name", "ckpt_eval_ok", "--steps", "1", "--eval-only-checkpoint", str(ckpt_path)] + base_args
        )
    )
    assert res_ok.summary["results"]["completed_steps"] == 0
    assert math.isfinite(float(res_ok.summary["results"]["final_val_jf"]))

    # 3. Corrupted checkpoint (missing a key) MUST raise RuntimeError under strict=True (`ASTRA P2-13`).
    bad_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_key = "ema_state_dict" if "ema_state_dict" in bad_ckpt else "model_state_dict"
    first_k = next(iter(bad_ckpt[sd_key].keys()))
    del bad_ckpt[sd_key][first_k]
    bad_path = tmp_path / "bad_ckpt.pt"
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        train_vos(
            build_vos_arg_parser().parse_args(
                ["--run-name", "ckpt_eval_bad", "--steps", "1", "--eval-only-checkpoint", str(bad_path)] + base_args
            )
        )


# =============================================================================
# 7. [SUPPLY-CHAIN #1016] Zero weights_only=False in train_vos.py
# =============================================================================


def test_supply_chain_no_weights_only_false_in_train_vos() -> None:
    src = Path(tv.__file__).read_text(encoding="utf-8")
    assert "weights_only=False" not in src
    load_lines = [ln.strip() for ln in src.splitlines() if "torch.load(" in ln]
    assert len(load_lines) >= 3
    for line in src.splitlines():
        if "torch.load(" in line:
            # Verify `weights_only=True` appears on this call or the next 2 lines.
            idx = src.splitlines().index(line)
            window = "\n".join(src.splitlines()[idx : idx + 4])
            assert "weights_only=True" in window, window
