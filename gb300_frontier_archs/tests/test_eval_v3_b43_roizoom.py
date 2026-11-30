"""Unit, adversarial causality, 5-Gate ROI-Guard, cache-share, & GB300 zero-recompile tests for
`gb300_frontier_archs/gen9_frontier/eval_v3_b43_roizoom.py` (`#687`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import combine_binary_hflip_tta
from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import combine_binary_hflip_tta_v3
from gb300_frontier_archs.gen9_frontier.eval_v3_b43_roizoom import (
    EvalV3B43Config,
    build_causal_tracked_roi_tubes,
    combine_hflip_tta_e2a,
    compute_hflip_agreement_iou,
    eval_roi_zoom_v3_b43,
    evaluate_eval_v3_b43_comparator_batches,
    evaluate_eval_v3_b43_manifest,
    evaluate_eval_v3_b43_production_batches,
    forward_tta_e2a,
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene Check
# ---------------------------------------------------------------------------


def test_eval_v3_b43_static_hygiene() -> None:
    mod_path = (
        Path(__file__).resolve().parent.parent / "gen9_frontier" / "eval_v3_b43_roizoom.py"
    )
    assert mod_path.is_file()
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
    )
    hits: list[str] = []
    for lineno, line in enumerate(mod_path.read_text().splitlines(), start=1):
        for tok in forbidden:
            if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                hits.append(f"{mod_path.name}:{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in eval_v3_b43_roizoom.py: {hits}"


# ---------------------------------------------------------------------------
# 2. `E2a` TTA Fusion Modes, Causality, Parity & Agreement IoU
# ---------------------------------------------------------------------------


def test_e2a_tta_fusion_parity_causality_and_agreement_iou() -> None:
    torch.manual_seed(11)
    B, T, H, W = 2, 6, 16, 16
    z1 = torch.randn(B, T, 1, H, W) * 3.0
    z2 = torch.randn(B, T, 1, H, W) * 3.0
    o1 = torch.randn(B, T, 1) * 2.0
    o2 = torch.randn(B, T, 1) * 2.0

    # 1. Exact 0.0 parity for prob_avg vs R14 & conf_weighted_logit vs eval_v3_and_recipe_cure
    y_p = combine_hflip_tta_e2a(z1, z2, fusion_mode="prob_avg", spatial_unflip=True)
    y_r14 = combine_binary_hflip_tta(z1, z2, spatial_unflip=True)
    assert float((y_p - y_r14).abs().max().item()) == 0.0

    y_cw = combine_hflip_tta_e2a(
        z1, z2, occ_orig=o1, occ_flip=o2, fusion_mode="conf_weighted_logit", clamp_c=5.0, beta=2.0
    )
    y_v3 = combine_binary_hflip_tta_v3(
        z1, z2, occ_orig=o1, occ_flip=o2, fusion_mode="conf_weighted_logit", clamp_c=5.0, beta=2.0
    )
    assert float((y_cw - y_v3).abs().max().item()) == 0.0

    # 2. Outlier immunity + confidence preference in pixel_conf_clamped
    z_out = torch.full((1, 2, 1, 8, 8), 18.0)
    z_neg = torch.full((1, 2, 1, 8, 8), -2.0)
    y_pix = combine_hflip_tta_e2a(
        z_out, z_neg, fusion_mode="pixel_conf_clamped", clamp_c=5.0, beta=2.0, spatial_unflip=False
    )
    # Clamped to (+5, -2): w1 = 1 + 2*tanh(2.5), w2 = 1 + 2*tanh(1.0)
    w1_exp = 1.0 + 2.0 * float(torch.tanh(torch.tensor(2.5)).item())
    w2_exp = 1.0 + 2.0 * float(torch.tanh(torch.tensor(1.0)).item())
    exp_val = (w1_exp * 5.0 + w2_exp * (-2.0)) / (w1_exp + w2_exp)
    assert float((y_pix - exp_val).abs().max().item()) < 1e-5
    assert float(y_pix.max().item()) <= 5.0

    # 3. Strict per-frame causality across ALL 4 fusion modes
    z1_fut = z1.clone()
    z2_fut = z2.clone()
    o1_fut = o1.clone()
    o2_fut = o2.clone()
    z1_fut[:, 4:] += 12.0
    z2_fut[:, 4:] -= 12.0
    o1_fut[:, 4:] -= 8.0
    o2_fut[:, 4:] += 8.0
    for mode in ("conf_weighted_logit", "pixel_conf_clamped", "clamped_logit", "prob_avg"):
        ya = combine_hflip_tta_e2a(z1, z2, occ_orig=o1, occ_flip=o2, fusion_mode=mode)
        yb = combine_hflip_tta_e2a(z1_fut, z2_fut, occ_orig=o1_fut, occ_flip=o2_fut, fusion_mode=mode)
        assert float((ya[:, :4] - yb[:, :4]).abs().max().item()) == 0.0, f"Causality leak in {mode}"

    # 4. Agreement IoU edge cases (mutual empty == 1.0, disjoint == 0.0, partial exact)
    a_empty = torch.full((1, 2, 1, 8, 8), -3.0)
    b_empty = torch.full((1, 2, 1, 8, 8), -1.0)
    iou_e, union_e = compute_hflip_agreement_iou(a_empty, b_empty)
    assert float(union_e.max().item()) == 0.0
    assert float(iou_e.min().item()) == 1.0

    a_box = torch.full((1, 1, 1, 8, 8), -2.0)
    b_box = torch.full((1, 1, 1, 8, 8), -2.0)
    a_box[:, :, :, 0:4, 0:4] = 2.0  # 16 px
    b_box[:, :, :, 0:4, 2:6] = 2.0  # 16 px, overlap 8 px -> union 24 px -> IoU = 1/3
    iou_p, union_p = compute_hflip_agreement_iou(a_box, b_box)
    assert float(union_p.item()) == pytest.approx(24.0)
    assert float(iou_p.item()) == pytest.approx(8.0 / 24.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. `B4.3` Causal Box Tracking: 3-Tier Trigger, Hysteresis Snap, Occlusion Expand & Clamp
# ---------------------------------------------------------------------------


def test_b43_three_tier_trigger_hysteresis_snap_occlusion_and_boundary_clamp() -> None:
    B, T, H, W = 5, 6, 512, 512
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    # Clip 0: ultra-tiny <0.2% (16x16 = 256 px = 0.098%) centered at (120, 120)
    prompt[0, 0, 112:128, 112:128] = 1.0
    # Clip 1: tiny 0.2-0.5% (30x30 = 900 px = 0.343%) centered at (256, 256)
    prompt[1, 0, 241:271, 241:271] = 1.0
    # Clip 2: medium-tiny 0.5-1.0% (44x44 = 1936 px = 0.739%) centered at (256, 256)
    prompt[2, 0, 234:278, 234:278] = 1.0
    # Clip 3: large >=1.0% (60x60 = 3600 px = 1.373%) -> MUST NOT trigger!
    prompt[3, 0, 226:286, 226:286] = 1.0
    # Clip 4: corner-clamped ultra-tiny at (10, 10) -> stationary corner must NOT falsely snap!
    prompt[4, 0, 4:16, 4:16] = 1.0

    base_z = torch.full((B, T, 1, H, W), -6.0, dtype=torch.float32)
    base_o = torch.full((B, T, 1), 3.0, dtype=torch.float32)  # sigmoid(3) = 0.953 >= 0.35

    # Clip 0: t=1 small drift (+10px < 0.25*192=48 -> steady),
    #         t=2 huge 260px SA-V teleport to (380, 380) -> SNAP!
    #         t=3 dim peak (logit=-0.4 -> p=0.40 >= 0.30, < 0.50!) at (100, 400) -> SNAP via top-16 bbox!
    #         t=4 occluded (occ=-3 -> p=0.047 < 0.35) -> 1.25x expand (192->240)!
    #         t=5 still occluded -> 1.25x expand (240->304), <= 384!
    base_z[0, 1, 0, 122:138, 122:138] = 5.0
    base_z[0, 2, 0, 372:388, 372:388] = 5.0
    base_z[0, 3, 0, 96:104, 396:404] = -0.4
    base_o[0, 4, 0] = -3.0
    base_o[0, 5, 0] = -3.0

    # Clip 1: occluded across t=1..5 -> verify cap at 384! (256 -> 320 -> 384 -> 384 -> 384 -> 384)
    base_o[1, 1:, 0] = -4.0

    # Clip 2: stationary around (256, 256) -> 100% static tube!
    base_z[2, 1:, 0, 234:278, 234:278] = 5.0

    # Clip 4: stationary at top-left corner (10, 10) across all frames
    base_z[4, 1:, 0, 4:16, 4:16] = 5.0

    cfg = EvalV3B43Config()
    tubes = build_causal_tracked_roi_tubes(prompt, base_z, base_o, cfg=cfg)
    assert [tb.batch_idx for tb in tubes] == [0, 1, 2, 4]  # Clip 3 (>=1.0%) cleanly excluded!

    tb0, tb1, tb2, tb4 = tubes
    # Verify exact 3-tier crop sizes & blend alphas
    assert (tb0.base_s, tb0.blend_alpha) == (192, 0.85)
    assert (tb1.base_s, tb1.blend_alpha) == (256, 0.85)
    assert (tb2.base_s, tb2.blend_alpha) == (320, 0.70)
    assert (tb4.base_s, tb4.blend_alpha) == (192, 0.85)

    # Verify Clip 0 trajectory states
    assert tb0.states == ("prompt_t0", "steady", "snapped", "snapped", "occluded_expand", "occluded_expand")
    assert tb0.boxes[1] == tb0.boxes[0]
    assert tb0.snapped == (False, False, True, True, False, False)
    # t=2 snapped dead-center on (380, 380)
    y0_2, y1_2, x0_2, x1_2 = tb0.boxes[2]
    assert abs(0.5 * (y0_2 + y1_2) - 380.0) <= 2.0
    assert abs(0.5 * (x0_2 + x1_2) - 380.0) <= 2.0
    # t=3 dim target snapped near (100, 400)
    y0_3, y1_3, x0_3, x1_3 = tb0.boxes[3]
    assert abs(0.5 * (y0_3 + y1_3) - 100.0) <= 4.0
    assert abs(0.5 * (x0_3 + x1_3) - 400.0) <= 4.0
    # t=4, 5 expanded by 1.25x progressively
    s3 = y1_3 - y0_3
    s4 = tb0.boxes[4][1] - tb0.boxes[4][0]
    s5 = tb0.boxes[5][1] - tb0.boxes[5][0]
    assert s3 == 192 and s4 == 240 and s5 == 304

    # Verify Clip 1 occlusion expansion strictly capped at 384
    sides1 = [bx[1] - bx[0] for bx in tb1.boxes]
    assert sides1 == [256, 320, 384, 384, 384, 384]
    assert all(not flg for flg in tb1.snapped)

    # Verify Clip 2 is 100% static
    assert tb2.is_static is True

    # Verify Clip 4 stationary corner object stays static with ZERO false snaps!
    assert tb4.boxes[0] == (0, 192, 0, 192)
    assert tb4.is_static is True
    assert not any(tb4.snapped)

    # Verify non-square portrait/landscape bounds safety
    p_ns = torch.zeros((1, 1, 384, 512), dtype=torch.float32)
    p_ns[0, 0, 370:380, 500:510] = 1.0
    z_ns = torch.full((1, 3, 1, 384, 512), -5.0)
    z_ns[0, 1:, 0, 5:15, 5:15] = 5.0
    o_ns = torch.full((1, 3, 1), 3.0)
    tbs_ns = build_causal_tracked_roi_tubes(p_ns, z_ns, o_ns, cfg=cfg)
    assert len(tbs_ns) == 1
    for y0, y1, x0, x1 in tbs_ns[0].boxes:
        assert 0 <= y0 < y1 <= 384 and 0 <= x0 < x1 <= 512 and (y1 - y0) == (x1 - x0)

    # Regression test (`#708` P1): ultra-tiny 1x1, 2x2 visible, and 2x2 dim targets at (450, 450)
    # on a 512x512 z_bg=-3.0 background MUST snap dead-center with ZERO row-0 background pull
    # and ZERO dim-target bbox explosion (crop side stays 192, NOT 384)!
    p_ut = torch.zeros((3, 1, 512, 512), dtype=torch.float32)
    p_ut[:, 0, 40:44, 40:44] = 1.0  # 16 px < 0.2% -> base_s=192
    z_ut = torch.full((3, 2, 1, 512, 512), -3.0, dtype=torch.float32)
    z_ut[0, 1, 0, 450, 450] = 2.0  # 1x1 visible (p=0.881)
    z_ut[1, 1, 0, 450:452, 450:452] = 0.5  # 2x2 visible (p=0.622)
    z_ut[2, 1, 0, 450:452, 450:452] = -0.4  # 2x2 dim (p=0.401 >= 0.30, < 0.50!)
    o_ut = torch.full((3, 2, 1), 3.0, dtype=torch.float32)
    tbs_ut = build_causal_tracked_roi_tubes(p_ut, z_ut, o_ut, cfg=cfg)
    assert len(tbs_ut) == 3
    for idx_ut, tb_ut in enumerate(tbs_ut):
        assert tb_ut.snapped[1] is True, f"Ultra-tiny case {idx_ut} failed to snap!"
        y0_u, y1_u, x0_u, x1_u = tb_ut.boxes[1]
        assert (y1_u - y0_u) == 192 and (x1_u - x0_u) == 192, f"Case {idx_ut} crop exploded to {y1_u - y0_u}!"
        sc_u = tb_ut.snap_centers[1]
        assert sc_u is not None
        assert abs(sc_u[0] - 450.5) <= 1.0 and abs(sc_u[1] - 450.5) <= 1.0, f"Case {idx_ut} centroid pulled to {sc_u}!"
        # Target (450, 450) sits cleanly inside the snapped 192x192 box [320, 512)
        assert y0_u <= 450 < y1_u and x0_u <= 450 < x1_u


# ---------------------------------------------------------------------------
# 4. Exact Strict Causality Proof (Zero Future Peek at EVERY `t_pert in 1..T-1`)
# ---------------------------------------------------------------------------


class _StrictlyCausalToyVOS(nn.Module):
    """Deterministic strictly-causal toy model: output at `t` depends ONLY on frames `0..t`."""

    def __init__(self) -> None:
        super().__init__()
        self.call_count = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False
    ) -> dict[str, torch.Tensor]:
        self.call_count += 1
        B, T, _, H, W = frames.shape
        # Cumulative causal mean over t' <= t -> strictly causal, zero future leakage!
        c_sum = torch.cumsum(frames[:, :, 0:1].float(), dim=1)
        denom = torch.arange(1, T + 1, device=frames.device, dtype=torch.float32).view(1, T, 1, 1, 1)
        feat = c_sum / denom  # (B, T, 1, H, W)
        # Produce crisp centered foreground blob modulated causally by `feat`
        z = -3.0 + 6.0 * torch.sigmoid(feat)
        # Keep borders strictly negative so Guard 1 never masks out causal signals
        z[:, :, :, :8, :] = -4.0
        z[:, :, :, -8:, :] = -4.0
        z[:, :, :, :, :8] = -4.0
        z[:, :, :, :, -8:] = -4.0
        occ = 1.5 + 0.5 * feat.mean(dim=(-3, -2, -1)).unsqueeze(-1)  # (B, T, 1)
        return {"mask_logits": z, "occ_logits": occ}


def test_b43_strict_causality_zero_future_leak_all_timesteps() -> None:
    torch.manual_seed(17)
    B, T, H, W = 2, 6, 128, 128
    cfg = EvalV3B43Config(
        crop_size_ultra=48,
        crop_size_tiny=64,
        crop_size_medium=80,
        max_crop_size=96,
        feather_px=4,
    )
    frames = torch.randn(B, T, 3, H, W)
    prompt = torch.zeros(B, 1, H, W)
    prompt[0, 0, 20:26, 20:26] = 1.0  # 36/16384 = 0.22%
    prompt[1, 0, 60:70, 60:70] = 1.0  # 100/16384 = 0.61%

    base_z = torch.full((B, T, 1, H, W), -5.0)
    base_o = torch.full((B, T, 1), 3.0)
    # Teleport Clip 0 at t=2 and t=4
    base_z[0, 1, 0, 20:26, 20:26] = 4.0
    base_z[0, 2, 0, 88:94, 88:94] = 4.0
    base_z[0, 3, 0, 88:94, 88:94] = 4.0
    base_z[0, 4, 0, 20:26, 90:96] = 4.0
    base_z[0, 5, 0, 20:26, 90:96] = 4.0
    base_z[1, 1:, 0, 60:70, 60:70] = 4.0

    frames_snap = frames.clone()
    base_z_snap = base_z.clone()
    base_o_snap = base_o.clone()

    model = _StrictlyCausalToyVOS()
    out_z0, out_o0, _, tubes0 = eval_roi_zoom_v3_b43(
        model, frames, prompt, base_z, base_o, lambda: torch.no_grad(), cfg=cfg, tta_hflip=True, return_debug=True
    )
    # Inputs must NEVER be mutated in-place
    assert torch.equal(frames, frames_snap)
    assert torch.equal(base_z, base_z_snap)
    assert torch.equal(base_o, base_o_snap)

    for t_pert in range(1, T):
        fr_p = frames.clone()
        bz_p = base_z.clone()
        bo_p = base_o.clone()
        # Violently perturb EVERY tensor at t >= t_pert!
        fr_p[:, t_pert:] = torch.randn_like(fr_p[:, t_pert:]) * 5.0
        bz_p[:, t_pert:] = -6.0
        bz_p[:, t_pert:, 0, 100:110, 10:20] = 8.0
        bo_p[:, t_pert:] = -5.0

        out_zp, out_op, _, tubesp = eval_roi_zoom_v3_b43(
            model, fr_p, prompt, bz_p, bo_p, lambda: torch.no_grad(), cfg=cfg, tta_hflip=True, return_debug=True
        )
        for tb_a, tb_b in zip(tubes0, tubesp):
            assert tb_a.boxes[:t_pert] == tb_b.boxes[:t_pert], f"Box causality leak at t_pert={t_pert}"
            assert tb_a.snapped[:t_pert] == tb_b.snapped[:t_pert]
        assert float((out_z0[:, :t_pert] - out_zp[:, :t_pert]).abs().max().item()) == 0.0
        assert out_o0 is not None and out_op is not None
        assert float((out_o0[:, :t_pert] - out_op[:, :t_pert]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Hardened 5-Gate `ROI-Guard-v3` (Guards 1..5) & Zero-Recompute Tube Cache
# ---------------------------------------------------------------------------


class _ScriptedGuardModel(nn.Module):
    """Returns controllable spatial logits per frame to exercise Guards 1..5 & tube caching."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.call_count = 0
        self.last_batch_t: tuple[int, int] | None = None
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self, frames: torch.Tensor, prompt_mask: torch.Tensor, *, return_aux: bool = False
    ) -> dict[str, torch.Tensor]:
        self.call_count += 1
        B, T, _, H, W = frames.shape
        self.last_batch_t = (B, T)
        is_flipped = frames[:, 0, 0, 0, 0] > frames[:, 0, 0, 0, -1]
        z = torch.full((B, T, 1, H, W), -5.0, dtype=torch.float32, device=frames.device)
        occ = torch.full((B, T, 1), 3.0, dtype=torch.float32, device=frames.device)
        for b in range(B):
            if self.mode == "guard1_border":
                # Saturate top crop border (H-Flip symmetric x=44:84, >35% on interior edge)
                z[b, :, 0, 0:4, 44:84] = 5.0
            elif self.mode == "guard3_empty":
                # Predict completely empty mask while Pass-1 is confident visible
                z[b, :, 0] = -5.0
            elif self.mode == "guard4_disagree":
                # Orig & H-Flip predict disjoint interior boxes (IoU = 0.0 < 0.20) with bg=-2/+5
                # so fused logits stay >0 (clearing Guard 3) and directly exercise Guard 4 damping!
                z[b] = -2.0
                if bool(is_flipped[b].item()):
                    z[b, :, 0, 32:48, 32:48] = 5.0
                else:
                    z[b, :, 0, 64:80, 64:80] = 5.0
            elif self.mode == "guard5_edge_distractor":
                # H-Flip-invariant blob inside outer 15% top ring (away from 2px border so Guard 1 passes,
                # but OUTSIDE the central 70% [19:109] -> Guard 5 MUST reject!)
                z[b, :, 0, 6:14, 56:72] = 5.0
            elif self.mode == "guard5_centered_hit":
                # Predict clean centered blob inside central 70% -> Guard 5 MUST accept!
                z[b, :, 0, 56:72, 56:72] = 5.0
            elif self.mode == "guard5_image_edge_target":
                # Genuine H-Flip-consistent target near left image edge (x=10 inside clamped box [0..48],
                # mapped to x~20 inside 128x128 upsampled crop -> inside snap-centered 70% window!)
                if bool(is_flipped[b].item()):
                    z[b, :, 0, 56:72, W - 28 : W - 16] = 5.0
                else:
                    z[b, :, 0, 56:72, 16:28] = 5.0
        return {"mask_logits": z, "occ_logits": occ}


def test_b43_five_gate_roi_guard_v3_and_zero_recompute_cache() -> None:
    B, T, H, W = 1, 4, 128, 128
    cfg = EvalV3B43Config(
        crop_size_ultra=48,
        crop_size_tiny=64,
        crop_size_medium=80,
        max_crop_size=96,
        feather_px=4,
    )
    frames = torch.zeros((B, T, 3, H, W), dtype=torch.float32)
    frames[:, :, 0] = torch.linspace(-1.0, 1.0, W).view(1, 1, 1, W)  # Crop-invariant H-Flip ramp!
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    prompt[0, 0, 60:64, 60:64] = 1.0  # Ultra-tiny 16/16384 = 0.098% -> base_s=48

    base_z = torch.full((B, T, 1, H, W), -3.0, dtype=torch.float32)
    base_z[0, 1:, 0, 60:64, 60:64] = 3.0
    base_o = torch.full((B, T, 1), 3.0, dtype=torch.float32)

    # Guard 1: interior border saturation rejected cleanly
    z_g1, _, st_g1 = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard1_border"), frames, prompt, base_z, base_o, lambda: torch.no_grad(), cfg=cfg
    )
    assert st_g1["guard1_rejects"] == T - 1 and st_g1["pasted_frames"] == 0
    assert torch.equal(z_g1, base_z)

    # Guard 2: Pass-1 confidently tracks large blob OUTSIDE static box (occluded/no snap) -> rejected
    base_z_g2 = torch.full((B, T, 1, H, W), -3.0, dtype=torch.float32)
    base_z_g2[0, 1:, 0, 0:10, 0:10] = 4.0  # 100 px outside [38..86] box!
    base_o_g2 = torch.full((B, T, 1), -2.0, dtype=torch.float32)  # occ < 0.35 -> no snap to (5,5)
    z_g2, _, st_g2 = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard5_centered_hit"),
        frames,
        prompt,
        base_z_g2,
        base_o_g2,
        lambda: torch.no_grad(),
        cfg=cfg,
    )
    assert st_g2["guard2_rejects"] == T - 1 and st_g2["pasted_frames"] == 0
    assert torch.equal(z_g2, base_z_g2)

    # Guard 3: false-occlusion rejection (Pass-1 confident visible inside box, ROI predicts empty)
    z_g3, _, st_g3 = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard3_empty"), frames, prompt, base_z, base_o, lambda: torch.no_grad(), cfg=cfg
    )
    assert st_g3["guard3_rejects"] == T - 1 and st_g3["pasted_frames"] == 0
    assert torch.equal(z_g3, base_z)

    # Guard 4: H-Flip disagreeing views halve blend alpha (`0.5x`)!
    cfg_nog4 = EvalV3B43Config(**{**cfg.__dict__, "enable_roi_guard4": False})
    z_g4_on, _, st_g4_on = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard4_disagree"), frames, prompt, base_z, base_o, lambda: torch.no_grad(), cfg=cfg
    )
    z_g4_off, _, st_g4_off = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard4_disagree"), frames, prompt, base_z, base_o, lambda: torch.no_grad(), cfg=cfg_nog4
    )
    assert st_g4_on["guard4_damped_frames"] == T - 1
    assert st_g4_off["guard4_damped_frames"] == 0
    # Verify exact 0.5x delta damping relative to base_z!
    d_on = (z_g4_on[:, 1:] - base_z[:, 1:]).abs().max().item()
    d_off = (z_g4_off[:, 1:] - base_z[:, 1:]).abs().max().item()
    assert d_on == pytest.approx(0.5 * d_off, rel=1e-5)

    # Guard 5: snapped frame with outer-ring distractor REJECTED vs centered prediction ACCEPTED!
    base_z_snap = torch.full((B, T, 1, H, W), -3.0, dtype=torch.float32)
    base_z_snap[0, 1, 0, 92:98, 92:98] = 4.0  # Snap from (62,62) -> (95,95) (dist=33 > 0.25*48=12!)
    base_z_snap[0, 2:, 0, 92:98, 92:98] = 4.0
    z_g5_rej, _, st_g5_rej = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard5_edge_distractor"),
        frames,
        prompt,
        base_z_snap,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
    )
    # Frame t=1 snapped and had edge distractor -> rejected by Guard 5!
    assert st_g5_rej["snapped_frames"] == 1
    assert st_g5_rej["guard5_rejects"] == 1
    assert torch.equal(z_g5_rej[:, 1], base_z_snap[:, 1])

    z_g5_acc, _, st_g5_acc = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard5_centered_hit"),
        frames,
        prompt,
        base_z_snap,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
    )
    assert st_g5_acc["snapped_frames"] == 1
    assert st_g5_acc["guard5_rejects"] == 0
    assert st_g5_acc["pasted_frames"] == T - 1
    assert not torch.equal(z_g5_acc[:, 1], base_z_snap[:, 1])

    # Guard 5 border-clamped genuine image-edge target at x=8 -> ACCEPTED (no false edge reject!)
    base_z_edge = torch.full((B, T, 1, H, W), -3.0, dtype=torch.float32)
    base_z_edge[0, 1:, 0, 60:66, 6:12] = 4.0  # Snaps to x0=0..48 (box center x=24, true center x=8.5!)
    _, _, st_g5_edge = eval_roi_zoom_v3_b43(
        _ScriptedGuardModel("guard5_image_edge_target"),
        frames,
        prompt,
        base_z_edge,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
    )
    assert st_g5_edge["snapped_frames"] == 1
    assert st_g5_edge["guard5_rejects"] == 0
    assert st_g5_edge["pasted_frames"] == T - 1

    # Zero-Recompute Cache Sharing + 1-Pass Tube Forward Count Check
    m_cache = _ScriptedGuardModel("guard5_centered_hit")
    orig_cache: dict[Any, Any] = {}
    tta_cache: dict[Any, Any] = {}
    # 1. Non-TTA pass populates orig_cache (1 call, T frames)
    _, _, st_c0 = eval_roi_zoom_v3_b43(
        m_cache,
        frames,
        prompt,
        base_z_snap,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
        tta_hflip=False,
        orig_tube_cache=orig_cache,
    )
    assert m_cache.call_count == 1
    assert st_c0["tube_frame_forwards"] == T  # 1-pass T frames (vs 2-chunk T+1 frames!)
    assert len(orig_cache) == 1

    # 2. TTA pass reuses orig_cache -> runs ONLY flipped view (1 call, T frames instead of 2T!)
    z_cached, o_cached, st_c1 = eval_roi_zoom_v3_b43(
        m_cache,
        frames,
        prompt,
        base_z_snap,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
        tta_hflip=True,
        orig_tube_cache=orig_cache,
        tta_tube_cache=tta_cache,
    )
    assert m_cache.call_count == 2
    assert st_c1["orig_tube_cache_hits"] == 1
    assert st_c1["tube_frame_forwards"] == T

    # Verify exact 0.0 parity vs fresh TTA with empty caches!
    m_fresh = _ScriptedGuardModel("guard5_centered_hit")
    z_fresh, o_fresh, st_cf = eval_roi_zoom_v3_b43(
        m_fresh, frames, prompt, base_z_snap, base_o, lambda: torch.no_grad(), cfg=cfg, tta_hflip=True
    )
    assert st_cf["tube_frame_forwards"] == 2 * T
    assert float((z_cached - z_fresh).abs().max().item()) == 0.0
    assert o_cached is not None and o_fresh is not None
    assert float((o_cached - o_fresh).abs().max().item()) == 0.0

    # 3. Second TTA pass hits tta_cache -> 0 forward calls!
    calls_before = m_cache.call_count
    z_hit2, _, st_c2 = eval_roi_zoom_v3_b43(
        m_cache,
        frames,
        prompt,
        base_z_snap,
        base_o,
        lambda: torch.no_grad(),
        cfg=cfg,
        tta_hflip=True,
        orig_tube_cache=orig_cache,
        tta_tube_cache=tta_cache,
    )
    assert m_cache.call_count == calls_before
    assert st_c2["tta_tube_cache_hits"] == 1
    assert float((z_hit2 - z_fresh).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. End-to-End CPU Production & Comparator Evaluator Test
# ---------------------------------------------------------------------------


def test_eval_v3_b43_production_and_comparator_cpu() -> None:
    from second_opt.vos.data import VOSBatch

    torch.manual_seed(23)
    B, T, H, W = 4, 6, 128, 128
    frames = torch.randn(B, T, 3, H, W)
    targets = torch.zeros(B, T, 1, H, W)
    targets[0, :, 0, 58:62, 58:62] = 1.0  # <0.2%
    targets[1, :, 0, 56:64, 56:64] = 1.0  # 0.2-0.5%
    targets[2, :, 0, 54:65, 54:65] = 1.0  # 0.5-1.0%
    targets[3, :, 0, 40:80, 40:80] = 1.0  # >1.0%
    prompt = targets[:, 0]
    valid = torch.ones((B, T), dtype=torch.bool)
    present = torch.ones((B, T), dtype=torch.bool)
    weights = torch.ones((B,), dtype=torch.float32)
    ds_ids = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    batch = VOSBatch(
        frames=frames,
        prompt_mask=prompt,
        target_masks=targets,
        valid_frame_mask=valid,
        present_mask=present,
        ignore_pixel_mask=None,
        sample_weights=weights,
        dataset_ids=ds_ids,
        is_pad=None,
    )

    cfg = EvalV3B43Config(
        crop_size_ultra=48,
        crop_size_tiny=64,
        crop_size_medium=80,
        max_crop_size=96,
        feather_px=4,
    )
    model = _StrictlyCausalToyVOS()
    ds_names = ["davis2017", "lvos_v2", "sav"]

    prod = evaluate_eval_v3_b43_production_batches(
        model, [batch], ds_names, device="cpu", amp_dtype=None, use_ms640=True, cfg=cfg
    )
    comp = evaluate_eval_v3_b43_comparator_batches(
        model, [batch], ds_names, device="cpu", amp_dtype=None, run_ms640=True, run_ablations=True, cfg=cfg
    )

    assert prod["n_clips"] == 4 and comp["n_clips"] == 4
    assert prod["eval_recompiles"] == 0 and prod["cache_delta"] == 0
    assert comp["eval_recompiles"] == 0 and comp["cache_delta"] == 0
    assert prod["b43_stats"]["active_clips"] == 3  # Clips 0, 1, 2 (<1.0%); Clip 3 excluded!
    assert comp["stats"]["b43_512"]["active_clips"] == 3
    # Production MS640 + B4.3 + B4.2 MUST match Comparator MS640 + B4.3 + B4.2 bit-for-bit!
    assert prod["eval_v3_b43_hmm_v2_jf"] == pytest.approx(
        comp["heads"]["eval_v3_ms640_b43_hmm_v2"]["jf"], abs=1e-6
    )
    for k in (
        "legacy_raw",
        "legacy_composed_s2l_rz_hmm_bayes",
        "eval_v2_tta_full_hmm_bayes",
        "eval_v3_conf_rz2_hmm_v2",
        "eval_v3_conf_b43_hmm_v2",
        "eval_v3_conf_b43_a05_hmm_v2",
        "eval_v3_conf_b43_nog5_hmm_v2",
        "eval_v3_ms640_rz2_hmm_v2",
        "eval_v3_ms640_b43_hmm_v2",
        "eval_v3_ms640_b43_knee_hmm",
    ):
        assert k in comp["heads"], f"Missing comparator head {k}"


# ---------------------------------------------------------------------------
# 7. GB300 Real 400M Zero-Recompile & Zero-Cache-Delta Smoke Test (<45s)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GB300 CUDA GPU")
def test_eval_v3_b43_gb300_400m_zero_recompiles_and_post_eval_parity() -> None:
    from gb300_frontier_archs.gen9_frontier.arch_pillars import (
        patch_siren_640_coord_step,
        unpatch_siren_640_coord_step,
    )
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import dynamo_compile_count
    from second_opt.vos.models import build_vos_model

    val_pri = Path("/dev/shm/gb300_vos/manifests/val_videos_local.json")
    if not val_pri.is_file():
        pytest.skip("Local val_videos_local.json not staged in /dev/shm/gb300_vos")

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(42)
    model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        grad_checkpoint=False,
    ).to(dev)
    patch_siren_640_coord_step(model)
    apply_regional_compile(model, mode="default", dynamic=False)

    try:
        # Warm up compiled regions (2 steps so upstream `_FUSED_GN_CHECKED` lazy flag settles)
        fr_w = torch.randn((2, 8, 3, 512, 512), device=dev, dtype=torch.bfloat16)
        pm_w = torch.zeros((2, 1, 512, 512), device=dev, dtype=torch.bfloat16)
        pm_w[:, :, 250:260, 250:260] = 1.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(fr_w, pm_w, return_aux=False)
            _ = model(fr_w, pm_w, return_aux=False)
        torch.cuda.synchronize(dev)

        c_pre_eval = dynamo_compile_count()
        prod_res = evaluate_eval_v3_b43_manifest(
            model, val_pri, mode="production", device=dev, batch_size=8, max_batches=2, use_ms640=True
        )
        comp_res = evaluate_eval_v3_b43_manifest(
            model,
            val_pri,
            mode="comparator",
            device=dev,
            batch_size=8,
            max_batches=2,
            run_ms640=True,
            run_ablations=True,
        )
        assert prod_res["eval_recompiles"] == 0, f"Prod eval recompiled: {prod_res}"
        assert prod_res["cache_delta"] == 0, f"Prod eval cache leak: {prod_res}"
        assert comp_res["eval_recompiles"] == 0, f"Comp eval recompiled: {comp_res}"
        assert comp_res["cache_delta"] == 0, f"Comp eval cache leak: {comp_res}"
        assert dynamo_compile_count() == c_pre_eval
        assert prod_res["b43_stats"]["active_clips"] > 0

        # Post-eval compiled 512^2 forward MUST trigger ZERO post-eval re-tracing!
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_post = model(fr_w, pm_w, return_aux=False)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_post["mask_logits"]).all()
        assert dynamo_compile_count() == c_pre_eval, "Post-eval compiled 512^2 triggered re-tracing!"
    finally:
        unpatch_siren_640_coord_step(model)
