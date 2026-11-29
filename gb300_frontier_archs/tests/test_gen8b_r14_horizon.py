"""Verification suite for Track 2 Gen 8B (`#422`): R14 Scale-Jitter + H-Flip TTA + 6500st Horizon-Law WD.

Covers:
  1. Static hygiene across `r14_augment_and_tta.py` & `gen8b_r14_horizon_runner.py`.
  2. CLI single-arm `gpu_lock.sh` guardrails & alias resolution.
  3. All 6 mandatory unit tests from `b300_400m_scratch/docs/gen8b_r14_scale_jitter_and_tta_spec.md` §3:
       - `test_eval_tta_hflip_disabled_exact_parity`
       - `test_eval_tta_hflip_equivariance_and_probability_bounds`
       - `test_eval_tta_hflip_composed_s2l_rz_strict_causality`
       - `test_scale_jitter_zero_extra_rng_when_disabled`
       - `test_scale_jitter_causality_tiny_guard_and_bbox_clamp`
       - `test_scale_jitter_zoom_out_mean_pad_and_distractor_parity`
  4. `gen8b_6500st_horizon_law_spec.md` mathematical invariant & WSD cooldown checks.
  5. Zero-GPU comprehensive dry-run audit across all 3 Gen 8B arms + strict JSON round-trip.
  6. Fast GB300 GPU smoke on `g8b_arm3_r14_horizon6500_wd` (`S14 Q1` + `R14` + `6500st` WD + bit-exact
     Legacy Composed parity vs upstream `evaluate_vos_validation` + `TTA-HFlip` `base` & `full`).
"""

from __future__ import annotations

import ast
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.vos.data import VOSBatch, gpu_vos_augment as upstream_gpu_vos_augment
from second_opt.vos.train_vos import _eval_roi_zoom_batch

from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import (
    G8B_ARM1_CTRL,
    G8B_ARM2_R14_SJ,
    G8B_ARM3_R14_H6500,
    main as runner_main,
    resolve_gen8b_arm_name,
    run_gen8b_dry_run_audit,
    run_gen8b_gpu_smoke,
)
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import (
    HFlipTTAModelWrapper,
    combine_binary_hflip_tta,
    compute_custom_domain_aggregates,
    compute_horizon_law_shrinkage,
    compute_r14_scale_jitter_prob,
    compute_recommended_horizon_wds,
    evaluate_composed_and_tta_batches,
    gpu_vos_augment_r14,
)

FRONTIER_DIR = Path(__file__).resolve().parents[1] / "gen8a_frontier"
HELPER_PATH = FRONTIER_DIR / "r14_augment_and_tta.py"
RUNNER_PATH = FRONTIER_DIR / "gen8b_r14_horizon_runner.py"


class _FlipSymmetricCausalToyVOS(nn.Module):
    """Strictly causal, horizontally flip-equivariant toy VOS model for fast deterministic CPU TTA tests."""

    def __init__(self, *, asym_bias: float = 0.0) -> None:
        super().__init__()
        self.asym_bias = float(asym_bias)
        self.dummy = nn.Parameter(torch.zeros(1))
        self.forward_calls = 0

    def forward(
        self, frames: torch.Tensor, prompt: torch.Tensor, *, return_aux: bool = False
    ) -> dict[str, torch.Tensor]:
        self.forward_calls += 1
        B, T, _C, H, W = frames.shape
        # Strictly causal cumulative mean along time (frame t depends ONLY on 0..t!)
        lum = frames.mean(dim=2, keepdim=True)  # (B, T, 1, H, W)
        t_denom = torch.arange(1, T + 1, device=frames.device, dtype=frames.dtype).view(1, T, 1, 1, 1)
        causal_lum = lum.cumsum(dim=1) / t_denom
        p_exp = (prompt if prompt.ndim == 4 else prompt.unsqueeze(1)).unsqueeze(1).expand(B, T, 1, H, W)
        logits = 2.0 * (p_exp - 0.5) + 0.35 * causal_lum
        if self.asym_bias != 0.0:
            # Left-right asymmetric ramp breaks flip equivariance deliberately when testing TTA effect
            xs = torch.linspace(-1.0, 1.0, W, device=frames.device, dtype=frames.dtype).view(1, 1, 1, 1, W)
            logits = logits + self.asym_bias * xs
        occ = 1.5 + 0.1 * causal_lum.mean(dim=(-3, -2, -1)).unsqueeze(-1)  # (B, T, 1)
        return {"mask_logits": logits, "occ_logits": occ}


def _make_toy_val_batch(
    *, B: int = 2, T: int = 8, H: int = 64, W: int = 64, tiny_obj: bool = False, seed: int = 11
) -> VOSBatch:
    g = torch.Generator().manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), generator=g, dtype=torch.float32) * 0.25
    masks = torch.zeros((B, T, 1, H, W), dtype=torch.float32)
    if tiny_obj:
        # 4x4 = 16 px on 64x64 (~0.39% < 0.5% -> triggers ROI-Zoom-v2!)
        masks[:, :, :, 20:24, 24:28] = 1.0
    else:
        masks[:, :, :, 16:40, 16:40] = 1.0
    prompt = masks[:, 0].clone()
    valid = torch.ones((B, T), dtype=torch.bool)
    present = torch.ones((B, T), dtype=torch.bool)
    weights = torch.ones((B,), dtype=torch.float32)
    ds_ids = torch.arange(B, dtype=torch.int64) % 2
    return VOSBatch(
        frames=frames,
        prompt_mask=prompt,
        target_masks=masks,
        valid_frame_mask=valid,
        present_mask=present,
        ignore_pixel_mask=None,
        sample_weights=weights,
        dataset_ids=ds_ids,
        is_pad=None,
        distractor_mask=None,
    )


def test_gen8b_static_hygiene() -> None:
    """Verify zero forbidden patterns, zero trunk/Yaad CUDAGraphs, and zero /home checkpoint writes."""
    forbidden_syms = {
        "patch_trunk_cudagraph",
        "patch_corryaad_cudagraph",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "patch_rmsnorm2d_stem_decoder",
    }
    for path in (HELPER_PATH, RUNNER_PATH):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert ".amax(" not in src, f"Forbidden .amax( in {path.name}"
        assert "QuACK" not in src, f"Forbidden QuACK in {path.name}"
        assert "/home/catid/second" not in src, f"Forbidden /home/catid/second in {path.name}"
        assert "torch.save" not in src, f"Forbidden torch.save in {path.name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name not in forbidden_syms, f"Forbidden import {alias.name} in {path.name}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_syms, f"Forbidden symbol {node.id} in {path.name}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_syms, f"Forbidden attr {node.attr} in {path.name}"


def test_gen8b_cli_guards() -> None:
    """Verify alias resolution and strictly 1-arm-per-gpu_lock.sh enforcement for smoke & full runs."""
    assert resolve_gen8b_arm_name("ctrl") == G8B_ARM1_CTRL
    assert resolve_gen8b_arm_name("arm1") == G8B_ARM1_CTRL
    assert resolve_gen8b_arm_name("r14_sj") == G8B_ARM2_R14_SJ
    assert resolve_gen8b_arm_name("arm2") == G8B_ARM2_R14_SJ
    assert resolve_gen8b_arm_name("r14_h6500") == G8B_ARM3_R14_H6500
    assert resolve_gen8b_arm_name("arm3") == G8B_ARM3_R14_H6500
    with pytest.raises(ValueError, match="Unknown Gen 8B arm"):
        resolve_gen8b_arm_name("unknown_arm")
    with pytest.raises(ValueError, match="Strictly 1 arm per gpu_lock.sh"):
        runner_main(["--arm", "all", "--smoke"])
    with pytest.raises(ValueError, match="Strictly 1 arm per gpu_lock.sh"):
        runner_main(["--arm", "all", "--budget-s", "180"])


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #1: eval_tta_hflip disabled exact parity
# ---------------------------------------------------------------------------


def test_eval_tta_hflip_disabled_exact_parity() -> None:
    """§3 Test #1: `eval_tta_hflip=False` executes 0 extra forwards & omits TTA keys with exact baseline parity."""
    batch = _make_toy_val_batch(B=2, T=8, H=64, W=64, tiny_obj=False)
    m_off = _FlipSymmetricCausalToyVOS(asym_bias=0.6)
    res_off = evaluate_composed_and_tta_batches(
        m_off,
        [batch],
        dataset_names=["ds0", "ds1"],
        device=torch.device("cpu"),
        amp_dtype=None,
        eval_tta_hflip=False,
        eval_tta_mode="none",
        composed_s2l_min_area=16.0,
    )
    calls_off = m_off.forward_calls
    assert res_off["eval_tta_hflip"] is False
    assert "tta_hflip_jf" not in res_off
    assert "tta_heads" not in res_off

    # Compare against TTA enabled: legacy keys & val_loss MUST be bit-exact 0.0 diff!
    m_on = _FlipSymmetricCausalToyVOS(asym_bias=0.6)
    res_on = evaluate_composed_and_tta_batches(
        m_on,
        [batch],
        dataset_names=["ds0", "ds1"],
        device=torch.device("cpu"),
        amp_dtype=None,
        eval_tta_hflip=True,
        eval_tta_mode="both",
        composed_s2l_min_area=16.0,
    )
    assert m_on.forward_calls > calls_off
    assert res_on["val_loss"] == res_off["val_loss"]
    assert res_on["raw_jf"] == res_off["raw_jf"]
    assert res_on["hmm_bayes_jf"] == res_off["hmm_bayes_jf"]
    assert res_on["composed_s2l_rz_jf"] == res_off["composed_s2l_rz_jf"]
    assert res_on["composed_s2l_rz_hmm_bayes_jf"] == res_off["composed_s2l_rz_hmm_bayes_jf"]
    assert "tta_hflip_jf" in res_on
    assert "tta_hflip_base_composed_s2l_rz_hmm_bayes_jf" in res_on
    assert "tta_hflip_composed_s2l_rz_hmm_bayes_jf" in res_on


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #2: equivariance & probability-space outlier bounds
# ---------------------------------------------------------------------------


def test_eval_tta_hflip_equivariance_and_probability_bounds() -> None:
    """§3 Test #2: Flip-symmetric model -> z_tta==z_orig (<1e-5); outlier (+4,-6) matches prob-mean log-odds!"""
    # 1. Probability-space outlier bound check (`z1=+4.0, z2=-6.0`)
    z1 = torch.tensor([[[[[4.0]]]]], dtype=torch.float32)
    z2 = torch.tensor([[[[[-6.0]]]]], dtype=torch.float32)
    z_tta = combine_binary_hflip_tta(z1, z2, spatial_unflip=True)
    expected_p = 0.5 * (torch.sigmoid(z1) + torch.sigmoid(z2))
    torch.testing.assert_close(torch.sigmoid(z_tta), expected_p, rtol=1e-6, atol=1e-6)
    # Naive logit average would be -1.0 (p=0.269); probability-mean yields p ~ 0.492 (z ~ -0.03)!
    assert float(z_tta.item()) > -0.10

    # 2. Exact flip-equivariance on symmetric toy model
    batch = _make_toy_val_batch(B=2, T=8, H=64, W=64, tiny_obj=False)
    sym_model = _FlipSymmetricCausalToyVOS(asym_bias=0.0)
    wrap = HFlipTTAModelWrapper(sym_model)
    with torch.inference_mode():
        o_orig = sym_model(batch.frames, batch.prompt_mask)
        o_tta = wrap(batch.frames, batch.prompt_mask)
    torch.testing.assert_close(o_tta["mask_logits"], o_orig["mask_logits"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_tta["occ_logits"], o_orig["occ_logits"], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #3: Composed S2L+RZ+TTA strict causality & c1_cache isolation
# ---------------------------------------------------------------------------


def test_eval_tta_hflip_composed_s2l_rz_strict_causality() -> None:
    """§3 Test #3: Perturbing frames[:, 4:] leaves Chunk-1 outputs & Chunk-2 crop boxes bit-identical (`base` & `full`)."""
    b1 = _make_toy_val_batch(B=2, T=8, H=64, W=64, tiny_obj=True, seed=21)
    b2_frames = b1.frames.clone()
    b2_frames[:, 4:] += 5.0  # Massive future perturbation on frames t >= 4!

    model = _FlipSymmetricCausalToyVOS(asym_bias=0.4)
    wrap = HFlipTTAModelWrapper(model)

    for eval_step_mod in (model, wrap):
        with torch.inference_mode():
            base1 = wrap(b1.frames, b1.prompt_mask)
            base2 = wrap(b2_frames, b1.prompt_mask)
        # Verify Pass-1 TTA itself is strictly causal on t <= 3
        torch.testing.assert_close(base1["mask_logits"][:, :4], base2["mask_logits"][:, :4], rtol=0.0, atol=0.0)

        cache1: dict[Any, Any] = {}
        cache2: dict[Any, Any] = {}
        out1, _occ1, dbg1 = _eval_roi_zoom_batch(
            eval_step_mod,
            b1.frames,
            b1.prompt_mask,
            base1["mask_logits"],
            base1["occ_logits"],
            nullcontext,
            mode="causal_chunked",
            area_thresh=0.01,
            ultra_area_thresh=0.002,
            return_occ=True,
            return_debug=True,
            use_v2_tiers=True,
            use_v2_chunk2_anchor=True,
            c1_cache=cache1,
        )
        out2, _occ2, dbg2 = _eval_roi_zoom_batch(
            eval_step_mod,
            b2_frames,
            b1.prompt_mask,
            base2["mask_logits"],
            base2["occ_logits"],
            nullcontext,
            mode="causal_chunked",
            area_thresh=0.01,
            ultra_area_thresh=0.002,
            return_occ=True,
            return_debug=True,
            use_v2_tiers=True,
            use_v2_chunk2_anchor=True,
            c1_cache=cache2,
        )
        # Chunk-1 outputs (t <= 3) and Chunk-2 crop boxes MUST be bit-exact invariant to frames[:, 4:]!
        torch.testing.assert_close(out1[:, :4], out2[:, :4], rtol=0.0, atol=0.0)
        assert dbg1["chunk1_boxes"] == dbg2["chunk1_boxes"] and len(dbg1["chunk1_boxes"]) == 2
        assert dbg1["chunk2_boxes"] == dbg2["chunk2_boxes"] and len(dbg1["chunk2_boxes"]) == 2
        assert dbg1["c2_anchor_t"] == dbg2["c2_anchor_t"]


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #4: scale_jitter_prob=0.0 zero extra RNG / bit-exact parity
# ---------------------------------------------------------------------------


def test_scale_jitter_zero_extra_rng_when_disabled() -> None:
    """§3 Test #4: `scale_jitter_prob=0.0, zoom_out_mean_pad=False` is 0.0 ULP bit-identical to upstream `gpu_vos_augment`."""
    B, T, H, W = 2, 4, 64, 64
    rgb_u8 = torch.randint(0, 256, (B, T, H, W, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    masks = torch.zeros((B, T, H, W), dtype=torch.float32)
    masks[:, :, 16:40, 16:40] = 1.0
    valid = torch.ones((B, T), dtype=torch.bool)
    ignore = torch.zeros((B, T, H, W), dtype=torch.bool)
    ignore[:, :, 0:4, 0:4] = True
    dist = torch.zeros((B, T, H, W), dtype=torch.bool)
    dist[:, :, 44:56, 44:56] = True

    kw: dict[str, Any] = dict(
        training=True,
        dtype=torch.float32,
        hflip_prob=0.5,
        affine_prob=0.75,
        tiny_zoom_prob=0.20,
        tiny_zoom_in_prob=0.20,
        aniso_ar_prob=0.15,
        copy_paste_prob=0.35,
        occ_aug_prob=0.20,
        occ_aug_v2=True,
        color_jitter_prob=0.75,
        distractor_bool=dist,
        return_distractor=True,
    )
    g1 = torch.Generator().manual_seed(999)
    g2 = torch.Generator().manual_seed(999)
    ref = upstream_gpu_vos_augment(rgb_u8, masks, valid, ignore, generator=g1, **kw)
    got = gpu_vos_augment_r14(
        rgb_u8, masks, valid, ignore, generator=g2, scale_jitter_prob=0.0, zoom_out_mean_pad=False, **kw
    )
    for t_ref, t_got in zip(ref, got):
        torch.testing.assert_close(t_got, t_ref, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #5: causality, tiny-object zoom-out guard, & corner bbox clamp
# ---------------------------------------------------------------------------


def test_scale_jitter_causality_tiny_guard_and_bbox_clamp() -> None:
    """§3 Test #5: Strict t=0 causality; tiny <256px never shrinks (0/25); corner 64x64 retains 100% bbox."""
    # 1. Strict t=0 causality: perturbing masks[:, 1:] leaves frames & masks[:, 0] bit-identical
    B, T, H, W = 2, 4, 128, 128
    rgb = torch.randint(0, 256, (B, T, H, W, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))
    m_a = torch.zeros((B, T, H, W), dtype=torch.float32)
    m_a[:, :, 20:52, 20:52] = 1.0
    m_b = m_a.clone()
    m_b[:, 1:, 60:110, 60:110] = 1.0  # Future-frame mask completely altered
    valid = torch.ones((B, T), dtype=torch.bool)

    common_kw: dict[str, Any] = dict(
        training=True,
        dtype=torch.float32,
        hflip_prob=0.5,
        affine_prob=0.0,
        tiny_zoom_prob=0.0,
        tiny_zoom_in_prob=0.0,
        scale_jitter_prob=1.0,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=True,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        anchor_swap_prob=0.0,
        temporal_stride_prob=0.0,
        copy_paste_prob=0.0,
        occ_aug_prob=0.0,
    )
    fr_a, mk_a, _, _ = gpu_vos_augment_r14(rgb, m_a, valid, generator=torch.Generator().manual_seed(123), **common_kw)
    fr_b, mk_b, _, _ = gpu_vos_augment_r14(rgb, m_b, valid, generator=torch.Generator().manual_seed(123), **common_kw)
    torch.testing.assert_close(fr_a, fr_b, rtol=0.0, atol=0.0)
    torch.testing.assert_close(mk_a[:, 0], mk_b[:, 0], rtol=0.0, atol=0.0)

    # 2. Tiny object (10x10 = 100 px < 256 px on 512^2) with range=(0.70, 0.85) NEVER shrinks below 1.0x (0/25 drops!)
    rgb512 = torch.full((1, 2, 512, 512, 3), 128, dtype=torch.uint8)
    m_tiny = torch.zeros((1, 2, 512, 512), dtype=torch.float32)
    m_tiny[:, :, 250:260, 250:260] = 1.0  # exact 100 px
    v1 = torch.ones((1, 2), dtype=torch.bool)
    drops = 0
    for s in range(25):
        _, mk_t, _, _ = gpu_vos_augment_r14(
            rgb512,
            m_tiny,
            v1,
            generator=torch.Generator().manual_seed(1000 + s),
            **{**common_kw, "scale_jitter_range": (0.70, 0.85)},
        )
        area_out = float(mk_t[0, 0].sum().item())
        if area_out < 99.0:  # >= 1.0x scale guarantees >= 100 px!
            drops += 1
    assert drops == 0, f"Tiny object shrunk in {drops}/25 trials!"

    # 3. Corner 64x64 object at (20, 20) on 512^2 with range=(1.40, 1.65) preserves 100% of bbox inside crop (25/25!)
    m_corner = torch.zeros((1, 2, 512, 512), dtype=torch.float32)
    m_corner[:, :, 20:84, 20:84] = 1.0  # 64x64 = 4096 px at top-left corner
    for s in range(25):
        _, mk_c, _, _ = gpu_vos_augment_r14(
            rgb512,
            m_corner,
            v1,
            generator=torch.Generator().manual_seed(2000 + s),
            **{**common_kw, "scale_jitter_range": (1.40, 1.65)},
        )
        # Zooming in by s in [1.40, 1.65] scales 64x64 -> [89.6..105.6]^2 >= 7900 px if 100% of bbox stays inside crop!
        area_c = float(mk_c[0, 0].sum().item())
        assert area_c >= 7500.0, f"Corner bbox clipped at trial {s}: area_c={area_c} (< 7500)"


# ---------------------------------------------------------------------------
# Spec §3 Mandatory Unit Test #6: zoom-out ImageNet-mean padding & zero ghost reflections
# ---------------------------------------------------------------------------


def test_scale_jitter_zoom_out_mean_pad_and_distractor_parity() -> None:
    """§3 Test #6: scale=0.70 with edge target & edge distractor fills OOB with exact IMAGENET_MEAN (0.0 norm), masks=0, dist=0."""
    B, T, H, W = 1, 2, 128, 128
    # Bright white frame (255 -> post-norm > +2.2 on all 3 channels; impossible to confuse with IMAGENET_MEAN -> 0.0!)
    rgb = torch.full((B, T, H, W, 3), 255, dtype=torch.uint8)
    masks = torch.zeros((B, T, H, W), dtype=torch.float32)
    # Edge-touching target (area > 3% so not tiny_t0!) & edge-touching sibling distractor
    masks[:, :, 0:32, 0:32] = 1.0
    dist = torch.zeros((B, T, H, W), dtype=torch.bool)
    dist[:, :, 96:128, 96:128] = True
    ign = torch.zeros((B, T, H, W), dtype=torch.bool)
    valid = torch.ones((B, T), dtype=torch.bool)

    fr_out, mk_out, _, ign_out, dist_out = gpu_vos_augment_r14(
        rgb,
        masks,
        valid,
        ign,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        tiny_zoom_prob=0.0,
        tiny_zoom_in_prob=0.0,
        scale_jitter_prob=1.0,
        scale_jitter_range=(0.70, 0.70),
        zoom_out_mean_pad=True,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        anchor_swap_prob=0.0,
        temporal_stride_prob=0.0,
        copy_paste_prob=0.0,
        occ_aug_prob=0.0,
        generator=torch.Generator().manual_seed(77),
        distractor_bool=dist,
        return_distractor=True,
    )
    assert ign_out is not None and dist_out is not None
    # At scale=0.70, OOB border pixels exist and are marked True in ign_out!
    oob = ign_out[0, 0, 0]
    assert int(oob.sum().item()) > 1000, "Expected substantial OOB border region at scale=0.70"
    # Every OOB pixel MUST be exact 0.0 (post ImageNet-mean normalization -> zero reflected white border!)
    oob_rgb = fr_out[0, :, :, oob]  # (T, 3, N_oob)
    assert float(oob_rgb.abs().max().item()) < 1e-5, f"OOB border not IMAGENET_MEAN! max={oob_rgb.abs().max().item()}"
    assert float(mk_out[0, :, 0, oob].abs().max().item()) == 0.0
    assert bool(dist_out[0, :, 0, oob].any().item()) is False


# ---------------------------------------------------------------------------
# Horizon-Law Spec Math, M24/M23 Aggregates, & Zero-GPU Dry-Run Audit
# ---------------------------------------------------------------------------


def test_gen8b_6500st_horizon_law_invariants() -> None:
    """Verify exact `gen8b_6500st_horizon_law_spec.md` §1-2 integrals, inverse-T WDs, & M24/M23 aggregates."""
    # Table §2 row `g8b_1` (6050st: wd=.0052, mwd=.019, cwd=.0130, ewd=.026, alr=1.10m -> Lambda 0.358/0.046/0.030)
    lam_6050 = compute_horizon_law_shrinkage(
        6050, lr=0.030, mlp_lr=1.05e-3, aux_conv_lr=1.0e-3, aux_lr=1.10e-3,
        attn_wd=0.0052, mlp_wd=0.019, aux_conv_wd=0.0130, embed_wd=0.026,
    )
    assert abs(lam_6050["Lambda_OKLS"] - 0.358) < 0.003
    assert abs(lam_6050["Lambda_MLP"] - 0.046) < 0.002
    assert abs(lam_6050["Lambda_Conv"] - 0.030) < 0.001

    # Table §2 row `6500st` (wd=.0048, mwd=.017, cwd=.0122, ewd=.027 -> Lambda 0.355/0.044/0.030)
    lam_6500 = compute_horizon_law_shrinkage(
        6500, lr=0.030, mlp_lr=1.05e-3, aux_conv_lr=1.0e-3, aux_lr=1.10e-3,
        attn_wd=0.0048, mlp_wd=0.017, aux_conv_wd=0.0122, embed_wd=0.027,
    )
    assert abs(lam_6500["Lambda_OKLS"] - 0.355) < 0.002
    assert abs(lam_6500["Lambda_MLP"] - 0.044) < 0.002
    assert abs(lam_6500["Lambda_Conv"] - 0.030) < 0.001

    rec_6500 = compute_recommended_horizon_wds(6500)
    assert abs(rec_6500["attn_wd"] - 0.0048) < 0.0002
    assert abs(rec_6500["mlp_wd"] - 0.0174) < 0.0003
    assert abs(rec_6500["aux_conv_wd"] - 0.01215) < 0.0002

    # WSD cooldown `scale_jitter_prob`: flat 0.25 up to 75%, linearly decays to 0.0 at 100%
    assert compute_r14_scale_jitter_prob(0.0, 0.25) == pytest.approx(0.25)
    assert compute_r14_scale_jitter_prob(0.75, 0.25) == pytest.approx(0.25)
    assert compute_r14_scale_jitter_prob(0.875, 0.25) == pytest.approx(0.125)
    assert compute_r14_scale_jitter_prob(1.0, 0.25) == pytest.approx(0.0)

    # M24 vs M23 custom aggregates
    fake_per_ds = {
        "davis": {"JF": 0.80, "clips": 30},
        "mosev2": {"JF": 0.60, "clips": 50},
        "ua_detrac": {"JF": 0.20, "clips": 1},
        "aot": {"JF": 0.10, "clips": 1},
        "fred": {"JF": 0.90, "clips": 1},
    }
    agg = compute_custom_domain_aggregates(fake_per_ds)
    assert agg["macro_jf"] == pytest.approx((0.80 + 0.60 + 0.20 + 0.10 + 0.90) / 5.0)
    assert agg["m24_no_aot_fred_jf"] == pytest.approx((0.80 + 0.60 + 0.20) / 3.0)
    assert agg["m23_multiclip_jf"] == pytest.approx((0.80 + 0.60) / 2.0)


def test_gen8b_dry_run_audit_cpu() -> None:
    """Zero-GPU audit across all 3 Gen 8B arms confirming strict 1-variable isolation, S14 Q1, & JSON round-trip."""
    rep = run_gen8b_dry_run_audit("all")
    roundtrip = json.loads(json.dumps(rep))
    assert roundtrip["zero_leakage"] is True
    assert int(roundtrip["train_clips"]) > 0
    assert set(roundtrip["arms"].keys()) == {G8B_ARM1_CTRL, G8B_ARM2_R14_SJ, G8B_ARM3_R14_H6500}

    for arm_name in (G8B_ARM1_CTRL, G8B_ARM2_R14_SJ, G8B_ARM3_R14_H6500):
        a = roundtrip["arms"][arm_name]
        assert a["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
        assert int(a["compliance"]["n_tier1_matrices"]) == 48
        assert float(a["compliance"]["zero1_8gpu_imbalance"]) == 1.0
        s14 = a["s14_info"]
        assert int(s14["fp8_info"]["converted"]) == 48
        assert int(s14["wave6_nvfp4_mlp_count"]) == 7
        assert s14["q1_active_block_indices"] == [1, 2, 3, 4, 5, 6]
        assert int(s14["trunk_cudagraph_wrappers"]) == 0

    # Strict 1-variable delta checks across Star-DAG
    a1, a2, a3 = roundtrip["arms"][G8B_ARM1_CTRL], roundtrip["arms"][G8B_ARM2_R14_SJ], roundtrip["arms"][G8B_ARM3_R14_H6500]
    assert a1["r14_config"]["scale_jitter_prob"] == 0.0 and a1["r14_config"]["zoom_out_mean_pad"] is False
    assert a2["r14_config"]["scale_jitter_prob"] == 0.25 and a2["r14_config"]["zoom_out_mean_pad"] is True
    assert a1["opt_hyperparams"] == a2["opt_hyperparams"]  # Pure 1-var R14!
    assert a3["r14_config"] == a2["r14_config"]  # Pure 1-var 6500st WD!
    assert a3["opt_hyperparams"]["attn_wd"] == pytest.approx(0.0052)
    assert a3["opt_hyperparams"]["mlp_wd"] == pytest.approx(0.019)
    assert a3["opt_hyperparams"]["aux_conv_wd"] == pytest.approx(0.0130)
    assert a3["opt_hyperparams"]["cadamw_max_lr"] == pytest.approx(0.00110)


# ---------------------------------------------------------------------------
# Fast GB300 GPU Smoke: S14 Q1 + R14 + 6500st WD + Bit-Exact Upstream Eval Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
def test_gen8b_gpu_smoke_s14_q1_r14_tta() -> None:
    """Fast GB300 smoke proving S14 Q1 + 6500st WD + 0 recompiles + 0 stride issues + bit-exact Composed/TTA parity."""
    res = run_gen8b_gpu_smoke(G8B_ARM3_R14_H6500, device="cuda")
    assert json.loads(json.dumps(res))["arm"] == G8B_ARM3_R14_H6500
    assert res["all_finite"] is True
    assert int(res["trunk_cudagraph_wrappers"]) == 0
    assert res["ddp_grad_stride_mismatches"] == []
    assert int(res["interleave_recompiles"]) == 0
    assert int(res["cooldown_recompiles"]) == 0
    assert res["q1_active_after_cooldown"] == []
    assert res["cudnn_fp8_fwd_plan_lens"] == [[8200, 2824], [16392, 4872]]
    assert res["cudnn_fp8_bwd_plan_lens"] == [[8200, 2824], [16392, 4872]]

    cd = res["cooldown_info"]
    assert int(cd["fp8_toggled"]) == 48
    assert int(cd["nvfp4_toggled"]) == 7
    assert int(cd["wave7_q1_qkv_toggled"]) == 6
    assert int(cd["cudnn_fp8_sdpa_toggled"]) == 4
    assert int(cd["okls_refreshed"]) >= 1

    # Bit-exact parity of Legacy Composed J&F keys (0.0 diff) & BF16-exact val_loss vs upstream evaluate_vos_validation!
    par = res["legacy_parity_vs_upstream"]
    for k in (
        "raw_jf_abs_diff",
        "hmm_jf_abs_diff",
        "composed_jf_abs_diff",
        "composed_hmm_jf_abs_diff",
    ):
        assert float(par[k]) < 1e-6, f"Legacy J&F parity mismatch {k}={par[k]} (full={par})"
    assert float(par["val_loss_abs_diff"]) < 1e-3, f"Legacy val_loss parity mismatch: {par}"

    ev = res["tta_eval_1batch"]
    assert int(ev["eval_recompiles"]) == 0
    assert int(ev["cache_delta"]) == 0
    assert math.isfinite(float(ev["tta_hflip_jf"]))
    assert math.isfinite(float(ev["tta_hflip_base_composed_s2l_rz_hmm_bayes_jf"]))
    assert math.isfinite(float(ev["tta_hflip_composed_s2l_rz_hmm_bayes_jf"]))

    print(
        f"\n[Gen 8B Q1+R14+H6500 smoke] stage_ms={res['stage_median_ms']} "
        f"peak_vram_gib={res['peak_vram_gib']} parity={par}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for R14 prefetcher & T16 TTA smoke")
def test_gen8b_gpu_r14_prefetcher_and_t16_tta_smoke() -> None:
    """Verify R14VOSBatchPrefetcher on real memmap data + HFlipTTAModelWrapper on 1-batch T=16 Stress Eval."""
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import _build_gen8b_r14_prefetcher
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import DEFAULT_PRIMARY_VAL_MANIFEST
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from second_opt.vos.models import build_vos_model

    dev = torch.device("cuda")

    # 1. Real R14VOSBatchPrefetcher with scale_jitter=0.25 + zoom_out_mean_pad=True + dynamic cooldown update
    pref = _build_gen8b_r14_prefetcher(
        DEFAULT_TRAIN_MANIFEST,
        batch_size=4,
        device=dev,
        seed=42,
        augment=True,
        scale_jitter_prob=0.25,
        scale_jitter_range=(0.70, 1.65),
        zoom_out_mean_pad=True,
    )
    try:
        pref.prime(2)
        b1 = pref.next_batch()
        assert tuple(b1.frames.shape) == (4, 8, 3, 512, 512)
        assert b1.frames.dtype == torch.bfloat16
        assert bool(torch.isfinite(b1.frames).all().item())
        assert bool((b1.prompt_mask.sum(dim=(1, 2, 3)) >= 2.0).all().item())
        snap1 = pref.get_aug_probs()
        assert snap1["scale_jitter_prob"] == pytest.approx(0.25)
        assert snap1["zoom_out_mean_pad"] == pytest.approx(1.0)

        pref.set_aug_probs(scale_jitter_prob=0.0)
        b2 = pref.next_batch()
        assert bool(torch.isfinite(b2.frames).all().item())
        assert pref.get_aug_probs()["scale_jitter_prob"] == pytest.approx(0.0)
    finally:
        pref.close()

    # 2. HFlipTTAModelWrapper inside evaluate_long_horizon_t16 (1-batch fast debug model -> 0 cache delta!)
    m_dbg = build_vos_model(
        "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2", t_len=8, img_size=512, hyena_backend="pytorch"
    ).to(dev)
    m_dbg.eval()
    wrap = HFlipTTAModelWrapper(m_dbg)
    wrap.eval()
    t16_res = evaluate_long_horizon_t16(
        wrap,
        val_manifest=DEFAULT_PRIMARY_VAL_MANIFEST,
        val_batch_size=4,
        max_batches=1,
        synth_config="default_r7",
        target_t=16,
        seed=2026,
        device=dev,
    )
    assert int(t16_res["eval_recompiles"]) == 0
    assert int(t16_res["cache_delta"]) == 0
    assert math.isfinite(float(t16_res["hmm_bayes_best_JF"]))
    del m_dbg, wrap
    torch.cuda.empty_cache()

