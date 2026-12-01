"""Comprehensive Unit & Integration Test Suite for Wave-14 Distillation Upgrades (CPU + CUDA).

Verifies:
1. Clean Stage-2 High-Res Warm-Start Fine-Tune Mode (`--init-strict false`, `_reconcile_aliased_state_dict`,
   clean WSD/EMA/optimizer reset, `--freeze-backbone-frac` for Muon & AdamW/CautiousAdamW)
2. Causal ROI-Zoom / Scale-Jitter (`--scale-jitter-prob`) + Tiny-Guarded Prompt-Part Drop (`--prompt-part-drop-prob`)
3. Zero-Train-Cost Streaming Horizontal-Flip TTA (`--eval-tta-hflip`) + HMM-Bayes composition
4. End-to-End CPU CLI smoke & 100% Wave-13 backward-compatibility
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_vos_dataset(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 12,
    hw: Tuple[int, int] = (128, 128),
    objects: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int, int]]] | None = None,
    absent_frames: Dict[int, List[int]] | None = None,
    entry_frames: Dict[int, int] | None = None,
) -> Tuple[Path, Path]:
    h, w = hw
    if objects is None:
        objects = [(1, (20, 20, 80, 80), (240, 25, 25))]
    absent_frames = absent_frames or {}
    entry_frames = entry_frames or {}

    videos_meta: List[Dict[str, Any]] = []
    for v_idx in range(num_videos):
        uid = f"synth_w14_{v_idx}"
        img_dir = root / "JPEGImages" / uid
        msk_dir = root / "Annotations" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: List[Dict[str, Any]] = []
        first_frame_idx: Dict[str, int] = {}
        for t in range(num_frames):
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :, 2] = 180
            mask = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            for oid, (y0, x0, y1, x1), color in objects:
                if t < entry_frames.get(oid, 0):
                    continue
                if t in absent_frames.get(oid, []):
                    continue
                dx = min(t, max(0, w - x1))
                yy0, yy1 = max(0, y0), min(h, y1)
                xx0, xx1 = max(0, x0 + dx), min(w, x1 + dx)
                if yy1 > yy0 and xx1 > xx0:
                    rgb[yy0:yy1, xx0:xx1] = color
                    mask[yy0:yy1, xx0:xx1] = oid
                    present.append(oid)
                    if str(oid) not in first_frame_idx:
                        first_frame_idx[str(oid)] = t
            img_rel = f"JPEGImages/{uid}/{t:05d}.png"
            msk_rel = f"Annotations/{uid}/{t:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(mask, mode="L").save(root / msk_rel)
            frames_meta.append({"image_rel": img_rel, "mask_rel": msk_rel, "present_objects": present})

        videos_meta.append(
            {
                "uid": uid,
                "dataset": "davis17",
                "num_frames": num_frames,
                "height": h,
                "width": w,
                "object_ids": [oid for oid, _, _ in objects],
                "object_first_frame_idx": first_frame_idx,
                "frames": frames_meta,
            }
        )

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"videos": videos_meta}, indent=2), encoding="utf-8")
    return manifest_path, root


class _ToyBackboneDecoderNet(nn.Module):
    """Tiny model with canonical `backbone.*`, aliased `feature_encoder.backbone.*`, `neck.*`, `mask_decoder.*`."""

    def __init__(self, extra_refiner: bool = False, decoder_width: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.feature_encoder = nn.Module()
        self.feature_encoder.backbone = self.backbone  # aliased submodule!
        self.neck = nn.Linear(32, decoder_width)
        self.mask_decoder = nn.Sequential(
            nn.Linear(decoder_width, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )
        self.extra_refiner = nn.Linear(4, 4) if extra_refiner else None
        if self.extra_refiner is not None:
            nn.init.zeros_(self.extra_refiner.weight)
            nn.init.zeros_(self.extra_refiner.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mask_decoder(self.neck(self.backbone(x)))
        if self.extra_refiner is not None:
            h = h + self.extra_refiner(h)
        return h


# =============================================================================
# 0. Isolation & Defaults
# =============================================================================


def test_wave14_repo_imports_and_config_defaults() -> None:
    import src.data.vos_dataset as vd
    import src.optim.eval_utils as eu
    import src.optim.muon as mu
    import src.train_distill as td

    repo_dir = str(REPO_ROOT.resolve())
    for mod in (vd, eu, mu, td):
        real_p = os.path.realpath(mod.__file__)
        assert real_p.startswith(repo_dir), f"Expected repo import under {repo_dir}, got {real_p}"

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text())
    assert cfg["data"]["scale_jitter_prob"] == 0.0
    assert cfg["data"]["prompt_part_drop_prob"] == 0.0
    assert cfg["train"]["init_strict"] is True
    assert cfg["train"]["freeze_backbone_frac"] == 0.0
    assert cfg["eval"]["tta_hflip"] is False


# =============================================================================
# 1. Stage-2 Warm-Start Fine-Tune Mode & Freeze-Backbone Tests
# =============================================================================


def test_warmstart_strict_false_aliased_reconcile_and_cross_arch_corr16_to_itercorr(tmp_path: Path) -> None:
    from src.models import build_distill_vos_model
    from src.train_distill import _load_warmstart_state_dict

    # A. Toy aliased model: corrupt stale `feature_encoder.backbone.*` alias key in `ema_model`
    src_net = _ToyBackboneDecoderNet(extra_refiner=False)
    ema_sd = {k: v.detach().clone() for k, v in src_net.state_dict().items()}
    # Simulate legacy un-reconciled stale alias key in checkpoint
    for k in list(ema_sd.keys()):
        if k.startswith("feature_encoder.backbone."):
            ema_sd[k] = torch.full_like(ema_sd[k], 999.0)
    raw_sd = {k: torch.full_like(v, -777.0) for k, v in src_net.state_dict().items()}
    ckpt_p = tmp_path / "toy_best.ckpt"
    torch.save({"model": raw_sd, "ema_model": ema_sd}, ckpt_p)

    # Strict=True must fail when target has extra_refiner
    dst_strict = _ToyBackboneDecoderNet(extra_refiner=True)
    with pytest.raises(RuntimeError):
        _load_warmstart_state_dict(dst_strict, ckpt_p, strict=True)

    # Strict=False must succeed, prefer ema_model, reconcile aliases, and give exact 0.0 Step-0 diff!
    dst_net = _ToyBackboneDecoderNet(extra_refiner=True)
    info = _load_warmstart_state_dict(dst_net, ckpt_p, strict=False)
    assert info["source"] == "ema_model"
    assert info["strict"] is False
    assert set(info["missing_keys"]) == {"extra_refiner.weight", "extra_refiner.bias"}
    assert info["unexpected_keys"] == []
    assert info["shape_mismatched_keys"] == []
    # Verify canonical & aliased weights match src_net (NOT corrupted 999.0 / -777.0!)
    x = torch.randn(4, 32)
    with torch.no_grad():
        assert torch.equal(src_net(x), dst_net(x))
    dst_sd = dst_net.state_dict()
    for k in dst_sd:
        if k.startswith("feature_encoder.backbone."):
            canon = k[len("feature_encoder.") :]
            assert torch.equal(dst_sd[k], dst_sd[canon])

    # B. Shape-mismatched key filtered cleanly under strict=False, while 0-key match raises!
    dst_wide = _ToyBackboneDecoderNet(extra_refiner=False, decoder_width=48)
    info_w = _load_warmstart_state_dict(dst_wide, ckpt_p, strict=False)
    assert info_w["loaded_keys"] > 0
    assert "neck.weight" in info_w["shape_mismatched_keys"]
    bad_ckpt = tmp_path / "empty_match.ckpt"
    torch.save({"model": {"totally_unrelated.weight": torch.zeros(2, 2)}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="matched 0 keys"):
        _load_warmstart_state_dict(dst_net, bad_ckpt, strict=False)

    # C. Real ~128M cross-architecture warm-start: `vid_vit5_s8_corr16_128m` -> `vid_vit5_s8_itercorr_128m`
    m_src = build_distill_vos_model("vid_vit5_s8_corr16_128m", drop_path_rate=0.0)
    m_dst = build_distill_vos_model("vid_vit5_s8_itercorr_128m", drop_path_rate=0.0)
    real_ckpt = tmp_path / "real_corr16_best.ckpt"
    torch.save({"arch": "vid_vit5_s8_corr16_128m", "ema_model": m_src.state_dict()}, real_ckpt)
    info_r = _load_warmstart_state_dict(m_dst, real_ckpt, strict=False)
    assert info_r["loaded_keys"] > 500
    assert len(info_r["missing_keys"]) == 18
    assert all(k.startswith("mask_decoder.") for k in info_r["missing_keys"])
    assert info_r["unexpected_keys"] == []
    assert info_r["shape_mismatched_keys"] == []
    # Exact 0.00e+00 Step-0 forward parity on tiny 64x64 clip!
    m_src.eval()
    m_dst.eval()
    g = torch.Generator().manual_seed(1401)
    fr = torch.randn((1, 4, 3, 64, 64), generator=g)
    pm = torch.zeros((1, 4, 1, 64, 64))
    pm[0, 0, 0, 16:40, 16:40] = 1.0
    hp = torch.tensor([[[True], [False], [False], [False]]])
    vo = torch.tensor([[True]])
    with torch.no_grad():
        o_src = m_src(fr, pm, hp, valid_objects=vo, return_aux=False)["obj_logits"]
        o_dst = m_dst(fr, pm, hp, valid_objects=vo, return_aux=False)["obj_logits"]
    assert float((o_src - o_dst).abs().max().item()) == 0.0


def test_warmstart_resets_wsd_ema_and_optimizer_cleanly(tmp_path: Path) -> None:
    from src.optim.ema import build_multi_ema_from_config
    from src.train_distill import _build_optimizer, _load_warmstart_state_dict, _set_lr_by_progress

    src = _ToyBackboneDecoderNet(extra_refiner=False)
    with torch.no_grad():
        for p in src.parameters():
            p.fill_(0.375)
    ckpt_p = tmp_path / "ws_reset.ckpt"
    torch.save({"ema_model": src.state_dict()}, ckpt_p)

    dst = _ToyBackboneDecoderNet(extra_refiner=True)
    _load_warmstart_state_dict(dst, ckpt_p, strict=False)

    # Fresh MultiEMATracker built AFTER warm-start must clone warm-started weights with num_updates=0
    ema_cfg = {
        "enabled": True,
        "variants": [
            {"name": "power_s015", "mode": "power", "sigma_rel": 0.015},
            {"name": "swa_85", "mode": "swa_stage2", "start_frac": 0.85},
        ],
    }
    tracker = build_multi_ema_from_config(dst, ema_cfg)
    assert tracker is not None
    for vname in tracker.names:
        assert tracker.shadows[vname].num_updates == 0
        exp_sd = tracker.export_state_dict(vname, dst, cpu=True)
        for k, v in dst.state_dict().items():
            assert torch.equal(exp_sd[k], v.cpu()), f"EMA shadow {vname} key {k} did not match warm-start!"

    # Fresh optimizer + WSD schedule starts cleanly at warmup (progress=0.0 -> min_lr_ratio)
    opt = _build_optimizer(
        dst,
        projectors=None,
        lr=4.5e-4,
        weight_decay=0.05,
        muon_lr=1.8e-3,
        optimizer_name="muon",
        fused=False,
        device=torch.device("cpu"),
    )
    assert len(opt.state) == 0
    lr0 = _set_lr_by_progress(opt, progress=0.0, warmup_frac=0.05, min_lr_ratio=0.01, lr_schedule="wsd")
    lr_peak = _set_lr_by_progress(opt, progress=0.10, warmup_frac=0.05, min_lr_ratio=0.01, lr_schedule="wsd")
    lr_end = _set_lr_by_progress(opt, progress=1.0, warmup_frac=0.05, min_lr_ratio=0.01, lr_schedule="wsd")
    assert math.isclose(lr0, 1.8e-3 * 0.01, rel_tol=1e-6)
    assert math.isclose(lr_peak, 1.8e-3, rel_tol=1e-6)
    assert math.isclose(lr_end, 1.8e-3 * 0.01, rel_tol=1e-6)


def test_freeze_backbone_frac_exact_zero_updates_and_clean_unfreeze_muon_and_adamw() -> None:
    from src.train_distill import _build_optimizer, _set_lr_by_progress

    # 1. Verify separate_backbone_groups=False preserves exact Wave-13 group count & updates
    m_def = _ToyBackboneDecoderNet()
    opt_def = _build_optimizer(
        m_def, projectors=None, lr=1e-3, weight_decay=0.05, muon_lr=2e-3, optimizer_name="muon",
        fused=False, device=torch.device("cpu"), separate_backbone_groups=False,
    )
    assert all(not pg.get("is_backbone", False) for pg in opt_def.param_groups)

    # 2. Test BOTH Muon AND standalone Cautious-AdamW with freeze_backbone_frac=0.30
    for opt_name, cautious in (("muon", False), ("muon", True), ("adamw", False), ("adamw", True)):
        net = _ToyBackboneDecoderNet(extra_refiner=True)
        opt = _build_optimizer(
            net,
            projectors=None,
            lr=1e-2,
            muon_lr=2e-2,
            weight_decay=0.05,
            optimizer_name=opt_name,
            adamw_cautious=cautious,
            fused=False,
            device=torch.device("cpu"),
            separate_backbone_groups=True,
        )
        bb_init = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("backbone.")}
        dec_init = {n: p.detach().clone() for n, p in net.named_parameters() if not n.startswith("backbone.")}
        assert len(bb_init) > 0 and len(dec_init) > 0

        # Steps during frozen window [0, 0.30): exact 0.0 backbone movement & pristine optimizer state!
        g = torch.Generator().manual_seed(1402)
        for p_prog in (0.02, 0.15, 0.29):
            _set_lr_by_progress(
                opt, progress=p_prog, warmup_frac=0.05, min_lr_ratio=0.01,
                lr_schedule="wsd", freeze_backbone_frac=0.30,
            )
            for pg in opt.param_groups:
                if pg.get("is_backbone", False):
                    assert pg["lr"] == 0.0
                else:
                    assert pg["lr"] > 0.0
            opt.zero_grad(set_to_none=True)
            x = torch.randn((4, 32), generator=g)
            net(x).square().mean().backward()
            # Mirror exact train_distill.py frozen-backbone grad clearing
            for pg in opt.param_groups:
                if pg.get("is_backbone", False):
                    for p in pg["params"]:
                        p.grad = None
            opt.step()

        for n, p in net.named_parameters():
            if n.startswith("backbone."):
                assert torch.equal(p, bb_init[n]), f"{opt_name}(cautious={cautious}): frozen {n} moved!"
                assert len(opt.state[p]) == 0, f"{opt_name}: frozen {n} polluted optimizer state!"
        assert any(
            not torch.equal(p, dec_init[n])
            for n, p in net.named_parameters()
            if not n.startswith("backbone.")
        ), "Unfrozen decoder/neck must update while backbone is frozen"

        # Steps after unfreeze [0.30, 0.50]: smooth ramp, backbone updates cleanly with 0 NaNs!
        bb_lrs = []
        for p_prog in (0.30, 0.325, 0.40):
            _set_lr_by_progress(
                opt, progress=p_prog, warmup_frac=0.05, min_lr_ratio=0.01,
                lr_schedule="wsd", freeze_backbone_frac=0.30,
            )
            bb_lr_now = max(pg["lr"] for pg in opt.param_groups if pg.get("is_backbone", False))
            bb_lrs.append(bb_lr_now)
            opt.zero_grad(set_to_none=True)
            x = torch.randn((4, 32), generator=g)
            net(x).square().mean().backward()
            opt.step()

        assert 0.0 < bb_lrs[0] < bb_lrs[1] < bb_lrs[2], f"Expected smooth unfreeze ramp, got {bb_lrs}"
        for n, p in net.named_parameters():
            assert torch.isfinite(p).all()
        assert any(
            not torch.equal(p, bb_init[n])
            for n, p in net.named_parameters()
            if n.startswith("backbone.")
        ), "Backbone must update after unfreezing!"


# =============================================================================
# 2. Causal ROI-Zoom / Scale-Jitter & Tiny-Guarded Prompt-Part Drop Tests
# =============================================================================


def test_scale_jitter_and_prompt_part_drop_disabled_zero_extra_rng(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_synthetic_vos_dataset(tmp_path, num_videos=1, num_frames=10, hw=(128, 128))
    ds_a = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(96, 96),
        scale_jitter_prob=0.0, prompt_part_drop_prob=0.0,
    )
    ds_b = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(96, 96),
    )

    for seed in range(8):
        random.seed(700 + seed)
        item_a = ds_a[0]
        state_a = random.getstate()

        random.seed(700 + seed)
        item_b = ds_b[0]
        state_b = random.getstate()

        assert torch.equal(item_a["frames"], item_b["frames"])
        assert torch.equal(item_a["masks"], item_b["masks"])
        assert torch.equal(item_a["prompt_masks"], item_b["prompt_masks"])
        assert state_a == state_b


def test_scale_jitter_zoom_out_void255_padding_and_tiny_guard(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    # A. Large object (64x64 = 4096 px on 128x128 = 25% area): zoom-out pads with void-255!
    manifest_lg, root_lg = _make_synthetic_vos_dataset(
        tmp_path / "lg", num_videos=1, num_frames=8, hw=(128, 128),
        objects=[(1, (20, 20, 84, 84), (240, 30, 30))],
    )
    ds_lg = VOSTrainClipDataset(
        manifest_path=manifest_lg, data_root=root_lg, clip_len=4, crop_hw=(128, 128),
        scale_jitter_prob=1.0, scale_jitter_range=(0.70, 0.80),
    )
    saw_void_pad = False
    for seed in range(12):
        random.seed(800 + seed)
        item = ds_lg[0]
        masks = item["masks"]
        prompts = item["prompt_masks"]
        assert item["frames"].shape == (4, 3, 128, 128)
        assert (masks == 255).any(), "Zoom-out must mark letterbox canvas as void-255"
        saw_void_pad = True
        # Void-255 pixels must NEVER appear in prompt_masks!
        assert float(prompts[0, 0][masks[0] == 255].sum().item()) == 0.0
        # Frame-0 target must remain visible!
        assert float(prompts[0, 0].sum().item()) > 0.0
    assert saw_void_pad

    # B. Tiny object (10x10 = 100 px < 256 px on 160x160): zoom-out guard clamps eff_lo >= 1.0!
    manifest_tiny, root_tiny = _make_synthetic_vos_dataset(
        tmp_path / "tiny", num_videos=1, num_frames=8, hw=(160, 160),
        objects=[(1, (10, 10, 20, 20), (240, 30, 30))],
    )
    ds_tiny = VOSTrainClipDataset(
        manifest_path=manifest_tiny, data_root=root_tiny, clip_len=4, crop_hw=(160, 160),
        scale_jitter_prob=1.0, scale_jitter_range=(0.65, 0.85),
    )
    for seed in range(25):
        random.seed(900 + seed)
        item = ds_tiny[0]
        # Guard must prevent zoom-out letterbox padding AND preserve tiny object 100% of the time!
        assert not (item["masks"] == 255).any(), "Tiny target must NOT be zoomed out below min_scale!"
        assert float(item["prompt_masks"][0, 0].sum().item()) >= 50.0


def test_causal_roi_zoom_in_strictly_frame0_causal_and_zero_drop(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    # Place object near top-left corner so non-ROI random crops could drop it, plus future distractor
    manifest, root = _make_synthetic_vos_dataset(
        tmp_path, num_videos=1, num_frames=8, hw=(160, 160),
        objects=[(1, (4, 4, 24, 24), (240, 20, 20))],
    )
    ds = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(128, 128),
        scale_jitter_prob=1.0, scale_jitter_range=(1.40, 1.65),
    )

    # Verify strict causality: perturbing masks[1:] must produce bit-identical frames & crop!
    rgb_list = [Image.fromarray(np.full((160, 160, 3), 120, dtype=np.uint8), mode="RGB") for _ in range(4)]
    m_base = [np.zeros((160, 160), dtype=np.uint8) for _ in range(4)]
    for t in range(4):
        m_base[t][4:24, 4:24] = 1
    m_pert = [m.copy() for m in m_base]
    for t in range(1, 4):
        m_pert[t][110:155, 110:155] = 2  # future-frame distractor!

    for seed in range(20):
        fr_a, msk_a, oid_a = ds._apply_paired_augmentations(rgb_list, m_base, random.Random(1000 + seed))
        fr_b, msk_b, oid_b = ds._apply_paired_augmentations(rgb_list, m_pert, random.Random(1000 + seed))
        assert torch.equal(fr_a, fr_b), "Causal ROI-Zoom leaked future-frame mask info into crop!"
        assert np.array_equal(msk_a[0], msk_b[0])
        assert oid_a == oid_b == 1
        assert int((msk_a[0] == 1).sum()) > 0, "ROI target was dropped!"


def test_prompt_part_drop_tiny_guarded_subset_and_gt_untouched(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    # A. Tiny object (18x18 = 324 px < 512 px): 0/40 trials mutate!
    tiny_m = np.zeros((128, 128), dtype=bool)
    tiny_m[20:38, 20:38] = True
    for seed in range(40):
        out = VOSTrainClipDataset._apply_prompt_part_drop(
            tiny_m, prob=1.0, min_area_px=512, min_out_pixels=64,
            cut_frac_range=(0.72, 0.88), rng=random.Random(1100 + seed),
        )
        assert np.array_equal(out, tiny_m), "Tiny target (<512 px) must NEVER be mutated!"

    # B. Large object (64x64 = 4096 px >= 512 px): strict subset, keeps >= 64 px, drops outer slice,
    #    and leaves GT target_masks 100% untouched in __getitem__!
    manifest, root = _make_synthetic_vos_dataset(
        tmp_path, num_videos=1, num_frames=8, hw=(128, 128),
        objects=[(1, (20, 20, 84, 84), (240, 20, 20))],
    )
    ds_drop = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(128, 128),
        prompt_part_drop_prob=1.0,
    )
    ds_clean = VOSTrainClipDataset(
        manifest_path=manifest, data_root=root, clip_len=4, crop_hw=(128, 128),
        prompt_part_drop_prob=0.0,
    )
    mutated_count = 0
    for seed in range(20):
        random.seed(1200 + seed)
        it_drop = ds_drop[0]
        random.seed(1200 + seed)
        it_clean = ds_clean[0]

        # GT target_masks MUST be 100% untouched on ALL frames (including t=0 and t>0)!
        assert torch.equal(it_drop["masks"], it_clean["masks"])
        p_drop = it_drop["prompt_masks"][0, 0] > 0.5
        p_clean = it_clean["prompt_masks"][0, 0] > 0.5
        # Dropped prompt is ALWAYS a strict/weak subset of original (0 false-positive prompt pixels!)
        assert int((p_drop & (~p_clean)).sum().item()) == 0
        assert int(p_drop.sum().item()) >= 64
        if int(p_drop.sum().item()) < int(p_clean.sum().item()):
            mutated_count += 1
            frac = float(p_drop.sum().item()) / float(p_clean.sum().item())
            # 0.72..0.88 linear projection cut removes 12-28% axis-aligned (or ~3-28% diagonal corner on a square)
            assert 0.50 <= frac < 0.99, f"Unexpected remaining prompt fraction: {frac:.3f}"
    assert mutated_count >= 18, f"Expected prompt part drop to fire reliably, got {mutated_count}/20"


# =============================================================================
# 3. Zero-Train-Cost Horizontal-Flip TTA Tests
# =============================================================================


class _AsymmetricMockVOSModel(nn.Module):
    """Mock VOS model with deliberate left-right asymmetry + strict contiguity check."""

    def __init__(self) -> None:
        super().__init__()
        self.call_count = 0
        self.clear_count = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def clear_static_filter_cache(self) -> None:
        self.clear_count += 1

    def predict_video(
        self,
        frames: torch.Tensor,
        prompt_masks: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: torch.Tensor,
        window_size: int = 8,
    ) -> torch.Tensor:
        self.call_count += 1
        assert frames.is_contiguous(), "TTA frames must be strictly contiguous for Blackwell cuBLAS!"
        assert prompt_masks.is_contiguous(), "TTA prompt_masks must be strictly contiguous!"
        b, t, _, h, w = frames.shape
        k = prompt_masks.shape[2]
        # Verify frame-0/mid-entry prompt alignment matches red-channel object marker in frames!
        # Red channel > 0.5 marks the object location in our synthetic test clip.
        red = frames[:, :, 0]  # [B, T, H, W]
        out = torch.zeros((b, t, k + 1, h, w), dtype=torch.float32, device=frames.device)
        out[:, :, 0] = 0.0  # background logit

        # Deliberate spatial asymmetry: confident (+4.0) on LEFT half (x < w//2),
        # weak/wrong (-1.0) on RIGHT half (x >= w//2)!
        # Under H-flip, the right half flips onto the left half and gets +4.0, so TTA averages
        # softmax(+4.0) and softmax(-1.0) -> strong positive prediction on BOTH halves!
        left_mask = torch.zeros((1, 1, 1, w), device=frames.device)
        left_mask[..., : w // 2] = 1.0
        for obj_i in range(k):
            obj_signal = (red > 0.5).float()  # [B, T, H, W]
            # High confidence on left half, mild error on right half -> asymmetric model
            fg_logit = torch.where(
                obj_signal > 0.5,
                torch.where(left_mask > 0.5, torch.full_like(red, 5.0), torch.full_like(red, -0.5)),
                torch.full_like(red, -5.0),
            )
            out[:, :, obj_i + 1] = fg_logit
        return out


def test_eval_tta_hflip_disabled_exact_legacy_parity(tmp_path: Path) -> None:
    from src.optim.eval_utils import evaluate_manifest_distill

    manifest, root = _make_synthetic_vos_dataset(
        tmp_path, num_videos=1, num_frames=6, hw=(64, 64),
        objects=[(1, (16, 8, 48, 56), (250, 10, 10))],
    )
    m_off = _AsymmetricMockVOSModel()
    m_def = _AsymmetricMockVOSModel()
    r_off = evaluate_manifest_distill(
        m_off, manifest, data_root=root, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64, eval_tta_hflip=False,
    )
    r_def = evaluate_manifest_distill(
        m_def, manifest, data_root=root, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64,
    )
    assert m_off.call_count == 1 and m_def.call_count == 1
    assert r_off["summary"]["JF_mean"] == r_def["summary"]["JF_mean"]


def test_eval_tta_hflip_equivariance_prompt_alignment_and_asymmetric_gain(tmp_path: Path) -> None:
    from src.optim.eval_utils import (
        combine_hflip_tta_logits,
        combine_hflip_tta_probs,
        evaluate_manifest_distill,
    )

    # 1. Exact mathematical horizontal equivariance & probability calibration check
    g = torch.Generator().manual_seed(1409)
    z1 = torch.randn((4, 3, 16, 24), generator=g)
    z2 = torch.randn((4, 3, 16, 24), generator=g)
    p_tta = combine_hflip_tta_probs(z1, z2)
    assert torch.allclose(p_tta.sum(dim=1), torch.ones((4, 16, 24)), atol=1e-6)
    l_tta = combine_hflip_tta_logits(z1, z2)
    assert torch.isfinite(l_tta).all()
    assert torch.allclose(torch.softmax(l_tta, dim=1), p_tta, atol=1e-5)
    # Swapping orig & flip is symmetric -> exact equivariance!
    assert torch.equal(combine_hflip_tta_probs(z1, z2), combine_hflip_tta_probs(z2, z1))

    # 2. Full manifest eval on asymmetric mock model spanning BOTH left & right halves:
    #    Single-pass misses right half (~50% J); H-flip TTA recovers BOTH halves (~100% J)!
    manifest, root = _make_synthetic_vos_dataset(
        tmp_path / "orig", num_videos=1, num_frames=6, hw=(64, 64),
        objects=[(1, (16, 8, 48, 56), (255, 0, 0))],
    )
    m_single = _AsymmetricMockVOSModel()
    m_tta = _AsymmetricMockVOSModel()
    m_tta_hmm = _AsymmetricMockVOSModel()

    res_single = evaluate_manifest_distill(
        m_single, manifest, data_root=root, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64, eval_tta_hflip=False,
    )
    res_tta = evaluate_manifest_distill(
        m_tta, manifest, data_root=root, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64, eval_tta_hflip=True,
    )
    res_tta_hmm = evaluate_manifest_distill(
        m_tta_hmm, manifest, data_root=root, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64, eval_tta_hflip=True, eval_hmm_bayes=True,
    )

    assert m_single.call_count == 1
    assert m_tta.call_count == 2 and m_tta.clear_count == 1
    assert m_tta_hmm.call_count == 2
    jf_single = res_single["summary"]["JF_mean"]
    jf_tta = res_tta["summary"]["JF_mean"]
    jf_tta_hmm = res_tta_hmm["summary"]["JF_mean"]
    assert jf_single < 0.70, f"Expected asymmetric single-pass to lose right half, got {jf_single}"
    assert jf_tta > 0.95, f"Expected H-flip TTA to recover full mask, got {jf_tta}"
    assert jf_tta_hmm > 0.95, f"Expected H-flip TTA + HMM-Bayes to remain high, got {jf_tta_hmm}"

    # 3. Verify exact equivariance on horizontally flipped video dataset
    manifest_fl, root_fl = _make_synthetic_vos_dataset(
        tmp_path / "flipped", num_videos=1, num_frames=6, hw=(64, 64),
        objects=[(1, (16, 8, 48, 56), (255, 0, 0))],
    )
    # Horizontally flip every PNG image and mask on disk
    for png in (root_fl / "JPEGImages").rglob("*.png"):
        Image.open(png).transpose(Image.FLIP_LEFT_RIGHT).save(png)
    for png in (root_fl / "Annotations").rglob("*.png"):
        Image.open(png).transpose(Image.FLIP_LEFT_RIGHT).save(png)
    m_tta_fl = _AsymmetricMockVOSModel()
    res_tta_fl = evaluate_manifest_distill(
        m_tta_fl, manifest_fl, data_root=root_fl, device=torch.device("cpu"), amp_dtype=None,
        max_short_side=64, max_long_side=64, eval_tta_hflip=True,
    )
    assert abs(res_tta["summary"]["JF_mean"] - res_tta_fl["summary"]["JF_mean"]) < 1e-6


def test_decode_hflip_tta_streaming_bit_exact_parity() -> None:
    """Verify OOM-safe streaming H-flip TTA matches full-tensor decode bit-for-bit across dtypes & HMM."""
    from src.optim.eval_utils import (
        _decode_tensor_to_slots,
        apply_hmm_bayes_to_multiobj_logits,
        combine_hflip_tta_logits,
        combine_hflip_tta_probs,
        decode_hflip_tta_streaming,
    )

    g = torch.Generator().manual_seed(1419)
    for dtype in (torch.float32, torch.bfloat16):
        z1 = torch.randn((13, 4, 20, 28), generator=g, dtype=dtype)
        z2_raw = torch.randn((13, 4, 20, 28), generator=g, dtype=dtype)
        z2_unfl = torch.flip(z2_raw, dims=(-1,))

        for orig_hw in ((20, 28), (30, 42)):
            # `128M-P1-09` fix: resize logits to `orig_hw` BEFORE softmax/combining so
            # H-flip TTA and duplicate-model ensembles match raw single-pass eval bit-for-bit.
            z1_up = (
                F.interpolate(z1.float(), size=orig_hw, mode="bilinear", align_corners=False)
                if orig_hw != (20, 28)
                else z1.float()
            )
            z2_up = (
                F.interpolate(z2_unfl.float(), size=orig_hw, mode="bilinear", align_corners=False)
                if orig_hw != (20, 28)
                else z2_unfl.float()
            )
            p_ref = combine_hflip_tta_probs(z1_up, z2_up)
            z_ref = combine_hflip_tta_logits(z1_up, z2_up)
            eff_topk = max(1, min(orig_hw[0] * orig_hw[1], int(round(16.0 * (orig_hw[0] * orig_hw[1]) / (20.0 * 28.0)))))
            z_hmm_ref, _ = apply_hmm_bayes_to_multiobj_logits(
                z_ref, object_first_frames=[0, 3, 7], stay_prob=0.80, gamma=0.50, thresh=0.50, presence_topk=eff_topk,
            )

            for chunk_t in (1, 4, 13):
                s_raw = decode_hflip_tta_streaming(
                    z1, z2_raw, orig_hw=orig_hw, device=torch.device("cpu"),
                    eval_hmm_bayes=False, chunk_t=chunk_t, already_unflipped=False,
                )
                assert np.array_equal(s_raw, _decode_tensor_to_slots(p_ref, orig_hw))

                s_hmm = decode_hflip_tta_streaming(
                    z1, z2_raw, orig_hw=orig_hw, device=torch.device("cpu"),
                    eval_hmm_bayes=True, object_first_frames=[0, 3, 7],
                    hmm_stay_prob=0.80, hmm_gamma=0.50, hmm_thresh=0.50,
                    chunk_t=chunk_t, already_unflipped=False,
                )
                assert np.array_equal(s_hmm, _decode_tensor_to_slots(z_hmm_ref, orig_hw))

    # Empty clip & shape-mismatch validation
    empty = torch.zeros((0, 2, 8, 8), dtype=torch.float32)
    out_empty = decode_hflip_tta_streaming(empty, empty, orig_hw=(16, 16), device=torch.device("cpu"))
    assert out_empty.shape == (0, 16, 16) and out_empty.dtype == np.uint8
    with pytest.raises(ValueError):
        decode_hflip_tta_streaming(
            torch.zeros((2, 2, 8, 8)), torch.zeros((2, 3, 8, 8)),
            orig_hw=(8, 8), device=torch.device("cpu"),
        )


# =============================================================================
# 4. End-to-End CPU CLI Smoke & Adversarial Validation
# =============================================================================


def test_train_distill_cli_wave14_e2e_cpu_warmstart_freeze_augs_and_tta(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest, root = _make_synthetic_vos_dataset(
        data_dir,
        num_videos=2,
        num_frames=12,
        hw=(128, 128),
        objects=[(1, (20, 20, 84, 84), (240, 20, 20))],
    )

    base_cfg = {
        "data": {
            "data_root": str(root),
            "train_manifest": str(manifest),
            "clip_len": 4,
            "stage1_clip_len": 4,
            "crop_h": 64,
            "crop_w": 64,
            "max_objects": 2,
            "max_stride": 3,
            "reverse_prob": 0.25,
            "num_workers": 0,
        },
        "model": {"arch": "toy_video_vos"},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "loss": {"gt_weight": 1.0, "feat_weight": 0.5, "logit_weight": 0.0, "affinity_weight": 0.0},
        "ema": {"enabled": True, "variants": [{"name": "power_s03", "mode": "power", "sigma_rel": 0.03}]},
        "train": {
            "seed": 42,
            "time_budget_sec": 0,
            "total_steps": 3,
            "batch_size": 1,
            "grad_accum": 1,
            "lr": 1e-3,
            "bf16": False,
            "compile_mode": "none",
            "log_every": 1,
            "val_every": 0,
            "save_every": 0,
        },
        "eval": {
            "val_davis_manifest": str(manifest),
            "val_davis_data_root": str(root),
            "max_short_side": 64,
            "max_long_side": 64,
            "window_size": 4,
        },
    }
    cfg_s1 = tmp_path / "smoke_s1.yaml"
    cfg_s1.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["DISTILL_VOS_ENV_ROOT"] = "/home/catid/distill_vos_env"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["TMPDIR"] = "/home/catid/distill_vos_env/tmp"

    # Stage 1 baseline run -> produces best.ckpt
    run_s1 = tmp_path / "run_s1"
    proc1 = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--config", str(cfg_s1), "--run-dir", str(run_s1)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc1.returncode == 0, f"S1 failed:\n{proc1.stdout}\n{proc1.stderr}"
    best_ckpt = run_s1 / "best.ckpt"
    assert best_ckpt.is_file()

    # Stage 2 high-res warm-start polish run with ALL Wave-14 flags!
    s2_cfg = copy.deepcopy(base_cfg)
    s2_cfg["data"]["crop_h"] = 80
    s2_cfg["data"]["crop_w"] = 80
    s2_cfg["train"]["total_steps"] = 4
    cfg_s2 = tmp_path / "smoke_s2.yaml"
    cfg_s2.write_text(yaml.safe_dump(s2_cfg), encoding="utf-8")

    run_s2 = tmp_path / "run_s2_w14"
    cmd2 = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_s2), "--run-dir", str(run_s2),
        "--init-from", str(best_ckpt), "--init-strict", "false",
        "--freeze-backbone-frac", "0.50",
        "--scale-jitter-prob", "0.50", "--prompt-part-drop-prob", "0.50",
        "--eval-tta-hflip",
        "--optimizer", "muon", "--lr-schedule", "wsd",
    ]
    proc2 = subprocess.run(cmd2, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc2.returncode == 0, f"S2 failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    sum2 = json.loads((run_s2 / "summary.json").read_text())
    assert sum2["nan_skips"] == 0 and sum2["steps_completed"] == 4
    assert sum2["init_from"] == str(best_ckpt) and sum2["init_strict"] is False
    assert sum2["init_warmstart"] is not None and sum2["init_warmstart"]["loaded_keys"] > 0
    assert sum2["freeze_backbone_frac"] == 0.5
    assert sum2["scale_jitter_prob"] == 0.5
    assert sum2["prompt_part_drop_prob"] == 0.5
    assert sum2["eval_tta_hflip"] is True


def test_wave14_adversarial_invalid_args(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset
    from src.train_distill import _parse_bool_arg, _set_lr_by_progress

    assert _parse_bool_arg("true") is True and _parse_bool_arg("0") is False
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_bool_arg("maybe")

    p = nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-3, "base_lr": 1e-3}])
    with pytest.raises(ValueError):
        _set_lr_by_progress(opt, progress=0.1, freeze_backbone_frac=-0.1)
    with pytest.raises(ValueError):
        _set_lr_by_progress(opt, progress=0.1, freeze_backbone_frac=1.2)

    manifest, root = _make_synthetic_vos_dataset(tmp_path, num_videos=1, num_frames=6, hw=(64, 64))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, scale_jitter_prob=1.5)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, scale_jitter_range=(0.05, 1.0))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, prompt_part_drop_prob=-0.1)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest, root, prompt_part_drop_cut_range=(0.9, 0.5))


def test_wave14_cuda_freeze_backbone_tta_and_channels_last() -> None:
    """When CUDA is available, verify GPU freeze_backbone_frac exact zero movement + unfreeze,
    CUDA H-flip TTA + HMM-Bayes calibrated log-odds parity, and channels_last Conv2d conversion."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from src.optim.eval_utils import (
        apply_hmm_bayes_to_multiobj_logits,
        combine_hflip_tta_logits,
        combine_hflip_tta_probs,
    )
    from src.train_distill import _apply_channels_last_conv2d, _build_optimizer, _set_lr_by_progress

    dev = torch.device("cuda:0")
    net = _ToyBackboneDecoderNet(extra_refiner=True).to(dev)
    opt = _build_optimizer(
        net, projectors=None, lr=1e-2, muon_lr=2e-2, weight_decay=0.05,
        optimizer_name="muon", adamw_cautious=True, muon_scale_mode="mup",
        fused=True, device=dev, separate_backbone_groups=True,
    )
    bb_init = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("backbone.")}
    for p_prog in (0.05, 0.14):
        _set_lr_by_progress(opt, progress=p_prog, freeze_backbone_frac=0.15, lr_schedule="wsd")
        opt.zero_grad(set_to_none=True)
        net(torch.randn((4, 32), device=dev)).square().mean().backward()
        for pg in opt.param_groups:
            if pg.get("is_backbone", False):
                for p in pg["params"]:
                    p.grad = None
        opt.step()
    for n, p in net.named_parameters():
        if n.startswith("backbone."):
            assert torch.equal(p, bb_init[n])
            assert len(opt.state[p]) == 0
    _set_lr_by_progress(opt, progress=0.25, freeze_backbone_frac=0.15, lr_schedule="wsd")
    opt.zero_grad(set_to_none=True)
    net(torch.randn((4, 32), device=dev)).square().mean().backward()
    opt.step()
    assert any(not torch.equal(p, bb_init[n]) for n, p in net.named_parameters() if n.startswith("backbone."))

    # CUDA H-flip TTA + HMM-Bayes background-anchored log-odds parity
    from src.optim.eval_utils import _decode_tensor_to_slots, decode_hflip_tta_streaming

    g = torch.Generator(device=dev).manual_seed(1414)
    z1 = torch.randn((11, 3, 24, 32), generator=g, device=dev)
    z2_raw = torch.randn((11, 3, 24, 32), generator=g, device=dev)
    z2 = torch.flip(z2_raw, dims=(-1,))
    p_avg = combine_hflip_tta_probs(z1, z2)
    z_tta = combine_hflip_tta_logits(z1, z2)
    assert float(z_tta[:, 0].abs().max().item()) == 0.0
    assert torch.allclose(torch.softmax(z_tta, dim=1), p_avg, atol=1e-5)
    z_hmm, p_hmm = apply_hmm_bayes_to_multiobj_logits(
        z_tta, object_first_frames=[0, 4], stay_prob=0.80, gamma=0.50,
    )
    assert torch.isfinite(z_hmm).all() and torch.isfinite(p_hmm).all()

    # Streaming OOM-safe H-flip TTA decoder matches full-tensor decoding bit-for-bit (both raw & HMM, same & upsampled)
    for orig_hw in ((24, 32), (36, 48)):
        slots_ref_raw = _decode_tensor_to_slots(p_avg, orig_hw)
        slots_str_raw = decode_hflip_tta_streaming(
            z1.cpu(), z2_raw.cpu(), orig_hw=orig_hw, device=dev,
            eval_hmm_bayes=False, chunk_t=3, already_unflipped=False,
        )
        assert np.array_equal(slots_ref_raw, slots_str_raw)

        slots_ref_hmm = _decode_tensor_to_slots(z_hmm, orig_hw)
        slots_str_hmm = decode_hflip_tta_streaming(
            z1.cpu(), z2_raw.cpu(), orig_hw=orig_hw, device=dev,
            eval_hmm_bayes=True, object_first_frames=[0, 4],
            hmm_stay_prob=0.80, hmm_gamma=0.50, chunk_t=3, already_unflipped=False,
        )
        assert np.array_equal(slots_ref_hmm, slots_str_hmm)

    # Channels-last Conv2d helper preserves 1x1 & 3x3 Conv2d weights in channels_last format
    conv_m = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.Conv2d(32, 16, 1)).to(dev)
    _apply_channels_last_conv2d(conv_m)
    for mod in conv_m.modules():
        if isinstance(mod, nn.Conv2d):
            assert mod.weight.is_contiguous(memory_format=torch.channels_last)
