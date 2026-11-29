"""Wave-16 unit, regression, and adversarial tests for:
  1. Training-Split Source-Weighted Sampling (`--source-weights`, `DistributedWeightedSampler`,
     exact legacy zero-RNG parity when disabled, zero validation leakage).
  2. Native `512x896` ultra-high-res & `T=12`/`T=16` long-clip support (`vos_dataset`, offline
     `Sam2VideoTeacher`, `bs=1, grad_accum=4` exact gradient equivalence, warm-start `ref_hw` /
     `window_t=8` exact `0.0` Step-0 drift fix, and E2E `train_distill` CLI smoke).
  3. Zero-Train-Cost Aliased-Safe Weight-Space Model Soup (`src/optim/model_soup.py`: FP64
     accumulation, dtype & int-buffer preservation, corrupted-alias defense, Greedy Soup, atomic
     CLI save, and real 128M `strict=True` verification).
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for extra in ("/home/catid/multidim", "/home/catid/multidim/nvSubquadratic"):
    if Path(extra).is_dir() and extra not in sys.path:
        sys.path.insert(0, extra)

from src.data.vos_dataset import (
    DistributedWeightedSampler,
    VOSTrainClipDataset,
    VOSValVideoDataset,
    build_train_dataloader,
    parse_source_weights,
    resolve_source_weight_multiplier,
)
from src.losses import DistillVOSLoss, FeatureProjectorBank
from src.optim.model_soup import (
    average_state_dicts,
    build_greedy_soup,
    build_uniform_soup,
    extract_checkpoint_state_dict,
    reconcile_aliased_state_dict,
    save_checkpoint_atomic,
    verify_alias_parity,
)
from src.train_distill import (
    DistillTrainWrapper,
    _MockVideoTeacher,
    _ToyVideoVOSForTests,
    _infer_warmstart_ref_hw,
    _resolve_stage2_stepup_config,
    _wrap_ddp_and_compile,
    build_student_model,
)

REAL_V2_MANIFEST = Path("/home/catid/distill_vos_env/data/manifests/train_distill_v2_clips.json")
REAL_HF_CACHE = Path("/home/catid/distill_vos_env/cache/hf")
REAL_R14_CKPT = Path("/home/catid/distill_vos_env/runs/r14_champ_vit5_s8_mfcorr16_4g/best.ckpt")


def _make_multi_source_manifest(
    root: Path,
    *,
    num_frames: int = 16,
    hw: tuple[int, int] = (96, 160),
    counts_by_ds: Dict[str, int] | None = None,
    recommended_weights: Dict[str, int] | None = None,
) -> Path:
    """Create a real on-disk multi-source synthetic `edge_vos_v1` manifest."""
    if counts_by_ds is None:
        counts_by_ds = {
            "davis17": 2,
            "mose": 3,
            "ytvos19": 4,
            "autolabel_v2": 5,
            "autolabel_4k": 2,
        }
    if recommended_weights is None:
        recommended_weights = {
            "davis17": 6,
            "mose": 4,
            "ytvos19": 2,
            "autolabel_v2": 1,
            "autolabel_4k": 2,
        }
    h, w = hw
    rng = np.random.default_rng(12345)
    videos: List[Dict[str, Any]] = []
    vid_global = 0
    for ds_name, n_vids in counts_by_ds.items():
        for vi in range(n_vids):
            vid_global += 1
            uid = f"{ds_name}_vid_{vi:02d}"
            img_dir = root / "images" / uid
            msk_dir = root / "masks" / uid
            img_dir.mkdir(parents=True, exist_ok=True)
            msk_dir.mkdir(parents=True, exist_ok=True)

            frames_meta = []
            for ti in range(num_frames):
                rgb = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
                mask = np.zeros((h, w), dtype=np.uint8)
                # Moving object 1 present on all frames + object 2 present from t >= 2
                y0 = min(h - 24, 10 + ti * 2)
                x0 = min(w - 28, 12 + ti * 3)
                mask[y0 : y0 + 20, x0 : x0 + 24] = 1
                present = [1]
                if ti >= 2:
                    mask[h - 30 : h - 10, w - 36 : w - 12] = 2
                    present.append(2)
                # Add a small DAVIS void-255 border stripe to verify void safety
                if ds_name == "davis17":
                    mask[0:4, :] = 255

                img_rel = f"images/{uid}/{ti:04d}.png"
                msk_rel = f"masks/{uid}/{ti:04d}.png"
                Image.fromarray(rgb, mode="RGB").save(root / img_rel)
                Image.fromarray(mask, mode="L").save(root / msk_rel)
                frames_meta.append(
                    {
                        "frame_idx": ti,
                        "image_rel": img_rel,
                        "mask_rel": msk_rel,
                        "present_objects": present,
                    }
                )
            videos.append(
                {
                    "uid": uid,
                    "dataset": ds_name,
                    "height": h,
                    "width": w,
                    "num_frames": num_frames,
                    "object_ids": [1, 2],
                    "object_first_frame_idx": {"1": 0, "2": 2},
                    "frames": frames_meta,
                }
            )
    manifest = {
        "schema_version": "edge_vos_v1",
        "split": "train",
        "data_root": str(root),
        "recommended_dataset_weights": recommended_weights,
        "videos": videos,
    }
    mpath = root / "train_manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    return mpath


class _AliasedToyModule(nn.Module):
    """Lightweight module with explicit parameter + buffer aliasing (`backbone.*` & `neck.*` <-> `feature_encoder.*`)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
        )
        self.neck = nn.Conv2d(8, 8, kernel_size=1)
        self.feature_encoder = nn.Module()
        self.feature_encoder.backbone = self.backbone
        self.feature_encoder.neck = self.neck
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.feature_encoder.neck(self.feature_encoder.backbone(x)).mean(dim=(-2, -1))
        return self.head(h)


def test_wave16_base_yaml_defaults_disabled_and_backward_compatible() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert cfg["data"]["source_weights"] == ""
    assert cfg["data"]["synth_occlusion_prob"] == 0.0
    assert cfg["data"]["scale_jitter_prob"] == 0.0
    assert cfg["data"]["prompt_part_drop_prob"] == 0.0
    assert cfg["loss"]["aux_pass1_weight"] == 0.0
    assert cfg["model"]["window_t"] == 8
    assert cfg["model"]["ref_hw"] is None
    assert cfg["eval"]["hmm_bayes"] is False
    assert cfg["eval"]["tta_hflip"] is False


def test_wave16_parse_and_resolve_source_weights_aliases_and_errors() -> None:
    assert parse_source_weights(None) == {}
    assert parse_source_weights("") == {}
    assert parse_source_weights("   ") == {}
    assert parse_source_weights("none") == {}

    parsed = parse_source_weights("mose:2.5, davis:1.5, autolabel:1.5")
    assert parsed == {"mose": 2.5, "davis": 1.5, "autolabel": 1.5}

    # Exact match beats prefix match; family aliases resolve cleanly
    sw = parse_source_weights("mose:2.5,davis:1.5,autolabel:1.5,autolabel_4k:3.0")
    assert resolve_source_weight_multiplier("mose", sw) == (2.5, "mose")
    assert resolve_source_weight_multiplier("davis17", sw) == (1.5, "davis")
    assert resolve_source_weight_multiplier("autolabel_v2", sw) == (1.5, "autolabel")
    assert resolve_source_weight_multiplier("autolabel_video", sw) == (1.5, "autolabel")
    assert resolve_source_weight_multiplier("autolabel_unified", sw) == (1.5, "autolabel")
    assert resolve_source_weight_multiplier("autolabel_4k", sw) == (3.0, "autolabel_4k")
    assert resolve_source_weight_multiplier("ytvos19", sw) == (1.0, None)

    assert parse_source_weights({"MOSE": 2.5, "davis": 0.0}) == {"mose": 2.5, "davis": 0.0}

    for bad in (
        "mose",
        ":2.5",
        "mose:abc",
        "mose:-0.1",
        "mose:nan",
        "mose:inf",
        "mose:1.0,MOSE:2.0",
        "mose:1.0,,davis:1.5",
    ):
        with pytest.raises(ValueError):
            parse_source_weights(bad)


def test_wave16_distributed_weighted_sampler_ddp_determinism_zero_weight_and_distribution() -> None:
    # Include zero weights at first, middle, and last slots to stress CDF boundaries!
    weights = [0.0, 2.5, 0.0, 1.5, 1.0, 0.0]
    n_draws = 40000
    s_r0 = DistributedWeightedSampler(weights, num_samples=n_draws, num_replicas=4, rank=0, seed=77, drop_last=True)
    s_r1 = DistributedWeightedSampler(weights, num_samples=n_draws, num_replicas=4, rank=1, seed=77, drop_last=True)
    s_r2 = DistributedWeightedSampler(weights, num_samples=n_draws, num_replicas=4, rank=2, seed=77, drop_last=True)
    s_r3 = DistributedWeightedSampler(weights, num_samples=n_draws, num_replicas=4, rank=3, seed=77, drop_last=True)
    s_all = DistributedWeightedSampler(weights, num_samples=n_draws, num_replicas=1, rank=0, seed=77, drop_last=True)

    assert len(s_r0) == len(s_r1) == len(s_r2) == len(s_r3) == n_draws // 4

    # Verify zero global RNG mutation
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    py_ref = random.random()
    np_ref = float(np.random.rand())
    th_ref = float(torch.rand(()).item())

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    idx_all = list(s_all)
    idx_ranks = [list(s) for s in (s_r0, s_r1, s_r2, s_r3)]
    assert random.random() == py_ref
    assert float(np.random.rand()) == np_ref
    assert float(torch.rand(()).item()) == th_ref

    # Exact strided DDP sharding parity with global sequence
    for r in range(4):
        assert idx_ranks[r] == idx_all[r::4]

    # Determinism across repeated iterations + epoch diversity
    assert list(s_r0) == idx_ranks[0]
    s_r0.set_epoch(1)
    idx_r0_ep1 = list(s_r0)
    assert idx_r0_ep1 != idx_ranks[0]

    # Exact zero probability on zero-weight indices & empirical match to analytical probabilities
    counts = Counter(idx_all)
    assert counts[0] == 0 and counts[2] == 0 and counts[5] == 0
    total_w = sum(weights)
    for idx_i, w_i in ((1, 2.5), (3, 1.5), (4, 1.0)):
        emp = counts[idx_i] / float(n_draws)
        exp = w_i / total_w
        assert abs(emp - exp) < 0.008, f"idx={idx_i}: emp={emp:.4f} vs exp={exp:.4f}"

    with pytest.raises(ValueError):
        DistributedWeightedSampler([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        DistributedWeightedSampler([1.0, -0.5])


def test_wave16_source_weights_legacy_parity_and_real_v2_manifest_shares(tmp_path: Path) -> None:
    mpath = _make_multi_source_manifest(tmp_path)
    ds_a = VOSTrainClipDataset(mpath, data_root=tmp_path, clip_len=6, crop_hw=(64, 96), seed=42)
    ds_b = VOSTrainClipDataset(mpath, data_root=tmp_path, clip_len=6, crop_hw=(64, 96), seed=42)

    # Empty source_weights -> bit-for-bit identical batches and zero extra RNG draws
    dl_legacy = build_train_dataloader(
        mpath, data_root=tmp_path, clip_len=6, crop_hw=(64, 96), batch_size=2, num_workers=0, seed=42
    )
    dl_empty = build_train_dataloader(
        mpath,
        data_root=tmp_path,
        clip_len=6,
        crop_hw=(64, 96),
        source_weights="",
        batch_size=2,
        num_workers=0,
        seed=42,
    )
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    b_leg = next(iter(dl_legacy))
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    b_emp = next(iter(dl_empty))
    assert torch.equal(b_leg["frames"], b_emp["frames"])
    assert torch.equal(b_leg["masks"], b_emp["masks"])
    assert b_leg["uid"] == b_emp["uid"]

    # Typo key rejected cleanly; all-zero rejected cleanly
    with pytest.raises(ValueError, match="matched no dataset"):
        ds_a.compute_sample_weights("mosee:2.5")
    with pytest.raises(ValueError, match="zero total"):
        ds_a.compute_sample_weights("davis:0,mose:0,ytvos:0,autolabel:0")

    # Verify analytical shares match exact weighted pool math
    w_t, mults, shares = ds_b.compute_sample_weights("mose:2.5,davis:1.5,autolabel:1.5")
    assert w_t.shape == (len(ds_b),)
    assert mults["mose"] == 2.5 and mults["davis17"] == 1.5
    assert mults["autolabel_v2"] == 1.5 and mults["autolabel_4k"] == 1.5
    assert mults["ytvos19"] == 1.0
    assert math.isclose(sum(shares.values()), 1.0, rel_tol=1e-9)

    # Real train_distill_v2_clips.json verification (29,460 clips; strictly training split!)
    if REAL_V2_MANIFEST.is_file():
        ds_v2 = VOSTrainClipDataset(
            REAL_V2_MANIFEST,
            clip_len=8,
            crop_hw=(384, 640),
            verify_roots=False,
        )
        _, _, base_shares = ds_v2.compute_sample_weights("")
        _, _, mose25_shares = ds_v2.compute_sample_weights("mose:2.5")
        _, _, combo_shares = ds_v2.compute_sample_weights("mose:2.5,davis:1.5,autolabel:1.5")

        assert abs(base_shares["mose"] - (5428.0 / 38378.0)) < 1e-4
        # Exact 2.5x ratio boost of MOSE relative to untouched YTVOS-19!
        base_ratio = base_shares["mose"] / base_shares["ytvos19"]
        boost_ratio = mose25_shares["mose"] / mose25_shares["ytvos19"]
        assert math.isclose(boost_ratio / base_ratio, 2.5, rel_tol=1e-6)
        assert mose25_shares["mose"] > 0.28
        assert combo_shares["mose"] > base_shares["mose"] * 1.5

        # Validation dataset class remains 100% untouched (no source_weights argument)
        import inspect
        assert "source_weights" not in inspect.signature(VOSValVideoDataset.__init__).parameters


def test_wave16_512x896_and_T12_T16_dataset_real_manifest_clips(tmp_path: Path) -> None:
    # Always verify on synthetic manifest + verify on real train_distill_v2_clips.json if present
    mpath = _make_multi_source_manifest(tmp_path, num_frames=20, hw=(128, 224))
    for t_len in (12, 16):
        ds = VOSTrainClipDataset(
            mpath,
            data_root=tmp_path,
            clip_len=t_len,
            crop_hw=(512, 896),
            temporal_stride_mix=True,
            tiny_zoom_prob=0.25,
            scale_jitter_prob=0.25,
            prompt_part_drop_prob=0.15,
            synth_occlusion_prob=0.50,
            seed=42 + t_len,
        )
        random.seed(100 + t_len)
        item = ds[0]
        assert tuple(item["frames"].shape) == (t_len, 3, 512, 896)
        assert tuple(item["masks"].shape) == (t_len, 512, 896)
        assert tuple(item["prompt_masks"].shape) == (t_len, 3, 512, 896)
        assert tuple(item["has_prompt"].shape) == (t_len, 3)
        assert bool(torch.isfinite(item["frames"]).all().item())
        assert bool(item["valid_objects"].any().item())

    if REAL_V2_MANIFEST.is_file():
        for t_len in (12, 16):
            ds_real = VOSTrainClipDataset(
                REAL_V2_MANIFEST,
                clip_len=t_len,
                crop_hw=(512, 896),
                temporal_stride_mix=True,
                tiny_zoom_prob=0.20,
                scale_jitter_prob=0.25,
                prompt_part_drop_prob=0.10,
                synth_occlusion_prob=0.25,
                seed=77 + t_len,
            )
            random.seed(77 + t_len)
            item = ds_real[0]
            assert tuple(item["frames"].shape) == (t_len, 3, 512, 896)
            assert tuple(item["masks"].shape) == (t_len, 512, 896)
            assert bool(torch.isfinite(item["frames"]).all().item())


def test_wave16_sam21_real_offline_512x896_T12_T16_cpu() -> None:
    if not (REAL_HF_CACHE / "hub" / "models--facebook--sam2.1-hiera-large").exists():
        pytest.skip("Offline SAM-2.1 HF cache not present")
    from src.teacher.teacher_wrapper import Sam2VideoTeacher

    teacher = Sam2VideoTeacher(
        device="cpu",
        dtype=torch.float32,
        teacher_hw=(512, 896),
        local_files_only=True,
        cache_dir=str(REAL_HF_CACHE),
        return_high_res_s8=True,
    )
    assert teacher._effective_vision_chunk_size(512, 896) == 32
    x = torch.randn(1, 2, 3, 512, 896, dtype=torch.float32)
    out = teacher.extract_features(x)
    assert tuple(out["feat_4"].shape) == (1, 2, 256, 128, 224)
    assert tuple(out["feat_8"].shape) == (1, 2, 256, 64, 112)
    assert tuple(out["feat_16"].shape) == (1, 2, 256, 32, 56)
    assert tuple(out["high_res_s8"].shape) == (1, 2, 64, 64, 112)
    for k, v in out.items():
        assert bool(torch.isfinite(v).all().item()), f"{k} has non-finite values"


def test_wave16_bs1_grad_accum4_exact_gradient_equivalence_and_ddp_nosync() -> None:
    torch.manual_seed(0)
    b_full, t_len, k_obj, h, w = 4, 12, 2, 128, 224
    frames = torch.randn(b_full, t_len, 3, h, w)
    masks = torch.zeros(b_full, t_len, h, w, dtype=torch.long)
    prompt_masks = torch.zeros(b_full, t_len, k_obj, h, w)
    has_prompt = torch.zeros(b_full, t_len, k_obj, dtype=torch.bool)
    valid_objects = torch.ones(b_full, k_obj, dtype=torch.bool)

    masks[:, :, 20:60, 30:90] = 1
    masks[:, 2:, 70:100, 120:180] = 2
    # Exercise empty-frame calibration on t=5..6 for obj 1 in clip 0
    masks[0, 5:7, 20:60, 30:90] = 0
    # Exercise void-255 safety
    masks[:, :, 0:4, :] = 255
    prompt_masks[:, 0, 0] = (masks[:, 0] == 1).float()
    has_prompt[:, 0, 0] = True
    prompt_masks[:, 2, 1] = (masks[:, 2] == 2).float()
    has_prompt[:, 2, 1] = True

    teacher = _MockVideoTeacher(feature_dims=(64, 64, 64))
    with torch.no_grad():
        t_out_full = teacher(
            images=frames, prompt_masks=prompt_masks, has_prompt=has_prompt, valid_objects=valid_objects
        )

    def _make_setup(linear_exact: bool = False) -> tuple[DistillTrainWrapper, DistillVOSLoss]:
        torch.manual_seed(42)
        student = _ToyVideoVOSForTests()
        proj = FeatureProjectorBank(
            student_dims={"feat_4": 32, "feat_8": 64, "feat_16": 96},
            teacher_dims={"feat_4": 64, "feat_8": 64, "feat_16": 64},
            scales=("feat_4", "feat_8", "feat_16"),
        )
        wrapper = DistillTrainWrapper(student=student, projectors=proj)
        if linear_exact:
            # Pure per-clip additive terms (CE + BCE + AuxPass1 + FeatKD + LogitKD) match bs=4 vs 4x bs=1 identically!
            crit = DistillVOSLoss(
                gt_weight=1.0,
                ce_weight=1.0,
                dice_weight=0.0,
                bce_weight=0.5,
                aux_weight=0.25,
                bootstrapped_top_p=1.0,
                bootstrapped_warmup_steps=0,
                empty_max_logit_weight=0.0,
                boundary_loss_weight=0.0,
                tiny_obj_loss_boost=1.0,
                aux_pass1_weight=0.25,
                aux_pass1_unc_boost=2.0,
                feat_weight=1.5,
                logit_weight=0.5,
                affinity_weight=0.0,
            )
        else:
            # Full Wave-15 loss stack with ALL terms enabled (including EmptyCal + Boundary + TinyBoost + Affinity)
            crit = DistillVOSLoss(
                gt_weight=1.0,
                bootstrapped_top_p=1.0,
                bootstrapped_warmup_steps=0,
                empty_max_logit_weight=0.3,
                boundary_loss_weight=0.25,
                tiny_obj_loss_boost=2.0,
                aux_pass1_weight=0.25,
                aux_pass1_unc_boost=2.0,
                feat_weight=1.5,
                logit_weight=0.5,
                affinity_weight=0.25,
            )
        return wrapper, crit

    # 1. Exact numerical gradient equivalence check between bs=4, ga=1 and bs=1, ga=4!
    w_lin_full, crit_lin_full = _make_setup(linear_exact=True)
    s_lf, p_lf = w_lin_full(frames, prompt_masks, has_prompt, valid_objects, return_aux=True, return_features=True)
    ld_lf = crit_lin_full(
        student_outputs=s_lf,
        target_masks=masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        teacher_outputs=t_out_full,
        projected_student_feats=p_lf,
        step=10,
        progress=0.3,
    )
    ld_lf["loss"].backward()

    w_lin_acc, crit_lin_acc = _make_setup(linear_exact=True)
    lin_acc_loss = 0.0
    for i in range(b_full):
        f_i = frames[i : i + 1]
        m_i = masks[i : i + 1]
        pm_i = prompt_masks[i : i + 1]
        hp_i = has_prompt[i : i + 1]
        vo_i = valid_objects[i : i + 1]
        with torch.no_grad():
            t_i = teacher(images=f_i, prompt_masks=pm_i, has_prompt=hp_i, valid_objects=vo_i)
        s_i, p_i = w_lin_acc(f_i, pm_i, hp_i, vo_i, return_aux=True, return_features=True)
        ld_i = crit_lin_acc(
            student_outputs=s_i,
            target_masks=m_i,
            has_prompt=hp_i,
            valid_objects=vo_i,
            teacher_outputs=t_i,
            projected_student_feats=p_i,
            step=10,
            progress=0.3,
        )
        (ld_i["loss"] / float(b_full)).backward()
        lin_acc_loss += float(ld_i["loss"].item()) / float(b_full)

    assert abs(float(ld_lf["loss"].item()) - lin_acc_loss) < 1e-4
    for (n1, p1), (n2, p2) in zip(w_lin_full.named_parameters(), w_lin_acc.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=2e-4, rtol=1e-3), f"Grad mismatch on {n1}"

    # 2. Full Wave-15 loss stack (Dice + EmptyCal + Boundary + TinyBoost + AuxPass1 + Affinity) B=1 ga=4 safety
    w_full, crit_full = _make_setup(linear_exact=False)
    s_out, p_out = w_full(frames, prompt_masks, has_prompt, valid_objects, return_aux=True, return_features=True)
    ld_full = crit_full(
        student_outputs=s_out,
        target_masks=masks,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        teacher_outputs=t_out_full,
        projected_student_feats=p_out,
        step=10,
        progress=0.3,
    )
    ld_full["loss"].backward()

    w_acc, crit_acc = _make_setup(linear_exact=False)
    loss_acc_sum = 0.0
    for i in range(b_full):
        f_i = frames[i : i + 1]
        m_i = masks[i : i + 1]
        pm_i = prompt_masks[i : i + 1]
        hp_i = has_prompt[i : i + 1]
        vo_i = valid_objects[i : i + 1]
        with torch.no_grad():
            t_i = teacher(images=f_i, prompt_masks=pm_i, has_prompt=hp_i, valid_objects=vo_i)
        s_i, p_i = w_acc(f_i, pm_i, hp_i, vo_i, return_aux=True, return_features=True)
        ld_i = crit_acc(
            student_outputs=s_i,
            target_masks=m_i,
            has_prompt=hp_i,
            valid_objects=vo_i,
            teacher_outputs=t_i,
            projected_student_feats=p_i,
            step=10,
            progress=0.3,
        )
        assert bool(torch.isfinite(ld_i["loss"]).item())
        (ld_i["loss"] / float(b_full)).backward()
        loss_acc_sum += float(ld_i["loss"].item()) / float(b_full)

    # Confirm B=1 runs cleanly with finite grads across ALL parameters & matches bs=4 loss scale
    assert math.isfinite(loss_acc_sum) and loss_acc_sum > 0.0
    for (n1, p1), (n2, p2) in zip(w_full.named_parameters(), w_acc.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        assert bool(torch.isfinite(p2.grad).all().item()), f"Non-finite bs=1 ga=4 grad on {n1}"

    # Verify non-distributed _wrap_ddp_and_compile with will_use_no_sync=True succeeds cleanly
    wrapped = _wrap_ddp_and_compile(
        wrapper=w_acc,
        compile_mode="none",
        compile_fullgraph=False,
        distributed=False,
        local_rank=0,
        ddp_cfg={"static_graph": True, "find_unused_parameters": False},
        will_use_no_sync=True,
    )
    assert wrapped is w_acc


def test_wave16_warmstart_ref_hw_and_window_t_zero_step0_drift(tmp_path: Path) -> None:
    # 1. Verify _infer_warmstart_ref_hw from all 4 metadata sources
    assert _infer_warmstart_ref_hw({"ref_hw": [384, 640]}) == (384, 640)
    assert _infer_warmstart_ref_hw({"config": {"model": {"ref_hw": [448, 768]}}}) == (448, 768)
    assert _infer_warmstart_ref_hw({"config": {"data": {"crop_h": 384, "crop_w": 640}}}) == (384, 640)

    run_dir = tmp_path / "r14_mock_run"
    run_dir.mkdir(parents=True)
    fake_ckpt_path = run_dir / "best.ckpt"
    (run_dir / "resolved_config.json").write_text(
        json.dumps({"data": {"crop_h": 384, "crop_w": 640}, "model": {"arch": "vid_vit5_s8_sprint_discmf_128m"}}),
        encoding="utf-8",
    )
    assert _infer_warmstart_ref_hw({"arch": "vid_vit5_s8_sprint_discmf_128m"}, ckpt_path=fake_ckpt_path) == (384, 640)

    # 2. Verify build_student_model keeps window_t=8 & exact 0.0 Step-0 drift on 512x896 / T=16 warm-start!
    torch.manual_seed(0)
    m_s1 = build_student_model(
        {"arch": "vid_vit5_s8_sprint_discmf_128m", "drop_path_rate": 0.0},
        crop_hw=(384, 640),
        clip_len=8,
    ).eval()
    m_s2 = build_student_model(
        {"arch": "vid_vit5_s8_sprint_discmf_128m", "drop_path_rate": 0.0, "ref_hw": [384, 640]},
        crop_hw=(512, 896),
        clip_len=16,
    ).eval()
    m_s2.load_state_dict(m_s1.state_dict(), strict=True)

    x = torch.randn(1, 12, 3, 128, 128)
    pm = torch.zeros(1, 12, 2, 128, 128)
    pm[:, 0, 0, 20:50, 20:50] = 1.0
    hp = torch.zeros(1, 12, 2, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, False]])
    with torch.no_grad():
        o1 = m_s1(x, pm, hp, vo, return_aux=False, return_features=False)["logits"]
        o2 = m_s2(x, pm, hp, vo, return_aux=False, return_features=False)["logits"]
    assert float((o1 - o2).abs().max().item()) == 0.0

    # 3. Verify Stage-2 step-up config resolves 512x896 + T=12/16 + bs=1, ga=4 cleanly
    s2 = _resolve_stage2_stepup_config(
        {"stage2_img_size": [512, 896], "stage2_num_frames": 12},
        {"stage2_batch_size": 1, "stage2_grad_accum": 4},
        crop_hw=(384, 640),
        clip_len=8,
        batch_size=4,
        grad_accum=1,
        teacher_stop_frac=0.65,
    )
    assert s2["enabled"] is True
    assert s2["crop_hw"] == (512, 896)
    assert s2["clip_len"] == 12
    assert s2["batch_size"] == 1
    assert s2["grad_accum"] == 4


def test_wave16_train_distill_cli_e2e_512x896_T12_bs1_ga4_source_weights_cpu(tmp_path: Path) -> None:
    mpath = _make_multi_source_manifest(tmp_path / "data", num_frames=16, hw=(96, 160))
    cfg = {
        "base": str(REPO_ROOT / "configs" / "base_distill.yaml"),
        "data": {
            "data_root": str(tmp_path / "data"),
            "train_manifest": str(mpath),
            "num_workers": 0,
            "max_objects": 2,
        },
        "model": {"arch": "toy_video_vos", "drop_path_rate": 0.0},
        "teacher": {"enabled": True, "model_id": "mock", "features_only": True, "compile_mode": "none"},
        "ema": {"enabled": True, "variants": [{"name": "swa_85", "mode": "swa_stage2", "start_frac": 0.5}]},
        "train": {
            "bf16": False,
            "compile_mode": "none",
            "log_every": 1,
            "val_every": 0,
            "val_every_sec": 0,
            "save_every": 0,
            "save_every_sec": 0,
        },
        "eval": {"val_davis_manifest": "", "val_mose_manifest": "", "val_ytvos_manifest": ""},
    }
    cfg_path = tmp_path / "w16_cpu_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_dir = tmp_path / "run_w16_smoke"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "src.train_distill",
        "--config",
        str(cfg_path),
        "--run-dir",
        str(run_dir),
        "--img-size",
        "512",
        "896",
        "--num-frames",
        "12",
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--source-weights",
        "mose:2.5,davis:1.5,autolabel:1.5",
        "--synth-occlusion-prob",
        "0.25",
        "--aux-pass1-weight",
        "0.25",
        "--teacher-stop-frac",
        "0.50",
        "--total-steps",
        "2",
        "--time-budget-sec",
        "0",
        "--no-resume",
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps_completed"] == 2
    assert summary["nan_skips"] == 0
    assert summary["crop_hw"] == [512, 896]
    assert summary["clip_len"] == 12
    assert summary["batch_size"] == 1
    assert summary["grad_accum"] == 4
    assert summary["window_t"] == 8
    assert summary["source_weights"] == {"mose": 2.5, "davis": 1.5, "autolabel": 1.5}
    assert isinstance(summary["source_sampling_shares"], dict)
    assert math.isclose(sum(summary["source_sampling_shares"].values()), 1.0, rel_tol=1e-4)
    assert summary["total_clips_seen"] == 8  # 2 steps * (bs=1 * ga=4 * world=1)


def test_wave16_model_soup_uniform_weighted_fp64_dtype_and_non_float(tmp_path: Path) -> None:
    sd1 = {
        "w_f32": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        "w_bf16": torch.tensor([10.0, 20.0], dtype=torch.bfloat16),
        "w_f16": torch.tensor([0.5, 1.5], dtype=torch.float16),
        "num_batches_tracked": torch.tensor(100, dtype=torch.int64),
        "flag_buf": torch.tensor([True, False], dtype=torch.bool),
    }
    sd2 = {
        "w_f32": torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32),
        "w_bf16": torch.tensor([30.0, 40.0], dtype=torch.bfloat16),
        "w_f16": torch.tensor([2.5, 3.5], dtype=torch.float16),
        "num_batches_tracked": torch.tensor(250, dtype=torch.int64),
        "flag_buf": torch.tensor([False, True], dtype=torch.bool),
    }
    p1 = tmp_path / "c1.ckpt"
    p2 = tmp_path / "c2.ckpt"
    torch.save({"arch": "toy_arch", "ref_hw": [384, 640], "window_t": 8, "ema_model": sd1, "model": sd1}, p1)
    torch.save({"arch": "toy_arch", "ref_hw": [384, 640], "window_t": 8, "ema_model": sd2, "model": sd2}, p2)

    soup_u = build_uniform_soup([p1, p2])
    assert soup_u["arch"] == "toy_arch"
    assert soup_u["best_ema"] == "model_soup"
    assert soup_u["ref_hw"] == [384, 640]
    assert soup_u["window_t"] == 8
    out_u = soup_u["ema_model"]
    assert out_u["w_f32"].dtype == torch.float32
    assert out_u["w_bf16"].dtype == torch.bfloat16
    assert out_u["w_f16"].dtype == torch.float16
    assert out_u["num_batches_tracked"].dtype == torch.int64
    assert out_u["flag_buf"].dtype == torch.bool
    assert torch.allclose(out_u["w_f32"], torch.tensor([3.0, 4.0, 5.0]))
    assert torch.allclose(out_u["w_bf16"].float(), torch.tensor([20.0, 30.0]))
    assert torch.allclose(out_u["w_f16"].float(), torch.tensor([1.5, 2.5]))

    # Weighted soup (0.25 vs 0.75) + non_float_mode="highest_weight" selects ckpt2's int buffer!
    soup_w = build_uniform_soup([p1, p2], weights=[1.0, 3.0], non_float_mode="highest_weight")
    assert torch.allclose(soup_w["ema_model"]["w_f32"], torch.tensor([4.0, 5.0, 6.0]))
    assert int(soup_w["ema_model"]["num_batches_tracked"].item()) == 250
    assert soup_w["soup_metadata"]["normalized_weights"] == [0.25, 0.75]

    # non_float_mode="max" takes elementwise max across integer counters
    out_max, _ = average_state_dicts([sd1, sd2], weights=[0.9, 0.1], non_float_mode="max")
    assert int(out_max["num_batches_tracked"].item()) == 250


def test_wave16_model_soup_alias_reconciliation_and_corrupted_alias_defense(tmp_path: Path) -> None:
    m1 = _AliasedToyModule()
    m2 = _AliasedToyModule()
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(2.0)
        for p in m2.parameters():
            p.fill_(6.0)

    # Intentionally corrupt BOTH `feature_encoder.backbone.*` AND `feature_encoder.neck.*` alias keys + wrapper prefixes!
    sd1 = {f"_orig_mod.{k}": v.clone() for k, v in m1.state_dict().items()}
    sd2 = {f"module.{k}": v.clone() for k, v in m2.state_dict().items()}
    for k in list(sd1.keys()):
        if ("feature_encoder.backbone." in k or "feature_encoder.neck." in k) and sd1[k].is_floating_point():
            sd1[k] = torch.full_like(sd1[k], 999.0)
    for k in list(sd2.keys()):
        if ("feature_encoder.backbone." in k or "feature_encoder.neck." in k) and sd2[k].is_floating_point():
            sd2[k] = torch.full_like(sd2[k], -777.0)

    p1 = tmp_path / "a1.ckpt"
    p2 = tmp_path / "a2.ckpt"
    torch.save({"arch": "aliased_toy", "ema_model": sd1}, p1)
    torch.save({"arch": "aliased_toy", "ema_model": sd2}, p2)

    # Both model-free (model=None) AND model-guided souping must ignore corrupted backbone & neck aliases!
    for ref_m in (None, _AliasedToyModule()):
        soup = build_uniform_soup([p1, p2], model=ref_m)
        s_sd = soup["ema_model"]
        max_diff, n_pairs = verify_alias_parity(s_sd, model=_AliasedToyModule())
        assert n_pairs > 0
        assert max_diff == 0.0
        assert soup["soup_metadata"]["max_alias_diff"] == 0.0
        assert torch.allclose(s_sd["backbone.0.weight"], torch.full_like(s_sd["backbone.0.weight"], 4.0))
        assert torch.allclose(
            s_sd["feature_encoder.backbone.0.weight"],
            torch.full_like(s_sd["feature_encoder.backbone.0.weight"], 4.0),
        )
        assert torch.allclose(s_sd["neck.weight"], torch.full_like(s_sd["neck.weight"], 4.0))
        assert torch.allclose(
            s_sd["feature_encoder.neck.weight"],
            torch.full_like(s_sd["feature_encoder.neck.weight"], 4.0),
        )
        m_load = _AliasedToyModule()
        m_load.load_state_dict(s_sd, strict=True)
        assert torch.allclose(m_load.backbone[0].weight, torch.full_like(m_load.backbone[0].weight, 4.0))
        assert torch.allclose(m_load.neck.weight, torch.full_like(m_load.neck.weight, 4.0))

    # Real 128M model-free (model=None) regression: poison ALL feature_encoder.backbone.* AND feature_encoder.neck.*!
    real_m = build_student_model(
        {"arch": "vid_vit5_s8_sprint_discmf_128m", "drop_path_rate": 0.0},
        crop_hw=(384, 640),
        clip_len=8,
    )
    rsd1 = {k: v.detach().cpu().clone() for k, v in real_m.state_dict().items()}
    rsd2 = {k: v.detach().cpu().clone() for k, v in real_m.state_dict().items()}
    n_poisoned_neck = 0
    for k in list(rsd1.keys()):
        if k.startswith("feature_encoder.neck.") and rsd1[k].is_floating_point():
            rsd1[k] = torch.full_like(rsd1[k], 500.0)
            rsd2[k] = torch.full_like(rsd2[k], -500.0)
            n_poisoned_neck += 1
        elif k.startswith("feature_encoder.backbone.") and rsd1[k].is_floating_point():
            rsd1[k] = torch.full_like(rsd1[k], 777.0)
    assert n_poisoned_neck > 0
    avg_sd, avg_stats = average_state_dicts([rsd1, rsd2], model=None)
    max_real_diff, n_real_pairs = verify_alias_parity(avg_sd, model=real_m)
    assert max_real_diff == 0.0
    assert avg_stats["num_reconciled_aliases"] == n_real_pairs
    assert n_real_pairs >= 570


def test_wave16_model_soup_validation_guards_arch_shape_keys_nan(tmp_path: Path) -> None:
    base_sd = {"w": torch.ones(4, 4)}
    p_ok = tmp_path / "ok.ckpt"
    p_arch = tmp_path / "diff_arch.ckpt"
    p_shape = tmp_path / "diff_shape.ckpt"
    p_keys = tmp_path / "diff_keys.ckpt"
    p_nan = tmp_path / "nan.ckpt"

    torch.save({"arch": "arch_a", "ema_model": base_sd}, p_ok)
    torch.save({"arch": "arch_b", "ema_model": base_sd}, p_arch)
    torch.save({"arch": "arch_a", "ema_model": {"w": torch.ones(4, 5)}}, p_shape)
    torch.save({"arch": "arch_a", "ema_model": {"w": torch.ones(4, 4), "extra": torch.zeros(2)}}, p_keys)
    nan_t = torch.ones(4, 4)
    nan_t[0, 0] = float("nan")
    torch.save({"arch": "arch_a", "ema_model": {"w": nan_t}}, p_nan)

    with pytest.raises(ValueError, match="at least 2"):
        build_uniform_soup([p_ok])
    with pytest.raises(ValueError, match="Incompatible checkpoint architectures"):
        build_uniform_soup([p_ok, p_arch], verify_arch=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        build_uniform_soup([p_ok, p_shape])
    with pytest.raises(ValueError, match="key mismatch"):
        build_uniform_soup([p_ok, p_keys])
    with pytest.raises(ValueError, match="Non-finite"):
        build_uniform_soup([p_ok, p_nan])
    with pytest.raises(ValueError, match="positive sum"):
        build_uniform_soup([p_ok, p_ok], weights=[0.0, 0.0])


def test_wave16_model_soup_greedy_soup_selection_and_trace(tmp_path: Path) -> None:
    # Optimum at w* = [0.0, 0.0].
    # c0 = [1.0, 0.0] (score -1.0), c1 = [-0.8, 0.2] (score -0.68), c2 = [-0.2, -0.2] (score -0.08)
    # avg(c2, c1) = [-0.5, 0.0] (score -0.25 -> worse than c2 alone? Let's craft clear synergy!)
    # Let optimum be [0.0, 0.0]:
    #   c0 = [ 1.0,  0.0] -> score -1.00
    #   c1 = [-1.0,  0.2] -> score -1.04
    #   c2 = [ 0.0, -0.3] -> score -0.09 (best individual, sorted first? No, make c0 & c1 complementary!)
    # Better:
    #   c0 = [ 0.6,  0.6] -> ||w||^2 = 0.72 -> score = -0.72 (rank #1)
    #   c1 = [-0.6,  0.4] -> ||w||^2 = 0.52 -> wait, let's sort scores explicitly:
    #   c0 = [ 0.5,  0.5] -> score = -0.50 (best individual!)
    #   c1 = [-0.4, -0.5] -> score = -0.41 -> even better, put c1 first:
    #   Let target w* = [0, 0], score(w) = -||w||_2^2:
    #     cA = [ 0.4,  0.3] -> -0.25 (best individual)
    #     cB = [-0.4,  0.3] -> -0.25 -> avg(cA, cB) = [0.0, 0.3] -> -0.09 (IMPROVES!)
    #     cC = [ 0.0, -0.6] -> -0.36 -> avg(cA, cB, cC) = [0.0, 0.0] -> 0.00 (IMPROVES!)
    #     cBad = [5.0, 5.0] -> -50.0 -> avg(cA, cB, cC, cBad) = [1.25, 1.25] -> -3.125 (REJECTED!)
    vecs = [
        ("cA", [0.4, 0.3]),
        ("cB", [-0.4, 0.3]),
        ("cC", [0.0, -0.6]),
        ("cBad", [5.0, 5.0]),
    ]
    paths: List[Path] = []
    for name, v in vecs:
        p = tmp_path / f"{name}.ckpt"
        torch.save({"arch": "toy_opt", "ema_model": {"w": torch.tensor(v, dtype=torch.float32)}}, p)
        paths.append(p)

    def _score_fn(sd: Dict[str, torch.Tensor]) -> float:
        w = sd["w"].float()
        return -float((w * w).sum().item())

    soup_ckpt, trace = build_greedy_soup(paths, _score_fn)
    sm = soup_ckpt["soup_metadata"]
    assert sm["method"] == "greedy"
    assert len(sm["checkpoints"]) == 3
    assert str(tmp_path / "cBad.ckpt") not in sm["checkpoints"]
    assert abs(sm["best_score"] - 0.0) < 1e-6
    assert torch.allclose(soup_ckpt["ema_model"]["w"], torch.zeros(2), atol=1e-6)
    assert len(trace) == 4
    assert trace[-1]["accepted"] is False
    assert trace[-1]["checkpoint"].endswith("cBad.ckpt")


def test_wave16_model_soup_cli_atomic_and_real_128m_strict_load(tmp_path: Path) -> None:
    torch.manual_seed(0)
    m = build_student_model(
        {"arch": "vid_vit5_s8_sprint_discmf_128m", "drop_path_rate": 0.0},
        crop_hw=(384, 640),
        clip_len=8,
    )
    sd1 = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    sd2 = {k: (v.detach().cpu().clone() + 0.02 if v.is_floating_point() else v.detach().cpu().clone()) for k, v in m.state_dict().items()}
    # Corrupt alias keys in sd2 to prove CLI reconciles all 570 alias pairs!
    for k in list(sd2.keys()):
        if k.startswith("feature_encoder.backbone.") and sd2[k].is_floating_point():
            sd2[k] = torch.full_like(sd2[k], 1234.0)

    p1 = tmp_path / "m1.ckpt"
    p2 = tmp_path / "m2.ckpt"
    out_p = tmp_path / "soup_out.ckpt"
    save_checkpoint_atomic({"arch": "vid_vit5_s8_sprint_discmf_128m", "ref_hw": [384, 640], "window_t": 8, "ema_model": sd1}, p1)
    save_checkpoint_atomic({"arch": "vid_vit5_s8_sprint_discmf_128m", "ref_hw": [384, 640], "window_t": 8, "ema_model": sd2}, p2)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "src.optim.model_soup",
        "--ckpts",
        str(p1),
        str(p2),
        "--weights",
        "0.6",
        "0.4",
        "--out",
        str(out_p),
        "--verify-model",
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
    assert out_p.is_file()
    assert not list(tmp_path.glob("*.tmp.*"))

    loaded = torch.load(out_p, map_location="cpu", weights_only=False)
    assert loaded["arch"] == "vid_vit5_s8_sprint_discmf_128m"
    assert loaded["ref_hw"] == [384, 640]
    assert loaded["window_t"] == 8
    assert loaded["soup_metadata"]["max_alias_diff"] == 0.0
    assert loaded["soup_metadata"]["num_reconciled_aliases"] >= 500
    # Verify exact 0.6*sd1 + 0.4*(sd1+0.02) = sd1 + 0.008 on both canonical and aliased key!
    k_c = "backbone.stem.weight"
    if k_c not in loaded["ema_model"]:
        k_c = next(k for k in loaded["ema_model"] if k.startswith("backbone.") and loaded["ema_model"][k].is_floating_point())
    k_a = "feature_encoder." + k_c
    assert torch.allclose(loaded["ema_model"][k_c], sd1[k_c] + 0.008, atol=1e-5)
    assert torch.equal(loaded["ema_model"][k_c], loaded["ema_model"][k_a])


def test_wave16_model_soup_real_128m_self_soup_exact_identity(tmp_path: Path) -> None:
    if REAL_R14_CKPT.is_file():
        target_ckpt = REAL_R14_CKPT
    else:
        torch.manual_seed(0)
        m = build_student_model(
            {"arch": "vid_vit5_s8_mfcorr16_128m", "drop_path_rate": 0.0},
            crop_hw=(384, 640),
            clip_len=8,
        )
        sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        target_ckpt = tmp_path / "self_soup_128m.ckpt"
        save_checkpoint_atomic(
            {"arch": "vid_vit5_s8_mfcorr16_128m", "ref_hw": [384, 640], "window_t": 8, "ema_model": sd},
            target_ckpt,
        )

    orig_ckpt = torch.load(target_ckpt, map_location="cpu", weights_only=False)
    orig_sd, _, _ = extract_checkpoint_state_dict(orig_ckpt, source="ema_model")
    rec_orig, n_pairs = reconcile_aliased_state_dict(orig_sd)

    soup_ckpt = build_uniform_soup([target_ckpt, target_ckpt], weights=[0.5, 0.5])
    soup_sd = soup_ckpt["ema_model"]
    assert soup_ckpt["arch"] == orig_ckpt["arch"]
    assert soup_ckpt["soup_metadata"]["num_reconciled_aliases"] == n_pairs
    assert soup_ckpt["soup_metadata"]["max_alias_diff"] == 0.0
    max_diff = 0.0
    for k, v in rec_orig.items():
        if v.is_floating_point():
            d = float((soup_sd[k].float() - v.float()).abs().max().item())
            max_diff = max(max_diff, d)
        else:
            assert torch.equal(soup_sd[k], v)
    assert max_diff == 0.0, f"Expected exact 0.0 self-soup identity, got {max_diff}"
