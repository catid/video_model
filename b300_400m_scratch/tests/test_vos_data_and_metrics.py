"""Unit, invariance, leakage, sync, and memmap throughput tests for VOS data & metrics."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from second_opt.vos.data import (
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    FixedVOSValidationLoader,
    VOSBatchPrefetcher,
    VOSDataset,
    VOSMemmapDataset,
    compute_file_sha256,
    gpu_vos_augment,
    pack_bitmasks,
    unpack_bitmasks_np,
    unpack_bitmasks_torch,
    verify_manifest_sha256,
)
from second_opt.vos.metrics import (
    VOSLoss,
    VOSMetricAccumulator,
    compute_boundary_f1,
    compute_jaccard,
    compute_vos_frame_jf_torch,
    compute_vos_jf_metrics,
    evaluate_clip_jf,
    seg2bmap,
    seg2bmap_torch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_vos_cache as bvc  # noqa: E402
import sync_vos_dataset as svd  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact VOS Metrics (J, F, J&F, t=0 exclusion, occlusion, reappearance)
# ---------------------------------------------------------------------------


def test_jaccard_and_boundary_f1_exact_synthetic() -> None:
    h, w = 128, 128
    gt = np.zeros((h, w), dtype=bool)
    gt[32:96, 32:96] = True

    # Identical -> J = 1.0, F = 1.0
    assert compute_jaccard(gt, gt) == pytest.approx(1.0)
    assert compute_boundary_f1(gt, gt) == pytest.approx(1.0)

    # Disjoint -> J = 0.0, F = 0.0
    disjoint = np.zeros((h, w), dtype=bool)
    disjoint[0:16, 0:16] = True
    assert compute_jaccard(disjoint, gt) == pytest.approx(0.0)
    assert compute_boundary_f1(disjoint, gt) == pytest.approx(0.0)

    # Half horizontal overlap on 64x64 square -> inter = 32*64, union = 96*64 -> J = 1/3
    shifted_half = np.zeros((h, w), dtype=bool)
    shifted_half[32:96, 64:128] = True
    assert compute_jaccard(shifted_half, gt) == pytest.approx(1.0 / 3.0, abs=1e-6)

    # 1-pixel shift is well inside bound_th=0.008 * diag(128,128) = ceil(1.45) = 2 px -> F = 1.0
    shifted_1px = np.zeros((h, w), dtype=bool)
    shifted_1px[33:97, 33:97] = True
    assert compute_boundary_f1(shifted_1px, gt, bound_th=0.008) == pytest.approx(1.0)
    assert compute_jaccard(shifted_1px, gt) < 1.0

    # Empty handling (official DAVIS/SA-V convention)
    empty = np.zeros((h, w), dtype=bool)
    assert compute_jaccard(empty, empty) == pytest.approx(1.0)
    assert compute_boundary_f1(empty, empty) == pytest.approx(1.0)
    assert compute_jaccard(empty, gt) == pytest.approx(0.0)
    assert compute_boundary_f1(empty, gt) == pytest.approx(0.0)
    assert compute_jaccard(gt, empty) == pytest.approx(0.0)
    assert compute_boundary_f1(gt, empty) == pytest.approx(0.0)

    # seg2bmap non-empty interior vs empty
    bmap = seg2bmap(gt)
    assert bmap.sum() > 0
    assert not bmap[50, 50]  # strict interior is not boundary


def test_metrics_strictly_exclude_t0_prompt_frame() -> None:
    t, h, w = 8, 64, 64
    gt = np.zeros((t, h, w), dtype=bool)
    gt[:, 16:48, 16:48] = True

    # Case A: Corrupt t=0 completely (0 overlap), perfect t=1..7 -> must score 1.0!
    pred_bad_t0 = gt.copy()
    pred_bad_t0[0] = False
    res_a = evaluate_clip_jf(pred_bad_t0, gt, exclude_first_frame=True)
    assert res_a.n_eval_frames == t - 1
    assert res_a.j_mean == pytest.approx(1.0)
    assert res_a.f_mean == pytest.approx(1.0)
    assert res_a.jf_mean == pytest.approx(1.0)

    # Case B: Perfect t=0, completely wrong t=1..7 -> must score 0.0!
    pred_only_t0 = np.zeros_like(gt)
    pred_only_t0[0] = gt[0]
    res_b = evaluate_clip_jf(pred_only_t0, gt, exclude_first_frame=True)
    assert res_b.j_mean == pytest.approx(0.0)
    assert res_b.f_mean == pytest.approx(0.0)
    assert res_b.jf_mean == pytest.approx(0.0)

    # Case C: Verify accumulator also excludes t=0 and aggregates per-dataset macro J&F
    acc = VOSMetricAccumulator(["davis2017", "sav"])
    logits = np.where(np.stack([pred_bad_t0, pred_only_t0], axis=0), 5.0, -5.0).astype(np.float32)
    gts = np.stack([gt, gt], axis=0).astype(np.float32)
    acc.update_batch(logits[:, :, None], gts[:, :, None], [0, 1], from_logits=True)
    summary = acc.summarize()
    assert summary["per_dataset"]["davis2017"]["JF"] == pytest.approx(1.0)
    assert summary["per_dataset"]["sav"]["JF"] == pytest.approx(0.0)
    assert summary["macro_JF"] == pytest.approx(0.5)
    assert summary["J_and_F"] == pytest.approx(0.5)
    assert summary["DAVIS17"] == pytest.approx(1.0)
    assert summary["SA-V"] == pytest.approx(0.0)

    # One-shot helper parity
    one_shot = compute_vos_jf_metrics(
        logits[:, :, None],
        gts[:, :, None],
        dataset_ids=[0, 1],
        dataset_names=["davis2017", "sav"],
        from_logits=True,
    )
    assert one_shot["J_and_F"] == pytest.approx(0.5)
    assert one_shot["DAVIS17"] == pytest.approx(1.0)
    assert one_shot["SA-V"] == pytest.approx(0.0)
    assert VOSDataset is VOSMemmapDataset
    assert VOSBatchPrefetcher is AsyncVOSBatchPrefetcher


def test_metrics_occlusion_and_reappearance() -> None:
    t, h, w = 6, 64, 64
    gt = np.zeros((t, h, w), dtype=bool)
    gt[0, 10:30, 10:30] = True
    gt[1, 10:30, 10:30] = True
    # frames 2, 3 occluded (empty)
    gt[4, 20:40, 20:40] = True  # reappears!
    gt[5, 20:40, 20:40] = True

    pred = gt.copy()
    # Predict empty on frame 4 (missed reappearance -> J=0 on f4, FN=1)
    pred[4] = False

    res = evaluate_clip_jf(pred, gt, exclude_first_frame=True)
    assert res.reappear_count == 2
    assert res.reappear_j_sum == pytest.approx(1.0)  # 0.0 on f4 + 1.0 on f5
    assert res.occ_tp == 2  # f1, f5
    assert res.occ_tn == 2  # f2, f3
    assert res.occ_fn == 1  # f4
    assert res.occ_fp == 0


def test_torch_conv2d_contour_f_and_accumulator_exact_parity() -> None:
    """Verify FP32 `F.conv2d` contour-F & `VOSMetricAccumulator` match CPU `cv2` to <1e-12 (CPU & CUDA)."""
    rng = np.random.default_rng(1234)
    bsz, t_len, h, w = 5, 8, 128, 128
    gt = np.zeros((bsz, t_len, h, w), dtype=bool)
    pred = np.zeros((bsz, t_len, h, w), dtype=bool)

    # Clip 0: moving rectangle with boundary touching edges + occlusion & reappearance
    for t in range(t_len):
        if t not in (3, 4):
            gt[0, t, 0 : 40 + 2 * t, 0 : 45 + t] = True
        if t not in (3, 5):
            pred[0, t, 0 : 41 + 2 * t, 1 : 46 + t] = True
    # Clip 1: full-frame all-True edge case + empty frame edge case
    gt[1, :, :, :] = True
    pred[1, :, :, :] = True
    pred[1, 2, :, :] = False
    gt[1, 5, :, :] = False
    pred[1, 5, :, :] = False
    # Clip 2: random blobs / noisy contours
    for t in range(t_len):
        y0, x0 = int(rng.integers(5, 70)), int(rng.integers(5, 70))
        gt[2, t, y0 : y0 + 35, x0 : x0 + 40] = True
        pred[2, t, max(0, y0 - 2) : y0 + 34, max(0, x0 - 1) : x0 + 42] = True
        gt[2, t, 120:128, 120:128] = True  # touches bottom-right border!
        pred[2, t, 121:128, 119:128] = True
    # Clip 3: single-pixel corner masks
    gt[3, :, 0, 0] = True
    pred[3, :, 0, 1] = True
    # Clip 4: marked as pad -> must be skipped identically
    gt[4, :, 10:50, 10:50] = True

    valid = np.ones((bsz, t_len), dtype=bool)
    valid[0, 6] = False
    is_pad = np.array([False, False, False, False, True], dtype=bool)
    ds_ids = [0, 1, 2, 0, 1]
    ds_names = ["davis2017", "sav", "lvos_v2"]
    occ_logits = rng.standard_normal((bsz, t_len, 1)).astype(np.float32)
    pred_logits = np.where(pred, 4.0, -4.0).astype(np.float32)[:, :, None]
    gt_f32 = gt.astype(np.float32)[:, :, None]

    # 1. Exact bit-for-bit seg2bmap_torch parity on CPU
    for b in range(bsz):
        for t in range(t_len):
            b_cpu = seg2bmap(gt[b, t])
            b_t = seg2bmap_torch(torch.from_numpy(gt[b, t])).numpy()
            assert np.array_equal(b_cpu, b_t)

    # 2. Exact CPU reference accumulator (`cv2.dilate`)
    acc_cpu = VOSMetricAccumulator(ds_names, use_gpu_metrics=False)
    acc_cpu.update_batch(
        pred_logits,
        gt_f32,
        ds_ids,
        valid_frame_mask=valid,
        occ_logits=occ_logits,
        is_pad=is_pad,
        from_logits=True,
    )
    sum_cpu = acc_cpu.summarize()

    # 3. Exact torch FP32 F.conv2d parity on CPU (and CUDA under BF16 autocast when GPU available!)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        p_t = torch.from_numpy(pred).to(dev)
        g_t = torch.from_numpy(gt).to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            j_t, f_t, _, _ = compute_vos_frame_jf_torch(p_t, g_t, bound_th=0.008)
        j_np = j_t.cpu().numpy()
        f_np = f_t.cpu().numpy()
        max_j_err = 0.0
        max_f_err = 0.0
        for b in range(bsz):
            for t in range(t_len):
                max_j_err = max(max_j_err, abs(j_np[b, t] - compute_jaccard(pred[b, t], gt[b, t])))
                max_f_err = max(max_f_err, abs(f_np[b, t] - compute_boundary_f1(pred[b, t], gt[b, t], bound_th=0.008)))
        assert max_j_err < 1e-12, f"J mismatch on {dev}: {max_j_err}"
        assert max_f_err < 1e-12, f"F mismatch on {dev}: {max_f_err}"

        if dev.type == "cuda":
            # Verify compute_boundary_f1 direct CUDA tensor path too
            f_direct = compute_boundary_f1(p_t[2, 1], g_t[2, 1], bound_th=0.008)
            assert abs(f_direct - compute_boundary_f1(pred[2, 1], gt[2, 1], bound_th=0.008)) < 1e-12

            # Verify VOSMetricAccumulator full GPU path under BF16 autocast matches CPU summary identically!
            acc_gpu = VOSMetricAccumulator(ds_names, use_gpu_metrics=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc_gpu.update_batch(
                    torch.from_numpy(pred_logits).to(dev, dtype=torch.bfloat16),
                    torch.from_numpy(gt_f32).to(dev),
                    torch.tensor(ds_ids, device=dev),
                    valid_frame_mask=torch.from_numpy(valid).to(dev),
                    occ_logits=torch.from_numpy(occ_logits).to(dev, dtype=torch.bfloat16),
                    is_pad=torch.from_numpy(is_pad).to(dev),
                    from_logits=True,
                )
            sum_gpu = acc_gpu.summarize()
            for k in ("J", "F", "J_and_F", "micro_J", "micro_F", "micro_JF", "early_JF", "late_JF", "occ_acc", "occ_f1", "reappear_J", "DAVIS17", "SA-V", "LVOS_v2"):
                assert sum_gpu[k] == pytest.approx(sum_cpu[k], abs=1e-12), f"Summary key {k} mismatch: {sum_gpu[k]} vs {sum_cpu[k]}"
            assert sum_gpu["total_clips"] == sum_cpu["total_clips"] == 4
            assert sum_gpu["reappear_frames"] == sum_cpu["reappear_frames"]


# ---------------------------------------------------------------------------
# 2. VOSLoss FP32 Stability, Exact Ignore-Pixel & Gap-Frame Zero-Gradient
# ---------------------------------------------------------------------------


def test_vos_loss_strict_ignore_and_gap_zero_grad() -> None:
    torch.manual_seed(0)
    b, t, h, w = 2, 5, 32, 32
    logits = torch.randn((b, t, 1, h, w), dtype=torch.float32, requires_grad=True)
    occ_logits = torch.randn((b, t, 1), dtype=torch.float32, requires_grad=True)
    targets = (torch.rand((b, t, 1, h, w)) > 0.6).float()

    # Frame t=2 of sample 0 is a supervision gap (valid=False)
    valid = torch.ones((b, t), dtype=torch.bool)
    valid[0, 2] = False

    # Spatial region [0:16, 0:16] on sample 1, frame 3 is ignored (tier="ignore")
    ignore = torch.zeros((b, t, 1, h, w), dtype=torch.bool)
    ignore[1, 3, 0, 0:16, 0:16] = True

    # Multi-scale auxiliary head at H/4 x W/4
    aux_low = torch.randn((b, t, 1, h // 4, w // 4), dtype=torch.float32, requires_grad=True)

    loss_fn = VOSLoss(
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        boundary_weight=0.5,
        occ_weight=0.5,
        prompt_recon_weight=0.0,
        aux_weight=0.4,
    )
    loss, stats = loss_fn(
        logits,
        targets,
        occ_logits=occ_logits,
        valid_frame_mask=valid,
        ignore_pixel_mask=ignore,
        aux_mask_logits=[aux_low],
    )
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert stats["loss_total"] > 0.0
    loss.backward()

    assert logits.grad is not None
    assert occ_logits.grad is not None
    assert aux_low.grad is not None

    # Exact zero gradient on t=0 (prompt_recon_weight=0.0)
    assert torch.all(logits.grad[:, 0] == 0.0)
    assert torch.all(occ_logits.grad[:, 0] == 0.0)
    # Exact zero gradient on invalid supervision-gap frame (sample 0, frame 2)
    assert torch.all(logits.grad[0, 2] == 0.0)
    assert occ_logits.grad[0, 2, 0].item() == 0.0
    # Exact zero gradient on ignored pixels (sample 1, frame 3, [0:16, 0:16])
    assert torch.all(logits.grad[1, 3, 0, 0:16, 0:16] == 0.0)
    # Non-zero gradient on valid non-ignored pixels
    assert logits.grad[1, 3, 0, 16:, 16:].abs().sum().item() > 0.0
    assert aux_low.grad[:, 1:].abs().sum().item() > 0.0


def test_vos_loss_bf16_autocast_and_all_masked_no_nan() -> None:
    b, t, h, w = 2, 4, 32, 32
    logits = torch.randn((b, t, 1, h, w), dtype=torch.bfloat16, requires_grad=True)
    targets = torch.zeros((b, t, 1, h, w), dtype=torch.bfloat16)
    valid = torch.zeros((b, t), dtype=torch.bool)  # all invalid edge case!

    loss_fn = VOSLoss()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, _ = loss_fn(logits, targets, valid_frame_mask=valid)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0)
    loss.backward()
    assert torch.all(torch.isfinite(logits.grad))


# ---------------------------------------------------------------------------
# 3. Bitpacking, Memmap Shards, Prefetcher, GPU Augs & SHA-256 Lock
# ---------------------------------------------------------------------------


def test_bitpacking_roundtrip_numpy_and_torch() -> None:
    rng = np.random.default_rng(123)
    masks = rng.integers(0, 2, size=(4, 8, 64, 64), dtype=np.uint8)
    packed = pack_bitmasks(masks)
    assert packed.shape == (4, 8, 64, 8)
    assert packed.dtype == np.uint8

    dec_np = unpack_bitmasks_np(packed, width=64)
    assert np.array_equal(dec_np, masks)

    dec_pt = unpack_bitmasks_torch(torch.from_numpy(packed), width=64).numpy().astype(np.uint8)
    assert np.array_equal(dec_pt, masks)


def _make_synthetic_shard_dataset(tmp_path: Path, n_clips: int = 10, t: int = 8, size: int = 64) -> tuple[Path, Path]:
    cache_dir = tmp_path / "vos_cache"
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    clips_data = []
    for i in range(n_clips):
        rgb = rng.integers(0, 256, size=(t, size, size, 3), dtype=np.uint8)
        masks = np.zeros((t, size, size), dtype=np.uint8)
        # Non-empty moving square across all frames
        for ti in range(t):
            y0 = 8 + ti * 2
            x0 = 10 + ti * 2
            masks[ti, y0 : y0 + 20, x0 : x0 + 20] = 1
        valid = np.ones((t,), dtype=np.uint8)
        present = np.ones((t,), dtype=np.uint8)
        has_ign = (i % 3 == 0)
        ign_p = None
        if has_ign:
            ign = np.zeros((t, size, size), dtype=np.uint8)
            ign[:, 0:8, 0:8] = 1
            ign_p = pack_bitmasks(ign)
        ds_name = "davis2017" if i % 2 == 0 else "sav"
        clips_data.append(
            {
                "rgb": rgb,
                "masks_packed": pack_bitmasks(masks),
                "valid": valid,
                "present": present,
                "ignore_packed": ign_p,
                "meta": {
                    "clip_id": f"{ds_name}:train:vid_{i:04d}:tr1:f0",
                    "dataset": ds_name,
                    "split": "train",
                    "video": f"vid_{i:04d}",
                    "recording_key": f"{ds_name}:vid_{i:04d}",
                    "track_id": 1,
                    "frame_indices": list(range(t)),
                    "orig_h": size,
                    "orig_w": size,
                    "scale_mode": "resize_square",
                    "is_manual": True,
                    "has_ignore": has_ign,
                    "weight": 1.0 if i % 2 == 0 else 0.5,
                },
            }
        )

    s_dir = cache_dir / "train_v0" / "shard_0000"
    info = bvc.write_vos_shard(s_dir, clips_data, t_len=t, height=size, width=size)
    m_path = manifests_dir / "train_manifest_v0.json"
    bvc._write_manifest_from_shards(
        manifest_path=m_path,
        version="v0",
        split="train",
        cache_root=cache_dir,
        shard_results=[{"shard_dir": str(s_dir), **info}],
        t_len=t,
        height=size,
        width=size,
        write_sha256=True,
    )
    return cache_dir, m_path


def test_memmap_dataset_prefetcher_val_loader_and_sha_lock(tmp_path: Path) -> None:
    cache_dir, m_path = _make_synthetic_shard_dataset(tmp_path, n_clips=10, t=8, size=64)

    # SHA-256 verification succeeds, then catches tampering
    sha = verify_manifest_sha256(m_path)
    assert len(sha) == 64

    ds = VOSMemmapDataset(m_path, verify_sha256=True)
    assert len(ds) == 10
    assert ds.dataset_counts() == {"davis2017": 5, "sav": 5}

    item0 = ds[0]
    assert item0["has_ignore"] is True
    assert item0["rgb"].shape == (8, 64, 64, 3)
    assert unpack_bitmasks_np(item0["ignore_packed"], 64)[:, 0:8, 0:8].all()
    assert ds[1]["has_ignore"] is False

    # Test AsyncVOSBatchPrefetcher + GPU/CPU augmentations
    loader = DistributedVOSLoader(ds, batch_size=4, rank=0, world_size=1, seed=7, num_threads=2)
    with AsyncVOSBatchPrefetcher(loader, device="cpu", dtype=torch.float32, training=True, augment=True) as pref:
        batch = pref.next_batch()
        assert batch.frames.shape == (4, 8, 3, 64, 64)
        assert batch.prompt_mask.shape == (4, 1, 64, 64)
        assert batch.target_masks.shape == (4, 8, 1, 64, 64)
        if batch.ignore_pixel_mask is not None:
            assert batch.ignore_pixel_mask.shape == (4, 8, 1, 64, 64)
        # Non-empty t=0 prompt guard must hold for every sample!
        assert torch.all(batch.prompt_mask.sum(dim=(1, 2, 3)) >= 8.0)

    # Test FixedVOSValidationLoader across 4 ranks: exact coverage, 0 duplicates, 0 drops
    seen_clip_counts = 0
    for rank in range(4):
        vloader = FixedVOSValidationLoader(ds, batch_size=2, rank=rank, world_size=4, device="cpu", dtype=torch.float32)
        for vb in vloader:
            assert vb.is_pad is not None
            seen_clip_counts += int((~vb.is_pad).sum().item())
    assert seen_clip_counts == len(ds)

    # Tamper manifest -> verify_manifest_sha256 MUST raise RuntimeError
    tampered = m_path.read_text() + " "
    m_path.write_text(tampered)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        VOSMemmapDataset(m_path, verify_sha256=True)


def test_gpu_vos_augment_consistency_and_prompt_guard() -> None:
    torch.manual_seed(0)
    b, t, h, w = 4, 6, 64, 64
    # Paint bright white pixels identically where mask==1 so we can verify spatial alignment!
    masks = torch.zeros((b, t, h, w), dtype=torch.float32)
    masks[:, :, 20:44, 10:34] = 1.0
    rgb = (masks.unsqueeze(-1).expand(b, t, h, w, 3) * 255.0).to(torch.uint8)
    valid = torch.ones((b, t), dtype=torch.bool)
    ignore = torch.zeros((b, t, h, w), dtype=torch.bool)

    gen = torch.Generator().manual_seed(99)
    frames, masks_out, valid_out, _ = gpu_vos_augment(
        rgb,
        masks,
        valid,
        ignore,
        training=True,
        dtype=torch.float32,
        hflip_prob=1.0,  # force horizontal flip
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        generator=gen,
    )
    # After pure hflip: mask moved from x=[10:34] -> x=[30:54], and RGB white box must match!
    assert masks_out[0, 0, 0, 20:44, 30:54].all()
    assert not masks_out[0, 0, 0, 20:44, 10:25].any()
    # Normalized white > normalized black on every channel
    assert frames[0, 0, 0, 30, 40].item() > frames[0, 0, 0, 5, 5].item()


# ---------------------------------------------------------------------------
# 4. Recording-Family Leakage Protection & Hourly Sync Script
# ---------------------------------------------------------------------------


def test_recording_family_leakage_and_forbidden_guards() -> None:
    assert bvc.is_forbidden_source("box2mask_sam21L")
    assert bvc.is_forbidden_source("ego4d_clip")
    assert not bvc.is_forbidden_source("mosev2")

    # DROID exterior camera 1 and camera 2 map to identical canonical recording key
    k1 = bvc.canonical_recording_key("droid", "ep0042_ext1")
    k2 = bvc.canonical_recording_key("droid", "ep0042_ext2")
    assert k1 == k2

    # BURST/BDD alias maps to bdd100k_mot family
    assert bvc.canonical_recording_key("burst", "BDD/b1c66a42-6f7d68ca") == bvc.canonical_recording_key(
        "bdd100k_mot", "b1c66a42-6f7d68ca"
    )

    bl = {
        "recording_keys": {k1},
        "exact_pairs": {"sav:sav_000123"},
        "non_numeric_basenames": {"unique_val_scene"},
    }
    assert bvc.is_blocked_by_val("droid", "ep0042_ext2", bl)
    assert bvc.is_blocked_by_val("sav", "sav_000123", bl)
    assert bvc.is_blocked_by_val("other", "sub/unique_val_scene", bl)
    assert not bvc.is_blocked_by_val("sav", "sav_999999", bl)


def test_sync_vos_dataset_dry_run_and_leak_rejection(tmp_path: Path) -> None:
    cache_dir, train_m = _make_synthetic_shard_dataset(tmp_path, n_clips=4, t=4, size=64)
    manifests_dir = tmp_path / "manifests"

    # Write a frozen val_videos.json + sha256 + val_blocklist.json
    val_m = manifests_dir / "val_videos.json"
    val_m.write_text(json.dumps({"version": "val_frozen_v0", "split": "val", "T": 4, "H": 64, "W": 64, "shards": []}))
    val_sha = compute_file_sha256(val_m)
    val_m.with_suffix(".sha256").write_text(f"{val_sha}  val_videos.json\n")

    bl_path = manifests_dir / "val_blocklist.json"
    bl_path.write_text(
        json.dumps(
            {
                "recording_keys": ["droid:ep_leaked"],
                "exact_pairs": ["sav:val_leak_vid"],
                "non_numeric_basenames": [],
            }
        )
    )

    # Create a tiny incoming packaged release with 1 leaked clip + 1 clean clip
    import cv2
    from pycocotools import mask as mask_util

    incoming = tmp_path / "incoming"
    rel_dir = incoming / "train_v2_drop"
    (rel_dir / "annotations").mkdir(parents=True)
    (rel_dir / "frames").mkdir(parents=True)

    # Pack 4 tiny JPEG frames into a valid USTAR tar shard
    import io
    import tarfile

    tar_path = rel_dir / "frames" / "shard_0000.tar"
    byte_index = []
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for fi in range(4):
            img = np.full((64, 64, 3), fill_value=40 + fi * 40, dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", img)
            assert ok
            data = buf.tobytes()
            ti = tarfile.TarInfo(name=f"c0/f{fi:02d}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    # Resolve exact byte offsets with common_reader
    sys.path.insert(0, str(REPO_ROOT / "external" / "autolabel_video" / "hnet_video"))
    import common_reader

    offsets_map = common_reader.scan_tar_member_offsets(tar_path)
    byte_index = [list(offsets_map[f"c0/f{fi:02d}.jpg"]) for fi in range(4)]

    m_arr = np.zeros((64, 64), dtype=np.uint8, order="F")
    m_arr[16:48, 16:48] = 1
    rle_s = mask_util.encode(m_arr)["counts"].decode("ascii")

    rec_leaked = {
        "clip_id": "clip_leaked",
        "dataset": "droid",
        "video": "ep_leaked_ext2",
        "width": 64,
        "height": 64,
        "frames": 4,
        "tar_shard": "shard_0000.tar",
        "frame_byte_index": byte_index,
        "tracks": [{"id": 1, "frames": [0, 1, 2, 3], "masks": [rle_s] * 4, "tiers": ["hard_positive"] * 4, "weights": [1.0] * 4}],
    }
    rec_clean = {
        "clip_id": "clip_clean_new",
        "dataset": "mosev2",
        "video": "brand_new_video_abc",
        "width": 64,
        "height": 64,
        "frames": 4,
        "tar_shard": "shard_0000.tar",
        "frame_byte_index": byte_index,
        "tracks": [{"id": 7, "frames": [0, 1, 2, 3], "masks": [rle_s] * 4, "tiers": ["soft_positive"] * 4, "weights": [0.5] * 4}],
    }
    with open(rel_dir / "annotations" / "train.jsonl", "wb") as fh:
        fh.write((json.dumps(rec_leaked) + "\n").encode("utf-8"))
        fh.write((json.dumps(rec_clean) + "\n").encode("utf-8"))

    # Dry-run first: must NOT write train_manifest_v1.json
    dry = svd.sync_dataset(
        manifests_dir=manifests_dir,
        cache_dir=cache_dir,
        incoming_dir=incoming,
        video_data_dir=tmp_path / "no_vd",
        autolabel_repo_dir=tmp_path / "no_repo",
        dry_run=True,
    )
    assert dry["status"] == "dry_run"
    assert dry["rejected_leak_clips"] == 1
    assert dry["new_clips_detected"] == 1
    assert not (manifests_dir / "train_manifest_v1.json").exists()

    # Real sync: ingests clean clip into v1, rejects leaked clip
    real = svd.sync_dataset(
        manifests_dir=manifests_dir,
        cache_dir=cache_dir,
        incoming_dir=incoming,
        video_data_dir=tmp_path / "no_vd",
        autolabel_repo_dir=tmp_path / "no_repo",
        dry_run=False,
    )
    assert real["status"] == "updated"
    assert real["new_version"] == "v1"
    assert real["added_clips"] == 1
    assert real["rejected_leak_clips"] == 1
    assert real["total_clips"] == 5

    ds_v1 = VOSMemmapDataset(manifests_dir / "train_manifest_v1.json")
    assert len(ds_v1) == 5
    assert ds_v1[4]["weight"] == pytest.approx(0.5)

    # Re-run sync: must be 100% idempotent (`up_to_date`, 0 new clips)
    again = svd.sync_dataset(
        manifests_dir=manifests_dir,
        cache_dir=cache_dir,
        incoming_dir=incoming,
        video_data_dir=tmp_path / "no_vd",
        autolabel_repo_dir=tmp_path / "no_repo",
        dry_run=False,
    )
    assert again["status"] == "up_to_date"
    assert again["new_clips_detected"] == 0


# ---------------------------------------------------------------------------
# 5. Live Cache Verification: Zero Leakage, Memmap Throughput & Dry-Run Sync
# ---------------------------------------------------------------------------


def test_live_vos_cache_leakage_and_throughput() -> None:
    manifests_dir = REPO_ROOT / "data" / "manifests"
    val_m = manifests_dir / "val_videos.json"
    train_m = manifests_dir / "train_manifest_v0.json"
    bl_p = manifests_dir / "val_blocklist.json"
    if not (val_m.is_file() and train_m.is_file() and bl_p.is_file()):
        pytest.skip("Live VOS cache not built yet")

    # 1. Verify frozen val SHA-256 lock and dataset coverage
    val_ds = VOSMemmapDataset(val_m, verify_sha256=True)
    val_counts = val_ds.dataset_counts()
    assert val_counts.get("davis2017", 0) == 66
    assert val_counts.get("sav", 0) == 293
    assert val_counts.get("lvos_v2", 0) >= 200
    assert len(val_ds) >= 550

    # 2. Verify train_v0 size and STRICT ZERO train/val recording-family leakage vs frozen val_videos.json
    train_ds = VOSMemmapDataset(train_m, verify_sha256=True)
    assert len(train_ds) >= 18_000
    bl = bvc.load_blocklist_sets(bl_p)
    val_rkeys = set(val_ds.recording_keys)
    train_rkeys = set(train_ds.recording_keys)
    assert len(val_rkeys & train_rkeys) == 0, f"Val/train recording overlap: {list(val_rkeys & train_rkeys)[:5]}"

    # Verify latest_train_manifest (v1+ authoritative release) has STRICT ZERO overlap vs full extended val_blocklist
    latest_m = manifests_dir / "latest_train_manifest.json"
    if latest_m.is_file():
        latest_meta = json.loads(latest_m.resolve().read_text())
        if latest_meta.get("authoritative_release"):
            latest_ds = VOSMemmapDataset(latest_m, verify_sha256=True)
            latest_rkeys = set(latest_ds.recording_keys)
            assert len(val_rkeys & latest_rkeys) == 0
            assert len(latest_rkeys & bl["recording_keys"]) == 0
            cval_m = manifests_dir / "custom_val_videos.json"
            if cval_m.is_file():
                cval_ds = VOSMemmapDataset(cval_m, verify_sha256=True)
                assert len(set(cval_ds.recording_keys) & latest_rkeys) == 0
        else:
            # Before custom_val blocklist extension, v0 must match blocklist directly
            bl_meta = json.loads(bl_p.read_text())
            if not bl_meta.get("custom_val_sources"):
                assert len(train_rkeys & bl["recording_keys"]) == 0

    # 3. Verify sync_vos_dataset.py --dry-run CLI returns valid JSON
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "sync_vos_dataset.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "dry_run"
    assert payload["val_manifest_sha256"] == val_ds.manifest_sha256

    # 4. Measure real 512x512 T=8 memmap throughput on CPU (no GPU touched)
    loader = DistributedVOSLoader(train_ds, batch_size=8, rank=0, world_size=1, seed=0, num_threads=4)
    slot_rgb = np.empty((8, train_ds.t_len, train_ds.height, train_ds.width, 3), dtype=np.uint8)
    slot_m = np.empty((8, train_ds.t_len, train_ds.height, train_ds.packed_w), dtype=np.uint8)
    slot_v = np.empty((8, train_ds.t_len), dtype=np.uint8)
    slot_p = np.empty((8, train_ds.t_len), dtype=np.uint8)
    slot_i = np.empty((8, train_ds.t_len, train_ds.height, train_ds.packed_w), dtype=np.uint8)
    slot_w = np.empty((8,), dtype=np.float32)
    slot_d = np.empty((8,), dtype=np.int64)

    # Warmup 2 batches, then measure 16 batches (128 clips = 1,024 512x512 frames)
    for _ in range(2):
        loader.fill_host_buffers(loader.next_indices(), slot_rgb, slot_m, slot_v, slot_p, slot_i, slot_w, slot_d)
    t0 = time.perf_counter()
    n_batches = 16
    for _ in range(n_batches):
        loader.fill_host_buffers(loader.next_indices(), slot_rgb, slot_m, slot_v, slot_p, slot_i, slot_w, slot_d)
    dt = time.perf_counter() - t0
    loader.close()
    clips_per_s = (n_batches * 8) / max(1e-6, dt)
    print(f"[throughput] memmap 512x512 T=8: {clips_per_s:.1f} clips/s ({clips_per_s * train_ds.t_len:.1f} frames/s)")
    assert clips_per_s > 20.0


def test_shard_handle_concurrent_open_thread_safety_and_zero_d2h_sync(tmp_path: Path) -> None:
    """Regression test for #196: concurrent first-open across threads + zero D2H syncs in augment."""
    import inspect
    import threading
    from concurrent.futures import ThreadPoolExecutor

    _, manifest = _make_synthetic_shard_dataset(tmp_path, n_clips=16, t=4, size=32)
    # Repeat multiple cold handles to maximize thread contention on `_ensure_open()`
    for _ in range(5):
        ds = VOSMemmapDataset(manifest, eager_open_mmaps=False)
        shard = ds.shards[0]
        assert shard._opened is False
        n_threads = 16
        barrier = threading.Barrier(n_threads)

        def _hammer(tid: int) -> bool:
            rgb = np.empty((4, 32, 32, 3), dtype=np.uint8)
            m = np.empty((4, 32, 4), dtype=np.uint8)
            v = np.empty((4,), dtype=np.uint8)
            p = np.empty((4,), dtype=np.uint8)
            ig = np.empty((4, 32, 4), dtype=np.uint8)
            barrier.wait()
            return shard.read_into(tid % shard.n_clips, rgb, m, v, p, ig)

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            results = list(pool.map(_hammer, range(n_threads)))
        assert len(results) == n_threads
        assert shard._opened is True

    # Ensure zero `bool(...any())` or `.item()` D2H syncs exist in gpu_vos_augment or next_batch
    aug_src = inspect.getsource(gpu_vos_augment)
    nb_src = inspect.getsource(AsyncVOSBatchPrefetcher.next_batch)
    for src_name, src in [("gpu_vos_augment", aug_src), ("next_batch", nb_src)]:
        assert ".any()" not in src, f"D2H sync `.any()` found in {src_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {src_name}"

    # Verify #205/#206 fixes: VOSLoss(return_metrics=False) returns empty dict with identical loss,
    # and AsyncVOSBatchPrefetcher defaults prompt_jitter_prob=0.0 (no unexpected prompt mutation).
    loss_fn = VOSLoss()
    logits = torch.randn((2, 4, 1, 16, 16), requires_grad=True)
    targets = (torch.rand((2, 4, 1, 16, 16)) > 0.5).float()
    l_with, m_with = loss_fn(logits, targets, return_metrics=True)
    l_no, m_no = loss_fn(logits, targets, return_metrics=False)
    assert m_no == {}
    assert "loss_total" in m_with
    assert torch.allclose(l_with, l_no)

    loader = DistributedVOSLoader(VOSMemmapDataset(manifest), batch_size=4, seed=0, num_threads=2)
    with AsyncVOSBatchPrefetcher(loader, device="cpu", training=True, augment=True) as pref:
        assert pref.prompt_jitter_prob == 0.0
        batch = pref.next_batch()
        assert torch.equal(batch.prompt_mask, batch.target_masks[:, 0])


def test_dataset_sampling_weights_natural_temp_and_unlisted_fallback(tmp_path: Path) -> None:
    """Regression test for #213/#214: natural proportions, temp:<alpha>, and safe unlisted fallback."""
    cache_dir, m_path = _make_synthetic_shard_dataset(tmp_path, n_clips=20, t=4, size=32)
    ds = VOSMemmapDataset(m_path)
    # Force an imbalanced 18:2 dataset distribution (90% sav, 10% tiny_domain)
    ds.dataset_names = ["sav", "tiny_domain"]
    ds.dataset_ids = np.array([0] * 18 + [1] * 2, dtype=np.int64)

    # 1. None / "natural" -> exact uniform-over-clips (_probs is None)
    for policy in (None, "natural", "none", "temp:1.0"):
        ld = DistributedVOSLoader(ds, batch_size=4, dataset_sampling_weights=policy, num_threads=1)
        assert ld._probs is None
        ld.close()

    # 2. "temp:0.5" -> p_d \propto N_d^0.5 => p(sav)/p(tiny) = sqrt(18)/sqrt(2) = 3.0 => 75% / 25%
    ld_t = DistributedVOSLoader(ds, batch_size=4, dataset_sampling_weights="temp:0.5", num_threads=1)
    assert ld_t._probs is not None
    p_sav = float(ld_t._probs[ds.dataset_ids == 0].sum())
    p_tiny = float(ld_t._probs[ds.dataset_ids == 1].sum())
    assert p_sav == pytest.approx(0.75, abs=1e-6)
    assert p_tiny == pytest.approx(0.25, abs=1e-6)
    ld_t.close()

    # 3. Partial dict {"sav": 0.5}: unlisted tiny_domain MUST fall back to natural share (2/20 = 0.10), NEVER 1.0!
    ld_d = DistributedVOSLoader(ds, batch_size=4, dataset_sampling_weights={"sav": 0.5}, num_threads=1)
    assert ld_d._probs is not None
    p_sav_d = float(ld_d._probs[ds.dataset_ids == 0].sum())
    p_tiny_d = float(ld_d._probs[ds.dataset_ids == 1].sum())
    assert p_sav_d == pytest.approx(0.5 / 0.6, abs=1e-6)
    assert p_tiny_d == pytest.approx(0.1 / 0.6, abs=1e-6)
    assert p_tiny_d < 0.2  # Old buggy fallback gave 1.0 / 1.5 = 66.7%!
    ld_d.close()


def test_zero_persistent_fds_across_all_v1_shards(tmp_path: Path) -> None:
    """Regression test for #219: opening shards closes OS FDs immediately after mmap (0 persistent FDs)."""
    import os

    proc_fd = Path("/proc/self/fd")
    if not proc_fd.is_dir():
        pytest.skip("/proc/self/fd unavailable")

    # Test against live 205-shard train_manifest_v1.json if present, else synthetic shards
    v1_m = REPO_ROOT / "data" / "manifests" / "train_manifest_v1.json"
    if v1_m.is_file():
        ds = VOSMemmapDataset(v1_m)
    else:
        _, m_path = _make_synthetic_shard_dataset(tmp_path, n_clips=16, t=4, size=32)
        ds = VOSMemmapDataset(m_path)

    fd_before = len(os.listdir(proc_fd))
    for sh in ds.shards:
        sh._ensure_open()
        assert sh._opened is True
        assert sh._rgb is not None
    # Sample a clip from first and last shard to verify zero-copy pages are readable after fd close
    _ = ds[0]
    _ = ds[len(ds) - 1]
    fd_after = len(os.listdir(proc_fd))
    assert fd_after - fd_before <= 2, f"Leaked FDs across {len(ds.shards)} shards: before={fd_before}, after={fd_after}"


# ---------------------------------------------------------------------------
# 6. Gen 3 VOSLoss v2, GPU Aug Quartet, Synthetic Occlusion, Zero-Ignore & Double-Buffering
# ---------------------------------------------------------------------------


def test_vos_loss_v2_invariants_small_objects_empty_frames_and_native_aux() -> None:
    """Verify VOSLoss v2 (#310/#313): zero-grad ignore/gap, empty suppression, small-obj, native aux & zero-ignore parity."""
    import inspect
    from second_opt.vos.metrics import _sampled_lovasz_hinge_visible

    # Zero D2H syncs inside v2 compute paths
    for fn_name, fn in [
        ("_sampled_lovasz_hinge_visible", _sampled_lovasz_hinge_visible),
        ("VOSLoss._mask_loss_v2", VOSLoss._mask_loss_v2),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(17)
        b, t, h, w = 2, 5, 64, 64
        logits = torch.randn((b, t, 1, h, w), device=dev, dtype=torch.float32, requires_grad=True)
        occ_logits = torch.randn((b, t, 1), device=dev, dtype=torch.float32, requires_grad=True)
        aux_8 = torch.randn((b, t, 1, 8, 8), device=dev, dtype=torch.float32, requires_grad=True)
        aux_16 = torch.randn((b, t, 1, 16, 16), device=dev, dtype=torch.float32, requires_grad=True)

        targets = torch.zeros((b, t, 1, h, w), device=dev, dtype=torch.float32)
        # Sample 0: tiny 3x3 object on t=0,1,3,4; frame t=2 is supervision gap (valid=False)
        targets[0, :, 0, 28:31, 28:31] = 1.0
        # Sample 1: normal 24x24 object on t=0,1,3; ABSENT/EMPTY on t=2,4!
        targets[1, 0, 0, 20:44, 20:44] = 1.0
        targets[1, 1, 0, 20:44, 20:44] = 1.0
        targets[1, 3, 0, 20:44, 20:44] = 1.0
        # Put a strong positive false-positive spike on absent frame (sample 1, frame 4)
        with torch.no_grad():
            logits[1, 4, 0, 10, 10] = 3.5

        valid = torch.ones((b, t), device=dev, dtype=torch.bool)
        valid[0, 2] = False

        ignore = torch.zeros((b, t, 1, h, w), device=dev, dtype=torch.bool)
        ignore[1, 3, 0, 0:32, 0:32] = True  # covers [0:4, 0:4] in 8x8 aux & [0:8, 0:8] in 16x16 aux!

        loss_v2 = VOSLoss(
            loss_version="v2",
            prompt_recon_weight=0.0,
            aux_weight=0.35,
            ohem_min_pixels=64,
            lovasz_num_points=512,  # forces FG+BG+uniform sampling path on 64x64=4096!
        )
        assert loss_v2.boundary_weight == pytest.approx(0.25)
        assert loss_v2.occ_pos_weight == pytest.approx(1.0)
        assert loss_v2.lovasz_weight == pytest.approx(0.35)
        assert loss_v2.ohem_top_frac == pytest.approx(0.25)
        assert loss_v2.empty_topk_pixels == 1024

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, stats = loss_v2(
                logits,
                targets,
                occ_logits=occ_logits,
                valid_frame_mask=valid,
                ignore_pixel_mask=ignore,
                aux_mask_logits=[aux_8, aux_16],
                return_metrics=True,
            )
            loss_nm, stats_nm = loss_v2(
                logits,
                targets,
                occ_logits=occ_logits,
                valid_frame_mask=valid,
                ignore_pixel_mask=ignore,
                aux_mask_logits=[aux_8, aux_16],
                return_metrics=False,
            )
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)
        assert stats_nm == {}
        for key in ("loss_total", "loss_ohem_bce", "loss_lovasz", "loss_tversky", "loss_empty", "loss_occ", "loss_aux"):
            assert key in stats and np.isfinite(stats[key])
        assert stats["loss_empty"] > 0.0
        assert stats["loss_lovasz"] > 0.0
        assert stats["loss_tversky"] > 0.0
        assert stats["loss_aux"] > 0.0

        loss.backward()
        assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
        assert aux_8.grad is not None and torch.all(torch.isfinite(aux_8.grad))
        assert aux_16.grad is not None and torch.all(torch.isfinite(aux_16.grad))
        assert occ_logits.grad is not None and torch.all(torch.isfinite(occ_logits.grad))

        # 1. Exact zero grad on t=0 (prompt_recon_weight=0), invalid frame (0, 2), and ignored pixels (1, 3, 0:32, 0:32)
        assert torch.all(logits.grad[:, 0] == 0.0)
        assert torch.all(occ_logits.grad[:, 0] == 0.0)
        assert torch.all(logits.grad[0, 2] == 0.0)
        assert occ_logits.grad[0, 2, 0].item() == 0.0
        assert torch.all(logits.grad[1, 3, 0, 0:32, 0:32] == 0.0)
        # Conservative max-pooled ignore mask guarantees exact zero grad on overlapping aux patches too!
        assert torch.all(aux_8.grad[1, 3, 0, 0:4, 0:4] == 0.0)
        assert torch.all(aux_16.grad[1, 3, 0, 0:8, 0:8] == 0.0)
        # 2. Tiny 3x3 object receives strong non-zero gradient (zero-miss!)
        assert logits.grad[0, 1, 0, 28:31, 28:31].abs().sum().item() > 0.0
        assert aux_8.grad[0, 1].abs().sum().item() > 0.0
        # 3. Absent frame max-logit false positive receives positive gradient (pushes logit down!)
        assert logits.grad[1, 4, 0, 10, 10].item() > 0.0

        # 4. All-empty batch edge case: zero Tversky/Lovasz explosion, positive empty suppression, zero NaN!
        logits_emp = torch.randn((2, 4, 1, 32, 32), device=dev, requires_grad=True)
        targets_emp = torch.zeros((2, 4, 1, 32, 32), device=dev)
        loss_e, stats_e = loss_v2(logits_emp, targets_emp, return_metrics=True)
        assert torch.isfinite(loss_e)
        assert stats_e["loss_lovasz"] == pytest.approx(0.0)
        assert stats_e["loss_tversky"] == pytest.approx(0.0)
        assert stats_e["loss_empty"] > 0.0
        loss_e.backward()
        assert torch.all(torch.isfinite(logits_emp.grad))

        # 5. All-invalid batch edge case -> exact 0.0 loss & exact 0.0 finite grad
        logits_inv = torch.randn((2, 4, 1, 32, 32), device=dev, requires_grad=True)
        loss_i, _ = loss_v2(logits_inv, targets_emp, valid_frame_mask=torch.zeros((2, 4), dtype=torch.bool, device=dev))
        assert loss_i.item() == pytest.approx(0.0)
        loss_i.backward()
        assert torch.all(logits_inv.grad == 0.0)

        # 6. Zero-ignore fast path equivalence: ignore=None matches all-False ignore for BOTH v1 & v2
        torch.manual_seed(99)
        l_eq = torch.randn((2, 4, 1, 32, 32), device=dev, requires_grad=True)
        t_eq = (torch.rand((2, 4, 1, 32, 32), device=dev) > 0.7).float()
        ign_false = torch.zeros((2, 4, 1, 32, 32), dtype=torch.bool, device=dev)
        for ver in ("v1", "v2"):
            crit = VOSLoss(loss_version=ver, lovasz_num_points=4096)  # full-grid deterministic on 32x32=1024
            la, _ = crit(l_eq, t_eq, ignore_pixel_mask=None, return_metrics=False)
            lb, _ = crit(l_eq, t_eq, ignore_pixel_mask=ign_false, return_metrics=False)
            assert torch.allclose(la, lb, atol=1e-5, rtol=1e-5), f"Zero-ignore parity failed for {ver}"


def test_vos_loss_v21_no_empty_dirac_gradient_spike() -> None:
    """Regression test for #329: verify VOSLoss v2.1 top-1024 / fw_sum eliminates empty-frame Dirac grad spike."""
    torch.manual_seed(123)
    b, t, h, w = 4, 8, 256, 256
    logits_base = torch.randn((b, t, 1, h, w), dtype=torch.float32) * 0.2
    targets = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    targets[:, :, 0, 96:144, 96:144] = 1.0
    # ~10% absent t>=1 frames (3 / 28), matching occ_aug_prob=0.35
    targets[0, 3] = 0.0
    targets[1, 5] = 0.0
    targets[2, 2] = 0.0
    valid = torch.ones((b, t), dtype=torch.bool)

    crit_emp = VOSLoss(
        loss_version="v2",
        ohem_weight=0.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        empty_max_logit_weight=0.25,
        prompt_recon_weight=0.0,
        aux_weight=0.0,
    )
    crit_ohem = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        empty_max_logit_weight=0.0,
        prompt_recon_weight=0.0,
        aux_weight=0.0,
    )

    l_emp = logits_base.clone().requires_grad_(True)
    loss_emp, _ = crit_emp(l_emp, targets, valid_frame_mask=valid, return_metrics=False)
    loss_emp.backward()
    g_emp_norm = float(l_emp.grad.norm().item())

    l_ohem = logits_base.clone().requires_grad_(True)
    loss_ohem, _ = crit_ohem(l_ohem, targets, valid_frame_mask=valid, return_metrics=False)
    loss_ohem.backward()
    g_ohem_norm = float(l_ohem.grad.norm().item())

    assert g_emp_norm > 0.0 and g_ohem_norm > 0.0
    assert g_emp_norm <= 2.5 * g_ohem_norm, (
        f"Dirac empty-frame gradient spike detected: ||g_emp||={g_emp_norm:.6f} > 2.5 * ||g_ohem||={g_ohem_norm:.6f}"
    )


def test_gpu_vos_augment_quartet_synthetic_occlusion_and_zero_ignore(tmp_path: Path) -> None:
    """Verify Synthetic Occlusion, Copy-Paste, Zoom-Out, Anchor Swap, Temporal Stride, Prompt Jitter & Double-Buffering."""
    import inspect
    from second_opt.vos.data import _apply_prompt_morph_jitter

    # Zero D2H sync static check across all augment + prefetch helpers
    for fn_name, fn in [
        ("gpu_vos_augment", gpu_vos_augment),
        ("_apply_prompt_morph_jitter", _apply_prompt_morph_jitter),
        ("AsyncVOSBatchPrefetcher.next_batch", AsyncVOSBatchPrefetcher.next_batch),
        ("AsyncVOSBatchPrefetcher._build_gpu_batch_async", AsyncVOSBatchPrefetcher._build_gpu_batch_async),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        b, t, h, w = 4, 8, 64, 64
        # Distinct per-clip RGB color & per-frame tint so occlusion / copy-paste / anchor swap are verifiable!
        rgb = torch.zeros((b, t, h, w, 3), dtype=torch.uint8, device=dev)
        masks = torch.zeros((b, t, h, w), dtype=torch.float32, device=dev)
        for bi in range(b):
            for ti in range(t):
                rgb[bi, ti, :, :, 0] = (bi * 60 + 20) % 255
                rgb[bi, ti, :, :, 1] = (ti * 30 + 10) % 255
                rgb[bi, ti, :, :, 2] = 180 - bi * 35
                # Object box in center-left [16:40, 16:40]
                masks[bi, ti, 16:40, 16:40] = 1.0
        valid = torch.ones((b, t), dtype=torch.bool, device=dev)
        ignore = torch.zeros((b, t, h, w), dtype=torch.bool, device=dev)
        ignore[:, :, 0:4, 0:4] = True

        # 1. Synthetic Real-Patch Occlusion (occ_aug_prob=1.0): 1..3 t>=1 frames zeroed, t=0 intact, real donor RGB pasted!
        gen = torch.Generator(device=dev).manual_seed(11)
        f_occ, m_occ, v_occ, i_occ = gpu_vos_augment(
            rgb,
            masks,
            valid,
            ignore,
            training=True,
            dtype=torch.float32,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            occ_aug_prob=1.0,
            occ_min_frames=1,
            occ_max_frames=3,
            generator=gen,
        )
        f_ref, _, _, _ = gpu_vos_augment(rgb, masks, valid, None, training=False, dtype=torch.float32)
        assert i_occ is not None
        assert torch.all(m_occ[:, 0].sum(dim=(1, 2, 3)) == 24 * 24)  # t=0 NEVER occluded!
        for bi in range(b):
            empty_t = (m_occ[bi, 1:].sum(dim=(1, 2, 3)) < 0.5).nonzero(as_tuple=False).flatten().tolist()
            assert 1 <= len(empty_t) <= 3, f"Expected 1..3 occluded frames, got {empty_t}"
            for ti_off in empty_t:
                ti = ti_off + 1
                assert v_occ[bi, ti].item() is True
                assert not bool(i_occ[bi, ti].any().item())  # ignore cleared on occluded frame
                # Real RGB patch changed target interior pixels vs reference!
                diff_target = (f_occ[bi, ti, :, 20:36, 20:36] - f_ref[bi, ti, :, 20:36, 20:36]).abs().mean().item()
                assert diff_target > 0.1

        # 2. Same-Batch Copy-Paste Distractors (copy_paste_prob=1.0): t=0 target mask strictly untouched!
        gen = torch.Generator(device=dev).manual_seed(22)
        f_cp, m_cp, _, _ = gpu_vos_augment(
            rgb,
            masks,
            valid,
            None,
            training=True,
            dtype=torch.float32,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            copy_paste_prob=1.0,
            generator=gen,
        )
        assert torch.equal(m_cp[:, 0, 0], masks[:, 0])  # t=0 exact!
        # Target mask on t>=1 can only shrink (if distractor occludes it), never turn 1 outside original target!
        assert torch.all(m_cp[:, 1:, 0] <= masks[:, 1:])
        assert (f_cp - f_ref).abs().sum().item() > 0.0

        # 3. Small-Object Zoom-Out (tiny_zoom_prob=1.0, affine_prob=0.0): shrinks area sharply while guarding t=0 >= 8 px!
        gen = torch.Generator(device=dev).manual_seed(33)
        _, m_tz, _, i_tz = gpu_vos_augment(
            rgb,
            masks,
            valid,
            None,
            training=True,
            dtype=torch.float32,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            tiny_zoom_prob=1.0,
            tiny_zoom_scale_range=(0.35, 0.50),
            tiny_zoom_min_area_frac=0.03,
            generator=gen,
        )
        assert i_tz is None  # zero-ignore fast path returned None!
        orig_area = masks[:, 0].sum(dim=(1, 2))
        new_area = m_tz[:, 0, 0].sum(dim=(1, 2))
        assert torch.all(new_area >= 8.0)
        assert torch.all(new_area < 0.45 * orig_area)

        # 4. Random-Anchor Swap & Temporal Stride
        gen = torch.Generator(device=dev).manual_seed(44)
        f_sw, m_sw, v_sw, _ = gpu_vos_augment(
            rgb,
            masks,
            valid,
            None,
            training=True,
            dtype=torch.float32,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            anchor_swap_prob=1.0,
            generator=gen,
        )
        assert torch.all(m_sw[:, 0].sum(dim=(1, 2, 3)) >= 8.0)
        # Green channel encoded ti*30+10, so t=0 after anchor swap must come from t>=1 (strictly greater than t=0 green!)
        assert torch.all(f_sw[:, 0, 1, 0, 0] > f_ref[:, 0, 1, 0, 0])

        gen = torch.Generator(device=dev).manual_seed(55)
        f_st, _, _, _ = gpu_vos_augment(
            rgb,
            masks,
            valid,
            None,
            training=True,
            dtype=torch.float32,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            temporal_reverse_prob=0.0,
            temporal_stride_prob=1.0,
            generator=gen,
        )
        # Expected ping-pong order for T=8: [0, 2, 4, 6, 7, 5, 3, 1]
        expected_order = [0, 2, 4, 6, 7, 5, 3, 1]
        assert torch.allclose(f_st[0, :, 1, 0, 0], f_ref[0, expected_order, 1, 0, 0])

        # 5. Prompt Morphological Jitter (r=1..3) preserves >= 8 px guard even on small 4x4 mask
        pm_small = torch.zeros((4, 1, 32, 32), device=dev)
        pm_small[:, 0, 14:18, 14:18] = 1.0  # 16 px; r=2 erosion would yield 0 px -> guard must keep it >= 8!
        pm_big = torch.zeros((4, 1, 32, 32), device=dev)
        pm_big[:, 0, 6:26, 6:26] = 1.0
        gen = torch.Generator(device=dev).manual_seed(66)
        pm_small_out = _apply_prompt_morph_jitter(pm_small, prob=1.0, max_radius=3, generator=gen)
        pm_big_out = _apply_prompt_morph_jitter(pm_big, prob=1.0, max_radius=3, generator=gen)
        assert torch.all(pm_small_out.sum(dim=(1, 2, 3)) >= 8.0)
        assert not torch.equal(pm_big_out, pm_big)

    # 6. Zero-ignore fast path & true GPU-stream double-buffering in AsyncVOSBatchPrefetcher
    cache_no_ign = tmp_path / "no_ign_cache"
    man_no_ign = tmp_path / "no_ign_manifest.json"
    rng = np.random.default_rng(7)
    clips_no_ign = []
    for i in range(8):
        m_arr = np.zeros((6, 32, 32), dtype=np.uint8)
        m_arr[:, 8:24, 8:24] = 1
        clips_no_ign.append(
            {
                "rgb": rng.integers(0, 256, size=(6, 32, 32, 3), dtype=np.uint8),
                "masks_packed": pack_bitmasks(m_arr),
                "valid": np.ones((6,), dtype=np.uint8),
                "present": np.ones((6,), dtype=np.uint8),
                "ignore_packed": None,
                "meta": {
                    "clip_id": f"sav:train:v{i}:tr1:f0",
                    "dataset": "sav",
                    "split": "train",
                    "video": f"v{i}",
                    "recording_key": f"sav:v{i}",
                    "track_id": 1,
                    "frame_indices": list(range(6)),
                    "orig_h": 32,
                    "orig_w": 32,
                    "scale_mode": "resize_square",
                    "is_manual": True,
                    "has_ignore": False,
                    "weight": 1.0,
                },
            }
        )
    s_dir = cache_no_ign / "shard_0000"
    info = bvc.write_vos_shard(s_dir, clips_no_ign, t_len=6, height=32, width=32)
    bvc._write_manifest_from_shards(
        manifest_path=man_no_ign,
        version="v0",
        split="train",
        cache_root=cache_no_ign,
        shard_results=[{"shard_dir": str(s_dir), **info}],
        t_len=6,
        height=32,
        width=32,
        write_sha256=False,
    )
    ds_no_ign = VOSMemmapDataset(man_no_ign)
    for dev in devices:
        ld = DistributedVOSLoader(ds_no_ign, batch_size=4, seed=3, num_threads=2)
        with AsyncVOSBatchPrefetcher(
            ld,
            device=dev,
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            training=True,
            augment=True,
            occ_aug_prob=1.0,
            copy_paste_prob=0.5,
            tiny_zoom_prob=0.25,
            anchor_swap_prob=0.25,
            temporal_stride_prob=0.25,
            prompt_jitter_prob=0.5,
            prompt_jitter_radius=3,
            double_buffer=True,
        ) as pref:
            for _ in range(6):
                batch = pref.next_batch()
                assert batch.ignore_pixel_mask is None  # Zero-ignore warp & H2D skipped cleanly!
                assert batch.frames.device.type == dev.type
                assert torch.all(batch.prompt_mask.sum(dim=(1, 2, 3)) >= 8.0)
                # Occluded frames must have present_mask == False & target_masks == 0!
                is_empty_t = batch.target_masks[:, 1:].sum(dim=(2, 3, 4)) < 0.5
                assert torch.all(batch.present_mask[:, 1:][is_empty_t] == False)  # noqa: E712
                assert is_empty_t.sum().item() >= 4  # occ_aug_prob=1.0 -> >=1 empty frame per clip!
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------
# 7. Gen 4 (`R4`) Tiny-Prompt Dilation Guard, set_aug_probs, v4_balanced_hard, VOSLoss v2.2
# ---------------------------------------------------------------------------


def test_gen4_tiny_prompt_dilation_guard_and_large_mask_freedom() -> None:
    """Verify #358/#362: tiny 19-21px masks (fred/aot) never blow up >2x under r=3 dilation while >=512px dilate freely."""
    import inspect
    from second_opt.vos.data import _apply_prompt_morph_jitter

    src = inspect.getsource(_apply_prompt_morph_jitter)
    assert ".any()" not in src and ".item()" not in src

    # 1. Tiny masks (19 px & 21 px like fred/aot, plus 16 px 4x4) MUST never exceed 2.0x src_area under r=1..3!
    tiny = torch.zeros((4, 1, 64, 64), dtype=torch.float32)
    tiny[0, 0, 20:24, 20:25] = 1.0  # 20 px (fred/aot regime)
    tiny[0, 0, 20, 24] = 0.0  # 19 px exact
    tiny[1, 0, 20:23, 20:27] = 1.0  # 21 px exact
    tiny[2, 0, 30:34, 30:34] = 1.0  # 16 px
    tiny[3, 0, 10:15, 10:15] = 1.0  # 25 px (r=1 gives 49 <= 50 allowed, r=2/3 gives 81/121 blocked!)
    src_areas = tiny.sum(dim=(1, 2, 3))

    for seed in range(25):
        gen = torch.Generator().manual_seed(1000 + seed)
        out = _apply_prompt_morph_jitter(tiny, prob=1.0, max_radius=3, generator=gen)
        out_areas = out.sum(dim=(1, 2, 3))
        assert torch.all(out_areas >= 8.0), f"Erosion guard broken on seed={seed}: {out_areas}"
        assert torch.all(out_areas <= 2.0 * src_areas), (
            f"Tiny dilation blowup on seed={seed}: src={src_areas.tolist()} out={out_areas.tolist()}"
        )

    # 2. Masks with src_area >= 512 px (e.g. 24x24 = 576 px) dilate freely up to r=3 (30x30 = 900 px)!
    big = torch.zeros((16, 1, 64, 64), dtype=torch.float32)
    big[:, 0, 20:44, 20:44] = 1.0  # 576 px >= 512
    gen = torch.Generator().manual_seed(77)
    big_out = _apply_prompt_morph_jitter(big, prob=1.0, max_radius=3, generator=gen)
    big_areas = big_out.sum(dim=(1, 2, 3))
    assert float(big_areas.max().item()) > 576.0  # dilation active
    assert float(big_areas.min().item()) < 576.0  # erosion active


def test_gen4_prefetcher_set_aug_probs_thread_safety_and_cooldown(tmp_path: Path) -> None:
    """Verify #358/#362: thread-safe AsyncVOSBatchPrefetcher.set_aug_probs with zero D2H syncs."""
    import inspect
    import threading

    for fn_name, fn in [
        ("set_aug_probs", AsyncVOSBatchPrefetcher.set_aug_probs),
        ("get_aug_probs", AsyncVOSBatchPrefetcher.get_aug_probs),
        ("_snapshot_aug_state", AsyncVOSBatchPrefetcher._snapshot_aug_state),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` in {fn_name}"

    _, man_path = _make_synthetic_shard_dataset(tmp_path, n_clips=12, t=6, size=32)
    ds = VOSMemmapDataset(man_path)
    ld = DistributedVOSLoader(ds, batch_size=4, seed=9, num_threads=2)

    with AsyncVOSBatchPrefetcher(
        ld,
        device="cpu",
        dtype=torch.float32,
        training=True,
        augment=True,
        occ_aug_prob=1.0,
        copy_paste_prob=0.5,
        tiny_zoom_prob=0.2,
        anchor_swap_prob=0.15,
        temporal_stride_prob=0.15,
        prompt_jitter_prob=1.0,
        prompt_jitter_radius=3,
    ) as pref:
        # 1. Partial update changes ONLY specified keys and clamps to [0, 1]
        pref.set_aug_probs(tiny_zoom_prob=0.0)
        snap = pref.get_aug_probs()
        assert snap["tiny_zoom_prob"] == pytest.approx(0.0)
        assert snap["occ_aug_prob"] == pytest.approx(1.0)
        assert snap["copy_paste_prob"] == pytest.approx(0.5)
        assert snap["prompt_jitter_prob"] == pytest.approx(1.0)

        # 2. Full WSD cooldown anneal to 0.0 -> zero synthetic occlusions & exact prompt_mask == target[:, 0]!
        pref.set_aug_probs(
            occ_aug_prob=0.0,
            copy_paste_prob=0.0,
            tiny_zoom_prob=0.0,
            anchor_swap_prob=0.0,
            temporal_stride_prob=0.0,
            prompt_jitter_prob=0.0,
        )
        snap2 = pref.get_aug_probs()
        assert all(v == pytest.approx(0.0) for v in snap2.values())
        batch = pref.next_batch()
        assert torch.equal(batch.prompt_mask, batch.target_masks[:, 0])
        assert torch.all(batch.target_masks[:, 1:].sum(dim=(2, 3, 4)) > 0.5)

        # 3. Concurrent writer + reader thread-safety stress test
        errors: list[BaseException] = []

        def _writer() -> None:
            try:
                for step in range(40):
                    s = max(0.0, 1.0 - step / 40.0)
                    pref.set_aug_probs(
                        occ_aug_prob=0.15 + 0.20 * s,
                        copy_paste_prob=0.35 * s,
                        tiny_zoom_prob=0.20 * s,
                        anchor_swap_prob=0.15 * s,
                        temporal_stride_prob=0.15 * s,
                        prompt_jitter_prob=0.25 * s,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        wt = threading.Thread(target=_writer)
        wt.start()
        for _ in range(8):
            b = pref.next_batch()
            assert b.frames.shape == (4, 6, 3, 32, 32)
        wt.join(timeout=5.0)
        assert not wt.is_alive()
        assert errors == []


def test_gen4_v4_balanced_hard_sampling_weights(tmp_path: Path) -> None:
    """Verify #358/#362: v4_balanced_hard (temp:0.75 + 2x hard boost + sav>=0.28 + <=5x cap @ 100k clips)."""
    from second_opt.vos.data import V4_BALANCED_HARD_DOMAINS, compute_v4_balanced_hard_weights

    # 1. Exact check on real train_manifest_v4.json 34-domain counts (or faithful mirror if absent)
    v4_manifest = REPO_ROOT / "data" / "manifests" / "train_manifest_v4.json"
    if v4_manifest.is_file():
        counts = json.loads(v4_manifest.read_text())["dataset_counts"]
    else:
        counts = {
            "sav": 14404,
            "vidor": 8031,
            "lvvis": 4584,
            "bdd100k_mot": 4562,
            "trackingnet": 4002,
            "mosev2": 1853,
            "uco3d": 1490,
            "openvid_hd": 1423,
            "burst": 1161,
            "trackingnet_b2": 997,
            "xsvid_v2": 911,
            "objectron": 693,
            "lvos_v2": 572,
            "personpath22": 375,
            "uavdt": 316,
            "synth_prototype_100": 262,
            "dancetrack": 260,
            "smartspaces": 247,
            "droid": 236,
            "physicalai_manip": 162,
            "bop_industrial": 150,
            "argoverse_hd": 122,
            "sportsmot": 104,
            "youtube_ugc_4k": 95,
            "ua_detrac": 76,
            "imageomics_4k_drones": 52,
            "davis2017": 43,
            "photoreal_tabletop_24": 36,
            "aot": 21,
            "fred": 18,
            "photoreal_flight_24": 18,
            "animaltrack": 17,
            "nps_drones": 9,
            "songdo_traffic": 8,
        }
    total = sum(counts.values())
    w = compute_v4_balanced_hard_weights(counts)
    assert set(w.keys()) == set(counts.keys())
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    # Exact sav >= 0.28 anchor floor
    assert w["sav"] >= 0.28 - 1e-9
    # Exact <= 5.0x repeat cap over 100,000 clips across EVERY single domain!
    for dom, cnt in counts.items():
        expected_repeats = 100_000.0 * w[dom] / float(cnt)
        assert expected_repeats <= 5.0 + 1e-6, f"Domain {dom} exceeded 5x repeat cap: {expected_repeats:.3f}"
    # Every hard/tail domain gets strictly boosted over its natural clip share!
    for dom in V4_BALANCED_HARD_DOMAINS:
        if dom in counts:
            nat = counts[dom] / float(total)
            assert w[dom] > 1.5 * nat, f"Hard domain {dom} not boosted: {w[dom]:.5f} vs nat {nat:.5f}"

    # 2. Direct string support in DistributedVOSLoader("v4_balanced_hard")
    _, m_path = _make_synthetic_shard_dataset(tmp_path, n_clips=20, t=4, size=32)
    ds = VOSMemmapDataset(m_path)
    ds.dataset_names = ["sav", "vidor", "mosev2", "fred"]
    ds.dataset_ids = np.array([0] * 8 + [1] * 8 + [2] * 3 + [3] * 1, dtype=np.int64)
    ld = DistributedVOSLoader(ds, batch_size=4, dataset_sampling_weights="v4_balanced_hard", num_threads=1)
    assert ld._probs is not None
    assert float(ld._probs.sum()) == pytest.approx(1.0, abs=1e-9)
    p_sav = float(ld._probs[ds.dataset_ids == 0].sum())
    p_vidor = float(ld._probs[ds.dataset_ids == 1].sum())
    p_mose = float(ld._probs[ds.dataset_ids == 2].sum())
    p_fred = float(ld._probs[ds.dataset_ids == 3].sum())
    assert p_sav >= 0.28 - 1e-9
    assert p_mose / 3.0 > p_vidor / 8.0  # hard domain mosev2 gets > per-clip weight than vidor
    assert p_fred > 1.0 / 20.0  # tail hard domain fred boosted over natural 5% share
    ld.close()


def test_gen4_vos_loss_v22_setters_and_lovasz_weight() -> None:
    """Verify #358/#362: VOSLoss.set_ohem_top_frac, set_empty_max_logit_weight, & lovasz_weight on v1/v2."""
    import inspect

    for fn_name, fn in [
        ("set_ohem_top_frac", VOSLoss.set_ohem_top_frac),
        ("set_empty_max_logit_weight", VOSLoss.set_empty_max_logit_weight),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src and ".item()" not in src

    torch.manual_seed(42)
    b, t, h, w = 2, 5, 32, 32
    logits = torch.randn((b, t, 1, h, w), dtype=torch.float32)
    targets = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    targets[0, :, 0, 10:22, 10:22] = 1.0
    targets[1, 0, 0, 10:22, 10:22] = 1.0
    # Sample 1 frames t=1..4 are empty/absent!
    valid = torch.ones((b, t), dtype=torch.bool)

    # 1. Constructor lovasz_weight + dynamic set_empty_max_logit_weight & set_ohem_top_frac on v2
    crit = VOSLoss(loss_version="v2", lovasz_weight=0.45, ohem_min_pixels=16, lovasz_num_points=4096)
    assert crit.lovasz_weight == pytest.approx(0.45)

    crit.set_ohem_top_frac(0.35)
    crit.set_empty_max_logit_weight(0.25)
    l_hi, st_hi = crit(logits, targets, valid_frame_mask=valid, return_metrics=True)

    crit.set_empty_max_logit_weight(0.10)
    l_mid, st_mid = crit(logits, targets, valid_frame_mask=valid, return_metrics=True)
    # Exact linear scaling of empty suppression contribution in total loss (0.25 -> 0.10)
    expected_delta = (0.25 - 0.10) * st_hi["loss_empty"]
    assert float((l_hi - l_mid).item()) == pytest.approx(expected_delta, abs=1e-5)

    crit.set_empty_max_logit_weight(0.0)
    l_zero, st_zero = crit(logits, targets, valid_frame_mask=valid, return_metrics=True)
    assert st_zero["loss_empty"] == pytest.approx(0.0)
    assert float((l_hi - l_zero).item()) == pytest.approx(0.25 * st_hi["loss_empty"], abs=1e-5)

    # OHEM top frac anneal 0.35 -> 0.15 concentrates strictly on harder pixels -> higher per-pixel OHEM loss
    crit.set_ohem_top_frac(0.15)
    _, st_ohem_15 = crit(logits, targets, valid_frame_mask=valid, return_metrics=True)
    assert st_ohem_15["loss_ohem_bce"] > st_zero["loss_ohem_bce"]

    # Clamping bounds check
    crit.set_ohem_top_frac(2.5)
    assert crit.ohem_top_frac == pytest.approx(1.0)
    crit.set_empty_max_logit_weight(-1.0)
    assert crit.empty_max_logit_weight == pytest.approx(0.0)

    # 2. Safe no-op on loss_version="v1" (identical loss before/after setters!)
    crit_v1 = VOSLoss(loss_version="v1")
    lv1_before, _ = crit_v1(logits, targets, valid_frame_mask=valid, return_metrics=False)
    crit_v1.set_ohem_top_frac(0.15)
    crit_v1.set_empty_max_logit_weight(0.10)
    lv1_after, _ = crit_v1(logits, targets, valid_frame_mask=valid, return_metrics=False)
    assert torch.allclose(lv1_before, lv1_after)


# ---------------------------------------------------------------------------
# 8. Gen 5 (`R5`) Loss v2.3 (Error-Ordered Lovasz + Bd-Tversky + CorrAux) & Data v2 Augs
# ---------------------------------------------------------------------------


def test_gen5_lovasz_error_ordered_and_boundary_tversky() -> None:
    """Verify #409 R5-3 / #430: error-ordered Lovasz catches confident FP distractors + zero-cost bd-Tversky."""
    import inspect
    from second_opt.vos.metrics import _sampled_lovasz_hinge_visible

    for fn_name, fn in [
        ("_sampled_lovasz_hinge_visible", _sampled_lovasz_hinge_visible),
        ("VOSLoss._mask_loss_v2", VOSLoss._mask_loss_v2),
        ("VOSLoss.set_boundary_tversky_weight", VOSLoss.set_boundary_tversky_weight),
        ("VOSLoss.set_corr_aux_weight", VOSLoss.set_corr_aux_weight),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src and ".item()" not in src, f"D2H sync found in {fn_name}"

    # 1. Confident Evil-Twin FP distractor at z=+4.0 surrounded by 16k uncertain BG pixels:
    #    Old -|z| drops ~98% of distractor pixels from Pool 2; new (1-2y)*z captures 100% -> much stronger grad!
    torch.manual_seed(123)
    h, w = 256, 256
    hw = h * w
    targets = torch.zeros((1, hw), dtype=torch.float32)
    targets[0, :400] = 1.0  # 400 px true FG
    # Uncertain BG pixels (z ~ -0.1) + confident Evil-Twin FP distractor (400 px at z = +4.0)
    base_z = torch.full((1, hw), -3.0, dtype=torch.float32)
    base_z[0, :400] = 0.5  # true FG
    base_z[0, 400:800] = 4.0  # Evil-Twin confident FP distractor!
    base_z[0, 800:17000] = -0.1  # 16,200 uncertain BG pixels (beats -|4.0| under legacy -|z|!)

    z_old = base_z.clone().requires_grad_(True)
    torch.manual_seed(7)
    l_old = _sampled_lovasz_hinge_visible(z_old, targets, None, n_pts=4096, error_ordered=False).sum()
    l_old.backward()
    g_old_dist = float(z_old.grad[0, 400:800].norm().item())

    z_new = base_z.clone().requires_grad_(True)
    torch.manual_seed(7)
    l_new = _sampled_lovasz_hinge_visible(z_new, targets, None, n_pts=4096, error_ordered=True).sum()
    l_new.backward()
    g_new_dist = float(z_new.grad[0, 400:800].norm().item())

    assert g_new_dist > 3.0 * g_old_dist, f"Expected >=3x stronger distractor grad, got {g_new_dist:.5f} vs {g_old_dist:.5f}"
    # Confident FP pixels MUST receive positive gradient (pushing logits downward during gradient descent!)
    assert float(z_new.grad[0, 400:800].mean().item()) > 0.0

    # 2. Boundary-Band Tversky (boundary_tversky_weight=0.25): exact linear contribution, empty-safe, bounded [0,1]
    torch.manual_seed(11)
    b, t, sz = 2, 5, 64
    logits = torch.randn((b, t, 1, sz, sz), dtype=torch.float32, requires_grad=True)
    t_mask = torch.zeros((b, t, 1, sz, sz), dtype=torch.float32)
    t_mask[0, :, 0, 28:33, 28:32] = 1.0  # 20 px tiny object (fred/aot regime)
    t_mask[1, 0, 0, 20:36, 20:36] = 1.0  # clip 1 absent on t=1..4!
    valid = torch.ones((b, t), dtype=torch.bool)
    ignore = torch.zeros((b, t, 1, sz, sz), dtype=torch.bool)
    ignore[0, 1:, 0, 26:35, 32:36] = True  # ignore ring beside tiny mask

    crit_base = VOSLoss(loss_version="v2", lovasz_weight=0.45, boundary_tversky_weight=0.0, ohem_min_pixels=64)
    crit_bd = VOSLoss(loss_version="v2", lovasz_weight=0.45, boundary_tversky_weight=0.25, ohem_min_pixels=64)
    torch.manual_seed(99)
    l0, m0 = crit_base(logits, t_mask, valid_frame_mask=valid, ignore_pixel_mask=ignore, return_metrics=True)
    torch.manual_seed(99)
    l1, m1 = crit_bd(logits, t_mask, valid_frame_mask=valid, ignore_pixel_mask=ignore, return_metrics=True)

    assert m0["loss_bd_tversky"] == pytest.approx(0.0)
    assert 0.0 < m1["loss_bd_tversky"] < 1.0
    assert float((l1 - l0).item()) == pytest.approx(0.25 * m1["loss_bd_tversky"], abs=1e-5)

    # Absent frames receive strictly zero gradient from boundary_tversky (all-absent clip -> 0 loss!)
    t_empty = torch.zeros_like(t_mask)
    t_empty[:, 0, 0, 10:20, 10:20] = 1.0
    l_emp, m_emp = crit_bd(logits, t_empty, valid_frame_mask=valid, return_metrics=True)
    assert m_emp["loss_bd_tversky"] == pytest.approx(0.0)
    assert torch.isfinite(l_emp)

    # Backward finite & exact zero grad on ignored pixels when only boundary_tversky is active
    crit_only_bd = VOSLoss(
        loss_version="v2",
        ohem_weight=0.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        empty_max_logit_weight=0.0,
        prompt_recon_weight=0.0,
        boundary_tversky_weight=1.0,
    )
    z_g = torch.randn((b, t, 1, sz, sz), dtype=torch.float32, requires_grad=True)
    l_only, _ = crit_only_bd(z_g, t_mask, valid_frame_mask=valid, ignore_pixel_mask=ignore, return_metrics=False)
    l_only.backward()
    assert torch.isfinite(z_g.grad).all()
    assert float(z_g.grad[ignore].abs().max().item()) == 0.0
    assert float(z_g.grad[1, 1:].abs().max().item()) == 0.0  # absent clip receives exact 0 grad!


def test_gen5_compute_corr_aux_loss_sim_and_flash_modes() -> None:
    """Verify #409 R5-4 / #430: free-transpose bidirectional cost-volume aux loss (sim, dustbin, Flash p_fwd/p_bwd)."""
    import inspect
    from second_opt.vos.metrics import compute_corr_aux_loss

    src = inspect.getsource(compute_corr_aux_loss)
    assert ".any()" not in src and ".item()" not in src

    torch.manual_seed(42)
    b, t, hp, wp = 2, 5, 8, 8
    n_tok = hp * wp
    h, w = hp * 4, wp * 4

    targets = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    targets[0, :, 0, 8:20, 8:20] = 1.0  # visible across all frames
    targets[1, 0, 0, 4:16, 4:16] = 1.0  # clip 1 absent on t=1..4!
    gt_vis = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    # 1. Raw similarity matrices (in: N x N, mid: N x (N+1) with dustbin column)
    sim_in = torch.randn((b, t, n_tok, n_tok), dtype=torch.float32, requires_grad=True)
    sim_mid = torch.randn((b, t, n_tok, n_tok + 1), dtype=torch.float32, requires_grad=True)
    loss_cv = compute_corr_aux_loss(
        {"in": {"sim": sim_in, "hw": (hp, wp)}, "mid": {"sim": sim_mid}},
        targets,
        gt_vis,
    )
    assert torch.isfinite(loss_cv) and float(loss_cv.item()) > 0.0
    loss_cv.backward()
    assert torch.isfinite(sim_in.grad).all() and torch.isfinite(sim_mid.grad).all()
    # Absent clip (b=1) and t=0 MUST have exact zero gradients!
    assert float(sim_in.grad[1].abs().max().item()) == 0.0
    assert float(sim_mid.grad[1].abs().max().item()) == 0.0
    assert float(sim_in.grad[0, 0].abs().max().item()) == 0.0
    assert float(sim_in.grad[0, 1:].abs().sum().item()) > 0.0
    assert float(sim_mid.grad[0, 1:].abs().sum().item()) > 0.0

    # 2. All-absent batch returns exact finite zero with valid grad graph
    sim_zero = torch.randn((b, t, n_tok, n_tok), dtype=torch.float32, requires_grad=True)
    loss_empty = compute_corr_aux_loss({"in": sim_zero}, targets, torch.zeros_like(gt_vis))
    assert float(loss_empty.item()) == pytest.approx(0.0)
    loss_empty.backward()
    assert float(sim_zero.grad.abs().max().item()) == 0.0

    # 3. Flash single-pass p_fwd-only mode + VOSLoss.forward integration
    p_fwd = torch.sigmoid(torch.randn((b, t, 1, hp, wp), dtype=torch.float32)).requires_grad_(True)
    l_flash = compute_corr_aux_loss({"in": {"p_fwd": p_fwd}}, targets, gt_vis)
    assert torch.isfinite(l_flash) and float(l_flash.item()) > 0.0
    l_flash.backward()
    assert float(p_fwd.grad[0, 1:].abs().sum().item()) > 0.0
    assert float(p_fwd.grad[1].abs().max().item()) == 0.0

    crit = VOSLoss(loss_version="v2", corr_aux_weight=0.15, ohem_min_pixels=16, lovasz_num_points=512)
    logits = torch.randn((b, t, 1, h, w), dtype=torch.float32)
    sim_in2 = torch.randn((b, t, n_tok, n_tok), dtype=torch.float32)
    torch.manual_seed(5)
    l_no_cv, m_no_cv = crit(logits, targets, corr_aux_dict=None, return_metrics=True)
    torch.manual_seed(5)
    l_with_cv, m_with_cv = crit(logits, targets, corr_aux_dict={"in": {"sim": sim_in2}}, return_metrics=True)
    assert m_no_cv["loss_corr_aux"] == pytest.approx(0.0)
    assert m_with_cv["loss_corr_aux"] > 0.0
    assert float((l_with_cv - l_no_cv).item()) == pytest.approx(0.15 * m_with_cv["loss_corr_aux"], abs=1e-5)


def test_gen5_data_occ_v2_evil_twin_and_photo_blur_drift(tmp_path: Path) -> None:
    """Verify #409 R5-1/2/4 / #430: occ_aug_v2 3-way, Evil-Twin distractor, per-frame photo/blur drift & prefetcher API."""
    import inspect

    aug_src = inspect.getsource(gpu_vos_augment)
    assert ".any()" not in aug_src and ".item()" not in aug_src

    b, t, h, w = 8, 8, 64, 64
    masks = torch.zeros((b, t, h, w), dtype=torch.float32)
    rgb = torch.zeros((b, t, h, w, 3), dtype=torch.uint8)
    for bi in range(b):
        cy = 18 + (bi % 4) * 8
        cx = 18 + ((bi // 4) % 2) * 16
        masks[bi, :, cy : cy + 16, cx : cx + 16] = 1.0
        rgb[bi, :, :, :, 0] = 30 + bi * 20
        rgb[bi, :, :, :, 1] = 100
        rgb[bi, :, :, :, 2] = 180 - bi * 15
        # Paint distinctive target appearance inside target mask
        rgb[bi, :, cy : cy + 16, cx : cx + 16, 0] = 240
        rgb[bi, :, cy : cy + 16, cx : cx + 16, 1] = 20 + bi * 25
        rgb[bi, :, cy : cy + 16, cx : cx + 16, 2] = 30
    valid = torch.ones((b, t), dtype=torch.bool)
    ignore = torch.zeros((b, t, h, w), dtype=torch.bool)
    ignore[:, :, 0:4, 0:4] = True

    f_ref, m_ref, _, _ = gpu_vos_augment(rgb, masks, valid, None, training=False, dtype=torch.float32)

    # 1. occ_aug_v2 (3-way realistic occlusion, occ_max_frames=4): t=0 strictly preserved, absent & partial frames produced!
    gen = torch.Generator().manual_seed(101)
    f_o2, m_o2, v_o2, i_o2 = gpu_vos_augment(
        rgb,
        masks,
        valid,
        ignore,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=1.0,
        occ_aug_v2=True,
        occ_min_frames=2,
        occ_max_frames=4,
        generator=gen,
    )
    assert i_o2 is not None
    assert torch.equal(m_o2[:, 0], m_ref[:, 0])  # t=0 strictly untouched!
    assert torch.equal(f_o2[:, 0], f_ref[:, 0])
    assert torch.all(v_o2)
    orig_areas = m_ref[:, 1:].sum(dim=(2, 3, 4))
    new_areas = m_o2[:, 1:].sum(dim=(2, 3, 4))
    # Masks on t>=1 can only shrink/disappear (never exceed original area outside target in Mode 1/3; pan shifts within)
    assert int((new_areas < orig_areas - 0.5).sum().item()) >= b  # every clip occluded on >=1 frame
    assert int((new_areas < 0.5).sum().item()) >= 4  # full absence frames generated cleanly
    assert torch.isfinite(f_o2).all()

    # Also verify occ_aug_v2 works cleanly on B=1 edge case
    gen_b1 = torch.Generator().manual_seed(202)
    f_b1, m_b1, _, _ = gpu_vos_augment(
        rgb[:1],
        masks[:1],
        valid[:1],
        None,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        occ_aug_prob=1.0,
        occ_aug_v2=True,
        occ_max_frames=4,
        generator=gen_b1,
    )
    assert torch.equal(m_b1[:, 0], m_ref[:1, 0]) and torch.isfinite(f_b1).all()

    # 2. Evil-Twin Hard Distractor Copy-Paste (hard_distractor_prob=1.0): t=0 mask strictly invariant, RGB mutated!
    gen_tw = torch.Generator().manual_seed(303)
    f_tw, m_tw, _, _ = gpu_vos_augment(
        rgb,
        masks,
        valid,
        None,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        hard_distractor_prob=1.0,
        generator=gen_tw,
    )
    assert torch.equal(m_tw[:, 0], m_ref[:, 0])  # t=0 target mask 100% invariant!
    assert torch.all(m_tw[:, 1:] <= m_ref[:, 1:])  # twin only occludes target, never turns BG to FG!
    assert float((f_tw[:, 1:] - f_ref[:, 1:]).abs().sum().item()) > 0.0

    # 3. Per-frame t>=1 illumination/contrast drift & blur: t=0 RGB strictly untouched, t>=1 mutated, masks untouched!
    gen_pb = torch.Generator().manual_seed(404)
    f_pb, m_pb, _, _ = gpu_vos_augment(
        rgb,
        masks,
        valid,
        None,
        training=True,
        dtype=torch.float32,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        frame_photo_drift_prob=1.0,
        frame_blur_prob=1.0,
        generator=gen_pb,
    )
    assert torch.equal(f_pb[:, 0], f_ref[:, 0])  # t=0 RGB untouched!
    assert torch.equal(m_pb, m_ref)  # all masks untouched!
    assert float((f_pb[:, 1:] - f_ref[:, 1:]).abs().mean().item()) > 0.01

    # 4. AsyncVOSBatchPrefetcher thread-safe Gen 5 R5 constructor + set_aug_probs + get_aug_probs
    _, man_path = _make_synthetic_shard_dataset(tmp_path, n_clips=8, t=6, size=32)
    ds = VOSMemmapDataset(man_path)
    ld = DistributedVOSLoader(ds, batch_size=4, seed=5, num_threads=2)
    with AsyncVOSBatchPrefetcher(
        ld,
        device="cpu",
        dtype=torch.float32,
        training=True,
        augment=True,
        occ_aug_prob=0.40,
        occ_aug_v2=True,
        occ_max_frames=4,
        hard_distractor_prob=0.25,
        frame_photo_drift_prob=0.40,
        frame_blur_prob=0.15,
    ) as pref:
        snap = pref.get_aug_probs()
        assert snap["occ_aug_prob"] == pytest.approx(0.40)
        assert snap["hard_distractor_prob"] == pytest.approx(0.25)
        assert snap["frame_photo_drift_prob"] == pytest.approx(0.40)
        assert snap["frame_blur_prob"] == pytest.approx(0.15)
        batch1 = pref.next_batch()
        assert batch1.frames.shape == (4, 6, 3, 32, 32)
        assert torch.all(batch1.prompt_mask.sum(dim=(1, 2, 3)) >= 8.0)

        # WSD cooldown anneal to 0 while holding occ_cooldown_floor=0.35
        pref.set_aug_probs(
            occ_aug_prob=0.35,
            hard_distractor_prob=0.0,
            frame_photo_drift_prob=0.0,
            frame_blur_prob=0.0,
            occ_max_frames=4,
        )
        snap2 = pref.get_aug_probs()
        assert snap2["occ_aug_prob"] == pytest.approx(0.35)
        assert snap2["hard_distractor_prob"] == pytest.approx(0.0)
        assert snap2["frame_photo_drift_prob"] == pytest.approx(0.0)
        assert snap2["frame_blur_prob"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 8. Gen 6 (`R6`) Data & Loss / Eval Helpers (`#480`, `#481`, `#497`)
# ---------------------------------------------------------------------------


def test_gen6_r6_data_monotonic_anchor_stride_v2_part_drop_zoom_in_and_ar(tmp_path: Path) -> None:
    """Verify #497 R6-2/3: monotonic anchor_swap, 3-way temporal_stride_v2, tiny-guarded part-drop, zoom-in, aniso AR."""
    import inspect
    from second_opt.vos.data import _apply_prompt_morph_jitter, _apply_prompt_part_drop

    # Zero D2H sync invariant across all Gen 6 augment & prefetcher methods
    for fn_name, fn in [
        ("gpu_vos_augment", gpu_vos_augment),
        ("_apply_prompt_morph_jitter", _apply_prompt_morph_jitter),
        ("_apply_prompt_part_drop", _apply_prompt_part_drop),
        ("AsyncVOSBatchPrefetcher.set_aug_probs", AsyncVOSBatchPrefetcher.set_aug_probs),
        ("AsyncVOSBatchPrefetcher.get_aug_probs", AsyncVOSBatchPrefetcher.get_aug_probs),
        ("AsyncVOSBatchPrefetcher._snapshot_aug_state", AsyncVOSBatchPrefetcher._snapshot_aug_state),
        ("AsyncVOSBatchPrefetcher._build_gpu_batch_async", AsyncVOSBatchPrefetcher._build_gpu_batch_async),
        ("AsyncVOSBatchPrefetcher.next_batch", AsyncVOSBatchPrefetcher.next_batch),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    b, t, h, w = 24, 8, 64, 64
    rgb = torch.zeros((b, t, h, w, 3), dtype=torch.uint8)
    masks = torch.zeros((b, t, h, w), dtype=torch.float32)
    for ti in range(t):
        rgb[:, ti, :, :, 0] = ti * 30 + 10  # uniquely encodes original frame index ti
        masks[:, ti, 20:44, 20:44] = 1.0
    valid = torch.ones((b, t), dtype=torch.bool)
    f_ref, _, _, _ = gpu_vos_augment(rgb, masks, valid, None, training=False, dtype=torch.float32)
    ref_vals = [float(f_ref[0, ti, 0, 0, 0].item()) for ti in range(t)]

    def _decode_perm(f_out: torch.Tensor) -> list[list[int]]:
        perms = []
        for bi in range(f_out.shape[0]):
            row = []
            for ti in range(t):
                v = float(f_out[bi, ti, 0, 0, 0].item())
                idx = min(range(t), key=lambda k: abs(ref_vals[k] - v))
                row.append(idx)
            perms.append(row)
        return perms

    # 1. Monotonic anchor_swap restores >= 85% |Δt|=1 adjacent motion pairs vs zig-zag!
    gen_m = torch.Generator().manual_seed(77)
    f_mono, _, _, _ = gpu_vos_augment(
        rgb, masks, valid, None,
        training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        anchor_swap_prob=1.0, anchor_swap_monotonic=True, generator=gen_m,
    )
    perms_m = _decode_perm(f_mono)
    adj1_mono = 0
    for p in perms_m:
        assert sorted(p) == list(range(t))
        assert p[0] >= 1
        adj1_mono += sum(1 for a, c in zip(p[:-1], p[1:]) if abs(a - c) == 1)
    mono_frac = adj1_mono / float(b * (t - 1))
    assert mono_frac >= 0.85, f"Expected >= 85% |Δt|=1 in monotonic anchor_swap, got {mono_frac:.3f}"

    gen_z = torch.Generator().manual_seed(77)
    f_zig, _, _, _ = gpu_vos_augment(
        rgb, masks, valid, None,
        training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        anchor_swap_prob=1.0, anchor_swap_monotonic=False, generator=gen_z,
    )
    perms_z = _decode_perm(f_zig)
    adj1_zig = sum(sum(1 for a, c in zip(p[:-1], p[1:]) if abs(a - c) == 1) for p in perms_z)
    assert mono_frac > (adj1_zig / float(b * (t - 1))) + 0.15

    # 2. 3-way diverse temporal_stride_v2 produces all 3 exact jump tables preserving t=0
    gen_s2 = torch.Generator().manual_seed(88)
    f_s2, _, _, _ = gpu_vos_augment(
        rgb, masks, valid, None,
        training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        temporal_stride_prob=1.0, temporal_stride_v2=True, generator=gen_s2,
    )
    seen_s2 = {tuple(p) for p in _decode_perm(f_s2)}
    expected_s2 = {
        (0, 2, 4, 6, 7, 5, 3, 1),
        (0, 3, 4, 5, 6, 7, 1, 2),
        (0, 1, 2, 5, 6, 7, 3, 4),
    }
    assert seen_s2 == expected_s2

    # 3. Tiny-guarded t=0 prompt part-drop: 0% touch on tiny (<512 px), 12-28% drop on large (>=512 px)!
    pm = torch.zeros((4, 1, 64, 64), dtype=torch.float32)
    pm[0, 0, 10:16, 10:16] = 1.0  # 36 px (< 512) -> MUST stay 100% untouched
    pm[1, 0, 10:30, 10:30] = 1.0  # 400 px (< 512) -> MUST stay 100% untouched
    pm[2, 0, 8:48, 8:48] = 1.0    # 1600 px (>= 512) -> MUST drop outer 12-28% slice
    pm[3, 0, 12:52, 12:52] = 1.0  # 1600 px (>= 512) -> MUST drop outer 12-28% slice
    pm_out = _apply_prompt_part_drop(pm, prob=1.0, generator=torch.Generator().manual_seed(99))
    assert torch.equal(pm_out[0], pm[0])
    assert torch.equal(pm_out[1], pm[1])
    for bi in (2, 3):
        a_before = float(pm[bi].sum().item())
        a_after = float(pm_out[bi].sum().item())
        assert 0.55 * a_before <= a_after < 0.95 * a_before
        assert a_after >= 64.0
        assert torch.all(pm_out[bi] <= pm[bi])  # strictly a subset of original prompt

    # 4. Target-centered tiny_zoom_in_prob=1.0 magnifies corner 6x6 target without cropping it out
    m_zi = torch.zeros((2, t, 64, 64), dtype=torch.float32)
    m_zi[0, :, 4:10, 4:10] = 1.0     # corner 6x6 = 36 px (0.88% area in [0.02%, 2.5%]) -> zoomed IN!
    m_zi[1, :, 12:52, 12:52] = 1.0   # huge 40x40 = 39% area (> 2.5%) -> NOT zoomed in!
    _, m_zi_out, _, _ = gpu_vos_augment(
        rgb[:2], m_zi, valid[:2], None,
        training=True, dtype=torch.float32,
        hflip_prob=0.5, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        tiny_zoom_in_prob=1.0, generator=torch.Generator().manual_seed(123),
    )
    assert float(m_zi_out[0, 0].sum().item()) >= 1.5 * 36.0  # magnified >= 1.5x!
    assert float(m_zi_out[1, 0].sum().item()) == pytest.approx(1600.0, abs=4.0)  # huge mask untouched by zoom-in!

    # 5. Area-preserving aniso_ar_prob=1.0 shifts aspect ratio while preserving area & t=0 guard
    m_ar = torch.zeros((12, t, 64, 64), dtype=torch.float32)
    m_ar[:, :, 14:50, 14:50] = 1.0  # 36x36 square = 1296 px
    _, m_ar_out, _, _ = gpu_vos_augment(
        rgb[:12], m_ar, valid[:12], None,
        training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        aniso_ar_prob=1.0, generator=torch.Generator().manual_seed(321),
    )
    ar_ratios = []
    for bi in range(12):
        mm = m_ar_out[bi, 0, 0] > 0.5
        ys_idx = mm.any(dim=1).nonzero(as_tuple=False).flatten()
        xs_idx = mm.any(dim=0).nonzero(as_tuple=False).flatten()
        bh = float((ys_idx[-1] - ys_idx[0] + 1).item())
        bw = float((xs_idx[-1] - xs_idx[0] + 1).item())
        ar_ratios.append(bw / max(1.0, bh))
        assert 0.85 * 1296.0 <= float(mm.sum().item()) <= 1.20 * 1296.0
    assert any(r > 1.05 for r in ar_ratios) and any(r < 0.95 for r in ar_ratios)

    # 6. AsyncVOSBatchPrefetcher Gen 6 knobs + set_aug_probs / get_aug_probs / next_batch
    _, man_path = _make_synthetic_shard_dataset(tmp_path, n_clips=8, t=6, size=32)
    ld = DistributedVOSLoader(VOSMemmapDataset(man_path), batch_size=4, seed=7, num_threads=2)
    with AsyncVOSBatchPrefetcher(
        ld, device="cpu", dtype=torch.float32, training=True, augment=True,
        prompt_part_drop_prob=0.20,
        tiny_zoom_in_prob=0.20,
        aniso_ar_prob=0.50,
        anchor_swap_prob=0.30,
        anchor_swap_monotonic=True,
        temporal_stride_prob=0.25,
        temporal_stride_v2=True,
    ) as pref:
        snap = pref.get_aug_probs()
        assert snap["prompt_part_drop_prob"] == pytest.approx(0.20)
        assert snap["tiny_zoom_in_prob"] == pytest.approx(0.20)
        assert snap["aniso_ar_prob"] == pytest.approx(0.50)
        b_out = pref.next_batch()
        assert b_out.frames.shape == (4, 6, 3, 32, 32)
        pref.set_aug_probs(
            prompt_part_drop_prob=0.0,
            tiny_zoom_in_prob=0.0,
            aniso_ar_prob=0.0,
            anchor_swap_monotonic=False,
            temporal_stride_v2=False,
        )
        snap2 = pref.get_aug_probs()
        assert snap2["prompt_part_drop_prob"] == pytest.approx(0.0)
        assert snap2["tiny_zoom_in_prob"] == pytest.approx(0.0)
        assert snap2["aniso_ar_prob"] == pytest.approx(0.0)


def test_gen6_r6_metrics_occ_focal_joint_empty_pointrend_bayesian_and_viterbi() -> None:
    """Verify #497 R6-1/4 + PointRend + Bayesian gating + Viterbi visibility (zero D2H syncs, finite grads)."""
    import inspect
    from second_opt.vos.metrics import (
        _compute_joint_empty_loss,
        apply_bayesian_occ_gating,
        compute_pointrend_loss,
        viterbi_smooth_occ,
    )

    for fn_name, fn in [
        ("compute_pointrend_loss", compute_pointrend_loss),
        ("apply_bayesian_occ_gating", apply_bayesian_occ_gating),
        ("viterbi_smooth_occ", viterbi_smooth_occ),
        ("_compute_joint_empty_loss", _compute_joint_empty_loss),
        ("VOSLoss._mask_loss_v2", VOSLoss._mask_loss_v2),
        ("VOSLoss.set_occ_pos_weight", VOSLoss.set_occ_pos_weight),
        ("VOSLoss.set_occ_focal_gamma", VOSLoss.set_occ_focal_gamma),
        ("VOSLoss.set_joint_empty_weight", VOSLoss.set_joint_empty_weight),
        ("VOSLoss.set_pointrend_weight", VOSLoss.set_pointrend_weight),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    torch.manual_seed(42)
    b, t, h, w = 2, 5, 32, 32
    targets = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    targets[0, :, 0, 8:24, 8:24] = 1.0  # clip 0 visible on all frames
    targets[1, 0, 0, 8:24, 8:24] = 1.0  # clip 1 absent on t=1..4!
    valid = torch.ones((b, t), dtype=torch.bool)
    valid[1, 4] = False  # invalid absent frame
    ignore = torch.zeros((b, t, 1, h, w), dtype=torch.bool)
    ignore[1, 2, 0, 0:16, 0:16] = True

    # 1. Decoupled occ_focal_gamma + occ_pos_weight down-weights confident visible frames
    occ_easy = torch.full((b, t, 1), 3.0, dtype=torch.float32)  # p=0.953 (easy on vis, hard on absent)
    logits = torch.randn((b, t, 1, h, w), dtype=torch.float32) * 0.5
    c_base = VOSLoss(loss_version="v2", ohem_weight=0.0, lovasz_weight=0.0, tversky_weight=0.0,
                     empty_max_logit_weight=0.0, prompt_recon_weight=0.0, aux_weight=0.0,
                     occ_weight=1.0, occ_pos_weight=1.0, occ_focal_gamma=0.0)
    c_foc = VOSLoss(loss_version="v2", ohem_weight=0.0, lovasz_weight=0.0, tversky_weight=0.0,
                    empty_max_logit_weight=0.0, prompt_recon_weight=0.0, aux_weight=0.0,
                    occ_weight=1.0, occ_pos_weight=0.50, occ_focal_gamma=1.5)
    l_occ_b, m_occ_b = c_base(logits, targets, occ_logits=occ_easy, valid_frame_mask=valid)
    l_occ_f, m_occ_f = c_foc(logits, targets, occ_logits=occ_easy, valid_frame_mask=valid)
    assert torch.isfinite(l_occ_f) and m_occ_f["loss_occ"] > 0.0 and m_occ_f["loss_occ"] != m_occ_b["loss_occ"]
    c_foc.set_occ_focal_gamma(0.0)
    c_foc.set_occ_pos_weight(1.0)
    l_occ_reset, _ = c_foc(logits, targets, occ_logits=occ_easy, valid_frame_mask=valid)
    assert torch.allclose(l_occ_reset, l_occ_b, atol=1e-6)

    # 2. Joint empty suppression routes finite positive gradients (pushing down) into BOTH occ & mask on absent frames
    l_je = torch.full((b, t, 1, h, w), 2.5, dtype=torch.float32, requires_grad=True)
    o_je = torch.full((b, t, 1), 2.0, dtype=torch.float32, requires_grad=True)
    c_je = VOSLoss(
        loss_version="v2", ohem_weight=0.0, lovasz_weight=0.0, tversky_weight=0.0,
        empty_max_logit_weight=0.0, prompt_recon_weight=0.0, aux_weight=0.0,
        occ_weight=0.0, joint_empty_weight=0.15, empty_topk_pixels=64,
    )
    loss_je, stats_je = c_je(l_je, targets, occ_logits=o_je, valid_frame_mask=valid, ignore_pixel_mask=ignore)
    assert torch.isfinite(loss_je) and stats_je["loss_joint_empty"] > 0.0
    loss_je.backward()
    assert torch.isfinite(l_je.grad).all() and torch.isfinite(o_je.grad).all()
    assert float(l_je.grad[0].abs().max().item()) == 0.0  # visible clip receives 0 joint_empty grad!
    assert float(o_je.grad[0].abs().max().item()) == 0.0
    assert float(l_je.grad[1, 4].abs().max().item()) == 0.0  # invalid frame receives 0 grad!
    assert float(l_je.grad[1, 2, 0, 0:16, 0:16].abs().max().item()) == 0.0  # ignored pixels receive 0 grad!
    assert float(l_je.grad[1, 1].sum().item()) > 0.0  # absent valid frame mask logits pushed down!
    assert float(o_je.grad[1, 1].item()) > 0.0        # absent valid frame occ logit pushed down!

    # Extreme logit numerical stability check (z in [-20, +20]) -> zero NaN/Inf!
    for z_val in (-20.0, 20.0):
        lx = torch.full((b, t, 1, h, w), z_val, dtype=torch.float32, requires_grad=True)
        ox = torch.full((b, t, 1), z_val, dtype=torch.float32, requires_grad=True)
        loss_x, _ = c_je(lx, targets, occ_logits=ox, valid_frame_mask=valid, return_metrics=False)
        loss_x.backward()
        assert torch.isfinite(loss_x) and torch.isfinite(lx.grad).all() and torch.isfinite(ox.grad).all()

    # 3. compute_pointrend_loss standalone & integrated in VOSLoss.forward (zero grad on t=0, absent, invalid, ignore)
    n_pt = 64
    p_coords = torch.empty((b, t, n_pt, 2), dtype=torch.float32).uniform_(-1.0, 1.0)
    # Place half of clip 0 frame 1 points inside top-left ignore box [-1, 0) x [-1, 0)
    p_coords[0, 1, :32, :] = -0.5
    p_coords[0, 1, 32:, :] = 0.5
    ign_pr = torch.zeros((b, t, 1, h, w), dtype=torch.bool)
    ign_pr[0, 1, 0, 0:16, 0:16] = True
    p_log = torch.randn((b, t, n_pt), dtype=torch.float32, requires_grad=True)
    gt_vis = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pr_loss = compute_pointrend_loss(
        p_log, p_coords, targets, gt_vis=gt_vis, valid_frame_mask=valid, ignore_pixel_mask=ign_pr
    )
    assert torch.isfinite(pr_loss) and float(pr_loss.item()) > 0.0
    pr_loss.backward()
    assert torch.isfinite(p_log.grad).all()
    assert float(p_log.grad[:, 0].abs().max().item()) == 0.0       # t=0 untouched!
    assert float(p_log.grad[1].abs().max().item()) == 0.0          # absent clip untouched!
    assert float(p_log.grad[0, 1, :32].abs().max().item()) == 0.0  # ignored points untouched!
    assert float(p_log.grad[0, 1, 32:].abs().sum().item()) > 0.0   # valid points supervised!

    # coord_range="zero_one" matches "neg1_1" identically
    pr_01 = compute_pointrend_loss(
        p_log.detach(), (p_coords + 1.0) * 0.5, targets,
        gt_vis=gt_vis, valid_frame_mask=valid, ignore_pixel_mask=ign_pr, coord_range="zero_one"
    )
    assert torch.allclose(pr_01, pr_loss.detach(), atol=1e-6)

    # VOSLoss integration with pointrend_weight
    c_pr = VOSLoss(loss_version="v2", pointrend_weight=0.25, ohem_min_pixels=16, lovasz_num_points=256)
    torch.manual_seed(9)
    l_no_pr, m_no_pr = c_pr(logits, targets, occ_logits=occ_easy, return_metrics=True)
    torch.manual_seed(9)
    l_w_pr, m_w_pr = c_pr(
        logits, targets, occ_logits=occ_easy,
        point_logits=p_log.detach(), point_coords=p_coords, return_metrics=True,
    )
    assert m_no_pr["loss_pointrend"] == pytest.approx(0.0)
    assert m_w_pr["loss_pointrend"] > 0.0
    assert float((l_w_pr - l_no_pr).item()) == pytest.approx(0.25 * m_w_pr["loss_pointrend"], abs=1e-5)

    # 4. apply_bayesian_occ_gating: Custom Val survives (0.75 * 0.96 = 0.72 > 0.50), SA-V leak suppressed (0.75 * 0.58 = 0.435 < 0.50)!
    mp = torch.tensor([[[[0.96, 0.58]], [[0.96, 0.58]]]], dtype=torch.float32)  # (B=1, T=2, H=1, W=2)
    op = torch.tensor([[0.10, 0.75]], dtype=torch.float32)  # t=0 has low dummy occ=0.10 -> preserved!
    pred_p = apply_bayesian_occ_gating(mp, op, gamma=1.0, thresh=0.5, preserve_t0=True)
    assert pred_p[0, 0, 0, 0].item() is True and pred_p[0, 0, 0, 1].item() is True   # t=0 preserved!
    assert pred_p[0, 1, 0, 0].item() is True   # 0.75 * 0.96 = 0.72 >= 0.50 (Custom Val survives!)
    assert pred_p[0, 1, 0, 1].item() is False  # 0.75 * 0.58 = 0.435 < 0.50 (SA-V leak suppressed!)
    # Exact parity with from_logits=True
    ml = torch.logit(mp)
    ol = torch.logit(op)
    pred_l = apply_bayesian_occ_gating(ml, ol, gamma=1.0, thresh=0.5, from_logits=True, preserve_t0=True)
    assert torch.equal(pred_p, pred_l)

    # 5. viterbi_smooth_occ: heals 1-frame Custom flicker while cleanly gating 3-frame SA-V absence!
    occ_seq = torch.tensor(
        [
            [0.95, 0.95, 0.95, 0.42, 0.95, 0.95, 0.95, 0.95],  # isolated 1-frame dip -> healed!
            [0.95, 0.90, 0.10, 0.08, 0.12, 0.92, 0.95, 0.95],  # 3-frame absence -> gated!
        ],
        dtype=torch.float32,
    )
    vit = viterbi_smooth_occ(occ_seq, stay_prob=0.92, pin_t0_visible=True)
    assert vit.dtype == torch.bool and vit.shape == (2, 8)
    assert vit[0].tolist() == [True] * 8
    assert vit[1].tolist() == [True, True, False, False, False, True, True, True]
    # Exact parity with from_logits=True and 3D (B, T, 1) input
    vit_l = viterbi_smooth_occ(torch.logit(occ_seq).unsqueeze(-1), stay_prob=0.92, from_logits=True)
    assert vit_l.shape == (2, 8, 1)
    assert torch.equal(vit_l.squeeze(-1), vit)


# ---------------------------------------------------------------------------
# 10. Gen 7 (`#676`): L_unc Tiny-Rescue, F2 Zero-Ignore Recompile Fix, F3 Eager MMap & Synthetic-T16
# ---------------------------------------------------------------------------


def test_gen7_l_unc_tiny_rescue_compilable_zero_ignore_and_eager_mmap(tmp_path: Path) -> None:
    """Verify #667 L_unc (tiny-object <8px rescue, 100% absent zero-grad), F2 0-recompile & F3 eager mmap."""
    import inspect
    from second_opt.vos.metrics import compute_uncertainty_loss
    from second_opt.vos.regional_compile import CompilableVOSLoss

    # 1. Zero D2H syncs on all new Gen 7 uncertainty & pass1 loss helpers
    for fn_name, fn in [
        ("compute_uncertainty_loss", compute_uncertainty_loss),
        ("VOSLoss.set_unc_weight", VOSLoss.set_unc_weight),
        ("VOSLoss.set_pass1_aux_weight", VOSLoss.set_pass1_aux_weight),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` in {fn_name}"

    torch.manual_seed(77)
    b, t, h, w = 2, 4, 64, 64
    h4, w4 = h // 4, w // 4

    # 2. 100% absent batch -> exact 0.0 loss and 0.0 finite grad
    t_empty = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    t_empty[:, 0, 0, 16:32, 16:32] = 1.0  # t=0 visible, all t>=1 absent!
    unc_e = torch.randn((b, t, 1, h4, w4), dtype=torch.float32, requires_grad=True)
    p1_e = torch.randn((b, t, 1, h4, w4), dtype=torch.float32, requires_grad=True)
    l_emp = compute_uncertainty_loss(unc_e, p1_e, t_empty)
    assert float(l_emp.item()) == pytest.approx(0.0, abs=1e-7)
    l_emp.backward()
    assert unc_e.grad is not None and torch.isfinite(unc_e.grad).all()
    assert float(unc_e.grad.abs().max().item()) == 0.0
    assert p1_e.grad is None  # pass1_mask_logits_s4 MUST be detached inside compute_uncertainty_loss!

    # 3. <8px tiny-object rescue (6 px object -> avg_pool=6/16=0.375, 2 px -> avg_pool=2/16=0.125 < 0.25 BUT max_pool=1.0 > 0.5!)
    t_tiny = torch.zeros((b, t, 1, h, w), dtype=torch.float32)
    t_tiny[0, :, 0, 20:21, 20:22] = 1.0  # 2 px ultra-tiny object inside one 4x4 cell -> rescued via max_pool2d!
    t_tiny[1, 0, 0, 10:26, 10:26] = 1.0
    t_tiny[1, 1:3, 0, 10:26, 10:26] = 1.0
    # clip 1 frame 3 is invalid; clip 1 frame 2 top-left quadrant is ignored
    vf = torch.ones((b, t), dtype=torch.bool)
    vf[1, 3] = False
    ign = torch.zeros((b, t, 1, h, w), dtype=torch.bool)
    ign[1, 2, 0, 0:32, 0:32] = True

    unc_t = torch.zeros((b, t, 1, h4, w4), dtype=torch.float32, requires_grad=True)
    p1_t = torch.full((b, t, 1, h4, w4), -3.0, dtype=torch.float32, requires_grad=True)  # misses tiny object -> error=1!
    l_tiny = compute_uncertainty_loss(unc_t, p1_t, t_tiny, valid_frame_mask=vf, ignore_pixel_mask=ign)
    assert torch.isfinite(l_tiny) and float(l_tiny.item()) > 0.0
    l_tiny.backward()
    assert unc_t.grad is not None and torch.isfinite(unc_t.grad).all()
    assert p1_t.grad is None  # detached!
    assert float(unc_t.grad[:, 0].abs().max().item()) == 0.0      # t=0 untouched
    assert float(unc_t.grad[1, 3].abs().max().item()) == 0.0      # invalid frame untouched
    assert float(unc_t.grad[1, 2, 0, 0:8, 0:8].abs().max().item()) == 0.0  # ignored pixels untouched
    assert float(unc_t.grad[0, 1, 0, 5, 5].abs().item()) > 0.0    # 2px tiny object cell (20//4=5) rescued & supervised!

    # 4. VOSLoss + CompilableVOSLoss parity & linear scaling for pass1_aux_weight + unc_weight + F2 0-recompiles
    logits = torch.randn((b, t, 1, h, w), dtype=torch.float32) * 0.5
    occ = torch.randn((b, t, 1), dtype=torch.float32) * 0.5
    p1_det = torch.randn((b, t, 1, h4, w4), dtype=torch.float32)
    unc_det = torch.randn((b, t, 1, h4, w4), dtype=torch.float32)

    crit_base = VOSLoss(
        loss_version="v2",
        ohem_min_pixels=16,
        lovasz_num_points=256,
        pass1_aux_weight=0.0,
        unc_weight=0.0,
    )
    crit_ic2 = VOSLoss(
        loss_version="v2",
        ohem_min_pixels=16,
        lovasz_num_points=256,
        pass1_aux_weight=0.25,
        unc_weight=0.15,
    )
    torch.manual_seed(11)
    l_b, m_b = crit_base(
        logits, t_tiny, occ_logits=occ, valid_frame_mask=vf, ignore_pixel_mask=ign,
        unc_logits=unc_det, pass1_mask_logits_s4=p1_det, return_metrics=True,
    )
    torch.manual_seed(11)
    l_i, m_i = crit_ic2(
        logits, t_tiny, occ_logits=occ, valid_frame_mask=vf, ignore_pixel_mask=ign,
        unc_logits=unc_det, pass1_mask_logits_s4=p1_det, return_metrics=True,
    )
    assert m_b["loss_pass1_s4"] == pytest.approx(0.0) and m_b["loss_unc"] == pytest.approx(0.0)
    assert m_i["loss_pass1_s4"] > 0.0 and m_i["loss_unc"] > 0.0
    assert float((l_i - l_b).item()) == pytest.approx(
        0.25 * m_i["loss_pass1_s4"] + 0.15 * m_i["loss_unc"], abs=1e-5
    )

    # Parity between VOSLoss and CompilableVOSLoss (both ignore=None and ignore=Tensor)
    comp = CompilableVOSLoss(crit_ic2, compile_core=False)
    for cur_ign in (None, ign):
        torch.manual_seed(19)
        l_ref, _ = crit_ic2(
            logits, t_tiny, occ_logits=occ, valid_frame_mask=vf, ignore_pixel_mask=cur_ign,
            unc_logits=unc_det, pass1_mask_logits_s4=p1_det, return_metrics=False,
        )
        torch.manual_seed(19)
        l_cmp, _ = comp(
            logits, t_tiny, occ_logits=occ, valid_frame_mask=vf, ignore_pixel_mask=cur_ign,
            unc_logits=unc_det, pass1_mask_logits_s4=p1_det, return_metrics=False,
        )
        assert torch.allclose(l_cmp, l_ref, atol=1e-4, rtol=1e-4)

    # F2 CUDA test: alternating ignore_pixel_mask=None and ignore_pixel_mask=Tensor causes ZERO Dynamo recompiles!
    if torch.cuda.is_available():
        import torch._dynamo as _dynamo

        dev = torch.device("cuda:0")
        crit_gpu = VOSLoss(
            loss_version="v2",
            ohem_min_pixels=16,
            lovasz_num_points=256,
            pass1_aux_weight=0.25,
            unc_weight=0.15,
        ).to(dev)
        comp_gpu = CompilableVOSLoss(crit_gpu, compile_core=True)
        lg = logits.to(dev)
        tg = t_tiny.to(dev)
        og = occ.to(dev)
        vfg = vf.to(dev)
        igng = ign.to(dev)
        p1g = p1_det.to(dev)
        uncg = unc_det.to(dev)

        # Warmup once with None, then run Tensor, then alternate -> frame count must NOT grow after first call!
        l1, _ = comp_gpu(lg, tg, occ_logits=og, valid_frame_mask=vfg, ignore_pixel_mask=None, unc_logits=uncg, pass1_mask_logits_s4=p1g, return_metrics=False)
        assert torch.isfinite(l1)
        frames_after_warmup = int(_dynamo.utils.counters["frames"]["total"])
        for cur_ign_g in (igng, None, igng, None):
            lx, _ = comp_gpu(lg, tg, occ_logits=og, valid_frame_mask=vfg, ignore_pixel_mask=cur_ign_g, unc_logits=uncg, pass1_mask_logits_s4=p1g, return_metrics=False)
            assert torch.isfinite(lx)
        assert int(_dynamo.utils.counters["frames"]["total"]) == frames_after_warmup

    # 5. F3: Eager mmap open at VOSMemmapDataset init, lazy open in advise_willneed, and prefetcher prime + flush_gpu_queue
    _, man_path = _make_synthetic_shard_dataset(tmp_path, n_clips=12, t=6, size=32)
    ds_eager = VOSMemmapDataset(man_path, eager_open_mmaps=True)
    assert all(h._opened for h in ds_eager.shards)
    ds_cold = VOSMemmapDataset(man_path, eager_open_mmaps=False)
    assert all(not h._opened for h in ds_cold.shards)
    ds_cold.shards[0].advise_willneed(0)
    assert ds_cold.shards[0]._opened

    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    for dev in devs:
        ld = DistributedVOSLoader(ds_eager, batch_size=4, seed=5, num_threads=2)
        with AsyncVOSBatchPrefetcher(
            ld,
            device=dev,
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            training=True,
            augment=True,
            occ_aug_prob=0.5,
            double_buffer=True,
        ) as pref:
            pref.prime()
            b0 = pref.next_batch()
            assert b0.frames.shape == (4, 6, 3, 32, 32)
            pref.set_aug_probs(occ_aug_prob=0.0)
            pref.flush_gpu_queue()
            b1 = pref.next_batch()
            assert b1.frames.shape == (4, 6, 3, 32, 32)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)


def test_gen7_synthetic_t16_rules_triton_parity_and_hybrid_adapter(tmp_path: Path) -> None:
    """Verify #668/#674: Synthetic-T16 Rule #1 cap <=0.15, MXFP8 validator, Triton parity & real+synth hybrid adapter."""
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.synthetic_t16 import (
        MAX_REVERSED_CLEAN_LONG_PROB,
        MODE_DOUBLE_OCC_REAPPEAR,
        SYNTH_T16_PRESETS,
        SyntheticT16BatchAdapter,
        SyntheticT16Config,
        cap_reversed_clean_long,
        synthesize_long_horizon_clip_gpu,
        validate_mxfp8_t16_geometry,
        verify_zero_eval_leakage,
    )

    # 1. #674 Rule #1: reversed synthetic clean_long MUST be <= 0.15 everywhere!
    assert MAX_REVERSED_CLEAN_LONG_PROB == pytest.approx(0.15)
    for preset_name in ("gen7_safe", "balanced_eval_density", "default_r7", "hard_reappear", "t12_fast"):
        cfg_p = SYNTH_T16_PRESETS[preset_name]
        assert cfg_p.p_clean_long <= 0.15 + 1e-9
    bad_cfg = SyntheticT16Config(
        p_double_occ_reappear=0.25,
        p_pingpong_crossing=0.20,
        p_cut_reentry=0.10,
        p_clean_long=0.45,
    )
    capped = cap_reversed_clean_long(bad_cfg)
    assert capped.p_clean_long == pytest.approx(0.15)
    assert (
        capped.p_double_occ_reappear
        + capped.p_pingpong_crossing
        + capped.p_cut_reentry
        + capped.p_clean_long
    ) == pytest.approx(1.0, abs=1e-6)

    # 2. MXFP8 32-row alignment validator for Stage-4 T=16
    with pytest.raises(ValueError, match="MXFP8 alignment violation"):
        validate_mxfp8_t16_geometry(micro_batch_size=2, img_size=512, t_len=16, fp8_enabled=True)
    ok_geom = validate_mxfp8_t16_geometry(micro_batch_size=4, img_size=512, t_len=16, fp8_enabled=True)
    assert ok_geom["M_total"] % 32 == 0 and ok_geom["L_tokens"] == 16 * 1024 + 8

    # 3. Synthesize T=16 on CPU & CUDA (Triton vs PyTorch ref parity, bit-exact t=0, binary targets, 1->0->1 gaps)
    def _make_t8_batch(dev: torch.device, seed: int = 12) -> VOSBatch:
        g = torch.Generator(device="cpu").manual_seed(seed)
        b, t, h, w = 4, 8, 64, 64
        fr = torch.rand((b, t, 3, h, w), generator=g, dtype=torch.float32).to(dev)
        mk = torch.zeros((b, t, 1, h, w), dtype=torch.float32, device=dev)
        for bi in range(b):
            y0, x0 = 12 + bi * 4, 14 + bi * 3
            mk[bi, :, 0, y0 : y0 + 20, x0 : x0 + 20] = 1.0
        vf = torch.ones((b, t), dtype=torch.bool, device=dev)
        pm = torch.ones((b, t), dtype=torch.bool, device=dev)
        return VOSBatch(
            frames=fr,
            prompt_mask=mk[:, 0].clone(),
            target_masks=mk,
            valid_frame_mask=vf,
            present_mask=pm,
            ignore_pixel_mask=None,
            sample_weights=torch.ones((b,), dtype=torch.float32, device=dev),
            dataset_ids=torch.zeros((b,), dtype=torch.int64, device=dev),
            is_pad=None,
        )

    b_cpu = _make_t8_batch(torch.device("cpu"))
    out_cpu, meta_cpu = synthesize_long_horizon_clip_gpu(
        b_cpu,
        config=SyntheticT16Config(force_mode=MODE_DOUBLE_OCC_REAPPEAR),
        target_t=16,
        return_metadata=True,
        generator=torch.Generator(device="cpu").manual_seed(101),
    )
    assert out_cpu.frames.shape == (4, 16, 3, 64, 64)
    assert out_cpu.target_masks.shape == (4, 16, 1, 64, 64)
    assert torch.equal(out_cpu.frames[:, 0], b_cpu.frames[:, 0])
    assert torch.equal(out_cpu.prompt_mask, b_cpu.prompt_mask)
    # Binary targets in {0, 1} and exact present_mask consistency
    uniq = torch.unique(out_cpu.target_masks)
    assert all(float(v.item()) in (0.0, 1.0) for v in uniq)
    assert torch.equal(out_cpu.present_mask, out_cpu.target_masks.sum(dim=(2, 3, 4)) > 0.5)
    # double_occ_reappear creates real 1 -> 0 -> 1 occlusion gaps with present_mask==False during gaps!
    assert meta_cpu.mode_ids.tolist() == [0, 0, 0, 0]
    assert int(meta_cpu.is_occluded_frame.sum().item()) > 0
    assert torch.all(out_cpu.present_mask[meta_cpu.is_occluded_frame] == False)  # noqa: E712

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        b_gpu = _make_t8_batch(dev)
        out_triton = synthesize_long_horizon_clip_gpu(
            b_gpu,
            config="gen7_safe",
            target_t=16,
            use_triton=True,
            generator=torch.Generator(device=dev).manual_seed(202),
        )
        assert isinstance(out_triton, VOSBatch)
        assert out_triton.frames.shape == (4, 16, 3, 64, 64)
        assert torch.equal(out_triton.frames[:, 0], b_gpu.frames[:, 0])
        assert torch.equal(out_triton.prompt_mask, b_gpu.prompt_mask)
        assert torch.isfinite(out_triton.frames).all()
        assert torch.equal(out_triton.present_mask, out_triton.target_masks.sum(dim=(2, 3, 4)) > 0.5)

    # 4. SyntheticT16BatchAdapter: hybrid real (70%) + synthetic (30%) mixing + per-rank RNG
    class _DummyPref:
        def __init__(self, t_len: int, tag_val: float) -> None:
            self.t_len = t_len
            self.tag_val = tag_val
            self.calls = 0

        def next_batch(self) -> VOSBatch:
            self.calls += 1
            b = _make_t8_batch(torch.device("cpu"), seed=self.calls)
            if self.t_len == 16:
                fr = torch.full((4, 16, 3, 64, 64), self.tag_val, dtype=torch.float32)
                mk = torch.cat([b.target_masks, b.target_masks], dim=1)
                return VOSBatch(
                    frames=fr,
                    prompt_mask=mk[:, 0].clone(),
                    target_masks=mk,
                    valid_frame_mask=torch.ones((4, 16), dtype=torch.bool),
                    present_mask=torch.ones((4, 16), dtype=torch.bool),
                    ignore_pixel_mask=None,
                    sample_weights=b.sample_weights,
                    dataset_ids=b.dataset_ids,
                    is_pad=None,
                )
            return b

    t8_pref = _DummyPref(8, 0.2)
    t16_real_pref = _DummyPref(16, 0.9)
    adapter = SyntheticT16BatchAdapter(
        config=bad_cfg,  # automatically capped <= 0.15 by enforce_clean_long_cap=True!
        real_t16_prefetcher=t16_real_pref,
        real_t16_mix_prob=0.70,
        seed=42,
        rank=3,
    )
    assert adapter.config.p_clean_long <= 0.15 + 1e-9
    for _ in range(20):
        bx = adapter.next_batch(t8_pref, target_hw=64, target_t=16)
        assert bx.frames.shape == (4, 16, 3, 64, 64)
    # Both real and synthetic sources were actively drawn!
    assert t16_real_pref.calls > 0 and t8_pref.calls > 0

    # 5. verify_zero_eval_leakage catches overlaps and passes on disjoint manifests
    _, m_tr = _make_synthetic_shard_dataset(tmp_path / "tr", n_clips=4, t=4, size=32)
    _, m_val_same = _make_synthetic_shard_dataset(tmp_path / "val_same", n_clips=4, t=4, size=32)
    with pytest.raises(AssertionError, match="Eval leakage detected"):
        verify_zero_eval_leakage(m_tr, [m_val_same], raise_on_leak=True)
    rep_same = verify_zero_eval_leakage(m_tr, [m_val_same], raise_on_leak=False)
    assert rep_same["zero_leakage_verified"] is False and rep_same["total_leaks"] > 0


# ---------------------------------------------------------------------------
# 11. Gen 8 (`#724` / `#733`): Zero-Rebuild Sibling Distractor L_dist & v8_clean_balanced
# ---------------------------------------------------------------------------


def test_gen8_zero_rebuild_sibling_distractor_data_loss_and_zero_recompile(tmp_path: Path) -> None:
    """Verify #724/#733: safe sibling CSR grouping, prefetcher distractor_mask, r=2 boundary guard, W_tot norm & 0 recompiles."""
    import inspect
    from second_opt.vos.data import compute_v8_clean_balanced_weights
    from second_opt.vos.metrics import compute_distractor_loss
    from second_opt.vos.regional_compile import CompilableVOSLoss

    # 1. Strict zero-D2H-sync invariant on all Gen 8 data/loss hot-path functions
    for fn_name, fn in [
        ("compute_distractor_loss", compute_distractor_loss),
        ("VOSLoss.set_distractor_loss_weight", VOSLoss.set_distractor_loss_weight),
        ("gpu_vos_augment", gpu_vos_augment),
        ("AsyncVOSBatchPrefetcher._build_gpu_batch_async", AsyncVOSBatchPrefetcher._build_gpu_batch_async),
        ("AsyncVOSBatchPrefetcher.next_batch", AsyncVOSBatchPrefetcher.next_batch),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    # 2. Build synthetic shard testing ALL 4 safe-grouping invariants from #724 §2.1:
    #    - clips 0 & 1: exact same window, different track_ids (:tr1 vs :tr2) -> MUST pair!
    #    - clip 2: same video & relative frame_indices [0,8,...,55], DIFFERENT sub-clip (f001120 vs f000896) -> MUST NOT pair!
    #    - clips 3 & 4: :trackingnet prefix with DIFFERENT videos -> MUST NOT split on ':tr' of ':trackingnet'!
    #    - clip 5: duplicate track_id as clip 0 -> MUST NOT pair with clip 0!
    t_len, h, w = 4, 32, 32
    pw = w // 8
    n_clips = 6
    shard_dir = tmp_path / "train_v2" / "shard_0000"
    shard_dir.mkdir(parents=True, exist_ok=True)
    rgb_arr = np.full((n_clips, t_len, h, w, 3), 120, dtype=np.uint8)
    masks_raw = np.zeros((n_clips, t_len, h, w), dtype=np.uint8)
    # Clip 0: left box [4:12, 4:12]; Clip 1 (sibling of 0): right box [4:12, 20:28]
    masks_raw[0, :, 4:12, 4:12] = 1
    masks_raw[1, :, 4:12, 20:28] = 1
    # Clip 2: different sub-clip -> bottom box [20:28, 20:28]
    masks_raw[2, :, 20:28, 20:28] = 1
    # Clips 3 & 4: distinct trackingnet videos
    masks_raw[3, :, 8:16, 8:16] = 1
    masks_raw[4, :, 16:24, 16:24] = 1
    # Clip 5: same track_id as clip 0
    masks_raw[5, :, 12:20, 12:20] = 1

    masks_p = np.packbits(masks_raw, axis=-1, bitorder="little")
    assert masks_p.shape == (n_clips, t_len, h, pw)
    rgb_arr.tofile(shard_dir / "rgb.bin")
    masks_p.tofile(shard_dir / "masks.bin")
    np.ones((n_clips, t_len), dtype=np.uint8).tofile(shard_dir / "valid.bin")
    np.ones((n_clips, t_len), dtype=np.uint8).tofile(shard_dir / "present.bin")
    np.full((n_clips,), -1, dtype=np.int32).tofile(shard_dir / "ignore_idx.bin")
    np.zeros((0, t_len, h, pw), dtype=np.uint8).tofile(shard_dir / "ignore_masks.bin")

    meta_clips = [
        {"clip_id": "train_v2:dancetrack__f000896_n56:tr1", "dataset": "dancetrack", "video": "dancetrack0006", "track_id": "tr1", "frame_indices": [0, 8, 16, 24]},
        {"clip_id": "train_v2:dancetrack__f000896_n56:tr2", "dataset": "dancetrack", "video": "dancetrack0006", "track_id": "tr2", "frame_indices": [0, 8, 16, 24]},
        {"clip_id": "train_v2:dancetrack__f001120_n56:tr3", "dataset": "dancetrack", "video": "dancetrack0006", "track_id": "tr3", "frame_indices": [0, 8, 16, 24]},
        {"clip_id": "train_v2:trackingnet__vidA:tr1", "dataset": "trackingnet", "video": "vidA", "track_id": "tr1", "frame_indices": [0, 4, 8, 12]},
        {"clip_id": "train_v2:trackingnet__vidB:tr2", "dataset": "trackingnet", "video": "vidB", "track_id": "tr2", "frame_indices": [0, 4, 8, 12]},
        {"clip_id": "train_v2:dancetrack__f000896_n56:tr1:dup", "dataset": "dancetrack", "video": "dancetrack0006", "track_id": "tr1", "frame_indices": [0, 8, 16, 24]},
    ]
    (shard_dir / "meta.json").write_text(
        json.dumps({"num_clips": n_clips, "t_len": t_len, "height": h, "width": w, "clips": meta_clips})
    )
    man_path = tmp_path / "train_sib_test.json"
    man_path.write_text(
        json.dumps({
            "version": "test_sib",
            "split": "train",
            "T": t_len,
            "H": h,
            "W": w,
            "num_clips": n_clips,
            "shards": [{"path": str(shard_dir), "num_clips": n_clips}],
        })
    )

    ds_no_sib = VOSMemmapDataset(man_path, load_siblings=False)
    assert ds_no_sib.sibling_coverage_stats()["clips_with_siblings"] == 0

    ds_sib = VOSMemmapDataset(man_path, load_siblings=True)
    cov = ds_sib.sibling_coverage_stats()
    # Clips 0, 1, and 5 have cross-track siblings ({0->[1]}, {1->[0,5]}, {5->[1]}); clips 2, 3, 4 have ZERO siblings!
    assert cov["clips_with_siblings"] == 3
    for i_none in (2, 3, 4):
        buf = np.zeros((t_len, h, pw), dtype=np.uint8)
        assert ds_sib.read_distractor_into(i_none, buf) is False
        assert int(buf.sum()) == 0
    buf0 = np.zeros((t_len, h, pw), dtype=np.uint8)
    assert ds_sib.read_distractor_into(0, buf0) is True
    unp0 = np.unpackbits(buf0, axis=-1, bitorder="little")[..., :w]
    assert np.array_equal(unp0, masks_raw[1])  # clip 0 gets clip 1's exact mask (NOT clip 2 or clip 5!)

    # AsyncVOSBatchPrefetcher automatically loads distractor_mask when load_siblings=True (and omits when False)
    ld_off = DistributedVOSLoader(ds_no_sib, batch_size=2, shuffle=False, num_threads=1)
    with AsyncVOSBatchPrefetcher(ld_off, device="cpu", dtype=torch.float32, training=False, augment=False) as pf_off:
        b_off = pf_off.next_batch()
        assert b_off.distractor_mask is None

    ld_on = DistributedVOSLoader(ds_sib, batch_size=2, shuffle=False, num_threads=1)
    with AsyncVOSBatchPrefetcher(ld_on, device="cpu", dtype=torch.float32, training=False, augment=False) as pf_on:
        b_on = pf_on.next_batch()
        assert b_on.distractor_mask is not None
        assert b_on.distractor_mask.dtype == torch.bool
        assert b_on.distractor_mask.shape == (2, t_len, 1, h, w)
        # Batch indices [0, 1]: clip 0 distractor == clip 1 target; clip 1 distractor == clip 0 | clip 5 target
        assert torch.equal(b_on.distractor_mask[0, :, 0], torch.from_numpy(masks_raw[1] > 0))

    # 3. gpu_vos_augment distractor alignment (hflip + target_hw resize + backward-compatible 4-tuple default)
    rgb_t = torch.from_numpy(rgb_arr[:2])
    m_t = torch.from_numpy(masks_raw[:2].astype(np.float32))
    v_t = torch.ones((2, t_len), dtype=torch.bool)
    d_t = torch.stack([torch.from_numpy(masks_raw[1] > 0), torch.from_numpy(masks_raw[0] > 0)], dim=0)
    out4 = gpu_vos_augment(rgb_t, m_t, v_t, None, training=False, dtype=torch.float32)
    assert len(out4) == 4
    _, m_fl, _, _, d_fl = gpu_vos_augment(
        rgb_t,
        m_t,
        v_t,
        None,
        training=True,
        dtype=torch.float32,
        hflip_prob=1.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        target_hw=16,
        distractor_bool=d_t,
        return_distractor=True,
    )
    assert d_fl is not None and d_fl.shape == (2, t_len, 1, 16, 16) and d_fl.dtype == torch.bool
    # Clip 0 target [4:12,4:12] flipped -> right side [2:6, 10:14]; clip 0 distractor [4:12,20:28] flipped -> left side [2:6, 2:6]!
    assert bool(m_fl[0, 0, 0, 3, 12].item() > 0.5) and bool(d_fl[0, 0, 0, 3, 3].item())
    assert not bool(d_fl[0, 0, 0, 3, 12].item())

    # 4. compute_distractor_loss: r=2 boundary guard, t=0/ignore/invalid exclusion, and W_tot spike-free normalization
    b_l, t_l, hl, wl = 4, 4, 32, 32
    tgt_l = torch.zeros((b_l, t_l, 1, hl, wl), dtype=torch.float32)
    tgt_l[:, :, 0, 10:16, 10:16] = 1.0  # target rows 10..15, cols 10..15 (r=2 halo covers 8..17, 8..17!)
    dist_l = torch.zeros((b_l, t_l, 1, hl, wl), dtype=torch.bool)
    # Clip 0: sibling touching within r=2 halo at (10:16, 16:18) AND safe exterior at (10:16, 20:24)
    dist_l[0, :, 0, 10:16, 16:18] = True  # within 2 px of target -> MUST get exact 0 grad!
    dist_l[0, :, 0, 10:16, 20:24] = True  # >= 5 px away -> MUST get positive grad!
    vf_l = torch.ones((b_l, t_l), dtype=torch.bool)
    vf_l[0, 3] = False  # invalid frame -> MUST get 0 grad
    ign_l = torch.zeros((b_l, t_l, 1, hl, wl), dtype=torch.bool)
    ign_l[0, 2, 0, 10:13, 20:24] = True  # ignored half of sibling on t=2 -> MUST get 0 grad

    z_l = torch.full((b_l, t_l, 1, hl, wl), 1.5, dtype=torch.float32, requires_grad=True)
    ld_val = compute_distractor_loss(
        z_l, tgt_l, dist_l, valid_frame_mask=vf_l, ignore_pixel_mask=ign_l, margin=0.5, gamma=1.0, guard_radius=2
    )
    assert torch.isfinite(ld_val) and float(ld_val.item()) > 0.0
    ld_val.backward()
    assert z_l.grad is not None and torch.isfinite(z_l.grad).all()
    assert float(z_l.grad[:, 0].abs().max().item()) == 0.0                  # t=0 untouched
    assert float(z_l.grad[0, 3].abs().max().item()) == 0.0                  # invalid frame untouched
    assert float(z_l.grad[0, 1, 0, 10:16, 16:18].abs().max().item()) == 0.0 # r=2 halo strictly zero-grad!
    assert float(z_l.grad[0, 2, 0, 10:13, 20:24].abs().max().item()) == 0.0 # ignored sibling pixels zero-grad!
    assert float(z_l.grad[0, 1, 0, 10:16, 20:24].min().item()) > 0.0        # clean sibling pushed down!
    assert float(z_l.grad[1:].abs().max().item()) == 0.0                    # clips 1..3 have no siblings

    # W_tot spike-free normalization: 1-clip batch vs 4-clip batch (3 zero-sibling clips) -> exact 4x ratio!
    l_1clip = compute_distractor_loss(z_l[:1].detach(), tgt_l[:1], dist_l[:1], guard_radius=2)
    l_4clip = compute_distractor_loss(z_l.detach(), tgt_l, dist_l, guard_radius=2)
    assert float(l_4clip.item()) == pytest.approx(float(l_1clip.item()) / 4.0, rel=1e-5)

    # 5. VOSLoss + CompilableVOSLoss parity & ZERO Dynamo recompiles on CUDA when alternating distractor=None/Tensor!
    crit_d = VOSLoss(
        loss_version="v2",
        ohem_min_pixels=16,
        lovasz_num_points=256,
        distractor_loss_weight=0.20,
        distractor_margin=0.5,
        distractor_gamma=1.0,
        distractor_guard_radius=2,
    )
    comp_d = CompilableVOSLoss(crit_d, compile_core=False)
    occ_l = torch.randn((b_l, t_l, 1), dtype=torch.float32)
    for cur_d in (None, dist_l):
        torch.manual_seed(31)
        lr, mr = crit_d(z_l.detach(), tgt_l, occ_logits=occ_l, valid_frame_mask=vf_l, ignore_pixel_mask=ign_l, distractor_mask=cur_d, return_metrics=True)
        torch.manual_seed(31)
        lc, mc = comp_d(z_l.detach(), tgt_l, occ_logits=occ_l, valid_frame_mask=vf_l, ignore_pixel_mask=ign_l, distractor_mask=cur_d, return_metrics=True)
        assert torch.allclose(lc, lr, atol=1e-4, rtol=1e-4)
        if cur_d is None:
            assert mr["loss_distractor"] == pytest.approx(0.0) and mc["loss_distractor"] == pytest.approx(0.0)
        else:
            assert mr["loss_distractor"] > 0.0 and mc["loss_distractor"] == pytest.approx(mr["loss_distractor"], rel=1e-4)

    if torch.cuda.is_available():
        import torch._dynamo as _dynamo

        dev = torch.device("cuda:0")
        crit_gpu = VOSLoss(
            loss_version="v2", ohem_min_pixels=16, lovasz_num_points=256, distractor_loss_weight=0.20
        ).to(dev)
        comp_gpu = CompilableVOSLoss(crit_gpu, compile_core=True)
        zg, tg, og, vfg, igng, dg = (
            z_l.detach().to(dev),
            tgt_l.to(dev),
            occ_l.to(dev),
            vf_l.to(dev),
            ign_l.to(dev),
            dist_l.to(dev),
        )
        l0, _ = comp_gpu(zg, tg, occ_logits=og, valid_frame_mask=vfg, ignore_pixel_mask=None, distractor_mask=None, return_metrics=False)
        assert torch.isfinite(l0)
        frames_warm = int(_dynamo.utils.counters["frames"]["total"])
        for step_d, cur_dg in enumerate((dg, None, dg, None)):
            if step_d == 2:
                comp_gpu.set_distractor_loss_weight(0.12)
            lx, _ = comp_gpu(zg, tg, occ_logits=og, valid_frame_mask=vfg, ignore_pixel_mask=igng, distractor_mask=cur_dg, return_metrics=False)
            assert torch.isfinite(lx)
        assert int(_dynamo.utils.counters["frames"]["total"]) == frames_warm

    # 6. v8_clean_balanced weights & live train_manifest_v8_clean.json sibling verification
    w_v8 = compute_v8_clean_balanced_weights(
        {"sav": 25074, "mosev2": 6505, "lvvis": 7874, "lvos_v2": 3012, "mots20": 959, "vkitti2": 1172, "pvsg": 945, "dancetrack": 260}
    )
    assert "pvsg" not in w_v8
    assert sum(w_v8.values()) == pytest.approx(1.0, abs=1e-9)
    assert w_v8["sav"] == pytest.approx(0.270, abs=1e-9)
    assert w_v8["mots20"] <= 0.018 + 1e-9 and w_v8["vkitti2"] <= 0.015 + 1e-9

    live_v8 = Path("/home/catid/second/data/manifests/train_manifest_v8_clean.json")
    if live_v8.is_file():
        ds_v8 = VOSMemmapDataset(live_v8, eager_open_mmaps=False, load_siblings=True)
        st_v8 = ds_v8.sibling_coverage_stats()
        assert st_v8["total_clips"] >= 70_000
        assert st_v8["coverage_pct"] >= 55.0
        assert "pvsg" not in ds_v8.dataset_counts()
        assert ds_v8.dataset_counts().get("mots20", 0) > 0 and ds_v8.dataset_counts().get("vkitti2", 0) > 0


# ---------------------------------------------------------------------------
# 12. Gen 8B (`#763` §2 / `#770` §4.1): Causal Scale-Jitter, Zoom-Out Mean-Pad & Compiled GPU Aug
# ---------------------------------------------------------------------------


def test_gen8b_scale_jitter_zoom_out_mean_pad_and_compiled_prefetcher(tmp_path: Path) -> None:
    """Verify #763 §3 Tests #4-#6 (zero extra RNG, causality/tiny-guard/bbox-clamp, mean-pad+distractor) & compiled aug."""
    import inspect
    from second_opt.vos.data import _apply_prompt_morph_jitter, _apply_prompt_part_drop

    # 1. Strict zero-D2H-sync invariant across all Gen 8B data/aug hot-path functions
    for fn_name, fn in [
        ("gpu_vos_augment", gpu_vos_augment),
        ("_apply_prompt_morph_jitter", _apply_prompt_morph_jitter),
        ("_apply_prompt_part_drop", _apply_prompt_part_drop),
        ("AsyncVOSBatchPrefetcher._build_gpu_batch_async", AsyncVOSBatchPrefetcher._build_gpu_batch_async),
        ("AsyncVOSBatchPrefetcher._get_or_build_compiled_aug", AsyncVOSBatchPrefetcher._get_or_build_compiled_aug),
        ("AsyncVOSBatchPrefetcher.set_aug_probs", AsyncVOSBatchPrefetcher.set_aug_probs),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"D2H sync `.any()` found in {fn_name}"
        assert ".item()" not in src, f"D2H sync `.item()` found in {fn_name}"

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for dev in devices:
        # 2. Spec §3 Test #4: scale_jitter_prob=0.0 + zoom_out_mean_pad=False -> bit-exact parity (0 extra RNG draws!)
        b, t, h, w = 2, 4, 64, 64
        rgb = torch.randint(0, 256, (b, t, h, w, 3), dtype=torch.uint8, device=dev)
        masks = torch.zeros((b, t, h, w), dtype=torch.float32, device=dev)
        masks[:, :, 16:40, 16:40] = 1.0
        valid = torch.ones((b, t), dtype=torch.bool, device=dev)

        g1 = torch.Generator(device=dev).manual_seed(2026)
        f1, m1, v1, i1 = gpu_vos_augment(
            rgb, masks, valid, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.5, affine_prob=0.75, color_jitter_prob=0.75, temporal_reverse_prob=0.25,
            tiny_zoom_prob=0.20, tiny_zoom_in_prob=0.20, aniso_ar_prob=0.12,
            generator=g1,
        )
        g2 = torch.Generator(device=dev).manual_seed(2026)
        f2, m2, v2, i2 = gpu_vos_augment(
            rgb, masks, valid, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.5, affine_prob=0.75, color_jitter_prob=0.75, temporal_reverse_prob=0.25,
            tiny_zoom_prob=0.20, tiny_zoom_in_prob=0.20, aniso_ar_prob=0.12,
            scale_jitter_prob=0.0, scale_jitter_range=(0.70, 1.65), zoom_out_mean_pad=False,
            generator=g2,
        )
        assert torch.equal(f1, f2)
        assert torch.equal(m1, m2)
        assert torch.equal(v1, v2)
        assert i1 is None and i2 is None

        # 3. Spec §3 Test #5a: Strict t=0 causality (perturbing masks[:, 1:] produces bit-identical frames & masks[:, 0]!)
        masks_p = masks.clone()
        masks_p[:, 1:] = 0.0
        masks_p[:, 1:, 0:8, 0:8] = 1.0
        ga = torch.Generator(device=dev).manual_seed(777)
        fa, ma, _, _ = gpu_vos_augment(
            rgb, masks, valid, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.5, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
            scale_jitter_prob=1.0, scale_jitter_range=(0.70, 1.65), zoom_out_mean_pad=True,
            generator=ga,
        )
        gb = torch.Generator(device=dev).manual_seed(777)
        fb, mb, _, _ = gpu_vos_augment(
            rgb, masks_p, valid, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.5, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
            scale_jitter_prob=1.0, scale_jitter_range=(0.70, 1.65), zoom_out_mean_pad=True,
            generator=gb,
        )
        assert torch.equal(fa, fb)
        assert torch.equal(ma[:, 0], mb[:, 0])

        # 4. Spec §3 Test #5b: Tiny-object zoom-out guard (10x10=100 px < 256 px on 512^2 NEVER shrinks below 1.0x!)
        h5, w5 = 512, 512
        rgb_tiny = torch.full((1, 2, h5, w5, 3), 100, dtype=torch.uint8, device=dev)
        m_tiny = torch.zeros((1, 2, h5, w5), dtype=torch.float32, device=dev)
        m_tiny[0, :, 250:260, 250:260] = 1.0  # 100 px < 256 px and < 0.5%
        v_tiny = torch.ones((1, 2), dtype=torch.bool, device=dev)
        for seed in range(25):
            gt = torch.Generator(device=dev).manual_seed(5000 + seed)
            _, mt_out, _, _ = gpu_vos_augment(
                rgb_tiny, m_tiny, v_tiny, None,
                training=True, dtype=torch.float32,
                hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
                scale_jitter_prob=1.0, scale_jitter_range=(0.70, 0.85), zoom_out_mean_pad=True,
                generator=gt,
            )
            area_out = float(mt_out[0, 0, 0].sum().item())
            assert area_out >= 95.0, f"Tiny target shrunk on seed={seed}: {area_out} < 95 px!"

        # 5. Spec §3 Test #5c: Corner 64x64 target under scale_jitter=(1.40, 1.65) preserves 100% of t=0 bbox inside crop!
        m_corner = torch.zeros((1, 2, h5, w5), dtype=torch.float32, device=dev)
        m_corner[0, :, 20:84, 20:84] = 1.0  # 64x64 = 4096 px near top-left corner (20, 20)
        for seed in range(12):
            gc = torch.Generator(device=dev).manual_seed(6000 + seed)
            _, mc_out, _, _ = gpu_vos_augment(
                rgb_tiny, m_corner, v_tiny, None,
                training=True, dtype=torch.float32,
                hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
                scale_jitter_prob=1.0, scale_jitter_range=(1.40, 1.65), zoom_out_mean_pad=True,
                generator=gc,
            )
            m0_c = mc_out[0, 0, 0] > 0.5
            area_c = float(m0_c.sum().item())
            # Scale in [1.40, 1.65] -> unclipped area must be >= 0.90 * 1.40^2 * 4096 (~7225 px)!
            assert area_c >= 0.90 * (1.40 ** 2) * 4096.0, f"Corner target clipped on seed={seed}: area={area_c}"
            # Because original bbox had 20 px margin from image border, bbox-clamped crop preserves non-clipped mask!
            assert not bool(m0_c[0, :].any().item()) and not bool(m0_c[-1, :].any().item())
            assert not bool(m0_c[:, 0].any().item()) and not bool(m0_c[:, -1].any().item())

        # 6. Spec §3 Test #6: Zoom-out mean-RGB pad (0.0 post-norm!) vs reflection & distractor_bool OOB zeroing!
        h_z, w_z = 64, 64
        rgb_edge = torch.zeros((1, 2, h_z, w_z, 3), dtype=torch.uint8, device=dev)
        rgb_edge[:, :, :, :16, 0] = 255  # bright red edge strip -> reflection duplicates bright red into OOB!
        rgb_edge[:, :, :, 16:, 1] = 220  # bright green interior
        m_edge = torch.zeros((1, 2, h_z, w_z), dtype=torch.float32, device=dev)
        m_edge[0, :, 8:56, 0:16] = 1.0  # edge-touching target
        d_edge = torch.zeros((1, 2, h_z, w_z), dtype=torch.bool, device=dev)
        d_edge[0, :, 8:56, 48:64] = True  # edge-touching sibling distractor on right edge!
        v_edge = torch.ones((1, 2), dtype=torch.bool, device=dev)

        g_mp = torch.Generator(device=dev).manual_seed(9001)
        f_mp, m_mp, _, _, d_mp = gpu_vos_augment(
            rgb_edge, m_edge, v_edge, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
            max_rotation_deg=0.0,
            scale_jitter_prob=1.0, scale_jitter_range=(0.70, 0.70), zoom_out_mean_pad=True,
            distractor_bool=d_edge, return_distractor=True,
            generator=g_mp,
        )
        g_ref = torch.Generator(device=dev).manual_seed(9001)
        f_ref, _, _, _, _ = gpu_vos_augment(
            rgb_edge, m_edge, v_edge, None,
            training=True, dtype=torch.float32,
            hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
            max_rotation_deg=0.0,
            scale_jitter_prob=1.0, scale_jitter_range=(0.70, 0.70), zoom_out_mean_pad=False,
            distractor_bool=d_edge, return_distractor=True,
            generator=g_ref,
        )
        assert d_mp is not None and d_mp.dtype == torch.bool
        # With scale=0.70, ~51% of pixels are OOB -> exact IMAGENET_MEAN normalizes to exact 0.0 across all 3 RGB channels!
        is_exact_mean_px = f_mp[0, 0].abs().amax(dim=0) < 1e-5
        oob_frac = float(is_exact_mean_px.float().mean().item())
        assert oob_frac >= 0.30, f"Expected >=30% exact IMAGENET_MEAN OOB pixels at scale=0.70, got {oob_frac:.3f}"
        # Every OOB pixel has exact 0 target mask AND exact False distractor mask!
        assert float(m_mp[0, 0, 0][is_exact_mean_px].sum().item()) == 0.0
        assert int(d_mp[0, 0, 0][is_exact_mean_px].sum().item()) == 0
        # Meanwhile reflection mode (zoom_out_mean_pad=False) reflects bright red/green pixels into those OOB pixels!
        assert float(f_ref[0, 0][:, is_exact_mean_px].abs().mean().item()) > 0.5

    # 7. Compiled AsyncVOSBatchPrefetcher (compile_gpu_aug=True) on CUDA: WSD cooldown + RNG variation + target_hw switch
    if torch.cuda.is_available():
        _, man_path = _make_synthetic_shard_dataset(tmp_path / "comp_aug", n_clips=12, t=6, size=64)
        ds_c = VOSMemmapDataset(man_path)
        ld_c = DistributedVOSLoader(ds_c, batch_size=4, seed=13, num_threads=2)
        with AsyncVOSBatchPrefetcher(
            ld_c,
            device="cuda:0",
            dtype=torch.bfloat16,
            training=True,
            augment=True,
            occ_aug_prob=0.5,
            copy_paste_prob=0.35,
            tiny_zoom_in_prob=0.20,
            scale_jitter_prob=0.25,
            scale_jitter_range=(0.70, 1.65),
            zoom_out_mean_pad=True,
            aniso_ar_prob=0.12,
            prompt_jitter_prob=0.5,
            prompt_jitter_radius=2,
            prompt_part_drop_prob=0.15,
            target_hw=48,
            compile_gpu_aug=True,
        ) as pref:
            assert pref.compile_gpu_aug is True
            b0 = pref.next_batch()
            b1 = pref.next_batch()
            assert b0.frames.shape == (4, 6, 3, 48, 48)
            assert not torch.equal(b0.frames, b1.frames)
            # Switch resolution & anneal cooldown probs -> 0.0
            pref.set_target_size(None)
            pref.set_aug_probs(
                occ_aug_prob=0.0,
                scale_jitter_prob=0.0,
                prompt_jitter_prob=0.0,
                prompt_part_drop_prob=0.0,
            )
            pref.flush_gpu_queue()
            b2 = pref.next_batch()
            assert b2.frames.shape == (4, 6, 3, 64, 64)
            assert torch.equal(b2.prompt_mask, b2.target_masks[:, 0])
            assert torch.all(b2.target_masks[:, 1:].sum(dim=(2, 3, 4)) > 0.5)
            torch.cuda.synchronize("cuda:0")



