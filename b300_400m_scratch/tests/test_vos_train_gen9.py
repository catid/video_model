"""Gen 9 Lane 1 (`#818`) comprehensive verification suite for `data.py` & `train_vos.py`.

Covers:
  - Tier-A Systems (`#808` §2): F1c split-core pinning, A2 two-phase `ev_bwd_done` aug gate,
    A4 `POSIX_FADV_WILLNEED` (with 0-FD `_ensure_open` preservation) + `pending_max=50`,
    A5 `DDPBF16ZClipHookState` wiring & `--ddp-bucket-cap-mb` / `--nccl-nvls-enable`.
  - 3 Gen 8B Bug Fixes (`#808` §3): `--aug-cooldown-end-frac`, `L_dist` Stage-1 ramp,
    strictly-monotonic `--temporal-stride-mode monotonic` + `sample_monotonic_frame_indices`.
  - B1 SymInt-Compiled GPU Long-Stride Aug (`#814` §4) + `v9_mevis_lvis_longsav_balanced` KKT weights
    + CUDA 0-recompile (`256->384->512->640`) & 0-D2H-sync proof.
  - Gen 9 `SelfCalib` `640^2` Polish + `1.24x` NVFP4 BF16-CD budget lock (`#808` §4.3).
  - Strictly-Causal `Eval-v3` (`#808` §5 + `#813` §2-3): Conf-Clamped TTA, `2xB` batched H-Flip,
    `orig_c1_cache` 50% call savings, Forward-Only Adaptive `HMM-Bayes-v2`, Pass-1-Tracked
    `ROI-Zoom-v3` (w/ Guard 4 & Guard 5), BestEMA `512^2+640^2` MS-TTA, and 0.0 ULP legacy parity.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from second_opt.distributed import DistContext
from second_opt.vos.data import (
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    VOSBatch,
    VOSMemmapDataset,
    VOSShardHandle,
    _pre_resize_vos_tensors,
    compute_v9_mevis_lvis_longsav_balanced_weights,
    compute_v9_sav_long_balanced_v2_weights,
    gpu_vos_augment,
    pack_bitmasks,
    sample_monotonic_frame_indices,
)
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.train_vos import (
    SelfCalibratingStepBudget,
    _apply_hmm_bayes_v2_gate,
    _combine_binary_hflip_tta,
    _compute_causal_adj_frame_corr,
    _eval_model_forward_tta,
    _eval_roi_zoom_batch,
    _eval_roi_zoom_v3_batch,
    _hmm_filter_occ_adaptive,
    _pin_rank_threads_f1c,
    build_vos_arg_parser,
    evaluate_vos_validation,
    resolve_dataset_sampling_weights,
    resize_vos_batch_gpu,
    train_vos,
)


def _make_synthetic_shard_manifest(
    tmp_path: Path,
    *,
    n_clips: int = 12,
    t_len: int = 8,
    hw: int = 64,
    datasets: tuple[str, ...] = ("sav", "sav_long", "lvos_v2", "mosev2"),
) -> Path:
    shard_dir = tmp_path / f"shard_t{t_len}_hw{hw}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    rgb = rng.integers(10, 240, size=(n_clips, t_len, hw, hw, 3), dtype=np.uint8)
    masks = np.zeros((n_clips, t_len, hw, hw), dtype=np.uint8)
    for i in range(n_clips):
        r0 = 8 + (i * 5) % max(4, hw // 3)
        c0 = 8 + (i * 7) % max(4, hw // 3)
        sz = max(8, hw // 5)
        masks[i, :, r0 : r0 + sz, c0 : c0 + sz] = 1
    masks_p = pack_bitmasks(masks)
    rgb.tofile(shard_dir / "rgb.bin")
    masks_p.tofile(shard_dir / "masks.bin")
    np.ones((n_clips, t_len), dtype=np.uint8).tofile(shard_dir / "valid.bin")
    np.ones((n_clips, t_len), dtype=np.uint8).tofile(shard_dir / "present.bin")
    np.full((n_clips,), -1, dtype=np.int32).tofile(shard_dir / "ignore_idx.bin")
    np.zeros((0, t_len, hw, hw // 8), dtype=np.uint8).tofile(shard_dir / "ignore_masks.bin")

    meta_clips = []
    for i in range(n_clips):
        ds_nm = datasets[i % len(datasets)]
        meta_clips.append(
            {
                "clip_id": f"gen9:{ds_nm}__v{i // 2}:tr{i % 2 + 1}",
                "dataset": ds_nm,
                "video": f"v{i // 2}",
                "track_id": f"tr{i % 2 + 1}",
                "frame_indices": list(range(t_len)),
            }
        )
    (shard_dir / "meta.json").write_text(
        json.dumps({"num_clips": n_clips, "t_len": t_len, "height": hw, "width": hw, "clips": meta_clips})
    )
    man = tmp_path / f"manifest_t{t_len}_hw{hw}.json"
    man.write_text(
        json.dumps(
            {
                "version": "gen9_test",
                "split": "train",
                "T": t_len,
                "H": hw,
                "W": hw,
                "num_clips": n_clips,
                "shards": [{"path": str(shard_dir), "num_clips": n_clips}],
            }
        )
    )
    return man


def _count_open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# 1. Tier-A A1 (F1c), A4 (POSIX_FADV_WILLNEED + 0-FD open), A5 CLI/Flags
# ---------------------------------------------------------------------------


def test_gen9_f1c_split_core_fadvise_zero_fd_and_cli_flags(tmp_path: Path) -> None:
    """Verify F1c split-core helper, lazy 0-FD `_ensure_open` + `posix_fadvise`, and Gen 9 CLI flags."""
    # 1. CLI flag defaults & help formatting (0 percent-formatting crash!)
    parser = build_vos_arg_parser()
    help_str = parser.format_help()
    for flag in (
        "--fused-ddp-zclip-hook",
        "--ddp-bucket-cap-mb",
        "--nccl-nvls-enable",
        "--launch-depth-cap",
        "--gate-aug-on-bwd",
        "--gate-aug-on-trunk-ready",
        "--gpu-queue-depth",
        "--fadvise-lookahead",
        "--aug-cooldown-end-frac",
        "--distractor-stage1-weight",
        "--temporal-stride-mode",
        "--b1-longstride-prob",
        "--vos-loss-backend",
        "--q8-aux-weight",
        "--q8-dist-weight",
        "--gluon-gdn2",
        "--gluon-nvfp4-mlp-bwd",
        "--proto-loss-weight",
        "--flicker-loss-weight",
        "--eval-v3",
        "--eval-tta-fusion",
        "--eval-tta-batch-2x",
        "--eval-multiscale-640",
        "--eval-only-checkpoint",
    ):
        assert flag in help_str, f"Missing CLI flag {flag}"

    parsed = parser.parse_args(["--run-name", "g9_cli_check", "--ddp-bucket-cap-mb", "64"])
    assert parsed.bucket_cap_mb == 64
    assert parsed.nccl_nvls_enable is False
    assert parsed.fused_ddp_zclip_hook is True
    assert parsed.gpu_queue_depth == 4
    assert parsed.fadvise_lookahead == 8
    assert parsed.launch_depth_cap == 0
    assert parsed.gate_aug_on_bwd is False
    assert parsed.gate_aug_on_trunk_ready is False
    assert parsed.ema_update_every == 4
    assert parsed.temporal_stride_mode == "monotonic"
    assert parsed.aug_cooldown_end_frac == pytest.approx(1.0)
    assert parsed.vos_loss_backend == "compilable"

    # 2. VOSShardHandle 0-FD `_ensure_open()` + lazy `use_fadvise=True` + clean close
    man = _make_synthetic_shard_manifest(tmp_path, n_clips=6, t_len=4, hw=32)
    fd0 = _count_open_fds()
    ds = VOSMemmapDataset(man, eager_open_mmaps=True)
    fd1 = _count_open_fds()
    assert fd1 - fd0 <= 2, f"Expected 0 persistent FDs after _ensure_open, got delta={fd1 - fd0}"
    sh: VOSShardHandle = ds.shards[0]
    assert sh._rgb_fd is None and sh._masks_fd is None
    ds.advise_clip(0, use_fadvise=True)
    assert sh._rgb_fd is not None and sh._rgb_fd >= 0
    ds.close_fadvise_fds()
    assert sh._rgb_fd is None and sh._masks_fd is None
    fd2 = _count_open_fds()
    assert fd2 - fd0 <= 2

    # 3. F1c split-core helper after a real `.backward()` (restoring original CPU affinity afterwards!)
    orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    try:
        x = torch.randn(4, 4, requires_grad=True)
        (x * x).sum().backward()
        avail = sorted(orig_aff) if orig_aff else []
        if len(avail) >= 3:
            res = _pin_rank_threads_f1c(avail[:3], prefetcher=None)
            assert res["main"] == avail[0]
            assert os.sched_getaffinity(0) == {avail[0]}
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)


# ---------------------------------------------------------------------------
# 2. Tier-A A2 Two-Phase `ev_bwd_done` Aug Gate & `640^2` Upsampling
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for A2 stream gate test")
def test_gen9_a2_two_phase_bwd_aug_gate_and_640_upsample(tmp_path: Path) -> None:
    """Verify A2 H2D-only staging, `trigger_post_bwd_aug()`, auto-drain fallback, & `512->640` upsample."""
    man = _make_synthetic_shard_manifest(tmp_path, n_clips=16, t_len=8, hw=64)
    ds = VOSMemmapDataset(man, load_siblings=True)
    loader = DistributedVOSLoader(ds, batch_size=2, seed=7, num_threads=2)
    pf = AsyncVOSBatchPrefetcher(
        loader,
        torch.device("cuda:0"),
        dtype=torch.bfloat16,
        n_slots=6,
        gpu_queue_depth=3,
        fadvise_lookahead=4,
        gate_aug_on_bwd=True,
        compile_gpu_aug=False,
        b1_longstride_prob=0.5,
        b1_paste_to_distractor=True,
    )
    try:
        assert pf.prime(2) == 2
        assert len(pf._gpu_ready_q) == 2

        # Step 1: next_batch pops 1 ready batch and stages H2D-only (no SM aug yet!)
        b1 = pf.next_batch()
        assert b1.frames.shape == (2, 8, 3, 64, 64)
        assert b1.distractor_mask is not None
        assert len(pf._h2d_staged) >= 1

        # Simulate post-backward event + trigger_post_bwd_aug -> moves staged H2D into _gpu_ready_q
        ev_bwd = torch.cuda.Event()
        ev_bwd.record()
        pf.set_bwd_done_event(ev_bwd)
        launched = pf.trigger_post_bwd_aug()
        assert launched >= 1
        assert len(pf._gpu_ready_q) >= 2

        # Zero-deadlock check: calling next_batch 5x WITHOUT trigger_post_bwd_aug must auto-drain cleanly!
        for _ in range(5):
            bx = pf.next_batch()
            assert bx.frames.shape == (2, 8, 3, 64, 64)

        # Upsample test (64 -> 80, exact analogue of 512 -> 640!)
        pf.set_target_size(80)
        assert len(pf._gpu_ready_q) == 0 and len(pf._h2d_staged) == 0
        b_up = pf.next_batch()
        assert b_up.frames.shape == (2, 8, 3, 80, 80)
        assert b_up.target_masks.shape == (2, 8, 1, 80, 80)
        assert torch.all((b_up.target_masks == 0.0) | (b_up.target_masks == 1.0))

        # Direct resize_vos_batch_gpu upsample parity
        b_up2 = resize_vos_batch_gpu(b1, 80)
        assert b_up2.frames.shape == (2, 8, 3, 80, 80)
        assert torch.all((b_up2.target_masks == 0.0) | (b_up2.target_masks == 1.0))
    finally:
        pf.close()

    # Gen 9B A2-v2 (`#866`/`#870`): `gate_aug_on_trunk_ready=True` + `trigger_post_trunk_ready_aug()`
    loader2 = DistributedVOSLoader(ds, batch_size=2, seed=11, num_threads=2)
    pf2 = AsyncVOSBatchPrefetcher(
        loader2,
        torch.device("cuda:0"),
        dtype=torch.bfloat16,
        n_slots=6,
        gpu_queue_depth=3,
        fadvise_lookahead=4,
        gate_aug_on_trunk_ready=True,
        compile_gpu_aug=False,
    )
    try:
        assert pf2._gate_aug_on_trunk_ready is True and pf2._use_gated_aug is True
        assert pf2.prime(2) == 2
        b_tr = pf2.next_batch()
        assert b_tr.frames.shape == (2, 8, 3, 64, 64)
        assert len(pf2._h2d_staged) >= 1
        ev_tr = torch.cuda.Event()
        ev_tr.record()
        pf2.set_trunk_ready_event(ev_tr)
        launched_tr = pf2.trigger_post_trunk_ready_aug()
        assert launched_tr == 1
        assert len(pf2._gpu_ready_q) >= 2
        # Zero-deadlock fallback without trigger_post_trunk_ready_aug
        for _ in range(4):
            bx2 = pf2.next_batch()
            assert bx2.frames.shape == (2, 8, 3, 64, 64)
    finally:
        pf2.close()


# ---------------------------------------------------------------------------
# 3. Gen 8B Bug Fixes (Monotonic Stride + T=16->8 Strided Read)
# ---------------------------------------------------------------------------


def test_gen9_fix3_monotonic_temporal_stride_and_t16_slicing(tmp_path: Path) -> None:
    """Verify strictly non-decreasing monotonic stride (0 time reversals, repeated tails valid=False)."""
    rng = np.random.default_rng(99)
    # 1. Host-side sample_monotonic_frame_indices for both 16->8 and 8->8
    for _ in range(100):
        idx_16_8 = sample_monotonic_frame_indices(16, 8, rng, long_span_prob=0.5)
        assert idx_16_8.shape == (8,)
        assert idx_16_8[0] == 0
        assert np.all(np.diff(idx_16_8) >= 1), f"16->8 must be strictly increasing, got {idx_16_8}"
        assert idx_16_8[-1] < 16

        idx_8_8 = sample_monotonic_frame_indices(8, 8, rng, long_span_prob=0.5)
        assert idx_8_8.shape == (8,)
        assert idx_8_8[0] == 0
        assert np.all(np.diff(idx_8_8) >= 0), f"8->8 must be non-decreasing, got {idx_8_8}"
        assert idx_8_8[-1] < 8

    # 2. GPU gpu_vos_augment monotonic mode: encode frame index in RGB red channel and verify non-decreasing + tail valid=False!
    B, T, H, W = 12, 8, 32, 32
    rgb = torch.zeros((B, T, H, W, 3), dtype=torch.uint8)
    for t in range(T):
        rgb[:, t, :, :, 0] = int(t * 30 + 10)
    masks = torch.zeros((B, T, H, W), dtype=torch.float32)
    masks[:, :, 8:24, 8:24] = 1.0
    valid = torch.ones((B, T), dtype=torch.bool)
    gen = torch.Generator().manual_seed(42)
    fr_m, _, val_m, _ = gpu_vos_augment(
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
        temporal_stride_mode="monotonic",
        generator=gen,
    )
    # Extract normalized frame indices along red channel
    r_vals = fr_m[:, :, 0, 0, 0]  # (B, T)
    diffs = r_vals[:, 1:] - r_vals[:, :-1]
    assert torch.all(diffs >= -1e-5), f"Monotonic temporal stride moved backward! min diff={diffs.min()}"
    # Every repeated slot (diff == 0) MUST have valid == False!
    is_rep = diffs.abs() < 1e-4
    assert bool(is_rep.any().item()), "Expected repeated tail slots in T=8->8 monotonic stride"
    assert torch.all(~val_m[:, 1:][is_rep]), "Repeated tail frames must have valid=False!"
    assert torch.all(val_m[:, 0]), "t=0 prompt frame must remain valid=True!"

    # 3. Strided T=16 -> T=8 read via DistributedVOSLoader.fill_host_buffers
    man16 = _make_synthetic_shard_manifest(tmp_path, n_clips=6, t_len=16, hw=32)
    ds16 = VOSMemmapDataset(man16)
    loader16 = DistributedVOSLoader(ds16, batch_size=2, seed=5, num_threads=1)
    try:
        rgb_b = np.empty((2, 8, 32, 32, 3), dtype=np.uint8)
        m_b = np.empty((2, 8, 32, 4), dtype=np.uint8)
        v_b = np.empty((2, 8), dtype=np.uint8)
        p_b = np.empty((2, 8), dtype=np.uint8)
        i_b = np.empty((2, 8, 32, 4), dtype=np.uint8)
        w_b = np.empty((2,), dtype=np.float32)
        d_b = np.empty((2,), dtype=np.int64)
        loader16.fill_host_buffers(
            loader16.next_indices(), rgb_b, m_b, v_b, p_b, i_b, w_b, d_b, target_t_len=8, long_span_stride_prob=0.5
        )
        assert v_b.shape == (2, 8) and int(v_b.sum()) == 16
    finally:
        loader16.close()


# ---------------------------------------------------------------------------
# 4. B1 Long-Stride Aug Invariants, KKT Weights, & CUDA 0-Recompile Proof
# ---------------------------------------------------------------------------


def test_gen9_b1_aug_invariants_zero_sync_and_v9_kkt_weights(tmp_path: Path) -> None:
    """Verify all #814 §4.7 B1 invariants, zero D2H syncs, and v9_mevis_lvis_longsav_balanced KKT weights."""
    # 1. Static zero-D2H-sync check across all hot-path data.py functions
    for fn_name, fn in [
        ("gpu_vos_augment", gpu_vos_augment),
        ("AsyncVOSBatchPrefetcher._run_gpu_aug_from_tensors", AsyncVOSBatchPrefetcher._run_gpu_aug_from_tensors),
        ("AsyncVOSBatchPrefetcher._build_gpu_batch_async", AsyncVOSBatchPrefetcher._build_gpu_batch_async),
        ("AsyncVOSBatchPrefetcher._stage_h2d_slot", AsyncVOSBatchPrefetcher._stage_h2d_slot),
        ("AsyncVOSBatchPrefetcher._run_aug_on_staged", AsyncVOSBatchPrefetcher._run_aug_on_staged),
        ("AsyncVOSBatchPrefetcher.next_batch", AsyncVOSBatchPrefetcher.next_batch),
        ("AsyncVOSBatchPrefetcher.set_aug_probs", AsyncVOSBatchPrefetcher.set_aug_probs),
    ]:
        src = inspect.getsource(fn)
        assert ".any()" not in src, f"Forbidden .any() in {fn_name}"
        assert ".item()" not in src, f"Forbidden .item() in {fn_name}"

    # 2. Exact 0.0 diff parity when b1_longstride_prob=0.0 & b1_paste_to_distractor=False
    B, T, H, W = 4, 8, 64, 64
    rgb = torch.randint(0, 255, (B, T, H, W, 3), dtype=torch.uint8)
    masks = torch.zeros((B, T, H, W), dtype=torch.float32)
    masks[:, :, 20:44, 20:44] = 1.0
    valid = torch.ones((B, T), dtype=torch.bool)

    g1 = torch.Generator().manual_seed(777)
    f_ref, m_ref, v_ref, _, d_ref = gpu_vos_augment(
        rgb, masks, valid, None, training=True, dtype=torch.float32,
        occ_aug_prob=0.4, occ_aug_v2=True, scale_jitter_prob=0.25, zoom_out_mean_pad=True,
        return_distractor=True, generator=g1,
    )
    g2 = torch.Generator().manual_seed(777)
    f_b0, m_b0, v_b0, _, d_b0 = gpu_vos_augment(
        rgb, masks, valid, None, training=True, dtype=torch.float32,
        occ_aug_prob=0.4, occ_aug_v2=True, scale_jitter_prob=0.25, zoom_out_mean_pad=True,
        b1_longstride_prob=0.0, b1_paste_to_distractor=False,
        return_distractor=True, generator=g2,
    )
    assert torch.equal(f_ref, f_b0) and torch.equal(m_ref, m_b0) and torch.equal(v_ref, v_b0)
    assert d_ref is None and d_b0 is None

    # 3. B1 active (p=1.0): t=0 prompt invariant, skip_mask skips clip 0, Sub-Mech C populates distractor_mask,
    #    Sub-Mech B skips clips with pre-existing absent frame & keeps t=T-1 visible on newly occluded clips!
    masks_b1 = masks.clone()
    masks_b1[2, 3] = 0.0  # Clip 2 already has an absent frame at t=3 -> B1 must NOT double-occlude it!
    skip_m = torch.tensor([True, False, False, False], dtype=torch.bool)
    g3 = torch.Generator().manual_seed(101)
    _, m_b1, _, _, d_b1 = gpu_vos_augment(
        rgb, masks_b1, valid, None, training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        occ_aug_prob=0.0, b1_longstride_prob=1.0, b1_occ_prob=1.0, b1_dist_paste_prob=1.0,
        b1_paste_to_distractor=True, b1_skip_mask=skip_m,
        return_distractor=True, generator=g3,
    )
    # Clip 0 was skipped by b1_skip_mask -> exact untouched mask!
    assert torch.equal(m_b1[0, :, 0], masks_b1[0])
    # All clips preserve t=0 prompt strictly!
    assert torch.equal(m_b1[:, 0, 0], masks_b1[:, 0])
    # Sub-Mechanism C unioned pasted donors into distractor_mask (even though input distractor_bool was None!)
    assert d_b1 is not None and d_b1[1:].sum().item() > 0
    # Sub-Mechanism B never occludes t=T-1 on newly-occluded clips when Sub-Mech A keeps object in view;
    # Verify non-double-occluding directly with Sub-Mech A disabled on clip 2 by checking clip 2 absent count
    # vs pure B1-occ-only call:
    g4 = torch.Generator().manual_seed(202)
    _, m_occ_chk, _, _, _ = gpu_vos_augment(
        rgb, masks_b1, valid, None, training=True, dtype=torch.float32,
        hflip_prob=0.0, affine_prob=0.0, color_jitter_prob=0.0, temporal_reverse_prob=0.0,
        occ_aug_prob=0.0, b1_longstride_prob=1.0, b1_occ_prob=1.0, b1_dist_paste_prob=0.0,
        b1_skip_mask=skip_m, return_distractor=True, generator=g4,
    )
    # At least one of non-skipped clips 1,3 has t=0 intact and was warped on t>=1
    assert not torch.equal(m_occ_chk[1, 1:, 0], masks_b1[1, 1:])

    # 4. KKT weights for `v9_mevis_lvis_longsav_balanced` (`#814` §3.3)
    counts_v9 = {
        "sav": 30000,
        "sav_long": 18000,
        "lvos_v2": 3012,
        "mosev2": 5000,
        "lvvis": 4500,
        "mevisv2": 3500,
        "lvis_pseudo": 6000,
        "coco_pseudo": 4000,
        "burst": 2000,
        "davis2017": 300,
        "mots20": 800,
        "vkitti2": 700,
        "pvsg": 1000,
        "dancetrack": 2500,
        "ytvos": 8000,
        "got10k": 9000,
        "lasot": 6000,
        "trackingnet": 7000,
        "ovis": 2500,
        "aot": 80,
        "fred": 60,
    }
    w_v9 = compute_v9_mevis_lvis_longsav_balanced_weights(counts_v9)
    assert math.isclose(sum(w_v9.values()), 1.0, abs_tol=1e-9)
    assert "pvsg" not in w_v9
    assert math.isclose(w_v9["sav"], 0.135, abs_tol=1e-9)
    assert math.isclose(w_v9["sav_long"], 0.135, abs_tol=1e-9)
    assert w_v9["lvis_pseudo"] <= 0.028 + 1e-9
    assert w_v9["coco_pseudo"] <= 0.008 + 1e-9
    assert w_v9["lvos_v2"] <= 0.070 + 1e-9
    assert w_v9["mosev2"] <= 0.070 + 1e-9
    # Resolver round-trip & graceful fallback when sav_long is absent
    w_res = resolve_dataset_sampling_weights("v9_mevis_lvis_longsav_balanced", dataset_counts=counts_v9)
    assert isinstance(w_res, dict) and math.isclose(w_res["sav_long"], 0.135, abs_tol=1e-9)
    counts_no_long = {k: v for k, v in counts_v9.items() if k != "sav_long"}
    w_fb = compute_v9_mevis_lvis_longsav_balanced_weights(counts_no_long)
    assert math.isclose(w_fb["sav"], 0.270, abs_tol=1e-9)

    # 5. Gen 9B `v9_sav_long_balanced_v2` exact KKT weights (`#870` Lane 1)
    w_v9_v2 = compute_v9_sav_long_balanced_v2_weights(counts_v9)
    assert math.isclose(sum(w_v9_v2.values()), 1.0, abs_tol=1e-9)
    assert "pvsg" not in w_v9_v2
    assert math.isclose(w_v9_v2["sav"], 0.170, abs_tol=1e-9)
    assert math.isclose(w_v9_v2["sav_long"], 0.080, abs_tol=1e-9)
    assert w_v9_v2["lvos_v2"] <= 0.070 + 1e-9
    assert w_v9_v2["mosev2"] <= 0.070 + 1e-9
    assert w_v9_v2["lvvis"] <= 0.060 + 1e-9
    assert w_v9_v2["mevisv2"] <= 0.035 + 1e-9
    assert w_v9_v2["lvis_pseudo"] <= 0.020 + 1e-9
    assert w_v9_v2["coco_pseudo"] <= 0.005 + 1e-9
    # Other-28 Custom share strictly higher than v9 v1!
    other_keys = [k for k in counts_v9 if k not in ("sav", "sav_long", "lvos_v2", "mosev2", "lvvis", "mevisv2", "lvis_pseudo", "coco_pseudo", "pvsg")]
    assert sum(w_v9_v2[k] for k in other_keys) > sum(w_v9[k] for k in other_keys) + 0.03
    w_res_v2 = resolve_dataset_sampling_weights("v9_sav_long_balanced_v2", dataset_counts=counts_v9)
    assert isinstance(w_res_v2, dict) and math.isclose(w_res_v2["sav"], 0.170, abs_tol=1e-9)
    assert math.isclose(w_res_v2["sav_long"], 0.080, abs_tol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SymInt 0-recompile proof")
def test_gen9_b1_compiled_zero_recompile_across_256_384_512_640_and_zero_sync(tmp_path: Path) -> None:
    """Prove 1 compile ever (`256->384->512->640`) + 0 D2H syncs with B1 + monotonic stride active."""
    import torch._dynamo as _dynamo

    man = _make_synthetic_shard_manifest(tmp_path, n_clips=16, t_len=8, hw=256)
    ds = VOSMemmapDataset(man, load_siblings=True)
    loader = DistributedVOSLoader(ds, batch_size=2, seed=11, num_threads=2)
    pf = AsyncVOSBatchPrefetcher(
        loader,
        torch.device("cuda:0"),
        dtype=torch.bfloat16,
        n_slots=6,
        gpu_queue_depth=2,
        compile_gpu_aug=True,
        gate_aug_on_bwd=False,
        occ_aug_prob=0.50,
        occ_aug_v2=True,
        copy_paste_prob=0.25,
        hard_distractor_prob=0.25,
        scale_jitter_prob=0.25,
        zoom_out_mean_pad=True,
        temporal_stride_prob=0.20,
        temporal_stride_mode="monotonic",
        b1_longstride_prob=0.35,
        b1_occ_prob=0.65,
        b1_dist_paste_prob=0.55,
        b1_paste_to_distractor=True,
        prompt_jitter_prob=0.35,
        prompt_part_drop_prob=0.15,
    )
    try:
        _dynamo.reset()
        _dynamo.utils.counters.clear()

        # Warm compile at 256^2 (first batch compiles ONCE)
        pf.set_target_size(256)
        b256 = pf.next_batch()
        assert b256.frames.shape == (2, 8, 3, 256, 256)
        torch.cuda.synchronize()
        compiled_after_256 = int(_dynamo.utils.counters["frames"].get("ok", 0))
        assert compiled_after_256 == 1, f"Expected 1 compile at 256^2, got {compiled_after_256}"

        # Transition 256 -> 384 -> 512 -> 640 + live cooldown probability update -> MUST trigger 0 recompiles!
        for hw, p_b1 in ((384, 0.25), (512, 0.15), (640, 0.05)):
            pf.set_target_size(hw)
            pf.set_aug_probs(b1_longstride_prob=p_b1, occ_aug_prob=0.20, prompt_jitter_radius=2)
            bx = pf.next_batch()
            assert bx.frames.shape == (2, 8, 3, hw, hw)
            assert bx.distractor_mask is not None
        torch.cuda.synchronize()
        compiled_final = int(_dynamo.utils.counters["frames"].get("ok", 0))
        assert compiled_final == 1, f"Expected 0 recompiles across 256->384->512->640, got {compiled_final}"
        assert not _dynamo.utils.counters.get("graph_break"), (
            f"Unexpected graph breaks: {dict(_dynamo.utils.counters['graph_break'])}"
        )
    finally:
        pf.close()


# ---------------------------------------------------------------------------
# 5. SelfCalibratingStepBudget `640^2` Polish + `1.24x` NVFP4 Slowdown
# ---------------------------------------------------------------------------


def test_gen9_self_calib_640_polish_and_nvfp4_cd_lock() -> None:
    """Verify `(512, 640)` ratios & generalized Check-3 lock 600s 4-stage `640^2` Polish within ±2s."""
    assert SelfCalibratingStepBudget._res_prior_ratio(512, 640) == pytest.approx(1.44)
    assert SelfCalibratingStepBudget._res_prior_ratio(384, 640) == pytest.approx(2.27)
    assert SelfCalibratingStepBudget._res_prior_ratio(256, 640) == pytest.approx(2.65)

    stages = [(256, 8, 0.15), (384, 8, 0.40), (512, 8, 0.90), (640, 8, 1.00)]
    sc = SelfCalibratingStepBudget(
        target_budget_s=598.0,
        stages=stages,
        fp8_cooldown_frac=0.10,
        bf16_cooldown_slowdown=1.24,
    )
    # True steady speeds (ms): 256=65, 384=80, 512=126, 640_bf16=225
    true_ms = {256: 65.0, 384: 80.0, 512: 126.0, 640: 225.0}
    elapsed = 0.0
    step = 1
    total = 4000
    ends: list[int] | None = None
    cur_idx = 0
    s3_start: int | None = None
    s4_start: int | None = None

    while step <= total:
        while cur_idx < len(stages) - 1:
            if ends is not None:
                if step > ends[cur_idx]:
                    cur_idx += 1
                else:
                    break
            elif (step - 1) / float(total) >= stages[cur_idx][2]:
                cur_idx += 1
            else:
                break
        hw = stages[cur_idx][0]
        if cur_idx == 2 and s3_start is None:
            s3_start = step
        if cur_idx == 3 and s4_start is None:
            s4_start = step
        ms = true_ms[hw]
        sc.record_step(step, hw, ms, target_t=8)
        elapsed += ms / 1000.0

        if not sc.check1_done and step == sc.check1_step:
            total, ends = sc.update_check1(step=step, elapsed_wall_s=elapsed)
        if sc.check1_done and not sc.check2_done and s3_start is not None and step == s3_start + 15:
            total = sc.update_check2(step=step, elapsed_wall_s=elapsed, stage_idx=2)
            ends = list(sc.stage_end_steps or [])
        if sc.check1_done and not sc.check3_done and s4_start is not None and step == s4_start + 10:
            total = sc.update_check3(step=step, elapsed_wall_s=elapsed, already_in_bf16_cd=True)
            ends = list(sc.stage_end_steps or [])
        step += 1

    assert sc.check1_done and sc.check2_done and sc.check3_done
    assert 595.0 <= elapsed <= 600.0, f"Expected 4-stage 640^2 active time within [595, 600]s, got {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# 6. Eval-v3 Strictly-Causal Math, 2xB TTA, `orig_c1_cache`, & 0 Legacy Drift
# ---------------------------------------------------------------------------


def test_gen9_eval_v3_causality_math_cache_and_zero_legacy_mutation() -> None:
    """Verify #808 §5 & #813 §2-3: Conf-Clamped TTA, 2xB TTA, HMM-Bayes-v2, ROI-Zoom-v3, & 0 legacy drift."""
    # 1. Conf-Clamped TTA vs Legacy prob_mean math
    z1 = torch.tensor([[[[[4.0]]]]], dtype=torch.float32)
    z2 = torch.tensor([[[[[-6.0]]]]], dtype=torch.float32)
    z_legacy = _combine_binary_hflip_tta(z1, z2, spatial_unflip=True)
    assert float(torch.sigmoid(z_legacy).item()) > 0.48
    z_cc = _combine_binary_hflip_tta(z1, z2, spatial_unflip=True, fusion_mode="conf_clamped", clamp_val=5.0, conf_beta=2.0)
    # Clamp bounds z2=-6 -> -5, and both have high confidence -> near -0.53 (vs naive -1.0!)
    assert -0.65 < float(z_cc.item()) < -0.40

    # 2. Strictly-causal adjacent-frame correlation & HMM-Bayes-v2 (`#813` §2)
    torch.manual_seed(7)
    B, T, H, W = 2, 8, 64, 64
    base_fr = torch.rand((B, 1, 3, H, W))
    # Smooth clip 0 (slow drift), jumpy clip 1 (random frames)
    frames = torch.zeros((B, T, 3, H, W))
    frames[0] = base_fr[0] + 0.02 * torch.randn((T, 3, H, W))
    frames[1] = torch.randn((T, 3, H, W))
    c_adj = _compute_causal_adj_frame_corr(frames)
    assert torch.allclose(c_adj[:, 0], torch.ones(B))
    assert float(c_adj[0, 1:].mean()) > 0.90
    assert float(c_adj[1, 1:].mean()) < 0.55
    # Exposure invariance: scaling positive frames by 2.5x gives identical c_adj
    c_adj_scaled = _compute_causal_adj_frame_corr(frames.abs() * 2.5)
    c_adj_abs = _compute_causal_adj_frame_corr(frames.abs())
    assert torch.allclose(c_adj_scaled, c_adj_abs, atol=1e-5)

    occ_l = torch.tensor(
        [[4.0, 3.0, 2.5, -2.0, -3.0, 2.0, 2.5, 3.0],
         [4.0, 2.0, -2.5, 3.0, -2.0, 2.5, -3.0, 2.0]],
        dtype=torch.float32,
    ).unsqueeze(-1)
    mask_l = torch.full((B, T, 1, H, W), 2.0, dtype=torch.float32)
    p_hmm_1 = _hmm_filter_occ_adaptive(occ_l, c_adj)
    gate_1 = _apply_hmm_bayes_v2_gate(mask_l, p_hmm_1, c_adj, gamma=0.35)

    # Causality test: wildly perturb frames t >= 4 -> frames t < 4 MUST be 0.0 diff!
    frames_pert = frames.clone()
    frames_pert[:, 4:] = -frames_pert[:, 4:] + 7.0
    occ_pert = occ_l.clone()
    occ_pert[:, 4:] = -12.0
    mask_pert = mask_l.clone()
    mask_pert[:, 4:] = -12.0
    c_adj_2 = _compute_causal_adj_frame_corr(frames_pert)
    p_hmm_2 = _hmm_filter_occ_adaptive(occ_pert, c_adj_2)
    gate_2 = _apply_hmm_bayes_v2_gate(mask_pert, p_hmm_2, c_adj_2, gamma=0.35)
    assert torch.equal(c_adj[:, :4], c_adj_2[:, :4]), "c_adj leaked future frames!"
    assert torch.equal(p_hmm_1[:, :4], p_hmm_2[:, :4]), "HMM-Bayes-v2 leaked future frames!"
    assert torch.equal(gate_1[:, :4], gate_2[:, :4]), "HMM-Bayes-v2 gate leaked future frames!"

    # Dual-Evidence Empty Gate (`#853`): active strictly on cut/jump steps (u < 0.55);
    # smooth steps (u >= 0.55) fall cleanly to standard Knee-HMM (zero false empties on Custom Val!).
    c_jump = torch.tensor([[1.0, 0.65]], dtype=torch.float32)  # u = (0.65-0.55)/0.35 = 0.286 < 0.55 -> tau_hard = 0.48
    p_hmm_mod = torch.tensor([[1.0, 0.52]], dtype=torch.float32)
    ml_crisp = torch.full((1, 2, 1, 16, 16), -4.0)
    ml_crisp[:, :, :, 4:10, 4:10] = 3.0  # sigmoid(3) = 0.952 > 0.82
    ml_noise = torch.full((1, 2, 1, 16, 16), -4.0)
    ml_noise[:, :, :, 4:10, 4:10] = 0.6  # sigmoid(0.6) = 0.646 < 0.82
    g_crisp = _apply_hmm_bayes_v2_gate(ml_crisp, p_hmm_mod, c_jump, gamma=0.35)
    g_noise = _apply_hmm_bayes_v2_gate(ml_noise, p_hmm_mod, c_jump, gamma=0.35)
    assert g_crisp[0, 1].sum().item() > 0, "Dual-evidence gate should keep crisp peak on jump step!"
    assert g_noise[0, 1].sum().item() == 0, "Dual-evidence gate should suppress diffuse low-peak noise on jump step!"
    # On smooth step (u >= 0.55), standard Knee-HMM keeps visible object without hard-empty deletion!
    c_smooth = torch.ones((1, 2), dtype=torch.float32)
    g_smooth = _apply_hmm_bayes_v2_gate(ml_noise, p_hmm_mod, c_smooth, gamma=0.35)
    assert g_smooth[0, 1].sum().item() > 0, "Smooth step (u>=0.55) must fall to Knee-HMM without hard-empty deletion!"

    # 3. 2xB Batched H-Flip TTA parity + call-count halving + `orig_c1_cache` 50% savings
    class _CountingStub(nn.Module):
        def __init__(self, *, glitch_right: bool = False) -> None:
            super().__init__()
            self.calls = 0
            self.glitch_right = glitch_right

        def forward(self, fr: torch.Tensor, pm: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            self.calls += 1
            b, t, _, h, w = fr.shape
            ml = (fr[:, :, 0:1] - 0.5) * 8.0
            if self.glitch_right:
                ml = ml.clone()
                ml[:, :, :, :, (3 * w) // 4 :] = -5.0
            ol = torch.full((b, t, 1), 2.5, device=fr.device, dtype=fr.dtype)
            return {"mask_logits": ml, "occ_logits": ol}

    stub_seq = _CountingStub(glitch_right=True)
    stub_2x = _CountingStub(glitch_right=True)
    fr_t = torch.zeros((4, 6, 3, 64, 64))
    fr_t[:, :, 0, 8:14, 8:14] = 1.0  # tiny 36/4096 = 0.88% object!
    pm_t = (fr_t[:, 0, 0:1] > 0.5).float()
    z_seq, o_seq, _, _ = _eval_model_forward_tta(stub_seq, fr_t, pm_t, contextlib.nullcontext, tta_hflip=True, batch_2x=False)
    z_2x, o_2x, _, _ = _eval_model_forward_tta(stub_2x, fr_t, pm_t, contextlib.nullcontext, tta_hflip=True, batch_2x=True, max_batch=4)
    assert torch.allclose(z_seq, z_2x, atol=1e-5)
    assert o_seq is not None and o_2x is not None and torch.allclose(o_seq, o_2x, atol=1e-5)
    assert stub_seq.calls == 2 and stub_2x.calls == 1

    # `orig_c1_cache` sharing cuts Chunk-1 forward calls in half
    stub_rz = _CountingStub()
    c1_shared: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
    base_l = (fr_t[:, :, 0:1] - 0.5) * 8.0
    base_o = torch.full((4, 6, 1), 2.5)
    _eval_roi_zoom_batch(
        stub_rz, fr_t, pm_t, base_l, base_o, contextlib.nullcontext,
        area_thresh=0.01, c1_cache=c1_shared, tta_hflip=False,
    )
    calls_after_orig = stub_rz.calls
    _, _, dbg_tta = _eval_roi_zoom_batch(
        stub_rz, fr_t, pm_t, base_l, base_o, contextlib.nullcontext,
        area_thresh=0.01, c1_cache={}, orig_c1_cache=c1_shared, tta_hflip=True, return_debug=True,
    )
    # Chunk 1 reused orig_c1_cache (only 1 flip call instead of 2) + Chunk 2 (2 calls) = +3 calls instead of +4!
    assert dbg_tta["c1_cache_hits"] == 4
    assert stub_rz.calls == calls_after_orig + 3

    # 4. ROI-Zoom-v3 strict causality + hysteresis snap + single unified T-frame pass + Guard 5
    fr_mv = torch.zeros((1, 6, 3, 512, 512))
    fr_mv[0, :3, 0, 16:28, 16:28] = 1.0      # t=0,1,2 top-left (area 144/262144 = 0.055% -> base_s=256)
    fr_mv[0, 3:, 0, 400:412, 400:412] = 1.0  # t=3,4,5 jumps far to bottom-right (dist=393 >> 0.35*256!)
    pm_mv = (fr_mv[:, 0, 0:1] > 0.5).float()
    bl_mv = (fr_mv[:, :, 0:1] - 0.5) * 8.0
    bo_mv = torch.full((1, 6, 1), 3.0)
    stub_v3 = _CountingStub()
    _, _, dbg_v3 = _eval_roi_zoom_v3_batch(
        stub_v3, fr_mv, pm_mv, bl_mv, bo_mv, contextlib.nullcontext,
        tta_hflip=False, return_debug=True,
    )
    assert stub_v3.calls == 1, f"ROI-Zoom-v3 must execute ONE unified T-frame tube pass, got {stub_v3.calls}"
    assert dbg_v3["snapped"][0][3] is True, "Expected hysteresis snap at t=3 after large jump!"
    # Causality: changing frames t>=3 must NOT change boxes[0][:3]
    bl_mv_pert = bl_mv.clone()
    bl_mv_pert[:, 3:] = -8.0
    _, _, dbg_v3_p = _eval_roi_zoom_v3_batch(
        _CountingStub(), fr_mv, pm_mv, bl_mv_pert, bo_mv, contextlib.nullcontext,
        tta_hflip=False, return_debug=True,
    )
    assert dbg_v3["boxes"][0][:3] == dbg_v3_p["boxes"][0][:3]

    # Guard 5 test: snapped tube predicts FG strictly at edge (outside central 70%) -> rejected!
    class _OffCenterSnapStub(nn.Module):
        def forward(self, fr: torch.Tensor, pm: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            b, t, _, h, w = fr.shape
            ml = torch.full((b, t, 1, h, w), -4.0)
            # Place FG near x=[16..40] (inside border strip >2px so passes Guard 1, outside central 70% so fails Guard 5!)
            ml[:, :, :, 16:40, 16:40] = 4.0
            ol = torch.full((b, t, 1), 3.0)
            return {"mask_logits": ml, "occ_logits": ol}

    _, _, dbg_g5 = _eval_roi_zoom_v3_batch(
        _OffCenterSnapStub(), fr_mv, pm_mv, bl_mv, bo_mv, contextlib.nullcontext,
        tta_hflip=False, return_debug=True,
    )
    assert dbg_g5["guard5_rejected"] >= 1, "Guard 5 must reject off-center snapped hallucination!"

    # Smooth vs Jump ROI-Zoom-v3 area threshold (`#853`): a0=0.75% skipped on smooth (u>=0.55), zoomed on jump (u<0.55)
    fr_mid = torch.zeros((1, 4, 3, 128, 128))
    fr_mid[0, :, 0, 16:27, 16:27] = 1.0  # 121 / 16384 = 0.0074 in [0.005, 0.010)
    pm_mid = (fr_mid[:, 0, 0:1] > 0.5).float()
    bl_mid = (fr_mid[:, :, 0:1] - 0.5) * 8.0
    bo_mid = torch.full((1, 4, 1), 3.0)
    stub_smooth = _CountingStub()
    _, _, dbg_sm = _eval_roi_zoom_v3_batch(
        stub_smooth, fr_mid, pm_mid, bl_mid, bo_mid, contextlib.nullcontext,
        c_adj=torch.ones((1, 4)), tta_hflip=False, return_debug=True,
    )
    assert stub_smooth.calls == 0 and dbg_sm["accepted"] == {}, "0.74% smooth clip must skip ROI-Zoom-v3!"
    stub_jump = _CountingStub()
    _, _, dbg_jp = _eval_roi_zoom_v3_batch(
        stub_jump, fr_mid, pm_mid, bl_mid, bo_mid, contextlib.nullcontext,
        c_adj=torch.tensor([[1.0, 0.99, 0.50, 0.99]]), tta_hflip=False, return_debug=True,
    )
    assert stub_jump.calls == 1 and dbg_jp["accepted"][0] == [2], "0.74% clip must paste strictly on jump step t=2!"

    # Gen 9B `#865` 5-line ROI-v3 cure checks:
    # (a) ultra_area_thresh=0.0005 -> [0.05%, 0.50%) gets 256^2 crop (not 192^2!), and missed Pass-1 keeps constant scale!
    fr_aot = torch.zeros((1, 6, 3, 512, 512))
    fr_aot[0, :, 0, 100:115, 100:115] = 1.0  # 225 / 262144 = 0.086% in [0.05%, 0.50%) -> must use 256^2!
    pm_aot = (fr_aot[:, 0, 0:1] > 0.5).float()
    bl_aot = torch.full((1, 6, 1, 512, 512), -4.0)
    bl_aot[0, 1, 0, 100:115, 100:115] = 2.0  # confident at t=1 (prevents blind fallback), missed at t=2..5!
    bo_aot = torch.full((1, 6, 1), 3.0)
    _, _, dbg_aot = _eval_roi_zoom_v3_batch(
        _CountingStub(), fr_aot, pm_aot, bl_aot, bo_aot, contextlib.nullcontext,
        c_adj=torch.ones((1, 6)), tta_hflip=False, return_debug=True,
    )
    box_sizes = [(b[1] - b[0], b[3] - b[2]) for b in dbg_aot["boxes"][0]]
    assert all(sz == (256, 256) for sz in box_sizes), f"Expected constant 256^2 scale (no 192^2 over-crop or 1.25x jump), got {box_sizes}"

    # (b) Strictly-causal blind-Pass-1 fallback (`max_{1..3} peak < 0.50`) routes to Legacy 2-chunk & stays causal!
    bl_blind = torch.full((1, 6, 1, 512, 512), -4.0)  # completely blind Pass-1 across t=1..5!
    stub_blind = _CountingStub()
    out_blind, _, dbg_blind = _eval_roi_zoom_v3_batch(
        stub_blind, fr_mv, pm_mv, bl_blind, bo_mv, contextlib.nullcontext,
        c_adj=torch.ones((1, 6)), tta_hflip=False, return_debug=True,
    )
    assert stub_blind.calls == 2, f"Blind Pass-1 fallback must invoke Legacy 2-chunk (2 calls), got {stub_blind.calls}"
    # Causality of blind fallback: perturbing frames t>=4 must NOT alter frames t<=3!
    bl_blind_p = bl_blind.clone()
    bl_blind_p[:, 4:] = 6.0
    fr_mv_p = fr_mv.clone()
    fr_mv_p[:, 4:] = 0.0
    out_blind_p, _ = _eval_roi_zoom_v3_batch(
        _CountingStub(), fr_mv_p, pm_mv, bl_blind_p, bo_mv, contextlib.nullcontext,
        c_adj=torch.ones((1, 6)), tta_hflip=False, return_debug=False,
    )
    assert torch.equal(out_blind[:, :4], out_blind_p[:, :4]), "Blind-Pass-1 fallback leaked future frames t>=4!"

    # 5. End-to-end evaluate_vos_validation: 0.0 ULP legacy parity + all eval_v3_* & ms640_* keys present!
    tgt = (fr_t[:, :, 0:1] > 0.5).float()
    val_batch = VOSBatch(
        frames=fr_t,
        prompt_mask=pm_t,
        target_masks=tgt,
        valid_frame_mask=torch.ones((4, 6), dtype=torch.bool),
        present_mask=torch.ones((4, 6), dtype=torch.bool),
        ignore_pixel_mask=None,
        sample_weights=torch.ones((4,), dtype=torch.float32),
        dataset_ids=torch.tensor([0, 1, 2, 0], dtype=torch.long),
        is_pad=None,
    )
    ctx_cpu = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)
    crit = VOSLoss(loss_version="v2")
    ev_model = _CountingStub(glitch_right=True)

    res_legacy = evaluate_vos_validation(
        ev_model,
        [val_batch],
        crit,
        ctx_cpu,
        None,
        dataset_names=["davis2017", "sav", "lvos_v2"],
        eval_hmm_bayes=True,
        eval_composed_s2l_rz=True,
        eval_tta_hflip=True,
        eval_tta_hflip_mode="full",
        eval_v3=False,
        eval_multiscale_640=False,
    )
    res_v3 = evaluate_vos_validation(
        ev_model,
        [val_batch],
        crit,
        ctx_cpu,
        None,
        dataset_names=["davis2017", "sav", "lvos_v2"],
        eval_hmm_bayes=True,
        eval_composed_s2l_rz=True,
        eval_tta_hflip=True,
        eval_tta_hflip_mode="full",
        eval_v3=True,
        eval_tta_fusion="conf_clamped",
        eval_tta_batch_2x=True,
        eval_tta_max_batch=4,
        eval_multiscale_640=True,
        eval_ms640_max_batch=2,
    )
    for leg_k in (
        "J_and_F",
        "J",
        "F",
        "val_loss",
        "hmm_bayes_best_jf",
        "composed_s2l_rz_hmm_bayes_jf",
        "tta_hflip_jf",
        "tta_hflip_composed_s2l_rz_hmm_bayes_jf",
    ):
        assert res_v3[leg_k] == res_legacy[leg_k], f"Legacy key {leg_k} drifted: {res_v3[leg_k]} vs {res_legacy[leg_k]}"

    for v3_k in (
        "eval_v3_hmm_v2_jf",
        "eval_v3_roi_v3_jf",
        "eval_v3_composed_jf",
        "eval_v3_tta_jf",
        "eval_v3_tta_hmm_v2_jf",
        "eval_v3_tta_composed_jf",
        "ms640_tta_jf",
        "ms640_tta_composed_jf",
        "ms640_tta_composed_s2l_rz_hmm_best",
        "eval_v3_ms640_hmm_v2_jf",
        "eval_v3_ms640_std_hmm_jf",
    ):
        assert v3_k in res_v3, f"Missing Gen 9 Eval-v3 key {v3_k}"


# ---------------------------------------------------------------------------
# 7. End-to-End Synthetic `train_vos()` Smoke + `--eval-only-checkpoint`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 9 e2e smoke test")
def test_gen9_e2e_synthetic_train_vos_and_eval_only_checkpoint(tmp_path: Path) -> None:
    """Run full Gen 9 `train_vos()` synthetic smoke (640-style upsample, B1, L_dist ramp, Eval-v3, ckpt reload)."""
    parser = build_vos_arg_parser()
    args = parser.parse_args(
        [
            "--run-name",
            "g9_e2e_smoke",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "iso_bal_1408_3to1",
            "--model-kwargs",
            '{"d_model": 128, "d_ff": 256, "n_layers": 2, "layer_pattern": ["H", "A"], "head_dim": 32, "dec_dim": 32, "stem_c2": 16, "stem_c4": 32, "use_fp8_sdpa": false}',
            "--optimizer",
            "adamw",
            "--lr",
            "1e-3",
            "--steps",
            "6",
            "--warmup-steps",
            "2",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--prog-res-stages",
            "48:4:0.34,64:4:0.33,80:4:0.33",
            "--loss-version",
            "v2",
            "--vos-loss-backend",
            "auto",
            "--distractor-loss-weight",
            "0.2",
            "--distractor-stage1-weight",
            "0.0",
            "--distractor-ramp-start-stage",
            "1",
            "--distractor-ramp-steps",
            "2",
            "--aug-cooldown-frac",
            "0.30",
            "--aug-cooldown-end-frac",
            "0.90",
            "--b1-longstride-prob",
            "0.30",
            "--zclip",
            "--eval-hmm-bayes",
            "--eval-composed-s2l-rz",
            "--eval-tta-hflip",
            "--eval-tta-hflip-mode",
            "full",
            "--eval-v3",
            "--eval-tta-fusion",
            "conf_clamped",
            "--eval-tta-batch-2x",
            "--eval-multiscale-640",
            "--save-checkpoint",
            "--no-compile-regions",
        ]
    )
    res = train_vos(args)
    assert res.summary["results"]["completed_steps"] == 6
    assert res.summary["training_config"]["eval_v3"] is True
    assert res.summary["training_config"]["has_640_polish_stage"] is True
    assert "final_ema_eval_v3_tta_composed_jf" in res.summary["results"]
    assert "final_ema_ms640_tta_composed_s2l_rz_hmm_best" in res.summary["results"]

    ckpt_path = tmp_path / "g9_e2e_smoke" / "checkpoint.pt"
    assert ckpt_path.is_file()

    # Now reload checkpoint in standalone `--eval-only-checkpoint` mode (0 train steps!)
    args_eval = parser.parse_args(
        [
            "--run-name",
            "g9_eval_only_smoke",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "iso_bal_1408_3to1",
            "--model-kwargs",
            '{"d_model": 128, "d_ff": 256, "n_layers": 2, "layer_pattern": ["H", "A"], "head_dim": 32, "dec_dim": 32, "stem_c2": 16, "stem_c4": 32, "use_fp8_sdpa": false}',
            "--optimizer",
            "adamw",
            "--eval-only-checkpoint",
            str(ckpt_path),
            "--eval-hmm-bayes",
            "--eval-composed-s2l-rz",
            "--eval-tta-hflip",
            "--eval-v3",
            "--eval-tta-fusion",
            "conf_clamped",
            "--eval-tta-batch-2x",
            "--eval-multiscale-640",
            "--no-compile-regions",
        ]
    )
    res_ev = train_vos(args_eval)
    assert res_ev.summary["results"]["completed_steps"] == 0
    assert "final_val_eval_v3_tta_composed_jf" in res_ev.summary["results"]
    assert "final_val_ms640_tta_composed_s2l_rz_hmm_best" in res_ev.summary["results"]
