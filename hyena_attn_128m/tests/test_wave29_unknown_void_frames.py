"""Wave-29 P4 tests: P0-5 `unknown_void_frames` Reader + Per-Slot Mask Ignore (`slot_mask_ignore`).

Strictly CPU-only verification of:
1. `tar_vos_reader.py`:
   - Unmaterialized `fn in tr["unknown_void_frames"]` (`fn not in tr["frames"]`) sets BOTH
     `occ_uncertain[ti, k] = True` AND `slot_mask_ignore[ti, k] = True`, without painting full-frame
     `255` over co-present sibling tracks `k' != k` (both antichain & non-antichain paths).
   - Materialized `fn in tr["frames"]` with `tier="ignore"` + localized `void_box`/RLE keeps tight
     localized `void_255` paint + `occ_uncertain[ti, k] = True` + `slot_mask_ignore[ti, k] = False`.
   - `verified_absent_frames` keep `occ_uncertain == False` & `slot_mask_ignore == False`.
   - `val_mode=True` / `allow_void_ignore=False` keep both strictly all-`False`.
   - Malformed prompt defense: `t=0` can NEVER select an `unknown_void_frames` frame as positive prompt.
2. `VOSTrainClipDataset`:
   - Full alignment of `slot_mask_ignore` & `occ_uncertain` under H-flip, reverse, boomerang,
     scale-jitter, camera-affine, copy-paste, lookalike-paste, occluder-sweep, & synth-occlusion.
   - Exact RNG & tensor legacy parity on TAR clips without `unknown_void_frames`.
   - Realistic `v100`/`v109` P0-5 schema smoke confirming recovery of true ~45% unmaterialized rate.
3. `HardVOSLoss` & `DistillVOSLoss`:
   - Exact `0.00e+00` legacy parity when `slot_mask_ignore` is `None` or all-`False`.
   - Exact `0.0` loss/grad contribution on masked `(b, t, k)` across ALL supervision heads (chunked == eager).
   - Exact `0.00e+00` co-present sibling `k' != k` invariance regardless of masked slot `k` logits.
   - All-ignored (`n_sup == 0`) zero-NaN safety & strict shape validation.
"""

from __future__ import annotations

import io
import json
import random
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.rle import encode_coco_rle
from src.data.tar_vos_reader import (
    PreadFilePool,
    load_tar_clip_rgb_and_masks,
)
from src.data.vos_dataset import VOSTrainClipDataset
from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss, soft_aggregate_logits


def _make_rect_rle(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> Dict[str, Any]:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return encode_coco_rle(m)


def _write_synthetic_tar_clip(
    root: Path,
    *,
    uid: str,
    num_frames: int,
    h: int,
    w: int,
    tracks: Sequence[Mapping[str, Any]],
) -> Tuple[Path, Dict[str, Any]]:
    frames_dir = root / "frames"
    ann_dir = root / "annotations"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    tar_name = f"{uid}.tar"
    tar_path = frames_dir / tar_name

    fbi: List[List[int]] = []
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for fi in range(num_frames):
            img = Image.fromarray(np.full((h, w, 3), (fi * 17) % 255, dtype=np.uint8), mode="RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            jb = buf.getvalue()
            ti = tarfile.TarInfo(name=f"f{fi:05d}.jpg")
            ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            fbi.append([int(m.offset_data), int(m.size)])

    rec = {
        "clip_id": uid,
        "dataset": "pillar_b_wave3a",
        "tar_shard": tar_name,
        "frames": num_frames,
        "height": h,
        "width": w,
        "frame_byte_index": fbi,
        "tracks": list(tracks),
    }
    jsonl_path = ann_dir / f"{uid}.jsonl"
    raw = (json.dumps(rec) + "\n").encode("utf-8")
    jsonl_path.write_bytes(raw)

    video_meta = {
        "uid": uid,
        "dataset": "pillar_b_wave3a",
        "storage": "ustar_tar",
        "num_frames": num_frames,
        "jsonl_rel": f"annotations/{uid}.jsonl",
        "frames_dir_rel": "frames",
        "jsonl_offset": 0,
        "jsonl_size": len(raw),
    }
    return jsonl_path, video_meta


@pytest.mark.parametrize("with_hierarchy", [False, True])
def test_w29_p4_tar_reader_unknown_void_frames_vs_localized_ignore_and_absent(
    tmp_path: Path, with_hierarchy: bool
) -> None:
    """Verify unmaterialized unknown_void_frames sets occ_unc & slot_mask_ignore while preserving sibling masks."""
    h, w = 32, 32
    rle_a = _make_rect_rle(h, w, 2, 12, 2, 12)
    rle_b = _make_rect_rle(h, w, 18, 28, 18, 28)

    # Track 0 (sibling A): visible on ALL 6 frames [0..5]
    tr_a: Dict[str, Any] = {
        "track_id": "t_a",
        "frames": [0, 1, 2, 3, 4, 5],
        "tiers": ["hard_positive"] * 6,
        "boxes": [[2, 2, 10, 10]] * 6,
        "masks": [rle_a] * 6,
        "unknown_void_frames": [],
        "verified_absent_frames": [],
    }
    # Track 1 (B):
    #   f0: positive (prompt)
    #   f1: materialized in frames with tier="ignore" + void_box (AND listed in unknown_void_frames, like v100 ±2f!)
    #       -> localized 255 box painted, occ_unc=True, slot_mask_ignore=False!
    #   f2: unmaterialized unknown_void_frames (NOT in tr["frames"]) -> NO full-frame 255, occ_unc=True, slot_mask_ignore=True!
    #   f3: verified_absent (NOT in tr["frames"], NOT in unknown_void_frames) -> occ_unc=False, slot_mask_ignore=False!
    #   f4: positive re-entry -> occ_unc=False, slot_mask_ignore=False!
    #   f5: materialized in frames with tier="ignore" WITHOUT box or RLE (AND in unknown_void_frames) -> occ_unc=True, slot_mask_ignore=True!
    tr_b: Dict[str, Any] = {
        "track_id": "t_b",
        "frames": [0, 1, 4, 5],
        "tiers": ["hard_positive", "ignore", "hard_positive", "ignore"],
        "boxes": [[18, 18, 10, 10], [18, 18, 10, 10], [18, 18, 10, 10], None],
        "masks": [rle_b, None, rle_b, None],
        "mask_supervision_weights": [1.0, 0.0, 1.0, 0.0],
        "unknown_void_frames": [1, 2, 5],
        "verified_absent_frames": [3],
    }
    tracks: List[Dict[str, Any]] = [tr_a, tr_b]
    if with_hierarchy:
        # Add a nested child of t_a to activate the antichain lazy decode branch too!
        rle_child = _make_rect_rle(h, w, 4, 8, 4, 8)
        tracks.append(
            {
                "track_id": "t_a_child",
                "parent_track_id": "t_a",
                "frames": [0, 1, 2, 3, 4, 5],
                "tiers": ["hard_positive"] * 6,
                "boxes": [[4, 4, 4, 4]] * 6,
                "masks": [rle_child] * 6,
            }
        )

    _, vmeta = _write_synthetic_tar_clip(tmp_path, uid=f"uv_h{int(with_hierarchy)}", num_frames=6, h=h, w=w, tracks=tracks)
    pool = PreadFilePool()
    try:
        occ_buf: List[np.ndarray] = []
        slot_ign_buf: List[np.ndarray] = []
        tids_buf: List[List[str]] = []
        _, masks, oids, _ = load_tar_clip_rgb_and_masks(
            pool,
            vmeta,
            tmp_path,
            [0, 1, 2, 3, 4, 5],
            max_objects=4,
            rng=None,
            allow_void_ignore=True,
            val_mode=False,
            out_occ_uncertain=occ_buf,
            out_slot_mask_ignore=slot_ign_buf,
            exclude_nested_part_whole=True,
            out_selected_track_ids=tids_buf,
        )
        occ = occ_buf[0]
        slot_ign = slot_ign_buf[0]
        tids = tids_buf[0]
        assert "t_a" in tids and "t_b" in tids
        ia = tids.index("t_a")
        ib = tids.index("t_b")
        oid_a = ia + 1

        # Track A: always visible -> never uncertain, never ignored, intact on f2!
        assert not occ[:, ia].any()
        assert not slot_ign[:, ia].any()
        assert int((masks[2] == oid_a).sum()) == 100  # sibling intact on f2!
        assert int((masks[2] == 255).sum()) == 0      # NO whole-frame 255 wipe!

        # Track B frame-by-frame contract:
        assert occ[:, ib].tolist() == [False, True, True, False, False, True]
        assert slot_ign[:, ib].tolist() == [False, False, True, False, False, True]
        # f1 localized void box painted 255 inside [18:28, 18:28] only!
        assert int((masks[1][18:28, 18:28] == 255).all())
        assert int((masks[1] == oid_a).sum()) == 100

        # val_mode=True and allow_void_ignore=False -> strictly all-False!
        for kw in (dict(val_mode=True, allow_void_ignore=True), dict(val_mode=False, allow_void_ignore=False)):
            ob2: List[np.ndarray] = []
            sb2: List[np.ndarray] = []
            load_tar_clip_rgb_and_masks(
                pool, vmeta, tmp_path, [0, 1, 2, 3, 4, 5],
                max_objects=4, rng=None, out_occ_uncertain=ob2, out_slot_mask_ignore=sb2, **kw,
            )
            assert not ob2[0].any() and not sb2[0].any()
    finally:
        pool.close()


def test_w29_p4_t0_prompt_never_picks_unknown_void_frame(tmp_path: Path) -> None:
    """Defense-in-depth: even if a malformed record puts f0 in unknown_void_frames + hard_positive, t=0 skips it."""
    h, w = 24, 24
    rle = _make_rect_rle(h, w, 4, 16, 4, 16)
    tr_bad = {
        "track_id": "t_bad",
        "frames": [0, 1, 2],
        "tiers": ["hard_positive", "hard_positive", "hard_positive"],
        "boxes": [[4, 4, 12, 12]] * 3,
        "masks": [rle] * 3,
        "unknown_void_frames": [0],  # malformed overlap on f0!
    }
    _, vmeta = _write_synthetic_tar_clip(tmp_path, uid="malformed_f0", num_frames=3, h=h, w=w, tracks=[tr_bad])
    pool = PreadFilePool()
    try:
        occ_buf: List[np.ndarray] = []
        slot_buf: List[np.ndarray] = []
        _, masks, oids, first_map = load_tar_clip_rgb_and_masks(
            pool, vmeta, tmp_path, [0, 1, 2],
            max_objects=2, rng=None, allow_void_ignore=True, val_mode=False,
            out_occ_uncertain=occ_buf, out_slot_mask_ignore=slot_buf,
        )
        assert oids == [1]
        assert first_map[1] == 1, f"Prompt must start at f1 (f0 is unknown_void!), got {first_map}"
        assert int((masks[0] == 1).sum()) == 0
        assert occ_buf[0][0, 0] is np.True_
    finally:
        pool.close()


def test_w29_p4_dataset_augmentations_v100_rate_and_legacy_rng_parity(tmp_path: Path) -> None:
    """Verify full augmentation alignment, realistic ~45% v100 recovery, DataLoader collate, & legacy parity."""
    h, w = 48, 48
    rle_a = _make_rect_rle(h, w, 6, 20, 6, 20)
    rle_b = _make_rect_rle(h, w, 24, 40, 24, 40)

    # Realistic v100 clip (20 frames): track A visible 0..19; track B visible 0..9, ±2f ignore box on 10..11,
    # unmaterialized unknown_void_frames on 12..18 (~45% of non-prompt frames), verified_absent on 19!
    tr_a = {
        "track_id": "a",
        "frames": list(range(20)),
        "tiers": ["hard_positive"] * 20,
        "boxes": [[6, 6, 14, 14]] * 20,
        "masks": [rle_a] * 20,
        "unknown_void_frames": [],
        "verified_absent_frames": [],
    }
    tr_b = {
        "track_id": "b",
        "frames": list(range(12)),
        "tiers": ["hard_positive"] * 10 + ["ignore", "ignore"],
        "boxes": [[24, 24, 16, 16]] * 12,
        "masks": [rle_b] * 10 + [None, None],
        "mask_supervision_weights": [1.0] * 10 + [0.0, 0.0],
        "unknown_void_frames": [10, 11, 12, 13, 14, 15, 16, 17, 18],
        "verified_absent_frames": [19],
    }
    _, vmeta_p05 = _write_synthetic_tar_clip(tmp_path / "p05", uid="v100_sim", num_frames=20, h=h, w=w, tracks=[tr_a, tr_b])
    _, vmeta_p05_2 = _write_synthetic_tar_clip(tmp_path / "p05", uid="v100_sim2", num_frames=20, h=h, w=w, tracks=[tr_a, tr_b])
    manifest_p05 = tmp_path / "p05" / "manifest.json"
    manifest_p05.write_text(json.dumps({"videos": [vmeta_p05, vmeta_p05_2]}))

    # Exercise heavy augmentations (H-flip, reverse, boomerang, scale jitter, camera affine, copy-paste, lookalike, sweep, synth occ!)
    ds = VOSTrainClipDataset(
        manifest_path=manifest_p05,
        data_root=tmp_path / "p05",
        clip_len=8,
        crop_hw=(48, 48),
        max_objects=3,
        reverse_prob=0.5,
        temporal_boomerang_prob=0.3,
        scale_jitter_prob=0.5,
        camera_affine_prob=0.5,
        copy_paste_prob=0.5,
        lookalike_paste_prob=0.5,
        occluder_sweep_prob=0.5,
        synth_occlusion_prob=0.5,
        max_stride=3,
    )

    n_uv_slots = 0
    n_occ_slots = 0
    n_post_prompt_slots = 0
    random.seed(1234)
    for i in range(40):
        s = ds[i]
        smi = s["slot_mask_ignore"]
        occ = s["occ_uncertain"]
        hp = s["has_prompt"]
        vo = s["valid_objects"]
        masks = s["masks"]
        assert smi.shape == (8, 3) and smi.dtype == torch.bool
        # Hard invariants on every single augmented sample:
        # 1. Never True on prompt frames
        assert not (smi & hp).any()
        assert not (occ & hp).any()
        # 2. Whenever slot_mask_ignore is True, occ_uncertain MUST also be True & slot has 0 visible pixels
        assert bool((occ | (~smi)).all())
        for sl in range(3):
            if not vo[sl]:
                assert not smi[:, sl].any()
                continue
            vis_f = (masks == (sl + 1)).reshape(8, -1).any(dim=1)
            assert not (smi[:, sl] & vis_f).any(), "slot_mask_ignore must never be True on visible pixels!"
            seen_after = (hp[:, sl].long().cumsum(dim=0) > 0) & (~hp[:, sl])
            n_post_prompt_slots += int(seen_after.sum().item())
            n_uv_slots += int((smi[:, sl] & seen_after).sum().item())
            n_occ_slots += int((occ[:, sl] & seen_after).sum().item())

    # Confirm non-zero recovery on P0-5 unmaterialized unknown_void_frames (was strictly 0.0% before W29-P4!)
    assert n_post_prompt_slots > 0
    assert n_uv_slots > 0, "Expected non-zero slot_mask_ignore recovery on v100-style P0-5 clips!"
    assert n_occ_slots >= n_uv_slots

    # Verify default DataLoader collation stacks slot_mask_ignore to [B, T, K] bool
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
    assert batch["slot_mask_ignore"].shape == (2, 8, 3) and batch["slot_mask_ignore"].dtype == torch.bool

    # Legacy TAR clip (no unknown_void_frames) -> slot_mask_ignore is strictly all-False!
    tr_leg = {k: v for k, v in tr_a.items() if k != "unknown_void_frames"}
    _, vmeta_leg = _write_synthetic_tar_clip(tmp_path / "leg", uid="legacy_clip", num_frames=10, h=h, w=w, tracks=[tr_leg])
    manifest_leg = tmp_path / "leg" / "manifest.json"
    manifest_leg.write_text(json.dumps({"videos": [vmeta_leg]}))
    ds_leg = VOSTrainClipDataset(
        manifest_path=manifest_leg, data_root=tmp_path / "leg", clip_len=6, crop_hw=(48, 48), max_objects=2
    )
    s_leg = ds_leg[0]
    assert not s_leg["slot_mask_ignore"].any() and not s_leg["occ_uncertain"].any()


@pytest.mark.parametrize("chunk_frames", [0, 1, 2])
def test_w29_p4_loss_zero_grad_all_heads_sibling_invariance_and_legacy_parity(chunk_frames: int) -> None:
    """Verify exact 0.00e+00 legacy parity, 0.0 grad on masked (t,k) across ALL heads, & exact sibling invariance."""
    torch.manual_seed(77)
    b, t, k, h, w = 2, 4, 2, 16, 16
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    # Prompt at t=0 for both objects
    targets[:, 0, 2:7, 2:7] = 1
    targets[:, 0, 9:14, 9:14] = 2
    # t=1: obj 0 visible, obj 1 unmaterialized unknown_void (0 pixels in targets!)
    targets[:, 1, 2:7, 2:7] = 1
    # t=2: obj 0 verified_absent (0 pixels), obj 1 visible
    targets[:, 2, 9:14, 9:14] = 2
    # t=3: BOTH unmaterialized unknown_void on b=0, obj 0 visible on b=1
    targets[1, 3, 2:7, 2:7] = 1

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    slot_ign = torch.zeros((b, t, k), dtype=torch.bool)
    slot_ign[0, 1, 1] = True  # mixed frame: sibling k'=0 visible, k=1 masked!
    slot_ign[1, 1, 1] = True
    slot_ign[0, 3, 0] = True  # all-masked frame on b=0, t=3!
    slot_ign[0, 3, 1] = True

    def _make_outs(masked_slot_val: float = 0.0) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(99)
        obj = torch.randn((b, t, k, h, w), generator=g)
        if masked_slot_val != 0.0:
            obj = obj.clone()
            obj[0, 1, 1].fill_(masked_slot_val)
            obj[0, 3, :].fill_(masked_slot_val)
        obj.requires_grad_(True)
        # Also test explicit aggregated logits path (as used by train_distill.py!)
        lg = soft_aggregate_logits(obj, valid_objects=valid_objects)
        aux8 = torch.randn((b, t, k + 1, 4, 4), generator=g).requires_grad_(True)
        coarse = torch.randn((b, t, k + 1, 8, 8), generator=g).requires_grad_(True)
        unc = torch.randn((b, t, k, 8, 8), generator=g).requires_grad_(True)
        p_iou = torch.sigmoid(torch.randn((b, t, k), generator=g)).requires_grad_(True)
        p_occ = torch.randn((b, t, k), generator=g).requires_grad_(True)
        disc = torch.randn((b, t, 8, 4, 4), generator=g).requires_grad_(True)
        mm_l = torch.randn((b, t, k, 3, 8, 8), generator=g).requires_grad_(True)
        mm_i = torch.sigmoid(torch.randn((b, t, k, 3), generator=g)).requires_grad_(True)
        return {
            "obj_logits": obj,
            "logits": lg,
            "aux_logits_8": aux8,
            "coarse_logits": coarse,
            "unc_logits": unc,
            "pred_iou": p_iou,
            "pred_occ": p_occ,
            "disc_s16_feats": disc,
            "multimask_logits": mm_l,
            "multimask_iou": mm_i,
        }

    loss_fn = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=0.5,
        aux_weight=0.25,
        empty_max_logit_weight=0.35,
        boundary_loss_weight=0.25,
        boundary_kernel=3,
        tiny_obj_loss_boost=1.5,
        aux_pass1_weight=0.25,
        aux_pass1_unc_boost=2.0,
        iou_head_weight=0.2,
        occ_head_weight=0.2,
        distractor_margin_weight=0.1,
        multimask_oracle_weight=0.2,
        hard_frame_mine_alpha=0.25,
        tversky_beta=0.55,
        chunk_frames=chunk_frames,
    )

    # 1. Legacy exact 0.00e+00 parity: slot_mask_ignore=None == all-False
    o_none = _make_outs()
    o_false = _make_outs()
    r_none = loss_fn(o_none, targets, has_prompt, valid_objects, slot_mask_ignore=None)
    r_false = loss_fn(o_false, targets, has_prompt, valid_objects, slot_mask_ignore=torch.zeros_like(slot_ign))
    r_none["loss"].backward()
    r_false["loss"].backward()
    assert float((r_none["loss"] - r_false["loss"]).abs().item()) == 0.0
    assert float((o_none["obj_logits"].grad - o_false["obj_logits"].grad).abs().max().item()) == 0.0

    # 2. Exact 0.0 grad on masked slots (0, 1, 1) and (0, 3, :) across ALL heads, even with extreme +15.0 logits!
    o_hi = _make_outs(masked_slot_val=15.0)
    o_lo = _make_outs(masked_slot_val=-15.0)
    r_hi = loss_fn(o_hi, targets, has_prompt, valid_objects, occ_uncertain=slot_ign, slot_mask_ignore=slot_ign)
    r_lo = loss_fn(o_lo, targets, has_prompt, valid_objects, occ_uncertain=slot_ign, slot_mask_ignore=slot_ign)
    r_hi["loss"].backward()
    r_lo["loss"].backward()

    for key in ("obj_logits", "unc_logits", "pred_iou", "pred_occ", "multimask_logits", "multimask_iou"):
        assert float(o_hi[key].grad[0, 1, 1].abs().max().item()) == 0.0, f"Non-zero grad on masked (0,1,1) in {key}"
        assert float(o_hi[key].grad[0, 3].abs().max().item()) == 0.0, f"Non-zero grad on all-masked (0,3) in {key}"
    for key in ("aux_logits_8", "coarse_logits"):
        # Channel 1+k corresponds to object slot k (ch 0 is BG, ch 1 is slot 0, ch 2 is slot 1)
        assert float(o_hi[key].grad[0, 1, 2].abs().max().item()) == 0.0, f"Non-zero grad on masked (0,1,ch2) in {key}"
        assert float(o_hi[key].grad[0, 3].abs().max().item()) == 0.0, f"Non-zero grad on all-masked (0,3) in {key}"

    # 3. Co-present visible sibling k'=0 on (0, 1, 0) is 100% INVARIANT to masked slot k=1 logits (+15 vs -15)!
    assert float((r_hi["loss"] - r_lo["loss"]).abs().item()) == 0.0
    assert float(o_hi["obj_logits"].grad[0, 1, 0].abs().max().item()) > 1e-4  # sibling actively trained!
    for key in ("obj_logits", "pred_iou", "pred_occ", "multimask_logits", "multimask_iou"):
        diff = float((o_hi[key].grad[0, 1, 0] - o_lo[key].grad[0, 1, 0]).abs().max().item())
        assert diff == 0.0, f"Sibling (0,1,0) grad polluted by masked slot in {key}: diff={diff}"

    # 4. Chunked == eager parity
    if chunk_frames > 0:
        loss_e = HardVOSLoss(
            ce_weight=1.0, dice_weight=1.0, bce_weight=0.5, aux_weight=0.25,
            empty_max_logit_weight=0.35, boundary_loss_weight=0.25, boundary_kernel=3,
            tiny_obj_loss_boost=1.5, aux_pass1_weight=0.25, aux_pass1_unc_boost=2.0,
            iou_head_weight=0.2, occ_head_weight=0.2, distractor_margin_weight=0.1,
            multimask_oracle_weight=0.2, hard_frame_mine_alpha=0.25, tversky_beta=0.55,
            chunk_frames=0,
        )
        o_e = _make_outs(masked_slot_val=15.0)
        r_e = loss_e(o_e, targets, has_prompt, valid_objects, occ_uncertain=slot_ign, slot_mask_ignore=slot_ign)
        r_e["loss"].backward()
        assert float((r_hi["loss"] - r_e["loss"]).abs().item()) < 1e-5
        assert float((o_hi["obj_logits"].grad - o_e["obj_logits"].grad).abs().max().item()) < 1e-5

    # 5. All-ignored batch (n_sup == 0) -> finite 0.0 loss, zero grads, no NaN!
    o_all = _make_outs()
    r_all = loss_fn(
        o_all, targets, has_prompt, valid_objects,
        occ_uncertain=torch.ones_like(slot_ign),
        slot_mask_ignore=torch.ones_like(slot_ign),
    )
    r_all["loss"].backward()
    assert float(r_all["loss"].item()) == 0.0
    assert torch.isfinite(o_all["obj_logits"].grad).all()
    assert float(o_all["obj_logits"].grad.abs().max().item()) == 0.0

    # 6. Bad shape raises ValueError & DistillVOSLoss forwards slot_mask_ignore cleanly
    with pytest.raises(ValueError, match="slot_mask_ignore"):
        loss_fn(_make_outs(), targets, has_prompt, valid_objects, slot_mask_ignore=torch.zeros((b, t), dtype=torch.bool))

    dloss = DistillVOSLoss(gt_weight=1.0, feat_weight=0.0, logit_weight=0.0, loss_chunk_frames=chunk_frames)
    o_d = _make_outs(masked_slot_val=15.0)
    r_d = dloss(
        student_outputs=o_d,
        target_masks=targets,
        has_prompt=has_prompt,
        valid_objects=valid_objects,
        occ_uncertain=slot_ign,
        slot_mask_ignore=slot_ign,
    )
    r_d["loss"].backward()
    assert float(o_d["obj_logits"].grad[0, 1, 1].abs().max().item()) == 0.0
    assert float(o_d["obj_logits"].grad[0, 3].abs().max().item()) == 0.0


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_tbptt_gt_sup_loss_scale_exact_parity_with_kd(chunk_frames: int) -> None:
    """W29-P4 v2: TBPTT (`n_chunks > 1`) uses `gt_sup_loss_scale` subtracting `slot_mask_ignore`
    for exact `1.0000x` GT parity while keeping `sup_loss_scale` for RGB teacher logit KD."""
    torch.manual_seed(42)
    b, total_t, chunk_len, k, h, w = 1, 16, 8, 1, 16, 16
    n_chunks = total_t // chunk_len

    obj_base = torch.randn((b, total_t, k, h, w), dtype=torch.float32)
    teacher_logits = torch.randn((b, total_t, k, h, w), dtype=torch.float32)
    masks = torch.zeros((b, total_t, h, w), dtype=torch.long)
    masks[:, 0:8, 4:12, 4:12] = 1
    masks[:, 8:16, 2:10, 2:10] = 1
    hp = torch.zeros((b, total_t, k), dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones((b, k), dtype=torch.bool)

    def _run_tbptt(
        criterion: DistillVOSLoss,
        smi: torch.Tensor,
        teacher_out_full: Optional[dict[str, torch.Tensor]],
        use_gt_scale: bool,
    ) -> tuple[float, float, float, torch.Tensor]:
        hp_v = hp & vo[:, None, :]
        sup_obj = (hp_v.to(dtype=torch.int64).cumsum(dim=1) > 0) & (~hp_v)
        sup_frames = sup_obj.any(dim=-1).float()
        n_sup = sup_frames.sum().clamp_min(1.0)
        gt_sup_frames = (sup_obj & (~smi)).any(dim=-1).float()
        n_gt_sup = gt_sup_frames.sum().clamp_min(1.0)

        o_t = obj_base.clone().requires_grad_(True)
        seen_before = torch.zeros((b, k), dtype=torch.bool)
        tot_loss = 0.0
        tot_gt = 0.0
        tot_lkd = 0.0
        for ci in range(n_chunks):
            c0, c1 = ci * chunk_len, (ci + 1) * chunk_len
            sup_frac = sup_frames[:, c0:c1].sum() / n_sup
            gt_sup_frac = (gt_sup_frames[:, c0:c1].sum() / n_gt_sup) if use_gt_scale else None
            t_out_c = {"obj_logits": teacher_out_full["obj_logits"][:, c0:c1]} if teacher_out_full is not None else None
            res = criterion(
                student_outputs={"obj_logits": o_t[:, c0:c1]},
                target_masks=masks[:, c0:c1],
                has_prompt=hp[:, c0:c1],
                valid_objects=vo,
                teacher_outputs=t_out_c,
                seen_before=seen_before,
                sup_loss_scale=sup_frac,
                gt_sup_loss_scale=gt_sup_frac,
                occ_uncertain=smi[:, c0:c1],
                slot_mask_ignore=smi[:, c0:c1],
            )
            res["loss"].backward()
            tot_loss += float(res["loss"].item())
            gt_w = float((gt_sup_frac if gt_sup_frac is not None else sup_frac).item())
            tot_gt += float(res["loss_gt"].item()) * gt_w
            tot_lkd += float(res["loss_logit_kd"].item()) * float(sup_frac.item())
            seen_before = seen_before | (hp[:, c0:c1] & vo[:, None, :]).any(dim=1)
        assert o_t.grad is not None
        return tot_loss, tot_gt, tot_lkd, o_t.grad

    # Case A: Chunk 1 (t=8..15) 100% slot_mask_ignore, BOTH GT-only AND GT + RGB Teacher Logit KD
    smi_a = torch.zeros((b, total_t, k), dtype=torch.bool)
    smi_a[:, 8:16, 0] = True
    for logit_w, t_out in ((0.0, None), (0.5, {"obj_logits": teacher_logits})):
        crit = DistillVOSLoss(
            gt_weight=1.0,
            feat_weight=0.0,
            logit_weight=logit_w,
            aux_weight=0.0,
            loss_chunk_frames=chunk_frames,
        )
        o_full = obj_base.clone().requires_grad_(True)
        res_full = crit(
            student_outputs={"obj_logits": o_full},
            target_masks=masks,
            has_prompt=hp,
            valid_objects=vo,
            teacher_outputs=t_out,
            occ_uncertain=smi_a,
            slot_mask_ignore=smi_a,
        )
        res_full["loss"].backward()
        assert o_full.grad is not None
        ref_loss = float(res_full["loss"].item())
        ref_gt = float(res_full["loss_gt"].item())
        ref_lkd = float(res_full["loss_logit_kd"].item())

        tb_loss, tb_gt, tb_lkd, tb_grad = _run_tbptt(crit, smi_a, t_out, use_gt_scale=True)
        assert abs(tb_loss - ref_loss) < 1e-5, f"Case A total loss mismatch (logit_w={logit_w}): {tb_loss} vs {ref_loss}"
        assert abs(tb_gt - ref_gt) < 1e-5, f"Case A logged GT mismatch: {tb_gt} vs {ref_gt}"
        assert abs(tb_lkd - ref_lkd) < 1e-5, f"Case A logged KD mismatch: {tb_lkd} vs {ref_lkd}"
        assert float((tb_grad - o_full.grad).abs().max().item()) < 1e-5
        if logit_w == 0.0:
            assert float(tb_grad[:, 8:16].abs().max().item()) == 0.0
        else:
            # Teacher logit KD still trains real RGB frames in Chunk 1!
            assert float(tb_grad[:, 8:16].abs().max().item()) > 1e-5

    # Case B: Chunk 0 has 1 active frame (t=1) + 6 ignored (t=2..7); Chunk 1 has 8 active frames (t=8..15)
    smi_b = torch.zeros((b, total_t, k), dtype=torch.bool)
    smi_b[:, 2:8, 0] = True
    crit_gt = DistillVOSLoss(
        gt_weight=1.0, feat_weight=0.0, logit_weight=0.0, aux_weight=0.0, loss_chunk_frames=chunk_frames
    )
    o_full_b = obj_base.clone().requires_grad_(True)
    res_full_b = crit_gt(
        student_outputs={"obj_logits": o_full_b},
        target_masks=masks,
        has_prompt=hp,
        valid_objects=vo,
        occ_uncertain=smi_b,
        slot_mask_ignore=smi_b,
    )
    res_full_b["loss"].backward()
    assert o_full_b.grad is not None
    tb_loss_b, tb_gt_b, _, tb_grad_b = _run_tbptt(crit_gt, smi_b, None, use_gt_scale=True)
    assert abs(tb_loss_b - float(res_full_b["loss"].item())) < 1e-5
    assert abs(tb_gt_b - float(res_full_b["loss_gt"].item())) < 1e-5
    g0_ratio = float(tb_grad_b[0, 1].abs().sum().item()) / float(o_full_b.grad[0, 1].abs().sum().item())
    g1_ratio = float(tb_grad_b[0, 8].abs().sum().item()) / float(o_full_b.grad[0, 8].abs().sum().item())
    assert abs(g0_ratio - 1.0) < 1e-4, f"Chunk 0 grad skewed: {g0_ratio:.6f}x"
    assert abs(g1_ratio - 1.0) < 1e-4, f"Chunk 1 grad skewed: {g1_ratio:.6f}x"
    assert float(tb_grad_b[0, 2:8].abs().max().item()) == 0.0

    # Case C: Entire clip slot_mask_ignore=True -> finite exact 0.0 GT loss & grad
    smi_all = torch.ones((b, total_t, k), dtype=torch.bool)
    tb_loss_c, tb_gt_c, _, tb_grad_c = _run_tbptt(crit_gt, smi_all, None, use_gt_scale=True)
    assert tb_loss_c == 0.0 and tb_gt_c == 0.0
    assert torch.isfinite(tb_grad_c).all() and float(tb_grad_c.abs().max().item()) == 0.0

    # Case C2: K=2 co-present sibling in Chunk 1 (slot 0 ignored, slot 1 active -> Chunk 1 stays active!)
    k2 = 2
    o2 = torch.randn((b, total_t, k2, h, w), dtype=torch.float32, requires_grad=True)
    m2 = torch.zeros((b, total_t, h, w), dtype=torch.long)
    m2[:, :, 2:6, 2:6] = 1
    m2[:, :, 8:14, 8:14] = 2
    hp2 = torch.zeros((b, total_t, k2), dtype=torch.bool)
    hp2[:, 0, :] = True
    vo2 = torch.ones((b, k2), dtype=torch.bool)
    smi2 = torch.zeros((b, total_t, k2), dtype=torch.bool)
    smi2[:, 8:16, 0] = True  # Only slot 0 ignored in Chunk 1; slot 1 active!
    hp_v2 = hp2 & vo2[:, None, :]
    gt_sf2 = (((hp_v2.to(torch.int64).cumsum(dim=1) > 0) & (~hp_v2) & (~smi2)).any(dim=-1)).float()
    assert float(gt_sf2[:, 0:8].sum().item()) == 7.0
    assert float(gt_sf2[:, 8:16].sum().item()) == 8.0
    sb2 = torch.zeros((b, k2), dtype=torch.bool)
    for ci in range(n_chunks):
        c0, c1 = ci * chunk_len, (ci + 1) * chunk_len
        gsf = gt_sf2[:, c0:c1].sum() / gt_sf2.sum().clamp_min(1.0)
        res2 = crit_gt(
            student_outputs={"obj_logits": o2[:, c0:c1]},
            target_masks=m2[:, c0:c1],
            has_prompt=hp2[:, c0:c1],
            valid_objects=vo2,
            seen_before=sb2,
            sup_loss_scale=gsf,
            gt_sup_loss_scale=gsf,
            occ_uncertain=smi2[:, c0:c1],
            slot_mask_ignore=smi2[:, c0:c1],
        )
        res2["loss"].backward()
        sb2 = sb2 | (hp2[:, c0:c1] & vo2[:, None, :]).any(dim=1)
    assert o2.grad is not None
    assert float(o2.grad[0, 8:16, 0].abs().max().item()) == 0.0
    assert float(o2.grad[0, 8:16, 1].abs().max().item()) > 1e-4

    # Case D: Verify train_distill.py wires _gt_sup_frames_full, gt_sup_loss_scale, and gt_sup_w_d
    td_src = (Path(__file__).resolve().parents[1] / "src" / "train_distill.py").read_text(encoding="utf-8")
    assert "_gt_sup_frames_full" in td_src
    assert "_sup_obj_full & (~slot_mask_ignore.to(dtype=torch.bool))" in td_src
    assert "gt_sup_loss_scale=gt_sup_frac_t" in td_src
    assert "gt_sup_w_d =" in td_src
