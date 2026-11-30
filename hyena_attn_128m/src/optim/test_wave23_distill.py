"""Wave-23 CPU tests: standalone streaming evaluator parity + extended metrics + periodic full eval / teacher-none."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.models.base_vos import BaseDistillVOS
from src.optim.eval_utils import evaluate_manifest_distill
from src.optim.streaming_vos_adapters import (
    DistillManifestVideoSource,
    DistillVOSStreamingAdapter,
    prompt_to_input,
    resolve_infer_hw,
)
from src.optim.streaming_vos_eval import (
    HFlipTTAStreamingModel,
    MetricFns,
    NativeVideo,
    aggregate_extended_metrics,
    compute_extended_object_metrics,
    decode_frame_output,
    default_metric_fns,
    evaluate_streaming_videos,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TinyStreamingVOS(BaseDistillVOS):
    """Stateful toy streaming VOS model: logits = conv(frame) + 4*prompt + 2*memory, with a moving bias."""

    supports_streaming = True
    arch_name = "tiny_streaming_test"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=g) * 0.5)
            self.proj.bias.fill_(-0.3)
        self.bg = nn.Parameter(torch.tensor(0.25))

    def init_streaming_state(self, batch_size, num_objects, height, width, device, dtype):
        return {"mem": torch.zeros((batch_size, num_objects, height, width), device=device, dtype=dtype),
                "t": 0}

    def streaming_step(self, frame, prompt_mask, has_prompt, state, valid_objects=None, mem_update_stride=1):
        b, _, h, w = frame.shape
        k = prompt_mask.shape[1]
        feat = self.proj(frame)  # [B, 1, H, W]
        ramp = torch.linspace(-1.0, 1.0, w, device=frame.device).view(1, 1, 1, w) * (0.1 * (state["t"] % 3))
        obj = feat.expand(b, k, h, w) + 4.0 * (prompt_mask * 2.0 - 1.0) * has_prompt[:, :, None, None].to(frame.dtype)
        obj = obj + 2.0 * (state["mem"] * 2.0 - 1.0) + ramp
        logits = torch.cat([self.bg.view(1, 1, 1, 1).expand(b, 1, h, w), obj], dim=1)
        mem = torch.sigmoid(obj).detach()
        return logits, obj, {"mem": mem.to(state["mem"].dtype), "t": state["t"] + 1}


def _make_manifest(root: Path, dataset: str = "mose", tag: str = "w23", hw=(120, 200), n_frames: int = 9) -> Path:
    h, w = hw
    videos = []
    rng = np.random.default_rng(7)
    for vi in range(2):
        uid = f"{tag}_{vi}"
        (root / "JPEGImages" / uid).mkdir(parents=True, exist_ok=True)
        (root / "Annotations" / uid).mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for fi in range(n_frames):
            rgb = (rng.random((h, w, 3)) * 60 + 40).astype(np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            dx = 4 * fi
            present = []
            if not (3 <= fi <= 4):  # object 1 disappears at frames 3-4, reappears at 5
                msk[20:60, 20 + dx : 60 + dx] = 1
                rgb[20:60, 20 + dx : 60 + dx] = (220, 50, 50)
                present.append(1)
            if fi >= 1:  # object 2 enters mid-video
                msk[70:100, 120 - dx : 150 - dx] = 2
                rgb[70:100, 120 - dx : 150 - dx] = (40, 200, 60)
                present.append(2)
            if vi == 1 and fi == 0:
                msk[0:2, 0:2] = 255  # a tiny void patch
            img_rel = f"JPEGImages/{uid}/{fi:05d}.png"
            msk_rel = f"Annotations/{uid}/{fi:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(msk, mode="L").save(root / msk_rel)
            frames_meta.append({"image_rel": img_rel, "mask_rel": msk_rel, "frame_id": fi, "present_objects": present})
        videos.append({"uid": f"{dataset}/{uid}", "dataset": dataset, "video_id": uid, "height": h, "width": w,
                       "num_frames": n_frames, "object_ids": [1, 2], "object_first_frame_idx": {"1": 0, "2": 1},
                       "frames": frames_meta})
    man = root / f"manifest_{tag}.json"
    man.write_text(json.dumps({"schema_version": "edge_vos_v1", "split": "val", "data_root": str(root),
                               "videos": videos}), encoding="utf-8")
    return man


@pytest.mark.parametrize("dataset", ["mose", "davis17"])
def test_streaming_evaluator_bit_exact_parity_vs_eval_utils(tmp_path: Path, dataset: str) -> None:
    man = _make_manifest(tmp_path / "data", dataset=dataset)
    model = _TinyStreamingVOS().eval()
    ref = evaluate_manifest_distill(
        model=model, manifest_path=man, data_root=tmp_path / "data", device=torch.device("cpu"),
        amp_dtype=None, max_short_side=64, max_long_side=96, window_size=4,
    )
    adapter = DistillVOSStreamingAdapter(model, torch.device("cpu"), amp_dtype=None, max_short_side=64, max_long_side=96)
    src = DistillManifestVideoSource(man, tmp_path / "data")
    out = evaluate_streaming_videos(adapter, src, name=dataset)
    rs, ss = ref["summary"], out["summary"]
    for key in ("J_mean", "F_mean", "JF_mean", "J_recall", "F_recall", "J_decay", "F_decay", "flicker_abs_err", "num_objects"):
        assert rs[key] == ss[key], (key, rs[key], ss[key])
    ref_rows = sorted(ref["per_object"], key=lambda r: (r["video_uid"], r["object_id"]))
    out_rows = sorted(out["per_object"], key=lambda r: (r["video_uid"], r["object_id"]))
    assert ref_rows == out_rows
    assert 0.0 < ss["JF_mean"] < 1.0, "non-trivial predictions"


def test_preprocessing_matches_val_dataset_exactly(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSValVideoDataset, _normalize_rgb_clip

    man = _make_manifest(tmp_path / "data", hw=(121, 203))
    ds = VOSValVideoDataset(man, tmp_path / "data", max_short_side=64, max_long_side=96)
    item = ds[0]
    src = DistillManifestVideoSource(man, tmp_path / "data")
    nv = src.load(src.indices[0])
    assert np.array_equal(nv.gt_masks, item["gt_masks_native"])
    in_hw = resolve_infer_hw(121, 203, None, 64, 96)
    assert tuple(item["frames"].shape[-2:]) == in_hw
    rgb_in = nv.frames[3].resize((in_hw[1], in_hw[0]), Image.BILINEAR)
    assert torch.equal(_normalize_rgb_clip(np.asarray(rgb_in, dtype=np.uint8)[None])[0], item["frames"][3])
    # prompt for object 2 (enters at frame 1)
    pm = prompt_to_input(nv.gt_masks[1] == 2, in_hw)
    assert torch.equal(torch.from_numpy(pm), item["prompt_masks"][1, 1])
    # centroid fallback for an object smaller than one input pixel
    tiny = np.zeros((121, 203), dtype=bool)
    tiny[60, 101] = True
    fb = prompt_to_input(tiny, in_hw)
    assert fb.sum() == 1.0


def test_decode_and_hflip_tta_wrapper() -> None:
    z = torch.tensor([[[0.0, 0.0]], [[1.0, -1.0]], [[-2.0, 3.0]]])  # [3, 1, 2]
    assert decode_frame_output(z, "logits_with_bg", (1, 2)).tolist() == [[1, 2]]
    assert decode_frame_output(z[1:], "obj_logits", (1, 2)).tolist() == [[1, 2]]
    up = decode_frame_output(z, "logits_with_bg", (2, 4))
    assert up.shape == (2, 4) and up.dtype == np.uint8
    with pytest.raises(ValueError):
        decode_frame_output(z, "bogus", (1, 2))

    class _Mirror:
        output_kind = "logits_with_bg"

        def init_state(self, k, h, w):
            return 0

        def step_frame(self, rgb, pm, slots, state):
            a = torch.from_numpy(np.asarray(rgb, dtype=np.float32)[..., 0]).unsqueeze(0)  # [1, H, W]
            return torch.cat([torch.zeros_like(a), a], dim=0), state + 1

    tta = HFlipTTAStreamingModel(_Mirror())
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[:, 0, 0] = 10
    out, st = tta.step_frame(rgb, None, [], tta.init_state(1, 2, 3))
    assert st == (1, 1) and out.shape == (2, 2, 3)
    # a column-0 FG logit in the original and a mirrored copy averages to identical probs at col 0
    p_orig = torch.softmax(torch.tensor([0.0, 10.0]), 0)
    assert torch.allclose(out[:, 0, 0], 0.5 * (p_orig + p_orig))
    assert torch.allclose(out[:, 0, 1], torch.tensor([0.5, 0.5]))


def test_extended_metrics_reappearance_absent_fp_and_age_bins() -> None:
    fns = default_metric_fns()
    t, h, w = 12, 16, 16
    gt = np.zeros((t, h, w), dtype=np.uint8)
    for i in range(t):
        if not (4 <= i <= 6):
            gt[i, 4:10, 4:10] = 1
    pred = gt.copy()
    pred[5, 0:3, 0:3] = 1          # false positive while GT-absent (9 px >= 0.1% of 256)
    pred[7] = 0                    # misses the first reappearance frame
    rows = compute_extended_object_metrics(gt, pred, [1], {1: 0}, exclude_last_frame=False, fns=fns,
                                           reappear_windows=(1, 5), age_bins=((1, 5), (6, None)))
    assert len(rows) == 1 and rows[0]["num_reappear_events"] == 1
    agg = aggregate_extended_metrics(rows, (1, 5))
    assert agg["JF_reappear@1"] == pytest.approx(0.0)  # missed reappearance frame -> J=0, F=0
    assert 0.0 < agg["JF_reappear@5"] < 1.0
    assert agg["num_absent_frames"] == 3 and agg["absent_fp_rate"] == pytest.approx(1.0 / 3.0)
    assert set(agg["JF_by_age"]) == {"1-5", "6-inf"}
    assert agg["JF_by_age_num_objects"]["1-5"] == 1
    assert agg["decay_slope_per_100f"] is not None and math.isfinite(agg["decay_slope_per_100f"])
    perfect = compute_extended_object_metrics(gt, gt.copy(), [1], {1: 0}, exclude_last_frame=False, fns=fns)
    pa = aggregate_extended_metrics(perfect)
    assert pa["JF_reappear@1"] == 1.0 and pa["absent_fp_rate"] == 0.0
    assert pa["decay_slope_per_100f"] == pytest.approx(0.0, abs=1e-12)
    # object without any absence: no reappearance events
    never = np.zeros_like(gt)
    never[:, 2:6, 2:6] = 1
    nr = aggregate_extended_metrics(compute_extended_object_metrics(never, never, [1], {1: 0},
                                                                    exclude_last_frame=True, fns=fns))
    assert nr["num_reappear_events"] == 0 and nr["JF_reappear@5"] is None and nr["absent_fp_rate"] is None


def test_streaming_eval_extended_on_manifest_and_min_frames_subset(tmp_path: Path) -> None:
    man = _make_manifest(tmp_path / "data", n_frames=9)
    model = _TinyStreamingVOS(seed=1).eval()
    adapter = DistillVOSStreamingAdapter(model, torch.device("cpu"), amp_dtype=None, max_short_side=64, max_long_side=96)
    out = evaluate_streaming_videos(adapter, DistillManifestVideoSource(man, tmp_path / "data"), name="mose")
    ext = out["extended"]
    assert ext["num_reappear_events"] == 2  # object 1 reappears once per video
    assert ext["num_absent_frames"] == 4 and ext["absent_fp_rate"] is not None
    assert out["schema"] == "streaming_vos_eval_v1"
    assert len(DistillManifestVideoSource(man, tmp_path / "data", min_frames=10)) == 0
    assert len(DistillManifestVideoSource(man, tmp_path / "data", min_frames=9)) == 2
    assert len(DistillManifestVideoSource(man, tmp_path / "data", uids=["mose/w23_1"])) == 1


@pytest.mark.skipif(not Path("/home/catid/edge_video_env/data/manifests/val_mose_dev.json").is_file(),
                    reason="MOSE manifest unavailable")
def test_mose_long100_subset_is_20_videos() -> None:
    from src.optim.streaming_vos_adapters import STANDARD_5DS, SUBSETS

    man, root = STANDARD_5DS[SUBSETS["mose_long100"][0]]
    src = DistillManifestVideoSource(man, root, min_frames=SUBSETS["mose_long100"][1], verify_roots=False)
    assert len(src) == 20


# ----------------------------------------------------------------------------------------------
# Periodic full eval + teacher-none hygiene (CPU E2E)
# ----------------------------------------------------------------------------------------------
def _e2e_cfg(tmp_path: Path, manifest: Path, data_root: Path, mose_manifest: Path) -> Path:
    cfg_path = tmp_path / "tiny_w23.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "base_config": str(REPO_ROOT / "configs" / "base_distill.yaml"),
        "model": {"arch": "toy_video_vos_w18", "grad_checkpointing": False, "fft_backend": "torch_fft",
                  "ref_hw": [64, 96], "window_t": 4},
        "teacher": {"model_id": "mock", "enabled": True, "features_only": True, "compile_mode": "none"},
        "data": {"train_manifest": str(manifest), "data_root": str(data_root), "clip_len": 4, "stage1_clip_len": 4,
                 "crop_h": 64, "crop_w": 96, "max_objects": 2, "num_workers": 0},
        "eval": {"val_davis_manifest": str(manifest), "val_mose_manifest": str(mose_manifest),
                 "val_mose_data_root": str(mose_manifest.parent), "val_ytvos_manifest": None,
                 "val_autolabel_manifest": None, "val_autolabel_v2_manifest": None,
                 "max_short_side": 64, "max_long_side": 96, "window_size": 4, "max_videos": 1},
        "train": {"compile_mode": "none", "compile_warmup_steps": 0, "bf16": False, "adamw_fused": False,
                  "batch_size": 1, "grad_accum": 1, "stage1_batch_size": 1, "stage1_grad_accum": 1,
                  "val_every_sec": 99999, "save_every_sec": 99999, "log_every": 1},
        "loss": {"stage1_frac": 0.5, "stage1_logit_weight": 0.0, "logit_weight": 0.0, "feat_weight": 0.5,
                 "stage1_feat_weight": 0.5},
    }), encoding="utf-8")
    return cfg_path


def _env(tmp_path: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["DISTILL_VOS_ENV_ROOT"] = str(tmp_path / "env_home")
    env["TMPDIR"] = str(tmp_path / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = f"{REPO_ROOT}:/home/catid/edge_video:/home/catid/multidim"
    return env


def test_wave23_e2e_periodic_full_eval_and_teacher_none_hygiene(tmp_path: Path) -> None:
    from src.optim.test_wave22_distill import _make_tiny_vos_dataset

    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=6, hw=(64, 96))
    mose_man = _make_manifest(tmp_path / "mose", dataset="mose", hw=(64, 96), n_frames=6)
    cfg = _e2e_cfg(tmp_path, manifest, data_root, mose_man)
    env = _env(tmp_path)
    base = [sys.executable, "-m", "src.train_distill", "--config", str(cfg), "--time-budget-sec", "0",
            "--ema-mode", "hexa_swa", "--no-resume"]
    # A: defaults -> no periodic full eval rows, teacher present
    run_a = tmp_path / "run_a"
    pa = subprocess.run(base + ["--run-dir", str(run_a), "--total-steps", "4", "--val-every", "2"],
                        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert pa.returncode == 0, f"A failed:\n{pa.stdout}\n{pa.stderr}"
    sa = json.loads((run_a / "summary.json").read_text())
    assert sa["periodic_full_eval_every_sec"] == 0.0 and sa["periodic_full_evals"] is None
    assert sa["teacher_none"] is False and sa["teacher_none_warnings"] == []
    rows_a = [json.loads(x) for x in (run_a / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert not any(r.get("type") == "val_full" for r in rows_a)
    # B: --teacher none + periodic full eval at every val point
    run_b = tmp_path / "run_b"
    pb = subprocess.run(base + ["--run-dir", str(run_b), "--total-steps", "4", "--val-every", "2", "--teacher", "none",
                                "--periodic-full-eval-every-sec", "0.000001"],
                        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert pb.returncode == 0, f"B failed:\n{pb.stdout}\n{pb.stderr}"
    sb = json.loads((run_b / "summary.json").read_text())
    assert sb["teacher"] == "none" and sb["teacher_none"] is True
    assert any("stage1_frac" in w for w in sb["teacher_none_warnings"])
    assert any("feat_weight" in w for w in sb["teacher_none_warnings"])
    assert "WARNING (teacher none)" in pb.stdout
    assert sb["nan_skips"] == 0
    rows_b = [json.loads(x) for x in (run_b / "metrics.jsonl").read_text().splitlines() if x.strip()]
    full = [r for r in rows_b if r.get("type") == "val_full"]
    assert len(full) >= 1 and sb["periodic_full_evals"] and len(sb["periodic_full_evals"]) == len(full)
    assert set(full[0]["jf"]) == {"davis17", "mose_dev"} and full[0]["num_datasets"] == 2
    assert all(0.0 <= v <= 1.0 for v in full[0]["jf"].values())
    files = sorted((run_b / "periodic_full_eval").glob("step*.json"))
    assert len(files) == len(full)
    payload = json.loads(files[0].read_text())
    assert "results" in payload and set(payload["results"]) == {"davis17", "mose_dev"}
    tr = [r for r in rows_b if r.get("type") == "train"]
    assert all(float(r.get("loss_feat", 0.0)) == 0.0 and float(r.get("loss_logit_kd", 0.0)) == 0.0 for r in tr)
    last = torch.load(run_b / "last.ckpt", map_location="cpu", weights_only=True)
    assert "last_full_eval_elapsed_sec" in last
    bad = subprocess.run(base + ["--run-dir", str(tmp_path / "bad"), "--total-steps", "1",
                                 "--periodic-full-eval-every-sec", "-5"],
                         cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad.returncode != 0


# ----------------------------------------------------------------------------------------------
# Wave-23 Chunk-Carry Truncated-BPTT (T=8+8 / 8+8+8) unit & E2E tests
# ----------------------------------------------------------------------------------------------
def test_wave23_base_config_tbptt_default_off() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert cfg["train"]["tbptt_chunk_len"] == 0
    assert cfg["eval"]["periodic_full_eval_every_sec"] == 0.0


def test_wave23_seen_before_supervision_masks_and_stateless_parity() -> None:
    """`seen_before[B,K]` unlocks chunk>=1 supervision with zero prompt leakage and exact stateless parity."""
    from src.losses.consistency import TemporalConsistencyLoss
    from src.losses.distill_loss import (
        DistillVOSLoss,
        HardVOSLoss,
        MaskLogitKDLoss,
        _compute_supervision_masks,
    )

    torch.manual_seed(7)
    b, t, k, h, w = 2, 8, 3, 12, 16
    obj_logits = torch.randn(b, t, k, h, w)
    teacher_logits = torch.randn(b, t, k, h, w) * 2.0
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, 0] = True      # Obj 0 prompted in chunk 0 (t=0)
    has_prompt[0, 6, 1] = True      # Obj 1 mid-video prompted in chunk 1 (global t=6, local t=2)
    has_prompt[1, 1, 1] = True      # Obj 1 prompted in chunk 0 (t=1) for sample 1
    valid_objects = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)
    masks = torch.zeros(b, t, h, w, dtype=torch.long)
    masks[:, :, 2:6, 2:6] = 1
    masks[:, :, 6:10, 8:12] = 2
    masks[:, :, :2, :2] = 255       # void corner

    # 1. Verify chunk 1 (t=4..7) with seen_before vs without seen_before
    hp_c0, hp_c1 = has_prompt[:, :4], has_prompt[:, 4:]
    sb_c0 = torch.zeros(b, k, dtype=torch.bool)
    sb_c1 = (hp_c0 & valid_objects[:, None, :]).any(dim=1)
    assert sb_c1.tolist() == [[True, False, False], [True, True, False]]

    _, sup_full, _, _, _, _, ign_full = _compute_supervision_masks(
        masks, has_prompt, valid_objects, b, t, k, h, w, torch.device("cpu")
    )
    _, sup_c0, _, _, _, _, _ = _compute_supervision_masks(
        masks[:, :4], hp_c0, valid_objects, b, 4, k, h, w, torch.device("cpu"), seen_before=sb_c0
    )
    _, sup_c1, _, _, _, _, ign_c1 = _compute_supervision_masks(
        masks[:, 4:], hp_c1, valid_objects, b, 4, k, h, w, torch.device("cpu"), seen_before=sb_c1
    )
    # Chunked supervision masks concatenated along T MUST match unchunked T=8 BIT-EXACTLY!
    assert torch.equal(torch.cat([sup_c0, sup_c1], dim=1), sup_full)
    # Without seen_before, chunk 1 would wrongly drop obj 0 completely!
    _, sup_c1_bug, _, _, _, _, _ = _compute_supervision_masks(
        masks[:, 4:], hp_c1, valid_objects, b, 4, k, h, w, torch.device("cpu"), seen_before=None
    )
    assert not bool(sup_c1_bug[:, :, 0].any())
    assert bool(sup_c1[:, 0, 0].all())  # local t=0 (global t=4) supervised!
    # Mid-video prompt at local t=2 (global t=6) still zero-supervised & ignored in pixels
    assert not bool(sup_c1[0, 0, 1]) and not bool(sup_c1[0, 1, 1]) and not bool(sup_c1[0, 2, 1])
    assert bool(sup_c1[0, 3, 1])
    # Invalid slot 2 remains False even if seen_before[:, 2] is forced True
    sb_bad_slot = torch.ones(b, k, dtype=torch.bool)
    _, sup_inv, _, _, _, _, _ = _compute_supervision_masks(
        masks[:, 4:], hp_c1, valid_objects, b, 4, k, h, w, torch.device("cpu"), seen_before=sb_bad_slot
    )
    assert not bool(sup_inv[:, :, 2].any())
    # Re-prompt on an already-seen object still excluded via ~hp
    hp_re = hp_c1.clone()
    hp_re[0, 1, 0] = True
    _, sup_re, _, _, _, _, _ = _compute_supervision_masks(
        masks[:, 4:], hp_re, valid_objects, b, 4, k, h, w, torch.device("cpu"), seen_before=sb_c1
    )
    assert not bool(sup_re[0, 1, 0]) and bool(sup_re[0, 0, 0]) and bool(sup_re[0, 2, 0])
    # Bad shape raises
    with pytest.raises(ValueError, match="seen_before"):
        _compute_supervision_masks(
            masks[:, 4:], hp_c1, valid_objects, b, 4, k, h, w, torch.device("cpu"),
            seen_before=torch.zeros(b, k + 1, dtype=torch.bool),
        )

    # 2. Stateless chunked-vs-unchunked exact loss & gradient parity (HardVOSLoss, MaskLogitKDLoss, Consistency, Composite)
    # Use a single object prompted at t=0 across both chunks so every frame in chunk 1 is supervised and
    # weighted average (N0 * L0 + N1 * L1) / (N0 + N1) equals exact unchunked L_full!
    hp_simple = torch.zeros(b, t, k, dtype=torch.bool)
    hp_simple[:, 0, 0] = True
    vo_simple = torch.tensor([[True, False, False], [True, False, False]], dtype=torch.bool)
    sb0 = torch.zeros(b, k, dtype=torch.bool)
    sb1 = (hp_simple[:, :4] & vo_simple[:, None, :]).any(dim=1)

    hard = HardVOSLoss(
        ce_weight=1.0, dice_weight=1.0, bce_weight=0.5, aux_weight=0.0,
        bootstrapped_top_p=1.0, warmup_steps=0,
    )
    s_full = obj_logits.clone().requires_grad_(True)
    l_full = hard({"obj_logits": s_full}, masks, hp_simple, valid_objects=vo_simple)["loss"]
    l_full.backward()

    s_c0 = obj_logits[:, :4].clone().requires_grad_(True)
    s_c1 = obj_logits[:, 4:].clone().requires_grad_(True)
    l_c0 = hard({"obj_logits": s_c0}, masks[:, :4], hp_simple[:, :4], valid_objects=vo_simple, seen_before=sb0)["loss"]
    l_c1 = hard({"obj_logits": s_c1}, masks[:, 4:], hp_simple[:, 4:], valid_objects=vo_simple, seen_before=sb1)["loss"]
    # Chunk 0 has 3 supervised frames/clip (t=1,2,3); Chunk 1 has 4 (t=4,5,6,7); total 7
    l_comb = (3.0 * l_c0 + 4.0 * l_c1) / 7.0
    l_comb.backward()
    assert float(l_comb.detach()) == pytest.approx(float(l_full.detach()), rel=1e-5, abs=1e-6)
    g_chunked = torch.cat([s_c0.grad, s_c1.grad], dim=1)
    assert torch.allclose(g_chunked, s_full.grad, rtol=1e-5, atol=1e-6)
    assert float(s_c0.grad[:, 0].abs().max()) == 0.0  # t=0 prompt frame exact 0 grad
    assert float(s_c1.grad[:, 0].abs().max()) > 0.0   # chunk-1 t=0 (global t=4) nonzero grad

    # MaskLogitKDLoss & TemporalConsistencyLoss & CompositeDistillationLoss parity on chunk 1
    lkd = MaskLogitKDLoss(temperature=2.0, boundary_alpha=0.0)
    lkd_full = lkd(obj_logits, teacher_logits, hp_simple, valid_objects=vo_simple, target_masks=masks)["loss_logit_kd"]
    lkd_c0 = lkd(obj_logits[:, :4], teacher_logits[:, :4], hp_simple[:, :4], valid_objects=vo_simple, target_masks=masks[:, :4], seen_before=sb0)["loss_logit_kd"]
    lkd_c1 = lkd(obj_logits[:, 4:], teacher_logits[:, 4:], hp_simple[:, 4:], valid_objects=vo_simple, target_masks=masks[:, 4:], seen_before=sb1)["loss_logit_kd"]
    assert float((3.0 * lkd_c0 + 4.0 * lkd_c1) / 7.0) == pytest.approx(float(lkd_full), rel=1e-5, abs=1e-6)

    cons = TemporalConsistencyLoss(temperature=1.5, conf_power=0.0)
    cc_full = cons(obj_logits, teacher_logits, hp_simple, valid_objects=vo_simple, target_masks=masks)["loss_consistency"]
    cc_c0 = cons(obj_logits[:, :4], teacher_logits[:, :4], hp_simple[:, :4], valid_objects=vo_simple, target_masks=masks[:, :4], seen_before=sb0)["loss_consistency"]
    cc_c1 = cons(obj_logits[:, 4:], teacher_logits[:, 4:], hp_simple[:, 4:], valid_objects=vo_simple, target_masks=masks[:, 4:], seen_before=sb1)["loss_consistency"]
    assert float((3.0 * cc_c0 + 4.0 * cc_c1) / 7.0) == pytest.approx(float(cc_full), rel=1e-5, abs=1e-6)

    comp = DistillVOSLoss(
        gt_weight=1.0, aux_weight=0.0, bootstrapped_top_p=1.0, bootstrapped_warmup_steps=0,
        feat_weight=0.0, logit_weight=0.5, logit_temperature=2.0, logit_boundary_alpha=0.0,
        affinity_weight=0.0,
    )
    comp_c1 = comp(
        student_outputs={"obj_logits": obj_logits[:, 4:]},
        target_masks=masks[:, 4:],
        has_prompt=hp_simple[:, 4:],
        valid_objects=vo_simple,
        teacher_outputs={"obj_logits": teacher_logits[:, 4:]},
        seen_before=sb1,
    )
    assert float(comp_c1["loss_gt"]) > 0.0 and float(comp_c1["loss_logit_kd"]) > 0.0


def test_wave23_carry_helpers_and_detached_chunk_isolation() -> None:
    """Carry helpers, Chunk-0 bit-exact parity, non-trivial Chunk-1 carry, and zero cross-chunk grad leak."""
    import dataclasses
    from collections import namedtuple
    from src.train_distill import (
        DistillTrainWrapper,
        _ToyWave18VideoVOSForTests,
        _detach_carry_state,
        _model_supports_carry,
        _slice_time_dict,
    )

    @dataclasses.dataclass
    class _DC:
        x: torch.Tensor
        n: int

    NT = namedtuple("NT", ["a", "b"])
    t_live = torch.randn(2, 3, requires_grad=True)
    nested = {"dc": _DC(x=t_live, n=4), "nt": NT(t_live, [t_live]), "none": None}
    det = _detach_carry_state(nested)
    assert not det["dc"].x.requires_grad and det["dc"].n == 4
    assert not det["nt"].a.requires_grad and not det["nt"].b[0].requires_grad and det["none"] is None

    sliced = _slice_time_dict({"a": torch.arange(2 * 8 * 3).view(2, 8, 3), "scalar": torch.tensor(1.0)}, 4, 8, 8)
    assert sliced["a"].shape == (2, 4, 3) and torch.equal(sliced["a"], torch.arange(2 * 8 * 3).view(2, 8, 3)[:, 4:])
    assert float(sliced["scalar"]) == 1.0

    torch.manual_seed(3)
    m = _ToyWave18VideoVOSForTests()
    assert _model_supports_carry(m) is True
    b, t, k, h, w = 2, 8, 2, 32, 48
    frames = torch.randn(b, t, 3, h, w)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 4:20, 6:26] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, True], [True, False]], dtype=torch.bool)

    # Chunk-0 bit-exact parity vs legacy forward (no carry_state key when return_carry=False)
    ref_c0 = m(frames[:, :4], pm[:, :4], hp[:, :4], valid_objects=vo)
    assert "carry_state" not in ref_c0
    f_c0 = frames[:, :4].clone().requires_grad_(True)
    out_c0 = m(f_c0, pm[:, :4], hp[:, :4], valid_objects=vo, carry_state=None, return_carry=True)
    assert torch.equal(out_c0["obj_logits"], ref_c0["obj_logits"])
    assert torch.equal(out_c0["logits"], ref_c0["logits"])
    carry = out_c0["carry_state"]
    assert carry is not None and not carry["mem"].requires_grad and carry["seen"].tolist() == [[True, False], [True, False]]

    # Chunk-1 with all-False has_prompt receives carried memory & seen flags, and backward puts 0 grad on Chunk-0!
    f_c1 = frames[:, 4:].clone().requires_grad_(True)
    out_c1_carry = m(f_c1, pm[:, 4:], hp[:, 4:], valid_objects=vo, carry_state=carry, return_carry=False)
    out_c1_fresh = m(f_c1.detach(), pm[:, 4:], hp[:, 4:], valid_objects=vo, carry_state=None, return_carry=False)
    assert not torch.allclose(out_c1_carry["obj_logits"], out_c1_fresh["obj_logits"]), "carry must propagate prompt memory into chunk 1"
    # Backward strictly from chunk-1 loss -> f_c1 gets grad, f_c0 gets NO grad!
    out_c1_carry["obj_logits"].sum().backward()
    assert f_c1.grad is not None and float(f_c1.grad.abs().max()) > 0.0
    assert f_c0.grad is None, "detached carry_state must block backward flow into chunk 0"

    # DistillTrainWrapper forwards carry cleanly & fails loudly on unsupported models
    wrap = DistillTrainWrapper(m)
    w_out, _ = wrap(frames[:, :4], pm[:, :4], hp[:, :4], valid_objects=vo, return_carry=True)
    assert "carry_state" in w_out
    w_out1, _ = wrap(frames[:, 4:], pm[:, 4:], hp[:, 4:], valid_objects=vo, carry_state=w_out["carry_state"], return_carry=False)
    assert torch.allclose(w_out1["obj_logits"], out_c1_carry["obj_logits"])

    class _NoCarry(torch.nn.Module):
        def forward(self, frames, prompt_masks, has_prompt, valid_objects=None, return_aux=True):
            return {"obj_logits": torch.zeros_like(prompt_masks)}

    assert _model_supports_carry(_NoCarry()) is False
    with pytest.raises(TypeError, match="carry_state"):
        DistillTrainWrapper(_NoCarry())(frames[:, :4], pm[:, :4], hp[:, :4], return_carry=True)


def test_wave23_e2e_tbptt_chunk_carry_cpu(tmp_path: Path) -> None:
    """E2E CPU tests for Wave-23 `--tbptt-chunk-len 4` on `clip_len=8` (mock teacher+self-KD+consistency, teacher=none, full_video, CLI validation)."""
    from src.optim.test_wave22_distill import _make_tiny_vos_dataset

    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=10, hw=(64, 96))
    mose_man = _make_manifest(tmp_path / "mose", dataset="mose", hw=(64, 96), n_frames=6)
    cfg_path = _e2e_cfg(tmp_path, manifest, data_root, mose_man)
    cfg_d = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_d["data"]["clip_len"] = 8
    cfg_d["data"]["stage1_clip_len"] = 8
    cfg_path.write_text(yaml.safe_dump(cfg_d), encoding="utf-8")
    env = _env(tmp_path)
    base = [sys.executable, "-m", "src.train_distill", "--config", str(cfg_path), "--time-budget-sec", "0", "--no-resume"]

    # 1. Pure from-scratch `--teacher none` + `--tbptt-chunk-len 4` + `--grad-accum 2` (4x backward per step)
    run_none = tmp_path / "run_tbptt_none"
    p1 = subprocess.run(
        base + ["--run-dir", str(run_none), "--total-steps", "3", "--teacher", "none",
                "--tbptt-chunk-len", "4", "--grad-accum", "2"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p1.returncode == 0, f"TBPTT teacher=none failed:\n{p1.stdout}\n{p1.stderr}"
    assert "tbptt_chunk=4" in p1.stdout
    s1 = json.loads((run_none / "summary.json").read_text())
    assert s1["tbptt_chunk_len"] == 4 and s1["nan_skips"] == 0 and s1["teacher_none"] is True
    rows1 = [json.loads(x) for x in (run_none / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tr1 = [r for r in rows1 if r.get("type") == "train"]
    assert len(tr1) == 3 and all(float(r["loss_gt"]) > 0.0 and float(r["loss_feat"]) == 0.0 for r in tr1)
    ck1 = torch.load(run_none / "best.ckpt", map_location="cpu", weights_only=True)
    assert "ema_model" in ck1

    # 2. Full stack: mock teacher + self-KD (TTA H-flip) + persistent EMA consistency (H-flip) + `--tbptt-chunk-len 4`
    run_full = tmp_path / "run_tbptt_full"
    p2 = subprocess.run(
        base + ["--run-dir", str(run_full), "--total-steps", "4", "--tbptt-chunk-len", "4",
                "--self-kd-ckpt", str(run_none / "best.ckpt"), "--self-kd-logit-weight", "0.5", "--self-kd-tta-hflip",
                "--consistency-weight", "0.5", "--consistency-hflip", "true", "--consistency-start-frac", "0.0"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p2.returncode == 0, f"TBPTT full-stack failed:\n{p2.stdout}\n{p2.stderr}"
    s2 = json.loads((run_full / "summary.json").read_text())
    assert s2["tbptt_chunk_len"] == 4 and s2["nan_skips"] == 0
    rows2 = [json.loads(x) for x in (run_full / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tr2 = [r for r in rows2 if r.get("type") == "train"]
    assert any(float(r.get("loss_feat", 0.0)) > 0.0 for r in tr2)
    assert any(float(r.get("loss_self_kd", 0.0)) > 0.0 for r in tr2)
    assert any(float(r.get("loss_consistency", 0.0)) > 0.0 for r in tr2)

    # 3. Full-video teacher (`features_only=False`) sliced cleanly across chunks
    cfg_fv = tmp_path / "tiny_w23_fv.yaml"
    cfg_fv_d = copy.deepcopy(cfg_d)
    cfg_fv_d["teacher"]["features_only"] = False
    cfg_fv_d["loss"]["logit_weight"] = 0.5
    cfg_fv_d["loss"]["stage1_frac"] = 0.0
    cfg_fv.write_text(yaml.safe_dump(cfg_fv_d), encoding="utf-8")
    run_fv = tmp_path / "run_tbptt_fv"
    p3 = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--config", str(cfg_fv), "--time-budget-sec", "0",
         "--no-resume", "--run-dir", str(run_fv), "--total-steps", "2", "--tbptt-chunk-len", "4"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p3.returncode == 0, f"TBPTT full_video teacher failed:\n{p3.stdout}\n{p3.stderr}"
    rows3 = [json.loads(x) for x in (run_fv / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert any(float(r.get("loss_logit_kd", 0.0)) > 0.0 for r in rows3 if r.get("type") == "train")

    # 4. Validation errors: non-divisible chunk_len (3 for clip_len=8) and chunk_len=1
    bad1 = subprocess.run(base + ["--run-dir", str(tmp_path / "bad_div"), "--total-steps", "1", "--tbptt-chunk-len", "3"],
                          cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad1.returncode != 0 and "divisible" in (bad1.stdout + bad1.stderr)
    bad2 = subprocess.run(base + ["--run-dir", str(tmp_path / "bad_one"), "--total-steps", "1", "--tbptt-chunk-len", "1"],
                          cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad2.returncode != 0


def test_wave23_carbon2_zero_anchor_and_carbon3_sup_weighting() -> None:
    """Regression tests for W23-CARBON-2 (HardVOSLoss logits/aux8 zero-anchor) & W23-CARBON-3 (exact sup_loss_scale)."""
    from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss

    torch.manual_seed(11)
    b, t, k, h, w = 1, 8, 2, 12, 16
    # W23-CARBON-2: pre-entry chunk (no prompt yet, seen_before=False) -> logits & aux_logits_8 must get non-None zero grad
    hard = HardVOSLoss(bootstrapped_top_p=1.0, warmup_steps=0)
    obj0 = torch.randn(b, 4, k, h, w, requires_grad=True)
    log0 = torch.randn(b, 4, k + 1, h, w, requires_grad=True)
    aux0 = torch.randn(b, 4, k + 1, h // 2, w // 2, requires_grad=True)
    masks0 = torch.zeros(b, 4, h, w, dtype=torch.long)
    hp0 = torch.zeros(b, 4, k, dtype=torch.bool)
    vo = torch.tensor([[True, False]], dtype=torch.bool)
    res0 = hard({"obj_logits": obj0, "logits": log0, "aux_logits_8": aux0}, masks0, hp0, valid_objects=vo)
    res0["loss"].backward()
    assert obj0.grad is not None and log0.grad is not None and aux0.grad is not None
    assert float(log0.grad.abs().max()) == 0.0 and float(aux0.grad.abs().max()) == 0.0

    # W23-CARBON-3: mid-clip entry at global t=4 (Chunk 0 has 0 sup frames, Chunk 1 has 3 sup frames)
    obj_full = torch.randn(b, t, k, h, w)
    masks = torch.zeros(b, t, h, w, dtype=torch.long)
    masks[:, :, 2:8, 3:10] = 1
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 4, 0] = True  # object enters at chunk 1 local t=0 (global t=4)
    comp = DistillVOSLoss(
        gt_weight=1.0, aux_weight=0.0, bootstrapped_top_p=1.0, bootstrapped_warmup_steps=0,
        feat_weight=0.0, logit_weight=0.0, affinity_weight=0.0,
    )
    sf_full = (((hp & vo[:, None, :]).long().cumsum(dim=1) > 0) & (~hp)).any(dim=-1).float()
    n_sup = sf_full.sum().clamp_min(1.0)
    assert float(sf_full[:, :4].sum()) == 0.0 and float(sf_full[:, 4:].sum()) == 3.0

    s_ref = obj_full.clone().requires_grad_(True)
    l_ref = comp({"obj_logits": s_ref}, target_masks=masks, has_prompt=hp, valid_objects=vo)["loss"]
    l_ref.backward()

    s_c0 = obj_full[:, :4].clone().requires_grad_(True)
    s_c1 = obj_full[:, 4:].clone().requires_grad_(True)
    sb0 = torch.zeros(b, k, dtype=torch.bool)
    sb1 = (hp[:, :4] & vo[:, None, :]).any(dim=1)
    l_c0 = comp(
        {"obj_logits": s_c0}, target_masks=masks[:, :4], has_prompt=hp[:, :4], valid_objects=vo,
        seen_before=sb0, sup_loss_scale=sf_full[:, :4].sum() / n_sup, all_frame_loss_scale=0.5,
    )["loss"]
    l_c1 = comp(
        {"obj_logits": s_c1}, target_masks=masks[:, 4:], has_prompt=hp[:, 4:], valid_objects=vo,
        seen_before=sb1, sup_loss_scale=sf_full[:, 4:].sum() / n_sup, all_frame_loss_scale=0.5,
    )["loss"]
    (l_c0 + l_c1).backward()
    assert float((l_c0 + l_c1).detach()) == pytest.approx(float(l_ref.detach()), rel=1e-5, abs=1e-6)
    assert torch.allclose(torch.cat([s_c0.grad, s_c1.grad], dim=1), s_ref.grad, rtol=1e-5, atol=1e-6)


def test_wave23_carbon5_string_first_frame_idx_and_unseen_presets() -> None:
    """Regression test for W23-CARBON-5: string keys in object_first_frame_idx + 0-leak unseen presets."""
    from src.optim.streaming_vos_adapters import DATASET_PRESETS, STANDARD_5DS, SUBSETS, UNSEEN_PRESETS
    from src.optim.streaming_vos_eval import predict_native_video

    assert len(STANDARD_5DS) == 5
    assert {"mose_dev_unseen", "ytvos19_dev_unseen"} <= set(UNSEEN_PRESETS)
    assert {"mose_dev_unseen", "ytvos19_dev_unseen"} <= set(DATASET_PRESETS)
    assert SUBSETS["mose_unseen_long100"] == ("mose_dev_unseen", 100)

    # JSON-loaded edge_vos_v1 uses string object_id keys: {"1": 0, "2": 2}
    h, w, t_len = 16, 20, 5
    gt = np.zeros((t_len, h, w), dtype=np.uint8)
    gt[:, 2:8, 2:8] = 1
    gt[2:, 9:14, 10:16] = 2
    frames = [Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8), mode="RGB") for _ in range(t_len)]
    vid = NativeVideo(
        uid="str_keys_vid", dataset="mose", frames=frames, gt_masks=gt,
        object_ids=[1, 2], object_first_frame_idx={"1": 0, "2": 2},  # type: ignore[arg-type]
    )

    class _OraclePromptCarry:
        output_kind = "probs_with_bg"

        def init_state(self, k: int, hh: int, ww: int):
            return np.zeros((k, hh, ww), dtype=np.float32)

        def step_frame(self, rgb, pm, slots, state):
            st = state.copy()
            if pm is not None:
                for s in slots:
                    st[s] = pm[s].astype(np.float32)
            bg = np.clip(1.0 - st.sum(axis=0, keepdims=True), 0.0, 1.0)
            return torch.from_numpy(np.concatenate([bg, st], axis=0)), st

    pred = predict_native_video(_OraclePromptCarry(), vid)
    assert np.array_equal(pred[2:], gt[2:]), "String-keyed mid-video object 2 must be prompted at t=2, not t=0!"


def test_wave23_carbon4_teacher_none_s1_and_aug23_plumbing(tmp_path: Path) -> None:
    """Regression tests for W23-CARBON-1/4 (s2_no_sync, s2_eff_t, teacher=none + s1_backbone_only) & Wave-23 aug plumbing."""
    import inspect
    from src.data.vos_dataset import VOSTrainClipDataset
    from src.optim.test_wave22_distill import _make_tiny_vos_dataset
    from src.train_distill import WAVE23_AUG_PROB_KEYS

    # YAML defaults strictly OFF
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert all(base_cfg["data"][k] == 0.0 for k in WAVE23_AUG_PROB_KEYS) and len(WAVE23_AUG_PROB_KEYS) == 3
    assert base_cfg["data"]["copy_paste_max_pastes"] == 1
    assert base_cfg["data"]["adaptive_source_aug"] is False

    # W23-CARBON-1 & W23-CARBON-4b wiring checks in train_distill.py
    td_src = (REPO_ROOT / "src" / "train_distill.py").read_text(encoding="utf-8")
    assert "s2_tbptt_split" in td_src and "or s2_tbptt_split" in td_src
    assert "stage2_clip_len=s2_eff_t" in td_src

    # W23-CARBON-4a: --teacher none + stage1_backbone_only=True auto-disables backbone-only so Stage 1 gets nonzero GT grads
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=8, hw=(64, 96))
    mose_man = _make_manifest(tmp_path / "mose", dataset="mose", hw=(64, 96), n_frames=6)
    cfg_path = _e2e_cfg(tmp_path, manifest, data_root, mose_man)
    cfg_d = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_d["loss"]["stage1_frac"] = 0.5
    cfg_d["loss"]["stage1_backbone_only"] = True
    cfg_s1b = tmp_path / "tiny_s1b.yaml"
    cfg_s1b.write_text(yaml.safe_dump(cfg_d), encoding="utf-8")
    env = _env(tmp_path)

    run_s1b = tmp_path / "run_s1b"
    p_s1b = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--config", str(cfg_s1b), "--time-budget-sec", "0",
         "--no-resume", "--run-dir", str(run_s1b), "--total-steps", "2", "--teacher", "none"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p_s1b.returncode == 0, f"CARBON-4a E2E failed:\n{p_s1b.stdout}\n{p_s1b.stderr}"
    assert "auto-disabling stage1_backbone_only=false" in p_s1b.stdout
    rows = [json.loads(x) for x in (run_s1b / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tr = [r for r in rows if r.get("type") == "train"]
    assert len(tr) == 2 and all(float(r["loss_gt"]) > 0.0 for r in tr), "Stage 1 must NOT run zero-loss weight decay!"

    # Wave-23 aug CLI validation & ctor forwarding (or loud TypeError when dataset lacks W23 kwargs)
    base_cmd = [sys.executable, "-m", "src.train_distill", "--config", str(cfg_path), "--time-budget-sec", "0",
                "--total-steps", "2", "--no-resume"]
    bad_p = subprocess.run(base_cmd + ["--run-dir", str(tmp_path / "b1"), "--occluder-sweep-prob", "1.5"],
                           cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad_p.returncode != 0 and "occluder-sweep-prob" in (bad_p.stdout + bad_p.stderr)
    bad_m = subprocess.run(base_cmd + ["--run-dir", str(tmp_path / "b2"), "--copy-paste-max-pastes", "0"],
                           cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad_m.returncode != 0 and "copy-paste-max-pastes" in (bad_m.stdout + bad_m.stderr)

    sig = inspect.signature(VOSTrainClipDataset.__init__).parameters
    run_aug = tmp_path / "run_aug23"
    p_aug = subprocess.run(
        base_cmd + [
            "--run-dir", str(run_aug),
            "--occluder-sweep-prob", "0.25",
            "--copy-paste-prob", "0.30",
            "--copy-paste-max-pastes", "2",
            "--copy-paste-peer-scale-prob", "0.50",
            "--adaptive-source-aug",
            "--temporal-boomerang-prob", "0.15",
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    if all(k in sig for k in (*WAVE23_AUG_PROB_KEYS, "copy_paste_max_pastes", "adaptive_source_aug")):
        assert p_aug.returncode == 0, f"aug23 E2E failed:\n{p_aug.stdout}\n{p_aug.stderr}"
        sm = json.loads((run_aug / "summary.json").read_text())
        assert sm["wave23_aug"] == {
            "occluder_sweep_prob": 0.25,
            "copy_paste_peer_scale_prob": 0.5,
            "temporal_boomerang_prob": 0.15,
            "copy_paste_max_pastes": 2,
            "adaptive_source_aug": True,
        }
        assert sm["nan_skips"] == 0 and "aug23=" in p_aug.stdout
    else:
        assert p_aug.returncode != 0 and "does not support" in (p_aug.stdout + p_aug.stderr)
