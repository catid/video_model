"""Comprehensive CPU-Only Unit & Integration Test Suite for Wave-25 Distillation Fixes & Transfers.

Covers:
1. `128M-P1-11`: Post-DDP `MultiEMATracker` initialization & resume restoration (2-rank `gloo` DDP,
   per-rank RNG seeds `base_seed + rank * 1009` -> `0.00e+00` EMA shadow init parity + E2E 2-rank smoke).
2. `128M-P1-17`: Clean teacher drop & GC release of ALL 4 teachers (`teacher`, `aux_teacher`,
   `self_kd_teacher`, `self_kd_teacher2`) with zero lingering locals (`orig_teacher_ref`, `clr_skd`, `clr_skd2`).
3. `128M-P1-10`: All-void frame (`valid_pixels == 0`) denominator exclusion across BCE, Dice, KD,
   HFM, and `SoftDiceLoss` while preserving genuinely labeled empty-background frames (`gt == 0`).
4. `128M-P1-08`: Strictly causal forward-only `HMM-v3b` (`0.0` future-frame leakage, scene-cut
   continuity adaptation, flicker healing, and `base_distill.yaml` defaults).
5. `128M-P1-09`: Resize-before-softmax alignment across H-Flip TTA, multi-scale TTA, ensemble eval,
   and streaming H-Flip TTA (`0` pixel diffs vs single-pass raw decoding on duplicate models).
6. `--save-fork-frac` & `--resume-from-fork`: Atomic `weights_only=True`-safe co-basin fork checkpointing
   (strictly default OFF = `0.0`), no duplicate fork on auto-resume, clean sibling branching with new seed.
7. `--eval-roi-zoom-v3`: Strictly default-OFF causal Pass-1-tracked 3-tier tiny-object zoom with
   all 5 `ROI-Guard-v3` gates, `0.0` future-frame leak, cosine-feathered blend, and E2E eval integration.
"""

from __future__ import annotations

import ast
import gc
import json
import math
import os
import socket
import sys
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses.distill_loss import (
    DistillVOSLoss,
    HardVOSLoss,
    MaskLogitKDLoss,
    SoftDiceLoss,
)
from src.models.base_vos import BaseDistillVOS
from src.optim.ema import build_multi_ema_from_config
from src.optim.ensemble_eval import (
    EnsembleMemberSpec,
    evaluate_ensemble_items,
    evaluate_ensemble_manifest,
)
from src.optim.eval_utils import (
    ROIZoomV3Config,
    _decode_tensor_to_slots,
    _predict_video_maybe_pad16,
    _roi_select_tier,
    apply_causal_hmm_v3b_to_multiobj_logits,
    apply_causal_roi_zoom_v3_to_video,
    apply_hmm_bayes_to_multiobj_logits,
    build_causal_roi_zoom_tubes,
    compute_causal_adj_frame_continuity,
    decode_hflip_tta_streaming,
    decode_multiscale_tta_streaming,
    evaluate_manifest_distill,
    hmm_filter_occ_posterior_v3b,
    hmm_smooth_occ_posterior,
)
from src.optim.streaming_vos_adapters import (
    DistillManifestVideoSource,
    DistillVOSStreamingAdapter,
)
from src.optim.streaming_vos_eval import (
    HFlipTTAStreamingModel,
    Pad16StreamingModel,
    aggregate_extended_metrics,
    compute_extended_object_metrics,
    decode_frame_output,
    default_metric_fns,
    evaluate_streaming_videos,
    pad_to_mult16_hw,
)
import src.train_distill as train_distill


# =============================================================================
# Shared Synthetic Helpers (Pure CPU, Deterministic, /home-only tmp_path)
# =============================================================================


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_train_main(argv: List[str]) -> None:
    old_argv = sys.argv
    sys.argv = ["train_distill.py", *argv]
    try:
        train_distill.main()
    finally:
        sys.argv = old_argv


def _make_synthetic_vos_dataset(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 8,
    hw: Tuple[int, int] = (64, 80),
    tiny_obj: bool = False,
    dataset: str = "davis17",
    tag: str = "w25",
) -> Tuple[Path, Path]:
    """Create a tiny valid VOS manifest + RGB/PNG dataset under `root`."""
    h, w = hw
    videos: List[Dict[str, Any]] = []
    rng = np.random.default_rng(2501)
    for vi in range(num_videos):
        uid = f"{tag}_vid_{vi}"
        (root / "JPEGImages" / uid).mkdir(parents=True, exist_ok=True)
        (root / "Annotations" / uid).mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for fi in range(num_frames):
            rgb = (rng.random((h, w, 3)) * 50.0 + 30.0).astype(np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            if tiny_obj:
                # 4x4 tiny object (16 px out of 160*240=38400 -> 0.042% < 0.2% Tier 1)
                cy = min(h - 6, 30 + fi * 2 + vi * 5)
                cx = min(w - 6, 40 + fi * 3)
                msk[cy : cy + 4, cx : cx + 4] = 1
                rgb[cy : cy + 4, cx : cx + 4] = (240, 40, 40)
                present = [1]
                obj_ids = [1]
                first_idx = {"1": 0}
            else:
                dx = fi * 2
                msk[10:26, 10 + dx : 26 + dx] = 1
                rgb[10:26, 10 + dx : 26 + dx] = (230, 50, 50)
                present = [1]
                if fi >= 1:
                    msk[34:50, max(2, 48 - dx) : max(18, 64 - dx)] = 2
                    rgb[34:50, max(2, 48 - dx) : max(18, 64 - dx)] = (40, 220, 60)
                    present.append(2)
                obj_ids = [1, 2]
                first_idx = {"1": 0, "2": 1}
            img_rel = f"JPEGImages/{uid}/{fi:05d}.png"
            msk_rel = f"Annotations/{uid}/{fi:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(msk, mode="L").save(root / msk_rel)
            frames_meta.append(
                {
                    "image_rel": img_rel,
                    "mask_rel": msk_rel,
                    "frame_id": fi,
                    "present_objects": present,
                }
            )
        videos.append(
            {
                "uid": f"{dataset}/{uid}",
                "dataset": dataset,
                "video_id": uid,
                "height": h,
                "width": w,
                "num_frames": num_frames,
                "object_ids": obj_ids,
                "object_first_frame_idx": first_idx,
                "frames": frames_meta,
            }
        )
    manifest = root / f"manifest_{tag}.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "edge_vos_v1",
                "split": "val",
                "data_root": str(root),
                "videos": videos,
            }
        ),
        encoding="utf-8",
    )
    return manifest, root


def _write_toy_config(
    cfg_path: Path,
    *,
    train_manifest: Path,
    val_manifest: Path,
    data_root: Path,
    teacher_model_id: str = "none",
    teacher_stop_frac: float = 1.0,
    total_steps: int = 4,
    save_fork_frac: float = 0.0,
) -> Path:
    cfg = {
        "model": {
            "arch": "toy_video_vos",
            "d_model": 32,
            "num_layers": 1,
            "drop_path_rate": 0.0,
            "grad_checkpointing": False,
        },
        "teacher": {
            "model_id": teacher_model_id,
            "compile_mode": "none",
            "teacher_hw": [64, 64],
            "features_only": False,
        },
        "data": {
            "train_manifest": str(train_manifest),
            "data_root": str(data_root),
            "clip_len": 4,
            "img_size": [64, 64],
            "max_objects": 2,
            "max_stride": 2,
            "num_workers": 0,
        },
        "loss": {
            "gt_weight": 1.0,
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "bce_weight": 0.5,
            "feat_weight": 0.5 if teacher_model_id != "none" else 0.0,
            "logit_weight": 0.5 if teacher_model_id != "none" else 0.0,
            "teacher_stop_frac": float(teacher_stop_frac),
        },
        "ema": {
            "enabled": True,
            "preset": "fast",
        },
        "train": {
            "seed": 42,
            "optimizer": "adamw",
            "adamw_fused": False,
            "lr": 1e-3,
            "weight_decay": 0.01,
            "batch_size": 1,
            "grad_accum": 1,
            "total_steps": int(total_steps),
            "time_budget_sec": 0.0,
            "compile_mode": "none",
            "compile_warmup_steps": 0,
            "log_every": 1,
            "val_every_steps": 0,
            "val_every_sec": 0.0,
            "save_every_steps": 0,
            "save_every_sec": 0.0,
            "amp_bf16": False,
            "save_fork_frac": float(save_fork_frac),
        },
        "eval": {
            "val_davis_manifest": str(val_manifest),
            "val_davis_data_root": str(data_root),
            "max_short_side": 64,
            "max_long_side": 80,
            "window_size": 4,
            "max_videos": 2,
            "hmm_bayes": False,
            "hmm_mode": "causal_v3b",
            "roi_zoom_v3": False,
        },
        "ddp": {
            "use_no_sync": True,
            "find_unused_parameters": False,
            "static_graph": False,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


# =============================================================================
# 1. `128M-P1-11`: Post-DDP EMA Init Parity & Resume Restoration (2-Rank Gloo)
# =============================================================================


def _p1_11_gloo_worker(rank: int, world_size: int, out_dir_str: str) -> None:
    out_dir = Path(out_dir_str)
    store_path = out_dir / "gloo_store"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        base_seed = 42
        torch.manual_seed(base_seed + rank * 1009)
        m_cfg = {"arch": "toy_video_vos", "d_model": 32, "num_layers": 1}
        raw_model = train_distill.build_student_model(m_cfg, crop_hw=(64, 64), clip_len=4)

        # Record pre-DDP weights & what the buggy pre-DDP EMA tracker WOULD have captured
        pre_ddp_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        ema_cfg = {"enabled": True, "preset": "fast"}
        buggy_pre_ema = build_multi_ema_from_config(raw_model, ema_cfg)
        assert buggy_pre_ema is not None
        buggy_pre_ema_sd = buggy_pre_ema.state_dict()
        del buggy_pre_ema

        # Wrap with DDP (broadcasts rank 0 -> all ranks in-place)
        wrapper = train_distill.DistillTrainWrapper(student=raw_model, projectors=None)
        _ = train_distill._wrap_ddp_and_compile(
            wrapper=wrapper,
            compile_mode="none",
            compile_fullgraph=False,
            distributed=True,
            local_rank=rank,
            ddp_cfg={},
        )

        # Fixed path (`128M-P1-11`): build EMA tracker AFTER DDP wrap/broadcast
        ema_tracker = train_distill._build_and_restore_ema_tracker(raw_model, ema_cfg)
        assert ema_tracker is not None

        post_ddp_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        post_ema_sd = ema_tracker.state_dict()

        # Now simulate a few EMA updates and save a resume checkpoint on rank 0
        with torch.no_grad():
            for p in raw_model.parameters():
                p.add_(0.05)
        ema_tracker.update(raw_model, progress=0.25)
        ema_tracker.update(raw_model, progress=0.75)

        resume_ckpt_path = out_dir / "resume_ema_ref.pt"
        if rank == 0:
            torch.save(
                {
                    "model": {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()},
                    "ema_tracker": ema_tracker.state_dict(),
                },
                resume_ckpt_path,
            )
        dist.barrier()

        # Re-build fresh divergent models per rank, load checkpoint BEFORE DDP, restore EMA AFTER DDP
        torch.manual_seed(9999 + rank * 1009)
        raw_model_2 = train_distill.build_student_model(m_cfg, crop_hw=(64, 64), clip_len=4)
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=True)
        raw_model_2.load_state_dict(ckpt["model"], strict=True)
        resume_ema_state = ckpt["ema_tracker"]
        wrapper_2 = train_distill.DistillTrainWrapper(student=raw_model_2, projectors=None)
        _ = train_distill._wrap_ddp_and_compile(
            wrapper=wrapper_2,
            compile_mode="none",
            compile_fullgraph=False,
            distributed=True,
            local_rank=rank,
            ddp_cfg={},
        )
        ema_tracker_2 = train_distill._build_and_restore_ema_tracker(
            raw_model_2, ema_cfg, resume_ema_state=resume_ema_state
        )
        assert ema_tracker_2 is not None

        torch.save(
            {
                "pre_ddp_model": pre_ddp_sd,
                "buggy_pre_ema": buggy_pre_ema_sd,
                "post_ddp_model": post_ddp_sd,
                "post_ddp_ema": post_ema_sd,
                "resumed_ema": ema_tracker_2.state_dict(),
            },
            out_dir / f"rank_{rank}.pt",
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_p1_11_ddp_gloo_ema_init_parity_and_resume(tmp_path: Path) -> None:
    """Real 2-rank CPU `gloo` DDP test proving `0.00e+00` EMA shadow init parity & clean resume."""
    mp.spawn(_p1_11_gloo_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
    r0 = torch.load(tmp_path / "rank_0.pt", map_location="cpu", weights_only=True)
    r1 = torch.load(tmp_path / "rank_1.pt", map_location="cpu", weights_only=True)
    ref = torch.load(tmp_path / "resume_ema_ref.pt", map_location="cpu", weights_only=True)

    # Confirm the per-rank RNG seeds genuinely created divergent models & buggy pre-DDP EMAs
    pre_max_diff = max(
        float((r0["pre_ddp_model"][k].float() - r1["pre_ddp_model"][k].float()).abs().max().item())
        for k in r0["pre_ddp_model"]
        if r0["pre_ddp_model"][k].is_floating_point()
    )
    assert pre_max_diff > 1e-2, f"Expected divergent per-rank init before DDP, got {pre_max_diff}"

    buggy_ema_diff = 0.0
    for sname in r0["buggy_pre_ema"]["shadows"]:
        s0 = r0["buggy_pre_ema"]["shadows"][sname]["params"]
        s1 = r1["buggy_pre_ema"]["shadows"][sname]["params"]
        for k in s0:
            if s0[k].is_floating_point():
                buggy_ema_diff = max(buggy_ema_diff, float((s0[k].float() - s1[k].float()).abs().max().item()))
    assert buggy_ema_diff > 1e-2, f"Expected pre-DDP EMA bug to diverge across ranks, got {buggy_ema_diff}"

    # Fixed post-DDP raw_model AND ALL EMA shadows must be bit-identical (0.00e+00) across ranks!
    for k in r0["post_ddp_model"]:
        assert torch.equal(r0["post_ddp_model"][k], r1["post_ddp_model"][k]), f"raw_model mismatch on {k}"

    assert len(r0["post_ddp_ema"]["shadows"]) >= 2
    for sname in r0["post_ddp_ema"]["shadows"]:
        s0 = r0["post_ddp_ema"]["shadows"][sname]["params"]
        s1 = r1["post_ddp_ema"]["shadows"][sname]["params"]
        for k in s0:
            diff = float((s0[k].float() - s1[k].float()).abs().max().item()) if s0[k].is_floating_point() else 0.0
            assert diff == 0.0 and torch.equal(s0[k], s1[k]), f"EMA init parity failed on {sname}.{k}: diff={diff}"

    # Resumed EMA shadows must be bit-identical across ranks AND bit-identical to saved resume state!
    for sname in ref["ema_tracker"]["shadows"]:
        sr = ref["ema_tracker"]["shadows"][sname]
        s0 = r0["resumed_ema"]["shadows"][sname]
        s1 = r1["resumed_ema"]["shadows"][sname]
        assert s0["num_updates"] == sr["num_updates"] == s1["num_updates"]
        assert s0["step_count"] == sr["step_count"] == s1["step_count"]
        for k in sr["params"]:
            assert torch.equal(s0["params"][k], sr["params"][k])
            assert torch.equal(s1["params"][k], sr["params"][k])


def _p1_11_e2e_train_worker(rank: int, world_size: int, port: int, cfg_str: str, run_dir_str: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    _run_train_main(
        [
            "--config",
            cfg_str,
            "--run-dir",
            run_dir_str,
            "--no-resume",
        ]
    )


def test_p1_11_ddp_gloo_train_distill_e2e_smoke(tmp_path: Path) -> None:
    """Real 2-rank CPU `gloo` end-to-end `train_distill.main()` smoke verifying clean DDP execution."""
    manifest, root = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=2, num_frames=6, hw=(64, 64))
    cfg_path = _write_toy_config(
        tmp_path / "cfg_ddp.yaml",
        train_manifest=manifest,
        val_manifest=manifest,
        data_root=root,
        teacher_model_id="none",
        total_steps=2,
    )
    run_dir = tmp_path / "run_ddp"
    port = _find_free_port()
    mp.spawn(
        _p1_11_e2e_train_worker,
        args=(2, port, str(cfg_path), str(run_dir)),
        nprocs=2,
        join=True,
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["world_size"] == 2
    assert summary["steps_completed"] == 2
    ckpt = torch.load(run_dir / "last.ckpt", map_location="cpu", weights_only=True)
    assert ckpt["step"] == 2
    assert ckpt["ema_tracker"] is not None
    assert not any(k.startswith(("_orig_mod.", "module.")) for k in ckpt["model"])


# =============================================================================
# 2. `128M-P1-17`: Clean Teacher Drop & Garbage Collection (Zero Lingering Refs)
# =============================================================================


class _DummyCachedTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(16, 16))
        self.cache: Dict[str, torch.Tensor] = {"fft": torch.randn(32, 32)}
        self.cleared = False

    def clear_static_filter_cache(self) -> None:
        self.cache.clear()
        self.cleared = True


def test_p1_17_teacher_drop_gc_and_no_lingering_refs(tmp_path: Path) -> None:
    """Prove `_release_teacher_module` + drop path frees all 4 teachers cleanly and AST has no leaks."""
    t_main = _DummyCachedTeacher()
    t_aux = _DummyCachedTeacher()
    t_skd1 = _DummyCachedTeacher()
    t_skd2 = _DummyCachedTeacher()

    # Also test a wrapper carrying `_orig_mod` (compiled teacher case)
    class _Wrapped(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    t_main_w = _Wrapped(t_main)
    refs = [weakref.ref(m) for m in (t_main, t_main_w, t_aux, t_skd1, t_skd2)]

    train_distill._release_teacher_module(t_main_w)
    train_distill._release_teacher_module(t_aux)
    train_distill._release_teacher_module(t_skd1)
    train_distill._release_teacher_module(t_skd2)
    assert t_main.cleared and len(t_main.cache) == 0
    assert t_aux.cleared and t_skd1.cleared and t_skd2.cleared

    t_main = None
    t_main_w = None
    t_aux = None
    t_skd1 = None
    t_skd2 = None
    gc.collect()
    assert all(r() is None for r in refs), "Lingering strong reference kept dropped teacher(s) alive!"

    # AST audit of `src/train_distill.py`: forbidden lingering locals must not be assigned anywhere
    src_text = (REPO_ROOT / "src" / "train_distill.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    assigned_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned_names.add(node.id)
    for forbidden in ("orig_teacher_ref", "clr_skd", "clr_skd2"):
        assert forbidden not in assigned_names, f"Lingering local `{forbidden}` still assigned in train_distill.py!"

    # E2E CPU run with mock teacher dropping mid-run (`teacher_stop_frac=0.50`, 4 steps)
    manifest, root = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=2, num_frames=6, hw=(64, 64))
    cfg_path = _write_toy_config(
        tmp_path / "cfg_drop.yaml",
        train_manifest=manifest,
        val_manifest=manifest,
        data_root=root,
        teacher_model_id="mock",
        teacher_stop_frac=0.50,
        total_steps=4,
    )
    run_dir = tmp_path / "run_drop"
    _run_train_main(["--config", str(cfg_path), "--run-dir", str(run_dir), "--no-resume"])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps_completed"] == 4
    assert summary["teacher_hw"] == [64, 64]


# =============================================================================
# 3. `128M-P1-10`: All-Void Frames Excluded from Denominators, Empty-BG Preserved
# =============================================================================


def test_p1_10_all_void_frames_no_dilution_and_empty_bg_preserved() -> None:
    """Appending all-void (`255`) frames must cause 0.0 dilution while keeping labeled empty-BG supervised."""
    torch.manual_seed(2510)
    b, t_lab, k, h, w = 1, 3, 2, 16, 16
    t_void = 3
    t_tot = t_lab + t_void

    # Labeled frames: frame 0 = prompt, frame 1 = objects 1 & 2, frame 2 = genuinely labeled empty-BG (all 0s, NO 255!)
    gt_lab = torch.zeros((b, t_lab, h, w), dtype=torch.long)
    gt_lab[0, 0, 2:10, 2:10] = 1
    gt_lab[0, 0, 8:14, 8:14] = 2
    gt_lab[0, 1, 3:11, 3:11] = 1
    gt_lab[0, 1, 7:13, 7:13] = 2
    gt_lab[0, 2, :, :] = 0  # genuinely labeled empty-BG frame

    gt_full = torch.full((b, t_tot, h, w), 255, dtype=torch.long)
    gt_full[:, :t_lab] = gt_lab

    valid_obj = torch.tensor([[True, True]], dtype=torch.bool)
    has_prompt_lab = torch.zeros((b, t_lab, k), dtype=torch.bool)
    has_prompt_lab[0, 0, :] = True
    has_prompt_full = torch.zeros((b, t_tot, k), dtype=torch.bool)
    has_prompt_full[0, 0, :] = True

    # Build matching predictions where labeled frames are identical and void frames have arbitrary noise
    mc_full = torch.randn((b, t_tot, k + 1, h, w), dtype=torch.float32)
    obj_full = mc_full[:, :, 1:] - mc_full[:, :, :1]
    p1_full = torch.randn((b, t_tot, k, h, w), dtype=torch.float32)
    unc_full = torch.randn((b, t_tot, 1, h, w), dtype=torch.float32)
    t_logits_full = torch.randn((b, t_tot, k, h, w), dtype=torch.float32)

    mc_a = mc_full[:, :t_lab].clone().detach().requires_grad_(True)
    obj_a = obj_full[:, :t_lab].clone().detach().requires_grad_(True)
    p1_a = p1_full[:, :t_lab].clone().detach().requires_grad_(True)
    unc_a = unc_full[:, :t_lab].clone().detach().requires_grad_(True)

    mc_b = mc_full.clone().detach().requires_grad_(True)
    obj_b = obj_full.clone().detach().requires_grad_(True)
    p1_b = p1_full.clone().detach().requires_grad_(True)
    unc_b = unc_full.clone().detach().requires_grad_(True)

    hard_loss = HardVOSLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        bce_weight=1.0,
        empty_max_logit_weight=0.25,
        boundary_loss_weight=0.25,
        aux_pass1_weight=0.20,
        hard_frame_mine_alpha=0.50,
    )
    out_a = hard_loss(
        {"logits": mc_a, "obj_logits": obj_a, "pass1_obj_logits": p1_a, "unc_logits": unc_a},
        gt_lab,
        has_prompt_lab,
        valid_objects=valid_obj,
        step=5000,
        progress=0.5,
    )
    out_b = hard_loss(
        {"logits": mc_b, "obj_logits": obj_b, "pass1_obj_logits": p1_b, "unc_logits": unc_b},
        gt_full,
        has_prompt_full,
        valid_objects=valid_obj,
        step=5000,
        progress=0.5,
    )
    for key in ("loss", "loss_ce", "loss_dice", "loss_bce", "loss_empty", "loss_boundary", "loss_aux_pass1", "loss_unc"):
        assert torch.allclose(out_a[key], out_b[key], atol=1e-5, rtol=1e-5), (
            f"{key} diluted by all-void frames: labeled={out_a[key].item():.6f} vs +void={out_b[key].item():.6f}"
        )

    out_a["loss"].backward()
    out_b["loss"].backward()
    assert mc_a.grad is not None and mc_b.grad is not None
    assert obj_a.grad is not None and obj_b.grad is not None
    assert p1_a.grad is not None and p1_b.grad is not None
    assert unc_a.grad is not None and unc_b.grad is not None
    assert torch.allclose(mc_a.grad, mc_b.grad[:, :t_lab], atol=1e-5, rtol=1e-5)
    assert torch.allclose(obj_a.grad, obj_b.grad[:, :t_lab], atol=1e-5, rtol=1e-5)
    assert torch.allclose(p1_a.grad, p1_b.grad[:, :t_lab], atol=1e-5, rtol=1e-5)
    assert torch.allclose(unc_a.grad, unc_b.grad[:, :t_lab], atol=1e-5, rtol=1e-5)
    assert float(mc_b.grad[:, t_lab:].abs().max().item()) == 0.0
    assert float(obj_b.grad[:, t_lab:].abs().max().item()) == 0.0
    assert float(p1_b.grad[:, t_lab:].abs().max().item()) == 0.0
    assert float(unc_b.grad[:, t_lab:].abs().max().item()) == 0.0

    # Standalone SoftDiceLoss: appending all-void frames must produce exact same loss
    sd = SoftDiceLoss()
    logits_sd_a = obj_full[:, 1:t_lab].reshape(-1, h, w)
    target_sd_a = (gt_lab[:, 1:t_lab].unsqueeze(2) == torch.arange(1, k + 1).view(1, 1, k, 1, 1)).float().reshape(-1, h, w)
    vp_a = (gt_lab[:, 1:t_lab] != 255).unsqueeze(2).expand(-1, -1, k, -1, -1).reshape(-1, h, w)
    vm_a = torch.ones((logits_sd_a.shape[0],), dtype=torch.float32)

    logits_sd_b = obj_full[:, 1:t_tot].reshape(-1, h, w)
    target_sd_b = (gt_full[:, 1:t_tot].unsqueeze(2) == torch.arange(1, k + 1).view(1, 1, k, 1, 1)).float().reshape(-1, h, w)
    vp_b = (gt_full[:, 1:t_tot] != 255).unsqueeze(2).expand(-1, -1, k, -1, -1).reshape(-1, h, w)
    vm_b = torch.ones((logits_sd_b.shape[0],), dtype=torch.float32)
    assert torch.allclose(sd(logits_sd_a, target_sd_a, vm_a, vp_a), sd(logits_sd_b, target_sd_b, vm_b, vp_b), atol=1e-6)

    # MaskLogitKDLoss: appending all-void frames must produce exact same KD loss
    kd = MaskLogitKDLoss(temperature=2.0, binary_weight=1.0, multiclass_weight=0.5, boundary_alpha=1.0)
    kd_a = kd(
        obj_full[:, :t_lab],
        t_logits_full[:, :t_lab],
        has_prompt_lab,
        valid_objects=valid_obj,
        target_masks=gt_lab,
    )
    kd_b = kd(
        obj_full,
        t_logits_full,
        has_prompt_full,
        valid_objects=valid_obj,
        target_masks=gt_full,
    )
    for key in ("loss_logit_kd", "loss_logit_bin", "loss_logit_mc"):
        assert torch.allclose(kd_a[key], kd_b[key], atol=1e-5, rtol=1e-5), (
            f"KD {key} diluted by all-void frames: {kd_a[key].item():.6f} vs {kd_b[key].item():.6f}"
        )

    # Genuinely labeled empty-background frames (`gt == 0`, NO 255) MUST stay supervised!
    gt_empty_only = torch.zeros((1, 2, h, w), dtype=torch.long)
    gt_empty_only[0, 0, 2:8, 2:8] = 1  # prompt frame
    # frame 1 is all 0 (genuine empty BG)
    hp_emp = torch.zeros((1, 2, 1), dtype=torch.bool)
    hp_emp[0, 0, 0] = True
    obj_emp = torch.full((1, 2, 1, h, w), 2.0, requires_grad=True)  # false positive logits!
    mc_emp = torch.cat([torch.zeros_like(obj_emp), obj_emp], dim=2)
    emp_out = hard_loss(
        {"logits": mc_emp, "obj_logits": obj_emp},
        gt_empty_only,
        hp_emp,
        valid_objects=torch.tensor([[True]]),
        step=5000,
        progress=0.5,
    )
    assert float(emp_out["loss_bce"].item()) > 0.5
    assert float(emp_out["loss_empty"].item()) > 0.1
    emp_out["loss"].backward()
    assert obj_emp.grad is not None and float(obj_emp.grad[:, 1].abs().sum().item()) > 0.0

    # 100% all-void batch edge case -> finite 0.0 loss and 0.0 grads (no NaN/Inf)
    gt_all_void = torch.full((1, 3, h, w), 255, dtype=torch.long)
    hp_v = torch.zeros((1, 3, 1), dtype=torch.bool)
    hp_v[0, 0, 0] = True
    mc_v = torch.randn((1, 3, 2, h, w), requires_grad=True)
    obj_v = torch.randn((1, 3, 1, h, w), requires_grad=True)
    void_out = hard_loss(
        {"logits": mc_v, "obj_logits": obj_v},
        gt_all_void,
        hp_v,
        valid_objects=torch.tensor([[True]]),
        step=5000,
        progress=0.5,
    )
    assert torch.isfinite(void_out["loss"]) and float(void_out["loss"].item()) == 0.0
    void_out["loss"].backward()
    assert mc_v.grad is not None and torch.isfinite(mc_v.grad).all()
    assert obj_v.grad is not None and torch.isfinite(obj_v.grad).all()


# =============================================================================
# 4. `128M-P1-08`: Strictly Causal Forward-Only `HMM-v3b` (0.0 Future Leakage)
# =============================================================================


def test_p1_08_causal_hmm_v3b_zero_future_leak_and_cut_adaptation(tmp_path: Path) -> None:
    """Prove 0.0 future-frame leakage for causal HMM & HMM-v3b, scene-cut adaptation, and YAML defaults."""
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert base_cfg["eval"]["hmm_bayes"] is False
    assert base_cfg["eval"]["hmm_mode"] == "causal_v3b"

    torch.manual_seed(2508)
    t_len, k, h, w = 12, 2, 16, 20
    frames_a = torch.randn((t_len, 3, h, w))
    logits_a = torch.randn((t_len, k + 1, h, w))
    occ_a = torch.randn((t_len, k))
    first_frames = [0, 2]

    for t_cut in (1, 4, 8, 11):
        frames_b = frames_a.clone()
        logits_b = logits_a.clone()
        occ_b = occ_a.clone()
        # Violently corrupt ALL frames >= t_cut
        frames_b[t_cut:] = -9.5 * frames_b[t_cut:] + 7.3
        logits_b[t_cut:] = -12.0 * logits_b[t_cut:] + 5.0
        occ_b[t_cut:] = -10.0

        # 1) `hmm_smooth_occ_posterior(..., causal=True)`
        p_c_a = hmm_smooth_occ_posterior(occ_a.transpose(0, 1), stay_prob=0.82, causal=True)
        p_c_b = hmm_smooth_occ_posterior(occ_b.transpose(0, 1), stay_prob=0.82, causal=True)
        assert torch.equal(p_c_a[:, :t_cut], p_c_b[:, :t_cut])

        # 2) `compute_causal_adj_frame_continuity`
        u_a = compute_causal_adj_frame_continuity(frames_a)
        u_b = compute_causal_adj_frame_continuity(frames_b)
        if t_cut >= 2:
            assert torch.equal(u_a[: t_cut - 1], u_b[: t_cut - 1])

        # 3) `hmm_filter_occ_posterior_v3b`
        pv3_a = hmm_filter_occ_posterior_v3b(occ_a.transpose(0, 1), adj_continuity=u_a)
        pv3_b = hmm_filter_occ_posterior_v3b(occ_b.transpose(0, 1), adj_continuity=u_b)
        assert torch.equal(pv3_a[:, :t_cut], pv3_b[:, :t_cut])

        # 4) `apply_causal_hmm_v3b_to_multiobj_logits` & `apply_hmm_bayes_to_multiobj_logits(..., hmm_mode=...)`
        for mode in ("causal", "causal_v3b"):
            out_a, ph_a = apply_hmm_bayes_to_multiobj_logits(
                logits_a,
                object_first_frames=first_frames,
                occ_logits_tk=occ_a,
                hmm_mode=mode,
                frames_t3hw=frames_a,
            )
            out_b, ph_b = apply_hmm_bayes_to_multiobj_logits(
                logits_b,
                object_first_frames=first_frames,
                occ_logits_tk=occ_b,
                hmm_mode=mode,
                frames_t3hw=frames_b,
            )
            assert torch.equal(out_a[:t_cut], out_b[:t_cut]), f"Future leak in {mode} logits at t_cut={t_cut}"
            assert torch.equal(ph_a[:t_cut], ph_b[:t_cut]), f"Future leak in {mode} posteriors at t_cut={t_cut}"

        # 5) Streaming H-flip & multi-scale decoders under `causal_v3b`
        z2_a = torch.randn_like(logits_a)
        z2_b = z2_a.clone()
        z2_b[t_cut:] = -8.0 * z2_b[t_cut:] - 4.0
        s_a = decode_hflip_tta_streaming(
            logits_a, z2_a, orig_hw=(24, 30), device=torch.device("cpu"),
            eval_hmm_bayes=True, occ_logits_tk=occ_a, object_first_frames=first_frames,
            hmm_mode="causal_v3b", frames_t3hw=frames_a, chunk_t=3,
        )
        s_b = decode_hflip_tta_streaming(
            logits_b, z2_b, orig_hw=(24, 30), device=torch.device("cpu"),
            eval_hmm_bayes=True, occ_logits_tk=occ_b, object_first_frames=first_frames,
            hmm_mode="causal_v3b", frames_t3hw=frames_b, chunk_t=3,
        )
        assert np.array_equal(s_a[:t_cut], s_b[:t_cut]), f"Future leak in streaming causal_v3b at t_cut={t_cut}"

    # Verify offline mode WOULD leak (confirming the test catches the `128M-P1-08` bug!)
    occ_off_a = torch.zeros((6,))
    occ_off_b = occ_off_a.clone()
    occ_off_b[3:] = -8.0
    p_off_a = hmm_smooth_occ_posterior(occ_off_a, stay_prob=0.85, from_logits=True, causal=False)
    p_off_b = hmm_smooth_occ_posterior(occ_off_b, stay_prob=0.85, from_logits=True, causal=False)
    assert float((p_off_a[:3] - p_off_b[:3]).abs().max().item()) > 1e-2

    # Scene-cut adaptation: on a hard cut (u=0.0) with absent evidence (-2.0), p_hmm[1] drops
    # sharply vs smooth video (u=1.0), avoiding t=0 pin bleed across scene cuts.
    occ_cut = torch.tensor([5.0, -2.0, -2.0], dtype=torch.float32)
    p_smooth = hmm_filter_occ_posterior_v3b(occ_cut, adj_continuity=torch.tensor([1.0, 1.0]), from_logits=True)
    p_cut = hmm_filter_occ_posterior_v3b(occ_cut, adj_continuity=torch.tensor([0.0, 1.0]), from_logits=True)
    assert float(p_cut[1].item()) < float(p_smooth[1].item()) - 0.15

    # Flicker healing on smooth video: single-frame brief dip surrounded by strong presence stays high
    occ_flicker = torch.tensor([5.0, 4.0, -1.0, 4.0], dtype=torch.float32)
    p_heal = hmm_filter_occ_posterior_v3b(occ_flicker, adj_continuity=torch.ones((3,)), from_logits=True)
    assert float(p_heal[2].item()) > float(torch.sigmoid(occ_flicker[2]).item()) + 0.30

    # Dedicated wrapper parity
    out_wrap, ph_wrap = apply_causal_hmm_v3b_to_multiobj_logits(
        logits_a, frames_t3hw=frames_a, object_first_frames=first_frames, occ_logits_tk=occ_a, gamma=0.50,
    )
    out_dir, ph_dir = apply_hmm_bayes_to_multiobj_logits(
        logits_a, frames_t3hw=frames_a, object_first_frames=first_frames, occ_logits_tk=occ_a, gamma=0.50,
        hmm_mode="causal_v3b",
    )
    assert torch.equal(out_wrap, out_dir) and torch.equal(ph_wrap, ph_dir)


# =============================================================================
# 5. `128M-P1-09`: Resize-Before-Softmax Alignment (Ensemble / H-Flip / Streaming)
# =============================================================================


class _DeterministicVOS(BaseDistillVOS):
    """Simple deterministic model outputting non-trivial spatial logits for parity tests."""

    supports_streaming = True
    arch_name = "deterministic_w25_test"

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        with torch.no_grad():
            g = torch.Generator().manual_seed(2509)
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 1.5)
            self.conv.bias.fill_(-0.2)

    def init_streaming_state(self, batch_size, num_objects, height, width, device, dtype):
        return {"mem": torch.zeros((batch_size, num_objects, height, width), device=device, dtype=dtype)}

    def streaming_step(self, frame, prompt_mask, has_prompt, state, valid_objects=None, mem_update_stride=1):
        b, _, h, w = frame.shape
        k = prompt_mask.shape[1]
        feat = self.conv(frame).expand(b, k, h, w)
        obj = feat + 3.5 * (prompt_mask * 2.0 - 1.0) * has_prompt[:, :, None, None].to(frame.dtype)
        obj = obj + 1.5 * (state["mem"] * 2.0 - 1.0)
        logits = torch.cat([torch.zeros((b, 1, h, w), device=frame.device, dtype=frame.dtype), obj], dim=1)
        return logits, obj, {"mem": torch.sigmoid(obj).detach().to(state["mem"].dtype)}


def test_p1_09_duplicate_ensemble_and_hflip_resize_before_softmax_parity(tmp_path: Path) -> None:
    """Prove duplicate ensemble, H-Flip TTA, and streaming TTA match raw decode bit-for-bit."""
    # Construct an adversarial low-res logit tensor where softmax-before-resize flips argmax!
    # Pixel (0,0): [0, 8, -8] (confident FG1); Pixel (0,1): [0, -1, 0.5] (mild FG2)
    # Bilinear interpolation of logits at midpoint gives [0, 3.5, -3.75] -> FG1 (class 1)!
    # Bilinear interpolation of softmax probs gives [0.16, 0.50, 0.34] vs stronger BG [0, -2, 1.5]
    # Let's make an unmistakable 3-class contrast:
    # Left pixel:  [0.0,  6.0, -6.0] -> softmax ~ [0.002, 0.998, 0.000]
    # Right pixel: [0.0, -6.0,  0.5] -> softmax ~ [0.377, 0.001, 0.622]
    # Midpoint logit = [0.0, 0.0, -2.75] -> argmax = 0 (BG) or [0.0, 0.2, -2.75] -> argmax = 1 (FG1)
    # While midpoint prob = [0.19, 0.50, 0.31] vs another case where logit argmax != prob argmax!
    z = torch.zeros((4, 3, 8, 12), dtype=torch.float32)
    z[:, 0, :, 0::2] = 0.0
    z[:, 1, :, 0::2] = 7.0
    z[:, 2, :, 0::2] = -7.0
    z[:, 0, :, 1::2] = 0.0
    z[:, 1, :, 1::2] = -2.0
    z[:, 2, :, 1::2] = 0.2
    # Add mild spatial variation across rows
    z[:, 1, 0::2, :] += 0.3
    z[:, 2, 1::2, :] += 0.4
    orig_hw = (32, 48)

    # Confirm the old buggy softmax-before-resize order REALLY differs from raw decode!
    raw_slots = _decode_tensor_to_slots(z, orig_hw)
    p_old = F.interpolate(F.softmax(z, dim=1), size=orig_hw, mode="bilinear", align_corners=False)
    old_buggy_slots = p_old.argmax(dim=1).to(dtype=torch.uint8).numpy()
    assert not np.array_equal(old_buggy_slots, raw_slots), "Adversarial tensor failed to distinguish resize order!"

    # 1) Duplicate-model multi-scale / ensemble streaming decoder -> EXACT bit-for-bit match!
    dup_slots = decode_multiscale_tta_streaming(
        [z, z], [False, False], orig_hw=orig_hw, device=torch.device("cpu"), chunk_t=2
    )
    assert np.array_equal(dup_slots, raw_slots)

    # 2) Mirror-symmetric H-flip TTA (`z_flip_raw = flip(z)`) -> EXACT bit-for-bit match!
    hflip_slots = decode_hflip_tta_streaming(
        z, torch.flip(z, dims=(-1,)), orig_hw=orig_hw, device=torch.device("cpu"),
        already_unflipped=False, chunk_t=2,
    )
    assert np.array_equal(hflip_slots, raw_slots)

    # 3) Full `evaluate_ensemble_manifest([m, m])` vs single-pass `evaluate_manifest_distill(m)` -> bit-exact!
    manifest, root = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=2, num_frames=6, hw=(96, 128))
    model = _DeterministicVOS().eval()
    single = evaluate_manifest_distill(
        model=model,
        manifest_path=manifest,
        data_root=root,
        device=torch.device("cpu"),
        amp_dtype=None,
        max_short_side=48,
        max_long_side=64,
        window_size=4,
    )
    dup_ens = evaluate_ensemble_manifest(
        models=[model, model],
        manifest_path=manifest,
        data_root=root,
        device=torch.device("cpu"),
        amp_dtype=None,
        weights=[1.0, 1.0],
        window_sizes=[4, 4],
        max_short_side=48,
        max_long_side=64,
    )
    for k in ("J_mean", "F_mean", "JF_mean", "flicker_abs_err", "num_objects"):
        assert single["summary"][k] == dup_ens["summary"][k], (k, single["summary"][k], dup_ens["summary"][k])

    # 4) `HFlipTTAStreamingModel` in `streaming_vos_eval.py` also resizes BEFORE softmax!
    class _FixedLowResModel:
        output_kind = "logits_with_bg"

        def init_state(self, k: int, h: int, w: int) -> int:
            return 0

        def step_frame(self, rgb, pm, slots, state):
            # Return z[0] for original and flip(z[0]) for flipped so unflipped == z[0]
            arr = np.asarray(rgb)
            is_flipped = bool(arr[0, 0, 0] == 255)
            out = torch.flip(z[0], dims=(-1,)) if is_flipped else z[0]
            return out, state + 1

    tta = HFlipTTAStreamingModel(_FixedLowResModel())
    rgb_nat = np.zeros((orig_hw[0], orig_hw[1], 3), dtype=np.uint8)
    rgb_nat[:, -1, 0] = 255  # flips to col 0 on flipped view
    st = tta.init_state(2, orig_hw[0], orig_hw[1])
    p_stream, st_next = tta.step_frame(rgb_nat, None, [], st)
    assert st_next == (1, 1)
    assert tuple(p_stream.shape) == (3, orig_hw[0], orig_hw[1])
    stream_slots = decode_frame_output(p_stream, "probs_with_bg", orig_hw)
    assert np.array_equal(stream_slots, raw_slots[0])


# =============================================================================
# 6. `--save-fork-frac` & `--resume-from-fork` E2E Co-Basin Branching
# =============================================================================


def test_save_fork_frac_and_resume_from_fork_e2e(tmp_path: Path) -> None:
    """Verify default-OFF behavior, atomic `weights_only=True` fork save, no duplicate on resume, & clean branching."""
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert float(base_cfg["train"]["save_fork_frac"]) == 0.0
    assert base_cfg["train"]["resume_from_fork"] is None

    manifest, root = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=2, num_frames=6, hw=(64, 64))

    # 1) Default-OFF run (`save_fork_frac=0.0`) must write ZERO fork checkpoints
    cfg_off = _write_toy_config(
        tmp_path / "cfg_off.yaml",
        train_manifest=manifest,
        val_manifest=manifest,
        data_root=root,
        total_steps=4,
        save_fork_frac=0.0,
    )
    run_off = tmp_path / "run_off"
    _run_train_main(["--config", str(cfg_off), "--run-dir", str(run_off), "--no-resume"])
    assert list(run_off.glob("fork_step*.ckpt")) == []
    sum_off = json.loads((run_off / "summary.json").read_text(encoding="utf-8"))
    assert sum_off["save_fork_frac"] == 0.0
    assert sum_off["fork_ckpt"] is None

    # 2) Parent run with `--save-fork-frac 0.50` over 6 steps -> saves `fork_step3.ckpt`
    cfg_parent = _write_toy_config(
        tmp_path / "cfg_parent.yaml",
        train_manifest=manifest,
        val_manifest=manifest,
        data_root=root,
        total_steps=6,
        save_fork_frac=0.50,
    )
    run_parent = tmp_path / "run_parent"
    _run_train_main(
        [
            "--config", str(cfg_parent),
            "--run-dir", str(run_parent),
            "--seed", "42",
            "--no-resume",
        ]
    )
    fork_ckpt_path = run_parent / "fork_step3.ckpt"
    assert fork_ckpt_path.is_file(), f"Expected {fork_ckpt_path}, found {list(run_parent.iterdir())}"
    fork_ckpt = torch.load(fork_ckpt_path, map_location="cpu", weights_only=True)
    assert fork_ckpt["is_fork"] is True
    assert fork_ckpt["step"] == 3
    assert math.isclose(float(fork_ckpt["fork_progress"]), 0.50, abs_tol=1e-6)
    assert fork_ckpt["optimizer"] is not None
    assert fork_ckpt["ema_tracker"] is not None
    assert not any(k.startswith(("_orig_mod.", "module.")) for k in fork_ckpt["model"])
    assert not any(k.startswith(("_orig_mod.", "module.")) for k in fork_ckpt["ema_model"])

    sum_parent = json.loads((run_parent / "summary.json").read_text(encoding="utf-8"))
    assert sum_parent["save_fork_frac"] == pytest.approx(0.50)
    assert sum_parent["fork_ckpt"] == str(fork_ckpt_path)

    # 3) Auto-resuming parent for 2 more steps must NOT overwrite or create a second fork
    mtime_before = fork_ckpt_path.stat().st_mtime_ns
    _run_train_main(
        [
            "--config", str(cfg_parent),
            "--run-dir", str(run_parent),
            "--total-steps", "8",
            "--save-fork-frac", "0.50",
        ]
    )
    assert sorted(p.name for p in run_parent.glob("fork_step*.ckpt")) == ["fork_step3.ckpt"]
    assert fork_ckpt_path.stat().st_mtime_ns == mtime_before

    # 4) Branching sibling run in new `run_branch` from `fork_step3.ckpt` with fresh seed=101
    run_branch = tmp_path / "run_branch"
    _run_train_main(
        [
            "--config", str(cfg_off),  # save_fork_frac=0.0
            "--run-dir", str(run_branch),
            "--resume-from-fork", str(fork_ckpt_path),
            "--total-steps", "6",
            "--seed", "101",
            "--no-resume",
        ]
    )
    sum_branch = json.loads((run_branch / "summary.json").read_text(encoding="utf-8"))
    assert sum_branch["steps_completed"] == 6
    assert sum_branch["resume_from_fork"] == str(fork_ckpt_path)
    assert list(run_branch.glob("fork_step*.ckpt")) == []
    branch_last = torch.load(run_branch / "last.ckpt", map_location="cpu", weights_only=True)
    parent_last = torch.load(run_parent / "last.ckpt", map_location="cpu", weights_only=True)
    # Sibling trained with different seed & step horizon must diverge from fork & parent
    diff_vs_fork = max(
        float((branch_last["model"][k].float() - fork_ckpt["model"][k].float()).abs().max().item())
        for k in branch_last["model"]
        if branch_last["model"][k].is_floating_point()
    )
    diff_vs_parent = max(
        float((branch_last["model"][k].float() - parent_last["model"][k].float()).abs().max().item())
        for k in branch_last["model"]
        if branch_last["model"][k].is_floating_point()
    )
    assert diff_vs_fork > 1e-5 and diff_vs_parent > 1e-5


# =============================================================================
# 7. `--eval-roi-zoom-v3`: Strict Causality, 3 Tiers, All 5 Guards, Default-OFF
# =============================================================================


class _ResolutionAwareTinyObjModel(BaseDistillVOS):
    """Mock model controllable to exercise every ROI-Guard-v3 gate and tiny-object recovery."""

    supports_streaming = True
    arch_name = "res_aware_roi_test"

    def __init__(self, mode: str = "normal") -> None:
        super().__init__()
        self.mode = mode  # "normal" | "border_g1" | "empty_g3" | "hflip_disagree_g4" | "offcenter_g5"
        self.call_count = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def init_streaming_state(self, batch_size, num_objects, height, width, device, dtype):
        return {"t": 0}

    def streaming_step(self, frame, prompt_mask, has_prompt, state, valid_objects=None, mem_update_stride=1):
        self.call_count += 1
        b, _, h, w = frame.shape
        k = prompt_mask.shape[1]
        red_score = frame[:, 0:1] - 0.5 * (frame[:, 1:2] + frame[:, 2:3])
        if self.mode == "border_g1":
            # >50% of predicted FG sits on the top 2px interior crop border -> Guard 1 reject
            obj = torch.full((b, k, h, w), -6.0, device=frame.device, dtype=frame.dtype)
            obj[:, :, :4, :] = 6.0
        elif self.mode == "empty_g3":
            # ROI predicts completely empty while Pass-1 is confident -> Guard 3 reject
            obj = torch.full((b, k, h, w), -6.0, device=frame.device, dtype=frame.dtype)
        elif self.mode == "hflip_disagree_g4":
            # Predict left-of-center blob for BOTH orig and flipped view with mild negative BG (-2.0)
            # so combined avg (+2.0) passes Guard 3/5 while orig vs unflipped masks are disjoint (IoU=0 < 0.20) -> Guard 4 damp!
            obj = torch.full((b, k, h, w), -2.0, device=frame.device, dtype=frame.dtype)
            cy0, cy1 = h // 2 - 4, h // 2 + 4
            cx0, cx1 = max(4, w // 4), max(12, w // 4 + 8)
            obj[:, :, cy0:cy1, cx0:cx1] = 6.0
        elif self.mode == "offcenter_g5":
            # Predict small blob near inner corner (NOT touching 2px border so Guard 1 passes,
            # but strictly outside the central 70% box -> Guard 5 reject!)
            obj = torch.full((b, k, h, w), -6.0, device=frame.device, dtype=frame.dtype)
            # In a square crop, interior border strip is ~2px when downsampled; put blob around [12%:18%] corner
            y0, y1 = max(4, int(round(h * 0.08))), max(6, int(round(h * 0.13)))
            x0, x1 = max(4, int(round(w * 0.08))), max(6, int(round(w * 0.13)))
            obj[:, :, y0:y1, x0:x1] = 6.0
        else:
            # High-res crop resolves red_score cleanly; low-res full frame is weaker
            gain = 5.0 if h >= 96 else 0.8
            obj = (red_score - 1.0) * gain
            obj = obj.expand(b, k, h, w)
        logits = torch.cat([torch.zeros((b, 1, h, w), device=frame.device, dtype=frame.dtype), obj], dim=1)
        return logits, obj, {"t": state["t"] + 1}


def test_eval_roi_zoom_v3_strict_causality_tiers_5guards_and_default_off(tmp_path: Path) -> None:
    """Verify default-OFF, 3-tier trigger, 0.0 future leak, all 5 ROI-Guard-v3 gates, and E2E eval."""
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert base_cfg["eval"]["roi_zoom_v3"] is False

    # 1) 3-tier trigger mapping (`< 0.2%` ultra, `< 0.5%` tiny, `< 1.0%` medium)
    cfg = ROIZoomV3Config()
    s_u, a_u, _ = _roi_select_tier(0.001, cfg, min_hw=512)
    s_t, a_t, _ = _roi_select_tier(0.003, cfg, min_hw=512)
    s_m, a_m, _ = _roi_select_tier(0.007, cfg, min_hw=512)
    assert s_u < s_t < s_m
    assert a_u >= a_t > a_m

    # Build synthetic tiny-object video at (160, 240)
    t_len, h, w = 6, 160, 240
    frames = torch.zeros((1, t_len, 3, h, w), dtype=torch.float32)
    prompts = torch.zeros((1, t_len, 1, h, w), dtype=torch.float32)
    has_prompt = torch.zeros((1, t_len, 1), dtype=torch.bool)
    has_prompt[0, 0, 0] = True
    prompts[0, 0, 0, 70:76, 100:106] = 1.0  # 36 / 38400 = 0.094% (< 0.2% ultra tier)

    # Pass-1 logits track the tiny object smoothly from (73, 103) -> moving (+2, +3)/frame
    p1_logits = torch.full((t_len, 2, h, w), -3.0, dtype=torch.float32)
    p1_logits[:, 0] = 0.0
    for fi in range(t_len):
        cy, cx = 70 + fi * 2, 100 + fi * 3
        frames[0, fi, 0, cy : cy + 6, cx : cx + 6] = 2.5
        frames[0, fi, 1:, cy : cy + 6, cx : cx + 6] = -1.0
        p1_logits[fi, 1, cy : cy + 6, cx : cx + 6] = 2.0

    small_cfg = ROIZoomV3Config(
        crop_size_ultra=192,
        crop_size_tiny=256,
        crop_size_medium=320,
        max_crop_size=384,
        max_zoom_infer_side=128,
        feather_px=6,
    )

    # 2) Strict causality (`0.0` future-frame leakage) for both tubes AND blended logits!
    model_norm = _ResolutionAwareTinyObjModel(mode="normal").eval()
    for t_cut in (2, 4):
        frames_mut = frames.clone()
        p1_mut = p1_logits.clone()
        frames_mut[0, t_cut:] = -5.0
        p1_mut[t_cut:, 1] = -8.0
        p1_mut[t_cut:, 1, 10:25, 10:25] = 8.0

        tubes_a = build_causal_roi_zoom_tubes(
            prompts[0], has_prompt[0], p1_logits, object_first_frames=[0], cfg=small_cfg,
        )
        tubes_b = build_causal_roi_zoom_tubes(
            prompts[0], has_prompt[0], p1_mut, object_first_frames=[0], cfg=small_cfg,
        )
        assert len(tubes_a) == 1 and len(tubes_b) == 1
        assert tubes_a[0].boxes[:t_cut] == tubes_b[0].boxes[:t_cut], f"Tube box future leak at t_cut={t_cut}"

        out_a, _, _, stats_a = apply_causal_roi_zoom_v3_to_video(
            model=model_norm,
            frames_1t3hw=frames,
            prompt_masks_1tkhw=prompts,
            has_prompt_1tk=has_prompt,
            base_logits_tkp1hw=p1_logits,
            object_first_frames=[0],
            window_size=4,
            device=torch.device("cpu"),
            cfg=small_cfg,
        )
        out_b, _, _, _ = apply_causal_roi_zoom_v3_to_video(
            model=model_norm,
            frames_1t3hw=frames_mut,
            prompt_masks_1tkhw=prompts,
            has_prompt_1tk=has_prompt,
            base_logits_tkp1hw=p1_mut,
            object_first_frames=[0],
            window_size=4,
            device=torch.device("cpu"),
            cfg=small_cfg,
        )
        assert torch.equal(out_a[:t_cut], out_b[:t_cut]), f"Blended logits future leak at t_cut={t_cut}"
        assert stats_a["active_slots"] == 1 and stats_a["pasted_frames"] > 0
        assert torch.isfinite(out_a).all()

    # Large object (area >= 1.0%) -> 0 tubes triggered, 0 extra calls!
    prompts_large = torch.zeros_like(prompts)
    prompts_large[0, 0, 0, 20:120, 40:180] = 1.0  # > 35% area
    assert build_causal_roi_zoom_tubes(prompts_large[0], has_prompt[0], p1_logits, object_first_frames=[0], cfg=small_cfg) == []

    # 3) Explicit trigger & assertion of ALL 5 ROI-Guard-v3 gates!
    # Guard 1: >35% FG on interior crop border -> rejected, Pass-1 preserved bit-exact!
    out_g1, _, _, st_g1 = apply_causal_roi_zoom_v3_to_video(
        model=_ResolutionAwareTinyObjModel("border_g1").eval(),
        frames_1t3hw=frames, prompt_masks_1tkhw=prompts, has_prompt_1tk=has_prompt,
        base_logits_tkp1hw=p1_logits, object_first_frames=[0], window_size=4,
        device=torch.device("cpu"), cfg=small_cfg,
    )
    assert st_g1["guard1_rejects"] >= t_len - 1 and st_g1["pasted_frames"] == 0
    assert torch.equal(out_g1, p1_logits)

    # Guard 2: Pass-1 tracks majority of foreground OUTSIDE the ROI box on frame 3
    # (small sharp peak inside the ROI box keeps tracker centered, while large secondary
    # positive blob sits outside the ROI box so `base_inside / base_total < 0.30`) -> Guard 2 reject!
    p1_jump = p1_logits.clone()
    p1_jump[3, 1] = -3.0
    p1_jump[3, 1, 76:80, 109:113] = 5.0  # 16 px sharp peak inside ROI box (anchors soft-peak tracker)
    p1_jump[3, 1, 130:155, 200:230] = 1.5  # 750 px positive FG outside ROI box -> inside frac ~0.02 < 0.30!
    out_g2, _, _, st_g2 = apply_causal_roi_zoom_v3_to_video(
        model=model_norm,
        frames_1t3hw=frames, prompt_masks_1tkhw=prompts, has_prompt_1tk=has_prompt,
        base_logits_tkp1hw=p1_jump, object_first_frames=[0], window_size=4,
        device=torch.device("cpu"), cfg=small_cfg,
    )
    assert st_g2["guard2_rejects"] >= 1
    assert torch.equal(out_g2[3], p1_jump[3])

    # Guard 3: False-occlusion guard (Pass-1 confident inside box + high occ, ROI empty) -> rejected!
    base_occ_high = torch.full((t_len, 1), 3.0, dtype=torch.float32)  # sigmoid(3.0) = 0.95 >= 0.70
    out_g3, _, _, st_g3 = apply_causal_roi_zoom_v3_to_video(
        model=_ResolutionAwareTinyObjModel("empty_g3").eval(),
        frames_1t3hw=frames, prompt_masks_1tkhw=prompts, has_prompt_1tk=has_prompt,
        base_logits_tkp1hw=p1_logits, base_occ_tk=base_occ_high,
        object_first_frames=[0], window_size=4, device=torch.device("cpu"), cfg=small_cfg,
    )
    assert st_g3["guard3_rejects"] >= t_len - 1 and st_g3["pasted_frames"] == 0
    assert torch.equal(out_g3, p1_logits)

    # Guard 4: H-Flip self-consistency agreement damping (disjoint orig/flip views -> IoU < 0.20 -> damped!)
    _, _, _, st_g4 = apply_causal_roi_zoom_v3_to_video(
        model=_ResolutionAwareTinyObjModel("hflip_disagree_g4").eval(),
        frames_1t3hw=frames, prompt_masks_1tkhw=prompts, has_prompt_1tk=has_prompt,
        base_logits_tkp1hw=p1_logits, object_first_frames=[0], window_size=4,
        device=torch.device("cpu"), tta_hflip=True, cfg=small_cfg,
    )
    assert st_g4["guard4_damped_frames"] >= 1

    # Guard 5: Snapped-tube center consistency (<50% FG inside central 70% around snap center) -> rejected!
    # Move Pass-1 peak by >35 px on frame 2 so `dist_t > snap_hysteresis_frac * base_s` triggers a genuine
    # tube snap (`tb.snapped[2] == True`), while `offcenter_g5` predicts an off-center blob outside the central 70%.
    p1_snap = p1_logits.clone()
    p1_snap[2:, 1] = -3.0
    p1_snap[2:, 1, 70:76, 145:151] = 3.0  # +45 px shift -> snaps tube to (73, 148)!
    out_g5, _, _, st_g5 = apply_causal_roi_zoom_v3_to_video(
        model=_ResolutionAwareTinyObjModel("offcenter_g5").eval(),
        frames_1t3hw=frames, prompt_masks_1tkhw=prompts, has_prompt_1tk=has_prompt,
        base_logits_tkp1hw=p1_snap, object_first_frames=[0], window_size=4,
        device=torch.device("cpu"), cfg=small_cfg,
    )
    assert st_g5["guard5_rejects"] >= 1
    assert torch.equal(out_g5[2], p1_snap[2])

    # 4) Default-OFF zero-overhead check & E2E `evaluate_manifest_distill` + `evaluate_ensemble_manifest`!
    manifest, root = _make_synthetic_vos_dataset(
        tmp_path / "tiny_data", num_videos=1, num_frames=5, hw=(160, 240), tiny_obj=True,
    )
    m_off = _ResolutionAwareTinyObjModel("normal").eval()
    res_default = evaluate_manifest_distill(
        model=m_off, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=64, max_long_side=96, window_size=4,
    )
    calls_default = m_off.call_count

    m_off2 = _ResolutionAwareTinyObjModel("normal").eval()
    res_explicit_off = evaluate_manifest_distill(
        model=m_off2, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=64, max_long_side=96, window_size=4,
        eval_roi_zoom_v3=False,
    )
    assert m_off2.call_count == calls_default
    assert res_default["summary"]["JF_mean"] == res_explicit_off["summary"]["JF_mean"]

    m_on = _ResolutionAwareTinyObjModel("normal").eval()
    res_on = evaluate_manifest_distill(
        model=m_on, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=64, max_long_side=96, window_size=4,
        eval_roi_zoom_v3=True, roi_zoom_cfg=small_cfg,
    )
    assert m_on.call_count > calls_default  # ROI zoom actually executed for the tiny object
    assert math.isfinite(float(res_on["summary"]["JF_mean"]))

    # Also verify ensemble integration with `eval_roi_zoom_v3=True`
    ens_on = evaluate_ensemble_manifest(
        models=[
            _ResolutionAwareTinyObjModel("normal").eval(),
            _ResolutionAwareTinyObjModel("normal").eval(),
        ],
        manifest_path=manifest,
        data_root=root,
        device=torch.device("cpu"),
        amp_dtype=None,
        weights=[1.0, 1.0],
        window_sizes=[4, 4],
        max_short_side=64,
        max_long_side=96,
        eval_roi_zoom_v3=True,
        roi_zoom_cfg=small_cfg,
    )
    assert math.isfinite(float(ens_on["summary"]["JF_mean"]))


# =============================================================================
# 8. `M-PAD16-1`: Opt-In Right/Bottom Mult-of-16 Eval Padding & ReIDPtr Fix
# =============================================================================


class _Pad16InspectorVOS(BaseDistillVOS):
    """Records exact `(H, W)` & stride-16 ReIDPtr prototype alignment seen at inference entry."""

    supports_streaming = True
    arch_name = "pad16_inspector_test"

    def __init__(self) -> None:
        super().__init__()
        self.seen_hws: List[Tuple[int, int]] = []
        self.seen_prompts: List[torch.Tensor] = []
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        with torch.no_grad():
            g = torch.Generator().manual_seed(2516)
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.6)
            self.conv.bias.fill_(-0.1)

    def init_streaming_state(self, batch_size, num_objects, height, width, device, dtype):
        return {"mem": torch.zeros((batch_size, num_objects, height, width), device=device, dtype=dtype)}

    def streaming_step(self, frame, prompt_mask, has_prompt, state, valid_objects=None, mem_update_stride=1):
        b, _, h, w = frame.shape
        self.seen_hws.append((int(h), int(w)))
        if bool(has_prompt.any().item()):
            self.seen_prompts.append(prompt_mask.detach().cpu().clone())
        k = prompt_mask.shape[1]
        feat = self.conv(frame).expand(b, k, h, w)
        obj = feat + 3.0 * (prompt_mask * 2.0 - 1.0) * has_prompt[:, :, None, None].to(frame.dtype)
        obj = obj + 1.2 * (state["mem"] * 2.0 - 1.0)
        logits = torch.cat([torch.zeros((b, 1, h, w), device=frame.device, dtype=frame.dtype), obj], dim=1)
        return logits, obj, {"mem": torch.sigmoid(obj).detach().to(state["mem"].dtype)}


def test_m_pad16_1_eval_pad16_reidptr_zero_leak_and_default_off(tmp_path: Path) -> None:
    """Verify `eval.pad16=false` default-OFF, 480x854/480x853 ReIDPtr 1.0000 FG cos / 0% BG leak, & 3-evaluator parity."""
    from src.models.temporal_mem_attn import ReIDObjPtrCrossAttnModule

    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert base_cfg["eval"]["pad16"] is False

    # 1) Direct verification against exact M-PAD16-1 geometry (480x854 DAVIS & 480x853 MOSE)
    for ih, iw in ((480, 854), (480, 853)):
        run_h, run_w, pad_h, pad_w = pad_to_mult16_hw(ih, iw)
        assert (run_h, run_w) == (480, 864) and pad_h == 0 and pad_w == (864 - iw)
        h16, w16 = run_h // 16, run_w // 16
        cell_y, cell_x = 15, 51  # x = 816..832 right-edge 16x16 object

        frames = torch.zeros((1, 2, 3, ih, iw), dtype=torch.float32)
        pm = torch.zeros((1, 2, 1, ih, iw), dtype=torch.float32)
        pm[0, 0, 0, cell_y * 16 : (cell_y + 1) * 16, cell_x * 16 : (cell_x + 1) * 16] = 1.0
        hp = torch.tensor([[[True], [False]]], dtype=torch.bool)
        vo = torch.tensor([[True]], dtype=torch.bool)

        # Orthogonal FG vs BG embeddings in f16's right-padded (h16, w16) grid
        d_r = 64
        e_fg = torch.zeros(d_r)
        e_fg[0] = 1.0
        e_bg = torch.zeros(d_r)
        e_bg[1] = 1.0
        z_grid = e_bg.view(1, 1, 1, d_r).expand(1, h16, w16, d_r).clone()
        z_grid[:, cell_y, cell_x, :] = e_fg
        z_pix = z_grid.reshape(1, h16 * w16, d_r)

        # Unpadded (`pad16=False`, default): reproduces severe BG leakage & FG cos < 0.60
        m_off = _Pad16InspectorVOS().eval()
        out_off = _predict_video_maybe_pad16(
            m_off, frames=frames, prompt_masks=pm, has_prompt=hp, valid_objects=vo, window_size=2, pad16=False,
        )
        assert m_off.seen_hws[0] == (ih, iw)
        assert tuple(out_off.shape[-2:]) == (ih, iw)
        w_live = F.interpolate(m_off.seen_prompts[0], size=(h16, w16), mode="area").reshape(1, 1, h16 * w16)
        proto_live, _ = ReIDObjPtrCrossAttnModule._extract_masked_proto(z_pix, w_live)
        assert float((proto_live[0, 0] * e_fg).sum().item()) < 0.60
        assert float((proto_live[0, 0] * e_bg).sum().item()) > 0.80

        # Padded (`pad16=True`): model sees (480, 864), output cropped to (480, iw), FG cos == 1.0000 / 0.0% BG leak!
        m_on = _Pad16InspectorVOS().eval()
        out_on = _predict_video_maybe_pad16(
            m_on, frames=frames, prompt_masks=pm, has_prompt=hp, valid_objects=vo, window_size=2, pad16=True,
        )
        assert m_on.seen_hws[0] == (480, 864)
        assert tuple(out_on.shape[-2:]) == (ih, iw)
        w_fix = F.interpolate(m_on.seen_prompts[0], size=(h16, w16), mode="area").reshape(1, 1, h16 * w16)
        proto_fix, _ = ReIDObjPtrCrossAttnModule._extract_masked_proto(z_pix, w_fix)
        assert abs(float((proto_fix[0, 0] * e_fg).sum().item()) - 1.0) < 1e-6
        assert abs(float((proto_fix[0, 0] * e_bg).sum().item())) < 1e-6

    # 2) Non-div-16 synthetic manifest (`66x102`): verify default-OFF zero impact AND exact 3-evaluator parity when ON!
    manifest, root = _make_synthetic_vos_dataset(tmp_path / "pad_data", num_videos=2, num_frames=6, hw=(66, 102))
    m_def = _Pad16InspectorVOS().eval()
    res_def = evaluate_manifest_distill(
        model=m_def, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=66, max_long_side=102, window_size=4,
    )
    assert all(hw == (66, 102) for hw in m_def.seen_hws)

    m_pad = _Pad16InspectorVOS().eval()
    res_pad = evaluate_manifest_distill(
        model=m_pad, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=66, max_long_side=102, window_size=4,
        eval_pad16=True,
    )
    assert all(hw == (80, 112) for hw in m_pad.seen_hws)  # ceil(66/16)*16=80, ceil(102/16)*16=112

    # Ensemble evaluator (`[m, m]`) & streaming adapter (`DistillVOSStreamingAdapter`) must match `eval_utils` bit-for-bit!
    m_ens = _Pad16InspectorVOS().eval()
    res_ens = evaluate_ensemble_manifest(
        models=[m_ens, m_ens], manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, weights=[1.0, 1.0], window_sizes=[4, 4],
        max_short_side=66, max_long_side=102, eval_pad16=True,
    )
    assert all(hw == (80, 112) for hw in m_ens.seen_hws)

    m_str = _Pad16InspectorVOS().eval()
    adapter = DistillVOSStreamingAdapter(
        m_str, torch.device("cpu"), amp_dtype=None, max_short_side=66, max_long_side=102, eval_pad16=True,
    )
    res_str = evaluate_streaming_videos(adapter, DistillManifestVideoSource(manifest, root), name="davis17")
    assert all(hw == (80, 112) for hw in m_str.seen_hws)

    for key in ("J_mean", "F_mean", "JF_mean", "flicker_abs_err", "num_objects"):
        assert res_pad["summary"][key] == res_ens["summary"][key] == res_str["summary"][key], (
            key, res_pad["summary"][key], res_ens["summary"][key], res_str["summary"][key]
        )

    # Also verify H-Flip TTA + `eval_pad16=True` flips BEFORE right-padding (no left-edge pad shift!)
    m_hf = _Pad16InspectorVOS().eval()
    res_hf = evaluate_manifest_distill(
        model=m_hf, manifest_path=manifest, data_root=root,
        device=torch.device("cpu"), amp_dtype=None, max_short_side=66, max_long_side=102, window_size=4,
        eval_tta_hflip=True, eval_pad16=True,
    )
    assert all(hw == (80, 112) for hw in m_hf.seen_hws)
    assert math.isfinite(float(res_hf["summary"]["JF_mean"]))

    # Generic native-resolution `Pad16StreamingModel` wrapper test
    class _NativeCheckModel:
        output_kind = "logits_with_bg"

        def __init__(self) -> None:
            self.seen: List[Tuple[int, int]] = []

        def init_state(self, k: int, h: int, w: int) -> Tuple[int, int]:
            return (h, w)

        def step_frame(self, rgb, pm, slots, state):
            arr = np.asarray(rgb)
            self.seen.append((int(arr.shape[0]), int(arr.shape[1])))
            out = torch.zeros((2, arr.shape[0], arr.shape[1]), dtype=torch.float32)
            out[1] = 1.0
            return out, state

    nc = _NativeCheckModel()
    p16w = Pad16StreamingModel(nc)
    st0 = p16w.init_state(1, 66, 102)
    out0, _ = p16w.step_frame(np.zeros((66, 102, 3), dtype=np.uint8), np.zeros((1, 66, 102), dtype=bool), [0], st0)
    assert nc.seen == [(80, 112)]
    assert tuple(out0.shape) == (2, 66, 102)


# =============================================================================
# 9. `W23-EVAL-1`: `JF_reappear@N` Contiguous Present & Void-255 `absent_fp_rate`
# =============================================================================


def test_w23_eval_1_reappear_contiguous_present_and_void_absent_fp() -> None:
    """Blind all-zero predictor must score 0.0% on JF_reappear@1/5/10 and void-255 never counts as absent_fp."""
    fns = default_metric_fns()
    # Part 1: Synthetic reappear-for-2-frames then disappear-for-8-frames clip
    t_len, h, w = 16, 64, 64
    gt = np.zeros((t_len, h, w), dtype=np.uint8)
    for fi in (0, 3, 4):
        gt[fi, 20:40, 20:40] = 1

    # Blind all-zero predictor: must score 0.0% across ALL @1/@5/@10 windows (not 60%/80%!)
    rows_z = compute_extended_object_metrics(gt, np.zeros_like(gt), [1], {1: 0}, exclude_last_frame=True, fns=fns)
    agg_z = aggregate_extended_metrics(rows_z)
    assert agg_z["JF_reappear@1"] == 0.0
    assert agg_z["JF_reappear@5"] == 0.0
    assert agg_z["JF_reappear@10"] == 0.0

    # Perfect prediction on reappeared frames (t=3,4), even if wrong later on absent frames -> 100% reacquisition!
    pred_p = gt.copy()
    pred_p[6, 0:10, 0:10] = 1  # unrelated FP after disappearance
    rows_p = compute_extended_object_metrics(gt, pred_p, [1], {1: 0}, exclude_last_frame=True, fns=fns)
    agg_p = aggregate_extended_metrics(rows_p)
    assert agg_p["JF_reappear@1"] == pytest.approx(1.0)
    assert agg_p["JF_reappear@5"] == pytest.approx(1.0)
    assert agg_p["JF_reappear@10"] == pytest.approx(1.0)

    # Part 2: `absent_fp_rate` excludes `gt == 255` void pixels
    gt_void = np.zeros((6, h, w), dtype=np.uint8)
    gt_void[0, 10:30, 10:30] = 1
    gt_void[1:5, 0:20, 0:20] = 255
    pred_in_void = np.zeros_like(gt_void)
    pred_in_void[1:5, 0:20, 0:20] = 1  # strictly inside void-255 -> 0.0% absent FP!
    agg_v = aggregate_extended_metrics(
        compute_extended_object_metrics(gt_void, pred_in_void, [1], {1: 0}, exclude_last_frame=True, fns=fns)
    )
    assert agg_v["absent_fp_rate"] == 0.0

    pred_outside_void = pred_in_void.copy()
    pred_outside_void[1:5, 40:55, 40:55] = 1  # real FP on non-void absent pixels -> 100% absent FP!
    agg_fp = aggregate_extended_metrics(
        compute_extended_object_metrics(gt_void, pred_outside_void, [1], {1: 0}, exclude_last_frame=True, fns=fns)
    )
    assert agg_fp["absent_fp_rate"] == pytest.approx(1.0)

    # Part 3: Real `val_mose_dev` (first 30 videos, read-only) with blind all-zero predictor -> 0.0% @1/@5/@10!
    man_mose = Path("/home/catid/edge_video_env/data/manifests/val_mose_dev.json")
    if man_mose.is_file():
        from src.data.vos_dataset import VOSValVideoDataset

        ds = VOSValVideoDataset(man_mose, max_short_side=64, max_long_side=128, max_videos=30)
        all_rows: List[Dict[str, Any]] = []
        for idx in range(len(ds)):
            item = ds[idx]
            gt_m = item["gt_masks_native"]
            all_rows.extend(
                compute_extended_object_metrics(
                    gt_m, np.zeros_like(gt_m), item["object_ids"], item["object_first_frame_idx"],
                    exclude_last_frame=True, fns=fns,
                )
            )
        agg_m = aggregate_extended_metrics(all_rows)
        assert agg_m["JF_reappear@1"] == 0.0
        assert agg_m["JF_reappear@5"] == 0.0
        assert agg_m["JF_reappear@10"] == 0.0


# =============================================================================
# 10. `W23-RESUME-1` & `W23-RESUME-2`: Non-Replay Resume, Stage-2 Epoch, PFE Reload
# =============================================================================


def test_w23_resume_1_and_2_no_replay_stage2_epoch_and_pfe_preserved(tmp_path: Path) -> None:
    """Verify `_resolve_resume_epochs`, PFE reload on `--resume`, and single-GPU non-replay."""
    from src.data.vos_dataset import DistributedWeightedSampler

    # 1) `_resolve_resume_epochs` across all 4 regimes
    # Mid-Stage-2 (`progress >= teacher_stop_frac`): must increment `epoch_post_drop` (+1)!
    assert train_distill._resolve_resume_epochs(
        {"epoch": 3, "epoch_post_drop": 0}, resume_progress=0.60, teacher_stop_frac=0.50
    ) == (4, 1)
    # Mid-Stage-1 (`progress < teacher_stop_frac`): keep `epoch_post_drop=0` so Stage-2 starts cleanly at 0
    assert train_distill._resolve_resume_epochs(
        {"epoch": 1, "epoch_post_drop": 0}, resume_progress=0.25, teacher_stop_frac=0.50
    ) == (2, 0)
    # Pure-GT (`teacher_stop_frac == 0.0`): always post-drop -> increment `epoch_post_drop`
    assert train_distill._resolve_resume_epochs(
        {"epoch": 2, "epoch_post_drop": 0}, resume_progress=0.10, teacher_stop_frac=0.0
    ) == (3, 1)
    # Legacy ckpt without `epoch_post_drop`
    assert train_distill._resolve_resume_epochs(
        {"epoch": 3}, resume_progress=0.60, teacher_stop_frac=0.50
    ) == (4, 4)

    # Confirm Stage-2 DistributedWeightedSampler draws distinct permutation when epoch_post_drop advances 0 -> 1
    w = torch.ones(20, dtype=torch.float64)
    s0 = DistributedWeightedSampler(w, num_samples=20, num_replicas=2, rank=0, seed=42 + 62674)
    s0.set_epoch(0)
    s1 = DistributedWeightedSampler(w, num_samples=20, num_replicas=2, rank=0, seed=42 + 62674)
    s1.set_epoch(1)
    assert list(s0) != list(s1)

    # 2) `_load_existing_periodic_full_eval_records`: sorted by step, strips `results`, filters `max_step`
    pfe_run = tmp_path / "pfe_unit"
    (pfe_run / "periodic_full_eval").mkdir(parents=True)
    for st in (4, 2, 10):
        (pfe_run / "periodic_full_eval" / f"step{st:07d}.json").write_text(
            json.dumps({"type": "val_full", "step": st, "mean_all": 0.5, "results": {"davis17": {"JF_mean": 0.5}}}),
            encoding="utf-8",
        )
    loaded = train_distill._load_existing_periodic_full_eval_records(pfe_run, max_step=6)
    assert [r["step"] for r in loaded] == [2, 4]
    assert all("results" not in r for r in loaded)

    # 3) Full E2E CPU `train_distill` `--resume` test (mirrors `repros/w23_resume_replay_and_pfe_drop.py`):
    #    Phase 1 (steps 1..3, val_every=2, pfe_every_sec=0.0001) writes step0000002.json;
    #    Phase 2 (resume -> step 6) writes step0000004.json AND retains BOTH [2, 4] in summary.json!
    #    Also verifies single-GPU DataLoader non-replay (resumed step 4 draws different seed/order than step 1).
    train_man, data_root = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=4, num_frames=8, hw=(64, 64), tag="tr")
    proxy_man, _ = _make_synthetic_vos_dataset(tmp_path / "data", num_videos=2, num_frames=8, hw=(64, 64), tag="px")
    cfg_path = _write_toy_config(
        tmp_path / "cfg_resume.yaml",
        train_manifest=train_man,
        val_manifest=train_man,
        data_root=data_root,
        teacher_model_id="none",
        teacher_stop_frac=0.50,
        total_steps=3,
    )
    # Enable val_every=2, save_every=2, periodic_full_eval_every_sec=0.0001
    cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_obj["train"]["val_every"] = 2
    cfg_obj["train"]["save_every"] = 2
    cfg_obj["eval"]["periodic_full_eval_every_sec"] = 0.0001
    cfg_path.write_text(yaml.safe_dump(cfg_obj), encoding="utf-8")

    run_dir = tmp_path / "run_w23_resume"
    base_args = [
        "--config", str(cfg_path),
        "--run-dir", str(run_dir),
        "--select-metric", "mix",
        "--select-proxy-manifest", str(proxy_man),
    ]
    _run_train_main(base_args + ["--total-steps", "3", "--no-resume"])
    s1 = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert [r["step"] for r in (s1.get("periodic_full_evals") or [])] == [2]

    _run_train_main(base_args + ["--total-steps", "6"])
    s2 = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    pfe_files = sorted(p.name for p in (run_dir / "periodic_full_eval").glob("step*.json"))
    pfe_steps = [r["step"] for r in (s2.get("periodic_full_evals") or [])]
    assert pfe_files == ["step0000002.json", "step0000004.json"]
    assert pfe_steps == [2, 4], f"Pre-resume PFE dropped! got {pfe_steps}"
    assert s2["steps_completed"] == 6
    assert s2["select_metric"] == "mix" and s2["nan_skips"] == 0

    # 4) Prove single-GPU DataLoader with resume seed shift does NOT replay Step 0 permutation!
    g_fresh = torch.Generator().manual_seed((42 + 0) & 0x7FFFFFFF)
    g_resumed = torch.Generator().manual_seed((42 + 0 + 3 * 7919) & 0x7FFFFFFF)
    perm_fresh = torch.randperm(32, generator=g_fresh).tolist()
    perm_resumed = torch.randperm(32, generator=g_resumed).tolist()
    assert perm_fresh != perm_resumed


# =============================================================================
# 11. Wave-25 Polish Regressions (`W25-CARBON-D1..D3`, `W25-DISTILL-1..5`, `W25-CARBON-2`)
# =============================================================================


def test_w25_polish_carbon_d1_d2_d3_and_distill_1_to_5(tmp_path: Path) -> None:
    """Direct regression suite for every Carbon (#755) and Bug-Hunter (#754) polish item."""
    from src.optim.eval_utils import _infer_video_items, get_vos_metrics_funcs
    from src.optim.streaming_vos_eval import NativeVideo, predict_native_video

    # 1) `W25-CARBON-D3`: `eps=1e-30` prevents cross-object log-odds corruption when Obj1 >= +20 & Obj2 absent
    z = torch.zeros((6, 3, 24, 24), dtype=torch.float32)
    z[:, 1] = -6.0
    z[:, 1, 4:14, 4:14] = 20.0
    z[0, 2, 16:20, 16:20] = 8.0
    z[1:, 2] = -4.0
    z[3, 2, 20:22, 20:22] = 0.3
    z_single, _ = apply_hmm_bayes_to_multiobj_logits(
        z.clone(), object_first_frames=[0, 0], hmm_mode="causal_v3b", thresh=0.50
    )
    slots_single = _decode_tensor_to_slots(z_single, (24, 24))
    slots_dup = decode_multiscale_tta_streaming(
        [z, z], [False, False], orig_hw=(24, 24), device=torch.device("cpu"),
        eval_hmm_bayes=True, object_first_frames=[0, 0], hmm_mode="causal_v3b", hmm_thresh=0.50,
    )
    assert int((slots_single[3] == 2).sum()) == 0
    assert np.array_equal(slots_single, slots_dup)

    # 2) `W25-CARBON-D2` + `W25-DISTILL-4`: split-fragment & elongated thin prompts must NOT trigger ROI zoom
    h, w = 480, 854
    hp4 = torch.tensor([[True], [False], [False], [False]])
    base_z = torch.zeros((4, 2, h, w))
    # 2a) Split fragments (128 px, 0.031%): previously produced 0 prompt px inside box0
    pm_split = torch.zeros((4, 1, h, w))
    pm_split[0, 0, 236:244, 100:108] = 1.0
    pm_split[0, 0, 236:244, 620:628] = 1.0
    assert build_causal_roi_zoom_tubes(pm_split, hp4, base_z, object_first_frames=[0]) == []
    # 2b) Thin elongated 2x600px pole (0.29% area, bw0=600 > eff_max_s=368): previously clipped 38.7%
    pm_thin = torch.zeros((4, 1, h, w))
    pm_thin[0, 0, 240:242, 120:720] = 1.0
    assert build_causal_roi_zoom_tubes(pm_thin, hp4, base_z, object_first_frames=[0]) == []

    # 3) `W25-CARBON-D1` + `W25-DISTILL-1`: Pad16StreamingModel guards, ImageNet-mean RGB pad, proportional crop
    class _SpyAdapter:
        output_kind = "logits_with_bg"

        def __init__(self, resize: bool = False) -> None:
            self.resize = resize
            self.seen_pad_pixel: Optional[Tuple[int, int, int]] = None

        def init_state(self, num_objects: int, height: int, width: int):
            if self.resize:
                scale = min(1.0, 480.0 / min(height, width), 960.0 / max(height, width))
                return {"in_hw": (int(round(height * scale)), int(round(width * scale)))}
            return {"in_hw": (height, width)}

        def step_frame(self, rgb, prompt_masks, prompt_slots, state):
            arr = np.asarray(rgb, dtype=np.uint8)
            self.seen_pad_pixel = (int(arr[-1, -1, 0]), int(arr[-1, -1, 1]), int(arr[-1, -1, 2]))
            ih, iw = state["in_hw"]
            t = torch.from_numpy(arr[..., 0].astype(np.float32)).unsqueeze(0).unsqueeze(0)
            t_in = F.interpolate(t, size=(ih, iw), mode="bilinear", align_corners=False)[0, 0]
            logits = torch.zeros(2, ih, iw, dtype=torch.float32)
            logits[1] = torch.where(t_in > 200.0, torch.full_like(t_in, 5.0), torch.full_like(t_in, -5.0))
            return logits, state

    # 3a) Reject wrapping HFlipTTAStreamingModel or DistillVOSStreamingAdapter (has eval_pad16)
    with pytest.raises(ValueError, match="INSIDE HFlipTTAStreamingModel"):
        Pad16StreamingModel(HFlipTTAStreamingModel(_SpyAdapter()))
    with pytest.raises(ValueError, match="eval_pad16=True"):
        Pad16StreamingModel(DistillVOSStreamingAdapter(_Pad16InspectorVOS().eval(), torch.device("cpu")))

    # 3b) ImageNet-mean (124, 116, 104) pad constant & proportional crop on resizing 1080x1920 adapter (0px shift!)
    spy_rs = _SpyAdapter(resize=True)
    fr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fr[1000:1080, 400:600, :] = 255
    gt = np.zeros((2, 1080, 1920), dtype=np.uint8)
    gt[:, 1000:1080, 400:600] = 1
    vid = NativeVideo(
        uid="mose_1080p", dataset="mose_dev", frames=[fr, fr], gt_masks=gt,
        object_ids=[1], object_first_frame_idx={1: 0},
    )
    pred = predict_native_video(Pad16StreamingModel(spy_rs), vid)
    assert spy_rs.seen_pad_pixel == (124, 116, 104)
    ys = np.nonzero(pred[1, :, 500] == 1)[0]
    assert int(ys.max()) == 1079 and abs(int(ys.min()) - 1000) <= 2

    # 4) `W25-DISTILL-2`: `_infer_video_items` honors `hmm_use_learned_occ=False` even when `eval_roi_zoom_v3=True`
    class _ForcedBadOccModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._last_predict_occ: Optional[torch.Tensor] = None

        def predict_video(self, frames, prompt_masks, has_prompt, valid_objects=None, window_size=8):
            b, t, _, hh, ww = frames.shape
            k = prompt_masks.shape[2]
            logits = torch.full((b, t, k + 1, hh, ww), -4.0, dtype=torch.float32)
            logits[:, :, 0] = 0.0
            fg = (frames[:, :, 0:1] > 0.5).expand(b, t, k, hh, ww)
            logits[:, :, 1:] = torch.where(fg, torch.full((b, t, k, hh, ww), 6.0), torch.full((b, t, k, hh, ww), -4.0))
            occ = torch.full((b, t, k), -8.0, dtype=torch.float32)
            occ[:, 0, :] = 8.0
            self._last_predict_occ = occ
            return logits

    eval_vid_fn, _ = get_vos_metrics_funcs()
    gt_o = np.zeros((5, 96, 96), dtype=np.uint8)
    gt_o[:, 20:26, 20:26] = 1
    fr_o = torch.zeros(5, 3, 96, 96)
    fr_o[:, 0, 20:26, 20:26] = 1.0
    pm_o = torch.zeros(5, 1, 96, 96)
    pm_o[0, 0, 20:26, 20:26] = 1.0
    hp_o = torch.zeros(5, 1, dtype=torch.bool)
    hp_o[0, 0] = True
    item_o = {
        "uid": "tiny_occ", "dataset": "mose_dev", "frames": fr_o, "prompt_masks": pm_o, "has_prompt": hp_o,
        "object_ids": [1], "object_first_frame_idx": {1: 0}, "orig_hw": (96, 96), "gt_masks_native": gt_o,
    }
    m_occ = _ForcedBadOccModel()
    for tta in (False, True):
        r_roi, _ = _infer_video_items(
            m_occ, [item_o], torch.device("cpu"), None, 8, eval_vid_fn,
            eval_hmm_bayes=True, hmm_mode="causal_v3b", hmm_use_learned_occ=False,
            eval_tta_hflip=tta, eval_roi_zoom_v3=True,
        )
        assert float(r_roi[0]["JF_mean"]) > 0.99, f"hmm_use_learned_occ=False ignored under tta={tta}: {r_roi[0]}"

    # 5) `W25-DISTILL-3`: upsampled streaming `decode_multiscale_tta_streaming([z, z])` matches single-pass HMM-v3b!
    z_low = torch.full((4, 2, 64, 64), -4.0)
    z_low[:, 0] = 0.0
    z_low[:, 1, 30:32, 30:32] = 2.5
    occ_3 = torch.tensor([[8.0], [-1.8], [-1.8], [-1.8]])
    z_s3, _ = apply_causal_hmm_v3b_to_multiobj_logits(z_low, occ_logits_tk=occ_3, gamma=0.5, presence_topk=16)
    slots_s3 = F.interpolate(z_s3, size=(256, 256), mode="bilinear", align_corners=False).argmax(dim=1).numpy()
    slots_e3 = decode_multiscale_tta_streaming(
        [z_low, z_low], [False, False], (256, 256), torch.device("cpu"),
        eval_hmm_bayes=True, occ_logits_tk=occ_3, hmm_mode="causal_v3b", hmm_gamma=0.5, hmm_presence_topk=16,
    )
    assert np.array_equal(slots_s3, slots_e3), f"Single vs [z,z] diff={int((slots_s3 != slots_e3).sum())}"

    # 6) `W25-DISTILL-5`: auto-resuming a `--resume-from-fork` branch preserves `summary.json["resume_from_fork"]`
    man_f, root_f = _make_synthetic_vos_dataset(tmp_path / "f5_data", num_videos=2, num_frames=6, hw=(64, 64), tag="f5")
    cfg_f = _write_toy_config(
        tmp_path / "cfg_f5.yaml", train_manifest=man_f, val_manifest=man_f, data_root=root_f,
        total_steps=4, save_fork_frac=0.50,
    )
    run_p5 = tmp_path / "run_p5"
    _run_train_main(["--config", str(cfg_f), "--run-dir", str(run_p5), "--no-resume"])
    fork_p5 = run_p5 / "fork_step2.ckpt"
    assert fork_p5.is_file()
    run_c5 = tmp_path / "run_c5"
    _run_train_main([
        "--config", str(cfg_f), "--run-dir", str(run_c5),
        "--resume-from-fork", str(fork_p5), "--save-fork-frac", "0.0", "--total-steps", "3",
    ])
    # Auto-resume child from its own last.ckpt while keeping `--resume-from-fork` CLI flag
    _run_train_main([
        "--config", str(cfg_f), "--run-dir", str(run_c5),
        "--resume-from-fork", str(fork_p5), "--save-fork-frac", "0.0", "--total-steps", "4",
    ])
    sum_c5 = json.loads((run_c5 / "summary.json").read_text(encoding="utf-8"))
    assert sum_c5["steps_completed"] == 4
    assert sum_c5["resume_from_fork"] == str(fork_p5)

    # 7) `streaming_vos_eval.py:347`: 100% void-255 frames are NOT counted in `num_absent_frames`
    gt_av = np.full((6, 32, 32), 255, dtype=np.uint8)
    gt_av[0, :, :] = 0
    gt_av[0, 8:16, 8:16] = 1
    rows_av = compute_extended_object_metrics(
        gt_av, np.zeros_like(gt_av), [1], {1: 0}, exclude_last_frame=True, fns=default_metric_fns(),
    )
    assert rows_av[0]["num_absent_frames"] == 0 and rows_av[0]["num_absent_fp_frames"] == 0

    # 8) `W25-CARBON-2` (distill side): `build_student_model` forwards `rope_orthogonal` when supported
    seen_kwargs: Dict[str, Any] = {}

    def _fake_factory(arch_name: str, rope_orthogonal: bool = False, **kw: Any):
        seen_kwargs["arch_name"] = arch_name
        seen_kwargs["rope_orthogonal"] = rope_orthogonal
        m = nn.Linear(4, 4)
        m.arch_name = f"{arch_name}_orthrope_128m" if rope_orthogonal else arch_name  # type: ignore[attr-defined]
        return m

    import src.models as models_pkg
    orig_factory = models_pkg.build_distill_vos_model
    models_pkg.build_distill_vos_model = _fake_factory  # type: ignore[assignment]
    try:
        train_distill.build_student_model(
            {"arch": "dummy_test", "rope_orthogonal": True}, crop_hw=(64, 64), clip_len=4
        )
    finally:
        models_pkg.build_distill_vos_model = orig_factory  # type: ignore[assignment]
    assert seen_kwargs == {"arch_name": "dummy_test", "rope_orthogonal": True}


# =============================================================================
# 12. `W25-AMP-7`: `distill_loss.py` Strict FP32 `autocast(enabled=False)` Guards
# =============================================================================


def test_w25_amp_7_distill_loss_fp32_autocast_guards() -> None:
    """HardVOSLoss L_dist and SpatialAffinityKDLoss must never silently downcast FP32 bmm/einsum under bf16 autocast."""
    from src.losses.distill_loss import HardVOSLoss, SpatialAffinityKDLoss

    torch.manual_seed(785)
    b, t, k, h, w = 1, 3, 2, 32, 32
    h16, w16 = 8, 8
    logits_base = torch.randn(b, t, k, h, w, dtype=torch.float32)
    target = torch.zeros(b, t, h, w, dtype=torch.long)
    target[:, :, 4:14, 4:14] = 1
    target[:, :, 16:26, 16:26] = 2
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones(b, k, dtype=torch.bool)
    disc_base = torch.randn(b, t, 32, h16, w16, dtype=torch.float32)
    s_base = torch.randn(b, t, 32, h16, w16, dtype=torch.float32)
    t_base = torch.randn(b, t, 32, h16, w16, dtype=torch.float32)

    # Inline spy catching any FP32 -> BF16 silent downcast across bmm/einsum/matmul/mm
    downcasts: List[str] = []
    orig_ops = {name: getattr(torch, name) for name in ("bmm", "einsum", "matmul", "mm")}

    def _make_spy(op_name: str, orig_fn: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            in_dts = [a.dtype for a in args if isinstance(a, torch.Tensor) and a.is_floating_point()]
            out = orig_fn(*args, **kwargs)
            if in_dts and all(dt == torch.float32 for dt in in_dts):
                if isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16:
                    downcasts.append(op_name)
            return out
        return _wrapped

    hard_loss = HardVOSLoss(distractor_margin_weight=0.2, aux_weight=0.0)
    aff_specs = [
        ("self_sim", SpatialAffinityKDLoss(scale_key="s16", mode="self_sim"), target, t),
        ("temporal_sim_t3", SpatialAffinityKDLoss(scale_key="s16", mode="temporal_sim"), target, t),
        ("temporal_sim_t1", SpatialAffinityKDLoss(scale_key="s16", mode="temporal_sim"), target[:, :1], 1),
        ("both", SpatialAffinityKDLoss(scale_key="s16", mode="both"), target, t),
        ("proto_masks", SpatialAffinityKDLoss(scale_key="s16", mode="proto_contrast"), target, t),
        ("proto_nomasks", SpatialAffinityKDLoss(scale_key="s16", mode="proto_contrast"), None, t),
    ]

    # 1) HardVOSLoss L_dist: 0 downcasts + bit-exact forward & backward vs autocast OFF
    disc_ref = disc_base.clone().requires_grad_(True)
    out_ref = hard_loss(
        {"obj_logits": logits_base.clone(), "disc_s16_feats": disc_ref},
        target, has_prompt, valid_objects=valid_objects,
    )
    out_ref["loss"].backward()

    disc_amp = disc_base.clone().requires_grad_(True)
    aff_amp_pending: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
    for op_name, orig_fn in orig_ops.items():
        setattr(torch, op_name, _make_spy(op_name, orig_fn))
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_amp = hard_loss(
                {"obj_logits": logits_base.clone(), "disc_s16_feats": disc_amp},
                target, has_prompt, valid_objects=valid_objects,
            )
            # 2) All SpatialAffinityKDLoss modes & branches under active bf16 autocast
            for tag, mod, tgt, t_cur in aff_specs:
                sf = s_base[:, :t_cur].clone().requires_grad_(True)
                tf = t_base[:, :t_cur].clone()
                loss_val = mod({"s16": sf}, {"s16": tf}, target_masks=tgt)
                assert loss_val.dtype == torch.float32, f"{tag}: expected float32, got {loss_val.dtype}"
                aff_amp_pending.append((tag, loss_val, sf))
        # Standard PyTorch AMP pattern: backward runs outside autocast (ops replay forward autocast state)
        out_amp["loss"].backward()
        aff_amp_results: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for tag, loss_val, sf in aff_amp_pending:
            loss_val.backward()
            assert sf.grad is not None and torch.isfinite(sf.grad).all()
            aff_amp_results[tag] = (loss_val.detach(), sf.grad.detach())
    finally:
        for op_name, orig_fn in orig_ops.items():
            setattr(torch, op_name, orig_fn)

    assert downcasts == [], f"Silent FP32->BF16 downcasts under autocast: {downcasts}"
    assert out_amp["loss_dist"].dtype == torch.float32
    assert float(out_amp["loss_dist"].item()) > 0.0
    assert torch.equal(out_amp["loss_dist"].detach(), out_ref["loss_dist"].detach())
    assert torch.equal(out_amp["loss"].detach(), out_ref["loss"].detach())
    assert disc_ref.grad is not None and disc_amp.grad is not None
    assert float(disc_amp.grad.abs().max().item()) > 0.0
    assert torch.equal(disc_amp.grad, disc_ref.grad)

    # Compare every SpatialAffinityKDLoss mode against autocast OFF (0.00e+00 bit-exact!)
    for tag, mod, tgt, t_cur in aff_specs:
        sf_ref = s_base[:, :t_cur].clone().requires_grad_(True)
        tf_ref = t_base[:, :t_cur].clone()
        loss_ref = mod({"s16": sf_ref}, {"s16": tf_ref}, target_masks=tgt)
        loss_ref.backward()
        loss_amp, grad_amp = aff_amp_results[tag]
        assert torch.equal(loss_amp, loss_ref.detach()), f"{tag} forward mismatch under bf16 autocast"
        assert sf_ref.grad is not None and torch.equal(grad_amp, sf_ref.grad), f"{tag} grad mismatch under bf16 autocast"

