"""Wave-21 CPU/GPU Unit & E2E Tests: Differential New-Module/Backbone LR Multipliers,
SAM-2.1 448x768 Full-Video Soft-Mask KD, and Opt-In In-Run Multi-EMA Soup Candidates.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import yaml

from src.losses.distill_loss import DistillVOSLoss
from src.optim.model_soup import (
    build_in_run_ema_soup,
    compute_state_dict_pairwise_diversity,
    discover_ema_soup_candidates,
    extract_checkpoint_state_dict,
    main as model_soup_main,
    select_diverse_ema_soup_shadows,
    verify_alias_parity,
)
from src.optim.muon import build_muon_optimizer, build_muon_param_groups, resolve_new_module_param_ids
from src.train_distill import _build_optimizer, _set_lr_by_progress


REPO_ROOT = Path(__file__).resolve().parents[2]


class _AliasedTinyStudent(nn.Module):
    """Minimal multi-module student with real `feature_encoder.backbone` alias + Muon/AdamW/gate params."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(32, 32, bias=True),
            nn.LayerNorm(32),
            nn.Linear(32, 32, bias=False),
        )
        # Real shared-parameter alias mirroring production student `feature_encoder.backbone.*`
        self.feature_encoder = nn.Module()
        self.feature_encoder.backbone = self.backbone
        self.decoder = nn.Sequential(
            nn.Linear(32, 32, bias=True),
            nn.Conv2d(32, 32, kernel_size=1, bias=False),
        )
        self.new_block = nn.Linear(32, 32, bias=True)
        self.s8_corr_gamma = nn.Parameter(torch.zeros(()))
        self.s8_corr_gamma._no_weight_decay = True  # type: ignore[attr-defined]
        self.s8_corr_gamma._no_muon = True  # type: ignore[attr-defined]


def _make_tiny_vos_dataset(root: Path, n_videos: int = 2, n_frames: int = 6, hw=(64, 96)) -> Path:
    h, w = hw
    videos = []
    for vi in range(n_videos):
        uid = f"vid_w21_{vi}"
        img_dir = root / "JPEGImages" / uid
        msk_dir = root / "Annotations" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        frames_meta = []
        for fi in range(n_frames):
            rgb = np.full((h, w, 3), 40 + 5 * fi, dtype=np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            dx = fi * 2
            msk[12:30, 10 + dx : 28 + dx] = 1
            rgb[12:30, 10 + dx : 28 + dx] = (220, 40, 40)
            present = [1]
            if fi >= 1:
                msk[34:52, 46 + dx : 64 + dx] = 2
                rgb[34:52, 46 + dx : 64 + dx] = (40, 210, 50)
                present.append(2)
            img_rel = f"JPEGImages/{uid}/{fi:05d}.png"
            msk_rel = f"Annotations/{uid}/{fi:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(msk, mode="L").save(root / msk_rel)
            frames_meta.append(
                {
                    "image_rel": img_rel,
                    "mask_rel": msk_rel,
                    "frame_idx": fi,
                    "present_objects": present,
                }
            )
        videos.append(
            {
                "uid": uid,
                "dataset": "davis17",
                "height": h,
                "width": w,
                "num_frames": n_frames,
                "object_ids": [1, 2],
                "object_first_frame_idx": {"1": 0, "2": 1},
                "frames": frames_meta,
            }
        )
    man = root / "manifest_w21.json"
    man.write_text(
        json.dumps(
            {
                "schema_version": "edge_vos_v1",
                "split": "train",
                "data_root": str(root),
                "recommended_dataset_weights": {"davis17": 1},
                "videos": videos,
            }
        ),
        encoding="utf-8",
    )
    return man


def test_differential_new_module_and_backbone_lr_mult_muon_and_adamw() -> None:
    model = _AliasedTinyStudent()
    proj = nn.Conv2d(32, 16, kernel_size=1)
    # Include: new 2D Muon weight, new 1D bias, new scalar gate, AND a missing key via alias name inside backbone!
    missing_keys = [
        "new_block.weight",
        "new_block.bias",
        "s8_corr_gamma",
        "feature_encoder.backbone.2.weight",
    ]
    new_ids = resolve_new_module_param_ids(model, missing_keys)
    assert id(model.new_block.weight) in new_ids
    assert id(model.new_block.bias) in new_ids
    assert id(model.s8_corr_gamma) in new_ids
    assert id(model.backbone[2].weight) in new_ids  # resolved cleanly via alias!
    assert len(new_ids) == 4

    # 1. Exact Wave-20 legacy parity when new_module_lr_mult == 1.0 and backbone_lr_scale == 1.0
    for opt_name in ("muon", "adamw"):
        opt_base = _build_optimizer(
            student=model,
            projectors=proj,
            lr=1e-3,
            muon_lr=2e-3,
            weight_decay=0.05,
            backbone_lr_scale=1.0,
            projector_lr_scale=1.5,
            new_module_param_ids=None,
            new_module_lr_scale=1.0,
            fused=False,
            device=torch.device("cpu"),
            optimizer_name=opt_name,
            muon_include_conv1x1=True,
        )
        opt_same = _build_optimizer(
            student=model,
            projectors=proj,
            lr=1e-3,
            muon_lr=2e-3,
            weight_decay=0.05,
            backbone_lr_scale=1.0,
            projector_lr_scale=1.5,
            new_module_param_ids=new_ids,
            new_module_lr_scale=1.0,
            fused=False,
            device=torch.device("cpu"),
            optimizer_name=opt_name,
            muon_include_conv1x1=True,
        )
        assert len(opt_base.param_groups) == len(opt_same.param_groups)
        for g0, g1 in zip(opt_base.param_groups, opt_same.param_groups):
            assert [id(p) for p in g0["params"]] == [id(p) for p in g1["params"]]
            assert math.isclose(g0["base_lr"], g1["base_lr"], rel_tol=1e-12)
            assert math.isclose(g0["weight_decay"], g1["weight_decay"], rel_tol=1e-12)

    # 2. Active differential LR scaling (new=5.0x, backbone=0.5x, freeze_backbone_frac=0.20)
    for opt_name, cautious in (("muon", False), ("muon", True), ("adamw", False), ("adamw", True)):
        opt = _build_optimizer(
            student=model,
            projectors=proj,
            lr=1e-3,
            muon_lr=2e-3,
            weight_decay=0.05,
            backbone_lr_scale=0.5,
            projector_lr_scale=1.5,
            new_module_param_ids=new_ids,
            new_module_lr_scale=5.0,
            fused=False,
            device=torch.device("cpu"),
            optimizer_name=opt_name,
            muon_include_conv1x1=True,
            adamw_cautious=cautious,
            separate_backbone_groups=True,
        )
        group_by_pid = {id(p): g for g in opt.param_groups for p in g["params"]}
        # Ensure every trainable param assigned exactly once
        all_pids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(all_pids) == len(set(all_pids))

        # New 2D weight & new backbone weight get 5.0x (and Muon when opt_name=="muon")
        exp_new_2d = (2e-3 if opt_name == "muon" else 1e-3) * 5.0
        exp_bb_2d = (2e-3 if opt_name == "muon" else 1e-3) * 0.5
        exp_dec_2d = (2e-3 if opt_name == "muon" else 1e-3) * 1.0

        assert math.isclose(group_by_pid[id(model.new_block.weight)]["base_lr"], exp_new_2d, rel_tol=1e-9)
        assert group_by_pid[id(model.new_block.weight)]["is_new_module"] is True
        assert math.isclose(group_by_pid[id(model.backbone[2].weight)]["base_lr"], exp_new_2d, rel_tol=1e-9)
        assert group_by_pid[id(model.backbone[2].weight)]["is_new_module"] is True
        assert math.isclose(group_by_pid[id(model.s8_corr_gamma)]["base_lr"], 1e-3 * 5.0, rel_tol=1e-9)
        assert group_by_pid[id(model.s8_corr_gamma)]["weight_decay"] == 0.0
        assert group_by_pid[id(model.s8_corr_gamma)].get("use_muon", False) is False
        assert math.isclose(group_by_pid[id(model.backbone[0].weight)]["base_lr"], exp_bb_2d, rel_tol=1e-9)
        assert group_by_pid[id(model.backbone[0].weight)]["is_backbone"] is True
        assert math.isclose(group_by_pid[id(model.decoder[0].weight)]["base_lr"], exp_dec_2d, rel_tol=1e-9)
        assert math.isclose(group_by_pid[id(proj.weight)]["base_lr"], 1e-3 * 1.5, rel_tol=1e-9)

        # Schedule check during backbone freeze (progress=0.10 < 0.20):
        # Non-missing backbone is frozen (lr==0), while missing key inside backbone (is_new_module) STAYS ACTIVE!
        logged_lr = _set_lr_by_progress(
            opt, progress=0.10, warmup_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.35, freeze_backbone_frac=0.20
        )
        assert math.isclose(logged_lr, exp_dec_2d, rel_tol=1e-9)  # reports base student LR, not inflated 5x!
        assert group_by_pid[id(model.backbone[0].weight)]["lr"] == 0.0
        assert math.isclose(group_by_pid[id(model.backbone[2].weight)]["lr"], exp_new_2d, rel_tol=1e-9)
        assert math.isclose(group_by_pid[id(model.new_block.weight)]["lr"], exp_new_2d, rel_tol=1e-9)

        # Schedule check post-unfreeze inside WSD decay (progress=0.80): exact 5.0 : 1.0 : 0.5 ratios preserved!
        _set_lr_by_progress(
            opt, progress=0.80, warmup_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.35, freeze_backbone_frac=0.20
        )
        lr_new = group_by_pid[id(model.new_block.weight)]["lr"]
        lr_dec = group_by_pid[id(model.decoder[0].weight)]["lr"]
        lr_bb = group_by_pid[id(model.backbone[0].weight)]["lr"]
        assert math.isclose(lr_new / lr_dec, 5.0, rel_tol=1e-9)
        assert math.isclose(lr_bb / lr_dec, 0.5, rel_tol=1e-9)

    # 3. Verify optimizer.step() produces strictly ~5x larger step displacement on new vs base bias
    m_step = _AliasedTinyStudent()
    with torch.no_grad():
        m_step.new_block.bias.zero_()
        m_step.decoder[0].bias.zero_()
    opt_s = _build_optimizer(
        student=m_step,
        projectors=None,
        lr=1e-3,
        weight_decay=0.0,
        new_module_param_ids={id(m_step.new_block.bias)},
        new_module_lr_scale=5.0,
        fused=False,
        device=torch.device("cpu"),
        optimizer_name="adamw",
    )
    m_step.new_block.bias.grad = torch.ones_like(m_step.new_block.bias)
    m_step.decoder[0].bias.grad = torch.ones_like(m_step.decoder[0].bias)
    opt_s.step()
    disp_new = m_step.new_block.bias.detach().abs().mean().item()
    disp_base = m_step.decoder[0].bias.detach().abs().mean().item()
    assert math.isclose(disp_new / max(disp_base, 1e-12), 5.0, rel_tol=1e-4)

    # 4. Validation guards
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_muon_param_groups(model, new_module_lr_scale=bad)
        with pytest.raises(ValueError):
            build_muon_param_groups(model, backbone_lr_scale=bad)
        with pytest.raises(ValueError):
            _build_optimizer(model, None, lr=1e-3, weight_decay=0.05, new_module_lr_scale=bad, device=torch.device("cpu"))


def test_real_sam21_448x768_full_video_soft_mask_kd_zero_leakage_and_drop() -> None:
    hf_home = Path(os.environ.get("HF_HOME", "/home/catid/distill_vos_env/cache/hf"))
    sam_dir = hf_home / "hub" / "models--facebook--sam2.1-hiera-large"
    if not sam_dir.is_dir():
        pytest.skip(f"Offline SAM-2.1 cache not present at {sam_dir}")

    from src.teacher.teacher_wrapper import Sam2VideoTeacher

    teacher = Sam2VideoTeacher(
        model_id="facebook/sam2.1-hiera-large",
        device=torch.device("cpu"),
        dtype=torch.float32,
        compile_mode=None,
        teacher_hw=(448, 768),
        local_files_only=True,
        cache_dir=str(hf_home),
    )

    torch.manual_seed(2026)
    b, t_len, k, h, w = 1, 3, 2, 448, 768
    frames = torch.randn(b, t_len, 3, h, w)
    pm = torch.zeros(b, t_len, k, h, w)
    pm[:, 0, 0, 80:200, 100:260] = 1.0
    pm[:, 1, 1, 200:340, 420:580] = 1.0
    hp = torch.zeros(b, t_len, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 1, 1] = True
    valid = torch.ones(b, k, dtype=torch.bool)

    out_full = teacher(images=frames, prompt_masks=pm, has_prompt=hp, valid_objects=valid, return_mem_features=True)
    out_nomem = teacher(images=frames, prompt_masks=pm, has_prompt=hp, valid_objects=valid, return_mem_features=False)

    assert out_full["mask_logits"].shape == (b, t_len, k, h, w)
    assert out_full["mask_logits_4"].shape == (b, t_len, k, 112, 192)
    assert out_full["feat_16"].shape == (b, t_len, 256, 28, 48)
    assert out_full["scene_mem_feat_16"].shape == (b, t_len, 256, 28, 48)
    assert out_full["mask_logits"].dtype == torch.float32
    assert torch.isfinite(out_full["mask_logits"]).all()
    assert "mem_feat_16" not in out_nomem and "scene_mem_feat_16" not in out_nomem
    assert torch.equal(out_full["mask_logits"], out_nomem["mask_logits"])

    # Zero prompt/GT leakage: corrupting non-prompt frames in prompt_masks must produce 0.0 diff!
    pm_corrupt = pm.clone()
    pm_corrupt[:, 1:, 0] = 1.0
    pm_corrupt[:, 0, 1] = 1.0
    pm_corrupt[:, 2, 1] = 1.0
    out_corrupt = teacher(
        images=frames, prompt_masks=pm_corrupt, has_prompt=hp, valid_objects=valid, return_mem_features=False
    )
    assert float((out_nomem["mask_logits"] - out_corrupt["mask_logits"]).abs().max().item()) == 0.0

    # DistillVOSLoss integration: zero leakage on prompt, unseen, and void-255 pixels + clean stop drop!
    crit = DistillVOSLoss(
        gt_weight=0.0,
        stage1_gt_weight=0.0,
        feat_weight=0.0,
        stage1_feat_weight=0.0,
        affinity_weight=0.0,
        logit_weight=0.5,
        stage1_logit_weight=0.5,
        stage1_frac=0.65,
        teacher_stop_frac=0.65,
        teacher_decay_mode="cosine",
        teacher_taper_start=0.45,
        logit_temperature=2.0,
    )
    s_logits = torch.randn(b, t_len, k, h, w, requires_grad=True)
    target_masks = torch.zeros(b, t_len, h, w, dtype=torch.long)
    target_masks[:, :, 80:200, 100:260] = 1
    target_masks[:, 1:, 200:340, 420:580] = 2
    target_masks[:, :, 0:16, :] = 255  # void band

    ld_s1 = crit(
        student_outputs={"obj_logits": s_logits},
        target_masks=target_masks,
        has_prompt=hp,
        valid_objects=valid,
        teacher_outputs=out_nomem,
        progress=0.30,
    )
    assert torch.isfinite(ld_s1["loss_logit_kd"]) and float(ld_s1["loss_logit_kd"].item()) > 0.0
    ld_s1["loss"].backward()
    g = s_logits.grad
    assert g is not None and torch.isfinite(g).all()
    # Prompted (t=0,k=0), unseen (t=0,k=1), prompted mid-entry (t=1,k=1), and void-255 band must have exact 0 grad!
    assert float(g[:, 0, 0].abs().max().item()) == 0.0
    assert float(g[:, 0, 1].abs().max().item()) == 0.0
    assert float(g[:, 1, 1].abs().max().item()) == 0.0
    assert float(g[:, :, :, 0:16, :].abs().max().item()) == 0.0
    # Tracked non-prompt pixels must have non-zero finite grad!
    assert float(g[:, 1:, 0, 16:, :].abs().max().item()) > 0.0
    assert float(g[:, 2, 1, 16:, :].abs().max().item()) > 0.0

    # Smooth cosine taper at 0.55 (0.5x) and exact 0.0 drop at >= 0.65
    ld_mid = crit(
        student_outputs={"obj_logits": s_logits.detach()},
        target_masks=target_masks,
        has_prompt=hp,
        valid_objects=valid,
        teacher_outputs=out_nomem,
        progress=0.55,
    )
    assert math.isclose(float(ld_mid["loss"].item()) / float(ld_s1["loss"].item()), 0.5, rel_tol=1e-5)

    ld_drop = crit(
        student_outputs={"obj_logits": s_logits.detach()},
        target_masks=target_masks,
        has_prompt=hp,
        valid_objects=valid,
        teacher_outputs=out_nomem,
        progress=0.65,
    )
    assert float(ld_drop["loss_logit_kd"].item()) == 0.0
    assert float(ld_drop["loss"].item()) == 0.0


def test_in_run_ema_soup_selection_diversity_and_cli(tmp_path: Path) -> None:
    # 1. Shadow selection across hexa_swa and fast_multi_swa85
    hexa = ["power_s010", "power_s015", "power_s02", "power_s03", "swa_75", "swa_85", "swa_90"]
    assert select_diverse_ema_soup_shadows(hexa) == ["swa_75", "power_s015", "swa_90"]

    fast_swa85 = ["power_s015", "power_s02", "power_s03", "swa_85"]
    evals = {
        "power_s015": {"JF_mean": 0.671},
        "power_s02": {"JF_mean": 0.668},
        "power_s03": {"JF_mean": 0.674},
        "swa_85": {"JF_mean": 0.673},
    }
    picked = select_diverse_ema_soup_shadows(fast_swa85, ema_evals=evals, max_candidates=3)
    assert picked[0] == "power_s015"
    assert picked[1] == "swa_85"  # distinct family prioritized before second power_*
    assert picked[2] == "power_s03"  # highest-scoring remaining
    assert select_diverse_ema_soup_shadows(["raw"]) == []

    # 2. Diversity & build_in_run_ema_soup + CLI --from-run-dir with real alias reconciliation
    model = _AliasedTinyStudent()
    run_dir = tmp_path / "run_demo"
    cand_dir = run_dir / "ema_soup_candidates"
    cand_dir.mkdir(parents=True)

    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    deltas = {"swa_75": 0.1, "power_s015": 0.4, "swa_90": 0.7}
    manifest_entries = []
    for sname, dval in deltas.items():
        sd_i = {k: (v + dval if v.is_floating_point() else v.clone()) for k, v in base_sd.items()}
        # Deliberately corrupt alias on one copy to verify alias reconciliation enforces 0.0 diff
        if sname == "swa_75":
            sd_i["feature_encoder.backbone.0.weight"] = sd_i["backbone.0.weight"] + 99.0
        cp = cand_dir / f"{sname}.ckpt"
        torch.save(
            {
                "arch": "tiny_aliased_test",
                "ref_hw": [384, 640],
                "window_t": 8,
                "ema_name": sname,
                "ema_model": sd_i,
            },
            cp,
        )
        manifest_entries.append({"ema_name": sname, "path": str(cp), "davis17_jf": 0.70})
    (cand_dir / "manifest.json").write_text(json.dumps({"candidates": manifest_entries}), encoding="utf-8")

    discovered = discover_ema_soup_candidates(run_dir)
    assert [p.stem for p in discovered] == ["swa_75", "power_s015", "swa_90"]

    soup_out = tmp_path / "in_run_soup.ckpt"
    soup_ckpt = build_in_run_ema_soup(run_dir, model=model, out_path=soup_out)
    assert soup_out.is_file()
    assert soup_ckpt["arch"] == "tiny_aliased_test"
    assert soup_ckpt["ref_hw"] == [384, 640]
    assert soup_ckpt["window_t"] == 8
    sm = soup_ckpt["soup_metadata"]
    assert sm["method"] == "in_run_ema_soup"
    assert sm["shadow_names"] == ["swa_75", "power_s015", "swa_90"]
    assert sm["max_alias_diff"] == 0.0
    assert sm["shadow_diversity"]["max_rel_l2"] > 0.0
    assert len(sm["shadow_diversity"]["pairs"]) == 3
    # Mean of (0.1, 0.4, 0.7) == 0.4 -> exact FP64 average match
    expected_w = base_sd["backbone.0.weight"] + 0.4
    assert torch.allclose(soup_ckpt["ema_model"]["backbone.0.weight"], expected_w, atol=1e-6)
    model.load_state_dict(soup_ckpt["ema_model"], strict=True)
    alias_diff, n_pairs = verify_alias_parity(soup_ckpt["ema_model"], model=model)
    assert alias_diff == 0.0 and n_pairs > 0

    # Pairwise diversity of identical SDs is exact 0.0 / cosine 1.0
    ident = compute_state_dict_pairwise_diversity([base_sd, base_sd], labels=["a", "b"])
    assert ident["max_rel_l2"] == 0.0 and ident["min_cosine"] == 1.0

    # CLI --from-run-dir smoke
    cli_out = tmp_path / "cli_in_run_soup.ckpt"
    model_soup_main(["--from-run-dir", str(run_dir), "--shadows", "swa_75", "swa_90", "--out", str(cli_out)])
    assert cli_out.is_file()
    cli_ck = torch.load(cli_out, map_location="cpu", weights_only=False)
    assert cli_ck["soup_metadata"]["shadow_names"] == ["swa_75", "swa_90"]


def test_wave21_base_config_defaults_and_cli_validation(tmp_path: Path) -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert float(cfg["train"]["new_module_lr_mult"]) == 1.0
    assert float(cfg["train"]["backbone_lr_scale"]) == 1.0
    assert cfg["ema"]["save_soup_candidates"] is False

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{REPO_ROOT}:/home/catid/edge_video:/home/catid/multidim"
    for bad_args in (
        ["--new-module-lr-mult", "0"],
        ["--backbone-lr-mult", "-0.5"],
        ["--teacher-logit-weight", "-0.1"],
        ["--teacher-mode", "full_video", "--teacher-features-only", "1"],
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.train_distill",
                "--config",
                str(REPO_ROOT / "configs" / "base_distill.yaml"),
                "--run-dir",
                str(tmp_path / "bad_run"),
                *bad_args,
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"Expected failure for {bad_args}, got rc=0"


def test_wave21_e2e_cpu_warmstart_diff_lr_full_video_and_ema_soup_candidates(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=6, hw=(64, 96))

    base_cfg_path = tmp_path / "tiny_w21.yaml"
    base_cfg_path.write_text(
        yaml.safe_dump(
            {
                "base_config": str(REPO_ROOT / "configs" / "base_distill.yaml"),
                "model": {
                    "arch": "toy_video_vos_w18",
                    "grad_checkpointing": False,
                    "fft_backend": "torch_fft",
                    "ref_hw": [64, 96],
                    "window_t": 4,
                },
                "teacher": {"model_id": "mock", "enabled": True, "features_only": True, "compile_mode": "none"},
                "data": {
                    "train_manifest": str(manifest),
                    "data_root": str(data_root),
                    "clip_len": 4,
                    "stage1_clip_len": 4,
                    "crop_h": 64,
                    "crop_w": 96,
                    "max_objects": 2,
                    "num_workers": 0,
                },
                "eval": {
                    "val_davis_manifest": str(manifest),
                    "val_mose_manifest": None,
                    "val_ytvos_manifest": None,
                    "val_autolabel_manifest": None,
                    "val_autolabel_v2_manifest": None,
                    "max_short_side": 64,
                    "max_long_side": 96,
                    "window_size": 4,
                    "max_videos": 1,
                },
                "train": {
                    "compile_mode": "none",
                    "compile_warmup_steps": 0,
                    "bf16": False,
                    "adamw_fused": False,
                    "batch_size": 1,
                    "grad_accum": 1,
                    "stage1_batch_size": 1,
                    "stage1_grad_accum": 1,
                    "val_every_sec": 99999,
                    "save_every_sec": 99999,
                    "log_every": 1,
                },
                "loss": {
                    "stage1_frac": 0.65,
                    "stage1_logit_weight": 0.0,
                    "logit_weight": 0.0,
                    "feat_weight": 0.5,
                    "stage1_feat_weight": 0.5,
                },
            }
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["DISTILL_VOS_ENV_ROOT"] = str(tmp_path / "env_home")
    env["TMPDIR"] = str(tmp_path / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = f"{REPO_ROOT}:/home/catid/edge_video:/home/catid/multidim"

    # Run A: Default OFF -> verify NO ema_soup_candidates directory is created, produce warm-start source ckpt
    run_a = tmp_path / "run_a"
    proc_a = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train_distill",
            "--config",
            str(base_cfg_path),
            "--run-dir",
            str(run_a),
            "--time-budget-sec",
            "0",
            "--total-steps",
            "2",
            "--ema-mode",
            "hexa_swa",
            "--no-resume",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_a.returncode == 0, f"Run A failed:\nSTDOUT:\n{proc_a.stdout}\nSTDERR:\n{proc_a.stderr}"
    assert not (run_a / "ema_soup_candidates").exists(), "Default OFF must not create ema_soup_candidates/"

    # Drop 2 parameter keys from Run A best.ckpt to simulate --init-strict false new-module warm-start!
    src_ck = torch.load(run_a / "best.ckpt", map_location="cpu", weights_only=False)
    src_sd = dict(src_ck["ema_model"])
    dropped_keys = [k for k in sorted(src_sd.keys()) if "mask_decoder" in k or "head" in k][:2]
    if not dropped_keys:
        dropped_keys = sorted(src_sd.keys())[-2:]
    for dk in dropped_keys:
        src_sd.pop(dk, None)
    partial_ckpt = tmp_path / "partial_warmstart.ckpt"
    torch.save({"arch": src_ck["arch"], "ref_hw": src_ck["ref_hw"], "window_t": src_ck["window_t"], "ema_model": src_sd}, partial_ckpt)

    # Run B: ALL Wave-21 flags ON (--init-strict false + --new-module-lr-mult 5.0 + --backbone-lr-mult 0.5
    # + --freeze-backbone-frac 0.25 + --teacher-mode full_video + --teacher-logit-weight 0.5 + --save-ema-soup-candidates)
    run_b = tmp_path / "run_b"
    cmd_b = [
        sys.executable,
        "-m",
        "src.train_distill",
        "--config",
        str(base_cfg_path),
        "--run-dir",
        str(run_b),
        "--time-budget-sec",
        "0",
        "--total-steps",
        "8",
        "--optimizer",
        "muon",
        "--muon-lr",
        "1e-3",
        "--lr",
        "5e-4",
        "--init-from",
        str(partial_ckpt),
        "--init-strict",
        "false",
        "--new-module-lr-mult",
        "5.0",
        "--backbone-lr-mult",
        "0.5",
        "--freeze-backbone-frac",
        "0.25",
        "--teacher-mode",
        "full_video",
        "--teacher-logit-weight",
        "0.5",
        "--teacher-stop-frac",
        "0.65",
        "--teacher-decay-mode",
        "cosine",
        "--teacher-taper-start",
        "0.40",
        "--ema-mode",
        "hexa_swa",
        "--save-ema-soup-candidates",
        "--no-resume",
    ]
    proc_b = subprocess.run(cmd_b, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert proc_b.returncode == 0, f"Run B failed:\nSTDOUT:\n{proc_b.stdout}\nSTDERR:\n{proc_b.stderr}"

    sum_b = json.loads((run_b / "summary.json").read_text(encoding="utf-8"))
    assert sum_b["new_module_lr_mult"] == 5.0
    assert sum_b["backbone_lr_scale"] == 0.5
    assert sum_b["new_module_param_count"] > 0
    assert sum_b["teacher_features_only"] is False
    assert sum_b["teacher_logit_weight"] == 0.5
    assert sum_b["stage1_logit_weight"] == 0.5
    assert sum_b["save_ema_soup_candidates"] is True
    assert sum_b["nan_skips"] == 0
    assert [c["ema_name"] for c in sum_b["ema_soup_candidates"]] == ["swa_75", "power_s015", "swa_90"]

    # Verify metrics.jsonl shows live full_video logit KD in S1 and exact 0.0 post-drop in S2!
    rows = [json.loads(ln) for ln in (run_b / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_rows = [r for r in rows if r.get("type") == "train"]
    assert len(train_rows) == 8
    assert any(float(r.get("loss_logit_kd", 0.0)) > 0.0 for r in train_rows[:5])
    assert all(float(r.get("loss_logit_kd", 0.0)) == 0.0 for r in train_rows[6:])

    # Verify saved EMA soup candidates are pure-student & build verified in-run soup
    cand_paths = discover_ema_soup_candidates(run_b)
    assert len(cand_paths) == 3
    for cp in cand_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        sd, src_k, _ = extract_checkpoint_state_dict(ck, source="auto")
        assert src_k == "ema_model"
        assert not any(tok in k for k in sd for tok in ("teacher", "projector", "wrapper", "_orig_mod"))
        assert ck["ref_hw"] == [64, 96] and ck["window_t"] == 4

    soup_ck = build_in_run_ema_soup(run_b, out_path=tmp_path / "run_b_ema_soup.ckpt")
    assert soup_ck["soup_metadata"]["max_alias_diff"] == 0.0
    assert soup_ck["soup_metadata"]["shadow_names"] == ["swa_75", "power_s015", "swa_90"]

    # Verify seamless RESUME with --new-module-lr-mult 5.0 (persisted new_module_missing_keys -> exact optimizer groups!)
    cmd_resume = [arg for arg in cmd_b if arg != "--no-resume"]
    cmd_resume[cmd_resume.index("8")] = "10"
    proc_r = subprocess.run(cmd_resume, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert proc_r.returncode == 0, f"Run B resume failed:\nSTDOUT:\n{proc_r.stdout}\nSTDERR:\n{proc_r.stderr}"
    sum_r = json.loads((run_b / "summary.json").read_text(encoding="utf-8"))
    assert sum_r["steps_completed"] == 10
    assert sum_r["new_module_param_count"] == sum_b["new_module_param_count"]
