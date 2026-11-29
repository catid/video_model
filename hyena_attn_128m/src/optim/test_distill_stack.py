"""Comprehensive unit & adversarial edge-case test suite for the VOS Distillation Stack.

Tests:
1. HardVOSLoss parity with verified `edge_video` loss, DAVIS void-255, and exact 0.0 gradient
   on frame-0 and mid-video prompt frames/pixels (zero prompt leakage).
2. MultiScaleFeatureKDLoss + FeatureProjectorBank (LN/GN/MLP, non-divisible spatial alignment,
   static-frame temporal-delta stability, cosine decay schedule).
3. MaskLogitKDLoss (exact zero-floor KL when student==teacher, exact zero prompt leakage,
   void-255 masking, boundary-weighted edge boost, 1/4-res teacher alignment).
4. SpatialAffinityKDLoss (`self_sim`, `temporal_sim`, `both`, `proto_contrast`, max_tokens).
5. DistillVOSLoss (2-stage video-native schedule, `scene_mem_feat_16` routing, backbone-only mode).
6. MultiEMATracker + Karras EDM2 Power-EMA exact formula, sigma_rel inversion, fused vs naive
   parity, pointer-preserving `apply_shadow`, automatic `clear_static_filter_cache()`, resume.
7. `train_distill` video-native `T>=4` guard, `/tmp` & `cuda-13.5` cache guards, and CLI flag
   parity with `orchestrator/launch_distill.py`.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn

# Ensure /home/catid/distill_vos and /home/catid/multidim (nvSubquadratic) are importable
_ROOT = Path("/home/catid/distill_vos")
for _p in (str(_ROOT), "/home/catid/multidim"):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from src.losses import (
    DistillVOSLoss,
    FeatureProjectorBank,
    HardVOSLoss,
    MaskLogitKDLoss,
    MultiScaleFeatureKDLoss,
    SpatialAffinityKDLoss,
    soft_aggregate_logits,
)
from src.optim.ema import (
    EMAConfig,
    MultiEMATracker,
    build_multi_ema_from_config,
    default_distill_ema_configs,
    power_ema_gamma_from_sigma,
    power_ema_sigma_from_gamma,
)
from src.train_distill import (
    DistillTrainWrapper,
    _MockVideoTeacher,
    _ToyVideoVOSForTests,
    _apply_ema_mode_override,
    _ensure_home_caches,
    _set_cosine_lr_by_progress,
)


def _make_synthetic_clip(
    b: int = 2,
    t: int = 6,
    k: int = 3,
    h: int = 33,  # Deliberately odd / non-divisible spatial size!
    w: int = 51,
    seed: int = 123,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    # Build targets with:
    # - Object 1 prompted at t=0
    # - Object 2 prompted MID-VIDEO at t=3 (tests mid-video zero-leakage!)
    # - Object 3 padded (valid_objects=False on batch 0, valid on batch 1 prompted at t=0)
    # - Void pixels (255) scattered across all frames
    masks = torch.zeros((b, t, h, w), dtype=torch.long)
    masks[:, :, 4:14, 5:20] = 1
    masks[:, 3:, 16:28, 22:40] = 2  # Mid-video entering object!
    masks[1, :, 20:30, 4:15] = 3
    # Official DAVIS void-255 pixels
    masks[:, :, :3, :5] = 255
    masks[:, 4, 10:15, 10:15] = 255

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 3, 1] = True  # Mid-video prompt at t=3 for obj 2!
    has_prompt[1, 0, 2] = True

    valid_objects = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)

    obj_logits = torch.randn((b, t, k, h, w), generator=g, dtype=torch.float32)
    teacher_logits = torch.randn((b, t, k, h, w), generator=g, dtype=torch.float32)
    aux_obj = torch.randn((b, t, k, max(h // 8, 4), max(w // 8, 4)), generator=g, dtype=torch.float32)

    return {
        "masks": masks,
        "has_prompt": has_prompt,
        "valid_objects": valid_objects,
        "obj_logits": obj_logits,
        "teacher_logits": teacher_logits,
        "aux_obj": aux_obj,
    }


def test_hard_vos_zero_prompt_leakage_and_void255() -> None:
    data = _make_synthetic_clip()
    obj_logits = data["obj_logits"].clone().requires_grad_(True)
    hp = data["has_prompt"]
    vo = data["valid_objects"]
    seen = (hp.long().cumsum(dim=1) > 0) & vo[:, None, :]
    logits = soft_aggregate_logits(obj_logits, valid_objects=vo, seen_objects=seen)
    aux = soft_aggregate_logits(data["aux_obj"].clone().requires_grad_(True), valid_objects=vo, seen_objects=seen)

    loss_fn = HardVOSLoss(bootstrapped_top_p=0.2, warmup_steps=0, warmup_frac=0.0)
    res = loss_fn(
        outputs={"logits": logits, "obj_logits": obj_logits, "aux_logits_8": aux},
        target_masks=data["masks"],
        has_prompt=hp,
        valid_objects=vo,
        step=10,
        progress=0.5,
    )
    assert torch.isfinite(res["loss"])
    res["loss"].backward()

    grad = obj_logits.grad
    assert grad is not None
    # 1. Exact 0.0 gradient on frame t=0 (all objects prompted or unseen)
    assert grad[:, 0].abs().max().item() == 0.0
    # 2. Exact 0.0 gradient on mid-video object k=1 BEFORE and ON its prompt frame (t <= 3)!
    assert grad[:, :4, 1].abs().max().item() == 0.0
    # 3. Non-zero gradient on object k=1 AFTER its prompt frame (t >= 4)!
    assert grad[:, 4:, 1].abs().max().item() > 0.0
    # 4. Exact 0.0 gradient on padded invalid object slot (batch 0, k=2)!
    assert grad[0, :, 2].abs().max().item() == 0.0
    # 5. Exact 0.0 gradient on DAVIS void-255 pixels!
    void_mask = (data["masks"] == 255).unsqueeze(2).expand_as(grad)
    assert grad[void_mask].abs().max().item() == 0.0
    # 6. Exact 0.0 gradient on pixels belonging to object k=1 on its mid-video prompt frame t=3
    #    even for OTHER already-tracked object k=0!
    obj2_pix_t3 = data["masks"][:, 3] == 2  # [B, H, W]
    assert grad[:, 3, 0][obj2_pix_t3].abs().max().item() == 0.0


def test_hard_vos_parity_with_edge_video() -> None:
    edge_loss_path = Path("/home/catid/edge_video/src/losses/vos_loss.py")
    if not edge_loss_path.is_file():
        pytest.skip("edge_video reference not found")

    import importlib.util

    spec = importlib.util.spec_from_file_location("_ref_edge_vos_loss", str(edge_loss_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data = _make_synthetic_clip(h=32, w=48)
    hp, vo = data["has_prompt"], data["valid_objects"]
    seen = (hp.long().cumsum(dim=1) > 0) & vo[:, None, :]

    o1 = data["obj_logits"].clone().requires_grad_(True)
    l1 = soft_aggregate_logits(o1, valid_objects=vo, seen_objects=seen)
    a1 = soft_aggregate_logits(data["aux_obj"].clone(), valid_objects=vo, seen_objects=seen)

    o2 = data["obj_logits"].clone().requires_grad_(True)
    l2 = soft_aggregate_logits(o2, valid_objects=vo, seen_objects=seen)
    a2 = soft_aggregate_logits(data["aux_obj"].clone(), valid_objects=vo, seen_objects=seen)

    ref_fn = mod.EdgeVOSLoss(bootstrapped_top_p=0.15, warmup_steps=100)
    new_fn = HardVOSLoss(bootstrapped_top_p=0.15, warmup_steps=100, warmup_frac=None)

    r_ref = ref_fn({"logits": l1, "obj_logits": o1, "aux_logits_8": a1}, data["masks"], hp, vo, step=40)
    r_new = new_fn({"logits": l2, "obj_logits": o2, "aux_logits_8": a2}, data["masks"], hp, vo, step=40)

    assert abs(r_ref["loss"].item() - r_new["loss"].item()) < 1e-6
    r_ref["loss"].backward()
    r_new["loss"].backward()
    assert torch.allclose(o1.grad, o2.grad, atol=1e-6, rtol=1e-5)


def test_mask_logit_kd_zero_floor_zero_leakage_and_boundary() -> None:
    data = _make_synthetic_clip()
    hp, vo, masks = data["has_prompt"], data["valid_objects"], data["masks"]

    # 1. Exact 0.0 loss when student == teacher
    kd = MaskLogitKDLoss(temperature=2.0, binary_weight=1.0, multiclass_weight=0.5, boundary_alpha=2.0)
    same = data["teacher_logits"].clone().requires_grad_(True)
    r_same = kd(same, data["teacher_logits"], hp, vo, masks)
    assert abs(r_same["loss_logit_kd"].item()) < 1e-6
    assert abs(r_same["loss_logit_bin"].item()) < 1e-6
    assert abs(r_same["loss_logit_mc"].item()) < 1e-6

    # 2. Strict zero prompt leakage & void-255 exclusion
    s_logits = data["obj_logits"].clone().requires_grad_(True)
    # Test 1/4-resolution teacher logits alignment simultaneously
    t_low = torch.nn.functional.avg_pool2d(
        data["teacher_logits"].flatten(0, 1), kernel_size=2, stride=2
    ).reshape(2, 6, 3, 16, 25)
    res = kd(s_logits, t_low, hp, vo, masks)
    assert torch.isfinite(res["loss_logit_kd"]) and res["loss_logit_kd"].item() > 0.0
    res["loss_logit_kd"].backward()

    grad = s_logits.grad
    assert grad is not None
    assert grad[:, 0].abs().max().item() == 0.0
    assert grad[:, :4, 1].abs().max().item() == 0.0
    assert grad[:, 4:, 1].abs().max().item() > 0.0
    assert grad[0, :, 2].abs().max().item() == 0.0
    void_mask = (masks == 255).unsqueeze(2).expand_as(grad)
    assert grad[void_mask].abs().max().item() == 0.0
    obj2_pix_t3 = masks[:, 3] == 2
    assert grad[:, 3, 0][obj2_pix_t3].abs().max().item() == 0.0


def test_multiscale_feature_kd_projectors_and_static_frames() -> None:
    b, t = 2, 4
    student_dims = {"feat_4": 64, "feat_8": 128, "feat_16": 256}
    teacher_dims = {"feat_4": 256, "feat_8": 256, "feat_16": 256}

    for norm_kind, ptype in [("ln", "conv1x1"), ("gn", "conv1x1"), ("ln", "mlp")]:
        bank = FeatureProjectorBank(student_dims, teacher_dims, proj_norm=norm_kind, proj_type=ptype)
        s_feats = {
            "feat_4": torch.randn(b, t, 64, 24, 40, requires_grad=True),
            "feat_8": torch.randn(b, t, 128, 12, 20, requires_grad=True),
            "feat_16": torch.randn(b, t, 256, 6, 10, requires_grad=True),
        }
        # Deliberately test off-by-1 spatial alignment on feat_4 AND static identical frames for teacher!
        t16_static = torch.randn(b, 1, 256, 6, 10).expand(b, t, 256, 6, 10).contiguous()
        t_feats = {
            "feat_4": torch.randn(b, t, 256, 25, 41),
            "feat_8": torch.randn(b, t, 256, 12, 20),
            "feat_16": t16_static,
        }
        proj = bank(s_feats)
        kd = MultiScaleFeatureKDLoss(
            cosine_weight=1.0,
            l1_weight=1.0,
            l2_weight=0.5,
            temporal_delta_weight=0.5,
        )
        out = kd(proj, t_feats, batch_size=b)
        assert torch.isfinite(out["loss_feat"])
        assert torch.isfinite(out["loss_temp_delta"])
        out["loss_feat"].backward()
        for name, p in bank.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_spatial_affinity_kd_all_modes() -> None:
    b, t = 2, 4
    s_f16 = torch.randn(b, t, 96, 12, 20, requires_grad=True)
    t_f16 = torch.randn(b, t, 256, 12, 20)
    masks = torch.zeros(b, t, 96, 160, dtype=torch.long)
    masks[:, :, 20:60, 40:100] = 1
    masks[:, :, :5, :5] = 255

    for mode in ("self_sim", "temporal_sim", "both", "proto_contrast"):
        s_in = s_f16.detach().clone().requires_grad_(True)
        aff = SpatialAffinityKDLoss(mode=mode, max_tokens=128)
        loss = aff({"feat_16": s_in}, {"feat_16": t_f16}, target_masks=masks, batch_size=b)
        assert torch.isfinite(loss)
        loss.backward()
        assert s_in.grad is not None and torch.isfinite(s_in.grad).all()


def test_distill_vos_loss_two_stage_and_scene_mem_feat16() -> None:
    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=2.0,
        feat_schedule="cosine",
        feat_min_ratio=0.25,
        logit_weight=1.0,
        affinity_weight=0.5,
        teacher_feat16_key="scene_mem_feat_16",
        stage1_frac=0.3,
        stage1_gt_weight=0.2,
        stage1_feat_weight=3.0,
        stage1_logit_weight=0.0,
        stage1_affinity_weight=0.5,
    )
    # Stage 1 check
    st1, w_gt1, w_f1, w_l1, w_a1 = crit.current_weights(0.1)
    assert (st1, w_gt1, w_f1, w_l1, w_a1) == (1, 0.2, 3.0, 0.0, 0.5)
    # Stage 2 start -> full feat_weight; Stage 2 end -> feat_weight * 0.25
    st2a, w_gt2a, w_f2a, w_l2a, _ = crit.current_weights(0.3)
    st2b, _, w_f2b, _, _ = crit.current_weights(1.0)
    assert st2a == 2 and st2b == 2
    assert abs(w_f2a - 2.0) < 1e-6 and abs(w_f2b - 0.5) < 1e-6

    # Full forward with SAM2.1 `mask_logits` + `scene_mem_feat_16` key names
    student = _ToyVideoVOSForTests()
    teacher = _MockVideoTeacher((256, 256, 256))
    bank = FeatureProjectorBank({"feat_4": 32, "feat_8": 64, "feat_16": 96}, teacher.feature_dims)
    wrapper = DistillTrainWrapper(student, bank)

    frames = torch.randn(2, 4, 3, 64, 96)
    masks = torch.zeros(2, 4, 64, 96, dtype=torch.long)
    masks[:, :, 16:40, 20:60] = 1
    pm = torch.zeros(2, 4, 2, 64, 96)
    pm[:, 0, 0] = (masks[:, 0] == 1).float()
    hp = torch.zeros(2, 4, 2, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, False], [True, False]])

    t_raw = teacher(frames, pm, hp, vo)
    # Rename to exact SAM2.1 teacher output schema from #179
    t_out = {
        "feat_4": t_raw["feat_4"],
        "feat_8": t_raw["feat_8"],
        "feat_16": t_raw["feat_16"] * 0.0,  # Should be overridden by scene_mem_feat_16!
        "scene_mem_feat_16": t_raw["feat_16"],
        "mask_logits": t_raw["obj_logits"],
    }

    # Test Stage 1 backbone-only mode AND Stage 2 full clip mode
    s_out1, proj1 = wrapper(frames, pm, hp, vo, backbone_only=True)
    r1 = crit(s_out1, masks, hp, vo, t_out, proj1, progress=0.1, backbone_only_mode=True)
    assert torch.isfinite(r1["loss"]) and r1["loss_gt"].item() == 0.0 and r1["loss_feat"].item() > 0.0

    s_out2, proj2 = wrapper(frames, pm, hp, vo, backbone_only=False)
    r2 = crit(s_out2, masks, hp, vo, t_out, proj2, progress=0.6, backbone_only_mode=False)
    assert torch.isfinite(r2["loss"])
    assert r2["loss_gt"].item() > 0.0 and r2["loss_feat"].item() > 0.0 and r2["loss_logit_kd"].item() > 0.0
    r2["loss"].backward()


def test_karras_power_ema_math_and_multi_ema_pointer_preservation() -> None:
    # 1. Exact EDM2 sigma_rel <-> gamma round-trip
    for sigma in (0.05, 0.10, 0.15, 0.20):
        g = power_ema_gamma_from_sigma(sigma)
        assert abs(power_ema_sigma_from_gamma(g) - sigma) < 1e-9
    assert abs(power_ema_gamma_from_sigma(0.05) - 16.971) < 0.01
    assert abs(power_ema_gamma_from_sigma(0.10) - 6.942) < 0.01

    # 2. Exact Power-EMA formula: beta_1 = 0, beta_t = (1 - 1/t)^(gamma + 1)
    c_pow = EMAConfig(name="pow", mode="power", gamma=7.0)
    assert c_pow.compute_decay(1) == 0.0
    for t in (2, 10, 500, 2000):
        expected = (1.0 - 1.0 / t) ** 8.0
        assert abs(c_pow.compute_decay(t) - expected) < 1e-12

    # 3. Fused _foreach_lerp_ parity vs exact manual EMA + pointer preservation + filter cache clear
    class _CacheTrackingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16, 16))
            self.b = nn.Parameter(torch.zeros(16))
            self.clears = 0

        def clear_static_filter_cache(self) -> None:
            self.clears += 1

    model = _CacheTrackingModel()
    tracker = MultiEMATracker(model, default_distill_ema_configs(storage_dtype="fp32"))
    orig_ptrs = [p.data_ptr() for p in model.parameters()]

    # Track manual reference for power_s05 and warmup_998
    ref_pow = [p.detach().clone() for p in model.parameters()]
    ref_wup = [p.detach().clone() for p in model.parameters()]
    g05 = power_ema_gamma_from_sigma(0.05)

    for step in range(1, 12):
        with torch.no_grad():
            model.w.add_(0.1 * step)
            model.b.add_(-0.05 * step)
        tracker.update(model)

        b_pow = 0.0 if step == 1 else (1.0 - 1.0 / step) ** (g05 + 1.0)
        b_wup = min(0.998, (1.0 + step) / (10.0 + step))
        for i, p in enumerate(model.parameters()):
            ref_pow[i] = b_pow * ref_pow[i] + (1.0 - b_pow) * p.detach()
            ref_wup[i] = b_wup * ref_wup[i] + (1.0 - b_wup) * p.detach()

    raw_w_before = model.w.detach().clone()
    with tracker.apply_shadow("power_s05", model):
        assert [p.data_ptr() for p in model.parameters()] == orig_ptrs
        assert model.clears == 1
        assert torch.allclose(model.w, ref_pow[0], atol=1e-5)
        assert torch.allclose(model.b, ref_pow[1], atol=1e-5)
    assert model.clears == 2
    assert [p.data_ptr() for p in model.parameters()] == orig_ptrs
    assert torch.allclose(model.w, raw_w_before, atol=0.0)

    with tracker.apply_shadow("warmup_998", model):
        assert torch.allclose(model.w, ref_wup[0], atol=1e-5)

    # 4. Exact checkpoint save / load round-trip
    sd = tracker.state_dict()
    model2 = _CacheTrackingModel()
    tracker2 = MultiEMATracker(model2, default_distill_ema_configs(storage_dtype="fp32"))
    tracker2.load_state_dict(sd)
    with tracker2.apply_shadow("power_s05", model2):
        assert torch.allclose(model2.w, ref_pow[0], atol=1e-6)


def test_env_guards_and_ema_override() -> None:
    old_cuda = os.environ.get("CUDA_HOME")
    try:
        os.environ["CUDA_HOME"] = "/usr/local/cuda-13.5"
        with pytest.raises(ValueError, match="13.5"):
            _ensure_home_caches()
    finally:
        if old_cuda is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = old_cuda

    cfg: Dict = {}
    _apply_ema_mode_override(cfg, "sigma:0.05")
    model = nn.Linear(4, 4)
    tr = build_multi_ema_from_config(model, cfg["ema"])
    assert tr is not None and tr.names == ["power_s05"]

    opt = torch.optim.SGD([{"params": list(model.parameters()), "lr": 1e-3, "base_lr": 1e-3}])
    lr_start = _set_cosine_lr_by_progress(opt, progress=0.05, warmup_frac=0.05, min_lr_ratio=0.01, step=50)
    lr_end = _set_cosine_lr_by_progress(opt, progress=1.0, warmup_frac=0.05, min_lr_ratio=0.01, step=1000)
    assert abs(lr_start - 1e-3) < 1e-9
    assert abs(lr_end - 1e-5) < 1e-9


def test_video_native_clip_len_guard_and_orchestrator_cli_parity() -> None:
    import subprocess

    # 1. Verify every CLI flag emitted by orchestrator/launch_distill.py is accepted by train_distill.py
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(_ROOT),
    )
    help_text = proc.stdout
    required_flags = [
        "--run-dir",
        "--config",
        "--arch",
        "--teacher",
        "--time-budget-sec",
        "--total-steps",
        "--batch-size",
        "--grad-accum",
        "--lr",
        "--seed",
        "--stage1-frac",
        "--val-every-sec",
        "--val-every",
        "--ema-mode",
        "--compile-mode",
        "--init-from",
        "--no-resume",
        "--final-full-eval",
    ]
    for flag in required_flags:
        assert flag in help_text, f"Missing CLI flag {flag} required by orchestrator/launch_distill.py"

    # 2. Verify video-native guard rejects still-image T=1 config cleanly
    bad_cfg_path = Path("/home/catid/distill_vos_env/tmp/test_bad_t1_cfg.yaml")
    bad_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    bad_cfg_path.write_text(
        "data:\n  clip_len: 1\n  stage1_clip_len: 1\nmodel:\n  arch: toy_video_vos\n",
        encoding="utf-8",
    )
    try:
        bad = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.train_distill",
                "--config",
                str(bad_cfg_path),
                "--run-dir",
                "/home/catid/distill_vos_env/tmp/test_bad_t1_run",
            ],
            capture_output=True,
            text=True,
            cwd=str(_ROOT),
        )
        assert bad.returncode != 0
        assert "Video-native requirement violated" in (bad.stderr + bad.stdout)
    finally:
        bad_cfg_path.unlink(missing_ok=True)


def test_all_six_optimized_arch_configs_resolve_cleanly() -> None:
    from src.models import DISTILL_ARCH_NAMES
    from src.train_distill import _load_yaml_with_base

    cfg_dir = _ROOT / "configs"
    for arch in DISTILL_ARCH_NAMES:
        cfg_path = cfg_dir / f"{arch}.yaml"
        assert cfg_path.is_file(), f"Missing optimized config for {arch}: {cfg_path}"
        cfg = _load_yaml_with_base(cfg_path)
        assert cfg["model"]["arch"] == arch
        assert cfg["data"]["clip_len"] >= 4
        assert cfg["data"]["stage1_clip_len"] >= 4
        assert cfg["data"]["dataset_weights"] is None
        assert cfg["train"]["compile_mode"] == "default"
        assert cfg["train"]["compile_scope"] == "regional"
        assert cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] * 2 == 16
        assert cfg["teacher"]["teacher_hw"] == [768, 768]
        assert cfg["teacher"]["compile_mode"] == "default"


def test_regional_compile_dynamo_limits_and_eval_cache_preservation() -> None:
    """Verify regional compile raises Dynamo limits for drop_path > 0 and eval restores training caches."""
    from src.models import build_distill_vos_model
    from src.models import st_blocks
    from src.optim.eval_utils import _preserve_training_caches
    from src.train_distill import _ensure_regional_dynamo_limits

    _ensure_regional_dynamo_limits()
    assert torch._dynamo.config.recompile_limit >= 64
    assert torch._dynamo.config.cache_size_limit >= 64

    model = build_distill_vos_model(
        "vid_vit5_ha_3d_iso_128m",
        drop_path_rate=0.15,
        ref_hw=(64, 64),
        ref_t=4,
        window_t=4,
    )
    x = torch.randn(1, 4, 3, 64, 64)
    pm = torch.zeros(1, 4, 1, 64, 64)
    hp = torch.zeros(1, 4, 1, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones(1, 1, dtype=torch.bool)
    with torch.no_grad():
        _ = model(x, pm, hp, vo)

    pe_mods = [m for m in model.modules() if "grid_cache" in m._buffers]
    assert len(pe_mods) > 0
    orig_shapes = [tuple(m._buffers["grid_cache"].shape) for m in pe_mods]
    orig_ls = [m.L_cache_per_axis for m in pe_mods]
    orig_mask_keys = set(st_blocks._BLOCK_CAUSAL_MASK_CACHE.keys())
    orig_rope_keys = set(st_blocks._SPATIAL_ROPE_ANGLES_CACHE.keys())

    model.eval()
    with _preserve_training_caches(model), torch.inference_mode():
        xv = torch.randn(1, 6, 3, 96, 112)
        pmv = torch.zeros(1, 6, 1, 96, 112)
        hpv = torch.zeros(1, 6, 1, dtype=torch.bool)
        hpv[:, 0, 0] = True
        _ = model.predict_video(xv, pmv, hpv, vo, window_size=4)
        # During higher-res eval, spatial grid_cache genuinely extended
        extended_shapes = [tuple(m._buffers["grid_cache"].shape) for m in pe_mods]
        assert extended_shapes != orig_shapes

    # After context exit, exact training shapes and dict keys must be restored
    restored_shapes = [tuple(m._buffers["grid_cache"].shape) for m in pe_mods]
    restored_ls = [m.L_cache_per_axis for m in pe_mods]
    assert restored_shapes == orig_shapes
    assert restored_ls == orig_ls
    assert set(st_blocks._BLOCK_CAUSAL_MASK_CACHE.keys()) == orig_mask_keys
    assert set(st_blocks._SPATIAL_ROPE_ANGLES_CACHE.keys()) == orig_rope_keys


def test_round2_teacher_features_only_logit_decay_teacher_drop_and_fast_ema() -> None:
    """Verify all 4 Round-2 upgrades: features_only, logit_schedule, teacher_stop_frac + _ddp_zero, fast EMA, #211."""
    from src.optim.ema import fast_distill_ema_configs
    from src.train_distill import (
        DistillTrainWrapper,
        _MockVideoTeacher,
        _ToyVideoVOSForTests,
        _apply_ema_mode_override,
        _call_teacher,
        _load_yaml_with_base,
    )

    # 1. Decaying Mask Logit KD & teacher_stop_frac schedule
    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=1.5,
        feat_schedule="cosine",
        feat_min_ratio=0.2,
        logit_weight=1.0,
        logit_schedule="cosine",
        logit_min_ratio=0.0,
        affinity_weight=0.25,
        teacher_stop_frac=0.5,
    )
    st0, wg0, wf0, wl0, wa0 = crit.current_weights(0.0)
    assert st0 == 1 and wg0 == 1.0
    assert math.isclose(wf0, 1.5, rel_tol=1e-6)
    assert math.isclose(wl0, 1.0, rel_tol=1e-6)
    assert math.isclose(wa0, 0.25, rel_tol=1e-6)

    # Halfway through teacher-active window (progress=0.25 -> kd_prog=0.5): cosine mult == 0.5
    st_mid, _, wf_mid, wl_mid, _ = crit.current_weights(0.25)
    assert st_mid == 1
    assert math.isclose(wl_mid, 0.5, rel_tol=1e-5)
    assert math.isclose(wf_mid, 1.5 * (0.2 + 0.5 * 0.8), rel_tol=1e-5)

    # At and after teacher_stop_frac=0.5 -> stage 2 pure GT sharpening (all KD weights == 0.0)
    for p_post in (0.5, 0.75, 1.0):
        st_p, wg_p, wf_p, wl_p, wa_p = crit.current_weights(p_post)
        assert st_p == 2 and wg_p == 1.0
        assert wf_p == 0.0 and wl_p == 0.0 and wa_p == 0.0

    # Linear logit decay check
    crit_lin = DistillVOSLoss(logit_weight=2.0, logit_schedule="linear", logit_min_ratio=0.1, teacher_stop_frac=1.0)
    assert math.isclose(crit_lin.current_weights(0.5)[3], 2.0 * 0.55, rel_tol=1e-5)

    # 2. Fast-budget 4-shadow EMA suite & base_distill.yaml defaults
    fast_cfgs = fast_distill_ema_configs()
    assert [c.name for c in fast_cfgs] == ["power_s02", "power_s03", "power_s05", "warmup_995"]
    assert fast_cfgs[0].resolved_gamma() > fast_cfgs[1].resolved_gamma() > fast_cfgs[2].resolved_gamma()
    cfg_ema: Dict = {}
    _apply_ema_mode_override(cfg_ema, "fast_multi")
    assert [v["name"] for v in cfg_ema["ema"]["variants"]] == ["power_s02", "power_s03", "power_s05", "warmup_995"]

    base_cfg = _load_yaml_with_base(_ROOT / "configs" / "base_distill.yaml")
    assert base_cfg["teacher"]["features_only"] is False
    assert base_cfg["loss"]["logit_schedule"] == "constant"
    assert base_cfg["loss"]["logit_min_ratio"] == 0.0
    assert base_cfg["loss"]["teacher_stop_frac"] == 1.0
    assert [v["name"] for v in base_cfg["ema"]["variants"]] == ["power_s02", "power_s03", "power_s05", "warmup_995"]

    # 3. _call_teacher compiled mock (#211 _orig_mod fix) + features_only=True fast path
    mock_teacher = _MockVideoTeacher((32, 64, 96))
    compiled_mock = torch.compile(mock_teacher, backend="eager")
    frames = torch.randn(1, 4, 3, 64, 64)
    pm = torch.zeros(1, 4, 1, 64, 64)
    hp = torch.zeros(1, 4, 1, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones(1, 1, dtype=torch.bool)

    out_full = _call_teacher(compiled_mock, frames, pm, hp, vo, features_only=False)
    assert "mask_logits" in out_full and "feat_16" in out_full
    out_feat = _call_teacher(compiled_mock, frames, pm, hp, vo, features_only=True)
    assert set(out_feat.keys()) == {"feat_4", "feat_8", "feat_16"}

    # 4. DistillTrainWrapper _ddp_zero touch after teacher_stop_frac (exact 0.0 grad on all proj params!)
    student = _ToyVideoVOSForTests()
    projs = FeatureProjectorBank({"feat_4": 32, "feat_8": 64, "feat_16": 96}, {"feat_4": 32, "feat_8": 64, "feat_16": 96})
    wrapper = DistillTrainWrapper(student, projectors=projs)
    s_out, proj_out = wrapper(frames, pm, hp, vo, return_aux=True, return_features=False)
    assert proj_out is not None and "_ddp_zero" in proj_out
    assert float(proj_out["_ddp_zero"].item()) == 0.0
    loss = s_out["obj_logits"].mean() + proj_out["_ddp_zero"]
    loss.backward()
    for pname, p in projs.named_parameters():
        assert p.grad is not None, f"Projector param {pname} missing grad for DDP static_graph"
        assert float(p.grad.abs().max().item()) == 0.0


def test_muon_newtonschulz_rms_scaling_partition_zero_grad_and_resume() -> None:
    """Verify Muon NS5 orthogonality, Moonlight 0.2*sqrt(max(out,in)) RMS scaling, zero-grad safety, partitioning, and resume."""
    from src.models import build_distill_vos_model
    from src.optim.muon import (
        MuonWithAuxAdamW,
        build_muon_optimizer,
        is_muon_parameter,
        zeropower_via_newtonschulz5,
    )

    g = torch.Generator().manual_seed(2026)

    # 1. NS5 orthogonality, batched vs unbatched parity, RMS scaling ~0.2, and zero/extreme grad safety
    for shape in ((64, 64), (64, 256), (256, 64)):
        mat = torch.randn(shape, generator=g)
        orth = zeropower_via_newtonschulz5(mat, steps=5).float()
        assert torch.isfinite(orth).all()
        # Check singular values are close to 1 (quintic NS5 converges to ~[0.7, 1.3] with mean ~1)
        svals = torch.linalg.svdvals(orth)
        assert float(svals.min().item()) > 0.6 and float(svals.max().item()) < 1.35
        # Moonlight RMS-matched scaling: 0.2 * sqrt(max(out, in)) * orth -> elementwise RMS ~= 0.2
        scaled = orth * (0.2 * math.sqrt(float(max(shape))))
        rms = float(scaled.pow(2).mean().sqrt().item())
        assert 0.14 < rms < 0.24, f"Unexpected RMS={rms:.4f} for shape {shape}"

        # Batched 3D matches 2D within bf16 tolerance
        mat2 = torch.randn(shape, generator=g)
        batched = zeropower_via_newtonschulz5(torch.stack([mat, mat2], dim=0), steps=5).float()
        orth2 = zeropower_via_newtonschulz5(mat2, steps=5).float()
        assert torch.allclose(batched[0], orth, atol=2e-2, rtol=2e-2)
        assert torch.allclose(batched[1], orth2, atol=2e-2, rtol=2e-2)

    # Zero, tiny, and huge gradients must NEVER produce NaN/Inf
    z_out = zeropower_via_newtonschulz5(torch.zeros(32, 64), steps=5)
    assert torch.isfinite(z_out).all() and float(z_out.abs().max().item()) == 0.0
    for scale in (1e-12, 1e6):
        ext_out = zeropower_via_newtonschulz5(torch.randn(32, 64, generator=g) * scale, steps=5)
        assert torch.isfinite(ext_out).all()

    # 2. Parameter partitioning: hidden 2D matrices -> Muon; biases/norms/stems/heads/std_param/projectors -> AdamW
    class _PartitionProbeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 32, kernel_size=4, stride=4)
            self.hidden1 = nn.Linear(32, 64, bias=True)
            self.hidden2 = nn.Linear(64, 32, bias=False)
            self.norm = nn.LayerNorm(32)
            self.pw1x1 = nn.Conv2d(32, 64, kernel_size=1, bias=False)
            self.out_head = nn.Conv2d(64, 1, kernel_size=1)
            self.std_param = nn.Parameter(torch.ones(2, 64))
            self.embed = nn.Parameter(torch.randn(32, 32))

    net = _PartitionProbeNet()
    projs = FeatureProjectorBank({"feat_16": 32}, {"feat_16": 64})
    opt_no_1x1 = build_muon_optimizer(net, projectors=projs, lr=1e-3, muon_lr=2e-3, include_conv1x1=False, fused_adamw=False)
    muon_ids = {id(p) for grp in opt_no_1x1.param_groups if grp["use_muon"] for p in grp["params"]}
    assert id(net.hidden1.weight) in muon_ids and id(net.hidden2.weight) in muon_ids
    for must_adamw in (
        net.stem.weight,
        net.hidden1.bias,
        net.norm.weight,
        net.pw1x1.weight,
        net.out_head.weight,
        net.std_param,
        net.embed,
        *projs.parameters(),
    ):
        assert id(must_adamw) not in muon_ids

    opt_with_1x1 = build_muon_optimizer(net, projectors=projs, lr=1e-3, include_conv1x1=True, fused_adamw=False)
    muon_ids_1x1 = {id(p) for grp in opt_with_1x1.param_groups if grp["use_muon"] for p in grp["params"]}
    assert id(net.pw1x1.weight) in muon_ids_1x1
    assert id(net.out_head.weight) not in muon_ids_1x1

    # Verify real 128M student partitioning (>85% Muon, 0 leaks of std_param/head/stem/bias/norm)
    real_m = build_distill_vos_model("vid_hhha_st_heavy_128m", drop_path_rate=0.05, ref_hw=(64, 64), ref_t=4, window_t=4)
    real_opt = build_muon_optimizer(real_m, lr=5e-4, fused_adamw=False)
    msum = real_opt.param_count_summary()
    total_p = msum["muon_params"] + msum["adamw_params"]
    assert msum["muon_params"] / total_p > 0.85
    for name, p in real_m.named_parameters():
        if any(tok in name for tok in ("std_param", "out_head", "aux_head", "stem_conv", ".bias", "norm")):
            assert not is_muon_parameter(name, p), f"{name} should NOT be assigned to Muon"

    # 3. Multi-step execution (incl. exact-zero grad) + exact state_dict() resume parity
    def _make_pair() -> tuple[nn.Module, MuonWithAuxAdamW]:
        torch.manual_seed(77)
        m = _PartitionProbeNet()
        o = build_muon_optimizer(m, lr=1e-3, muon_lr=1.5e-3, include_conv1x1=True, fused_adamw=False)
        return m, o

    m_cont, o_cont = _make_pair()
    m_res, o_res = _make_pair()

    grads_seq = []
    for step_i in range(5):
        g_step = torch.Generator().manual_seed(100 + step_i)
        step_grads = []
        for p in m_cont.parameters():
            if step_i == 2 and p is m_cont.hidden2.weight:
                step_grads.append(torch.zeros_like(p))
            else:
                step_grads.append(torch.randn(p.shape, generator=g_step) * 0.1)
        grads_seq.append(step_grads)

    for step_i, step_grads in enumerate(grads_seq):
        for p, gr in zip(m_cont.parameters(), step_grads):
            p.grad = gr.clone()
        o_cont.step()
        o_cont.zero_grad(set_to_none=True)

        if step_i < 3:
            for p, gr in zip(m_res.parameters(), step_grads):
                p.grad = gr.clone()
            o_res.step()
            o_res.zero_grad(set_to_none=True)
            if step_i == 2:
                # Save & reload into brand-new model + optimizer
                m_sd = {k: v.detach().clone() for k, v in m_res.state_dict().items()}
                o_sd = o_res.state_dict()
                m_res, o_res = _make_pair()
                m_res.load_state_dict(m_sd)
                o_res.load_state_dict(o_sd)
        else:
            for p, gr in zip(m_res.parameters(), step_grads):
                p.grad = gr.clone()
            o_res.step()
            o_res.zero_grad(set_to_none=True)

    for (n1, p1), (_, p2) in zip(m_cont.named_parameters(), m_res.named_parameters()):
        assert torch.isfinite(p1).all(), f"Non-finite param {n1}"
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"Resume mismatch on {n1}"


def test_wsd_lr_schedule_and_swa_stage2_ema() -> None:
    """Verify WSD (Warmup-Stable-Decay) cosine/sqrt/linear curves and Stage-2 SWA uniform averaging."""
    from src.optim.ema import fast_distill_ema_with_swa_configs
    from src.train_distill import _set_lr_by_progress

    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
    opt = torch.optim.SGD(
        [
            {"params": list(model[0].parameters()), "lr": 1e-3, "base_lr": 1e-3, "is_projector": False},
            {"params": list(model[1].parameters()), "lr": 2e-3, "base_lr": 2e-3, "is_projector": True},
        ]
    )

    # 1. WSD flat plateau over [warmup_frac=0.05, 1 - wsd_decay_frac=0.65]
    for decay_type in ("cosine", "sqrt", "linear"):
        lr_w = _set_lr_by_progress(
            opt, progress=0.025, warmup_frac=0.05, min_lr_ratio=0.01, step=5,
            lr_schedule="wsd", wsd_decay_frac=0.35, wsd_decay_type=decay_type,
        )
        assert abs(lr_w - 0.5e-3) < 1e-9
        # Stable plateau: exact base_lr across [0.05, 0.65]
        for p_flat in (0.05, 0.25, 0.50, 0.65):
            lr_f = _set_lr_by_progress(
                opt, progress=p_flat, warmup_frac=0.05, min_lr_ratio=0.01, step=100,
                lr_schedule="wsd", wsd_decay_frac=0.35, wsd_decay_type=decay_type,
            )
            assert abs(lr_f - 1e-3) < 1e-9
            assert abs(opt.param_groups[1]["lr"] - 2e-3) < 1e-9

        # Mid-decay at p = 0.65 + 0.35 * 0.25 = 0.7375 (decay_p = 0.25)
        lr_q = _set_lr_by_progress(
            opt, progress=0.7375, warmup_frac=0.05, min_lr_ratio=0.01, step=500,
            lr_schedule="wsd", wsd_decay_frac=0.35, wsd_decay_type=decay_type,
        )
        if decay_type == "sqrt":
            expected = 1e-3 * (0.01 + 0.99 * (1.0 - 0.5))
        elif decay_type == "linear":
            expected = 1e-3 * (0.01 + 0.99 * 0.75)
        else:
            expected = 1e-3 * (0.01 + 0.5 * 0.99 * (1.0 + math.cos(math.pi * 0.25)))
        assert abs(lr_q - expected) < 1e-8

        # End of budget: exact min_lr_ratio * base_lr
        lr_end = _set_lr_by_progress(
            opt, progress=1.0, warmup_frac=0.05, min_lr_ratio=0.01, step=1000,
            lr_schedule="wsd", wsd_decay_frac=0.35, wsd_decay_type=decay_type,
        )
        assert abs(lr_end - 1e-5) < 1e-9

    # 2. Stage-2 SWA / Checkpoint-Soup EMA (`mode="swa_stage2"`, `start_frac=0.65`)
    m_swa = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m_swa.weight.fill_(0.0)
    tracker = MultiEMATracker(
        m_swa,
        [
            EMAConfig(name="swa_all", mode="swa_stage2", start_frac=0.65, update_every=1),
            EMAConfig(name="swa_e2", mode="swa_stage2", start_frac=0.65, update_every=2),
        ],
    )

    # Pre-Stage-2 updates: shadow mirrors live weights (not step-0 zeros) with num_updates == 0
    for val, prog in ((1.0, 0.10), (2.0, 0.50), (3.0, 0.64)):
        with torch.no_grad():
            m_swa.weight.fill_(val)
        tracker.update(m_swa, progress=prog)
        assert tracker.shadows["swa_all"].num_updates == 0
        with tracker.apply_shadow("swa_all", m_swa):
            assert torch.allclose(m_swa.weight, torch.full_like(m_swa.weight, val))

    # Stage-2 decay window [0.65, 1.0]: exact uniform average of captured checkpoints
    s2_vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    s2_progs = [0.65, 0.72, 0.80, 0.90, 0.99]
    for val, prog in zip(s2_vals, s2_progs):
        with torch.no_grad():
            m_swa.weight.fill_(val)
        tracker.update(m_swa, progress=prog)

    assert tracker.shadows["swa_all"].num_updates == 5
    with tracker.apply_shadow("swa_all", m_swa):
        assert torch.allclose(m_swa.weight, torch.full_like(m_swa.weight, 30.0), atol=1e-5)

    # update_every=2 captures index 0, 2, 4 -> (10 + 30 + 50) / 3 = 30.0 (3 updates)
    assert tracker.shadows["swa_e2"].num_updates == 3
    with tracker.apply_shadow("swa_e2", m_swa):
        assert torch.allclose(m_swa.weight, torch.full_like(m_swa.weight, 30.0), atol=1e-5)

    # Checkpoint save/load round-trip + CLI override + helper preset
    sd = tracker.state_dict()
    m_swa2 = nn.Linear(8, 8, bias=False)
    tracker2 = MultiEMATracker(
        m_swa2,
        [
            EMAConfig(name="swa_all", mode="swa_stage2", start_frac=0.65, update_every=1),
            EMAConfig(name="swa_e2", mode="swa_stage2", start_frac=0.65, update_every=2),
        ],
    )
    tracker2.load_state_dict(sd)
    assert tracker2.shadows["swa_e2"].num_updates == 3
    assert tracker2.shadows["swa_e2"].window_step_count == 5
    assert "swa_stage2" in [c.name for c in fast_distill_ema_with_swa_configs()]
    cfg_ovr: Dict = {}
    _apply_ema_mode_override(cfg_ovr, "swa_stage2:0.70")
    assert cfg_ovr["ema"]["variants"][0]["mode"] == "swa_stage2"
    assert abs(cfg_ovr["ema"]["variants"][0]["start_frac"] - 0.70) < 1e-6


def test_dual_teacher_dinov2_aux_projector_and_ddp_zero() -> None:
    """Verify DINOv2Teacher hw validation, dual-teacher aux projector KD, and exact 0.0 grad after drop."""
    from src.teacher.dinov2_teacher import _validate_dinov2_hw
    from src.train_distill import _MockAuxTeacher

    # 1. DINOv2 patch-14 resolution validation
    assert _validate_dinov2_hw((336, 560), 14) == (336, 560)
    assert _validate_dinov2_hw((392, 644), 14) == (392, 644)
    assert _validate_dinov2_hw(None, 14) is None
    with pytest.raises(ValueError, match="divisible by patch_size=14"):
        _validate_dinov2_hw((384, 640), 14)

    # 2. Dual-teacher (SAM-2.1 mock + DINOv2-L mock) + independent 1x1 Conv+LN aux projector
    student = _ToyVideoVOSForTests()
    n_student_params = sum(p.numel() for p in student.parameters())
    teacher = _MockVideoTeacher((64, 64, 64))
    aux_teacher = _MockAuxTeacher(feat_dim=128)
    s_dims = {"feat_4": 32, "feat_8": 64, "feat_16": 96}
    proj = FeatureProjectorBank(s_dims, teacher.feature_dims)
    aux_proj = FeatureProjectorBank(s_dims, aux_teacher.feature_dims, scales=("feat_16",))
    wrapper = DistillTrainWrapper(student, projectors=proj, aux_projectors=aux_proj)
    # Pure student param count remains strictly unchanged!
    assert sum(p.numel() for p in wrapper.student.parameters()) == n_student_params

    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=1.5,
        logit_weight=0.0,
        aux_feat_weight=1.0,
        aux_feat_schedule="cosine",
        aux_feat_min_ratio=0.2,
        teacher_stop_frac=0.65,
    )

    frames = torch.randn(2, 4, 3, 64, 96)
    masks = torch.zeros(2, 4, 64, 96, dtype=torch.long)
    masks[:, :, 16:40, 20:60] = 1
    pm = torch.zeros(2, 4, 2, 64, 96)
    pm[:, 0, 0] = (masks[:, 0] == 1).float()
    hp = torch.zeros(2, 4, 2, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, False], [True, False]])

    # Active dual-teacher stage (progress=0.20 < 0.65)
    t_out = teacher.extract_features(frames)
    aux_out = aux_teacher.extract_features(frames)
    s_out, p_out = wrapper(frames, pm, hp, vo, return_aux=True, return_features=True)
    assert p_out is not None and "aux_feat_16" in p_out and "feat_16" in p_out
    res_on = crit(
        s_out, masks, hp, vo,
        teacher_outputs=t_out,
        projected_student_feats=p_out,
        aux_teacher_outputs=aux_out,
        progress=0.20,
    )
    assert torch.isfinite(res_on["loss"])
    assert res_on["loss_feat"].item() > 0.0 and res_on["loss_aux_feat"].item() > 0.0
    res_on["loss"].backward()
    for p in list(proj.parameters()) + list(aux_proj.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().max().item() > 0.0

    # Post-teacher-drop stage (progress=0.70 >= 0.65): exact 0.0 grad on BOTH primary and aux projectors!
    wrapper.zero_grad(set_to_none=True)
    s_out2, p_out2 = wrapper(frames, pm, hp, vo, return_aux=True, return_features=False)
    assert p_out2 is not None and "_ddp_zero" in p_out2 and float(p_out2["_ddp_zero"].item()) == 0.0
    res_off = crit(s_out2, masks, hp, vo, teacher_outputs=None, projected_student_feats=None, progress=0.70)
    assert res_off["loss_feat"].item() == 0.0 and res_off["loss_aux_feat"].item() == 0.0
    (res_off["loss"] + p_out2["_ddp_zero"]).backward()
    for pname, p in list(proj.named_parameters()) + list(aux_proj.named_parameters()):
        assert p.grad is not None, f"Missing DDP static-graph grad on {pname}"
        assert float(p.grad.abs().max().item()) == 0.0


def test_three_stage_progressive_memory_kd_schedule_and_routing() -> None:
    """Verify 3-stage `features_only -> full_video (scene_mem_feat_16 + boundary logit KD) -> teacher_off`."""
    with pytest.raises(ValueError, match="strictly < teacher_stop_frac"):
        DistillVOSLoss(stage_mem_start=0.70, teacher_stop_frac=0.65)

    crit = DistillVOSLoss(
        gt_weight=1.5,
        feat_weight=2.0,
        feat_schedule="cosine",
        feat_min_ratio=0.2,
        logit_weight=0.0,
        logit_boundary_alpha=1.0,
        aux_feat_weight=0.75,
        teacher_stop_frac=0.65,
        stage_mem_start=0.35,
        mem_stage_logit_weight=0.5,
        mem_stage_use_scene_mem_feat=True,
    )

    # Stage 1 [0, 0.35): fast features_only imprint (w_logit == 0, use_scene_mem_feat == False)
    st1 = crit.current_stage_state(0.20)
    assert st1["stage"] == 1 and st1["teacher_active"] is True
    assert st1["teacher_features_only"] is True and st1["use_scene_mem_feat"] is False
    assert st1["w_logit"] == 0.0 and st1["w_feat"] > 0.0 and st1["w_aux_feat"] > 0.0

    # Stage 2 [0.35, 0.65): full-video SAM-2.1 scene_mem_feat_16 + boundary-logit KD
    st2 = crit.current_stage_state(0.50)
    assert st2["stage"] == 2 and st2["teacher_active"] is True
    assert st2["teacher_features_only"] is False and st2["use_scene_mem_feat"] is True
    assert abs(st2["w_logit"] - 0.5) < 1e-6 and st2["w_feat"] > 0.0

    # Stage 3 [0.65, 1.0]: teacher OFF, pure GT sharpening
    st3 = crit.current_stage_state(0.65)
    assert st3["stage"] == 3 and st3["teacher_active"] is False
    assert st3["w_gt"] == 1.5 and st3["w_feat"] == 0.0 and st3["w_logit"] == 0.0 and st3["w_aux_feat"] == 0.0

    # Verify Stage 2 actually routes `scene_mem_feat_16` instead of raw `feat_16`
    student = _ToyVideoVOSForTests()
    teacher = _MockVideoTeacher((32, 64, 96))
    proj = FeatureProjectorBank({"feat_4": 32, "feat_8": 64, "feat_16": 96}, teacher.feature_dims)
    wrapper = DistillTrainWrapper(student, projectors=proj)

    frames = torch.randn(2, 4, 3, 64, 96)
    masks = torch.zeros(2, 4, 64, 96, dtype=torch.long)
    masks[:, :, 16:40, 20:60] = 1
    pm = torch.zeros(2, 4, 2, 64, 96)
    pm[:, 0, 0] = (masks[:, 0] == 1).float()
    hp = torch.zeros(2, 4, 2, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, False], [True, False]])

    s_out, p_out = wrapper(frames, pm, hp, vo, return_aux=True, return_features=True)
    t_s1 = teacher.extract_features(frames)
    r1 = crit(s_out, masks, hp, vo, teacher_outputs=t_s1, projected_student_feats=p_out, progress=0.20)
    assert r1["loss_feat"].item() > 0.0 and r1["loss_logit_kd"].item() == 0.0

    t_s2a = teacher(frames, pm, hp, vo)
    t_s2b = dict(t_s2a)
    t_s2b["scene_mem_feat_16"] = t_s2a["scene_mem_feat_16"] * -2.0 + 3.0
    r2a = crit(s_out, masks, hp, vo, teacher_outputs=t_s2a, projected_student_feats=p_out, progress=0.50)
    r2b = crit(s_out, masks, hp, vo, teacher_outputs=t_s2b, projected_student_feats=p_out, progress=0.50)
    assert r2a["loss_logit_kd"].item() > 0.0
    assert abs(r2a["loss_feat"].item() - r2b["loss_feat"].item()) > 1e-4


def test_gpu_random_occlusion_strict_prompt_frame_protection() -> None:
    """Verify GPU random occlusion strictly NEVER modifies frame 0 or any valid mid-video prompt frame."""
    import subprocess
    from src.train_distill import _load_yaml_with_base, apply_gpu_random_occlusion

    b, t, c, h, w = 2, 8, 3, 64, 96
    g = torch.Generator().manual_seed(99)
    frames = torch.randn((b, t, c, h, w), generator=g)
    frames_orig = frames.clone()

    has_prompt = torch.zeros((b, t, 3), dtype=torch.bool)
    has_prompt[:, 0, 0] = True      # Initial prompt on frame 0
    has_prompt[0, 3, 1] = True      # Mid-video entering object on clip 0, frame 3
    has_prompt[1, 5, 2] = True      # Mid-video entering object on clip 1, frame 5
    has_prompt[0, 2, 2] = True      # Invalid padded object slot -> must NOT block occlusion on (0, 2)
    valid_objects = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)

    # prob=0.0 is an exact no-op
    noop = apply_gpu_random_occlusion(frames, has_prompt, valid_objects, prob=0.0)
    assert noop is frames

    for fill_mode in ("mixed", "zero", "random_color", "noise"):
        occ_gen = torch.Generator().manual_seed(42)
        out = apply_gpu_random_occlusion(
            frames,
            has_prompt,
            valid_objects,
            prob=1.0,
            min_area_frac=0.08,
            max_area_frac=0.25,
            max_boxes=2,
            fill_mode=fill_mode,
            generator=occ_gen,
        )
        # Input tensor is NEVER mutated in-place (clean teacher safety)
        assert torch.equal(frames, frames_orig)

        # Prompt frames MUST have exact 0.0 bit-for-bit diff!
        assert float((out[:, 0] - frames[:, 0]).abs().max().item()) == 0.0
        assert float((out[0, 3] - frames[0, 3]).abs().max().item()) == 0.0
        assert float((out[1, 5] - frames[1, 5]).abs().max().item()) == 0.0

        # Eligible non-prompt frames (including clip 0 frame 2 where only an invalid slot had has_prompt=True)
        # MUST be genuinely occluded with non-zero diff and bounded fraction
        diff_mask = (out != frames).any(dim=2)  # [B, T, H, W]
        for bi, ti in ((0, 1), (0, 2), (0, 4), (0, 7), (1, 1), (1, 3), (1, 6)):
            frac = float(diff_mask[bi, ti].float().mean().item())
            assert 0.05 <= frac <= 0.55, f"Unexpected occluded frac={frac:.3f} at ({bi},{ti}) mode={fill_mode}"

    # Verify all new Wave 6 CLI flags & opt-in backward-compatible defaults in base_distill.yaml
    base_cfg = _load_yaml_with_base(_ROOT / "configs" / "base_distill.yaml")
    assert base_cfg["train"]["optimizer"] == "adamw"
    assert base_cfg["train"]["lr_schedule"] == "cosine"
    assert base_cfg["aux_teacher"]["enabled"] is False
    assert base_cfg["loss"]["stage_mem_start"] is None
    assert base_cfg["data"]["random_occlude_prob"] == 0.0

    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(_ROOT),
    )
    for flag in (
        "--optimizer",
        "--muon-lr",
        "--lr-schedule",
        "--wsd-decay-frac",
        "--wsd-decay-type",
        "--aux-teacher",
        "--stage-mem-start",
        "--random-occlude-prob",
        "--max-stride",
    ):
        assert flag in proc.stdout, f"Missing Wave 6 CLI flag {flag}"


def test_all_four_wave6_arch_configs_resolve_and_partition_cleanly() -> None:
    """Verify all 4 Wave-6 architectures have valid configs, clean build_student_model, and clean Muon partitioning."""
    from src.models import WAVE6_DISTILL_ARCH_NAMES
    from src.optim.muon import build_muon_optimizer
    from src.train_distill import _load_yaml_with_base, build_student_model

    cfg_dir = _ROOT / "configs"
    for arch in WAVE6_DISTILL_ARCH_NAMES:
        cfg_path = cfg_dir / f"{arch}.yaml"
        assert cfg_path.is_file(), f"Missing Wave-6 config for {arch}: {cfg_path}"
        cfg = _load_yaml_with_base(cfg_path)
        assert cfg["model"]["arch"] == arch
        assert cfg["data"]["clip_len"] >= 4
        assert cfg["data"]["dataset_weights"] is None
        assert cfg["train"]["compile_mode"] == "default"
        assert cfg["train"]["compile_scope"] == "regional"
        assert cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] * 2 == 16

        model = build_student_model(cfg["model"], crop_hw=(64, 64), clip_len=4)
        opt = build_muon_optimizer(model, lr=5e-4, fused_adamw=False)
        msum = opt.param_count_summary()
        tot = msum["muon_params"] + msum["adamw_params"]
        assert 125.0e6 <= tot <= 131.0e6, f"Unexpected param count {tot/1e6:.2f}M for {arch}"
        assert msum["muon_params"] / tot > 0.85, f"Low Muon coverage for {arch}: {msum}"


def test_wave7_fast_multi_swa85_and_decoupled_muon_lr() -> None:
    """Verify Wave-7 `fast_multi_swa85` EMA preset and decoupled `muon_lr` vs `adamw_lr` WSD scaling."""
    from src.optim.ema import fast_distill_ema_with_swa85_configs
    from src.optim.muon import build_muon_optimizer
    from src.train_distill import _set_lr_by_progress

    # 1. `fast_multi_swa85` preset + CLI override
    cfgs = fast_distill_ema_with_swa85_configs()
    assert [c.name for c in cfgs] == ["power_s015", "power_s02", "power_s03", "swa_85", "swa_90"]
    assert cfgs[3].mode == "swa_stage2" and abs(cfgs[3].start_frac - 0.85) < 1e-9
    assert cfgs[4].mode == "swa_stage2" and abs(cfgs[4].start_frac - 0.90) < 1e-9

    cfg_ema: Dict = {}
    _apply_ema_mode_override(cfg_ema, "fast_multi_swa85")
    m = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32))
    tracker = build_multi_ema_from_config(m, cfg_ema["ema"])
    assert tracker is not None and tracker.names == ["power_s015", "power_s02", "power_s03", "swa_85", "swa_90"]

    # Verify swa_85 stays at num_updates=0 through 0.84, activates at 0.85; swa_90 activates at 0.90
    for val, prog in ((1.0, 0.70), (2.0, 0.84), (10.0, 0.85), (20.0, 0.89), (30.0, 0.90), (50.0, 0.98)):
        with torch.no_grad():
            m[0].weight.fill_(val)
        tracker.update(m, progress=prog)
    assert tracker.shadows["swa_85"].num_updates == 4
    assert tracker.shadows["swa_90"].num_updates == 2
    with tracker.apply_shadow("swa_85", m):
        assert torch.allclose(m[0].weight, torch.full_like(m[0].weight, (10.0 + 20.0 + 30.0 + 50.0) / 4.0), atol=1e-5)
    with tracker.apply_shadow("swa_90", m):
        assert torch.allclose(m[0].weight, torch.full_like(m[0].weight, (30.0 + 50.0) / 2.0), atol=1e-5)

    # 2. Decoupled muon_lr (2x = 9.0e-4) vs adamw_lr (4.5e-4) + projector_lr_scale (1.5x) across WSD
    projs = FeatureProjectorBank({"feat_16": 32}, {"feat_16": 64})
    opt = build_muon_optimizer(
        m, projectors=projs, lr=4.5e-4, muon_lr=9.0e-4, projector_lr_scale=1.5, fused_adamw=False
    )
    for prog, exp_mult in ((0.50, 1.0), (0.7375, 0.01 + 0.99 * 0.5), (1.0, 0.01)):
        cur_lr = _set_lr_by_progress(
            opt, progress=prog, warmup_frac=0.05, min_lr_ratio=0.01, step=500,
            lr_schedule="wsd", wsd_decay_frac=0.35, wsd_decay_type="sqrt",
        )
        assert abs(cur_lr - 9.0e-4 * exp_mult) < 1e-10
        for pg in opt.param_groups:
            if pg["use_muon"]:
                assert abs(pg["lr"] - 9.0e-4 * exp_mult) < 1e-10
            elif pg["is_projector"]:
                assert abs(pg["lr"] - 4.5e-4 * 1.5 * exp_mult) < 1e-10
            else:
                assert abs(pg["lr"] - 4.5e-4 * exp_mult) < 1e-10


def test_all_wave7_arch_configs_resolve_and_partition_cleanly() -> None:
    """Verify all Wave-7 synthesis architectures have valid configs, clean dims, and leak-free Muon partitioning."""
    from src.models import WAVE7_DISTILL_ARCH_NAMES
    from src.optim.muon import build_muon_optimizer, is_muon_parameter
    from src.train_distill import _load_yaml_with_base, build_student_model, infer_student_feature_dims

    cfg_dir = _ROOT / "configs"
    for arch in WAVE7_DISTILL_ARCH_NAMES:
        cfg_path = cfg_dir / f"{arch}.yaml"
        assert cfg_path.is_file(), f"Missing Wave-7 config for {arch}: {cfg_path}"
        cfg = _load_yaml_with_base(cfg_path)
        assert cfg["model"]["arch"] == arch
        assert cfg["data"]["clip_len"] >= 4
        assert cfg["data"]["dataset_weights"] is None
        assert cfg["train"]["compile_mode"] == "default"
        assert cfg["train"]["compile_scope"] == "regional"
        assert cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] * 2 == 16

        model = build_student_model(cfg["model"], crop_hw=(64, 64), clip_len=4)
        dims = infer_student_feature_dims(model, crop_hw=(64, 64), clip_len=4, device=torch.device("cpu"))
        assert dims == {"feat_4": 128, "feat_8": 256, "feat_16": 256}, f"Unexpected dims for {arch}: {dims}"

        opt = build_muon_optimizer(model, lr=4.5e-4, muon_lr=9.0e-4, fused_adamw=False)
        msum = opt.param_count_summary()
        tot = msum["muon_params"] + msum["adamw_params"]
        assert 125.0e6 <= tot <= 131.0e6, f"Unexpected param count {tot/1e6:.2f}M for {arch}"
        assert msum["muon_params"] / tot > 0.85, f"Low Muon coverage for {arch}: {msum}"
        for name, p in model.named_parameters():
            if any(tok in name for tok in ("std_param", "out_head", "aux_head", "stem_conv", ".bias", "norm", "slot_time", "obj_queries")):
                assert not is_muon_parameter(name, p), f"{name} leaked into Muon on {arch}"


def test_wave11_teacher_s8_projector_grad_flow_and_post_drop_zero() -> None:
    """Verify opt-in SAM-2.1 high-res s8 feature KD: backward compat, grad flow, Aux-AdamW isolation, exact 0.0 post-drop grad."""
    from src.losses import ScaleFeatureProjector
    from src.optim.muon import build_muon_optimizer
    from src.train_distill import DistillTrainWrapper, _MockVideoTeacher, _ToyVideoVOSForTests

    frames = torch.randn(2, 4, 3, 64, 96)
    masks = torch.zeros(2, 4, 64, 96, dtype=torch.long)
    masks[:, :, 16:40, 20:60] = 1
    pm = torch.zeros(2, 4, 2, 64, 96)
    pm[:, 0, 0] = (masks[:, 0] == 1).float()
    hp = torch.zeros(2, 4, 2, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.tensor([[True, False], [True, False]])

    # 1. Default teacher (return_high_res_s8=False) keeps exact legacy keys
    t_default = _MockVideoTeacher((64, 64, 64))
    out_def = t_default.extract_features(frames)
    assert set(out_def.keys()) == {"feat_4", "feat_8", "feat_16"}

    # 2. Opt-in return_high_res_s8=True emits high_res_s8 [B, T, 64, H/8, W/8]
    t_s8 = _MockVideoTeacher((64, 64, 64), return_high_res_s8=True)
    out_s8 = t_s8.extract_features(frames)
    assert set(out_s8.keys()) == {"feat_4", "feat_8", "feat_16", "high_res_s8"}
    assert out_s8["high_res_s8"].shape == (2, 4, 64, 8, 12)
    assert torch.isfinite(out_s8["high_res_s8"]).all()

    # 3. Student + s8_projector inside DistillTrainWrapper: pure student param count untouched!
    student = _ToyVideoVOSForTests()
    n_student = sum(p.numel() for p in student.parameters())
    proj = FeatureProjectorBank({"feat_4": 32, "feat_8": 64, "feat_16": 96}, t_s8.feature_dims)
    s8_proj = ScaleFeatureProjector(in_channels=64, out_channels=t_s8.s8_feature_dim, proj_norm="ln", proj_type="conv1x1")
    wrapper = DistillTrainWrapper(student, projectors=proj, s8_projector=s8_proj)
    assert sum(p.numel() for p in wrapper.student.parameters()) == n_student

    # Verify s8_projector stays strictly in Aux-AdamW even with include_conv1x1=True
    opt = build_muon_optimizer(
        student, projectors=proj, s8_projector=s8_proj,
        lr=4.5e-4, muon_lr=9.0e-4, include_conv1x1=True, fused_adamw=False,
    )
    s8_ids = {id(p) for p in s8_proj.parameters()}
    for pg in opt.param_groups:
        pg_ids = {id(p) for p in pg["params"]}
        if pg_ids & s8_ids:
            assert pg["use_muon"] is False and pg["is_projector"] is True

    crit = DistillVOSLoss(
        gt_weight=1.0,
        feat_weight=1.5,
        logit_weight=0.0,
        teacher_s8_weight=0.5,
        teacher_s8_schedule="cosine",
        teacher_s8_min_ratio=0.2,
        teacher_stop_frac=0.65,
    )

    # Active teacher stage (progress=0.20 < 0.65): non-zero loss_s8_feat & grads on s8_projector + student s8
    s_out, p_out = wrapper(frames, pm, hp, vo, return_aux=True, return_features=True)
    assert p_out is not None and "high_res_s8" in p_out
    assert p_out["high_res_s8"].shape == (2, 4, 64, 8, 12)
    res_on = crit(s_out, masks, hp, vo, teacher_outputs=out_s8, projected_student_feats=p_out, progress=0.20)
    assert torch.isfinite(res_on["loss"])
    assert res_on["loss_s8_feat"].item() > 0.0
    assert res_on["w_s8_feat"].item() > 0.0
    res_on["loss"].backward()
    for pname, p in s8_proj.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().max().item() > 0.0, f"Expected non-zero grad on s8_projector.{pname}"
    assert student.s8[0].weight.grad is not None and student.s8[0].weight.grad.abs().max().item() > 0.0

    # Post-teacher-drop stage (progress=0.70 >= 0.65): exact 0.0 grad on s8_projector (DDP static_graph safe!)
    wrapper.zero_grad(set_to_none=True)
    s_out2, p_out2 = wrapper(frames, pm, hp, vo, return_aux=True, return_features=False)
    assert p_out2 is not None and "_ddp_zero" in p_out2 and float(p_out2["_ddp_zero"].item()) == 0.0
    res_off = crit(s_out2, masks, hp, vo, teacher_outputs=None, projected_student_feats=None, progress=0.70)
    assert res_off["loss_s8_feat"].item() == 0.0 and res_off["w_s8_feat"].item() == 0.0
    (res_off["loss"] + p_out2["_ddp_zero"]).backward()
    for pname, p in list(proj.named_parameters()) + list(s8_proj.named_parameters()):
        assert p.grad is not None, f"Missing DDP static-graph grad on {pname}"
        assert float(p.grad.abs().max().item()) == 0.0, f"Expected exact 0.0 post-drop grad on {pname}"


def test_wave11_decoupled_muon_wd_adamw_wd_and_momentum() -> None:
    """Verify exact decoupled `muon_wd` vs `adamw_wd` vs `no_wd=0.0` and `muon_momentum` separation."""
    from src.optim.muon import build_muon_optimizer

    class _WDProbeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden = nn.Linear(32, 32, bias=True)          # weight -> Muon, bias -> AdamW no_wd
            self.stem = nn.Conv2d(3, 32, kernel_size=4, stride=4, bias=False)  # -> AdamW decay
            self.norm = nn.LayerNorm(32)                        # -> AdamW no_wd

    # 1. Param-group separation across (muon_wd=0.02, adamw_wd=0.003, muon_momentum=0.92)
    net = _WDProbeNet()
    opt = build_muon_optimizer(
        net,
        lr=1.0e-3,
        muon_lr=2.0e-3,
        weight_decay=0.003,
        muon_weight_decay=0.02,
        muon_momentum=0.92,
        fused_adamw=False,
    )
    seen = {}
    for pg in opt.param_groups:
        for p in pg["params"]:
            seen[id(p)] = (pg["use_muon"], pg["weight_decay"], pg["momentum"], pg["betas"])
    assert seen[id(net.hidden.weight)][:3] == (True, 0.02, 0.92)
    assert seen[id(net.stem.weight)][0] is False
    assert seen[id(net.stem.weight)][1] == 0.003
    assert seen[id(net.stem.weight)][3] == (0.9, 0.999)
    assert seen[id(net.hidden.bias)][:2] == (False, 0.0)
    assert seen[id(net.norm.weight)][:2] == (False, 0.0)

    # 2. Functional WD decoupling: zero grads with muon_wd=0.10, adamw_wd=0.0 -> ONLY Muon weight decays!
    torch.manual_seed(11)
    net2 = _WDProbeNet()
    with torch.no_grad():
        net2.hidden.weight.fill_(1.0)
        net2.stem.weight.fill_(1.0)
        net2.norm.weight.fill_(1.0)
    opt2 = build_muon_optimizer(
        net2, lr=1.0e-2, muon_lr=1.0e-2, weight_decay=0.0, muon_weight_decay=0.10, fused_adamw=False
    )
    for p in net2.parameters():
        p.grad = torch.zeros_like(p)
    opt2.step()
    assert torch.allclose(net2.hidden.weight, torch.full_like(net2.hidden.weight, 1.0 - 1.0e-2 * 0.10), atol=1e-6)
    assert torch.allclose(net2.stem.weight, torch.ones_like(net2.stem.weight), atol=1e-6)
    assert torch.allclose(net2.norm.weight, torch.ones_like(net2.norm.weight), atol=1e-6)

    # Reverse: muon_wd=0.0, adamw_wd=0.10 -> ONLY Aux-AdamW decay weight shrinks!
    net3 = _WDProbeNet()
    with torch.no_grad():
        net3.hidden.weight.fill_(1.0)
        net3.stem.weight.fill_(1.0)
        net3.norm.weight.fill_(1.0)
    opt3 = build_muon_optimizer(
        net3, lr=1.0e-2, muon_lr=1.0e-2, weight_decay=0.10, muon_weight_decay=0.0, fused_adamw=False
    )
    for p in net3.parameters():
        p.grad = torch.zeros_like(p)
    opt3.step()
    assert torch.allclose(net3.hidden.weight, torch.ones_like(net3.hidden.weight), atol=1e-6)
    assert torch.allclose(net3.stem.weight, torch.full_like(net3.stem.weight, 1.0 - 1.0e-2 * 0.10), atol=1e-6)
    assert torch.allclose(net3.norm.weight, torch.ones_like(net3.norm.weight), atol=1e-6)

    # 3. Momentum sensitivity & invalid momentum rejection
    with pytest.raises(ValueError, match="muon_momentum"):
        build_muon_optimizer(_WDProbeNet(), muon_momentum=1.0, fused_adamw=False)
    with pytest.raises(ValueError, match="muon_momentum"):
        build_muon_optimizer(_WDProbeNet(), muon_momentum=-0.1, fused_adamw=False)

    torch.manual_seed(17)
    n_lo, n_hi = _WDProbeNet(), _WDProbeNet()
    n_hi.load_state_dict(n_lo.state_dict())
    o_lo = build_muon_optimizer(n_lo, lr=1e-3, muon_lr=1e-2, muon_momentum=0.80, muon_weight_decay=0.0, fused_adamw=False)
    o_hi = build_muon_optimizer(n_hi, lr=1e-3, muon_lr=1e-2, muon_momentum=0.98, muon_weight_decay=0.0, fused_adamw=False)
    g1 = torch.randn_like(n_lo.hidden.weight)
    g2 = torch.randn_like(n_lo.hidden.weight)
    gs1 = torch.randn_like(n_lo.stem.weight)
    gs2 = torch.randn_like(n_lo.stem.weight)
    for g, gs in ((g1, gs1), (g2, gs2)):
        n_lo.hidden.weight.grad = g.clone()
        n_hi.hidden.weight.grad = g.clone()
        n_lo.stem.weight.grad = gs.clone()
        n_hi.stem.weight.grad = gs.clone()
        o_lo.step()
        o_hi.step()
    assert float((n_lo.hidden.weight - n_hi.hidden.weight).abs().max().item()) > 1e-4
    # Aux-AdamW stem weights must be 100% unaffected by muon_momentum!
    assert float((n_lo.stem.weight - n_hi.stem.weight).abs().max().item()) == 0.0


def test_wave11_stage2_stepup_config_cache_prewarm_and_cli_flags() -> None:
    """Verify Stage-2 post-teacher step-up resolution, SIREN grid_cache pre-extension, and Wave-11 CLI flags."""
    import subprocess
    from src.train_distill import (
        _load_yaml_with_base,
        _prewarm_stage2_caches,
        _resolve_stage2_stepup_config,
        build_student_model,
    )

    # 1. Backward-compatible defaults in base_distill.yaml
    base_cfg = _load_yaml_with_base(_ROOT / "configs" / "base_distill.yaml")
    assert base_cfg["data"]["stage2_img_size"] is None
    assert base_cfg["data"]["stage2_num_frames"] is None
    assert base_cfg["train"]["stage2_batch_size"] is None
    assert base_cfg["train"]["stage2_grad_accum"] is None
    assert base_cfg["loss"]["teacher_s8_weight"] == 0.0

    # Disabled by default
    r_def = _resolve_stage2_stepup_config(
        base_cfg["data"], base_cfg["train"],
        crop_hw=(384, 640), clip_len=8, batch_size=4, grad_accum=1, teacher_stop_frac=0.65,
    )
    assert r_def["enabled"] is False and r_def["requested"] is False

    # Inactive when teacher_stop_frac == 1.0
    r_nodrop = _resolve_stage2_stepup_config(
        {"stage2_img_size": [448, 768]}, {},
        crop_hw=(384, 640), clip_len=8, batch_size=4, grad_accum=1, teacher_stop_frac=1.0,
    )
    assert r_nodrop["requested"] is True and r_nodrop["enabled"] is False

    # Active when teacher_stop_frac == 0.65
    r_on = _resolve_stage2_stepup_config(
        {"stage2_img_size": [448, 768], "stage2_num_frames": 12},
        {"stage2_batch_size": 2, "stage2_grad_accum": 2},
        crop_hw=(384, 640), clip_len=8, batch_size=4, grad_accum=1, teacher_stop_frac=0.65,
    )
    assert r_on["enabled"] is True and r_on["shape_changed"] is True
    assert r_on["crop_hw"] == (448, 768) and r_on["clip_len"] == 12
    assert r_on["batch_size"] == 2 and r_on["grad_accum"] == 2

    # Video-native T >= 4 & resolution guards
    with pytest.raises(ValueError, match="stage2_num_frames must be >= 4"):
        _resolve_stage2_stepup_config(
            {"stage2_num_frames": 2}, {},
            crop_hw=(384, 640), clip_len=8, batch_size=4, grad_accum=1, teacher_stop_frac=0.65,
        )
    with pytest.raises(ValueError, match="stage2_img_size"):
        _resolve_stage2_stepup_config(
            {"stage2_img_size": [16, 16]}, {},
            crop_hw=(384, 640), clip_len=8, batch_size=4, grad_accum=1, teacher_stop_frac=0.65,
        )

    # 2. _prewarm_stage2_caches extends SIREN grid_cache cleanly on a real model & restores train() mode
    model = build_student_model(
        {"arch": "vid_hhha_st_heavy_128m", "drop_path_rate": 0.0, "fft_backend": "torch_fft"},
        crop_hw=(64, 64),
        clip_len=4,
    )
    model.train()
    orig_l_caches = [
        tuple(mod.L_cache_per_axis)
        for mod in model.modules()
        if hasattr(mod, "L_cache_per_axis") and len(mod.L_cache_per_axis) == 2
    ]
    assert orig_l_caches and max(x[1] for x in orig_l_caches) <= 16  # 64 // 4 = 16
    _prewarm_stage2_caches(model, stage2_clip_len=6, stage2_crop_hw=(96, 128), device=torch.device("cpu"), use_bf16=False)
    assert model.training is True
    new_l_caches = [
        tuple(mod.L_cache_per_axis)
        for mod in model.modules()
        if hasattr(mod, "L_cache_per_axis") and len(mod.L_cache_per_axis) == 2
    ]
    assert max(x[0] for x in new_l_caches) >= 24 and max(x[1] for x in new_l_caches) >= 32  # 96//4, 128//4

    # 3. Verify ALL Wave-11 CLI flags are exposed on src.train_distill --help
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(_ROOT),
    )
    for flag in (
        "--teacher-s8-weight",
        "--stage2-img-size",
        "--stage2-num-frames",
        "--stage2-batch-size",
        "--stage2-grad-accum",
        "--muon-wd",
        "--adamw-wd",
        "--weight-decay",
        "--muon-momentum",
        "--muon-include-conv1x1",
    ):
        assert flag in proc.stdout, f"Missing Wave-11 CLI flag {flag}"


def test_all_wave11_arch_configs_resolve_and_partition_cleanly() -> None:
    """Verify all 3 Wave-11 architectures have valid configs, clean dims, and leak-free Muon partitioning."""
    from src.models import WAVE11_DISTILL_ARCH_NAMES
    from src.optim.muon import build_muon_optimizer, is_muon_parameter
    from src.train_distill import _load_yaml_with_base, build_student_model, infer_student_feature_dims

    cfg_dir = _ROOT / "configs"
    for arch in WAVE11_DISTILL_ARCH_NAMES:
        cfg_path = cfg_dir / f"{arch}.yaml"
        assert cfg_path.is_file(), f"Missing Wave-11 config for {arch}: {cfg_path}"
        cfg = _load_yaml_with_base(cfg_path)
        assert cfg["model"]["arch"] == arch
        assert cfg["data"]["clip_len"] >= 4
        assert cfg["data"]["dataset_weights"] is None
        assert cfg["train"]["compile_mode"] == "default"
        assert cfg["train"]["compile_scope"] == "regional"
        assert cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] * 2 == 16

        model = build_student_model(cfg["model"], crop_hw=(64, 64), clip_len=4)
        dims = infer_student_feature_dims(model, crop_hw=(64, 64), clip_len=4, device=torch.device("cpu"))
        assert dims == {"feat_4": 128, "feat_8": 256, "feat_16": 256}, f"Unexpected dims for {arch}: {dims}"

        opt = build_muon_optimizer(
            model, lr=4.5e-4, muon_lr=1.0e-3, weight_decay=0.002, muon_weight_decay=0.01,
            include_conv1x1=True, fused_adamw=False,
        )
        msum = opt.param_count_summary()
        tot = msum["muon_params"] + msum["adamw_params"]
        assert 125.0e6 <= tot <= 131.0e6, f"Unexpected param count {tot/1e6:.2f}M for {arch}"
        assert msum["muon_params"] / tot > 0.85, f"Low Muon coverage for {arch}: {msum}"
        for name, p in model.named_parameters():
            if any(tok in name for tok in ("std_param", "out_head", "aux_head", "stem_conv", ".bias", "norm", "slot_time", "obj_queries")):
                assert not is_muon_parameter(name, p), f"{name} leaked into Muon on {arch}"








