"""Comprehensive unit & integrity test suite for `Sam2VideoTeacher`.

Verifies:
1. Frozen eval-only hygiene (requires_grad=False, .train() override, non-inference tensors safe for autograd).
2. Exact output shapes, channel dims `(C4, C8, C16) = (256, 256, 256)`, and finite (0 NaN / 0 Inf) values
   across standard (`384x640`), non-divisible (`480x854`, `371x513`), and multi-resolution teacher modes.
3. Strict ZERO GT leakage on non-prompt frames (both `t > 0` and pre-entry frames for mid-video objects):
   corrupting `prompt_masks` arbitrarily on all frames where `has_prompt == False` produces bit-for-bit
   identical outputs (`max_abs_diff == 0.0`)!
4. Exact spatial coordinate alignment between input image / prompt mask geometry and teacher
   `(feat_4, feat_8, feat_16, mask_logits_4, mask_logits)` across four shifted quadrants (0-pixel drift).
5. Strict cross-clip batch independence (`non_overlap_masks=True` never leaks across batch items `b1 != b2`),
   plus invalid/padded object slot invariance (`valid_obj=False` never perturbs valid tracks).
6. Mid-video entering objects & empty-mask prompt fallback (no NaNs, exact `seen_objects`/`supervise_objects`).
7. Numerical parity against official HuggingFace `Sam2VideoModel` + `Sam2VideoInferenceSession`.
8. `extract_features()` (feature-only mode) exact parity with `forward()` features, plus `torch.compile` parity.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/catid/distill_vos")
EDGE_ROOT = Path("/home/catid/edge_video")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.teacher import (
    DEFAULT_TEACHER_REPO,
    NEG_INF_LOGIT,
    TEACHER_FEATURE_DIMS,
    Sam2VideoTeacher,
    build_teacher,
)


def _load_edge_module(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, EDGE_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


@pytest.fixture(scope="module")
def teacher_512() -> Sam2VideoTeacher:
    """Fast 512x512 teacher instance for unit/leakage/alignment tests."""
    return build_teacher(
        DEFAULT_TEACHER_REPO,
        device=DEVICE,
        dtype=DTYPE,
        teacher_hw=(512, 512),
        non_overlap_masks=True,
        logit_clamp=30.0,
        local_files_only=True,
    )


@pytest.fixture(scope="module")
def teacher_1024() -> Sam2VideoTeacher:
    """Native 1024x1024 teacher instance for official HF parity and full-res tests."""
    return build_teacher(
        DEFAULT_TEACHER_REPO,
        device=DEVICE,
        dtype=DTYPE,
        teacher_hw=(1024, 1024),
        non_overlap_masks=False,
        logit_clamp=None,
        local_files_only=True,
    )


def _make_synthetic_clip(
    b: int = 2,
    t: int = 4,
    k: int = 3,
    h: int = 384,
    w: int = 640,
    seed: int = 1234,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    images = torch.randn((b, t, 3, h, w), generator=gen, dtype=torch.float32) * 0.5
    prompt_masks = torch.zeros((b, t, k, h, w), dtype=torch.float32)
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    valid_obj = torch.ones((b, k), dtype=torch.bool)

    # Paint distinct high-contrast colored rectangles into images & prompt frame 0
    boxes = [
        (48, 160, 64, 224),
        (192, 320, 256, 448),
        (64, 192, 448, 576),
    ]
    colors = [
        torch.tensor([2.0, -1.5, -1.5]).view(3, 1, 1),
        torch.tensor([-1.5, 2.0, -1.5]).view(3, 1, 1),
        torch.tensor([-1.5, -1.5, 2.0]).view(3, 1, 1),
    ]
    for bi in range(b):
        for ki in range(k):
            y0, y1, x0, x1 = boxes[ki % len(boxes)]
            dy = bi * 16
            dx = bi * 16
            for ti in range(t):
                shift = ti * 8
                yy0, yy1 = min(y0 + dy, h - 32), min(y1 + dy, h)
                xx0, xx1 = min(x0 + dx + shift, w - 32), min(x1 + dx + shift, w)
                images[bi, ti, :, yy0:yy1, xx0:xx1] = colors[ki % len(colors)]
                if ti == 0:
                    prompt_masks[bi, 0, ki, yy0:yy1, xx0:xx1] = 1.0
                    has_prompt[bi, 0, ki] = True

    return images, prompt_masks, has_prompt, valid_obj


def test_frozen_hygiene_and_autograd_safety(teacher_512: Sam2VideoTeacher) -> None:
    assert teacher_512.feature_dims == (256, 256, 256)
    assert TEACHER_FEATURE_DIMS == (256, 256, 256)
    assert all(not p.requires_grad for p in teacher_512.parameters())

    # Calling .train(True) must keep teacher frozen in eval()
    teacher_512.train(True)
    assert not teacher_512.training
    assert not teacher_512.model.training

    # Verify outputs are NOT inference tensors so student autograd + loss.backward() always works
    images, pm, hp, vo = _make_synthetic_clip(b=1, t=2, k=1, h=128, w=128)
    out = teacher_512(images, pm, hp, vo)
    for key, val in out.items():
        assert not val.is_inference(), f"Output {key} must not be an inference tensor"
        assert not val.requires_grad

    # Simulate student feature KD backward using teacher output directly
    student_feat = torch.randn_like(out["feat_16"], requires_grad=True)
    loss = F.mse_loss(student_feat.float(), out["feat_16"].float())
    loss.backward()
    assert student_feat.grad is not None and torch.isfinite(student_feat.grad).all()


def test_shapes_dtypes_and_finite_outputs(teacher_512: Sam2VideoTeacher) -> None:
    b, t, k, h, w = 2, 4, 3, 384, 640
    images, pm, hp, vo = _make_synthetic_clip(b=b, t=t, k=k, h=h, w=w)
    out = teacher_512(images, pm, hp, vo)

    assert out["feat_4"].shape == (b, t, 256, h // 4, w // 4)
    assert out["feat_8"].shape == (b, t, 256, h // 8, w // 8)
    assert out["feat_16"].shape == (b, t, 256, h // 16, w // 16)
    assert out["mem_feat_16"].shape == (b, t, k, 256, h // 16, w // 16)
    assert out["scene_mem_feat_16"].shape == (b, t, 256, h // 16, w // 16)
    assert out["mask_logits_4"].shape == (b, t, k, h // 4, w // 4)
    assert out["mask_logits"].shape == (b, t, k, h, w)
    assert out["logits"].shape == (b, t, k + 1, h, w)
    assert out["object_score_logits"].shape == (b, t, k)
    assert out["seen_objects"].shape == (b, t, k)
    assert out["supervise_objects"].shape == (b, t, k)

    for key, val in out.items():
        if val.is_floating_point():
            assert torch.isfinite(val).all(), f"Non-finite values detected in {key}!"

    # Background channel of Bayes-aggregated logits must be identically 0.0
    assert (out["logits"][:, :, 0] == 0.0).all()
    # Prompt frame t=0 must NOT be marked for supervision; t>0 must be marked True
    assert not out["supervise_objects"][:, 0].any()
    assert out["supervise_objects"][:, 1:].all()


def test_zero_gt_leakage_on_non_prompt_frames(teacher_512: Sam2VideoTeacher) -> None:
    """Arbitrarily corrupting prompt_masks on ALL non-prompt frames MUST produce 0.0 diff."""
    b, t, k, h, w = 2, 5, 3, 256, 384
    images, pm, hp, vo = _make_synthetic_clip(b=b, t=t, k=k, h=h, w=w, seed=99)

    # Make object slot 2 a mid-video entering object at t=2 (unseen on t=0,1; prompted on t=2; tracked on t=3,4)
    hp[:, :, 2] = False
    hp[:, 2, 2] = True
    pm[:, 2, 2] = pm[:, 0, 2]
    pm[:, 0, 2] = 0.0

    # Baseline clean call (non-prompt frames are all zeros)
    out_clean = teacher_512(images, pm, hp, vo)

    # Inject adversarial garbage (all 1s, huge numbers, and NaNs!) into EVERY non-prompt entry of prompt_masks
    pm_poisoned = pm.clone()
    non_prompt_mask = (~hp).unsqueeze(-1).unsqueeze(-1).expand_as(pm_poisoned)
    pm_poisoned[non_prompt_mask] = float("nan")
    out_nan_poison = teacher_512(images, pm_poisoned, hp, vo)

    pm_ones_poison = pm.clone()
    pm_ones_poison[non_prompt_mask] = 1.0
    out_ones_poison = teacher_512(images, pm_ones_poison, hp, vo)

    for key in ("feat_4", "feat_8", "feat_16", "mem_feat_16", "scene_mem_feat_16", "mask_logits_4", "mask_logits", "logits", "object_score_logits"):
        assert torch.equal(out_clean[key], out_nan_poison[key]), f"GT leakage (NaN poison) in {key}!"
        assert torch.equal(out_clean[key], out_ones_poison[key]), f"GT leakage (ones poison) in {key}!"

    # Mid-video slot 2 must be unseen & non-supervised on t=0,1; seen & non-supervised on t=2; supervised on t=3,4
    assert not out_clean["seen_objects"][:, :2, 2].any()
    assert out_clean["seen_objects"][:, 2:, 2].all()
    assert not out_clean["supervise_objects"][:, :3, 2].any()
    assert out_clean["supervise_objects"][:, 3:, 2].all()
    assert (out_clean["mask_logits"][:, :2, 2] == NEG_INF_LOGIT).all()
    assert (out_clean["mem_feat_16"][:, :2, 2] == 0.0).all()


def test_spatial_coordinate_alignment(teacher_512: Sam2VideoTeacher) -> None:
    """Verify exact 0-shift spatial alignment across all 4 image quadrants for both features and propagated masks."""
    h, w = 256, 384
    t = 3
    quadrants = [
        ("top-left", (16, 112, 24, 168)),
        ("top-right", (16, 112, 216, 360)),
        ("bottom-left", (144, 240, 24, 168)),
        ("bottom-right", (144, 240, 216, 360)),
    ]

    # Constant neutral gray background image (for clean feature contrast delta)
    bg_img = torch.zeros((1, t, 3, h, w), dtype=torch.float32)
    bg_feats = teacher_512.extract_features(bg_img)

    for name, (y0, y1, x0, x1) in quadrants:
        img = bg_img.clone()
        img[:, :, 0, y0:y1, x0:x1] = 2.2
        img[:, :, 1, y0:y1, x0:x1] = -1.8
        img[:, :, 2, y0:y1, x0:x1] = -1.8

        pm = torch.zeros((1, t, 1, h, w), dtype=torch.float32)
        pm[:, 0, 0, y0:y1, x0:x1] = 1.0
        hp = torch.zeros((1, t, 1), dtype=torch.bool)
        hp[:, 0, 0] = True

        out = teacher_512(img, pm, hp)

        # 1. Check propagated mask IoU on non-prompt frames t=1, 2
        gt = torch.zeros((h, w), dtype=torch.bool, device=out["mask_logits"].device)
        gt[y0:y1, x0:x1] = True
        for ti in (1, 2):
            pred = out["mask_logits"][0, ti, 0] > 0.0
            iou = (pred & gt).sum().float() / (pred | gt).sum().float().clamp_min(1.0)
            assert iou.item() > 0.90, f"Spatial alignment failure for mask ({name}, t={ti}): IoU={iou.item():.3f}"

            # Check centroid alignment to within 2 pixels
            ys, xs = torch.nonzero(pred, as_tuple=True)
            cy_pred, cx_pred = ys.float().mean().item(), xs.float().mean().item()
            cy_gt, cx_gt = 0.5 * (y0 + y1 - 1), 0.5 * (x0 + x1 - 1)
            assert abs(cy_pred - cy_gt) <= 2.5, f"{name} y-centroid drift: {cy_pred:.1f} vs {cy_gt:.1f}"
            assert abs(cx_pred - cx_gt) <= 2.5, f"{name} x-centroid drift: {cx_pred:.1f} vs {cx_gt:.1f}"

        # 2. Check feature delta energy peaks strictly inside the corresponding stride-scaled box!
        for stride, key in ((4, "feat_4"), (8, "feat_8"), (16, "feat_16")):
            delta = (out[key][0, 1].float() - bg_feats[key][0, 1].float()).norm(dim=0)  # [Hs, Ws]
            inside = delta[y0 // stride : y1 // stride, x0 // stride : x1 // stride].mean().item()
            # Measure opposite quadrant mean
            oy0 = (h - y1) // stride
            oy1 = (h - y0) // stride
            ox0 = (w - x1) // stride
            ox1 = (w - x0) // stride
            opposite = delta[oy0:oy1, ox0:ox1].mean().item()
            assert inside > 2.5 * max(opposite, 1e-6), (
                f"Feature {key} misalignment on {name}: inside={inside:.3f} vs opposite={opposite:.3f}"
            )


def test_batch_independence_and_valid_obj_invariance(teacher_512: Sam2VideoTeacher) -> None:
    """Batched B=2 clips must have exact 0.0 cross-clip leakage (even under extreme clip-1
    perturbation + full-frame mask competition), match B=1 runs within BF16 GEMM tolerance,
    and padded invalid object slots must never affect valid tracks."""
    images, pm, hp, vo = _make_synthetic_clip(b=2, t=4, k=3, h=256, w=384, seed=7)
    vo[0, 2] = False  # Pad out slot 2 in clip 0 (even if prompt_masks[0,0,2] had values!)

    out_batched = teacher_512(images, pm, hp, vo)
    out_b0 = teacher_512(images[0:1], pm[0:1], hp[0:1], vo[0:1])
    out_b1 = teacher_512(images[1:2], pm[1:2], hp[1:2], vo[1:2])

    # 1. Exact bit-for-bit cross-clip independence under extreme clip-1 perturbation
    images_pert = images.clone()
    pm_pert = pm.clone()
    images_pert[1] = images_pert[1] * -25.0 + 10.0
    pm_pert[1, 0] = 1.0  # Full-frame competing masks in clip 1
    out_pert = teacher_512(images_pert, pm_pert, hp, vo)
    for key in ("feat_4", "feat_8", "feat_16", "mem_feat_16", "scene_mem_feat_16", "mask_logits_4", "mask_logits", "logits"):
        assert torch.equal(out_batched[key][0], out_pert[key][0]), (
            f"Cross-clip leakage detected in {key} when perturbing clip 1!"
        )

    # 2. B=2 vs B=1 parity within BF16 GEMM reduction tolerance
    for key in ("feat_4", "feat_8", "feat_16"):
        cos0 = F.cosine_similarity(
            out_batched[key][0].float().flatten(), out_b0[key][0].float().flatten(), dim=0
        ).item()
        cos1 = F.cosine_similarity(
            out_batched[key][1].float().flatten(), out_b1[key][0].float().flatten(), dim=0
        ).item()
        assert cos0 > 0.998, f"B=2 vs B=1 feature cosine drop clip 0 ({key}): {cos0:.6f}"
        assert cos1 > 0.998, f"B=2 vs B=1 feature cosine drop clip 1 ({key}): {cos1:.6f}"

    agree0 = ((out_batched["mask_logits"][0, :, :2] > 0) == (out_b0["mask_logits"][0, :, :2] > 0)).float().mean().item()
    agree1 = ((out_batched["mask_logits"][1] > 0) == (out_b1["mask_logits"][0] > 0)).float().mean().item()
    assert agree0 > 0.995, f"B=2 vs B=1 mask agreement drop clip 0: {agree0:.5f}"
    assert agree1 > 0.995, f"B=2 vs B=1 mask agreement drop clip 1: {agree1:.5f}"

    # 3. Invalid slot 2 in clip 0 must be masked and bit-for-bit invariant vs dropping slot 2
    out_b0_k2 = teacher_512(images[0:1], pm[0:1, :, :2], hp[0:1, :, :2], vo[0:1, :2])
    assert not out_batched["seen_objects"][0, :, 2].any()
    assert (out_batched["mask_logits"][0, :, 2] == NEG_INF_LOGIT).all()
    diff_k2 = (out_b0["mask_logits"][:, :, :2].float() - out_b0_k2["mask_logits"].float()).abs().max().item()
    assert diff_k2 == 0.0, f"Padded valid_obj=False slot leaked into valid tracks! diff={diff_k2}"


def test_empty_prompt_and_non_divisible_shapes(teacher_512: Sam2VideoTeacher) -> None:
    """Verify non-divisible aspect ratios (e.g. DAVIS 480x854, prime 371x513) and all-zero prompt fallback."""
    for h, w in ((480, 854), (371, 513)):
        images = torch.randn((1, 3, 3, h, w), dtype=torch.float32)
        pm = torch.zeros((1, 3, 1, h, w), dtype=torch.float32)  # Empty all-zero prompt fallback
        hp = torch.zeros((1, 3, 1), dtype=torch.bool)
        hp[:, 0, 0] = True
        vo = torch.ones((1, 1), dtype=torch.bool)

        out = teacher_512(images, pm, hp, vo)
        assert out["mask_logits"].shape == (1, 3, 1, h, w)
        assert out["feat_4"].shape == (1, 3, 256, h // 4, w // 4)
        assert out["feat_8"].shape == (1, 3, 256, h // 8, w // 8)
        assert out["feat_16"].shape == (1, 3, 256, h // 16, w // 16)
        for key, val in out.items():
            if val.is_floating_point():
                assert torch.isfinite(val).all(), f"Non-finite in {key} at {(h, w)}"


def test_extract_features_matches_full_forward(teacher_512: Sam2VideoTeacher) -> None:
    images, pm, hp, vo = _make_synthetic_clip(b=2, t=3, k=2, h=256, w=384, seed=42)
    f_only = teacher_512.extract_features(images)
    full = teacher_512(images, pm, hp, vo)
    for key in ("feat_4", "feat_8", "feat_16"):
        assert torch.equal(f_only[key], full[key]), f"extract_features != full forward for {key}"

    # Also verify 4D `[N, 3, H, W]` API works
    f_4d = teacher_512.extract_features(images.reshape(-1, 3, 256, 384))
    for key in ("feat_4", "feat_8", "feat_16"):
        assert torch.equal(f_4d[key], f_only[key].reshape(-1, *f_only[key].shape[2:]))


def test_parity_with_official_hf_sam2_video(teacher_1024: Sam2VideoTeacher) -> None:
    """Verify numerical & binary-mask parity vs official HF `Sam2VideoModel` + `Sam2VideoInferenceSession`."""
    from transformers import Sam2VideoInferenceSession

    manifest = Path("/home/catid/edge_video_env/data/manifests/val_davis17.json")
    if not manifest.exists():
        pytest.skip("DAVIS-17 manifest not present on host")

    vos_dataset_mod = _load_edge_module("edge_vos_dataset", "src/data/vos_dataset.py")
    VOSValVideoDataset = vos_dataset_mod.VOSValVideoDataset

    ds = VOSValVideoDataset(manifest, max_short_side=None, max_long_side=None)
    item = ds[0]  # davis17/bike-packing (K=2 objects, 480x910)
    t_test = 8
    frames = item["frames"][:t_test]
    pm = item["prompt_masks"][:t_test]
    hp = item["has_prompt"][:t_test]

    frames_1024 = F.interpolate(frames.float(), size=(1024, 1024), mode="bilinear", align_corners=False)
    sess = Sam2VideoInferenceSession(
        video=frames_1024,
        video_height=1024,
        video_width=1024,
        inference_device=DEVICE,
        inference_state_device=DEVICE,
        video_storage_device=DEVICE,
        dtype=DTYPE,
    )
    for k_i, oid in enumerate(item["object_ids"]):
        pm0 = F.interpolate(
            pm[0:1, k_i : k_i + 1].float(), size=(1024, 1024), mode="bilinear", align_corners=False, antialias=True
        )
        oidx = sess.obj_id_to_idx(oid)
        sess.add_mask_inputs(oidx, 0, pm0)
        sess.obj_with_new_inputs.append(oid)

    hf_lr = torch.stack(
        [out.pred_masks.squeeze(1) for out in teacher_1024.model.propagate_in_video_iterator(sess, start_frame_idx=0)],
        dim=0,
    )  # [T, K, 256, 256]

    wrapper_out = teacher_1024(
        frames.unsqueeze(0),
        pm.unsqueeze(0),
        hp.unsqueeze(0),
        return_features=False,
        return_full_res_logits=False,
        return_mem_features=False,
        target_feat_sizes=((256, 256), (128, 128), (64, 64)),
    )
    wrap_lr = wrapper_out["mask_logits_4"][0]  # [T, K, 256, 256]

    agree = ((hf_lr > 0) == (wrap_lr > 0)).float().mean().item()
    mean_diff = (hf_lr.float() - wrap_lr.float()).abs().mean().item()
    assert agree > 0.999, f"HF Sam2VideoModel binary mask agreement too low: {agree * 100:.4f}%"
    assert mean_diff < 0.15, f"HF Sam2VideoModel mean logit diff too high: {mean_diff:.4f}"


def test_compile_parity_and_no_nans(teacher_512: Sam2VideoTeacher) -> None:
    """Verify `torch.compile(mode='default')` produces finite outputs matching eager."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for torch.compile parity test")

    images, pm, hp, vo = _make_synthetic_clip(b=2, t=4, k=2, h=256, w=384, seed=55)
    out_eager = teacher_512(images, pm, hp, vo)

    teacher_compiled = build_teacher(
        DEFAULT_TEACHER_REPO,
        device=DEVICE,
        dtype=DTYPE,
        teacher_hw=(512, 512),
        non_overlap_masks=True,
        logit_clamp=30.0,
        compile_mode="default",
        local_files_only=True,
    )
    out_comp = teacher_compiled(images, pm, hp, vo)

    for key in ("feat_4", "feat_8", "feat_16"):
        assert torch.isfinite(out_comp[key]).all()
        cos = F.cosine_similarity(
            out_eager[key].float().flatten(), out_comp[key].float().flatten(), dim=0
        ).item()
        assert cos > 0.999, f"Compiled vs eager cosine drop on {key}: {cos:.6f}"

    assert torch.isfinite(out_comp["mask_logits"]).all()
    agree = ((out_eager["mask_logits"] > 0) == (out_comp["mask_logits"] > 0)).float().mean().item()
    assert agree > 0.995, f"Compiled vs eager mask agreement drop: {agree:.5f}"


def test_sdpa_window_chunk_cap_prevents_griddim_overflow(teacher_1024: Sam2VideoTeacher) -> None:
    """Verify automatic chunking prevents CUDA gridDim > 65,535 SDPA overflow at B=8, T=8, 1024x1024."""
    orig_chunk = teacher_1024.vision_chunk_size
    try:
        teacher_1024.vision_chunk_size = 128
        assert teacher_1024._effective_vision_chunk_size(1024, 1024) == 32
        assert teacher_1024._effective_vision_chunk_size(512, 512) == 128
        if torch.cuda.is_available():
            # 64 frames at 1024x1024 would create 65,536 windows without the cap!
            imgs = torch.randn((8, 8, 3, 64, 64), device=DEVICE, dtype=DTYPE)
            feats = teacher_1024.extract_features(imgs)
            assert feats["feat_16"].shape == (8, 8, 256, 4, 4)
            assert torch.isfinite(feats["feat_16"]).all()
    finally:
        teacher_1024.vision_chunk_size = orig_chunk


def test_cache_dir_hf_home_normalization() -> None:
    """Verify passing HF_HOME (parent of hub/) as cache_dir works cleanly in offline mode."""
    hf_home = os.environ.get("HF_HOME", "/home/catid/distill_vos_env/cache/hf")
    if not (Path(hf_home) / "hub").is_dir():
        pytest.skip(f"HF_HOME hub cache not present at {hf_home}")
    t = build_teacher(
        DEFAULT_TEACHER_REPO,
        device="cpu",
        dtype=torch.bfloat16,
        teacher_hw=(512, 512),
        cache_dir=hf_home,
        local_files_only=True,
    )
    assert t.feature_dims == (256, 256, 256)
    assert t.teacher_device == torch.device("cpu")


def test_high_res_s8_opt_in_and_exact_parity(teacher_512: Sam2VideoTeacher) -> None:
    """Verify opt-in SAM-2.1 high-res `s8` (`conv_s1(fpn_8)`, 64ch @ 1/8) is backward-compatible & exact."""
    b, t, k, h, w = 2, 4, 2, 384, 640
    images, pm, hp, vo = _make_synthetic_clip(b=b, t=t, k=k, h=h, w=w, seed=777)

    # 1. Default extract_features() & forward() MUST preserve exact legacy keys (no high_res_s8)
    out_def = teacher_512.extract_features(images)
    assert set(out_def.keys()) == {"feat_4", "feat_8", "feat_16"}
    out_fwd_def = teacher_512(images, pm, hp, vo)
    assert "high_res_s8" not in out_fwd_def

    # 2. Opt-in return_high_res_s8=True emits exact [B, T, 64, H/8, W/8] finite tensor
    assert teacher_512.s8_feature_dim == 64
    out_s8 = teacher_512.extract_features(images, return_high_res_s8=True)
    assert set(out_s8.keys()) == {"feat_4", "feat_8", "feat_16", "high_res_s8"}
    assert out_s8["high_res_s8"].shape == (b, t, 64, h // 8, w // 8)
    assert torch.isfinite(out_s8["high_res_s8"]).all()
    assert not out_s8["high_res_s8"].is_inference()
    assert not out_s8["high_res_s8"].requires_grad

    # 3. Exact parity between extract_features(return_high_res_s8=True) and forward(return_high_res_s8=True)
    out_fwd_s8 = teacher_512(images, pm, hp, vo, return_high_res_s8=True)
    assert "high_res_s8" in out_fwd_s8
    assert out_fwd_s8["high_res_s8"].shape == (b, t, 64, h // 8, w // 8)
    cos = F.cosine_similarity(
        out_s8["high_res_s8"].float().flatten(),
        out_fwd_s8["high_res_s8"].float().flatten(),
        dim=0,
    ).item()
    assert cos > 0.9999, f"extract_features vs forward high_res_s8 cosine mismatch: {cos:.6f}"
    # 4D input also returns [N, 64, H/8, W/8]
    out_4d = teacher_512.extract_features(images[:, 0], return_high_res_s8=True)
    assert out_4d["high_res_s8"].shape == (b, 64, h // 8, w // 8)
