"""Unit & integrity test suite for frozen `DinoV2Teacher` (`facebook/dinov2-with-registers-large`).

Verifies (strictly offline with `HF_HUB_OFFLINE=1` and `/home`-only caches):
1. Frozen hygiene, `.train(True)` override, and non-inference autograd compatibility.
2. Exact shapes, dtypes, and zero NaN/Inf across `336x560` (24x40 1:1 grid), `392x644` (28x46),
   and non-divisible `371x513` edge resolutions.
3. Mathematically exact `0.0` temporal future-frame leakage and `0.0` cross-clip batch independence.
4. Pixel-center spatial coordinate alignment across all 4 quadrants.
5. `torch.compile(mode="default")` numerical parity (`cos > 0.999`) and `0` steady-state recompiles.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_ROOT = Path("/home/catid/distill_vos")
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.teacher import DEFAULT_DINOV2_REPO, DinoV2Teacher, build_dinov2_teacher


def _hf_home() -> str:
    return os.environ.get("HF_HOME", "/home/catid/distill_vos_env/cache/hf")


def _require_cuda_and_dinov2_cache() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for DinoV2Teacher GPU verification tests")
    hub_dir = Path(_hf_home()) / "hub"
    if not any(hub_dir.glob("models--facebook--dinov2-with-registers-large*")):
        pytest.skip(f"DINOv2-Large cache not found under {hub_dir}")


@pytest.fixture(scope="module")
def dinov2_teacher() -> DinoV2Teacher:
    _require_cuda_and_dinov2_cache()
    os.environ["HF_HUB_OFFLINE"] = "1"
    return build_dinov2_teacher(
        model_id=DEFAULT_DINOV2_REPO,
        device="cuda:0",
        dtype=torch.bfloat16,
        teacher_hw=(336, 560),
        compile_mode=None,
        local_files_only=True,
        cache_dir=_hf_home(),
    )


def test_dinov2_frozen_hygiene_and_autograd_safety(dinov2_teacher: DinoV2Teacher) -> None:
    assert dinov2_teacher.hidden_dim == 1024
    assert dinov2_teacher.patch_size == 14
    assert dinov2_teacher.num_register_tokens == 4
    assert dinov2_teacher.feature_dims == {"feat_16": 1024}

    dinov2_teacher.train(True)
    assert not dinov2_teacher.training
    assert not dinov2_teacher.model.training
    assert all(not p.requires_grad for p in dinov2_teacher.parameters())

    frames = torch.randn(1, 4, 3, 384, 640, device="cuda:0", dtype=torch.bfloat16)
    out = dinov2_teacher.extract_features(frames)
    f16 = out["feat_16"]
    assert f16.shape == (1, 4, 1024, 24, 40)
    assert not f16.requires_grad
    assert not f16.is_inference()
    assert torch.isfinite(f16).all()

    # Verify seamless student autograd backward against teacher outputs
    proj = torch.nn.Conv2d(256, 1024, kernel_size=1, device="cuda:0")
    s_feat = torch.randn(4, 256, 24, 40, device="cuda:0", requires_grad=True)
    pred = proj(s_feat)
    loss = (1.0 - F.cosine_similarity(pred.float(), f16[0].float(), dim=1)).mean()
    loss.backward()
    assert s_feat.grad is not None and torch.isfinite(s_feat.grad).all()
    assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all()


def test_dinov2_zero_future_leakage_and_batch_independence(dinov2_teacher: DinoV2Teacher) -> None:
    g = torch.Generator(device="cuda:0").manual_seed(1234)
    frames = torch.randn(2, 6, 3, 384, 640, device="cuda:0", dtype=torch.bfloat16, generator=g)
    ref = dinov2_teacher.extract_features(frames)["feat_16"]

    # Perturb future frames t >= 3 heavily -> frames 0..2 MUST be bit-for-bit identical (0.0 diff)
    frames_fut = frames.clone()
    frames_fut[:, 3:] = torch.randn_like(frames_fut[:, 3:]) * 5.0 + 3.0
    out_fut = dinov2_teacher.extract_features(frames_fut)["feat_16"]
    assert float((out_fut[:, :3] - ref[:, :3]).abs().max().item()) == 0.0

    # Perturb clip 1 heavily -> clip 0 MUST be bit-for-bit identical (0.0 diff)
    frames_b = frames.clone()
    frames_b[1] = -frames_b[1] * 4.0 + 2.0
    out_b = dinov2_teacher.extract_features(frames_b)["feat_16"]
    assert float((out_b[0] - ref[0]).abs().max().item()) == 0.0


def test_dinov2_spatial_alignment_and_non_divisible_shapes(dinov2_teacher: DinoV2Teacher) -> None:
    # Place high-contrast checkerboard patch in each quadrant and verify max feature shift lands there
    base = torch.zeros(1, 1, 3, 384, 640, device="cuda:0", dtype=torch.bfloat16)
    base_f = dinov2_teacher.extract_features(base)["feat_16"][0, 0].float()  # [1024, 24, 40]

    quads = [
        (slice(0, 192), slice(0, 320), slice(0, 12), slice(0, 20)),
        (slice(0, 192), slice(320, 640), slice(0, 12), slice(20, 40)),
        (slice(192, 384), slice(0, 320), slice(12, 24), slice(0, 20)),
        (slice(192, 384), slice(320, 640), slice(12, 24), slice(20, 40)),
    ]
    g = torch.Generator(device="cuda:0").manual_seed(7)
    patch = torch.randn(3, 128, 200, device="cuda:0", dtype=torch.bfloat16, generator=g) * 2.0
    for q_idx, (ys_in, xs_in, ys_f, xs_f) in enumerate(quads):
        img = base.clone()
        y0 = (ys_in.start + ys_in.stop) // 2 - 64
        x0 = (xs_in.start + xs_in.stop) // 2 - 100
        img[0, 0, :, y0 : y0 + 128, x0 : x0 + 200] = patch
        f_q = dinov2_teacher.extract_features(img)["feat_16"][0, 0].float()
        delta = (f_q - base_f).norm(dim=0)  # [24, 40]
        q_means = [float(delta[q[2], q[3]].mean().item()) for q in quads]
        inside = q_means[q_idx]
        other_max = max(m for i, m in enumerate(q_means) if i != q_idx)
        assert inside > 1.35 * max(other_max, 1e-6), (
            f"Quadrant {q_idx} alignment failed: inside={inside:.3f} vs other_max={other_max:.3f} (all={q_means})"
        )
        # Verify peak token lands strictly inside the target quadrant (catches any H/W transpose or flip)
        flat_idx = int(delta.argmax().item())
        py, px = divmod(flat_idx, delta.shape[1])
        assert ys_f.start <= py < ys_f.stop and xs_f.start <= px < xs_f.stop, (
            f"Quadrant {q_idx} peak ({py},{px}) landed outside ({ys_f}, {xs_f})"
        )

    # Prime / non-divisible input shape + 4D input
    x_odd = torch.randn(2, 3, 371, 513, device="cuda:0", dtype=torch.bfloat16)
    out_odd = dinov2_teacher.extract_features(x_odd)["feat_16"]
    assert out_odd.shape == (2, 1024, 371 // 16, 513 // 16)
    assert torch.isfinite(out_odd).all()


def test_dinov2_392x644_and_compile_parity_zero_recompiles() -> None:
    _require_cuda_and_dinov2_cache()
    os.environ["HF_HUB_OFFLINE"] = "1"
    eager_t = build_dinov2_teacher(
        model_id=DEFAULT_DINOV2_REPO,
        device="cuda:0",
        dtype=torch.bfloat16,
        teacher_hw=(392, 644),
        compile_mode=None,
        local_files_only=True,
        cache_dir=_hf_home(),
    )
    comp_t = build_dinov2_teacher(
        model_id=DEFAULT_DINOV2_REPO,
        device="cuda:0",
        dtype=torch.bfloat16,
        teacher_hw=(392, 644),
        compile_mode="default",
        local_files_only=True,
        cache_dir=_hf_home(),
    )
    frames = torch.randn(2, 8, 3, 384, 640, device="cuda:0", dtype=torch.bfloat16)
    ref = eager_t.extract_features(frames)["feat_16"]
    # Warmup compile
    _ = comp_t.extract_features(frames)
    _ = comp_t.extract_features(frames)

    import torch._dynamo.utils as dynamo_utils

    c_before = int(dynamo_utils.counters["frames"]["total"])
    for _ in range(3):
        out = comp_t.extract_features(torch.randn_like(frames))["feat_16"]
        assert out.shape == (2, 8, 1024, 24, 40) and torch.isfinite(out).all()
    c_after = int(dynamo_utils.counters["frames"]["total"])
    assert c_after == c_before, f"Detected {c_after - c_before} steady-state recompiles in DinoV2Teacher"

    comp_out = comp_t.extract_features(frames)["feat_16"]
    cos = float(F.cosine_similarity(ref.float(), comp_out.float(), dim=2).mean().item())
    assert cos > 0.999, f"Compiled vs eager DINOv2 cosine parity too low: {cos:.6f}"
