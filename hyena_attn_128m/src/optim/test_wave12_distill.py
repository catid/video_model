"""Unit & Integration Test Suite for Wave-12 Distillation, Optimizer, Data & Eval Upgrades.

Covers (on both CPU and CUDA when available):
1. Tiny-Target Zoom-In Augmentation (`src/data/vos_dataset.py`)
2. Turbo-AOL + Zero-Buffer MARS-alpha (`src/optim/muon.py`)
3. Zero-Train-Cost HMM-Bayes Temporal Gating (`src/optim/eval_utils.py`)
4. Empty-Frame Max-Logit Calibration (`src/losses/distill_loss.py`)
5. End-to-End CLI/YAML integration & 100% backward-compatibility (`src/train_distill.py`, `configs/base_distill.yaml`)
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_vos_dataset(
    root: Path,
    *,
    num_videos: int = 2,
    num_frames: int = 8,
    hw: Tuple[int, int] = (384, 640),
    objects: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int, int]]] | None = None,
    absent_frames: Dict[int, List[int]] | None = None,
) -> Tuple[Path, Path]:
    """Create a tiny file-based VOS dataset + manifest strictly under `root`."""
    h, w = hw
    if objects is None:
        objects = [(1, (20, 20, 32, 32), (240, 25, 25))]
    absent_frames = absent_frames or {}

    videos_meta: List[Dict[str, Any]] = []
    for v_idx in range(num_videos):
        uid = f"synth_vid_{v_idx}"
        img_dir = root / "JPEGImages" / uid
        msk_dir = root / "Annotations" / uid
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: List[Dict[str, Any]] = []
        first_frame_idx: Dict[str, int] = {}
        for t in range(num_frames):
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :, 0] = 20
            rgb[:, :, 1] = 25
            rgb[:, :, 2] = 220
            mask = np.zeros((h, w), dtype=np.uint8)
            present: List[int] = []
            for oid, (y0, x0, y1, x1), color in objects:
                if t in absent_frames.get(oid, []):
                    continue
                dx = min(t, max(0, w - x1))
                yy0, yy1 = max(0, y0), min(h, y1)
                xx0, xx1 = max(0, x0 + dx), min(w, x1 + dx)
                if yy1 > yy0 and xx1 > xx0:
                    rgb[yy0:yy1, xx0:xx1] = color
                    mask[yy0:yy1, xx0:xx1] = oid
                    present.append(oid)
                    if str(oid) not in first_frame_idx:
                        first_frame_idx[str(oid)] = t

            img_rel = f"JPEGImages/{uid}/{t:05d}.png"
            msk_rel = f"Annotations/{uid}/{t:05d}.png"
            Image.fromarray(rgb, mode="RGB").save(root / img_rel)
            Image.fromarray(mask, mode="L").save(root / msk_rel)
            frames_meta.append(
                {
                    "image_rel": img_rel,
                    "mask_rel": msk_rel,
                    "present_objects": present,
                }
            )

        videos_meta.append(
            {
                "uid": uid,
                "dataset": "davis17",
                "num_frames": num_frames,
                "height": h,
                "width": w,
                "object_ids": [oid for oid, _, _ in objects],
                "object_first_frame_idx": first_frame_idx,
                "frames": frames_meta,
            }
        )

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"videos": videos_meta}, indent=2), encoding="utf-8")
    return manifest_path, root


# =============================================================================
# 0. Backward-Compatible Defaults
# =============================================================================


def test_base_config_defaults_backward_compatible() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text())
    assert cfg["data"]["tiny_zoom_prob"] == 0.0
    assert cfg["loss"]["empty_max_logit_weight"] == 0.0
    assert cfg["loss"]["empty_max_logit_margin"] == 1.0
    assert cfg["loss"]["empty_topk_pixels"] == 1024
    assert cfg["train"]["muon_precond"] == "none"
    assert cfg["train"]["muon_nesterov_alpha"] == 1.0
    assert cfg["eval"]["hmm_bayes"] is False
    assert cfg["eval"]["hmm_stay_prob"] == 0.80
    assert cfg["eval"]["hmm_gamma"] == 0.50


# =============================================================================
# 1. Tiny-Target Zoom-In Augmentation Tests
# =============================================================================


def test_tiny_zoom_disabled_consumes_zero_extra_rng(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_synthetic_vos_dataset(
        tmp_path,
        num_videos=1,
        num_frames=8,
        hw=(384, 640),
        objects=[
            (1, (18, 24, 30, 36), (240, 20, 20)),
            (2, (150, 250, 220, 340), (20, 240, 20)),
        ],
    )
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=root,
        clip_len=4,
        crop_hw=(256, 384),
        max_objects=2,
        tiny_zoom_prob=0.0,
    )
    mask0 = np.zeros((384, 640), dtype=np.uint8)
    mask0[18:30, 24:36] = 1
    rng = random.Random(12345)
    state_before = rng.getstate()
    assert ds._select_tiny_zoom_target(mask0, rng) is None
    assert rng.getstate() == state_before, "tiny_zoom_prob=0.0 must consume zero RNG calls"


def test_tiny_zoom_enlarges_preserves_alignment_and_zero_drops_all_corners(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    corners = [
        ("tl", (4, 4, 16, 16)),
        ("tr", (4, 620, 16, 632)),
        ("bl", (368, 4, 380, 16)),
        ("br", (368, 620, 380, 632)),
        ("mid", (186, 314, 198, 326)),
    ]
    base_area = 12 * 12

    for tag, box in corners:
        sub = tmp_path / tag
        manifest, root = _make_synthetic_vos_dataset(
            sub,
            num_videos=1,
            num_frames=6,
            hw=(384, 640),
            objects=[(1, box, (245, 15, 15))],
        )
        ds = VOSTrainClipDataset(
            manifest_path=manifest,
            data_root=root,
            clip_len=4,
            crop_hw=(384, 640),
            max_objects=2,
            max_stride=1,
            reverse_prob=0.0,
            tiny_zoom_prob=1.0,
            tiny_zoom_scale_range=(1.35, 1.80),
            tiny_zoom_area_range=(2.0e-4, 2.5e-2),
        )
        for seed in range(6):
            random.seed(2000 + seed)
            np.random.seed(2000 + seed)
            sample = ds[0]

            assert bool(sample["valid_objects"][0]), f"Tiny target dropped at corner={tag}, seed={seed}"
            assert bool(sample["has_prompt"][0, 0]), f"Prompt missing at t=0 for corner={tag}"
            pm0 = sample["prompt_masks"][0, 0] > 0.5
            area = int(pm0.sum().item())
            assert area >= int(base_area * 1.65), (
                f"Expected zoomed area >= {int(base_area * 1.65)}, got {area} (corner={tag})"
            )
            assert area <= int(base_area * 3.60), f"Unexpected huge area {area}"

            for t_i in (0, 3):
                m_t = sample["masks"][t_i] == 1
                assert m_t.any()
                fr_t = sample["frames"][t_i]
                red_in = fr_t[0][m_t].mean().item()
                blue_in = fr_t[2][m_t].mean().item()
                red_out = fr_t[0][~m_t].mean().item()
                blue_out = fr_t[2][~m_t].mean().item()
                assert red_in > blue_in + 1.5, f"RGB/mask misaligned inside target (t={t_i}, {tag})"
                assert blue_out > red_out + 1.5, f"RGB/mask misaligned outside target (t={t_i}, {tag})"


def test_tiny_zoom_priority_selects_zoomed_object_in_crowded_scene(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    objs = [
        (1, (10, 10, 100, 110), (200, 200, 20)),
        (2, (10, 130, 100, 230), (20, 200, 200)),
        (3, (10, 250, 100, 350), (200, 20, 200)),
        (4, (120, 10, 210, 110), (180, 120, 40)),
        (5, (120, 130, 210, 230), (40, 180, 120)),
        (6, (300, 500, 314, 514), (250, 10, 10)),
    ]
    manifest, root = _make_synthetic_vos_dataset(
        tmp_path, num_videos=1, num_frames=5, hw=(384, 640), objects=objs
    )
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=root,
        clip_len=4,
        crop_hw=(384, 640),
        max_objects=2,
        max_stride=1,
        reverse_prob=0.0,
        tiny_zoom_prob=1.0,
    )
    for seed in range(20):
        random.seed(3000 + seed)
        sample = ds[0]
        slot0_mask = sample["prompt_masks"][0, 0] > 0.5
        slot0_area = int(slot0_mask.sum().item())
        assert 300 <= slot0_area <= 900, (
            f"Expected tiny zoomed target prioritized into slot 0, got area={slot0_area} (seed={seed})"
        )
        fr0 = sample["frames"][0]
        assert fr0[0][slot0_mask].mean().item() > fr0[2][slot0_mask].mean().item() + 1.5


def test_tiny_zoom_skips_non_tiny_objects_and_validates_args(tmp_path: Path) -> None:
    from src.data.vos_dataset import VOSTrainClipDataset

    manifest, root = _make_synthetic_vos_dataset(
        tmp_path,
        num_videos=1,
        num_frames=5,
        hw=(384, 640),
        objects=[(1, (100, 200, 260, 360), (240, 20, 20))],
    )
    ds = VOSTrainClipDataset(
        manifest_path=manifest,
        data_root=root,
        clip_len=4,
        crop_hw=(384, 640),
        max_objects=2,
        tiny_zoom_prob=1.0,
    )
    rng = random.Random(123)
    large_mask = np.zeros((384, 640), dtype=np.uint8)
    large_mask[100:260, 200:360] = 1
    assert ds._select_tiny_zoom_target(large_mask, rng) is None

    sub_mask = np.zeros((384, 640), dtype=np.uint8)
    sub_mask[50, 50] = 1
    assert ds._select_tiny_zoom_target(sub_mask, rng) is None

    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest_path=manifest, data_root=root, tiny_zoom_prob=1.5)
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest_path=manifest, data_root=root, tiny_zoom_scale_range=(0.8, 1.5))
    with pytest.raises(ValueError):
        VOSTrainClipDataset(manifest_path=manifest, data_root=root, tiny_zoom_area_range=(0.05, 0.01))


# =============================================================================
# 2. Turbo-AOL + Zero-Buffer MARS-alpha Tests
# =============================================================================


def _orth_error(U: torch.Tensor) -> float:
    u = U.float()
    if u.size(-2) > u.size(-1):
        u = u.mT
    r = u.size(-2)
    gram = u @ u.mT
    eye = torch.eye(r, dtype=torch.float32, device=u.device).expand_as(gram)
    return float(((gram - eye).norm(dim=(-2, -1)) / math.sqrt(r)).mean().item())


def test_turbo_aol_reduces_rectangular_orth_error_and_edge_cases() -> None:
    from src.optim.muon import normalize_ns_precond, zeropower_via_newtonschulz5

    assert normalize_ns_precond("none") == "none"
    assert normalize_ns_precond("aol") == "aol"
    assert normalize_ns_precond("turbo_aol") == "aol"
    assert normalize_ns_precond("specnorm") == "specnorm"
    with pytest.raises(ValueError):
        normalize_ns_precond("invalid_mode")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_rng = torch.Generator().manual_seed(777)
    for shape in ((64, 256), (256, 64), (128, 512)):
        G = torch.randn(shape, generator=g_rng, dtype=torch.float32)
        min_d = min(shape)
        row_scales = torch.logspace(-2.0, 2.0, min_d)
        G = G * (row_scales.unsqueeze(1) if shape[0] <= shape[1] else row_scales.unsqueeze(0))
        G = G.to(dev)

        u_none = zeropower_via_newtonschulz5(G, steps=5, ns_precond="none")
        u_aol = zeropower_via_newtonschulz5(G, steps=5, ns_precond="aol")
        u_spec = zeropower_via_newtonschulz5(G, steps=5, ns_precond="specnorm")

        assert torch.isfinite(u_aol).all()
        assert torch.isfinite(u_spec).all()

        err_none = _orth_error(u_none)
        err_aol = _orth_error(u_aol)
        sv_none_min = float(torch.linalg.svdvals(u_none.float()).min().item())
        sv_aol_min = float(torch.linalg.svdvals(u_aol.float()).min().item())
        frob_none = float(u_none.float().norm().item() / math.sqrt(min_d))
        frob_aol = float(u_aol.float().norm().item() / math.sqrt(min_d))

        assert err_aol < err_none * 0.60, (
            f"Expected Turbo-AOL to sharply cut orth error on {shape}: none={err_none:.4f}, aol={err_aol:.4f}"
        )
        assert sv_aol_min > max(0.60, sv_none_min * 10.0), (
            f"Expected Turbo-AOL to rescue collapsed singular values on {shape}: none={sv_none_min:.4f}, aol={sv_aol_min:.4f}"
        )
        assert frob_aol > frob_none + 0.10 and 0.90 <= frob_aol <= 1.05

    batch_G = torch.randn((4, 32, 128), generator=g_rng, dtype=torch.float32).to(dev)
    out_3d = zeropower_via_newtonschulz5(batch_G, steps=5, ns_precond="aol")
    for i in range(4):
        out_2d = zeropower_via_newtonschulz5(batch_G[i], steps=5, ns_precond="aol")
        assert torch.allclose(out_3d[i].float(), out_2d.float(), atol=1e-2, rtol=1e-2)

    z = torch.zeros((32, 64), dtype=torch.float32, device=dev)
    for pre in ("none", "aol", "specnorm"):
        oz = zeropower_via_newtonschulz5(z, steps=5, ns_precond=pre)
        assert torch.isfinite(oz).all() and float(oz.abs().max().item()) == 0.0

    zrow = torch.randn((32, 64), generator=g_rng).to(dev)
    zrow[0] = 0.0
    zrow[17] = 0.0
    for pre in ("aol", "specnorm"):
        orow = zeropower_via_newtonschulz5(zrow, steps=5, ns_precond=pre)
        assert torch.isfinite(orow).all()
        assert float(orow[0].abs().max().item()) == 0.0
        assert float(orow[17].abs().max().item()) == 0.0

    u_v = torch.randn((32, 1), generator=g_rng).to(dev)
    v_v = torch.randn((1, 64), generator=g_rng).to(dev)
    r1 = u_v @ v_v
    for mat in (r1, r1 * 1e-12, r1 * 1e6):
        for pre in ("aol", "specnorm"):
            o = zeropower_via_newtonschulz5(mat, steps=5, ns_precond=pre)
            assert torch.isfinite(o).all()


def _make_mini_net(device: torch.device) -> nn.Module:
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(32, 64),
        nn.GELU(),
        nn.Linear(64, 32),
        nn.LayerNorm(32),
    ).to(device)


def test_mars_alpha_0_50_zero_extra_vram_formula_variance_and_resume() -> None:
    from src.optim.muon import (
        MuonWithAuxAdamW,
        build_muon_optimizer,
        zeropower_via_newtonschulz5,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact formula match & zero extra state buffers (0 MB extra VRAM!)
    w = nn.Parameter(torch.randn((32, 64), generator=torch.Generator().manual_seed(11)).to(dev))
    w_ref = w.detach().clone()
    beta = 0.95
    alpha = 0.50
    lr = 1e-3
    wd = 0.04
    opt = MuonWithAuxAdamW(
        [
            {
                "params": [w],
                "lr": lr,
                "weight_decay": wd,
                "use_muon": True,
                "momentum": beta,
                "nesterov": True,
                "nesterov_alpha": alpha,
                "ns_steps": 5,
                "ns_precond": "aol",
                "rms_scale": 0.2,
                "eps": 1e-7,
            }
        ],
        fused_adamw=(dev.type == "cuda"),
    )

    buf_ref = torch.zeros_like(w_ref, dtype=torch.float32)
    rng = torch.Generator().manual_seed(22)
    for _ in range(6):
        grad = torch.randn(w.shape, generator=rng).to(dev)
        w.grad = grad.clone()
        opt.step()

        buf_ref.lerp_(grad, 1.0 - beta)
        u_ref = alpha * (1.0 - beta) * grad + beta * buf_ref
        orth_ref = zeropower_via_newtonschulz5(u_ref, steps=5, eps=1e-7, ns_precond="aol").to(w_ref.dtype)
        w_ref.mul_(1.0 - lr * wd)
        w_ref.add_(orth_ref, alpha=-lr * 0.2 * math.sqrt(64.0))

        assert torch.allclose(w.detach(), w_ref, atol=1e-6, rtol=1e-6)
        assert set(opt.state[w].keys()) == {"momentum_buffer"}

    # 2. alpha == 0.0 matches nesterov=False bit-for-bit
    m_a0 = _make_mini_net(dev)
    m_nonest = _make_mini_net(dev)
    m_nonest.load_state_dict(m_a0.state_dict())
    opt_a0 = build_muon_optimizer(
        m_a0, lr=1e-3, muon_nesterov=True, muon_nesterov_alpha=0.0, fused_adamw=(dev.type == "cuda")
    )
    opt_nn = build_muon_optimizer(
        m_nonest, lr=1e-3, muon_nesterov=False, muon_nesterov_alpha=1.0, fused_adamw=(dev.type == "cuda")
    )
    for _ in range(5):
        x = torch.randn((4, 32), generator=rng).to(dev)
        opt_a0.zero_grad()
        opt_nn.zero_grad()
        m_a0(x).square().mean().backward()
        m_nonest(x).square().mean().backward()
        opt_a0.step()
        opt_nn.step()
    for p1, p2 in zip(m_a0.parameters(), m_nonest.parameters()):
        assert torch.equal(p1, p2)

    # 3. Variance reduction on noisy alternating gradients
    def _measure_step_jitter(alpha_val: float) -> float:
        p = nn.Parameter(torch.zeros((32, 64), device=dev))
        o = MuonWithAuxAdamW(
            [
                {
                    "params": [p],
                    "lr": 1e-2,
                    "weight_decay": 0.0,
                    "use_muon": True,
                    "momentum": 0.95,
                    "nesterov": True,
                    "nesterov_alpha": alpha_val,
                    "ns_precond": "none",
                }
            ],
            fused_adamw=False,
        )
        g_s = torch.Generator().manual_seed(55)
        signal = (torch.randn((32, 64), generator=g_s) * 0.25).to(dev)
        noise = (torch.randn((32, 64), generator=g_s) * 2.0).to(dev)
        deltas = []
        for t in range(12):
            prev = p.detach().clone()
            p.grad = signal + ((-1.0) ** t) * noise
            o.step()
            deltas.append((p.detach() - prev).flatten())
        diffs = [(deltas[i] - deltas[i - 1]).norm().item() for i in range(5, len(deltas))]
        return float(np.mean(diffs))

    jitter_050 = _measure_step_jitter(0.50)
    jitter_100 = _measure_step_jitter(1.00)
    assert jitter_050 < jitter_100 * 0.92

    # 4. Checkpoint state_dict() resume parity for Turbo-AOL + MARS-alpha=0.50
    m1 = _make_mini_net(dev)
    m2 = _make_mini_net(dev)
    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    opt1 = build_muon_optimizer(
        m1, lr=1e-3, muon_precond="aol", muon_nesterov_alpha=0.50, fused_adamw=(dev.type == "cuda")
    )
    opt2 = build_muon_optimizer(
        m2, lr=1e-3, muon_precond="aol", muon_nesterov_alpha=0.50, fused_adamw=(dev.type == "cuda")
    )
    batches = [torch.randn((4, 32), generator=rng).to(dev) for _ in range(6)]
    for x in batches[:3]:
        opt1.zero_grad()
        m1(x).square().mean().backward()
        opt1.step()
    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))
    for x in batches[3:]:
        opt1.zero_grad()
        opt2.zero_grad()
        m1(x).square().mean().backward()
        m2(x).square().mean().backward()
        opt1.step()
        opt2.step()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    with pytest.raises(ValueError):
        build_muon_optimizer(m1, muon_nesterov_alpha=-0.1)
    with pytest.raises(ValueError):
        build_muon_optimizer(m1, muon_precond="bogus")


# =============================================================================
# 3. Zero-Train-Cost HMM-Bayes Temporal Gating Tests
# =============================================================================


def _bruteforce_hmm_posterior(
    logits_1d: np.ndarray,
    stay_prob: float,
    pin_t0_visible: bool,
    thresh_bias: float = 0.0,
) -> np.ndarray:
    t_len = len(logits_1d)
    z = logits_1d - thresh_bias
    p1 = 1.0 / (1.0 + np.exp(-z))
    p0 = 1.0 - p1
    total_w = 0.0
    marg1 = np.zeros(t_len, dtype=np.float64)
    for mask in range(1 << t_len):
        states = [(mask >> t) & 1 for t in range(t_len)]
        if pin_t0_visible and states[0] != 1:
            continue
        w = 1.0 if pin_t0_visible else (p1[0] if states[0] == 1 else p0[0])
        for t in range(1, t_len):
            trans = stay_prob if states[t] == states[t - 1] else (1.0 - stay_prob)
            emit = p1[t] if states[t] == 1 else p0[t]
            w *= trans * emit
        total_w += w
        for t in range(t_len):
            if states[t] == 1:
                marg1[t] += w
    return marg1 / total_w


def test_hmm_smooth_exact_analytical_and_long_sequence_overflow_proof() -> None:
    from src.optim.eval_utils import hmm_smooth_occ_posterior

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_logits = np.array([2.5, -1.2, 0.3, -2.0, 1.8], dtype=np.float64)
    for pin_t0 in (True, False):
        for tb in (0.0, 0.4):
            ref = _bruteforce_hmm_posterior(raw_logits, stay_prob=0.80, pin_t0_visible=pin_t0, thresh_bias=tb)
            got_logits = (
                hmm_smooth_occ_posterior(
                    torch.tensor(raw_logits, dtype=torch.float32, device=dev),
                    stay_prob=0.80,
                    from_logits=True,
                    pin_t0_visible=pin_t0,
                    thresh_bias=tb,
                )
                .cpu()
                .numpy()
            )
            assert np.allclose(got_logits, ref, atol=1e-5, rtol=1e-5)

            probs = 1.0 / (1.0 + np.exp(-raw_logits))
            got_probs = (
                hmm_smooth_occ_posterior(
                    torch.tensor(probs, dtype=torch.float32, device=dev),
                    stay_prob=0.80,
                    from_logits=False,
                    pin_t0_visible=pin_t0,
                    thresh_bias=tb,
                )
                .cpu()
                .numpy()
            )
            assert np.allclose(got_probs, ref, atol=1e-5, rtol=1e-5)

    g = torch.Generator().manual_seed(321)
    long_z = (torch.randn((2, 5000), generator=g) * 12.0).to(dev)
    post_long = hmm_smooth_occ_posterior(long_z, stay_prob=0.80, from_logits=True, pin_t0_visible=True)
    assert post_long.shape == (2, 5000)
    assert torch.isfinite(post_long).all()
    assert float(post_long.min().item()) >= 0.0 and float(post_long.max().item()) <= 1.0
    assert torch.allclose(post_long[:, 0], torch.ones(2, device=dev))


def test_hmm_bayes_flicker_healing_absent_ghost_suppression_and_boundary() -> None:
    from src.optim.eval_utils import apply_hmm_bayes_to_multiobj_logits

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W = 32, 32

    def _make_seq(frame_peak_logits: List[float], box: Tuple[int, int, int, int] = (8, 8, 16, 16)) -> torch.Tensor:
        t_len = len(frame_peak_logits)
        logits = torch.zeros((t_len, 2, H, W), dtype=torch.float32, device=dev)
        logits[:, 1] = -5.0
        y0, x0, y1, x1 = box
        for t, val in enumerate(frame_peak_logits):
            logits[t, 1, y0:y1, x0:x1] = val
        return logits

    seq_flicker = _make_seq([4.0, 4.0, -1.5, 4.0, 4.0])
    gated_a, p_a = apply_hmm_bayes_to_multiobj_logits(seq_flicker, stay_prob=0.80, gamma=0.50, thresh=0.50)
    assert float(p_a[2, 0].item()) > 0.70
    assert torch.equal(gated_a[0], seq_flicker[0])
    assert torch.equal(gated_a[:, 0], seq_flicker[:, 0])

    seq_noise_occ = torch.zeros((6, 2, H, W), dtype=torch.float32, device=dev)
    seq_noise_occ[:, 1] = -5.0
    seq_noise_occ[0, 1, 8:16, 8:16] = 4.0
    for t in range(1, 6):
        seq_noise_occ[t, 1, 10:12, 10:12] = 1.5
    gated_b, p_b = apply_hmm_bayes_to_multiobj_logits(
        seq_noise_occ, stay_prob=0.80, gamma=0.50, thresh=0.50, presence_topk=16
    )
    assert (p_b[1:, 0] < 0.15).all()
    assert (gated_b[1:].argmax(dim=1) == 0).all()

    seq_single_ghost = _make_seq([4.0, -4.0, -4.0, 1.0, -4.0, -4.0])
    gated_c, p_c = apply_hmm_bayes_to_multiobj_logits(
        seq_single_ghost, stay_prob=0.80, gamma=0.50, thresh=0.50, presence_topk=16
    )
    assert float(p_c[3, 0].item()) < 0.25
    assert (gated_c[3].argmax(dim=0) == 0).all()

    z_grid = torch.linspace(-18.0, 18.0, 73, device=dev).view(1, 1, 1, 73).repeat(3, 1, 1, 1)
    logits_d = torch.cat([torch.zeros_like(z_grid), z_grid], dim=1)
    occ_d = torch.tensor([[5.0], [-0.5], [-2.5]], dtype=torch.float32, device=dev)
    for th in (0.35, 0.50, 0.70):
        gated_d, p_d = apply_hmm_bayes_to_multiobj_logits(
            logits_d, occ_logits_tk=occ_d, stay_prob=0.80, gamma=0.50, thresh=th, preserve_first_frame=True
        )
        assert torch.isfinite(gated_d).all()
        for t in (1, 2):
            p_prod = (p_d[t, 0] ** 0.50) * torch.sigmoid(z_grid[t, 0, 0])
            expected_pos = p_prod >= th
            actual_pos = gated_d[t, 1, 0] >= 0.0
            far = (p_prod - th).abs() > 1e-5
            assert torch.equal(actual_pos[far], expected_pos[far])


def test_hmm_bayes_multiobject_midvideo_entry_and_eval_integration() -> None:
    from src.optim.eval_utils import (
        _infer_video_items,
        apply_hmm_bayes_to_multiobj_logits,
        get_vos_metrics_funcs,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W = 32, 32
    T = 7
    logits = torch.zeros((T, 3, H, W), dtype=torch.float32, device=dev)
    logits[:, 1] = -5.0
    logits[:, 1, 2:10, 2:10] = 4.0
    logits[:3, 2] = -1e4
    logits[3:, 2] = -5.0
    logits[3, 2, 18:26, 18:26] = 4.0
    for t in range(4, T):
        logits[t, 2, 20:22, 20:22] = 1.5

    gated, p_hmm = apply_hmm_bayes_to_multiobj_logits(
        logits, object_first_frames=[0, 3], stay_prob=0.80, gamma=0.50, thresh=0.50, presence_topk=16
    )
    assert torch.equal(gated[:3, 2], logits[:3, 2])
    assert float(p_hmm[:3, 1].abs().max().item()) == 0.0
    assert float(p_hmm[3, 1].item()) == 1.0
    assert torch.equal(gated[3, 2], logits[3, 2])
    assert (gated[1:, 1, 2:10, 2:10] > 2.0).all()
    assert (gated[4:, 2].max(dim=-1).values.max(dim=-1).values < 0.0).all()

    class _FixedLogitModel(nn.Module):
        def __init__(self, out_logits: torch.Tensor) -> None:
            super().__init__()
            self.out_logits = out_logits

        def predict_video(self, **kwargs: Any) -> torch.Tensor:
            return self.out_logits.unsqueeze(0)

    gt = np.zeros((T, H, W), dtype=np.uint8)
    gt[:, 2:10, 2:10] = 1
    gt[3, 18:26, 18:26] = 2
    item = {
        "uid": "hmm_test_vid",
        "dataset": "mose_dev",
        "frames": torch.zeros((T, 3, H, W), dtype=torch.float32),
        "prompt_masks": torch.zeros((T, 2, H, W), dtype=torch.float32),
        "has_prompt": torch.zeros((T, 2), dtype=torch.bool),
        "object_ids": [1, 2],
        "object_first_frame_idx": {1: 0, 2: 3},
        "orig_hw": (H, W),
        "gt_masks_native": gt,
    }
    eval_fn, agg_fn = get_vos_metrics_funcs()
    model = _FixedLogitModel(logits)

    res_raw, _ = _infer_video_items(model, [item], dev, None, 8, eval_fn, eval_hmm_bayes=False)
    res_hmm, _ = _infer_video_items(
        model, [item], dev, None, 8, eval_fn, eval_hmm_bayes=True, hmm_stay_prob=0.80, hmm_gamma=0.50
    )
    jf_raw = float(agg_fn(res_raw)["JF_mean"])
    jf_hmm = float(agg_fn(res_hmm)["JF_mean"])
    assert jf_hmm > jf_raw + 0.30 and jf_hmm > 0.99


# =============================================================================
# 4. Empty-Frame Max-Logit Calibration Tests
# =============================================================================


def test_empty_max_logit_calibration_leak_free_and_dirac_free() -> None:
    from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T, K, H, W = 1, 4, 2, 16, 16
    has_prompt = torch.zeros((B, T, K), dtype=torch.bool, device=dev)
    has_prompt[0, 0, 0] = True
    has_prompt[0, 2, 1] = True
    valid_objects = torch.ones((B, K), dtype=torch.bool, device=dev)

    target_masks = torch.zeros((B, T, H, W), dtype=torch.long, device=dev)
    target_masks[0, 0, 4:8, 4:8] = 1
    target_masks[0, 1, 4:8, 4:8] = 1
    target_masks[0, 2, 0:4, 0:4] = 255
    target_masks[0, 2, 10:14, 10:14] = 2
    target_masks[0, 3, 4:8, 4:8] = 1

    g = torch.Generator().manual_seed(404)
    obj_logits = torch.randn((B, T, K, H, W), generator=g).to(dev).requires_grad_(True)
    l_base = HardVOSLoss(empty_max_logit_weight=0.0)
    l_on = HardVOSLoss(
        ce_weight=0.0,
        dice_weight=0.0,
        bce_weight=0.0,
        aux_weight=0.0,
        empty_max_logit_weight=1.0,
        empty_max_logit_margin=1.0,
        empty_topk_pixels=16,
    )

    out_base = l_base({"obj_logits": obj_logits}, target_masks, has_prompt, valid_objects)
    assert float(out_base["loss_empty"].item()) == 0.0

    z = torch.full((B, T, K, H, W), -4.0, device=dev)
    z[0, 0, 0, 8:12, 8:12] = 5.0
    z[0, 1, 0, 8:12, 8:12] = 5.0
    z[0, 2, 0, 0:4, 0:4] = 6.0
    z[0, 2, 0, 10:14, 10:14] = 6.0
    z[0, 2, 0, 6:10, 6:10] = 4.0
    z[0, 2, 1, 6:10, 6:10] = 5.0
    z[0, 3, 0, 6:10, 6:10] = 5.0
    z[0, 3, 1, 6:10, 6:10] = 3.0
    z.requires_grad_(True)

    res = l_on({"obj_logits": z}, target_masks, has_prompt, valid_objects)
    assert float(res["loss_empty"].item()) > 0.0
    res["loss"].backward()
    grad = z.grad
    assert grad is not None and torch.isfinite(grad).all()

    assert float(grad[0, 0].abs().max().item()) == 0.0
    assert float(grad[0, 2, 1].abs().max().item()) == 0.0
    assert float(grad[0, 1, 0].abs().max().item()) == 0.0
    assert float(grad[0, 3, 0].abs().max().item()) == 0.0
    assert float(grad[0, 2, 0, 0:4, 0:4].abs().max().item()) == 0.0
    assert float(grad[0, 2, 0, 10:14, 10:14].abs().max().item()) == 0.0
    assert (grad[0, 2, 0, 6:10, 6:10] > 0.0).all()
    assert (grad[0, 3, 1, 6:10, 6:10] > 0.0).all()

    hp1 = torch.zeros((1, 4, 1), dtype=torch.bool, device=dev)
    hp1[0, 0, 0] = True
    tm1 = torch.zeros((1, 4, H, W), dtype=torch.long, device=dev)
    tm1[0, 0, 4:8, 4:8] = 1
    tm1[0, 1, 4:8, 4:8] = 1
    tm1[0, 3, 4:8, 4:8] = 1
    z1 = torch.full((1, 4, 1, H, W), 2.0, device=dev, requires_grad=True)
    r1 = l_on({"obj_logits": z1}, tm1, hp1)

    hp2 = hp1.repeat(2, 1, 1)
    tm2 = tm1.repeat(2, 1, 1, 1)
    tm2[1, 2, 4:8, 4:8] = 1
    z2 = torch.full((2, 4, 1, H, W), 2.0, device=dev, requires_grad=True)
    r2 = l_on({"obj_logits": z2}, tm2, hp2)
    assert math.isclose(
        float(r2["loss_empty"].item()),
        0.5 * float(r1["loss_empty"].item()),
        rel_tol=1e-5,
    )

    dloss = DistillVOSLoss(
        feat_weight=0.0,
        logit_weight=0.0,
        affinity_weight=0.0,
        empty_max_logit_weight=0.15,
        empty_max_logit_margin=1.0,
    ).to(dev)
    dout = dloss({"obj_logits": z1.detach()}, target_masks=tm1, has_prompt=hp1)
    assert "loss_empty" in dout and float(dout["loss_empty"].item()) > 0.0


# =============================================================================
# 5. End-to-End Trainer Smoke Test (All Wave-12 Flags Active!)
# =============================================================================


def test_train_distill_cli_wave12_e2e_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run_w12_smoke"
    manifest, root = _make_synthetic_vos_dataset(
        data_dir,
        num_videos=2,
        num_frames=8,
        hw=(128, 128),
        objects=[(1, (10, 10, 18, 18), (240, 20, 20))],
        absent_frames={1: [4, 5]},
    )

    use_gpu = torch.cuda.is_available()
    cfg = {
        "data": {
            "data_root": str(root),
            "train_manifest": str(manifest),
            "clip_len": 4,
            "stage1_clip_len": 4,
            "crop_h": 64,
            "crop_w": 64,
            "max_objects": 2,
            "max_stride": 1,
            "reverse_prob": 0.0,
            "num_workers": 0,
        },
        "model": {"arch": "toy_video_vos"},
        "teacher": {"enabled": True, "model_id": "mock", "compile_mode": "none", "features_only": True},
        "loss": {"gt_weight": 1.0, "feat_weight": 0.5, "logit_weight": 0.0, "affinity_weight": 0.0},
        "ema": {"enabled": True, "variants": [{"name": "power_s03", "mode": "power", "sigma_rel": 0.03}]},
        "train": {
            "seed": 42,
            "time_budget_sec": 0,
            "total_steps": 4,
            "batch_size": 1,
            "grad_accum": 1,
            "lr": 1e-3,
            "bf16": use_gpu,
            "compile_mode": "none",
            "log_every": 2,
            "val_every": 0,
            "save_every": 0,
        },
        "eval": {
            "val_davis_manifest": str(manifest),
            "val_davis_data_root": str(root),
            "max_short_side": 64,
            "max_long_side": 64,
            "window_size": 4,
        },
    }
    cfg_path = tmp_path / "smoke_w12.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    env = dict(os.environ)
    env["DISTILL_VOS_ENV_ROOT"] = "/home/catid/distill_vos_env"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["TMPDIR"] = "/home/catid/distill_vos_env/tmp"

    cmd = [
        sys.executable,
        "-m",
        "src.train_distill",
        "--config",
        str(cfg_path),
        "--run-dir",
        str(run_dir),
        "--optimizer",
        "muon",
        "--muon-precond",
        "aol",
        "--muon-nesterov-alpha",
        "0.5",
        "--tiny-zoom-prob",
        "0.5",
        "--empty-max-logit-weight",
        "0.15",
        "--empty-max-logit-margin",
        "1.0",
        "--eval-hmm-bayes",
        "--hmm-stay-prob",
        "0.80",
        "--hmm-gamma",
        "0.50",
        "--final-full-eval",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["nan_skips"] == 0
    assert summary["steps_completed"] == 4
    assert summary["muon_precond"] == "aol"
    assert summary["muon_nesterov_alpha"] == 0.5
    assert summary["tiny_zoom_prob"] == 0.5
    assert summary["empty_max_logit_weight"] == 0.15
    assert summary["empty_max_logit_margin"] == 1.0
    assert summary["eval_hmm_bayes"] is True
    assert summary["hmm_stay_prob"] == 0.8
    assert summary["hmm_gamma"] == 0.5
    assert "davis17" in summary["final_evals"]

    metrics_lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train_recs = [r for r in metrics_lines if r.get("type") == "train"]
    assert len(train_recs) >= 1
    assert all("loss_empty" in r and math.isfinite(r["loss"]) for r in train_recs)


def test_ema_export_state_dict_preserves_aliased_submodules() -> None:
    """Verify EMA export_state_dict & _reconcile_aliased_state_dict update aliased submodule keys."""
    from src.optim.ema import EMAConfig, MultiEMATracker
    from src.train_distill import _reconcile_aliased_state_dict

    class _AliasedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(8, 8)
            self.feature_encoder = nn.Module()
            self.feature_encoder.backbone = self.backbone  # Exact same module alias pattern!
            self.head = nn.Linear(8, 2)

    torch.manual_seed(7)
    m = _AliasedNet()
    tracker = MultiEMATracker(m, [EMAConfig(name="swa", mode="constant", decay=0.5)])
    with torch.no_grad():
        m.backbone.weight.add_(5.0)
        m.head.weight.add_(5.0)
    tracker.update(m)
    with torch.no_grad():
        m.backbone.weight.add_(10.0)
        m.head.weight.add_(10.0)

    # Exported state_dict must have IDENTICAL EMA weights on BOTH backbone.* and feature_encoder.backbone.*!
    exported = tracker.export_state_dict("swa", m, cpu=True)
    assert torch.equal(exported["backbone.weight"], exported["feature_encoder.backbone.weight"])
    assert not torch.equal(exported["backbone.weight"], m.backbone.weight.detach().cpu())

    # Loading exported state_dict into a fresh model must match apply_shadow bit-for-bit!
    m_loaded = _AliasedNet()
    m_loaded.load_state_dict(exported, strict=True)
    with tracker.apply_shadow("swa", m):
        for p_a, p_b in zip(m.parameters(), m_loaded.parameters()):
            assert torch.equal(p_a.detach().cpu(), p_b.detach().cpu())

    # Reconciling a legacy checkpoint whose alias keys held raw weights must also recover EMA weights!
    legacy_sd = dict(exported)
    legacy_sd["feature_encoder.backbone.weight"] = m.backbone.weight.detach().cpu().clone()
    reconciled = _reconcile_aliased_state_dict(m_loaded, legacy_sd)
    assert torch.equal(reconciled["feature_encoder.backbone.weight"], exported["backbone.weight"])

