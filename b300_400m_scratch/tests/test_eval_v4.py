"""Tests for Eval-v4.1 post-processing (``second_opt.vos.eval_v4``) and FP64 soup (``second_opt.vos.model_soup``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.eval_v4 import (
    apply_hmm_bayes_v3b_gate,
    extract_top2_nms_peaks,
    hmm_filter_occ_v3b,
    roi_zoom_v41,
)
from second_opt.vos.model_soup import load_checkpoint_state_dict, normalize_weights, soup_checkpoints, weighted_soup
from second_opt.vos.train_vos import (
    _apply_hmm_bayes_v2_gate,
    _compute_causal_adj_frame_corr,
    _hmm_filter_occ_adaptive,
)


class _CausalDummyVOS(nn.Module):
    """Deterministic model whose output at frame t depends only on frames[:, :t+1] and the prompt."""

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
        B, T, C, H, W = frames.shape
        pm = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
        t_idx = torch.arange(1, T + 1, device=frames.device, dtype=torch.float32).view(1, T, 1, 1, 1)
        lum = (torch.cumsum(frames.float(), dim=1) / t_idx).mean(dim=2, keepdim=True)
        p_blur = F.avg_pool2d(pm.float(), kernel_size=5, stride=1, padding=2).unsqueeze(1)
        mask_logits = 4.0 * p_blur + 1.5 * (lum - 0.5) - 1.2
        occ_logits = (lum.mean(dim=(-3, -2, -1)) - 0.35) * 4.0
        return {"mask_logits": mask_logits.to(frames.dtype), "occ_logits": occ_logits.unsqueeze(-1).to(frames.dtype)}


def _amp_off():
    return torch.amp.autocast("cpu", enabled=False)


def _make_clips(seed: int = 1234) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    B, T, H, W = 4, 8, 64, 64
    frames = torch.rand((B, T, 3, H, W), dtype=torch.float32)
    frames[0, 2] = 0.02  # occlusion-like dip
    frames[1, 4] = 0.02
    frames[2] = 0.75 + 0.05 * torch.randn_like(frames[2])
    frames[3, :5] = 0.70 + 0.05 * torch.randn_like(frames[3, :5])  # smooth, then a scene cut at t=5 (Path 2 trigger)
    frames[3, 5:, :, :, : W // 2] = 1.0
    frames[3, 5:, :, :, W // 2 :] = 0.0
    prompt = torch.zeros((B, 1, H, W), dtype=torch.float32)
    prompt[0, 0, 28:31, 28:31] = 1.0  # 0.22% of frame
    prompt[1, 0, 20:22, 20:22] = 1.0  # 0.10%
    prompt[2, 0, 24:34, 24:34] = 1.0  # 2.44%
    prompt[3, 0, 10:15, 10:15] = 1.0  # 0.61%
    return frames, prompt


def _run_v41(model: nn.Module, frames: torch.Tensor, prompt: torch.Tensor):
    c_adj = _compute_causal_adj_frame_corr(frames)
    out = model(frames, prompt)
    z1, o1 = out["mask_logits"], out["occ_logits"]
    stats: dict[str, int] = {}
    z_rz, o_rz, z_p1, _ = roi_zoom_v41(model, frames, prompt, z1, o1, _amp_off, c_adj=c_adj, stats_out=stats)
    p_hmm, p_peak, reapp = hmm_filter_occ_v3b(o_rz, z_rz, c_adj)
    pred = apply_hmm_bayes_v3b_gate(z_rz, p_hmm, p_peak, reapp, c_adj, gamma=0.35)
    return c_adj, z1, z_rz, z_p1, p_hmm, pred, stats


def test_post_processing_adds_no_future_dependence() -> None:
    model = _CausalDummyVOS().eval()
    frames, prompt = _make_clips()
    ref = _run_v41(model, frames, prompt)
    assert ref[6].get("mini_candidates", 0) > 0, "Path 2 never triggered; test would not exercise it"
    T = frames.shape[1]
    for t_cut in range(1, T - 1):
        fr = frames.clone()
        fr[:, t_cut + 1 :] = torch.rand_like(fr[:, t_cut + 1 :])
        got = _run_v41(model, fr, prompt)
        for name, a, b in zip(("c_adj", "pass1", "roi_v41", "path1", "p_hmm", "pred"), ref[:6], got[:6]):
            assert torch.equal(a[:, : t_cut + 1], b[:, : t_cut + 1]), f"{name} changed at t<={t_cut}"


def test_batch_invariance() -> None:
    model = _CausalDummyVOS().eval()
    frames, prompt = _make_clips()
    ref = _run_v41(model, frames, prompt)
    for b in range(frames.shape[0]):
        one = _run_v41(model, frames[b : b + 1], prompt[b : b + 1])
        assert torch.allclose(ref[2][b : b + 1], one[2], atol=1e-5)
        assert torch.allclose(ref[4][b : b + 1], one[4], atol=1e-6)
        assert torch.equal(ref[5][b : b + 1], one[5])


def test_inputs_not_mutated() -> None:
    model = _CausalDummyVOS().eval()
    frames, prompt = _make_clips()
    out = model(frames, prompt)
    z1, o1 = out["mask_logits"].clone(), out["occ_logits"].clone()
    z_in, o_in = z1.clone(), o1.clone()
    roi_zoom_v41(model, frames, prompt, z_in, o_in, _amp_off)
    assert torch.equal(z_in, z1) and torch.equal(o_in, o1)


def test_v3b_reduces_to_v2_when_additions_disabled() -> None:
    torch.manual_seed(7)
    B, T, H, W = 3, 8, 32, 32
    z = torch.randn((B, T, 1, H, W)) * 3.0
    o = torch.randn((B, T, 1)) * 2.0
    c_adj = torch.rand((B, T)) * 0.6 + 0.4
    p_v2 = _hmm_filter_occ_adaptive(o, c_adj, pin_t0_visible=True)
    p_v3b, p_peak, reapp = hmm_filter_occ_v3b(o, z, c_adj, reapp_prev_thresh=0.0)
    assert not bool(reapp.any())
    assert torch.equal(p_v2, p_v3b)
    for g in (0.25, 0.35, 0.50):
        a = _apply_hmm_bayes_v2_gate(z, p_v2, c_adj, gamma=g, threshold=0.5)
        b = apply_hmm_bayes_v3b_gate(z, p_v3b, p_peak, reapp, c_adj, gamma=g, threshold=0.5, peak_protect=1.01)
        assert torch.equal(a, b)


def test_v3b_keeps_reappearance_that_v2_deletes() -> None:
    # Object visible at t=0, confidently absent at t=1..3, reappears at t=4 with moderate evidence on a jump step.
    B, T, H, W = 1, 6, 32, 32
    occ_p = torch.tensor([[0.99, 0.05, 0.05, 0.05, 0.62, 0.62]])
    o = torch.log(occ_p / (1.0 - occ_p)).unsqueeze(-1)
    z = torch.full((B, T, 1, H, W), -6.0)
    z[:, 0, 0, 10:20, 10:20] = 4.0
    z[:, 4:, 0, 12:20, 12:20] = 1.3  # sigmoid ~0.79 peak
    c_adj = torch.full((B, T), 0.55 + 0.35 * 0.45)  # u = 0.45 -> jump step
    c_adj[:, 0] = 1.0
    p_v2 = _hmm_filter_occ_adaptive(o, c_adj, pin_t0_visible=True)
    pred_v2 = _apply_hmm_bayes_v2_gate(z, p_v2, c_adj, gamma=0.35, threshold=0.5)
    p_v3b, p_peak, reapp = hmm_filter_occ_v3b(o, z, c_adj)
    pred_v3b = apply_hmm_bayes_v3b_gate(z, p_v3b, p_peak, reapp, c_adj, gamma=0.35, threshold=0.5)
    assert bool(reapp[0, 4])
    assert int(pred_v2[0, 4].sum()) == 0, "scenario should reproduce the HMM-v2 deletion"
    assert int(pred_v3b[0, 4].sum()) > 0


def test_extract_top2_nms_peaks() -> None:
    pm = torch.zeros((128, 128))
    pm[20:24, 20:24] = 0.65
    pm[100:104, 100:104] = 0.50
    peaks = extract_top2_nms_peaks(pm)
    assert len(peaks) == 2 and peaks[0][0] == pytest.approx(0.65) and peaks[1][0] == pytest.approx(0.50)
    assert extract_top2_nms_peaks(pm * 0.5) == []  # top peak 0.325 < min_peak_1 = 0.40


# ---------------------------------------------------------------------------- model_soup


def _sd(seed: int, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "w": torch.randn((5, 7), generator=g).to(dtype),
        "b": torch.randn((7,), generator=g).to(dtype),
        "count": torch.tensor(seed, dtype=torch.long),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_soup_single_identity_bit_exact(dtype: torch.dtype) -> None:
    sd = _sd(1, dtype)
    out = weighted_soup([sd], [3.0])
    for k in sd:
        assert out[k].dtype == sd[k].dtype and torch.equal(out[k], sd[k])


def test_soup_matches_fp64_reference_and_normalizes() -> None:
    sds = [_sd(i) for i in (1, 2, 3)]
    w = [1.0, 2.0, 5.0]
    out = weighted_soup(sds, w)
    ref = sum(sd["w"].double() * (wi / 8.0) for sd, wi in zip(sds, w)).float()
    assert torch.equal(out["w"], ref)
    assert torch.equal(weighted_soup(sds, [2.0, 4.0, 10.0])["w"], out["w"])
    assert int(out["count"]) == 1  # non-float buffers come from the first state dict


def test_soup_bf16_rounds_once() -> None:
    sds = [_sd(i, torch.bfloat16) for i in (4, 5, 6)]
    out = weighted_soup(sds)
    ref = (sum(sd["w"].double() for sd in sds) / 3.0).to(torch.bfloat16)
    assert torch.equal(out["w"], ref)


def test_soup_validation_errors() -> None:
    a, b = _sd(1), _sd(2)
    with pytest.raises(KeyError):
        weighted_soup([a, {k: v for k, v in b.items() if k != "b"}])
    with pytest.raises(ValueError):
        weighted_soup([a, {**b, "w": torch.zeros((5, 8))}])
    with pytest.raises(ValueError):
        weighted_soup([a, b], [1.0, -0.5])
    with pytest.raises(ValueError):
        weighted_soup([a, b], [0.0, 0.0])
    with pytest.raises(ValueError):
        weighted_soup([a, b], [1.0])
    with pytest.raises(ValueError):
        normalize_weights([float("nan")], 1)


def test_load_checkpoint_state_dict_is_strict(tmp_path: Path) -> None:
    p = tmp_path / "ck.pt"
    torch.save({"model_preset": "x", "model_state_dict": _sd(1)}, p)
    assert torch.equal(load_checkpoint_state_dict(p, "raw")["w"], _sd(1)["w"])
    with pytest.raises(KeyError):
        load_checkpoint_state_dict(p, "ema")
    with pytest.raises(ValueError):
        load_checkpoint_state_dict(p, "best")


def test_soup_checkpoints(tmp_path: Path) -> None:
    paths = []
    for i in (1, 2):
        p = tmp_path / f"ck{i}.pt"
        torch.save({"model_preset": "x", "model_config": {}, "ema_state_dict": _sd(i), "model_state_dict": _sd(10 + i)}, p)
        paths.append(p)
    sd, meta = soup_checkpoints(paths, [1.0, 3.0], which="ema")
    ref = (0.25 * _sd(1)["w"].double() + 0.75 * _sd(2)["w"].double()).float()
    assert torch.equal(sd["w"], ref) and meta["model_preset"] == "x"
    bad = tmp_path / "bad.pt"
    torch.save({"model_preset": "y", "ema_state_dict": _sd(3)}, bad)
    with pytest.raises(ValueError):
        soup_checkpoints([paths[0], bad])
