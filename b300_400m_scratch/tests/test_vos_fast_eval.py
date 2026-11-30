"""Bit-exact Fast Dual-Val, Knee-Protected HMM-Bayes, SAM2Long-v2, ProgRes & Self-Calib tests (`#595` Item 6)."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_vos_cache as bvc  # noqa: E402
import run_vos_study as rvs  # noqa: E402
from second_opt.distributed import DistContext  # noqa: E402
from second_opt.vos.data import (  # noqa: E402
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    FixedVOSValidationLoader,
    VOSMemmapDataset,
    assign_indices_lpt,
    gpu_vos_augment,
    pack_bitmasks,
)
from second_opt.vos.metrics import (  # noqa: E402
    VOSLoss,
    VOSMetricAccumulator,
    _compute_joint_empty_loss,
    apply_bayesian_occ_gating,
    apply_knee_bayesian_occ_gating,
    build_gt_boundary_cache,
    compute_joint_empty_from_top_z,
    compute_vos_frame_jf_packed_sweeps,
    compute_vos_frame_jf_torch,
    hmm_smooth_occ_posterior,
)
from second_opt.vos.train_vos import (  # noqa: E402
    SelfCalibratingStepBudget,
    _apply_bayesian_occ_gating,
    _apply_hmm_bayesian_from_p_hmm,
    _apply_viterbi_and_blob_filter,
    _eval_sam2long_batch,
    build_vos_arg_parser,
    evaluate_vos_validation,
    parse_prog_res_stages,
)


# ---------------------------------------------------------------------------
# Helpers: Synthetic Edge-Case Validation Shard & Deterministic VOS Model
# ---------------------------------------------------------------------------


def _build_edge_case_val_manifest(
    tmp_path: Path,
    *,
    num_clips: int = 32,
    clip_len: int = 8,
    height: int = 128,
    width: int = 128,
    seed: int = 1234,
) -> Path:
    """Create a synthetic memmap shard covering all VOS boundary & occlusion edge cases."""
    rng = np.random.default_rng(seed)
    ds_names = ["davis2017", "sav", "lvos_v2"]
    clips_data: list[dict[str, Any]] = []

    for i in range(num_clips):
        ds = ds_names[i % len(ds_names)]
        rgb = rng.integers(0, 256, size=(clip_len, height, width, 3), dtype=np.uint8)
        masks = np.zeros((clip_len, height, width), dtype=np.uint8)
        valid = np.ones((clip_len,), dtype=np.uint8)

        # Prompt frame t=0 always has an object (vary size from tiny 3x3 to large 40x40)
        if i % 8 == 0:
            # Tiny object (< 16 px)
            masks[:, 30:33, 40:43] = 1
        elif i % 8 == 1:
            # Disappear -> Reappear clip (t=2,3,4 absent; t=5,6,7 reappear shifted)
            masks[0:2, 20:52, 24:56] = 1
            masks[5:clip_len, 40:72, 48:80] = 1
        elif i % 8 == 2:
            # Permanently disappears after t=1 (all propagated frames empty GT!)
            masks[0:2, 50:80, 50:80] = 1
        elif i % 8 == 3:
            # Partial valid_frame_mask gaps (unannotated middle frames t=3,5)
            for t in range(clip_len):
                y0 = 15 + 3 * t
                x0 = 20 + 4 * t
                masks[t, y0 : y0 + 28, x0 : x0 + 24] = 1
            valid[3] = 0
            valid[5] = 0
        elif i % 8 == 4:
            # Thin boundary-heavy ring shape
            masks[:, 24:64, 24:64] = 1
            masks[:, 27:61, 27:61] = 0
        else:
            # Moving blob with occasional single-frame absence
            for t in range(clip_len):
                if i % 3 == 0 and t == 4:
                    continue
                y0 = 16 + ((t * 5 + i) % 48)
                x0 = 16 + ((t * 4 + i * 3) % 48)
                masks[t, y0 : y0 + 30, x0 : x0 + 26] = 1

        present = (masks.reshape(clip_len, -1).sum(axis=1) > 0).astype(np.uint8)
        clips_data.append(
            {
                "rgb": rgb,
                "masks_packed": pack_bitmasks(masks),
                "valid": valid,
                "present": present,
                "ignore_packed": None,
                "meta": {
                    "clip_id": f"{ds}:val:vid_{i:04d}:tr1:f0",
                    "dataset": ds,
                    "split": "val",
                    "video": f"{ds}_vid_{i:04d}",
                    "recording_key": f"{ds}:vid_{i:04d}",
                    "track_id": 1,
                    "frame_indices": list(range(clip_len)),
                    "orig_h": height,
                    "orig_w": width,
                    "scale_mode": "resize_square",
                    "is_manual": True,
                    "has_ignore": False,
                    "weight": 1.0,
                },
            }
        )

    cache_dir = tmp_path / "vos_cache"
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cache_dir / "val_edge" / "shard_0000"
    info = bvc.write_vos_shard(shard_dir, clips_data, t_len=clip_len, height=height, width=width)
    manifest_path = manifests_dir / "val_edge.json"
    bvc._write_manifest_from_shards(
        manifest_path=manifest_path,
        version="val_edge",
        split="val",
        cache_root=cache_dir,
        shard_results=[{"shard_dir": str(shard_dir), **info}],
        t_len=clip_len,
        height=height,
        width=width,
        write_sha256=False,
    )
    return manifest_path


class _DeterministicDummyVOSModel(nn.Module):
    """Deterministic model producing rich mask_logits + occ_logits (near-threshold, empty, high-occ)."""

    def __init__(self, *, seed: int = 7) -> None:
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.register_buffer("_w", torch.tensor([0.6, -0.4, 0.3], dtype=torch.float32))
        self._seed = seed

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_occ: bool = True,
        return_aux: bool = False,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        B, T, _, H, W = frames.shape
        rgb_proj = (frames.float() * self._w.view(1, 1, 3, 1, 1)).sum(dim=2, keepdim=True)
        p_t = prompt_mask.float().unsqueeze(1).expand(B, T, 1, H, W)
        t_idx = torch.arange(T, device=frames.device, dtype=torch.float32).view(1, T, 1, 1, 1)
        clip_hash = frames[:, 0, 0, 0, 0].float().view(B, 1, 1, 1, 1)
        mask_logits = (
            4.5 * (p_t - 0.45)
            + 0.75 * rgb_proj
            - 0.35 * t_idx * (clip_hash > 0.0).float()
        )
        if T >= 6:
            mask_logits[:, 2:4] = mask_logits[:, 2:4] - 2.2 * (clip_hash < -0.2).float()
            mask_logits[:, 5:] = mask_logits[:, 5:] + 1.5 * (clip_hash > 0.3).float()

        occ_raw = (
            mask_logits.amax(dim=(-2, -1)) * 0.45
            - 0.65
            + 0.5 * torch.sin(t_idx.squeeze(-1).squeeze(-1) + clip_hash.squeeze(-1).squeeze(-1))
        )
        out: dict[str, torch.Tensor] = {"mask_logits": mask_logits.to(frames.dtype)}
        if return_occ:
            out["occ_logits"] = occ_raw.to(frames.dtype)
        return out


# ---------------------------------------------------------------------------
# 1. Bit-Exact 0.000000 J&F Parity: Fast Dual-Val vs Naive Reference (GPU 3!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU Dual-Val parity test")
def test_fast_dual_val_bit_exact_parity_cuda(tmp_path: Path) -> None:
    """Verify bit-exact `0.000000` J&F parity of fast Dual-Val (Pillars 1A+1B+1C+1D + cache) vs naive ref."""
    device = torch.device("cuda:0")
    manifest_path = _build_edge_case_val_manifest(tmp_path, num_clips=32, clip_len=8, height=128, width=128)
    ds = VOSMemmapDataset(manifest_path)

    # Batch size 12 forces padding on final batch (32 = 12 + 12 + 8 + 4 pad) -> tests is_pad parity too!
    loader_fast = FixedVOSValidationLoader(
        ds, batch_size=12, rank=0, world_size=1, device=device, dtype=torch.float32, cache_shard=True
    )
    loader_ref = FixedVOSValidationLoader(
        ds, batch_size=12, rank=0, world_size=1, device=device, dtype=torch.float32, cache_shard=False
    )

    model = _DeterministicDummyVOSModel().to(device).eval()
    criterion = VOSLoss(loss_version="v2")
    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=device, is_distributed=False)
    ds_names = sorted(ds.dataset_counts().keys())

    occ_gate_sweep = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    occ_joint_gamma_sweep = [0.25, 0.50, 0.75, 1.00, 1.50]
    hmm_bayes_gamma_sweep = [0.25, 0.35, 0.50, 0.75]
    stay_vis, stay_abs, tau_vis = 0.85, 0.72, 0.70

    # Run fast GPU Dual-Val TWICE to verify cached shard epoch-1 == epoch-2 bit-exactly!
    fast_res_1 = evaluate_vos_validation(
        model,
        loader_fast,
        criterion,
        ctx,
        None,
        dataset_names=ds_names,
        occ_gate_threshold=0.50,
        occ_gate_sweep=occ_gate_sweep,
        occ_joint_gamma_sweep=occ_joint_gamma_sweep,
        eval_viterbi=True,
        eval_hmm_bayes=True,
        hmm_bayes_stay=0.80,
        hmm_bayes_stay_vis=stay_vis,
        hmm_bayes_stay_abs=stay_abs,
        hmm_bayes_tau_vis=tau_vis,
        hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
        eval_sam2long=True,
    )
    assert loader_fast._cached_rgb is not None
    fast_res_2 = evaluate_vos_validation(
        model,
        loader_fast,
        criterion,
        ctx,
        None,
        dataset_names=ds_names,
        occ_gate_threshold=0.50,
        occ_gate_sweep=occ_gate_sweep,
        occ_joint_gamma_sweep=occ_joint_gamma_sweep,
        eval_viterbi=True,
        eval_hmm_bayes=True,
        hmm_bayes_stay=0.80,
        hmm_bayes_stay_vis=stay_vis,
        hmm_bayes_stay_abs=stay_abs,
        hmm_bayes_tau_vis=tau_vis,
        hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
        eval_sam2long=True,
    )

    # Naive reference: CPU/uncached per-accumulator update_batch(..., use_gpu_metrics=False)!
    ref_raw = VOSMetricAccumulator(ds_names, use_gpu_metrics=False)
    ref_gated = VOSMetricAccumulator(ds_names, use_gpu_metrics=False)
    ref_sweep = {th: VOSMetricAccumulator(ds_names, use_gpu_metrics=False) for th in occ_gate_sweep}
    ref_joint = {g: VOSMetricAccumulator(ds_names, use_gpu_metrics=False) for g in occ_joint_gamma_sweep}
    ref_hmm = {g: VOSMetricAccumulator(ds_names, use_gpu_metrics=False) for g in hmm_bayes_gamma_sweep}
    ref_vit = VOSMetricAccumulator(ds_names, use_gpu_metrics=False)
    ref_s2l = VOSMetricAccumulator(ds_names, use_gpu_metrics=False)
    ref_s2l_hmm = {g: VOSMetricAccumulator(ds_names, use_gpu_metrics=False) for g in hmm_bayes_gamma_sweep}

    with torch.inference_mode():
        for batch in loader_ref:
            assert batch.ignore_pixel_mask is None  # Zero-ignore fast path verified!
            frames = batch.frames
            prompt = batch.prompt_mask
            targets = batch.target_masks
            valid = batch.valid_frame_mask
            ds_ids = batch.dataset_ids
            is_pad = batch.is_pad

            out = model(frames, prompt, return_occ=True, return_aux=False)
            ml = out["mask_logits"]
            ol = out["occ_logits"]

            ref_raw.update_batch(ml, targets, ds_ids, occ_logits=ol, valid_frame_mask=valid, is_pad=is_pad)
            # Frame-level binary gate reference (explicit pixel zeroing via -1e4 logit)
            occ_p = torch.sigmoid(ol[:, :, 0] if ol.ndim == 3 else ol).float()
            gate_50 = (occ_p >= 0.50).to(ml.dtype).unsqueeze(2).unsqueeze(-1).unsqueeze(-1)
            ref_gated.update_batch(
                ml * gate_50 + (-1e4) * (1.0 - gate_50),
                targets,
                ds_ids,
                occ_logits=ol,
                valid_frame_mask=valid,
                is_pad=is_pad,
            )
            for th, acc_th in ref_sweep.items():
                g_th = (occ_p >= th).to(ml.dtype).unsqueeze(2).unsqueeze(-1).unsqueeze(-1)
                acc_th.update_batch(
                    ml * g_th + (-1e4) * (1.0 - g_th),
                    targets,
                    ds_ids,
                    occ_logits=ol,
                    valid_frame_mask=valid,
                    is_pad=is_pad,
                )
            for g, acc_g in ref_joint.items():
                eg, flg = _apply_bayesian_occ_gating(ml, ol, g, threshold=0.5)
                acc_g.update_batch(
                    eg, targets, ds_ids, occ_logits=ol, valid_frame_mask=valid, is_pad=is_pad, from_logits=flg
                )
            p_hmm = hmm_smooth_occ_posterior(
                ol, stay_prob=0.80, stay_vis=stay_vis, stay_abs=stay_abs, from_logits=True, pin_t0_visible=True
            )
            for g, acc_hb in ref_hmm.items():
                ehb, flhb = _apply_hmm_bayesian_from_p_hmm(ml, p_hmm, g, threshold=0.5, tau_vis=tau_vis)
                acc_hb.update_batch(
                    ehb, targets, ds_ids, occ_logits=ol, valid_frame_mask=valid, is_pad=is_pad, from_logits=flhb
                )
            vit_l = _apply_viterbi_and_blob_filter(ml, ol, prompt)
            ref_vit.update_batch(vit_l, targets, ds_ids, occ_logits=ol, valid_frame_mask=valid, is_pad=is_pad)

            s2l_l, s2l_o = _eval_sam2long_batch(model, frames, ml, ol, contextlib.nullcontext, return_occ=True)
            ref_s2l.update_batch(s2l_l, targets, ds_ids, occ_logits=s2l_o, valid_frame_mask=valid, is_pad=is_pad)
            p_hmm_s2l = hmm_smooth_occ_posterior(
                s2l_o, stay_prob=0.80, stay_vis=stay_vis, stay_abs=stay_abs, from_logits=True, pin_t0_visible=True
            )
            for g, acc_shb in ref_s2l_hmm.items():
                eshb, flshb = _apply_hmm_bayesian_from_p_hmm(s2l_l, p_hmm_s2l, g, threshold=0.5, tau_vis=tau_vis)
                acc_shb.update_batch(
                    eshb, targets, ds_ids, occ_logits=s2l_o, valid_frame_mask=valid, is_pad=is_pad, from_logits=flshb
                )

    def _assert_exact(fast_val: float, ref_val: float, label: str) -> None:
        diff = abs(float(fast_val) - float(ref_val))
        assert diff <= 1e-12, f"Parity mismatch on {label}: fast={fast_val:.12f} ref={ref_val:.12f} diff={diff:.3e}"

    # Verify epoch-1 == epoch-2 bit-exact
    _assert_exact(fast_res_1["J_and_F"], fast_res_2["J_and_F"], "cached_epoch_repeat_JF")
    _assert_exact(fast_res_1["hmm_bayes_best_jf"], fast_res_2["hmm_bayes_best_jf"], "cached_epoch_repeat_hmm")
    _assert_exact(fast_res_1["sam2long_hmm_bayes_jf"], fast_res_2["sam2long_hmm_bayes_jf"], "cached_epoch_repeat_s2l_hmm")

    # Verify EVERY metric vs naive CPU reference!
    raw_ref_s = ref_raw.summarize()
    for k in ("J", "F", "J_and_F", "occ_acc", "occ_f1"):
        _assert_exact(fast_res_1[k], raw_ref_s[k], f"raw.{k}")
    for ds_k in ds_names:
        _assert_exact(fast_res_1["per_dataset"][ds_k]["JF"], raw_ref_s["per_dataset"][ds_k]["JF"], f"raw.ds.{ds_k}")

    _assert_exact(fast_res_1["occ_gated_jf"], ref_gated.summarize()["J_and_F"], "occ_gated_jf")
    for th in occ_gate_sweep:
        _assert_exact(
            fast_res_1["occ_gated_by_thresh"][f"{th:g}"]["J_and_F"],
            ref_sweep[th].summarize()["J_and_F"],
            f"occ_gated_by_thresh[{th:g}]",
        )
    for g in occ_joint_gamma_sweep:
        _assert_exact(
            fast_res_1["joint_gated_by_gamma"][f"{g:g}"]["J_and_F"],
            ref_joint[g].summarize()["J_and_F"],
            f"joint_gated[{g:g}]",
        )
    for g in hmm_bayes_gamma_sweep:
        _assert_exact(
            fast_res_1["hmm_bayes_by_gamma"][f"{g:g}"]["J_and_F"],
            ref_hmm[g].summarize()["J_and_F"],
            f"hmm_bayes[{g:g}]",
        )
    _assert_exact(fast_res_1["viterbi_jf"], ref_vit.summarize()["J_and_F"], "viterbi_jf")
    _assert_exact(fast_res_1["sam2long_jf"], ref_s2l.summarize()["J_and_F"], "sam2long_jf")
    for g in hmm_bayes_gamma_sweep:
        _assert_exact(
            fast_res_1["sam2long_hmm_bayes_by_gamma"][f"{g:g}"]["J_and_F"],
            ref_s2l_hmm[g].summarize()["J_and_F"],
            f"sam2long_hmm_bayes[{g:g}]",
        )
    expected_best_s2l_hmm = max(acc.summarize()["J_and_F"] for acc in ref_s2l_hmm.values())
    _assert_exact(fast_res_1["sam2long_hmm_bayes_jf"], expected_best_s2l_hmm, "sam2long_hmm_bayes_jf_best")

    # Also verify clear_cache() releases GPU memory cleanly
    loader_fast.clear_cache()
    assert loader_fast._cached_rgb is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed sweeps kernel test")
def test_packed_sweeps_delta_skip_bit_exact_cuda() -> None:
    """Verify `compute_vos_frame_jf_packed_sweeps` delta-skip optimization matches per-sweep exact J&F."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(99)
    B, Tm1, H, W = 6, 7, 128, 128
    gt = torch.rand((B, Tm1, H, W), generator=g, device=device) > 0.72
    gt[0, 2] = False  # Empty GT edge case
    pred_raw = torch.rand((B, Tm1, H, W), generator=g, device=device) > 0.70
    pred_raw[0, 2] = False  # Both empty -> J=1, F=1
    pred_raw[1, 3] = False  # Pred empty, GT non-empty -> J=0, F=0

    # Mix identical-to-raw, completely-empty, and partially-modified sweep tensors
    sweep_preds = [
        pred_raw.clone(),  # 100% delta-skip hit!
        torch.zeros_like(pred_raw),  # 100% empty-pred shortcut!
        pred_raw & (torch.rand((B, Tm1, H, W), generator=g, device=device) > 0.15),  # Partial diff
        pred_raw | (torch.rand((B, Tm1, H, W), generator=g, device=device) > 0.92),  # Expansion diff
    ]
    gt_cache = build_gt_boundary_cache(gt)
    j_raw, f_raw, pa_raw, gt_any = compute_vos_frame_jf_torch(pred_raw, gt, gt_cache=gt_cache)
    j_list, f_list, pa_list = compute_vos_frame_jf_packed_sweeps(
        pred_raw, sweep_preds, gt_cache, j_raw, f_raw
    )
    assert len(j_list) == len(sweep_preds)
    for idx, (sp, jp, fp, pap) in enumerate(zip(sweep_preds, j_list, f_list, pa_list)):
        jr, fr, par, _ = compute_vos_frame_jf_torch(sp, gt, gt_cache=None)
        assert torch.allclose(jp, jr, atol=1e-12, rtol=0.0), f"J mismatch on sweep {idx}"
        assert torch.allclose(fp, fr, atol=1e-12, rtol=0.0), f"F mismatch on sweep {idx}"
        assert torch.equal(pap, par), f"pred_any mismatch on sweep {idx}"


# ---------------------------------------------------------------------------
# 2. Knee-Protected Asymmetric HMM-Bayes & Composed SAM2Long-v2 (`#582`)
# ---------------------------------------------------------------------------


def test_knee_protected_asymmetric_hmm_bayes_and_sam2long_v2() -> None:
    """Verify Knee protection (zero visible erosion above tau_vis=0.70) & asymmetric reappearance recovery."""
    # 1. Knee protection: marginal visible logits (p_mask=sigmoid(0.25)=0.562) are eroded by un-kneed
    #    Bayes at p_hmm=0.70 (0.70^0.5 * 0.562 = 0.470 < 0.50), but 100% preserved by Knee tau_vis=0.70!
    mask_logits = torch.full((1, 4, 1, 8, 8), 0.25, dtype=torch.float32)
    p_hmm = torch.tensor([[1.0, 0.70, 0.92, 0.35]], dtype=torch.float32)
    gated_knee = apply_knee_bayesian_occ_gating(
        mask_logits, p_hmm, gamma=0.50, tau_vis=0.70, thresh=0.5, from_logits=True
    )
    gated_unkneed = apply_bayesian_occ_gating(
        mask_logits, p_hmm, gamma=0.50, thresh=0.5, from_logits=True
    )
    assert gated_knee.dtype == torch.bool
    # Frames t=0,1,2 have p_hmm >= 0.70 -> 0% erosion!
    assert gated_knee[:, :3].all()
    # Un-kneed Bayes erodes t=1 (p_hmm=0.70) to all-False!
    assert not gated_unkneed[:, 1].any()
    # Frame t=3 has p_hmm=0.35 < 0.70 -> suppressed by (0.35/0.70)^0.5 * 0.562 = 0.397 < 0.50 -> False!
    assert not gated_knee[:, 3].any()

    # Continuity at knee boundary p_hmm = 0.699999 -> still passes (> 0.562 * 0.999999 > 0.50)
    p_near = torch.tensor([[1.0, 0.699999]], dtype=torch.float32)
    gated_near = apply_knee_bayesian_occ_gating(
        mask_logits[:, :2], p_near, gamma=0.75, tau_vis=0.70, thresh=0.5, from_logits=True
    )
    assert gated_near[:, 1].all()

    # 2. Asymmetric transition (stay_vis=0.85, stay_abs=0.72) recovers faster on reappearance than symmetric 0.85
    occ_logits = torch.tensor([[4.0, 2.0, -2.5, -2.5, -2.5, 1.4, 2.0, 2.5]], dtype=torch.float32)
    p_asym = hmm_smooth_occ_posterior(occ_logits, stay_vis=0.85, stay_abs=0.72, from_logits=True)
    p_sym85 = hmm_smooth_occ_posterior(occ_logits, stay_prob=0.85, from_logits=True)
    assert float(p_asym[0, 5]) > float(p_sym85[0, 5]), "Asymmetric stay_abs=0.72 must recover faster at reappearance!"
    assert float(p_asym[0, 0]) > 0.99, "t=0 pinned visible"

    # 3. SAM2Long-v2 tiny-mask protection (`min_area=64`) & blended `occ_2` return
    class _Pass2Model(nn.Module):
        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, *, return_occ: bool = True, return_aux: bool = False):
            B, T, _, H, W = frames.shape
            ml = torch.full((B, T, 1, H, W), 2.0, device=frames.device)
            ol = torch.full((B, T, 1), 3.0, device=frames.device)
            return {"mask_logits": ml, "occ_logits": ol}

    B, T, H, W = 2, 8, 64, 64
    frames = torch.zeros(B, T, 3, H, W)
    # Clip 0: tiny 4x4 mask (16 px < min_area=64) -> MUST NOT trigger Pass-2 re-anchor!
    # Clip 1: large 16x16 mask (256 px >= 64) with high fg_conf & occ >= 0.80 -> MUST trigger Pass-2!
    ml1 = torch.full((B, T, 1, H, W), -4.0)
    ml1[0, :, 0, 10:14, 10:14] = 3.0  # 16 px only
    ml1[1, :, 0, 10:26, 10:26] = 3.0  # 256 px >= 64
    ol1 = torch.full((B, T, 1), 2.5)  # sigmoid(2.5) = 0.924 >= 0.80
    ml1[1, 3:, 0, 10:26, 10:26] = -1.0
    ol1[1, 3:, 0] = -1.0

    s2l_l, s2l_o = _eval_sam2long_batch(
        _Pass2Model(), frames, ml1, ol1, contextlib.nullcontext, return_occ=True
    )
    assert torch.equal(s2l_l[0], ml1[0])
    assert torch.equal(s2l_o[0], ol1[0])
    # Clip 1 blended toward higher-path-score Pass-2 (s2 >> s1 -> w2 near 1.0 -> occ moves from -1.0 toward +3.0)
    assert float(s2l_l[1, 5, 0, 12, 12]) > float(ml1[1, 5, 0, 12, 12])
    assert float(s2l_o[1, 5, 0]) > 2.5 and float(s2l_o[1, 5, 0]) <= 3.0


# ---------------------------------------------------------------------------
# 3. Folded `compute_joint_empty_from_top_z` Exact Parity
# ---------------------------------------------------------------------------


def test_compute_joint_empty_from_top_z_exact_parity() -> None:
    """Verify folded `top_z` joint-empty loss matches standalone `_compute_joint_empty_loss` bit-for-bit."""
    torch.manual_seed(42)
    B, T, H, W = 3, 6, 32, 32
    logits = torch.randn(B, T, 1, H, W, requires_grad=True)
    occ_logits = torch.randn(B, T, 1, requires_grad=True)
    targets = torch.zeros(B, T, 1, H, W)
    targets[0, :3, 0, 4:14, 4:14] = 1.0
    targets[1, :, 0, 10:20, 10:20] = 1.0
    targets[2, 0, 0, 8:16, 8:16] = 1.0  # t=1..5 absent!
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[0, 4] = False

    gt_vis = targets[:, 1:, 0].amax(dim=(-2, -1)) >= 0.5
    emp_fw = valid[:, 1:].float() * (~gt_vis).float()
    fw_sum = emp_fw.sum().clamp_min(1.0)
    any_emp = (emp_fw.sum() > 0.5).float()

    l_ref = logits.detach().clone().requires_grad_(True)
    o_ref = occ_logits.detach().clone().requires_grad_(True)
    ref_val = _compute_joint_empty_loss(
        l_ref[:, 1:], o_ref[:, 1:, 0], None, emp_fw, fw_sum, any_emp, topk_pixels=128, margin=1.0
    )
    ref_val.backward()

    l_new = logits.detach().clone().requires_grad_(True)
    o_new = occ_logits.detach().clone().requires_grad_(True)
    top_z = l_new[:, 1:, 0].float().reshape(B * (T - 1), H * W).topk(k=128, dim=-1).values
    new_val = compute_joint_empty_from_top_z(
        top_z, None, o_new[:, 1:, 0], emp_fw, fw_sum, any_emp, margin=1.0
    )
    new_val.backward()

    assert torch.allclose(new_val, ref_val, atol=1e-6, rtol=0.0)
    assert torch.allclose(l_new.grad, l_ref.grad, atol=1e-6, rtol=0.0)
    assert torch.allclose(o_new.grad, o_ref.grad, atol=1e-6, rtol=0.0)

    loss_fn = VOSLoss(loss_version="v2", joint_empty_weight=0.20, empty_max_logit_weight=0.25)
    tot_loss, _ = loss_fn(logits, targets, occ_logits=occ_logits, valid_frame_mask=valid, return_metrics=False)
    assert torch.isfinite(tot_loss)
    tot_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert occ_logits.grad is not None and torch.isfinite(occ_logits.grad).all()


# ---------------------------------------------------------------------------
# 4. 3-Stage ProgRes & SelfCalibratingStepBudget (`#591` / `#595`)
# ---------------------------------------------------------------------------


def test_self_calibrating_step_budget_and_3stage_progres() -> None:
    """Verify 3-stage ProgRes parsing, monotonic Check-1/Check-2 budget locking, and non-flickering bounds."""
    stages_3 = parse_prog_res_stages("256:0.20,384:0.40,512:0.40", 0.0, 384, 512)
    assert len(stages_3) == 3
    assert stages_3[0][0] == 256 and math.isclose(stages_3[0][1], 0.20, abs_tol=1e-6)
    assert stages_3[1][0] == 384 and math.isclose(stages_3[1][1], 0.60, abs_tol=1e-6)
    assert stages_3[2][0] == 512 and math.isclose(stages_3[2][1], 1.00, abs_tol=1e-6)

    stages_2 = parse_prog_res_stages("", 0.35, 384, 512)
    assert stages_2 == [(384, 0.35), (512, 1.0)]

    cal = SelfCalibratingStepBudget(
        target_budget_s=598.0,
        stages=stages_3,
        fp8_cooldown_frac=0.10,
        check1_step=25,
        check2_offset_steps=15,
    )
    est_tot, ends = cal.update_check1(step=25, elapsed_wall_s=14.0, ms_s1=70.0)
    assert est_tot > 2500
    assert len(ends) == 3
    assert ends[0] < ends[1] < ends[2] == est_tot
    assert abs(ends[0] / est_tot - 0.20) < 0.02
    assert abs(ends[1] / est_tot - 0.60) < 0.02

    c2_step = ends[1] + 16
    elapsed_at_c2 = 340.0
    ms_final = 135.0
    locked_tot = cal.update_check2(step=c2_step, elapsed_wall_s=elapsed_at_c2, ms_final=ms_final)
    assert locked_tot > c2_step
    assert locked_tot > ends[1], "Check 2 must never shrink total_steps below completed stage-2 boundary!"
    # Projected final wall time must stay strictly <= 600.0s (cal uses target_budget_s=598.0 with 1.012 margin)
    rem_steps = locked_tot - c2_step
    proj_wall = elapsed_at_c2 + rem_steps * (ms_final / 1000.0) * 1.015
    assert proj_wall <= 600.0


def test_self_calibrating_step_budget_compile_jit_exclusion_and_swa_activation() -> None:
    """Verify `#612`: 100s s1 + 60s switch compile spikes never starve 30s/120s budget & SWA_85/90/95 activate!"""
    from second_opt.vos.ema_clip import ShardedPowerModelEMA, parse_swa_tail_fracs

    # Test BOTH 30s pre-flight gate (`target=28s`) and 120s Gen 6D screen (`target=118s`)
    for budget_s in (30.0, 120.0):
        stages = parse_prog_res_stages("", 0.40, 384, 512)
        cal = SelfCalibratingStepBudget(
            target_budget_s=budget_s - 2.0,
            stages=stages,
            fp8_cooldown_frac=0.10,
            check1_step=25,
            check2_offset_steps=15,
        )
        tiny_model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4))
        ema = ShardedPowerModelEMA(
            tiny_model,
            [0.025, 0.060, 0.105],
            update_every=4,
            sharding=None,
            shard_ema=False,
            swa_tail_fracs=parse_swa_tail_fracs("0.05,0.10,0.15"),
            swa_update_every=1,
        )

        # True steady-state step times from live 8x B300 Check 1 (`#611`)
        ms_384 = 109.3
        ms_512 = 180.7
        cold_s1_compile_ms = 101_200.0  # 101.2s cold Inductor compile on step 1!
        cold_s2_compile_ms = 59_100.0   # 59.1s cold Inductor compile on 384->512 switch!

        total_steps = 200 if budget_s <= 35.0 else 774
        cur_stage = 0
        pinned_ends: list[int] | None = None
        s2_start: int | None = None
        step = 1
        while step <= total_steps:
            progress = float(step - 1) / float(max(1, total_steps))
            while cur_stage < len(stages) - 1:
                if pinned_ends is not None:
                    if step > pinned_ends[cur_stage]:
                        cur_stage += 1
                    else:
                        break
                elif progress >= stages[cur_stage][1]:
                    cur_stage += 1
                else:
                    break
            hw = stages[cur_stage][0]
            if cur_stage == len(stages) - 1 and s2_start is None:
                s2_start = step

            if step == 1:
                step_ms = cold_s1_compile_ms
            elif s2_start is not None and step == s2_start:
                step_ms = cold_s2_compile_ms
            else:
                step_ms = ms_384 if hw == 384 else ms_512

            cal.record_step(step, hw, step_ms)
            ema.update(step, progress=progress)

            if not cal.check1_done and step == cal.check1_step:
                total_steps, pinned_ends = cal.update_check1(step=step)
            if cal.check1_done and not cal.check2_done and s2_start is not None and step == s2_start + cal.check2_offset_steps:
                total_steps = cal.update_check2(step=step)
                assert pinned_ends is not None
                pinned_ends[-1] = total_steps

            step += 1

        active_s, jit_s = cal.compute_active_and_jit()
        # 1. Compile JIT spikes (~160s) cleanly isolated from active compute!
        expected_jit_s = (cold_s1_compile_ms - ms_384 + cold_s2_compile_ms - ms_512) / 1000.0
        assert abs(jit_s - expected_jit_s) < 0.25, f"Expected jit_s~{expected_jit_s:.2f}, got {jit_s:.2f}"
        # 2. Active compute lands tightly within +-2% of target budget (`budget_s - 2.0`)!
        target_active = budget_s - 2.0
        assert abs(active_s - target_active) / target_active <= 0.025, (
            f"budget={budget_s}: active_s={active_s:.2f}s vs target={target_active:.2f}s (total_steps={total_steps})"
        )
        # 3. Expected step count is realistic (~185 for 30s, ~780 for 120s — NEVER collapsed to 42!)
        if budget_s == 120.0:
            assert 700 <= total_steps <= 860, f"Unexpected 120s step count: {total_steps}"
        else:
            assert 160 <= total_steps <= 210, f"Unexpected 30s step count: {total_steps}"
        # 4. ALL 3 Late-Tail SWA checkpoints activated cleanly!
        assert set(ema.active_swa_keys) == {"swa_85", "swa_90", "swa_95"}, (
            f"Missing SWA keys on budget={budget_s}s: {ema.active_swa_keys}"
        )
        for swa_k in ("swa_85", "swa_90", "swa_95"):
            assert swa_k in ema.eval_keys


# ---------------------------------------------------------------------------
# 5. AsyncVOSBatchPrefetcher (8-slot, 2-deep, 256/384/512 resize, tiny guard) & LPT
# ---------------------------------------------------------------------------


def test_async_prefetcher_8slot_progres_resize_and_lpt(tmp_path: Path) -> None:
    """Verify 8-slot prefetcher, prime(2), dynamic 256->384->512 resize, tiny-mask survival, and LPT balance."""
    manifest_path = _build_edge_case_val_manifest(tmp_path, num_clips=24, clip_len=6, height=128, width=128)
    ds = VOSMemmapDataset(manifest_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    loader = DistributedVOSLoader(ds, batch_size=4, rank=0, world_size=1, seed=7)
    with AsyncVOSBatchPrefetcher(
        loader,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        training=True,
        augment=True,
        n_slots=8,
        target_hw=64,
        tiny_zoom_in_prob=0.35,
    ) as pf:
        pf.prime(2)
        if device.type == "cuda":
            assert pf._prefetched is not None

        b64 = pf.next_batch()
        assert b64.frames.shape == (4, 6, 3, 64, 64)
        assert b64.target_masks.shape == (4, 6, 1, 64, 64)

        pf.set_target_size(96)
        shapes_seen = set()
        for _ in range(4):
            b = pf.next_batch()
            shapes_seen.add(tuple(b.frames.shape[-2:]))
        assert (96, 96) in shapes_seen

        pf.set_target_size(None)
        shapes_seen.clear()
        for _ in range(4):
            b = pf.next_batch()
            shapes_seen.add(tuple(b.frames.shape[-2:]))
        assert (128, 128) in shapes_seen

    # Tiny-object guard #1 (`#563`): a 2x2 mask at 512^2 MUST survive resize to 256^2 via max_pool2d OR!
    rgb_big = torch.zeros(1, 4, 512, 512, 3, dtype=torch.uint8, device=device)
    masks_big = torch.zeros(1, 4, 512, 512, dtype=torch.float32, device=device)
    masks_big[0, :, 101:103, 201:203] = 1.0  # 4 px object at odd coordinates
    valid_big = torch.ones(1, 4, dtype=torch.bool, device=device)
    _, masks_256, _, _ = gpu_vos_augment(
        rgb_big,
        masks_big,
        valid_big,
        None,
        training=True,
        hflip_prob=0.0,
        affine_prob=0.0,
        color_jitter_prob=0.0,
        temporal_reverse_prob=0.0,
        target_hw=256,
    )
    assert masks_256.shape[-2:] == (256, 256)
    for t in range(4):
        assert float(masks_256[0, t].sum().item()) >= 1.0, f"Tiny object vanished at frame {t}!"

    # LPT sharding balance
    costs = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 8.5, 6.5, 4.5, 2.5, 7.5, 5.5]
    shards = assign_indices_lpt(costs, world_size=4)
    assert sorted(i for s in shards for i in s) == list(range(len(costs)))
    totals = [sum(costs[i] for i in s) for s in shards]
    assert max(totals) - min(totals) <= 2.0


# ---------------------------------------------------------------------------
# 6. `run_vos_study.py`: `#591` clean_calib_cache_key, Self-Calib & 3-Stage ProgRes
# ---------------------------------------------------------------------------


def test_run_vos_study_clean_calib_cache_key_and_self_calib(tmp_path: Path) -> None:
    """Verify `#591` clean_calib_cache_key, self-calibration probe bypass, 3-stage ProgRes, and parser round-trip."""
    base = rvs.VOSRunSpec(
        run_name="r_base",
        phase="gen6d",
        model_preset="corrgdn2_3to1_v2_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.030,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        optimizer_kwargs={
            "refresh_freq": 15,
            "mlp_lr": 1.35e-3,
            "mlp_wd": 0.048,
            "aux_conv_lr": 1.0e-3,
            "aux_conv_wd": 0.033,
            "mup_gamma": 0.5,
            "sketch_seed": 42,
            "aux_corr_lr_scale": 1.5,
        },
    )
    same_timing = rvs.VOSRunSpec(
        **{
            **base.__dict__,
            "run_name": "r_scalar_sweep",
            "optimizer_kwargs": {
                "refresh_freq": 15,
                "mlp_lr": 2.1e-3,
                "mlp_wd": 0.025,
                "aux_conv_lr": 1.4e-3,
                "aux_conv_wd": 0.020,
                "mup_gamma": 0.65,
                "sketch_seed": 999,
                "aux_corr_lr_scale": 1.5,  # unchanged!
            },
            "swa_tail_fracs": "0.15,0.25",
            "hmm_bayes_stay_vis": 0.85,
            "hmm_bayes_stay_abs": 0.72,
            "hmm_bayes_tau_vis": 0.70,
            "val_cache": True,
        }
    )
    assert rvs._calib_cache_key(base, 8) == rvs._calib_cache_key(same_timing, 8)

    # Structural / timing flags MUST remain distinct (`#591` Item 2: keep `aux_corr_lr_scale` & `ema_update_every`!)
    diff_corr = rvs.VOSRunSpec(
        **{
            **base.__dict__,
            "optimizer_kwargs": {**base.optimizer_kwargs, "aux_corr_lr_scale": 1.0},
        }
    )
    diff_ema_upd = rvs.VOSRunSpec(**{**base.__dict__, "ema_update_every": 4})
    diff_sema = rvs.VOSRunSpec(**{**base.__dict__, "sharded_ema": True})
    diff_fz = rvs.VOSRunSpec(**{**base.__dict__, "fused_zclip": False})
    diff_floss = rvs.VOSRunSpec(**{**base.__dict__, "fused_vos_loss": True})
    k_base = rvs._calib_cache_key(base, 8)
    for tag, sp in [
        ("aux_corr_lr_scale", diff_corr),
        ("ema_update_every", diff_ema_upd),
        ("sharded_ema", diff_sema),
        ("fused_zclip", diff_fz),
        ("fused_vos_loss", diff_floss),
    ]:
        assert rvs._calib_cache_key(sp, 8) != k_base, f"{tag} must remain in _calib_cache_key!"

    # Self-calibrating budget bypasses external calibration probe & parses cleanly in train_vos!
    spec_sc = rvs.VOSRunSpec(
        **{
            **base.__dict__,
            "prog_res_stages": "256:0.20,384:0.40,512:0.40",
            "self_calibrate_budget": 600.0,
            "swa_tail_fracs": "0.10,0.20",
            "sharded_ema": True,
            "fused_zclip": True,
            "fused_vos_loss": False,
            "val_cache": True,
            "hmm_bayes_stay_vis": 0.85,
            "hmm_bayes_stay_abs": 0.72,
            "hmm_bayes_tau_vis": 0.70,
            "prefetch_slots": 8,
            "val_batch_size": 16,
            "bucket_cap_mb": 128,
        }
    )
    runner = rvs.VOSStudyRunner(
        output_dir=tmp_path / "out",
        pinned={"train_manifest": "t.json", "train_manifest_sha256": "a", "val_manifest": "v.json", "val_manifest_sha256": "b"},
        nproc=8,
        master_port=29540,
        resume=False,
        dry_run=True,
        filter_pat=None,
        safety_margin=1.015,
        torchrun_bin=Path("torchrun"),
    )
    steps_sc, info_sc = runner.ensure_calibrated_steps(spec_sc)
    assert info_sc["source"] == "self_calibrate"
    assert steps_sc >= 2000  # realistic ~3871 initial steps for 600s -> realistic ~310 warmup_steps!

    # 3-stage ProgRes external calibration (when self_calibrate_budget == 0.0)
    spec_3s = rvs.VOSRunSpec(**{**spec_sc.__dict__, "self_calibrate_budget": 0.0})
    steps_3s, info_3s = runner.ensure_calibrated_steps(spec_3s)
    assert info_3s["source"] == "dry_run_estimate"
    assert set(info_3s["stage_timings"].keys()) == {"hw_256_ms", "hw_384_ms", "hw_512_ms"}
    assert steps_3s > 4000

    # Exact 1:1 round-trip through `train_vos.build_vos_arg_parser()`!
    cmd = rvs.build_torchrun_command(
        spec_sc,
        output_dir=tmp_path / "out",
        train_manifest="t.json",
        val_manifest="v.json",
    )
    parser = build_vos_arg_parser()
    parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
    assert parsed.model_preset == "corrgdn2_3to1_v2_2048_l8"
    assert parsed.prog_res_stages == "256:0.20,384:0.40,512:0.40"
    assert math.isclose(parsed.self_calibrate_budget, 600.0)
    assert parsed.swa_tail_fracs == "0.10,0.20"
    assert parsed.sharded_ema is True
    assert parsed.fused_zclip is True
    assert parsed.fused_vos_loss is False
    assert parsed.val_cache is True
    assert math.isclose(parsed.hmm_bayes_stay_vis, 0.85)
    assert math.isclose(parsed.hmm_bayes_stay_abs, 0.72)
    assert math.isclose(parsed.hmm_bayes_tau_vis, 0.70)
    assert parsed.prefetch_slots == 8
    assert parsed.val_batch_size == 16
    assert parsed.bucket_cap_mb == 128

    # Verify Gen 6E `--eval-sam2long-best-only` round-trip & calib-key invariance
    spec_s2l_bo = rvs.VOSRunSpec(
        **{**spec_sc.__dict__, "eval_sam2long": True, "eval_sam2long_best_only": True}
    )
    assert rvs._calib_cache_key(spec_s2l_bo, 8) == rvs._calib_cache_key(spec_sc, 8)
    cmd_bo = rvs.build_torchrun_command(
        spec_s2l_bo, output_dir=tmp_path / "out", train_manifest="t.json", val_manifest="v.json"
    )
    parsed_bo = parser.parse_args(cmd_bo[cmd_bo.index("second_opt.vos.train_vos") + 1 :])
    assert parsed_bo.eval_sam2long is True
    assert parsed_bo.eval_sam2long_best_only is True

    # Verify updated `#670` / Gen 9 `#808` `_res_prior_ratio` values
    assert math.isclose(SelfCalibratingStepBudget._res_prior_ratio(256, 384), 1.16)
    assert math.isclose(SelfCalibratingStepBudget._res_prior_ratio(384, 512), 1.58)
    assert math.isclose(SelfCalibratingStepBudget._res_prior_ratio(256, 512), 1.84)
    assert math.isclose(SelfCalibratingStepBudget._res_prior_ratio(512, 640), 1.44)


def test_v6_natocc_balanced_weights_exact_kkt_and_loader(tmp_path: Path) -> None:
    """Verify `#627` `v6_natocc_balanced` exact KKT weights (sum==1.0, upgraded 6 capped at 48.4%, small hard 6.5x)."""
    from second_opt.vos.data import compute_v6_natocc_balanced_weights
    from second_opt.vos.train_vos import resolve_dataset_sampling_weights

    # Exact `train_manifest_v6_natocc.json` clip counts
    v6_counts = {
        "sav": 25074, "vidor": 8031, "lvvis": 7874, "mosev2": 6505, "bdd100k_mot": 4562,
        "trackingnet": 4002, "burst": 2065, "uco3d": 1490, "openvid_hd": 1423, "trackingnet_b2": 997,
        "pvsg": 945, "xsvid_v2": 911, "objectron": 693, "lvos_v2": 572, "personpath22": 375,
        "uavdt": 316, "synth_prototype_100": 262, "dancetrack": 260, "davis2017": 257,
        "smartspaces": 247, "droid": 236, "physicalai_manip": 162, "bop_industrial": 150,
        "argoverse_hd": 122, "sportsmot": 104, "youtube_ugc_4k": 95, "ua_detrac": 76,
        "imageomics_4k_drones": 52, "photoreal_tabletop_24": 36, "aot": 21, "fred": 18,
        "photoreal_flight_24": 18, "animaltrack": 17, "nps_drones": 9, "songdo_traffic": 8,
    }
    w = compute_v6_natocc_balanced_weights(v6_counts)
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    # Upgraded 6 pools capped cleanly at 48.40% combined
    upgraded_6 = ("sav", "mosev2", "lvvis", "burst", "davis2017", "pvsg")
    assert math.isclose(w["sav"], 0.28, abs_tol=1e-6)
    assert math.isclose(w["mosev2"], 0.080, abs_tol=1e-6)
    assert math.isclose(w["lvvis"], 0.078, abs_tol=1e-6)
    assert math.isclose(w["burst"], 0.028, abs_tol=1e-6)
    assert math.isclose(w["davis2017"], 0.006, abs_tol=1e-6)
    assert math.isclose(w["pvsg"], 0.012, abs_tol=1e-6)
    assert math.isclose(sum(w[k] for k in upgraded_6), 0.484, abs_tol=1e-6)
    # Non-upgraded domains retain ~51.60% (lvos_v2=2.86%, small hard domains at 6.5x repeat cap!)
    assert math.isclose(w["lvos_v2"], 0.0286, abs_tol=5e-4)
    assert math.isclose(w["aot"], 6.5 * 21 / 100_000.0, abs_tol=1e-6)
    assert math.isclose(w["fred"], 6.5 * 18 / 100_000.0, abs_tol=1e-6)
    assert math.isclose(w["animaltrack"], 6.5 * 17 / 100_000.0, abs_tol=1e-6)
    assert resolve_dataset_sampling_weights("v6_natocc_balanced", v6_counts) == w
    assert resolve_dataset_sampling_weights("v6_natocc_balanced", None) == "v6_natocc_balanced"

    # Also verify DistributedVOSLoader accepts string "v6_natocc_balanced" cleanly
    manifest_path = _build_edge_case_val_manifest(tmp_path, num_clips=12, clip_len=6, height=64, width=64)
    ds = VOSMemmapDataset(manifest_path)
    loader = DistributedVOSLoader(ds, batch_size=4, rank=0, world_size=1, dataset_sampling_weights="v6_natocc_balanced")
    assert loader._probs is not None and math.isclose(float(loader._probs.sum()), 1.0, abs_tol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for E2E sam2long-best-only + AsymKV fp8_min_m test")
def test_eval_sam2long_best_only_and_asymkv_fp8_min_m_e2e_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--eval-sam2long-best-only` skips non-best shadows & matches full SAM2Long bit-exactly, plus AsymKV fp8_min_m=2048."""
    import second_opt.vos.train_vos as tv

    orig_s2l = tv._eval_sam2long_batch
    call_counter = {"n": 0}

    def _counted_s2l(*args: Any, **kwargs: Any) -> Any:
        call_counter["n"] += 1
        return orig_s2l(*args, **kwargs)

    monkeypatch.setattr(tv, "_eval_sam2long_batch", _counted_s2l)
    parser = build_vos_arg_parser()
    base_argv = [
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--model-preset", "corrgdn2_3to1_asym_gn_2048_l8",
        "--model-kwargs", json.dumps({
            "d_model": 64, "n_layers": 4, "d_ff": 128, "head_dim": 32,
            "layer_pattern": ["H", "G", "G", "A"], "kernel_groups": 8,
            "dec_dim": 32, "stem_c2": 16, "stem_c4": 32,
            "corr_feat_dim": 32, "corr_out_dim": 32, "corr_mid_dim": 32, "corr_mid_out_dim": 32,
            "min_matrix_dim": 32, "is_debug": True,
        }),
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--micro-batch-size", "2",
        "--steps", "4",
        "--warmup-steps", "1",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.025,0.060,0.105",
        "--swa-tail-fracs", "0.25,0.50",
        "--eval-hmm-bayes",
        "--eval-sam2long",
        "--fp8-linear",
        "--fp8-recipe", "mxfp8",
        "--no-compile",
        "--seed", "17",
        "--output-dir", str(tmp_path),
    ]

    # 1. Full SAM2Long across Raw + 3 EDM2 + 2 SWA = 6 shadows
    # Enable deterministic CUDA backward (e.g. bilinear upsample & cuDNN SDPA atomicAdd)
    # so both seed=17 training runs land on bit-identical weights before comparing evals.
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

        call_counter["n"] = 0
        args_full = parser.parse_args(base_argv + ["--run-name", "s2l_full", "--no-eval-sam2long-best-only"])
        tv.train_vos(args_full)
        calls_full = call_counter["n"]
        sum_full = json.loads((tmp_path / "s2l_full" / "summary.json").read_text())

        # 2. Best-only SAM2Long: Raw + #1 BestEMA/SWA = 2 shadows only (3x fewer calls!)
        call_counter["n"] = 0
        args_bo = parser.parse_args(base_argv + ["--run-name", "s2l_best_only", "--eval-sam2long-best-only"])
        tv.train_vos(args_bo)
        calls_bo = call_counter["n"]
        sum_bo = json.loads((tmp_path / "s2l_best_only" / "summary.json").read_text())
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.backends.cudnn.deterministic = prev_cudnn_det

    assert calls_full > 0 and calls_bo > 0
    assert calls_bo < calls_full and calls_full == calls_bo * 3, f"Expected 3x fewer S2L calls: full={calls_full}, bo={calls_bo}"
    # Verify bit-exact identical headlines on Raw and BestEMA/SWA!
    for k in (
        "final_val_jf",
        "final_ema_val_jf",
        "final_val_sam2long_jf",
        "final_val_sam2long_hmm_bayes_jf",
        "final_ema_sam2long_jf",
        "final_ema_sam2long_hmm_bayes_jf",
    ):
        assert k in sum_bo["results"], f"Missing {k} in best-only summary!"
        assert abs(float(sum_bo["results"][k]) - float(sum_full["results"][k])) <= 1e-12, (
            f"Mismatch on {k}: bo={sum_bo['results'][k]} vs full={sum_full['results'][k]}"
        )
    # Verify AsymKV auto-clamped fp8_min_m from 4096 -> 2048 (`#621` Cause 3)!
    assert sum_bo["fp8_linear"]["min_m"] == 2048
    assert sum_bo["results"]["final_val_wall_s"] >= 0.0
    assert sum_bo["results"]["active_train_wall_s"] >= 0.0
