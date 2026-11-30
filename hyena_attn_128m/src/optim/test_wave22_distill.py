"""Wave-22 CPU unit and E2E tests.

Features under test:
* leak-free multi-dataset ``best.ckpt`` selection proxy (``src.optim.selection_proxy`` + ``eval.select_metric``)
* H-flip TTA self-KD target (``self_kd.tta_hflip``)
* persistent in-run EMA-teacher mask-logit consistency (``consistency.*``), optionally with an H-flip TTA target
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import yaml

from src.losses.consistency import (
    EMATeacherRefresher,
    TemporalConsistencyLoss,
    build_sample_mask,
    consistency_ramp,
    hflip_last_dim,
    parse_consistency_teacher,
)
from src.optim.ema import build_multi_ema_from_config
from src.optim.selection_proxy import (
    DEFAULT_EVAL_MANIFESTS,
    DEFAULT_FULL_MANIFEST,
    DEFAULT_TRAIN_MANIFESTS,
    _allocate_proportional,
    _allocate_uniform,
    build_selection_proxy_manifest,
    combine_selection_scores,
    resolve_selection_weights,
    spearman_rank_correlation,
    verify_selection_proxy_disjoint,
)
from src.train_distill import (
    _call_teacher_hflip_unflipped,
    _extract_teacher_logits,
    _reconstruct_clean_prompt_masks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _al_video(uid: str, src_ds: str, src_vid: str, n_frames: int = 16, dataset: str = "autolabel_v2") -> Dict[str, Any]:
    return {
        "uid": f"{dataset}/{uid}",
        "dataset": dataset,
        "video_id": uid,
        "split": "val",
        "source_dataset": src_ds,
        "source_video": src_vid,
        "num_frames": n_frames,
        "num_objects": 2,
    }


def _make_tiny_vos_dataset(root: Path, n_videos: int = 2, n_frames: int = 6, hw=(64, 96), tag: str = "w22") -> Path:
    h, w = hw
    videos = []
    for vi in range(n_videos):
        uid = f"vid_{tag}_{vi}"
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
            frames_meta.append({"image_rel": img_rel, "mask_rel": msk_rel, "frame_idx": fi, "present_objects": present})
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
    man = root / f"manifest_{tag}.json"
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


# ----------------------------------------------------------------------------------------------
# 1. Defaults
# ----------------------------------------------------------------------------------------------
def test_wave22_base_config_defaults_off() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert cfg["eval"]["select_metric"] == "davis"
    assert cfg["eval"]["select_proxy_manifest"] is None
    assert cfg["self_kd"]["tta_hflip"] is False
    assert cfg["consistency"]["weight"] == 0.0
    assert cfg["consistency"]["teacher"] == "ema:power_s02"
    assert "power_s02" in [v["name"] for v in cfg["ema"]["variants"]]
    assert cfg["consistency"]["hflip"] is False
    assert cfg["consistency"]["datasets"] == []
    assert resolve_selection_weights("davis", cfg["eval"]["select_mix_weights"]) == {"davis17": 1.0}
    assert resolve_selection_weights("proxy") == {"proxy": 1.0}
    mix = resolve_selection_weights("mix", {"davis17": 1.0, "proxy": 3.0})
    assert mix == pytest.approx({"davis17": 0.25, "proxy": 0.75})
    with pytest.raises(ValueError):
        resolve_selection_weights("bogus")
    with pytest.raises(ValueError):
        resolve_selection_weights("mix", {"davis17": -1.0, "proxy": 1.0})
    with pytest.raises(ValueError):
        resolve_selection_weights("mix", {"davis17": 0.0, "proxy": 0.0})


# ----------------------------------------------------------------------------------------------
# 2. Selection proxy builder
# ----------------------------------------------------------------------------------------------
def _synthetic_proxy_setup(tmp_path: Path) -> Dict[str, Path]:
    videos: List[Dict[str, Any]] = []
    # hard sources: mosev2 (6 clips / 6 src), burst (3), bdd100k_mot (20)
    for i in range(6):
        videos.append(_al_video(f"mose_{i}", "mosev2", f"m{i}"))
    for i in range(3):
        videos.append(_al_video(f"burst_{i}", "burst", f"b{i}"))
    for i in range(20):
        videos.append(_al_video(f"bdd_{i}", "bdd100k_mot", f"d{i}"))
    # general: sav (30), vidor (10), droid (2)
    for i in range(30):
        videos.append(_al_video(f"sav_{i}", "sav", f"s{i}"))
    for i in range(10):
        videos.append(_al_video(f"vidor_{i}", "vidor", f"v{i}"))
    for i in range(2):
        videos.append(_al_video(f"droid_{i}", "droid", f"r{i}"))
    # duplicate source video window (must be deduped) + short clip + other dataset
    videos.append(_al_video("sav_0_dupwin", "sav", "s0"))
    videos.append(_al_video("short_0", "sav", "short_src", n_frames=4))
    videos.append(_al_video("al4k_0", "sav", "al4k_src", dataset="autolabel_4k"))
    full = _write_json(tmp_path / "full.json", {"schema_version": "x", "split": "val", "videos": videos})
    # eval manifest: exact uid overlap on sav_1 + source-video overlap on sav_2 (different uid)
    ev = _write_json(
        tmp_path / "eval.json",
        {"videos": [_al_video("sav_1", "sav", "s1"), _al_video("eval_other", "sav", "s2"),
                    {"uid": "davis17/bike", "dataset": "davis17", "video_id": "bike"}]},
    )
    # train manifest: source overlap on vidor v0
    tr = _write_json(tmp_path / "train.json", {"videos": [_al_video("train_x", "vidor", "v0", dataset="autolabel_v2")]})
    return {"full": full, "eval": ev, "train": tr}


def test_selection_proxy_builder_disjoint_deterministic_and_stratified(tmp_path: Path) -> None:
    p = _synthetic_proxy_setup(tmp_path)
    kw = dict(n_hard=9, n_general=12, hard_sources=("mosev2", "burst", "bdd100k_mot"), seed=7)
    m1 = build_selection_proxy_manifest(p["full"], [p["eval"]], [p["train"]], **kw)
    m2 = build_selection_proxy_manifest(p["full"], [p["eval"]], [p["train"]], **kw)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True), "builder must be deterministic"
    uids = {v["uid"] for v in m1["videos"]}
    assert len(m1["videos"]) == 21 and m1["num_videos"] == 21
    # leakage exclusions
    for bad in ("autolabel_v2/sav_1", "autolabel_v2/eval_other", "autolabel_v2/vidor_0",
                "autolabel_v2/short_0", "autolabel_4k/al4k_0"):
        assert bad not in uids
    srcs = [(v["source_dataset"], v["source_video"]) for v in m1["videos"]]
    assert len(set(srcs)) == len(srcs), "at most one clip per source video"
    b = m1["select_proxy_build"]
    assert b["dropped"]["eval_uid"] == 1  # sav_1 (eval_other differs by uid -> caught as source-video overlap)
    assert b["dropped"]["eval_source_video"] == 1
    assert b["dropped"]["train_overlap"] == 1
    assert b["dropped"]["too_short"] == 1 and b["dropped"]["dataset_filter"] == 1
    assert b["dropped"]["dup_source_video"] == 1
    sc = b["source_counts"]
    # hard bucket is uniform water-filling: 3 each across mosev2 / burst / bdd100k_mot
    assert sc["hard:mosev2"] == 3 and sc["hard:burst"] == 3 and sc["hard:bdd100k_mot"] == 3
    # general bucket is proportional (sav dominates, droid tiny)
    assert sc["general:sav"] > sc["general:vidor"] >= sc.get("general:droid", 0)
    assert sum(v for k, v in sc.items() if k.startswith("general:")) == 12
    assert {v["select_proxy_bucket"] for v in m1["videos"]} == {"hard", "general"}
    rep = verify_selection_proxy_disjoint(m1, [p["eval"]], [p["train"]])
    assert rep["ok"] and rep["eval_uid"] == 0 and rep["train_source"] == 0
    # different seed -> different (but still valid) sample
    m3 = build_selection_proxy_manifest(p["full"], [p["eval"]], [p["train"]], **{**kw, "seed": 8})
    assert {v["uid"] for v in m3["videos"]} != uids
    # injected leakage must raise
    leaky = copy.deepcopy(m1)
    leaky["videos"].append(_al_video("sav_1", "sav", "s1"))
    with pytest.raises(ValueError, match="leakage"):
        verify_selection_proxy_disjoint(leaky, [p["eval"]], [p["train"]])
    leaky2 = copy.deepcopy(m1)
    leaky2["videos"].append(_al_video("fresh_uid", "vidor", "v0"))
    with pytest.raises(ValueError, match="train_source"):
        verify_selection_proxy_disjoint(leaky2, [p["eval"]], [p["train"]])
    # insufficient pool
    with pytest.raises(ValueError, match="Insufficient"):
        build_selection_proxy_manifest(p["full"], [p["eval"]], [p["train"]], n_hard=100, n_general=1,
                                       hard_sources=("mosev2",), seed=1)


def test_allocation_helpers_exact() -> None:
    assert _allocate_uniform({"a": 1, "b": 5, "c": 5}, 7) == {"a": 1, "b": 3, "c": 3}
    assert _allocate_uniform({"a": 1}, 5) == {"a": 1}
    al = _allocate_proportional({"big": 90, "mid": 9, "tiny": 1}, 10, min_per_source=0)
    assert sum(al.values()) == 10 and al["big"] == 9 and al["mid"] == 1 and al["tiny"] == 0
    al1 = _allocate_proportional({"big": 90, "mid": 9, "tiny": 1}, 10, min_per_source=1)
    assert sum(al1.values()) == 10 and al1["tiny"] == 1 and al1["mid"] >= 1
    al2 = _allocate_proportional({"a": 2, "b": 2}, 10, min_per_source=0)
    assert al2 == {"a": 2, "b": 2}


@pytest.mark.skipif(
    not (Path(DEFAULT_FULL_MANIFEST).is_file() and all(Path(m).is_file() for m in DEFAULT_EVAL_MANIFESTS)),
    reason="real AL-v2 / eval manifests unavailable on this host",
)
def test_real_selection_proxy_manifest_is_train_free_and_eval_free() -> None:
    man = build_selection_proxy_manifest()
    rep = verify_selection_proxy_disjoint(man)
    assert rep["ok"] and rep["num_videos"] == 64
    assert rep["eval_uid"] == rep["eval_source"] == rep["train_uid"] == rep["train_source"] == 0
    b = man["select_proxy_build"]
    assert b["pool_size"] >= 500 and b["pool_hard"] >= 32
    hard_srcs = {k.split(":", 1)[1] for k in b["source_counts"] if k.startswith("hard:")}
    assert {"mosev2", "burst", "lvos_v2"} <= hard_srcs
    # bit-exact determinism across calls
    h1 = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    h2 = hashlib.sha256(json.dumps(build_selection_proxy_manifest(), sort_keys=True).encode()).hexdigest()
    assert h1 == h2


def test_combine_selection_scores_and_spearman() -> None:
    davis = {"raw": {"JF_mean": 0.70}, "swa_75": {"JF_mean": 0.72}, "power_s015": {"JF_mean": 0.71}}
    proxy = {"raw": {"JF_mean": 0.668}, "swa_75": {"JF_mean": 0.60}, "power_s015": {"JF_mean": 0.665}}
    # legacy davis-only: identical to argmax DAVIS
    r_d = combine_selection_scores({"davis17": davis}, {"davis17": 1.0})
    assert r_d["best_variant"] == "swa_75" and r_d["best_score"] == pytest.approx(0.72)
    # proxy-only picks the proxy argmax
    r_p = combine_selection_scores({"davis17": davis, "proxy": proxy}, {"proxy": 1.0})
    assert r_p["best_variant"] == "raw" and r_p["best_score"] == pytest.approx(0.668)
    # mix 0.25/0.75
    r_m = combine_selection_scores({"davis17": davis, "proxy": proxy}, {"davis17": 0.25, "proxy": 0.75})
    assert r_m["scores"]["power_s015"] == pytest.approx(0.25 * 0.71 + 0.75 * 0.665)
    assert r_m["scores"]["raw"] == pytest.approx(0.25 * 0.70 + 0.75 * 0.668)
    assert r_m["best_variant"] == "power_s015"
    assert r_m["per_manifest_best"] == pytest.approx({"davis17": 0.71, "proxy": 0.665})
    # variants missing from a weighted manifest are ineligible
    r_x = combine_selection_scores({"davis17": davis, "proxy": {"raw": {"JF_mean": 0.1}}}, {"davis17": 0.5, "proxy": 0.5})
    assert list(r_x["scores"]) == ["raw"]
    # deterministic tie-break by variant_order
    tie = {"a": {"JF_mean": 0.5}, "b": {"JF_mean": 0.5}}
    assert combine_selection_scores({"proxy": tie}, {"proxy": 1}, variant_order=["b", "a"])["best_variant"] == "b"
    # NaN treated as -1
    nan_v = {"a": {"JF_mean": float("nan")}, "b": {"JF_mean": 0.1}}
    assert combine_selection_scores({"proxy": nan_v}, {"proxy": 1})["best_variant"] == "b"
    with pytest.raises(KeyError):
        combine_selection_scores({"davis17": davis}, {"proxy": 1.0})
    assert spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_rank_correlation([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)
    assert spearman_rank_correlation([1, 1, 1], [1, 2, 3]) == 0.0
    from src.optim.selection_proxy import correlate_proxy_with_5ds

    spec = [
        {"name": "a", "proxy_jf": 0.60, "five_ds": 0.70, "davis17": 0.74},
        {"name": "b", "proxy_jf": 0.62, "five_ds": 0.72, "davis17": 0.73},
        {"name": "c", "proxy_jf": 0.64, "five_ds": 0.73, "davis17": 0.72},
    ]
    cr = correlate_proxy_with_5ds(spec)
    assert cr["spearman_proxy_vs_5ds"] == pytest.approx(1.0)
    assert cr["spearman_davis_vs_5ds"] == pytest.approx(-1.0)
    assert cr["top1_proxy"] == cr["top1_5ds"] == "c" and cr["top1_davis"] == "a"
    with pytest.raises(ValueError):
        correlate_proxy_with_5ds(spec[:2])


# ----------------------------------------------------------------------------------------------
# 3. Consistency loss
# ----------------------------------------------------------------------------------------------
def _cons_inputs(seed: int = 0, b: int = 2, t: int = 4, k: int = 3, h: int = 8, w: int = 10):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(b, t, k, h, w, generator=g)
    tl = torch.randn(b, t, k, h, w, generator=g) * 3.0
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 0, 1] = True
    has_prompt[0, 2, 2] = True  # mid-video entry for object 2 in sample 0
    valid = torch.ones(b, k, dtype=torch.bool)
    valid[1, 2] = False  # sample 1 slot 2 invalid (never prompted)
    masks = torch.zeros(b, t, h, w, dtype=torch.long)
    masks[:, :, :2, :2] = 255  # void corner
    return s, tl, has_prompt, valid, masks


def test_consistency_loss_zero_floor_and_leak_free_gradients() -> None:
    s, tl, hp, vo, masks = _cons_inputs()
    loss_fn = TemporalConsistencyLoss(temperature=1.0, binary_weight=1.0, multiclass_weight=0.5, conf_power=1.0)
    # zero floor: student == teacher -> exact ~0 loss
    r0 = loss_fn(tl.clone(), tl, hp, vo, masks)
    assert abs(float(r0["loss_consistency"])) < 1e-5
    # gradient isolation
    s_req = s.clone().requires_grad_(True)
    r = loss_fn(s_req, tl, hp, vo, masks)
    assert float(r["loss_consistency"].detach()) > 0.0 and torch.isfinite(r["loss_consistency"].detach())
    r["loss_consistency"].backward()
    gr = s_req.grad
    assert gr is not None
    # t=0 prompt frame: zero grad on ALL objects (no object supervised yet at t=0)
    assert float(gr[:, 0].abs().max()) == 0.0
    # sample 0 object 2: before (t=1) and on (t=2) its prompt frame -> zero grad; after (t=3) -> nonzero
    assert float(gr[0, 1, 2].abs().max()) == 0.0
    assert float(gr[0, 2, 2].abs().max()) == 0.0
    assert float(gr[0, 3, 2].abs().max()) > 0.0
    # invalid object slot: zero grad everywhere
    assert float(gr[1, :, 2].abs().max()) == 0.0
    # void-255 pixels: zero grad
    assert float(gr[:, :, :, :2, :2].abs().max()) == 0.0
    # sample mask: only sample 1 active -> zero grad for sample 0
    s2 = s.clone().requires_grad_(True)
    r2 = loss_fn(s2, tl, hp, vo, masks, sample_mask=torch.tensor([False, True]))
    r2["loss_consistency"].backward()
    assert float(s2.grad[0].abs().max()) == 0.0 and float(s2.grad[1].abs().max()) > 0.0
    # all samples masked -> exact 0 and zero grad
    s3 = s.clone().requires_grad_(True)
    r3 = loss_fn(s3, tl, hp, vo, masks, sample_mask=torch.tensor([False, False]))
    assert float(r3["loss_consistency"].detach()) == 0.0
    r3["loss_consistency"].backward()
    assert s3.grad is None or float(s3.grad.abs().max()) == 0.0


def test_carbon1_consistency_padding_invariance_and_raw_temp_confidence() -> None:
    """Regression test for CARBON-1a (k_act padding invariance) & CARBON-1b (unscaled tau=1.0 conf_mc)."""
    torch.manual_seed(0)
    b, t, h, w = 2, 4, 12, 16
    loss_fn = TemporalConsistencyLoss(
        temperature=1.0, binary_weight=1.0, multiclass_weight=0.5, conf_thresh=0.0, conf_power=1.0
    )
    s_k1 = torch.randn(b, t, 1, h, w, requires_grad=True)
    t_k1 = torch.zeros(b, t, 1, h, w)
    t_k1[:, :, :, :, w // 2 :] = 0.8
    hp_k1 = torch.zeros(b, t, 1, dtype=torch.bool)
    hp_k1[:, 0, 0] = True
    vo_k1 = torch.ones(b, 1, dtype=torch.bool)

    s_k3 = torch.cat([s_k1.detach(), torch.randn(b, t, 2, h, w) * 5.0], dim=2).requires_grad_(True)
    t_k3 = torch.cat([t_k1, torch.randn(b, t, 2, h, w) * 5.0], dim=2)
    hp_k3 = torch.cat([hp_k1, torch.zeros(b, t, 2, dtype=torch.bool)], dim=2)
    vo_k3 = torch.tensor([[True, False, False], [True, False, False]], dtype=torch.bool)

    r1 = loss_fn(s_k1, t_k1, hp_k1, valid_objects=vo_k1)
    r3 = loss_fn(s_k3, t_k3, hp_k3, valid_objects=vo_k3)
    r1["loss_consistency"].backward()
    r3["loss_consistency"].backward()
    assert abs(float(r1["consistency_mc"]) - float(r3["consistency_mc"])) < 1e-6
    assert abs(float(r1["loss_consistency"].detach()) - float(r3["loss_consistency"].detach())) < 1e-6
    assert float((s_k1.grad - s_k3.grad[:, :, :1]).abs().max()) < 1e-6
    assert float(s_k3.grad[:, :, 1:].abs().max()) == 0.0

    # 50/50 maximally uncertain teacher (logit=0.0) on single active object in K=3 -> exact 0 weight
    t_zero = torch.zeros(1, 3, 3, h, w)
    s_probe = torch.full((1, 3, 3, h, w), 2.0)
    hp_n = torch.zeros(1, 3, 3, dtype=torch.bool)
    hp_n[0, 0, 0] = True
    rn = loss_fn(s_probe, t_zero, hp_n, valid_objects=torch.tensor([[True, False, False]]))
    assert float(rn["consistency_bin"]) == 0.0
    assert float(rn["consistency_mc"]) == 0.0

    # CARBON-1b: tau=2.0 with conf_thresh=0.75 on logit=+1.5 (raw prob 0.818 >= 0.75, tau=2 prob 0.679 < 0.75)
    loss_tau2 = TemporalConsistencyLoss(
        temperature=2.0, binary_weight=1.0, multiclass_weight=0.5, conf_thresh=0.75, conf_power=1.0
    )
    loss_tau2_nogate = TemporalConsistencyLoss(
        temperature=2.0, binary_weight=1.0, multiclass_weight=0.5, conf_thresh=0.0, conf_power=1.0
    )
    t_conf = torch.full((1, 3, 1, h, w), 1.5)
    s_conf = torch.zeros(1, 3, 1, h, w)
    hp_1 = torch.zeros(1, 3, 1, dtype=torch.bool)
    hp_1[0, 0, 0] = True
    vo_1 = torch.ones(1, 1, dtype=torch.bool)
    rt = loss_tau2(s_conf, t_conf, hp_1, valid_objects=vo_1)
    rt_ng = loss_tau2_nogate(s_conf, t_conf, hp_1, valid_objects=vo_1)
    assert float(rt["consistency_bin"]) > 0.20
    assert float(rt["consistency_mc"]) > 0.20
    assert float(rt["consistency_mc"]) == pytest.approx(float(rt_ng["consistency_mc"]), rel=1e-6, abs=1e-7)
    # Same check with H-flip second view at tau=2.0
    rt_hf = loss_tau2(s_conf, t_conf, hp_1, valid_objects=vo_1, teacher_flip_unflipped_logits=t_conf.clone())
    assert float(rt_hf["consistency_mc"]) == pytest.approx(float(rt["consistency_mc"]), rel=1e-6, abs=1e-7)


def test_carbon5_clean_teacher_prompt_reconstruction() -> None:
    """Regression test for CARBON-5 part 2: zero-IPC clean GT prompt reconstruction is disjoint & void-free."""
    b, t, k, h, w = 2, 3, 3, 16, 16
    masks = torch.zeros((b, t, h, w), dtype=torch.long)
    masks[:, :, :2, :] = 255  # void border
    masks[:, :, 2:10, 2:8] = 1
    masks[:, :, 2:10, 8:14] = 2
    masks[0, 2, 10:15, 4:12] = 3
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 0, 1] = True
    has_prompt[0, 2, 2] = True
    valid_objects = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)

    clean = _reconstruct_clean_prompt_masks(masks, has_prompt, valid_objects, dtype=torch.float32)
    assert clean.shape == (b, t, k, h, w) and clean.dtype == torch.float32
    # Exact GT pixels on prompt frames, zero elsewhere
    assert torch.equal(clean[0, 0, 0] > 0.5, masks[0, 0] == 1)
    assert torch.equal(clean[0, 0, 1] > 0.5, masks[0, 0] == 2)
    assert torch.equal(clean[0, 2, 2] > 0.5, masks[0, 2] == 3)
    assert float(clean[:, 1].abs().max()) == 0.0
    assert float(clean[1, :, 2].abs().max()) == 0.0
    # Strictly disjoint across objects and strictly zero on void=255
    assert float(clean.sum(dim=2).max()) <= 1.0
    assert float(clean.sum(dim=2)[masks == 255].abs().max()) == 0.0


def test_consistency_hflip_average_conf_gating_and_resize() -> None:
    s, tl, hp, vo, masks = _cons_inputs(seed=3)
    fn = TemporalConsistencyLoss(temperature=2.0, conf_power=0.0)
    a = fn(s, tl, hp, vo, masks)["loss_consistency"]
    b = fn(s, tl, hp, vo, masks, teacher_flip_unflipped_logits=tl.clone())["loss_consistency"]
    assert float(a) == pytest.approx(float(b), rel=1e-6, abs=1e-7), "identical 2nd view == single view"
    c = fn(s, tl, hp, vo, masks, teacher_flip_unflipped_logits=-tl)["loss_consistency"]
    assert float(c) != pytest.approx(float(a))
    # averaged target with t2=-t1 => p=0.5 binary target everywhere: zero-floor at s==0 for binary term
    fn_bin = TemporalConsistencyLoss(temperature=1.0, binary_weight=1.0, multiclass_weight=0.0, conf_power=0.0)
    z = fn_bin(torch.zeros_like(s), tl, hp, vo, masks, teacher_flip_unflipped_logits=-tl)["loss_consistency"]
    assert abs(float(z)) < 1e-6
    # hard confidence gate: teacher logit 0.4 -> p≈0.599 < 0.7 gate -> nothing active
    fn_g = TemporalConsistencyLoss(conf_thresh=0.7, conf_power=0.0, multiclass_weight=0.0)
    weak = torch.full_like(tl, 0.4)
    rg = fn_g(s, weak, hp, vo, masks)
    assert float(rg["loss_consistency"]) == 0.0 and float(rg["consistency_active_frac"]) == 0.0
    strong = torch.full_like(tl, 5.0)
    assert float(fn_g(s, strong, hp, vo, masks)["consistency_active_frac"]) > 0.99
    # low-res teacher is bilinearly upsampled
    lowres = tl[..., ::2, ::2].contiguous()
    rl = fn(s, lowres, hp, vo, masks)
    assert torch.isfinite(rl["loss_consistency"]) and float(rl["loss_consistency"]) > 0.0


def test_consistency_helpers_validation() -> None:
    assert consistency_ramp(0.1, 0.2, 0.1) == 0.0
    assert consistency_ramp(0.25, 0.2, 0.1) == pytest.approx(0.5)
    assert consistency_ramp(0.9, 0.2, 0.1) == 1.0
    assert consistency_ramp(0.95, 0.2, 0.1, end_frac=0.9) == 0.0
    assert consistency_ramp(0.2, 0.2, 0.0) == 1.0
    assert consistency_ramp(float("nan"), 0.0, 0.1) == 0.0
    assert parse_consistency_teacher("ema:swa_75") == "swa_75"
    for bad in ("swa_75", "ema:", "", "raw"):
        with pytest.raises(ValueError):
            parse_consistency_teacher(bad)
    assert build_sample_mask(["a", "b"], None, 2, torch.device("cpu")) is None
    m = build_sample_mask(["autolabel_v2", "mose"], ["autolabel_v2"], 2, torch.device("cpu"))
    assert m.tolist() == [True, False]
    assert build_sample_mask(None, ["x"], 3, torch.device("cpu")).tolist() == [False, False, False]
    with pytest.raises(ValueError):
        build_sample_mask(["a"], ["a"], 2, torch.device("cpu"))
    with pytest.raises(ValueError):
        TemporalConsistencyLoss(conf_thresh=1.0)
    with pytest.raises(ValueError):
        TemporalConsistencyLoss(temperature=0.0)
    x = torch.arange(12.0).view(1, 1, 3, 4)
    assert torch.equal(hflip_last_dim(hflip_last_dim(x)), x)
    assert torch.equal(hflip_last_dim(x)[..., 0], x[..., -1])


# ----------------------------------------------------------------------------------------------
# 4. EMA refresher + H-flip teacher helper
# ----------------------------------------------------------------------------------------------
class _PixelwiseToy(nn.Module):
    """Per-pixel (flip-equivariant) logits; optional x-ramp bias breaks equivariance."""

    def __init__(self, ramp: bool = False) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 1)
        self.ramp = ramp
        self.register_buffer("calls", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, frames, prompt_masks, has_prompt, valid_objects, return_aux=False, return_features=False):
        b, t, c, h, w = frames.shape
        k = prompt_masks.shape[2]
        z = self.lin(frames.permute(0, 1, 3, 4, 2)).squeeze(-1)  # [B, T, H, W]
        z = z.unsqueeze(2).expand(b, t, k, h, w) + prompt_masks.float()
        if self.ramp:
            z = z + torch.linspace(-2.0, 2.0, w).view(1, 1, 1, 1, w)
        return {"obj_logits": z}


def test_hflip_teacher_helper_equivariance_and_extract() -> None:
    torch.manual_seed(0)
    b, t, k, h, w = 2, 3, 2, 6, 9
    frames = torch.randn(b, t, 3, h, w)
    pm = (torch.rand(b, t, k, h, w) > 0.7).float()
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0] = True
    vo = torch.ones(b, k, dtype=torch.bool)
    eq = _PixelwiseToy(ramp=False).eval()
    with torch.no_grad():
        direct = eq(frames, pm, hp, vo)["obj_logits"]
        unflipped = _call_teacher_hflip_unflipped(eq, frames, pm, hp, vo, "obj_logits")
    assert torch.allclose(direct, unflipped, atol=1e-6), "flip-equivariant teacher: TTA view == direct view"
    ne = _PixelwiseToy(ramp=True).eval()
    ne.load_state_dict(eq.state_dict())
    with torch.no_grad():
        d2 = ne(frames, pm, hp, vo)["obj_logits"]
        u2 = _call_teacher_hflip_unflipped(ne, frames, pm, hp, vo, "obj_logits")
    # unflipping exactly mirrors the ramp -> differs from direct view by -2*ramp
    ramp = torch.linspace(-2.0, 2.0, w).view(1, 1, 1, 1, w)
    assert torch.allclose(u2 - d2, -2.0 * ramp.expand_as(d2), atol=1e-5)
    assert _call_teacher_hflip_unflipped(ne, frames, pm, hp, vo, "missing_key") is None
    assert _extract_teacher_logits({"mask_logits": d2})[0] == "mask_logits"
    assert _extract_teacher_logits({"obj_logits": d2, "mask_logits": d2})[0] == "obj_logits"
    assert _extract_teacher_logits({}) == (None, None)


def test_ema_teacher_refresher_syncs_shadow_and_cadence() -> None:
    torch.manual_seed(1)
    student = _PixelwiseToy()
    tracker = build_multi_ema_from_config(
        student,
        {"enabled": True, "storage_dtype": "fp32", "variants": [{"name": "ema_fast", "mode": "constant", "decay": 0.5}]},
    )
    assert tracker is not None and "ema_fast" in tracker.names
    teacher = _PixelwiseToy()
    ref = EMATeacherRefresher(teacher, "ema_fast", refresh_every=3)
    assert all(not p.requires_grad for p in teacher.parameters()) and not teacher.training
    with torch.no_grad():
        for p in student.parameters():
            p.add_(1.0)
    tracker.update(student, progress=0.1)
    assert ref.maybe_refresh(0, tracker, student) is True
    exp = tracker.export_state_dict("ema_fast", student, cpu=True)
    for kk, v in teacher.state_dict().items():
        assert torch.equal(v, exp[kk]), kk
    # shadow differs from raw student (decay 0.5) -> teacher != raw
    assert not torch.equal(teacher.lin.weight, student.lin.weight)
    assert ref.maybe_refresh(1, tracker, student) is False
    assert ref.maybe_refresh(2, tracker, student) is False
    assert ref.maybe_refresh(3, tracker, student) is True
    assert ref.num_refreshes == 2 and ref.state_dict()["last_refresh_step"] == 3
    bad = EMATeacherRefresher(_PixelwiseToy(), "nope", refresh_every=1)
    with pytest.raises(ValueError, match="not tracked"):
        bad.refresh(0, tracker, student)
    with pytest.raises(ValueError):
        EMATeacherRefresher(_PixelwiseToy(), "ema_fast", refresh_every=0)


# ----------------------------------------------------------------------------------------------
# 5. CPU E2E: train_distill with all Wave-22 flags
# ----------------------------------------------------------------------------------------------
def _e2e_env(tmp_path: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["DISTILL_VOS_ENV_ROOT"] = str(tmp_path / "env_home")
    env["TMPDIR"] = str(tmp_path / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = f"{REPO_ROOT}:/home/catid/edge_video:/home/catid/multidim"
    return env


def _e2e_cfg(tmp_path: Path, manifest: Path, data_root: Path) -> Path:
    cfg_path = tmp_path / "tiny_w22.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "base_config": str(REPO_ROOT / "configs" / "base_distill.yaml"),
                "model": {"arch": "toy_video_vos_w18", "grad_checkpointing": False, "fft_backend": "torch_fft",
                          "ref_hw": [64, 96], "window_t": 4},
                "teacher": {"model_id": "mock", "enabled": True, "features_only": True, "compile_mode": "none"},
                "data": {"train_manifest": str(manifest), "data_root": str(data_root), "clip_len": 4,
                         "stage1_clip_len": 4, "crop_h": 64, "crop_w": 96, "max_objects": 2, "num_workers": 0},
                "eval": {"val_davis_manifest": str(manifest), "val_mose_manifest": None, "val_ytvos_manifest": None,
                         "val_autolabel_manifest": None, "val_autolabel_v2_manifest": None, "max_short_side": 64,
                         "max_long_side": 96, "window_size": 4, "max_videos": 1},
                "train": {"compile_mode": "none", "compile_warmup_steps": 0, "bf16": False, "adamw_fused": False,
                          "batch_size": 1, "grad_accum": 1, "stage1_batch_size": 1, "stage1_grad_accum": 1,
                          "val_every_sec": 99999, "save_every_sec": 99999, "log_every": 1},
                "loss": {"stage1_frac": 0.5, "stage1_logit_weight": 0.0, "logit_weight": 0.0, "feat_weight": 0.5,
                         "stage1_feat_weight": 0.5},
            }
        ),
        encoding="utf-8",
    )
    return cfg_path


def _run(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)


def test_wave22_e2e_cpu_selection_proxy_self_kd_tta_and_consistency(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=6, hw=(64, 96))
    proxy_root = tmp_path / "proxy_data"
    proxy_manifest = _make_tiny_vos_dataset(proxy_root, n_videos=2, n_frames=6, hw=(64, 96), tag="proxy")
    cfg = _e2e_cfg(tmp_path, manifest, data_root)
    env = _e2e_env(tmp_path)
    base = [sys.executable, "-m", "src.train_distill", "--config", str(cfg), "--time-budget-sec", "0"]

    # Run A: all defaults -> exact legacy DAVIS selection bookkeeping
    run_a = tmp_path / "run_a"
    pa = _run(base + ["--run-dir", str(run_a), "--total-steps", "3", "--ema-mode", "hexa_swa", "--no-resume"], env)
    assert pa.returncode == 0, f"Run A failed:\n{pa.stdout}\n{pa.stderr}"
    sa = json.loads((run_a / "summary.json").read_text())
    assert sa["select_metric"] == "davis" and sa["select_weights"] == {"davis17": 1.0}
    assert sa["best_select_score"] == sa["best_jf"]
    assert sa["self_kd_tta_hflip"] is False and sa["consistency"] is None
    assert sa["final_select_scores"] is None
    assert sa["wave22_aug_probs"] and all(v == 0.0 for v in sa["wave22_aug_probs"].values())
    assert len(sa["wave22_aug_probs"]) == 8
    ck_a = torch.load(run_a / "best.ckpt", map_location="cpu", weights_only=True)
    assert ck_a["select_metric"] == "davis" and ck_a["best_select_score"] == ck_a["best_jf"]
    assert ck_a["val_select_proxy"] is None
    rows_a = [json.loads(x) for x in (run_a / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert all(float(r.get("loss_consistency", 0.0)) == 0.0 for r in rows_a if r.get("type") == "train")

    # Run B: ALL Wave-22 flags ON
    run_b = tmp_path / "run_b"
    cmd_b = base + [
        "--run-dir", str(run_b), "--total-steps", "6", "--ema-mode", "hexa_swa",
        "--self-kd-ckpt", str(run_a / "best.ckpt"), "--self-kd-logit-weight", "0.5", "--self-kd-tta-hflip",
        "--consistency-weight", "0.5", "--consistency-teacher", "ema:swa_75", "--consistency-hflip", "true",
        "--consistency-start-frac", "0.0",
        "--select-metric", "mix", "--select-proxy-manifest", str(proxy_manifest),
        "--val-every", "3", "--no-resume",
    ]
    env_b = dict(env)
    pb = _run(cmd_b, env_b)
    assert pb.returncode == 0, f"Run B failed:\n{pb.stdout}\n{pb.stderr}"
    assert "self_kd_tta_hflip=1" in pb.stdout and "cons=ema:swa_75" in pb.stdout and "select=mix" in pb.stdout
    assert "uses mode='swa_stage2'" in pb.stdout, "CARBON-2 warning must fire for swa_75 before start_frac"
    sb = json.loads((run_b / "summary.json").read_text())
    assert sb["nan_skips"] == 0
    assert sb["self_kd_tta_hflip"] is True
    assert sb["consistency"]["teacher"] == "ema:swa_75" and sb["consistency"]["hflip"] is True
    assert sb["consistency"]["refresher"]["num_refreshes"] >= 1
    assert sb["select_metric"] == "mix" and sb["select_weights"] == pytest.approx({"davis17": 0.25, "proxy": 0.75})
    assert sb["final_select_scores"] and sb["final_select_proxy_evals"]
    assert set(sb["final_select_scores"]) == set(sb["ema_evals"])
    rows = [json.loads(x) for x in (run_b / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tr = [r for r in rows if r.get("type") == "train"]
    assert len(tr) == 6
    assert all(math.isfinite(float(r["loss_consistency"])) for r in tr)
    assert any(float(r["loss_consistency"]) > 0.0 for r in tr), "consistency must be active (incl. post-drop)"
    assert any(float(r["loss_consistency"]) > 0.0 for r in tr[3:]), "consistency persists after teacher drop"
    assert any(float(r.get("loss_self_kd", 0.0)) > 0.0 for r in tr[:3]), "TTA self-KD active in S1"
    vals = [r for r in rows if r.get("type") == "val_davis17"]
    assert vals and all("select_proxy_results" in v and "select_scores" in v for v in vals)
    for v in vals:
        exp = 0.25 * v["ema_results"][v["step_best_ema"]]["JF_mean"] + 0.75 * v["select_proxy_results"][v["step_best_ema"]]["JF_mean"]
        assert v["select_score"] == pytest.approx(round(exp, 5), abs=1e-5)
    ck_b = torch.load(run_b / "best.ckpt", map_location="cpu", weights_only=True)
    assert ck_b["select_metric"] == "mix" and ck_b["val_select_proxy"] is not None
    assert ck_b["best_select_score"] == pytest.approx(sb["best_select_score"], abs=1e-5)
    assert not any(tok in k for k in ck_b["ema_model"] for tok in ("teacher", "projector", "_orig_mod"))
    last_b = torch.load(run_b / "last.ckpt", map_location="cpu", weights_only=True)
    assert last_b["select_metric"] == "mix"

    # Resume Run B with a different select metric -> warning + reset (scores stay comparable)
    cmd_r = [a for a in cmd_b if a != "--no-resume"]
    cmd_r[cmd_r.index("mix")] = "proxy"
    cmd_r[cmd_r.index("6")] = "7"
    pr = _run(cmd_r, env_b)
    assert pr.returncode == 0, f"Resume failed:\n{pr.stdout}\n{pr.stderr}"
    assert "select_metric changed on resume (mix -> proxy)" in pr.stdout
    sr = json.loads((run_b / "summary.json").read_text())
    assert sr["select_metric"] == "proxy" and sr["steps_completed"] == 7


def test_wave22_cli_validation_errors(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=1, n_frames=6, hw=(64, 96))
    cfg = _e2e_cfg(tmp_path, manifest, data_root)
    env = _e2e_env(tmp_path)
    base = [sys.executable, "-m", "src.train_distill", "--config", str(cfg), "--time-budget-sec", "0",
            "--total-steps", "1", "--no-resume", "--ema-mode", "hexa_swa"]
    p1 = _run(base + ["--run-dir", str(tmp_path / "e1"), "--select-metric", "proxy"], env)
    assert p1.returncode != 0 and "select_proxy_manifest" in (p1.stdout + p1.stderr)
    p2 = _run(base + ["--run-dir", str(tmp_path / "e2"), "--self-kd-tta-hflip"], env)
    assert p2.returncode != 0 and "tta_hflip" in (p2.stdout + p2.stderr)
    p3 = _run(base + ["--run-dir", str(tmp_path / "e3"), "--consistency-weight", "0.5",
                      "--consistency-teacher", "ema:does_not_exist"], env)
    assert p3.returncode != 0 and "does_not_exist" in (p3.stdout + p3.stderr)
    p4 = _run(base + ["--run-dir", str(tmp_path / "e4"), "--consistency-weight", "-1"], env)
    assert p4.returncode != 0


def test_wave22_aug_lab_plumbing_cli_yaml_and_ctor_forwarding(tmp_path: Path) -> None:
    """aug-lab 8 prob flags: YAML default 0.0, CLI range validation, and ctor forwarding (or loud TypeError)."""
    import inspect

    from src.data.vos_dataset import VOSTrainClipDataset
    from src.train_distill import WAVE22_AUG_PROB_KEYS

    cfg_yaml = yaml.safe_load((REPO_ROOT / "configs" / "base_distill.yaml").read_text(encoding="utf-8"))
    assert all(cfg_yaml["data"][k] == 0.0 for k in WAVE22_AUG_PROB_KEYS) and len(WAVE22_AUG_PROB_KEYS) == 8
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=6, hw=(64, 96))
    cfg = _e2e_cfg(tmp_path, manifest, data_root)
    env = _e2e_env(tmp_path)
    base = [sys.executable, "-m", "src.train_distill", "--config", str(cfg), "--time-budget-sec", "0",
            "--total-steps", "2", "--no-resume", "--ema-mode", "hexa_swa"]
    bad = _run(base + ["--run-dir", str(tmp_path / "bad"), "--copy-paste-prob", "1.5"], env)
    assert bad.returncode != 0 and "copy-paste-prob" in (bad.stdout + bad.stderr)
    sig = inspect.signature(VOSTrainClipDataset.__init__).parameters
    flags: List[str] = []
    for k in WAVE22_AUG_PROB_KEYS:
        flags += [f"--{k.replace('_', '-')}", "0.5"]
    run = tmp_path / "aug_on"
    pr = _run(base + ["--run-dir", str(run)] + flags, env)
    if all(k in sig for k in WAVE22_AUG_PROB_KEYS):
        assert pr.returncode == 0, f"aug-on run failed:\n{pr.stdout}\n{pr.stderr}"
        sm = json.loads((run / "summary.json").read_text())
        assert sm["wave22_aug_probs"] == {k: 0.5 for k in WAVE22_AUG_PROB_KEYS}
        assert sm["nan_skips"] == 0 and "aug22=" in pr.stdout
    else:
        assert pr.returncode != 0 and "does not support" in (pr.stdout + pr.stderr)


def test_carbon2_and_carbon4_and_p3_e2e_cpu(tmp_path: Path) -> None:
    """E2E regression for CARBON-2 (default ema:power_s02), CARBON-4 (proxy without DAVIS + soup ranking), and P3-3(a)."""
    data_root = tmp_path / "data"
    manifest = _make_tiny_vos_dataset(data_root, n_videos=2, n_frames=6, hw=(64, 96))
    proxy_root = tmp_path / "proxy_data"
    proxy_manifest = _make_tiny_vos_dataset(proxy_root, n_videos=2, n_frames=6, hw=(64, 96), tag="proxy")
    env = _e2e_env(tmp_path)

    # 1. CARBON-2 + CARBON-4: val_davis_manifest=None, default base_distill ema.variants (NO --ema-mode hexa_swa),
    #    default consistency.teacher ('ema:power_s02'), --select-metric proxy, and --save-ema-soup-candidates.
    cfg_nodavis = tmp_path / "tiny_nodavis.yaml"
    cfg_dict = yaml.safe_load(_e2e_cfg(tmp_path, manifest, data_root).read_text(encoding="utf-8"))
    cfg_dict["eval"]["val_davis_manifest"] = None
    cfg_nodavis.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    run_c = tmp_path / "run_carbon24"
    cmd_c = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_nodavis), "--time-budget-sec", "0",
        "--run-dir", str(run_c), "--total-steps", "4", "--no-resume",
        "--consistency-weight", "0.5", "--consistency-start-frac", "0.0",
        "--select-metric", "proxy", "--select-proxy-manifest", str(proxy_manifest),
        "--val-every", "2", "--save-ema-soup-candidates",
    ]
    pc = _run(cmd_c, env)
    assert pc.returncode == 0, f"CARBON-2/4 E2E failed:\n{pc.stdout}\n{pc.stderr}"
    assert "cons=ema:power_s02" in pc.stdout
    assert "uses mode='swa_stage2'" not in pc.stdout
    sc = json.loads((run_c / "summary.json").read_text())
    assert sc["nan_skips"] == 0
    assert sc["consistency"]["teacher"] == "ema:power_s02"
    assert sc["select_metric"] == "proxy"
    assert sc["final_select_scores"] and sc["final_select_proxy_evals"]
    assert sc["ema_evals"] == {}
    rows_c = [json.loads(x) for x in (run_c / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert any(r.get("type") == "val_select_proxy" for r in rows_c), "periodic proxy val must run without DAVIS manifest"
    assert any(float(r.get("loss_consistency", 0.0)) > 0.0 for r in rows_c if r.get("type") == "train")
    ck_c = torch.load(run_c / "best.ckpt", map_location="cpu", weights_only=True)
    assert ck_c["select_metric"] == "proxy" and ck_c["val_davis17"] is None and ck_c["val_select_proxy"] is not None
    soup_man = json.loads((run_c / "ema_soup_candidates" / "manifest.json").read_text())
    assert soup_man["select_metric"] == "proxy"
    assert soup_man["candidates"] and all(c["select_score"] is not None for c in soup_man["candidates"])

    # 2. P3-3(a): consistency_datasets mismatch skips consistency forward cleanly with zero loss_consistency
    run_skip = tmp_path / "run_p3_skip"
    cmd_skip = [
        sys.executable, "-m", "src.train_distill",
        "--config", str(cfg_nodavis), "--time-budget-sec", "0",
        "--run-dir", str(run_skip), "--total-steps", "2", "--no-resume",
        "--consistency-weight", "0.5", "--consistency-start-frac", "0.0",
        "--consistency-datasets", "autolabel_v2",
    ]
    ps = _run(cmd_skip, env)
    assert ps.returncode == 0, f"P3-3(a) skip E2E failed:\n{ps.stdout}\n{ps.stderr}"
    rows_s = [json.loads(x) for x in (run_skip / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert all(float(r.get("loss_consistency", 0.0)) == 0.0 for r in rows_s if r.get("type") == "train")
