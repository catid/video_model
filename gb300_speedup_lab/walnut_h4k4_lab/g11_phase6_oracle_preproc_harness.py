#!/usr/bin/env python3
"""Task G11-B: Phase-6 counterfactual oracle + Stage-1 native-HD preprocessing harness (cleanroom, read-only refs).

References (read-only): Walnut `results_vos/eval_vos_streaming.py` (`PastFrameRecord`, `select_memory_indices`,
`OnlineHMMv3bState`, `compute_frame_quality`, `VideoTask`, the 512^2 resize helpers) and the frozen
`calib_oracle_96ep_v120_noleak_v1` manifest + companion `exclude_ids` file. Ports below are verbatim in behaviour and
parity-tested against the reference source (test_g11_phase6_oracle_preproc_harness.py).

Layout
  1. Manifest + annotations      `load_oracle_manifest` (schema / SHA / disjointness / exclude checks),
                                 `split_dev_eval` (recording+parent disjoint, domain-stratified, deterministic),
                                 `read_jsonl_record` (exact `os.pread` of `jsonl_offset/jsonl_size`),
                                 `parse_episode_record` -> `EpisodeAnnotations` (per-track visible masks, verified-absent
                                 and `unknown_void` frames), `make_video_task` (Walnut `VideoTask` field-compatible).
  2. Walnut-compatible state     `PastFrameRecord`, `OnlineHMMv3bState` (exact ports), `snapshot_stream_state` /
                                 `restore_stream_state` (branch from identical warmed prefixes), `to_walnut`.
  3. Stage-1 preprocessing        `PreprocConfig` -- every toggle defaults OFF and then reproduces the baseline
                                 (`baseline_resize_rgb` / `baseline_resize_mask` == Walnut, bit for bit):
                                   * `area_rgb`     512^2 `mode="area"` RGB (GPU, == torch CPU area, 0 host syncs)
                                   * `area_prompt`  area-thresholded prompt rasterization (thin-object guard)
                                   * `native_640`   640^2 view resized DIRECTLY from native frames (never from 512^2)
                                 `PlattCalibration` / `fit_platt_on_streams`: 2-scalar `sigmoid(a*logit(e)+b)` fit on
                                 recording-disjoint dev streams, `unknown_void` excluded, float64 Newton, JSON round-trip.
  4. Metrics                     `score_track` -- DAVIS J/F per frame (`second_opt.vos.metrics.compute_vos_frame_jf_torch`,
                                 bound_th=0.008) with `unknown_void` frames EXCLUDED from every mean and counter.
  5. Phase-6 probes              P0 presence: retuned HMM-v3b (`retune_hmm`) vs `CausalPresenceGRU32` (strictly causal)
                                 P1 memory:   `spread` / `recent2` / `mk6` / `mk8` (two_timescale, 6/8 keyframe slots)
                                              + seeded single-slot counterfactual swaps on a bounded resident bank with
                                              16-frame causal continuations (per-slot dJ&F)
                                 P2 compute:  native-RGB ROI zoom + pre-occlusion alternate-bank verification under exact
                                              prefix budgets (5/10/20% extra passes), causal triggers, oracle + causal
                                              acceptance reported separately.

Causality contract: every quantity emitted for frame t is a function of frames <= t (tested by perturbing > t).
`unknown_void` contract: void frames never contribute to metrics, Platt fits, presence training/retuning or probe
scores (tested by perturbing their values). No custom Triton kernels (the GPU hot path is pure torch ops).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MANIFEST_SCHEMA = "calib_oracle_96ep_v120_noleak_v1"
EXCLUDE_SCHEMA = "calib_oracle_96ep_v120_exclude_ids_v1"

# =============================================================================
# 1. Manifest + annotations
# =============================================================================


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class OracleEpisode:
    episode_id: str
    domain: str
    clip_id: str
    recording_id: str
    parent_id: str
    storage: str
    num_frames: int
    eval_frame_window: tuple[int, int]
    fps: float
    width: int
    height: int
    num_pos_tracks: int
    num_unknown_void_frames: int
    raw: Mapping[str, Any] = field(repr=False, compare=False, hash=False)

    @property
    def eval_frames(self) -> range:
        return range(self.eval_frame_window[0], self.eval_frame_window[1])


@dataclass(frozen=True)
class OracleManifest:
    path: str
    sha256: str
    schema_version: str
    episodes: tuple[OracleEpisode, ...]
    exclude_recording_ids: frozenset[str]
    exclude_clip_ids: frozenset[str]
    raw: Mapping[str, Any] = field(repr=False, compare=False, hash=False)

    def by_id(self) -> dict[str, OracleEpisode]:
        return {e.episode_id: e for e in self.episodes}


def load_oracle_manifest(path: str | Path, exclude_path: str | Path | None = None, *, verify: bool = True) -> OracleManifest:
    """Load + validate the frozen calib-oracle manifest (and its companion exclude-ids file when given)."""
    p = Path(path)
    d = json.loads(p.read_text())
    sha = file_sha256(p)
    if d.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError(f"schema_version {d.get('schema_version')!r} != {MANIFEST_SCHEMA!r}")
    eps: list[OracleEpisode] = []
    for e in d["episodes"]:
        w0, w1 = (int(v) for v in e["eval_frame_window"])
        eps.append(OracleEpisode(
            episode_id=str(e["episode_id"]), domain=str(e["domain"]), clip_id=str(e["clip_id"]),
            recording_id=str(e["recording_id"]), parent_id=str(e.get("parent_id", e["recording_id"])),
            storage=str(e.get("storage", "")), num_frames=int(e["num_frames"]), eval_frame_window=(w0, w1),
            fps=float(e.get("fps", 0.0)), width=int(e["width"]), height=int(e["height"]),
            num_pos_tracks=int(e.get("num_pos_tracks", 0)), num_unknown_void_frames=int(e.get("num_unknown_void_frames", 0)),
            raw=e,
        ))
    excl_rec: frozenset[str] = frozenset()
    excl_clip: frozenset[str] = frozenset()
    if exclude_path is not None:
        ex = json.loads(Path(exclude_path).read_text())
        if ex.get("schema_version") != EXCLUDE_SCHEMA:
            raise ValueError(f"exclude schema_version {ex.get('schema_version')!r} != {EXCLUDE_SCHEMA!r}")
        if verify:
            want = d.get("companion_exclude_ids_sha256")
            got = file_sha256(exclude_path)
            if want is not None and want != got:
                raise ValueError(f"exclude-ids sha256 mismatch: manifest pins {want}, file is {got}")
            if ex.get("firewall_snapshot_sha256") != d.get("firewall_snapshot_sha256"):
                raise ValueError("exclude-ids file is from a different firewall snapshot")
        excl_rec = frozenset(str(x) for x in ex.get("exclude_recording_ids", ()))
        excl_clip = frozenset(str(x) for x in ex.get("exclude_clip_ids", ()))
    man = OracleManifest(str(p), sha, str(d["schema_version"]), tuple(eps), excl_rec, excl_clip, d)
    if verify:
        _validate_manifest(man)
    return man


def _validate_manifest(m: OracleManifest) -> None:
    d = m.raw
    eps = m.episodes
    if int(d.get("num_episodes", len(eps))) != len(eps):
        raise ValueError(f"num_episodes {d.get('num_episodes')} != {len(eps)} episodes")
    cbd: dict[str, int] = {}
    for e in eps:
        cbd[e.domain] = cbd.get(e.domain, 0) + 1
    if "counts_by_domain" in d and {k: int(v) for k, v in d["counts_by_domain"].items()} != cbd:
        raise ValueError(f"counts_by_domain mismatch: {d['counts_by_domain']} vs {cbd}")
    for key in ("episode_id", "clip_id", "recording_id"):
        vals = [getattr(e, key) for e in eps]
        if len(set(vals)) != len(vals):
            raise ValueError(f"duplicate {key} in manifest")
    if not (d.get("recording_disjoint_verified", False) and d.get("zero_leak_l1_l2_l3_verified", False)):
        raise ValueError("manifest is not marked recording-disjoint / zero-leak verified")
    for e in eps:
        w0, w1 = e.eval_frame_window
        if not (0 <= w0 < w1 <= e.num_frames):
            raise ValueError(f"{e.episode_id}: eval_frame_window {e.eval_frame_window} outside [0, {e.num_frames}]")
        eff = e.raw.get("effective_eval_frames")
        if eff is not None and int(eff) != w1 - w0:
            raise ValueError(f"{e.episode_id}: effective_eval_frames {eff} != window length {w1 - w0}")
        if m.exclude_recording_ids and e.recording_id not in m.exclude_recording_ids:
            raise ValueError(f"{e.episode_id}: recording {e.recording_id} missing from the exclude-ids firewall list")
        if m.exclude_clip_ids and e.clip_id not in m.exclude_clip_ids:
            raise ValueError(f"{e.episode_id}: clip {e.clip_id} missing from exclude_clip_ids")


def _stable_u64(s: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{s}".encode()).digest()[:8], "little")


def split_dev_eval(m: OracleManifest, dev_fraction: float = 0.5, seed: int = 0) -> tuple[list[OracleEpisode], list[OracleEpisode]]:
    """Deterministic, domain-stratified split; dev and eval are disjoint by recording_id AND parent_id."""
    groups: dict[str, list[OracleEpisode]] = {}
    for e in m.episodes:
        groups.setdefault(e.domain, []).append(e)
    dev: list[OracleEpisode] = []
    ev: list[OracleEpisode] = []
    for dom in sorted(groups):
        # group by parent so siblings never straddle the split
        parents: dict[str, list[OracleEpisode]] = {}
        for e in groups[dom]:
            parents.setdefault(e.parent_id, []).append(e)
        order = sorted(parents, key=lambda pid: _stable_u64(pid, seed))
        n_dev = int(round(dev_fraction * len(order)))
        for i, pid in enumerate(order):
            (dev if i < n_dev else ev).extend(sorted(parents[pid], key=lambda e: e.episode_id))
    assert_disjoint(dev, ev)
    return dev, ev


def assert_disjoint(a: Iterable[OracleEpisode | str], b: Iterable[OracleEpisode | str]) -> None:
    def keys(xs: Iterable[OracleEpisode | str]) -> set[str]:
        out: set[str] = set()
        for x in xs:
            if isinstance(x, OracleEpisode):
                out |= {x.recording_id, x.parent_id}
            else:
                out.add(str(x))
        return out

    ov = keys(a) & keys(b)
    if ov:
        raise ValueError(f"dev/eval leak: {len(ov)} shared recording/parent ids, e.g. {sorted(ov)[:3]}")


def read_jsonl_record(path: str | Path, offset: int, size: int) -> dict[str, Any]:
    """Exact byte-range read (`os.pread`) of one JSONL record (manifest `jsonl_offset` / `jsonl_size`)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        buf = os.pread(fd, int(size), int(offset))
    finally:
        os.close(fd)
    if len(buf) != int(size):
        raise ValueError(f"short read: {len(buf)} of {size} bytes at {offset} in {path}")
    return json.loads(buf.decode("utf-8").strip())


def decode_rle(rle: Mapping[str, Any] | Sequence[int], hw: tuple[int, int]) -> np.ndarray:
    """COCO-style uncompressed RLE (column-major `counts`, starting with a background run) -> (H, W) bool."""
    counts = rle["counts"] if isinstance(rle, Mapping) else rle
    if isinstance(rle, Mapping) and "size" in rle:
        hw = (int(rle["size"][0]), int(rle["size"][1]))
    if isinstance(counts, (str, bytes)):
        try:
            from pycocotools import mask as _cm  # optional dependency for compressed strings
        except ImportError as exc:  # pragma: no cover
            raise ValueError("compressed RLE strings need pycocotools") from exc
        return _cm.decode({"size": [hw[0], hw[1]], "counts": counts}).astype(bool)
    h, w = hw
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        c = int(c)
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    if pos != h * w:
        raise ValueError(f"RLE covers {pos} px, expected {h * w}")
    return flat.reshape(w, h).T.copy()


def encode_rle(mask: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(mask, dtype=bool).T.reshape(-1)
    counts: list[int] = []
    val, run = False, 0
    for v in flat:
        if bool(v) == val:
            run += 1
        else:
            counts.append(run)
            val, run = bool(v), 1
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


@dataclass
class TrackAnnotation:
    track_id: int
    prompt_frame: int
    masks: dict[int, np.ndarray]          # visible frames -> (H, W) bool
    verified_absent: frozenset[int]
    unknown_void: frozenset[int]

    def status(self, f: int) -> str:
        """'void' | 'visible' | 'absent' | 'unlabeled' (void wins over every other label)."""
        if f in self.unknown_void:
            return "void"
        if f in self.masks:
            return "visible"
        if f in self.verified_absent:
            return "absent"
        return "unlabeled"


@dataclass
class EpisodeAnnotations:
    episode_id: str
    hw: tuple[int, int]
    num_frames: int
    tracks: dict[int, TrackAnnotation]


def parse_episode_record(rec: Mapping[str, Any], *, episode_id: str = "", hw: tuple[int, int] | None = None) -> EpisodeAnnotations:
    """Parse one staged-annotation record.

    Accepted schema (keys are matched leniently): `height`/`width` (or `size`), `num_frames`, episode-level optional
    `unknown_void_frames`, and `tracks`/`objects`: each with `id`/`track_id`, `frames` (list of frame indices),
    `masks` (parallel list of RLE dicts or `None` = not visible), optional `prompt_frame`, `verified_absent_frames`,
    `unknown_void_frames`. Episode-level void frames apply to every track."""
    if hw is None:
        if "size" in rec:
            hw = (int(rec["size"][0]), int(rec["size"][1]))
        else:
            hw = (int(rec["height"]), int(rec["width"]))
    nf = int(rec.get("num_frames", 0))
    ep_void = {int(x) for x in rec.get("unknown_void_frames", ()) or ()}
    tracks: dict[int, TrackAnnotation] = {}
    for t in rec.get("tracks", rec.get("objects", ())):
        tid = int(t.get("track_id", t.get("id")))
        masks: dict[int, np.ndarray] = {}
        for f, m in zip(t.get("frames", ()), t.get("masks", ())):
            if m is not None:
                mk = decode_rle(m, hw)
                if mk.any():
                    masks[int(f)] = mk
        void = frozenset(ep_void | {int(x) for x in t.get("unknown_void_frames", ()) or ()})
        absent = frozenset(int(x) for x in t.get("verified_absent_frames", ()) or ()) - void
        for f in list(masks):
            if f in void:
                del masks[f]                # a void frame never carries a usable label
        pf = int(t["prompt_frame"]) if "prompt_frame" in t else (min(masks) if masks else 0)
        tracks[tid] = TrackAnnotation(tid, pf, masks, absent, void)
        nf = max(nf, max(list(masks) + list(absent) + list(void) + [0]) + 1)
    return EpisodeAnnotations(episode_id or str(rec.get("clip_id", "")), hw, nf, tracks)


def make_video_task(ep: OracleEpisode, ann: EpisodeAnnotations, build_inputs: Callable[[], Any], video_task_cls: Any = None) -> Any:
    """Walnut `VideoTask`-compatible record (pass Walnut's class to get the real dataclass)."""
    kw = dict(
        dataset=ep.domain, video_id=ep.clip_id, recording_key=ep.recording_id, n_frames=ep.num_frames,
        n_eval_frames=len(ep.eval_frames), n_objects=len(ann.tracks), object_ids=tuple(sorted(ann.tracks)),
        estimated_work=len(ep.eval_frames) * max(1, len(ann.tracks)), build_inputs=build_inputs,
    )
    if video_task_cls is None:
        return dict(kw)
    return video_task_cls(**kw)


@dataclass(frozen=True)
class CheckpointBundle:
    path: str
    sha256: str
    which: str
    state_dict: Mapping[str, torch.Tensor] = field(repr=False)
    model_preset: str | None
    model_config: Mapping[str, Any] | None = field(repr=False)


def load_oracle_checkpoint(path: str | Path, *, which: str = "ema", expect_sha256: str | None = None) -> CheckpointBundle:
    """Strict checkpoint loader (Walnut `load_streaming_model` conventions): `weights_only=True`, explicit EMA/raw key,
    no silent fallback, optional pinned sha256. Build the model with Walnut's `load_streaming_model` when needed."""
    from second_opt.vos.model_soup import load_checkpoint_state_dict

    p = Path(path).resolve()
    sha = file_sha256(p)
    if expect_sha256 is not None and sha != expect_sha256:
        raise ValueError(f"checkpoint sha256 mismatch: expected {expect_sha256}, got {sha}")
    ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    sd = load_checkpoint_state_dict(ck, which=which)
    raw_cfg = ck.get("model_config")
    preset = ck.get("model_preset") or (raw_cfg.get("preset_name") if isinstance(raw_cfg, Mapping) else None)
    return CheckpointBundle(str(p), sha, which, sd, preset, raw_cfg if isinstance(raw_cfg, Mapping) else None)


# =============================================================================
# 2. Walnut-compatible streaming state (exact ports) + snapshots
# =============================================================================


@dataclass(frozen=True)
class PastFrameRecord:
    """== Walnut `eval_vos_streaming.PastFrameRecord`."""

    frame_idx: int
    fed_pos: int
    frame_u8: torch.Tensor
    q_score: float
    occ_prob: float
    pred_area_in: int


def _evenly_spread_indices(n_items: int, cap: int) -> list[int]:
    if cap <= 0 or n_items <= 0:
        return []
    if n_items <= cap:
        return list(range(n_items))
    if cap == 1:
        return [n_items - 1]
    raw = np.linspace(0, n_items - 1, cap)
    chosen: list[int] = []
    used: set[int] = set()
    for val in raw:
        idx = max(0, min(n_items - 1, int(round(float(val)))))
        if idx not in used:
            used.add(idx)
            chosen.append(idx)
    return sorted(chosen)


def _select_two_timescale_indices(history: Sequence[PastFrameRecord], *, cap: int, mem_min_gap: int = 4, mem_num_key: int = 0) -> list[int]:
    n_hist = len(history)
    if cap <= 0 or n_hist == 0:
        return []
    if n_hist <= cap:
        return list(range(n_hist))
    if cap == 1:
        return [n_hist - 1]
    default_m_key = max(2, int(round(0.4 * cap)))
    m_key = int(mem_num_key) if int(mem_num_key) > 0 else default_m_key
    m_key = min(max(m_key, 1), cap - 1)
    eff_gap = max(1, int(mem_min_gap))
    slots: list[int] = list(range(cap))
    for t_idx in range(cap, n_hist):
        cand_hidx = slots[m_key]
        cand_step = int(history[cand_hidx].fed_pos)
        cand_qual = float(history[cand_hidx].q_score)
        closest_i = 0
        min_gap_found = max(0, cand_step - int(history[slots[0]].fed_pos))
        worst_i = 0
        worst_eff_q = float(history[slots[0]].q_score) - 0.05 * (1.0 - math.exp(-float(min_gap_found) / 32.0))
        for i in range(1, m_key):
            gap_i = max(0, cand_step - int(history[slots[i]].fed_pos))
            if gap_i < min_gap_found:
                min_gap_found = gap_i
                closest_i = i
            eff_q_i = float(history[slots[i]].q_score) - 0.05 * (1.0 - math.exp(-float(gap_i) / 32.0))
            if eff_q_i < worst_eff_q - 1e-15:
                worst_eff_q = eff_q_i
                worst_i = i
        if min_gap_found < eff_gap:
            do_promote = cand_qual > float(history[slots[closest_i]].q_score) + 1e-12
            evict_pos = closest_i if do_promote else m_key
        else:
            do_promote = cand_qual > worst_eff_q + 1e-12
            evict_pos = worst_i if do_promote else m_key
        del slots[evict_pos]
        slots.append(t_idx)
    return slots


def select_memory_indices(history: Sequence[PastFrameRecord], *, max_mem: int, mem_recent: int = 2, mem_min_gap: int = 4,
                          policy: str = "quality", mem_num_key: int = 0) -> list[int]:
    """== Walnut `select_memory_indices` (all six policies)."""
    n_hist = len(history)
    cap = max(0, int(max_mem))
    if cap == 0 or n_hist == 0:
        return []
    if n_hist <= cap:
        return list(range(n_hist))
    if policy == "spread":
        return _evenly_spread_indices(n_hist, cap)
    if policy == "recent_fifo":
        return list(range(n_hist - cap, n_hist))
    if policy == "two_timescale":
        return _select_two_timescale_indices(history, cap=cap, mem_min_gap=mem_min_gap, mem_num_key=mem_num_key)
    if policy in ("recent2", "spread_r1"):
        r = 1 if policy == "spread_r1" else max(0, min(int(mem_recent), cap, n_hist))
        r = min(r, cap, n_hist)
        recent_ids = list(range(n_hist - r, n_hist)) if r > 0 else []
        rem = cap - len(recent_ids)
        older_ids = _evenly_spread_indices(n_hist - r, rem) if rem > 0 else []
        return sorted(older_ids + recent_ids)
    if policy != "quality":
        raise ValueError(f"Unsupported mem_policy={policy!r}")
    r = max(0, min(int(mem_recent), cap, n_hist))
    chosen: list[int] = list(range(n_hist - r, n_hist)) if r > 0 else []
    min_gap = max(1, int(mem_min_gap))
    if len(chosen) < cap:
        candidates = list(range(n_hist - r))
        candidates.sort(key=lambda idx: (-float(history[idx].q_score), -int(history[idx].fed_pos)))
        for cand in candidates:
            if len(chosen) >= cap:
                break
            c_pos = int(history[cand].fed_pos)
            if all(abs(c_pos - int(history[sel].fed_pos)) >= min_gap for sel in chosen):
                chosen.append(cand)
    chosen.sort()
    return chosen


# Phase-6 P1 policy menu (Walnut docs: `W=16 two_timescale (mk6 / mk8)` = 6 / 8 pinned keyframe slots)
MEMORY_POLICIES: dict[str, dict[str, Any]] = {
    "spread": {"policy": "spread"},
    "recent2": {"policy": "recent2", "mem_recent": 2},
    "mk6": {"policy": "two_timescale", "mem_num_key": 6},
    "mk8": {"policy": "two_timescale", "mem_num_key": 8},
}


def select_by_menu(history: Sequence[PastFrameRecord], name: str, max_mem: int, mem_min_gap: int = 4) -> list[int]:
    cfg = dict(MEMORY_POLICIES[name])
    if cfg.get("mem_num_key", 0) >= max_mem:
        raise ValueError(f"{name} needs max_mem > {cfg['mem_num_key']} (got {max_mem}); mk6/mk8 are legal only at W=16")
    return select_memory_indices(history, max_mem=max_mem, mem_min_gap=mem_min_gap, **cfg)


def compute_frame_quality(mask_logit_in: torch.Tensor, occ_logit: float, prompt_area_in: int, *, pred_iou: float | None = None,
                          quality_source: str = "fg_conf") -> tuple[float, float, int]:
    """== Walnut `compute_frame_quality`."""
    occ_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit))))))
    prob = torch.sigmoid(mask_logit_in.float())
    fg = prob >= 0.5
    area = int(fg.sum().item())
    if area < 4:
        return 0.0, occ_prob, area
    if prompt_area_in > 0 and (area < 0.25 * prompt_area_in or area > 4.0 * prompt_area_in):
        return 0.0, occ_prob, area
    if quality_source == "pred_iou" and pred_iou is not None and math.isfinite(pred_iou):
        conf = max(0.0, min(1.0, float(pred_iou)))
    else:
        conf = float(prob[fg].mean().item())
    return float(occ_prob * conf), occ_prob, area


def compute_causal_pair_corr(prev_frame_u8: torch.Tensor, cur_frame_u8: torch.Tensor) -> float:
    """== Walnut `compute_causal_pair_corr` (HMM `c_adj`: Pearson correlation of frames t-1 and t)."""
    a = prev_frame_u8.to(dtype=torch.float64).reshape(-1)
    b = cur_frame_u8.to(dtype=torch.float64).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(torch.linalg.vector_norm(a).item() * torch.linalg.vector_norm(b).item())
    if denom <= 1e-12:
        return 1.0 if float(torch.linalg.vector_norm(a - b).item()) <= 1e-12 else 0.0
    return max(-1.0, min(1.0, float(torch.dot(a, b).item() / denom)))


@dataclass
class OnlineHMMv3bState:
    """== Walnut `OnlineHMMv3bState` (O(1) strictly causal HMM-v3b + gate); fields are the retunable knobs."""

    p_prev: float = 1.0
    gamma: float = 0.35
    threshold: float = 0.5
    reapp_prev_thresh: float = 0.45
    reapp_occ_hi: float = 0.52
    reapp_occ_lo: float = 0.40
    reapp_peak: float = 0.72
    reapp_min_area: float = 16.0
    reapp_prior_floor: float = 0.50
    peak_protect: float = 0.78

    def step(self, occ_logit: float, mask_logit_in: torch.Tensor, c_adj: float) -> tuple[float, float, bool]:
        e_t = max(1e-5, min(1.0 - 1e-5, 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit)))))))
        p_in = torch.sigmoid(mask_logit_in.float())
        k_pk = min(16, max(1, int(p_in.numel())))
        p_peak = float(p_in.reshape(-1).topk(k_pk).values.mean().item())
        fg_area = float((p_in >= 0.5).sum().item())
        u = max(0.0, min(1.0, (float(c_adj) - 0.55) / 0.35))
        stay_vis = 0.50 + 0.38 * u
        stay_abs = 0.50 + 0.25 * u
        prior_v = self.p_prev * stay_vis + (1.0 - self.p_prev) * (1.0 - stay_abs)
        evidence = (e_t >= self.reapp_occ_hi) or (e_t >= self.reapp_occ_lo and p_peak >= self.reapp_peak and fg_area >= self.reapp_min_area)
        is_reapp = (self.p_prev < self.reapp_prev_thresh) and evidence
        if is_reapp:
            prior_v = max(prior_v, self.reapp_prior_floor)
        num = prior_v * e_t
        den = max(1e-12, num + (1.0 - prior_v) * (1.0 - e_t))
        p_hmm = max(0.0, min(1.0, num / den))
        self.p_prev = p_hmm
        is_jump = u < 0.55
        tau_vis = (0.85 - 0.15 * u) if is_jump else 0.70
        tau_hard = 0.52 - 0.14 * u
        empty_v2 = is_jump and ((p_hmm < tau_hard) or (p_hmm < 0.58 and p_peak < 0.82))
        is_empty = empty_v2 and (not is_reapp) and (not (p_peak >= self.peak_protect))
        knee = (max(0.0, min(1.0, p_hmm / max(1e-6, tau_vis)))) ** self.gamma
        return p_hmm, float(knee), bool(is_empty)

    def to_json(self) -> dict[str, float]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "OnlineHMMv3bState":
        return cls(**{k: float(v) for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}})


def snapshot_stream_state(hmm_states: Mapping[int, OnlineHMMv3bState], history: Sequence[PastFrameRecord], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Deep snapshot of a warmed causal prefix (branch point). Frame tensors are cloned; scalars are JSON-able."""
    return {
        "hmm": {int(k): v.to_json() for k, v in hmm_states.items()},
        "history": [dict(frame_idx=r.frame_idx, fed_pos=r.fed_pos, frame_u8=r.frame_u8.detach().clone(), q_score=r.q_score,
                         occ_prob=r.occ_prob, pred_area_in=r.pred_area_in) for r in history],
        "extra": dict(extra or {}),
    }


def restore_stream_state(snap: Mapping[str, Any]) -> tuple[dict[int, OnlineHMMv3bState], list[PastFrameRecord], dict[str, Any]]:
    hmm = {int(k): OnlineHMMv3bState.from_json(v) for k, v in snap["hmm"].items()}
    hist = [PastFrameRecord(**{**r, "frame_u8": r["frame_u8"].clone()}) for r in snap["history"]]
    return hmm, hist, dict(snap["extra"])


def to_walnut(obj: Any, walnut_cls: Any) -> Any:
    """Convert one of our dataclasses into Walnut's same-named dataclass (field-for-field)."""
    vals = {f.name: getattr(obj, f.name) for f in dataclasses.fields(walnut_cls)}
    return walnut_cls(**vals)


# =============================================================================
# 3. Stage-1 preprocessing toggles + Platt calibration
# =============================================================================


def baseline_resize_rgb(rgb_hwc_u8: np.ndarray, img_size: int) -> torch.Tensor:
    """== Walnut `resize_rgb_u8_to_square` (cv2 INTER_LINEAR) -> (3, S, S) uint8."""
    import cv2

    if rgb_hwc_u8.shape[0] != img_size or rgb_hwc_u8.shape[1] != img_size:
        rgb_hwc_u8 = cv2.resize(rgb_hwc_u8, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(rgb_hwc_u8)).permute(2, 0, 1).contiguous()


def baseline_resize_mask(mask_hw: np.ndarray, img_size: int) -> torch.Tensor:
    """== Walnut `resize_mask_bool_to_square` (nearest) -> (1, S, S) float32 {0, 1}."""
    m = torch.from_numpy(mask_hw.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
    if m.shape[2] == img_size and m.shape[3] == img_size:
        return (m[0] > 0.5).to(dtype=torch.float32)
    r = F.interpolate(m, size=(img_size, img_size), mode="nearest")[0]
    return (r > 0.5).to(dtype=torch.float32)


def area_resize_rgb(frames_u8: torch.Tensor, img_size: int) -> torch.Tensor:
    """`mode="area"` RGB downsampling (cache convention: float32 area mean, round-half-even, clamp) on any device.

    (N, 3, H, W) uint8 -> (N, 3, S, S) uint8. Pure tensor ops: zero host syncs on CUDA."""
    if frames_u8.dtype != torch.uint8 or frames_u8.dim() != 4:
        raise ValueError("expected (N, 3, H, W) uint8")
    x = F.interpolate(frames_u8.float(), size=(img_size, img_size), mode="area")
    return x.round_().clamp_(0.0, 255.0).to(torch.uint8)


def area_threshold_prompt(mask: torch.Tensor, img_size: int, thresh: float = 0.5) -> torch.Tensor:
    """Area-coverage prompt rasterization. K = max(1, round(sum(coverage))) is the object's area in output pixels.
    * regular objects (the `thresh`-rule keeps >= K/2 pixels): pixel = coverage >= thresh (standard 50 % rule, exact);
    * thin objects (the `thresh`-rule keeps < K/2 pixels -- the slivers `nearest` drops or fragments): pixel =
      coverage >= min(thresh, c_K), c_K the K-th largest coverage, so the rasterized area is preserved and the prompt
      never vanishes.
    (H, W) -> (1, S, S) f32. Zero host syncs (no data-dependent Python control flow / shapes)."""
    cov = F.interpolate(mask.to(torch.float32)[None, None], size=(img_size, img_size), mode="area")[0]
    flat = cov.reshape(-1)
    srt = flat.sort(descending=True).values
    k = flat.sum().round().clamp(1.0, float(flat.numel())).to(torch.int64) - 1
    c_k = srt.gather(0, k.reshape(1)).reshape(())
    n_thr = (flat >= float(thresh)).sum()
    thin = (2 * n_thr) < (k + 1)
    eff = torch.where(thin, c_k.clamp(max=float(thresh)), torch.full_like(c_k, float(thresh)))
    return ((cov >= eff) & (cov > 0)).to(torch.float32)


def native_view(frames_native_u8: torch.Tensor, size: int = 640, *, source_hw: tuple[int, int], cache_size: int = 512) -> torch.Tensor:
    """640^2 view resized DIRECTLY from native frames (area when both axes shrink, else antialiased bilinear).

    `source_hw` must be the true native size of `frames_native_u8`; a cache-sized (512^2) input whose native size is
    larger is rejected, so a 640^2 view can never be an upscale of the 512^2 cache."""
    n, c, h, w = frames_native_u8.shape
    if (h, w) != tuple(source_hw):
        raise ValueError(f"native_view got {h}x{w} pixels but source_hw={source_hw}: refusing a resized (e.g. 512^2 cache) input")
    if (h, w) == (cache_size, cache_size) and max(source_hw) != cache_size:  # pragma: no cover (guarded above)
        raise ValueError("refusing to upscale the 512^2 cache")
    x = frames_native_u8.float()
    # both axes shrink -> exact area; otherwise antialiased bilinear (antialias filters the shrinking axis, plain
    # bilinear interpolation on the enlarging one)
    mode_kw = {"mode": "area"} if (h >= size and w >= size) else {"mode": "bilinear", "align_corners": False, "antialias": True}
    y = F.interpolate(x, size=(size, size), **mode_kw)
    return y.round_().clamp_(0.0, 255.0).to(torch.uint8)


@dataclass(frozen=True)
class PreprocConfig:
    img_size: int = 512
    area_rgb: bool = False
    area_prompt: bool = False
    area_prompt_thresh: float = 0.5
    native_640: bool = False
    native_size: int = 640


def stage1_preprocess(cfg: PreprocConfig, native_rgb_hwc_u8: Sequence[np.ndarray], prompt_mask_hw: np.ndarray,
                      device: torch.device | str = "cpu", *, source_hw: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
    """One-variable Stage-1 preprocessing. All toggles OFF == Walnut baseline (bit for bit).

    `native_640` requires `source_hw=(episode.height, episode.width)` from the manifest (`OracleEpisode`): the frames'
    pixel size must equal it, so a 512^2 cache can never be passed off as native and upscaled."""
    out: dict[str, torch.Tensor] = {}
    dev = torch.device(device)
    if cfg.area_rgb or cfg.native_640:
        nat = torch.stack([torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1) for f in native_rgb_hwc_u8]).to(dev)
    if cfg.area_rgb:
        out["rgb"] = area_resize_rgb(nat, cfg.img_size)
    else:
        out["rgb"] = torch.stack([baseline_resize_rgb(f, cfg.img_size) for f in native_rgb_hwc_u8]).to(dev)
    if cfg.area_prompt:
        out["prompt"] = area_threshold_prompt(torch.from_numpy(prompt_mask_hw.astype(bool)).to(dev), cfg.img_size, cfg.area_prompt_thresh)
    else:
        out["prompt"] = baseline_resize_mask(prompt_mask_hw, cfg.img_size).to(dev)
    if cfg.native_640:
        if source_hw is None:
            raise ValueError("native_640 needs source_hw=(episode.height, episode.width) from the manifest")
        out["rgb_native_view"] = native_view(nat, cfg.native_size, source_hw=(int(source_hw[0]), int(source_hw[1])))
    return out


def mask_iou_at_native(mask_native: np.ndarray, mask_small: torch.Tensor) -> float:
    """IoU after nearest-upsampling a rasterized prompt back to native size (quality of the rasterization)."""
    h, w = mask_native.shape
    up = F.interpolate(mask_small.float()[None], size=(h, w), mode="nearest")[0, 0] > 0.5
    gt = torch.from_numpy(mask_native.astype(bool))
    inter = float((up & gt).sum())
    union = float((up | gt).sum())
    return 1.0 if union == 0 else inter / union


@dataclass(frozen=True)
class StreamEmissions:
    """Per-object causal stream: raw occ logits + labels (1 visible, 0 verified absent, -1 void/unlabeled)."""

    recording_id: str
    occ_logits: np.ndarray
    labels: np.ndarray
    mask_logits: tuple[torch.Tensor, ...] = ()
    pair_corr: np.ndarray | None = None
    prompt_area: int = 0


def _logit(e: np.ndarray) -> np.ndarray:
    e = np.clip(e, 1e-6, 1.0 - 1e-6)
    return np.log(e) - np.log1p(-e)


def fit_platt(emissions: np.ndarray, labels: np.ndarray, *, max_iter: int = 100, l2: float = 1e-6) -> tuple[float, float]:
    """Deterministic float64 Newton (IRLS) fit of `sigmoid(a*logit(e)+b)`; labels in {0, 1} only."""
    x = _logit(np.asarray(emissions, dtype=np.float64))
    y = np.asarray(labels, dtype=np.float64)
    if x.size == 0 or y.min() == y.max():
        return 1.0, 0.0
    a, b = 1.0, 0.0
    for _ in range(max_iter):
        z = np.clip(a * x + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        r = p - y
        wgt = p * (1.0 - p)
        g = np.array([np.dot(r, x) + l2 * a, r.sum() + l2 * b])
        H = np.array([[np.dot(wgt, x * x) + l2, np.dot(wgt, x)], [np.dot(wgt, x), wgt.sum() + l2]])
        step = np.linalg.solve(H, g)
        a, b = a - float(step[0]), b - float(step[1])
        if float(np.abs(step).max()) < 1e-12:
            break
    return float(a), float(b)


@dataclass(frozen=True)
class PlattCalibration:
    a: float
    b: float
    n_fit: int
    dev_recordings: tuple[str, ...]

    def apply(self, e: torch.Tensor | np.ndarray | float) -> Any:
        if isinstance(e, torch.Tensor):
            ec = e.clamp(1e-6, 1.0 - 1e-6)
            return torch.sigmoid(self.a * (torch.log(ec) - torch.log1p(-ec)) + self.b)
        z = self.a * _logit(np.asarray(e, dtype=np.float64)) + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    def calibrated_logit(self, occ_logit: float) -> float:
        """HMM emission logit after calibration: `a*logit(clip(sigmoid(x))) + b` (== logit of `apply`)."""
        e = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit)))))
        e = min(max(e, 1e-6), 1.0 - 1e-6)
        return float(self.a * (math.log(e) - math.log1p(-e)) + self.b)

    def to_json(self) -> str:
        return json.dumps({"a": self.a, "b": self.b, "n_fit": self.n_fit, "dev_recordings": list(self.dev_recordings)},
                          sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "PlattCalibration":
        d = json.loads(s)
        return cls(float(d["a"]), float(d["b"]), int(d["n_fit"]), tuple(d["dev_recordings"]))


def fit_platt_on_streams(dev: Sequence[StreamEmissions], eval_recording_ids: Iterable[str]) -> PlattCalibration:
    """Fit on dev streams only: asserts recording-disjointness from eval and drops void/unlabeled frames."""
    dev_ids = sorted({s.recording_id for s in dev})
    assert_disjoint(dev_ids, list(eval_recording_ids))
    es, ys = [], []
    for s in dev:
        keep = s.labels >= 0
        es.append(1.0 / (1.0 + np.exp(-np.clip(s.occ_logits[keep].astype(np.float64), -40, 40))))
        ys.append(s.labels[keep])
    e = np.concatenate(es) if es else np.zeros(0)
    y = np.concatenate(ys) if ys else np.zeros(0)
    a, b = fit_platt(e, y)
    return PlattCalibration(a, b, int(e.size), tuple(dev_ids))


# =============================================================================
# 4. Metrics (unknown_void excluded everywhere)
# =============================================================================


def frame_jf(pred: torch.Tensor, gt: torch.Tensor, bound_th: float = 0.008) -> tuple[float, float]:
    from second_opt.vos.metrics import compute_vos_frame_jf_torch

    j, f, _pa, _ga = compute_vos_frame_jf_torch(pred.bool(), gt.bool(), bound_th=bound_th)
    return float(j), float(f)


def score_track(preds: Mapping[int, torch.Tensor], track: TrackAnnotation, frames: Iterable[int], hw: tuple[int, int]) -> dict[str, Any]:
    """Mean J, F, J&F over scored frames (> prompt, labeled visible/absent); void and unlabeled frames are excluded
    from every mean and counter. Absent frames score against an empty GT (empty prediction -> J=F=1)."""
    js, fs, n_void, absent_fp = [], [], 0, 0
    empty = torch.zeros(hw, dtype=torch.bool)
    for fidx in frames:
        if fidx <= track.prompt_frame:
            continue
        st = track.status(fidx)
        if st == "void":
            n_void += 1
            continue
        if st == "unlabeled":
            continue
        gt = torch.from_numpy(track.masks[fidx]) if st == "visible" else empty
        pr = preds.get(fidx)
        pr = empty if pr is None else pr.bool().cpu()
        j, f = frame_jf(pr, gt)
        js.append(j)
        fs.append(f)
        if st == "absent" and bool(pr.any()):
            absent_fp += 1
    n = len(js)
    J = float(np.mean(js)) if n else float("nan")
    Fm = float(np.mean(fs)) if n else float("nan")
    return {"J": J, "F": Fm, "JF": 0.5 * (J + Fm) if n else float("nan"), "n_scored": n, "n_void_excluded": n_void,
            "absent_fp": absent_fp}


# =============================================================================
# 5. Phase-6 probes
# =============================================================================

# ---- P0: presence / threshold gate ------------------------------------------------------------------------------

PRESENCE_FEATURES = ("p_prev", "occ_prob", "peak16", "area_rel", "entropy", "pair_corr")


def presence_features(occ_logit: float, mask_logit: torch.Tensor, prompt_area: int, pair_corr: float, p_prev: float) -> torch.Tensor:
    """Causal per-frame features (roadmap list): prev posterior, raw occ prob, top-16 peak, area / prompt area,
    mean binary entropy, adjacent-frame correlation."""
    p = torch.sigmoid(mask_logit.float().reshape(-1))
    k = min(16, max(1, p.numel()))
    peak = p.topk(k).values.mean()
    area = (p >= 0.5).float().sum()
    ent = -(p.clamp(1e-6, 1 - 1e-6) * p.clamp(1e-6, 1 - 1e-6).log() + (1 - p).clamp(1e-6, 1).mul((1 - p).clamp(1e-6, 1).log())).mean()
    occ = torch.sigmoid(torch.tensor(float(occ_logit)).clamp(-40, 40))
    return torch.stack([torch.tensor(float(p_prev)), occ, peak.cpu(), (area / max(1, prompt_area)).clamp(max=8.0).cpu(),
                        ent.cpu(), torch.tensor(float(pair_corr))]).float()


class CausalPresenceGRU32(nn.Module):
    """Strictly causal 32-unit GRU presence head: logit_t depends only on features of frames <= t."""

    def __init__(self, n_feat: int = len(PRESENCE_FEATURES), hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # (B, T, F) -> (B, T)
        h, _ = self.gru(feats)
        return self.head(h).squeeze(-1)

    @torch.no_grad()
    def step(self, feat_t: torch.Tensor, h: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        y, h2 = self.gru(feat_t.reshape(1, 1, -1), h)
        return self.head(y).reshape(()), h2


def stream_presence_features(s: StreamEmissions, p_prev_source: Sequence[float] | None = None) -> torch.Tensor:
    """(T, F) causal features for one stream; `p_prev` is the HMM posterior of the PREVIOUS frame (1.0 at t=0)."""
    T = len(s.occ_logits)
    rows = []
    p_prev = 1.0
    for t in range(T):
        pc = float(s.pair_corr[t]) if s.pair_corr is not None else 1.0
        rows.append(presence_features(float(s.occ_logits[t]), s.mask_logits[t], s.prompt_area, pc, p_prev))
        if p_prev_source is not None:
            p_prev = float(p_prev_source[t])
    return torch.stack(rows) if rows else torch.zeros(0, len(PRESENCE_FEATURES))


def run_hmm_stream(s: StreamEmissions, params: Mapping[str, float] | None = None,
                   platt: "PlattCalibration | None" = None) -> tuple[list[float], list[float], list[bool]]:
    """Causal HMM-v3b over one stream; with `platt`, emissions are calibrated before the HMM update."""
    st = OnlineHMMv3bState(**dict(params or {}))
    ps, knees, empties = [], [], []
    for t in range(len(s.occ_logits)):
        c_adj = float(s.pair_corr[t]) if s.pair_corr is not None else 1.0
        ol = float(s.occ_logits[t]) if platt is None else platt.calibrated_logit(float(s.occ_logits[t]))
        p, k, e = st.step(ol, s.mask_logits[t], c_adj)
        ps.append(p)
        knees.append(k)
        empties.append(e)
    return ps, knees, empties


def presence_accuracy(decisions: Sequence[bool], labels: np.ndarray) -> dict[str, float]:
    """Present/absent decision accuracy over labeled frames only (void/unlabeled excluded)."""
    d = np.asarray(decisions, dtype=bool)
    keep = labels >= 0
    y = labels[keep] == 1
    dd = d[keep]
    n = int(keep.sum())
    if n == 0:
        return {"acc": float("nan"), "absent_fp": float("nan"), "visible_fn": float("nan"), "n": 0}
    return {"acc": float((dd == y).mean()), "absent_fp": float((dd & ~y).sum() / max(1, (~y).sum())),
            "visible_fn": float((~dd & y).sum() / max(1, y.sum())), "n": n}


HMM_RETUNE_GRID: dict[str, tuple[float, ...]] = {
    "reapp_occ_hi": (0.45, 0.52, 0.60),
    "reapp_prior_floor": (0.40, 0.50, 0.60),
    "peak_protect": (0.70, 0.78, 0.86),
}


def retune_hmm(dev: Sequence[StreamEmissions], grid: Mapping[str, Sequence[float]] = HMM_RETUNE_GRID,
               platt: "PlattCalibration | None" = None) -> tuple[dict[str, float], float]:
    """Exhaustive deterministic grid retune of HMM-v3b on dev streams (maximize labeled presence accuracy)."""
    import itertools

    keys = sorted(grid)
    best: tuple[float, dict[str, float]] = (-1.0, {})
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, (float(v) for v in combo)))
        correct = total = 0
        for s in dev:
            _p, _k, empt = run_hmm_stream(s, params, platt)
            keep = s.labels >= 0
            dec = ~np.asarray(empt, dtype=bool)
            correct += int((dec[keep] == (s.labels[keep] == 1)).sum())
            total += int(keep.sum())
        acc = correct / max(1, total)
        if acc > best[0] + 1e-12:
            best = (acc, params)
    return best[1], best[0]


def train_presence_gru(dev: Sequence[StreamEmissions], *, epochs: int = 60, lr: float = 1e-2, seed: int = 0) -> CausalPresenceGRU32:
    """Deterministic CPU training (BCE on labeled frames only; void/unlabeled masked with `torch.where`)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = CausalPresenceGRU32()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = []
    for s in dev:
        ps, _k, _e = run_hmm_stream(s)
        feats = stream_presence_features(s, ps)
        lab = torch.from_numpy(s.labels.astype(np.int64))
        data.append((feats, lab))
    for _ in range(epochs):
        order = torch.randperm(len(data), generator=g).tolist()
        for i in order:
            feats, lab = data[i]
            if feats.shape[0] == 0:
                continue
            logits = model(feats[None])[0]
            keep = lab >= 0
            tgt = torch.where(keep, (lab == 1).float(), torch.zeros_like(logits))
            per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
            loss = torch.where(keep, per, torch.zeros_like(per)).sum() / keep.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def run_p0_probe(eval_streams: Sequence[StreamEmissions], hmm_params: Mapping[str, float], gru: CausalPresenceGRU32,
                 platt: "PlattCalibration | None" = None, platt_hmm_params: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Compare default HMM-v3b, retuned HMM-v3b, the causal GRU gate and (optionally) Platt-calibrated HMM-v3b.

    `platt_hmm_params` should come from `retune_hmm(dev, platt=platt)` (retuned WITH calibrated emissions); when
    omitted the Platt variant reuses `hmm_params`."""
    out: dict[str, Any] = {}
    names = ("hmm_default", "hmm_retuned", "gru32") + (("hmm_retuned_platt",) if platt is not None else ())
    for name in names:
        decs, labs = [], []
        for s in eval_streams:
            if name == "gru32":
                ps, _k, _e = run_hmm_stream(s)
                logits = gru(stream_presence_features(s, ps)[None])[0]
                dec = (logits > 0).tolist()
            else:
                prm = None if name == "hmm_default" else (
                    (platt_hmm_params if platt_hmm_params is not None else hmm_params) if name == "hmm_retuned_platt" else hmm_params)
                _p, _k, empt = run_hmm_stream(s, prm, platt if name == "hmm_retuned_platt" else None)
                dec = [not e for e in empt]
            decs.extend(dec)
            labs.append(s.labels)
        out[name] = presence_accuracy(decs, np.concatenate(labs) if labs else np.zeros(0))
    return out


# ---- streaming model protocol + causal rollout (shared by P1 / P2) --------------------------------------------


class StreamingModel(Protocol):
    """Stateless-given-memory adapter (Walnut Mode-A semantics: memory is re-selected RGB each call)."""

    def predict(self, frame_u8: torch.Tensor, memory: Sequence[torch.Tensor], prompt_u8: torch.Tensor,
                prompt_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        """-> (mask_logit (S, S), occ_logit)."""
        ...


@dataclass
class RolloutResult:
    mask_logits: dict[int, torch.Tensor]
    history: list[PastFrameRecord]
    memory_used: dict[int, list[int]]
    passes: int


def causal_rollout(model: StreamingModel, frames: torch.Tensor, prompt_idx: int, prompt_mask: torch.Tensor, *,
                   start: int, end: int, policy: str, max_mem: int, history: Sequence[PastFrameRecord] | None = None,
                   bank: Sequence[int] | None = None, mem_min_gap: int = 4, freeze_bank: bool = False) -> RolloutResult:
    """Strictly causal rollout over frames [start, end). Frame t sees only history frames < t.

    `bank`: optional bounded resident bank (indices into `history`) frozen at the branch point: subsequent memory
    selections draw from bank-frames + frames fed after the branch (resident-bank semantics for P1 swaps).
    `freeze_bank=True`: the memory IS the bank for every frame of the continuation (no eviction, so each bank slot
    is resident for the whole horizon and per-slot swap effects are not confounded by slot age / index)."""
    hist = list(history or [])
    prompt_u8 = frames[prompt_idx]
    prompt_area = int((prompt_mask > 0.5).sum())
    allowed = list(bank) if bank is not None else None
    out = RolloutResult({}, hist, {}, 0)
    for t in range(start, end):
        pool = list(range(len(hist))) if allowed is None else sorted(set(allowed) | set(range(len(history or []), len(hist))))
        if freeze_bank and allowed is not None:
            pool = sorted(allowed)
        sub = [hist[i] for i in pool]
        sel = select_by_menu(sub, policy, max_mem, mem_min_gap) if policy in MEMORY_POLICIES else \
            select_memory_indices(sub, max_mem=max_mem, mem_min_gap=mem_min_gap, policy=policy)
        mem_ids = [pool[i] for i in sel]
        logit, occ = model.predict(frames[t], [hist[i].frame_u8 for i in mem_ids], prompt_u8, prompt_mask)
        out.passes += 1
        q, occ_p, area = compute_frame_quality(logit, occ, prompt_area)
        hist.append(PastFrameRecord(t, len(hist) + 1, frames[t], q, occ_p, area))
        out.mask_logits[t] = logit
        out.memory_used[t] = mem_ids
    return out


def _track_hw(track: TrackAnnotation, default: Sequence[int]) -> tuple[int, int]:
    for m in track.masks.values():
        return (int(m.shape[0]), int(m.shape[1]))
    return (int(default[0]), int(default[1]))


def _track_jf(logits: Mapping[int, torch.Tensor], track: TrackAnnotation, frames: Iterable[int], hw: tuple[int, int]) -> float:
    """J&F of thresholded logits; model-resolution logits are bilinearly upsampled to the annotation size `hw` first."""
    preds: dict[int, torch.Tensor] = {}
    for f, lg in logits.items():
        if tuple(lg.shape[-2:]) != tuple(hw):
            lg = F.interpolate(lg.float().reshape(1, 1, *lg.shape[-2:]), size=tuple(hw), mode="bilinear", align_corners=False)[0, 0]
        preds[f] = lg > 0
    return score_track(preds, track, frames, hw)["JF"]


# ---- P1: bounded memory policies + single-slot counterfactual swaps ------------------------------------------


def run_p1_policies(model: StreamingModel, frames: torch.Tensor, track: TrackAnnotation, prompt_mask: torch.Tensor, *,
                    end: int, max_mem: int, policies: Sequence[str] = ("spread", "recent2", "mk6", "mk8")) -> dict[str, float]:
    hw = _track_hw(track, frames.shape[-2:])
    out: dict[str, float] = {}
    for pol in policies:
        if MEMORY_POLICIES[pol].get("mem_num_key", 0) >= max_mem:
            continue  # mk6/mk8 need max_mem > mem_num_key (Walnut runs them at W=16)
        r = causal_rollout(model, frames, track.prompt_frame, prompt_mask, start=track.prompt_frame + 1, end=end, policy=pol, max_mem=max_mem)
        out[pol] = _track_jf(r.mask_logits, track, range(track.prompt_frame + 1, end), hw)
    return out


def single_slot_swap_probe(model: StreamingModel, frames: torch.Tensor, track: TrackAnnotation, prompt_mask: torch.Tensor, *,
                           t_branch: int, policy: str, max_mem: int, horizon: int = 16, n_swaps: int = 4,
                           seed: int = 0, continuation: str = "frozen") -> list[dict[str, Any]]:
    """Warm a causal prefix to `t_branch`, freeze the resident bank chosen by `policy`, then for `n_swaps` seeded
    (slot, replacement) pairs replace ONE bank slot with a non-resident past frame and re-run the 16-frame causal
    continuation. Reports dJ&F vs the unswapped continuation per slot. Only frames < t_branch are ever swapped in.
    `continuation="frozen"` (default): the (swapped) bank is the memory for the whole horizon; `"fifo"`: the bank is
    progressively evicted FIFO by post-branch frames (slot survival then depends on slot age)."""
    if continuation not in ("frozen", "fifo"):
        raise ValueError(continuation)
    frozen = continuation == "frozen"
    hw = _track_hw(track, frames.shape[-2:])
    pre = causal_rollout(model, frames, track.prompt_frame, prompt_mask, start=track.prompt_frame + 1, end=t_branch,
                         policy=policy, max_mem=max_mem)
    hist = pre.history
    sub_sel = select_by_menu(hist, policy, max_mem) if policy in MEMORY_POLICIES else select_memory_indices(hist, max_mem=max_mem, policy=policy)
    bank = list(sub_sel)
    end = min(int(frames.shape[0]), t_branch + horizon)
    window = range(t_branch, end)
    base = causal_rollout(model, frames, track.prompt_frame, prompt_mask, start=t_branch, end=end, policy="recent_fifo",
                          max_mem=max_mem, history=hist, bank=bank, freeze_bank=frozen)
    base_jf = _track_jf(base.mask_logits, track, window, hw)
    rng = np.random.default_rng(seed)
    non_res = [i for i in range(len(hist)) if i not in bank]
    out: list[dict[str, Any]] = []
    if not non_res or not bank:
        return out
    for k in range(n_swaps):
        slot = int(rng.integers(len(bank)))
        repl = int(non_res[int(rng.integers(len(non_res)))])
        b2 = sorted(bank[:slot] + [repl] + bank[slot + 1:])
        r = causal_rollout(model, frames, track.prompt_frame, prompt_mask, start=t_branch, end=end, policy="recent_fifo",
                           max_mem=max_mem, history=hist, bank=b2, freeze_bank=frozen)
        jf = _track_jf(r.mask_logits, track, window, hw)
        out.append({"swap": k, "slot": slot, "evicted_frame": hist[bank[slot]].frame_idx, "inserted_frame": hist[repl].frame_idx,
                    "dJF": float(jf - base_jf) if (math.isfinite(jf) and math.isfinite(base_jf)) else float("nan"),
                    "base_JF": base_jf})
    return out


# ---- P2: native-RGB ROI zoom + pre-occlusion alternate bank under an exact budget ---------------------------


class ComputeBudget:
    """Exact prefix budget: after n base passes, extra passes used <= floor(frac * n) at EVERY prefix."""

    def __init__(self, frac: float) -> None:
        if not (0.0 <= frac <= 1.0):
            raise ValueError("budget fraction must be in [0, 1]")
        self.frac = float(frac)
        self.base = 0
        self.extra = 0

    def on_base_pass(self) -> None:
        self.base += 1

    def can_spend(self) -> bool:
        return self.extra + 1 <= math.floor(self.frac * self.base + 1e-9)

    def spend(self) -> None:
        if not self.can_spend():
            raise RuntimeError("compute budget exceeded")
        self.extra += 1


def mask_box(mask: torch.Tensor, margin: float = 0.25, min_size: int = 16) -> tuple[int, int, int, int] | None:
    """(y0, x0, y1, x1) square-ish box around a bool mask with relative margin, or None when empty."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if ys.numel() == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = mask.shape
    side = max(min_size, int(round(max(y1 - y0, x1 - x0) * (1.0 + 2.0 * margin))))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = min(side, h, w)
    y0 = max(0, min(h - side, cy - side // 2))
    x0 = max(0, min(w - side, cx - side // 2))
    return y0, x0, y0 + side, x0 + side


def crop_resize(img: torch.Tensor, box: tuple[int, int, int, int], size: int, *, is_mask: bool = False) -> torch.Tensor:
    y0, x0, y1, x1 = box
    c = img[..., y0:y1, x0:x1]
    if is_mask:
        return (F.interpolate(c.float()[None], size=(size, size), mode="area")[0] >= 0.5).float()
    return F.interpolate(c.float()[None], size=(size, size), mode="area")[0].round().clamp(0, 255).to(torch.uint8)


def paste_back(logit_crop: torch.Tensor, box: tuple[int, int, int, int], base_logit_native: torch.Tensor) -> torch.Tensor:
    """Paste a crop's logits into native coordinates; outside the box keeps the base pass (border guard)."""
    y0, x0, y1, x1 = box
    out = base_logit_native.clone()
    out[y0:y1, x0:x1] = F.interpolate(logit_crop.float()[None, None], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0, 0]
    return out


@dataclass
class P2Config:
    budget: float = 0.10
    conf_trigger: float = 0.65        # causal trigger: base confidence below this
    reliable_conf: float = 0.80       # last-reliable box / pre-occlusion snapshot threshold
    occ_alt: float = 0.50             # causal occlusion cue: occ prob below this -> alternate (pre-occlusion) bank
    img_size: int = 64


def _confidence(logit: torch.Tensor, occ: float) -> float:
    p = torch.sigmoid(logit.float())
    fg = p >= 0.5
    occ_p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, occ))))
    return float(occ_p * (p[fg].mean() if bool(fg.any()) else torch.tensor(0.0)))


def run_p2_probe(model: StreamingModel, native: torch.Tensor, track: TrackAnnotation, prompt_mask_native: torch.Tensor, *,
                 end: int, cfg: P2Config, max_mem: int = 6, policy: str = "spread", return_preds: bool = False) -> dict[str, Any]:
    """Budgeted ROI / alternate-bank verification on top of a one-pass causal rollout.

    Trigger (causal): base confidence < `conf_trigger` and the prefix budget allows one extra pass. Action: when the
    occlusion cue fires (occ prob < `occ_alt`) and a pre-occlusion snapshot exists -> re-run with the memory bank
    selected at the last reliable frame (alt_bank); otherwise -> native-RGB ROI zoom around the last reliable box.

    native: (T, 3, H, W) uint8 native RGB (the model input is its area-resized `img_size` view; ROI crops come from
    native pixels). Triggers and acceptance use only causal signals; the oracle choice (best of emitted candidates
    against GT) is reported separately and never feeds back into the causal state."""
    S = cfg.img_size
    T, _c, H, W = native.shape
    frames = area_resize_rgb(native, S)
    prompt_small = (F.interpolate(prompt_mask_native.float()[None, None], size=(S, S), mode="area")[0] >= 0.5).float()
    budget = ComputeBudget(cfg.budget)
    hist: list[PastFrameRecord] = []
    prompt_area = int(prompt_small.sum())
    prompt_box: tuple[int, int, int, int] | None = mask_box(prompt_mask_native > 0.5)
    last_box: tuple[int, int, int, int] | None = prompt_box
    snapshot: list[int] | None = None
    causal_preds: dict[int, torch.Tensor] = {}
    oracle_preds: dict[int, torch.Tensor] = {}
    actions: dict[int, str] = {}
    spent: dict[int, str] = {}                      # extra pass actually spent at t ("" when none)
    ledger: list[tuple[int, int, int]] = []          # (t, base passes so far, extra passes so far) after frame t
    gt_frames = range(track.prompt_frame + 1, end)
    for t in gt_frames:
        sel = select_memory_indices(hist, max_mem=max_mem, policy=policy)
        logit, occ = model.predict(frames[t], [hist[i].frame_u8 for i in sel], frames[track.prompt_frame], prompt_small)
        budget.on_base_pass()
        conf = _confidence(logit, occ)
        base_native = F.interpolate(logit.float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        cands = {"base": base_native}
        chosen = "base"
        spent[t] = ""
        occ_prob_t = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ)))))
        if conf < cfg.conf_trigger and budget.can_spend():
            use_alt = snapshot is not None and (occ_prob_t < cfg.occ_alt or last_box is None)
            if last_box is not None and not use_alt:
                budget.spend()
                spent[t] = "roi"
                crop = crop_resize(native[t], last_box, S)
                mem_c = [crop_resize(native[hist[i].frame_idx], last_box, S) for i in sel]
                pbox = prompt_box if prompt_box is not None else last_box   # prompt cropped around its own box
                pm_c = crop_resize(prompt_mask_native[None], pbox, S, is_mask=True)
                lg_c, occ_c = model.predict(crop, mem_c, crop_resize(native[track.prompt_frame], pbox, S), pm_c)
                cands["roi"] = paste_back(lg_c, last_box, base_native)
                if _confidence(lg_c, occ_c) > conf:
                    chosen = "roi"
            elif use_alt:
                budget.spend()
                spent[t] = "alt_bank"
                lg_a, occ_a = model.predict(frames[t], [hist[i].frame_u8 for i in snapshot], frames[track.prompt_frame], prompt_small)
                cands["alt_bank"] = F.interpolate(lg_a.float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                if _confidence(lg_a, occ_a) > conf:
                    chosen = "alt_bank"
        actions[t] = chosen
        ledger.append((t, budget.base, budget.extra))
        causal_preds[t] = cands[chosen] > 0
        # oracle: best candidate against GT (scoring only; never used by the causal path)
        st = track.status(t)
        if st in ("visible", "absent") and len(cands) > 1:
            gt = torch.from_numpy(track.masks[t]) if st == "visible" else torch.zeros((H, W), dtype=torch.bool)
            best = max(cands, key=lambda k: sum(frame_jf(cands[k] > 0, gt)))
            oracle_preds[t] = cands[best] > 0
        else:
            oracle_preds[t] = causal_preds[t]
        # causal state updates (strictly from frames <= t)
        q, occ_p, area = compute_frame_quality(logit, occ, prompt_area)
        hist.append(PastFrameRecord(t, len(hist) + 1, frames[t], q, occ_p, area))
        if conf >= cfg.reliable_conf:
            b = mask_box(causal_preds[t])
            if b is not None:
                last_box = b
            snapshot = select_memory_indices(hist, max_mem=max_mem, policy=policy)  # pre-occlusion bank
    sc = score_track(causal_preds, track, gt_frames, (H, W))
    so = score_track(oracle_preds, track, gt_frames, (H, W))
    res = {"budget": cfg.budget, "base_passes": budget.base, "extra_passes": budget.extra,
           "extra_frac": budget.extra / max(1, budget.base), "causal": sc, "oracle": so,
           "actions": {k: sum(1 for v in actions.values() if v == k) for k in ("base", "roi", "alt_bank")},
           "spent": {k: sum(1 for v in spent.values() if v == k) for k in ("roi", "alt_bank")},
           "ledger": ledger, "per_frame_action": [actions[t] for t in gt_frames], "per_frame_spent": [spent[t] for t in gt_frames]}
    if return_preds:
        res["causal_preds"] = causal_preds
        res["oracle_preds"] = oracle_preds
    return res


__all__ = [
    "MANIFEST_SCHEMA", "OracleEpisode", "OracleManifest", "load_oracle_manifest", "split_dev_eval", "assert_disjoint",
    "read_jsonl_record", "decode_rle", "encode_rle", "TrackAnnotation", "EpisodeAnnotations", "parse_episode_record",
    "make_video_task", "CheckpointBundle", "load_oracle_checkpoint", "PastFrameRecord", "OnlineHMMv3bState",
    "select_memory_indices", "MEMORY_POLICIES", "compute_causal_pair_corr",
    "select_by_menu", "compute_frame_quality", "snapshot_stream_state", "restore_stream_state", "to_walnut",
    "baseline_resize_rgb", "baseline_resize_mask", "area_resize_rgb", "area_threshold_prompt", "native_view",
    "PreprocConfig", "stage1_preprocess", "mask_iou_at_native", "StreamEmissions", "fit_platt", "PlattCalibration",
    "fit_platt_on_streams", "frame_jf", "score_track", "presence_features", "CausalPresenceGRU32",
    "stream_presence_features", "run_hmm_stream", "presence_accuracy", "retune_hmm", "train_presence_gru",
    "run_p0_probe", "StreamingModel", "causal_rollout", "run_p1_policies", "single_slot_swap_probe", "ComputeBudget",
    "mask_box", "crop_resize", "paste_back", "P2Config", "run_p2_probe",
]
